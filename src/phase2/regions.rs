//! Spread extends a rebuilt probe with a matching fragment or a dispersed draw.
//! Original IDs are used for coverage only. Matching uses the rebuilt IDs.
use super::*;
use crate::rules;
use egg::RunnerLocal;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::time::{Duration, Instant};
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Offer {
    pub priority: u8,
    pub reason: &'static str,
    pub anchor: Id,
    pub fragment: Vec<Id>,
    // Probe-canonical boundary IDs for creation, or producer for release.
    pub evidence: Vec<Id>,
    pub requests: Option<(usize, usize)>,
}
pub(super) struct Trace {
    pub reason: &'static str,
    pub select_ns: u128,
    pub saturation_ns: u128,
}

fn op(n: &L) -> bool {
    matches!(n, L::Add(_) | L::Mul(_))
}
fn canonical(n: &L, g: &Graph) -> L {
    n.clone().map_children(|c| g.find(c))
}

fn changes(before: &Graph, after: &Graph) -> (Vec<(Id, L)>, Vec<Id>) {
    let mut original = HashSet::new();
    let mut old_ids = HashSet::new();
    for c in before.classes() {
        let id = after.find(c.id);
        old_ids.insert(id);
        for n in &c.nodes {
            original.insert((id, canonical(n, after)));
        }
    }
    let mut fresh = BTreeSet::new();
    let mut generated = vec![];
    for c in after.classes() {
        if !old_ids.contains(&c.id) {
            generated.push(c.id);
        }
        for n in c.nodes.iter().filter(|n| op(n)) {
            let key = (c.id, canonical(n, after));
            if !original.contains(&key) {
                fresh.insert(key);
            }
        }
    }
    generated.sort();
    (fresh.into_iter().collect(), generated)
}

fn pair(x: Id, y: Id) -> (Id, Id) {
    (x.min(y), x.max(y))
}
fn arms(g: &Graph, sat: &Graph, id: Id) -> Vec<(Id, Option<Id>)> {
    let v = g.find(id);
    let mut arm = vec![(sat.find(v), None)];
    let n = &g[v].nodes[0];
    if op(n) {
        arm.extend(n.children().iter().map(|&c| (sat.find(c), Some(v))));
    }
    arm
}
fn fragment(original: &Graph, anchor: Id) -> Vec<Id> {
    let mut ids = vec![anchor];
    for &c in original[anchor].nodes[0].children() {
        let c = original.find(c);
        if op(&original[c].nodes[0]) && !ids.contains(&c) {
            ids.push(c);
        }
    }
    ids
}

/// The immutable, fully reachable checkpoint. A probe never contributes IDs
/// to this index. Replace it atomically with the DAG on a successful prune.
pub(super) struct Layout {
    ops: Vec<Id>,
    adj: HashMap<Id, BTreeSet<Id>>,
    uses: BTreeMap<Id, Vec<(Id, usize)>>,
    ranges: HashMap<Id, (usize, usize)>,
}

impl Layout {
    pub(super) fn new(g: &Graph, root: Id, ops: Vec<Id>) -> Result<Self, String> {
        let mut adj: HashMap<_, BTreeSet<_>> = ops.iter().map(|&v| (v, BTreeSet::new())).collect();
        // Requests come from the complete original live DAG, not the union of
        // alternatives. Each consumer sends a single request, including squares.
        let pool = Pool::new(g, root)?;
        let mut state = State::initial(&pool, pool.ids.len());
        let mut uses: BTreeMap<Id, Vec<(Id, usize)>> = BTreeMap::new();
        let mut ranges = HashMap::new();
        for i in (0..pool.ids.len()).rev() {
            let (l, h) = state.pending[i]
                .take()
                .ok_or("unreachable checkpoint class")?;
            let c = &pool.choices[i][0];
            if pool.choices[i].len() != 1 {
                return Err("expected compact source".into());
            }
            let v = pool.ids[i];
            ranges.insert(v, (l, h));
            for &j in &c.children {
                let child = pool.ids[j];
                if let Some(ns) = adj.get_mut(&child) {
                    ns.insert(v);
                    adj.get_mut(&v).unwrap().insert(child);
                }
                uses.entry(child)
                    .or_default()
                    .push((v, h + usize::from(c.mul)));
            }
            state.take(i, c, l, h);
        }
        Ok(Self {
            ops,
            adj,
            uses,
            ranges,
        })
    }

    // Ordered BFS, stopping as soon as the caller has enough distinct classes.
    pub(super) fn neighbors(&self, seed: Id) -> Result<impl Iterator<Item = Id> + '_, String> {
        if !self.adj.contains_key(&seed) {
            return Err("dead or invalid seed".into());
        }
        let mut queue = VecDeque::from([seed]);
        let mut seen = HashSet::from([seed]);
        Ok(std::iter::from_fn(move || {
            let v = queue.pop_front()?;
            for &u in &self.adj[&v] {
                if seen.insert(u) {
                    queue.push_back(u);
                }
            }
            Some(v)
        }))
    }
}

fn proposals(
    g: &Graph,
    sat: &Graph,
    base: &[Id],
    layout: &Layout,
    fresh: &[(Id, L)],
    extra: usize,
) -> Option<Offer> {
    // One operation and optionally one direct child from each arm. Input
    // IDs can be boundary evidence but never consume a matching slot.
    // Only keys queried by this rebuilt probe can produce offers.
    let ops = &layout.ops;
    let mut index: BTreeMap<_, Vec<_>> = fresh
        .iter()
        .map(|(_, n)| {
            let ch = n.children();
            (pair(ch[0], ch[1]), Vec::new())
        })
        .collect();
    for &v in ops {
        let children = g[v].nodes[0].children();
        let left = arms(g, sat, children[0]);
        let right = arms(g, sat, children[1]);
        for &(a, l) in &left {
            for &(b, r) in &right {
                if l.is_none() && r.is_none() {
                    continue;
                }
                let Some(matches) = index.get_mut(&pair(a, b)) else {
                    continue;
                };
                let mut ids = vec![v];
                for id in [l, r].into_iter().flatten() {
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                }
                matches.push((v, ids));
            }
        }
    }
    let covered: HashSet<_> = base.iter().map(|&v| sat.find(v)).collect();
    let mut direct = HashSet::new();
    let mut old_ids = HashSet::new();
    {
        let old_operands: HashSet<_> = base
            .iter()
            .flat_map(|&v| g[v].nodes[0].children().iter().map(|&c| sat.find(c)))
            .collect();
        for (id, n) in fresh {
            if covered.contains(id) {
                direct.extend(
                    n.children()
                        .iter()
                        .copied()
                        .filter(|v| !old_operands.contains(v)),
                );
            }
        }
        old_ids.extend(g.classes().map(|c| sat.find(c.id)));
    }
    let mut offers = BTreeSet::new();

    for (product, n) in fresh {
        let ch = n.children();

        if !matches!(n, L::Mul(_)) || old_ids.contains(product) {
            continue;
        }
        let key = pair(ch[0], ch[1]);
        // Prefer new products that could be built in a second fragment.
        if let Some(matches) = index.get(&key) {
            for (v, ids) in matches {
                // Crossing each opened edge must be a multiplication
                // reassociation. A matching pair through an Add is insufficient.
                if ids
                    .iter()
                    .any(|&x| covered.contains(&sat.find(x)) || !matches!(g[x].nodes[0], L::Mul(_)))
                {
                    continue;
                }
                offers.insert(Offer {
                    priority: 1,
                    reason: "create",
                    anchor: *v,
                    fragment: ids.clone(),
                    evidence: vec![key.0, key.1],
                    requests: None,
                });
            }
        }
    }
    let Layout { uses, ranges, .. } = layout;
    // A direct new operand is necessarily used by a fresh implementation.
    for &r in ops {
        let id = sat.find(r);
        let (l, h) = ranges[&r];
        let parents = uses.get(&r).map(Vec::as_slice).unwrap_or(&[]);
        if l == h
            || !direct.contains(&id)
            || parents.iter().filter(|x| x.1 == h).count() != 1
            || !matches!(g[r].nodes[0], L::Mul(_))
        {
            continue;
        }
        for &(parent, q) in parents {
            if q != h {
                continue;
            }
            {
                // A second parent of equal demand, or a tied consumer of
                // this parent, can keep the maximum alive after the rewrite.
                let high = ranges[&parent].1;
                if covered.contains(&sat.find(parent))
                    || !matches!(g[parent].nodes[0], L::Mul(_))
                    || uses
                        .get(&parent)
                        .into_iter()
                        .flatten()
                        .filter(|x| x.1 == high)
                        .count()
                        != 1
                {
                    continue;
                }
            }
            for &(head, _) in uses.get(&parent).into_iter().flatten() {
                if head == parent
                    || covered.contains(&sat.find(head))
                    || !matches!(g[head].nodes[0], L::Mul(_))
                    || ranges[&head].1 + 1 != ranges[&parent].1
                {
                    continue;
                }
                let ids = vec![head, parent, r];
                offers.insert(Offer {
                    priority: 0,
                    reason: "release",
                    anchor: head,
                    fragment: ids,
                    evidence: vec![id],
                    requests: Some((l, h)),
                });
            }
        }
    }
    // Ignore offers that would require a partial match or add no old class.
    offers.into_iter().find(|o| {
        let ids: BTreeSet<_> = o
            .fragment
            .iter()
            .map(|&v| sat.find(v))
            .filter(|v| !covered.contains(v))
            .collect();
        !ids.is_empty() && ids.len() <= extra
    })
}
fn draw(mut seed: u64, n: usize) -> usize {
    // SplitMix64, fixed by run seed and primary ID. No hash iteration order.
    seed = seed.wrapping_add(0x9e3779b97f4a7c15);
    seed = (seed ^ (seed >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    seed = (seed ^ (seed >> 27)).wrapping_mul(0x94d049bb133111eb);
    (((seed ^ (seed >> 31)) as u128 * n as u128) >> 64) as usize
}

fn saturate(graph: Graph, scope: Vec<Id>, limit: usize, iters: usize) -> (Graph, String) {
    let runner = RunnerLocal::default()
        .with_egraph(graph)
        .with_local_scope(scope)
        .with_iter_limit(iters)
        .with_node_limit(limit)
        .with_time_limit(Duration::from_millis(100))
        .run(&rules::rules());
    (runner.egraph, format!("{:?}", runner.stop_reason))
}

pub(super) fn expand(
    g: &Graph,
    layout: &Layout,
    base: Vec<Id>,
    extra: usize,
) -> Result<(Graph, Vec<Id>, Trace, String), String> {
    let limit = g.total_size() + 2048;
    let clock = Instant::now();
    let (probe, _) = saturate(g.clone(), base.clone(), limit, 2);
    let probe_ns = clock.elapsed().as_nanos();
    let clock = Instant::now();
    let (fresh, generated) = changes(g, &probe);
    let ops = &layout.ops;
    let seed = base[0];
    let mut covered: HashSet<_> = base.iter().map(|&v| probe.find(v)).collect();
    let selected = if extra == 0 {
        None
    } else {
        proposals(g, &probe, &base, layout, &fresh, extra).or_else(|| {
            let s = 3101_u64;
            let mut remote: Vec<_> = ops
                .iter()
                .copied()
                .filter(|&v| !covered.contains(&probe.find(v)))
                .collect();
            let mut reason = "random";
            {
                // Separate the entire new fragment from the primary region
                // by at least one unopened operation (symbols don't connect).
                let mut blocked = covered.clone();
                for &v in ops {
                    for &c in g[v].nodes[0].children() {
                        if covered.contains(&probe.find(v)) {
                            blocked.insert(probe.find(c));
                        }
                        if covered.contains(&probe.find(c)) {
                            blocked.insert(probe.find(v));
                        }
                    }
                }
                let separated: Vec<_> = remote
                    .iter()
                    .copied()
                    .filter(|&v| {
                        if !matches!(g[v].nodes[0], L::Mul(_)) {
                            return false;
                        }
                        let ids = fragment(g, v);
                        ids.len() <= extra
                            && ids[1..].iter().any(|&c| matches!(g[c].nodes[0], L::Mul(_)))
                            && ids.iter().all(|&u| !blocked.contains(&probe.find(u)))
                    })
                    .collect();
                if !separated.is_empty() {
                    remote = separated;
                    reason = "dispersed";
                }
            }
            if remote.is_empty() {
                None
            } else {
                let v = remote[draw(
                    s ^ (usize::from(seed) as u64).wrapping_mul(0x9e3779b97f4a7c15),
                    remote.len(),
                )];
                Some(Offer {
                    priority: 0,
                    reason,
                    anchor: v,
                    fragment: fragment(g, v),
                    evidence: vec![],
                    requests: None,
                })
            }
        })
    };
    let fragment = selected.iter().flat_map(|s| s.fragment.iter().copied());
    let remote = selected
        .as_ref()
        .map(|s| layout.neighbors(s.anchor))
        .transpose()?;
    let extension: Vec<_> = fragment
        .chain(layout.neighbors(seed)?)
        .chain(remote.into_iter().flatten())
        .filter(|&v| covered.insert(probe.find(v)))
        .take(extra)
        .collect();
    let scope: Vec<_> = base.iter().chain(&extension).copied().collect();
    let mut seen = HashSet::new();
    let opened = scope
        .iter()
        .map(|&v| probe.find(v))
        .chain(generated)
        .filter(|v| seen.insert(*v))
        .collect();
    let select_ns = clock.elapsed().as_nanos();
    let clock = Instant::now();
    let (joint, stop) = saturate(probe, opened, limit, 4);
    let trace = Trace {
        reason: selected.map_or("none", |s| s.reason),
        select_ns,
        saturation_ns: probe_ns + clock.elapsed().as_nanos(),
    };
    Ok((joint, scope, trace, stop))
}
