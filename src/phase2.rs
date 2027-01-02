//! Phase 2 uses local saturation and reverse-demand extraction.
//! Each live canonical class has one implementation. A cyclic union of alternatives
//! is rejected even when some selections would be acyclic.
use crate::{
    dag::{Dag, DagKey},
    lang::FheLang as L,
};
use egg::{EGraph, ExtractorInfo, Id, Language, SelectedNode};
use fhe_cost_model::CostTable;
use std::collections::{HashMap, HashSet};

#[cfg(test)]
mod beam;
mod bound;
mod epoch;
#[cfg(test)]
mod frozen;
mod iterate;
mod memo;
mod regions;
#[cfg(test)]
mod tests;
pub use epoch::{DEFAULT_EXTRACT_MS, Round, optimize, optimize_with_limit};
#[cfg(test)]
use epoch::{epoch, operation_ids};
type Graph = EGraph<L, ()>;

/// Strategies for a fixed pool. No mode uses an external DAG as a cutoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strategy {
    Dfs,
    Merge,
    Bound,
    Both,
    #[cfg(test)]
    Beam(usize),
}

pub struct Solution {
    pub dag: Dag,
    pub info: ExtractorInfo<L>,
    pub cost: f64,
    pub md: usize,
}
#[derive(Debug, Default)]
pub struct Stats {
    pub decisions: usize,
    pub depth_rejects: usize,
    pub leaves: usize,
    pub choices: usize,
    pub truncated: bool,
    pub timed_out: bool,
    pub decision_cut: bool,
    pub width_drops: usize,
    pub peak_beam: usize,
    pub probes: usize,
    pub merged: usize,
    pub reopened: usize,
    pub entries: usize,
    pub skipped: usize,
    pub bound_checks: usize,
    pub pruned: usize,
    pub peak_stack: usize,
    pub first_ns: Option<u128>,
    pub improved_ns: Option<u128>,
    pub best_ns: Option<u128>,
    pub search_ns: u128,
}
pub struct Report {
    pub best: Option<Solution>,
    pub stats: Stats,
}

fn outputs(g: &Graph, root: Id) -> Result<&[Id], String> {
    match &g[g.find(root)].nodes[..] {
        [L::Outputs(v)] if !v.is_empty() => Ok(v),
        _ => Err("expected one ordered nonempty Outputs node".into()),
    }
}

struct Choice {
    index: usize,
    // Dense positions of distinct children. The original node retains both slots.
    children: Vec<usize>,
    mul: bool,
    depth: usize,
}

struct Pool {
    ids: Vec<Id>,
    choices: Vec<Vec<Choice>>,
    slots: Vec<usize>,
}

impl Pool {
    fn new(g: &Graph, root: Id) -> Result<Self, String> {
        if !g.clean {
            return Err("rebuild the candidate pool first".into());
        }
        let slots = outputs(g, root)?;
        let mut ids = Vec::new();
        let mut done = HashSet::new();
        let mut path = HashSet::new();
        let mut stack: Vec<_> = slots.iter().map(|&id| (g.find(id), false)).collect();
        while let Some((v, exit)) = stack.pop() {
            if done.contains(&v) {
                continue;
            }
            if exit {
                path.remove(&v);
                done.insert(v);
                ids.push(v);
                continue;
            }
            if !path.insert(v) {
                return Err("cyclic candidate union".into());
            }
            stack.push((v, true));
            for node in &g[v].nodes {
                if !matches!(node, L::Symbol(_) | L::Add(_) | L::Mul(_)) {
                    return Err("unsupported node in arithmetic pool".into());
                }
                for &child in node.children() {
                    stack.push((g.find(child), false));
                }
            }
        }
        // Process inputs last in reverse order. MD is the largest input request.
        ids.sort_by_key(|&v| !g[v].nodes.iter().all(|n| matches!(n, L::Symbol(_))));
        Self::compile(ids, slots, |v| &g[v].nodes, |v| g.find(v))
    }

    // Preserve the frozen topological order and the original e-node indices.
    fn compile<'a>(
        ids: Vec<Id>,
        slots: &[Id],
        row_for: impl Fn(Id) -> &'a [L],
        canonical: impl Fn(Id) -> Id,
    ) -> Result<Self, String> {
        let pos: HashMap<_, _> = ids.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        if pos.len() != ids.len() || slots.is_empty() {
            return Err("duplicate class or missing outputs".into());
        }
        let mut choices: Vec<Vec<Choice>> = vec![];
        for &v in &ids {
            let mut row = vec![];
            for (index, n) in row_for(v).iter().enumerate() {
                if !matches!(n, L::Add(_) | L::Mul(_) | L::Symbol(_)) {
                    return Err("invalid arithmetic node".into());
                }
                let mul = matches!(n, L::Mul(_));
                let mut children: Vec<_> = n
                    .children()
                    .iter()
                    .map(|&c| pos.get(&canonical(c)).copied().ok_or("missing child"))
                    .collect::<Result<_, _>>()?;
                if children.iter().any(|&i| i >= choices.len()) {
                    return Err("non-topological candidate".into());
                }
                children.dedup();
                let depth = children
                    .iter()
                    .map(|&j| choices[j][0].depth)
                    .max()
                    .unwrap_or(0)
                    + usize::from(mul);
                row.push(Choice {
                    index,
                    children,
                    mul,
                    depth,
                });
            }
            if row.is_empty() {
                return Err("empty e-class".into());
            }
            row.sort_by_key(|c| c.depth);
            choices.push(row);
        }
        Ok(Self {
            ids,
            choices,
            slots: slots
                .iter()
                .map(|&v| pos.get(&canonical(v)).copied().ok_or("missing output"))
                .collect::<Result<_, _>>()?,
        })
    }
}

// Independent root-first reconstruction checks membership, both operand slots,
// sharing and output order before prune. The indices belong only to g.
fn materialize(
    g: &Graph,
    root: Id,
    selected: &HashMap<Id, usize>,
) -> Result<(Dag, ExtractorInfo<L>), String> {
    let root = g.find(root);
    let slots = outputs(g, root)?;
    let mut info = ExtractorInfo {
        root,
        selected_nodes: Default::default(),
    };
    info.selected_nodes.insert(
        root,
        SelectedNode {
            node_index: 0,
            node: g[root].nodes[0].clone(),
        },
    );
    let mut nodes = vec![];
    let mut map = HashMap::new();
    let mut stack: Vec<_> = slots.iter().rev().map(|&id| (g.find(id), false)).collect();
    while let Some((v, exit)) = stack.pop() {
        if map.contains_key(&v) {
            continue;
        }
        let index = *selected.get(&v).ok_or("missing selected child")?;
        let n = g[v].nodes.get(index).ok_or("invalid node index")?;
        if !exit {
            if info
                .selected_nodes
                .insert(
                    v,
                    SelectedNode {
                        node_index: index,
                        node: n.clone(),
                    },
                )
                .is_some()
            {
                return Err("cycle in selection".into());
            }
            stack.push((v, true));
            for &c in n.children().iter().rev() {
                stack.push((g.find(c), false));
            }
            continue;
        }
        let at = |c: Id| map[&g.find(c)];
        let key = match *n {
            L::Symbol(s) => DagKey::Symbol(s.to_string()),
            L::Add([a, b]) => DagKey::Add(at(a), at(b)),
            L::Mul([a, b]) => DagKey::Mul(at(a), at(b)),
            _ => return Err("non-arithmetic selection".into()),
        };
        map.insert(v, nodes.len());
        nodes.push(key);
    }
    let roots = slots.iter().map(|&id| map[&g.find(id)]).collect();
    Ok((Dag::from_parts(nodes, roots), info))
}

#[derive(Clone)]
struct State {
    next: usize,
    pending: Vec<Option<(usize, usize)>>,
    selected: Vec<Option<usize>>,
    mul: Vec<usize>,
    align: Vec<usize>,
    md: usize,
}
impl State {
    fn initial(pool: &Pool, k: usize) -> Self {
        let n = pool.ids.len();
        let mut initial = State {
            next: n,
            pending: vec![None; n],
            selected: vec![None; n],
            mul: vec![0; k],
            align: vec![0; k],
            md: 0,
        };
        for &i in &pool.slots {
            initial.send(i, 0);
        }

        initial
    }
    fn send(&mut self, i: usize, q: usize) {
        let (l, h) = self.pending[i].unwrap_or((q, q));
        self.pending[i] = Some((l.min(q), h.max(q)));
    }
    fn take(&mut self, i: usize, c: &Choice, l: usize, h: usize) {
        self.selected[i] = Some(c.index);
        for n in &mut self.align[l..h] {
            *n += 1;
        }
        if c.mul {
            self.mul[h] += 1;
        }
        if c.children.is_empty() {
            self.md = self.md.max(h);
        }
        for &j in &c.children {
            self.send(j, h + usize::from(c.mul));
        }
    }
}

/// Unmerged DFS. None means exhaustive. A decision limit never certifies
/// infeasibility or optimality when the traversal is interrupted.
pub fn extract(
    g: &Graph,
    root: Id,
    prices: &CostTable,
    d: usize,
    limit: Option<usize>,
) -> Result<Report, String> {
    solve(g, root, prices, d, limit, Strategy::Dfs)
}

/// Identical candidate semantics to extract. Cache dominance only when integer
/// prefix and final prices are provably representable without rounding.
pub fn extract_merged(
    g: &Graph,
    root: Id,
    prices: &CostTable,
    d: usize,
    limit: Option<usize>,
) -> Result<Report, String> {
    solve(g, root, prices, d, limit, Strategy::Merge)
}

type Winner = Option<(f64, State)>;
struct Progress {
    start: std::time::Instant,
    time: Option<std::time::Duration>,
    limit: Option<usize>,
    old: f64,
    winner: Winner,
    stats: Stats,
}
impl Progress {
    fn expired(&mut self) -> bool {
        if self.time.is_some_and(|t| self.start.elapsed() >= t) {
            self.stats.timed_out = true;
            self.stats.truncated = true;
            return true;
        }
        false
    }

    fn decision(&mut self) -> bool {
        if self.limit.is_some_and(|cap| self.stats.decisions >= cap) {
            self.stats.decision_cut = true;
            self.stats.truncated = true;
            return false;
        }
        if self.stats.decisions % 32 == 0 && self.expired() {
            return false;
        }
        self.stats.decisions += 1;
        true
    }

    fn leaf(&mut self, prices: &CostTable, s: State) -> Result<bool, String> {
        let cost = prices.score(&s.mul, &s.align).map_err(|e| e.to_string())?;
        let better = self
            .winner
            .as_ref()
            .is_none_or(|(price, w)| (cost, s.md) < (*price, w.md));
        // In timed mode the completed score itself must precede the deadline.
        if better || self.time.is_some() {
            let elapsed = self.start.elapsed();
            if self.time.is_some_and(|t| elapsed >= t) {
                self.stats.truncated = true;
                self.stats.timed_out = true;
                return Ok(false);
            }
            if better {
                let ns = elapsed.as_nanos();
                self.stats.first_ns.get_or_insert(ns);
                if cost < self.old {
                    self.stats.improved_ns.get_or_insert(ns);
                }
                self.stats.best_ns = Some(ns);
                self.winner = Some((cost, s));
            }
        }
        self.stats.leaves += 1;
        Ok(true)
    }
}

fn search(
    pool: &Pool,
    prices: &CostTable,
    d: usize,
    limit: Option<usize>,
    strategy: Strategy,
    old: f64,
    time: Option<std::time::Duration>,
) -> Result<(Winner, Stats), String> {
    let start = std::time::Instant::now();
    if d > prices.config().max_depth {
        return Err("D exceeds price coverage".into());
    }
    // D limits the available bands. A feasible leaf may still land in a
    // lower band, in which case the entire graph is repriced there.
    let prices = prices.for_depth(d);
    let mut progress = Progress {
        start,
        time,
        limit,
        old,
        winner: None,
        stats: Stats {
            choices: pool.choices.iter().filter(|r| r.len() > 1).count(),
            ..Default::default()
        },
    };
    match strategy {
        #[cfg(test)]
        Strategy::Beam(width) => {
            if prices.bands(0).count() != 1 {
                return Err("test-only beam requires fixed prices".into());
            }
            beam::run(pool, prices, d, width, &mut progress)?
        }
        _ => dfs(pool, prices, d, strategy, &mut progress)?,
    }
    progress.stats.search_ns = start.elapsed().as_nanos();
    Ok((progress.winner, progress.stats))
}

fn dfs(
    pool: &Pool,
    prices: &CostTable,
    d: usize,
    strategy: Strategy,
    p: &mut Progress,
) -> Result<(), String> {
    let k = prices.config().max_depth;
    let n = pool.ids.len();
    // Even the shallowest possible realization needs this depth. EVA row
    // prices increase with N, so this band is safe for every partial bound.
    let min_md = pool
        .slots
        .iter()
        .map(|&i| pool.choices[i][0].depth)
        .max()
        .unwrap_or(0);
    let floor_prices = prices.for_depth(min_md);
    let mut memo = if matches!(strategy, Strategy::Merge | Strategy::Both) {
        Some(memo::Memo::new(n, prices, d, min_md)?)
    } else {
        None
    };
    let mut bound = if matches!(strategy, Strategy::Bound | Strategy::Both) {
        if memo.is_none() {
            memo::ensure_exact(n, prices, d)?;
        }
        Some(bound::Floor::new(n, floor_prices, d))
    } else {
        None
    };
    let initial = State::initial(pool, k);
    let mut stack = vec![initial];
    p.stats.peak_stack = 1;
    'dfs: while let Some(mut s) = stack.pop() {
        if p.expired() {
            break;
        }
        // Test only deferred siblings. Follow the first path straight to a
        // feasible witness without paying for an estimate at every forced step.
        if let (Some(floor), Some((cost, w))) = (&mut bound, &p.winner) {
            p.stats.bound_checks += 1;
            if floor.estimate(pool, floor_prices, &s)? >= (*cost, w.md) {
                p.stats.pruned += 1;
                continue;
            }
        }
        while s.next > 0 {
            s.next -= 1;
            let i = s.next;
            let Some((l, h)) = s.pending[i] else {
                continue;
            };
            let row = &pool.choices[i];
            let feasible = row.partition_point(|c| c.depth <= d - h);
            if feasible > 1
                && let Some(m) = memo.as_mut()
                && m.dominated(&s, prices, &mut p.stats)?
            {
                continue 'dfs;
            }
            if !p.decision() {
                break 'dfs;
            }
            s.pending[i] = None;
            // depth(c) = delta + max F_min(child). The choice must satisfy
            // every child's request, including any newly active shared value.
            p.stats.depth_rejects += row.len() - feasible;
            if feasible == 0 {
                continue 'dfs;
            }
            for c in row[1..feasible].iter().rev() {
                if stack.len() % 32 == 31 && p.expired() {
                    break 'dfs;
                }
                let mut fork = s.clone();
                fork.take(i, c, l, h);
                stack.push(fork);
            }
            p.stats.peak_stack = p.stats.peak_stack.max(stack.len() + 1);
            s.take(i, &row[0], l, h);
        }
        if !p.leaf(prices, s)? {
            break;
        }
    }
    Ok(())
}

/// Opt-in search policy for the experimental single-implementation extractor.
pub fn solve(
    g: &Graph,
    root: Id,
    prices: &CostTable,
    d: usize,
    limit: Option<usize>,
    strategy: Strategy,
) -> Result<Report, String> {
    solve_budgeted(g, root, prices, d, limit, strategy, None)
}

pub fn solve_budgeted(
    g: &Graph,
    root: Id,
    prices: &CostTable,
    d: usize,
    limit: Option<usize>,
    strategy: Strategy,
    time: Option<std::time::Duration>,
) -> Result<Report, String> {
    solve_with_reference(g, root, prices, d, limit, strategy, time, f64::NEG_INFINITY)
}

fn solve_with_reference(
    g: &Graph,
    root: Id,
    prices: &CostTable,
    d: usize,
    limit: Option<usize>,
    strategy: Strategy,
    time: Option<std::time::Duration>,
    old: f64,
) -> Result<Report, String> {
    let pool = Pool::new(g, root)?;
    let (winner, stats) = search(&pool, prices, d, limit, strategy, old, time)?;
    let best = if let Some((cost, w)) = winner {
        let selected = pool
            .ids
            .iter()
            .zip(w.selected)
            .filter_map(|(&v, j)| j.map(|j| (v, j)))
            .collect();
        let (dag, info) = materialize(g, root, &selected)?;
        let a = dag.analyze(prices)?;
        if a.md != w.md || a.md > d || a.cost != cost || a.mul != w.mul || a.switches != w.align {
            return Err("reverse demand and full-DAG verification disagree".into());
        }
        Some(Solution {
            dag,
            info,
            cost,
            md: a.md,
        })
    } else {
        None
    };
    Ok(Report { best, stats })
}
