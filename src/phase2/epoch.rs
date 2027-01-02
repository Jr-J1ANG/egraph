use super::*;
use egg::prune;
use std::{collections::BTreeSet, time::Duration};

/// Soft limit for one candidate pool, independent of any process deadline.
pub const DEFAULT_EXTRACT_MS: u64 = 5;

#[derive(Debug)]
pub struct Round {
    pub seed: Id,
    pub scope: Vec<Id>,
    pub before: Vec<Id>,
    pub after: Vec<Id>,
    pub start_cost: f64,
    pub pool_cost: Option<f64>,
    pub end_cost: f64,
    pub end_md: usize,
    pub saturation: String,
    pub stats: Stats,
    pub outcome: String,
    pub merged: usize,
    pub remapped: Vec<(Id, Id)>,
    pub reason: &'static str,
    pub select_ns: u128,
    pub saturation_ns: u128,
}

pub(super) struct Epoch {
    pub graph: Graph,
    pub root: Id,
    pub dag: Dag,
    improved: bool,
    #[cfg(test)]
    pub rounds: Vec<Round>,
}

pub(super) fn compact(g: &Graph, root: Id) -> Result<(Dag, Vec<Id>), String> {
    if !g.clean {
        return Err("expected a clean checkpoint".into());
    }
    let selected = g.classes().map(|c| (c.id, 0)).collect();
    let (dag, info) = materialize(g, root, &selected)?;
    let mut ids = vec![];
    for &v in info.selected_nodes.keys() {
        if g[v].nodes.len() != 1 {
            return Err("checkpoint has multiple implementations".into());
        }
        if matches!(g[v].nodes[0], L::Add(_) | L::Mul(_)) {
            ids.push(v);
        }
    }
    ids.sort_unstable();
    Ok((dag, ids))
}

#[cfg(test)]
pub(super) fn operation_ids(g: &Graph, root: Id) -> Result<Vec<Id>, String> {
    Ok(compact(g, root)?.1)
}

// Reconstruct the survivor map independently by walking corresponding slots.
// Do not infer survivors from numeric ID equality across prune.
fn survivors(
    sat: &Graph,
    info: &ExtractorInfo<L>,
    new: &Graph,
    root: Id,
) -> Result<HashMap<Id, Id>, String> {
    let mut map = HashMap::new();
    let mut todo = vec![(info.root, root)];
    while let Some((v, w)) = todo.pop() {
        if let Some(old) = map.insert(v, w) {
            if old != w {
                return Err("prune split a shared class".into());
            }
            continue;
        }
        let n = &info.selected_nodes[&v].node;
        let m = &new[w].nodes[0];
        if !n.matches(m) {
            return Err("prune changed operator or arity".into());
        }
        todo.extend(
            n.children()
                .iter()
                .zip(m.children())
                .map(|(&a, &b)| (sat.find(a), new.find(b))),
        );
    }
    Ok(map)
}

fn try_commit(
    sat: &Graph,
    root: Id,
    old_outputs: &[Id],
    sol: Solution,
    prices: &CostTable,
    round: &mut Round,
) -> Result<(Graph, Id, Dag, Vec<Id>, HashMap<Id, Id>, regions::Layout), String> {
    if !outputs(sat, root)?
        .iter()
        .map(|&c| sat.find(c))
        .eq(old_outputs.iter().map(|&c| sat.find(c)))
    {
        return Err("saturation changed output slots".into());
    }
    // Only the primary seed counts as covered. Auxiliary nodes may be seeds later.
    let (new, r, pending) = prune(sat, &sol.info, &[round.seed], &round.before);
    let (dag, live) = compact(&new, r)?;
    let a = dag.analyze(prices)?;
    if dag.nodes() != sol.dag.nodes()
        || dag.roots() != sol.dag.roots()
        || a.md != sol.md
        || a.cost != sol.cost
    {
        return Err("post-prune graph verification failed".into());
    }
    let map = survivors(sat, &sol.info, &new, r)?;
    let mut expected = BTreeSet::new();
    let mut remapped = vec![];
    for &id in &round.before {
        let v = sat.find(id);
        if v != sat.find(round.seed)
            && let Some(&w) = map.get(&v)
        {
            expected.insert(w);
            remapped.push((id, w));
        }
    }
    if !expected.iter().copied().eq(pending.iter().copied())
        || pending.iter().any(|v| live.binary_search(v).is_err())
    {
        return Err("coverage remapping disagrees with survivor map".into());
    }
    round.remapped = remapped;
    let layout = regions::Layout::new(&new, r, live)?;
    Ok((new, r, dag, pending, map, layout))
}
// The release build contains one schedule. The test-only policy also
// exercises the same commit, rollback and coverage logic on exhaustive pools.
#[derive(Clone, Copy)]
enum Schedule {
    Spread(Duration),
    #[cfg(test)]
    Reference(usize, Option<usize>),
}

impl Schedule {
    fn open(
        self,
        g: &Graph,
        layout: &regions::Layout,
        seed: Id,
        reduced: bool,
    ) -> Result<(Graph, Vec<Id>, regions::Trace, String), String> {
        let neighbors = layout.neighbors(seed)?;
        match self {
            Self::Spread(_) => {
                let (width, extra) = if reduced { (3, 0) } else { (4, 3) };
                regions::expand(g, layout, neighbors.take(width).collect(), extra)
            }
            #[cfg(test)]
            Self::Reference(width, _) => {
                let scope = neighbors.take(width).collect::<Vec<_>>();
                let runner = egg::RunnerLocal::default()
                    .with_egraph(g.clone())
                    .with_local_scope(scope.clone())
                    .with_iter_limit(4)
                    .with_node_limit(g.total_size() + 2048)
                    .with_time_limit(Duration::from_millis(200))
                    .run(&crate::rules::rules());
                Ok((
                    runner.egraph,
                    scope,
                    regions::Trace {
                        reason: "reference",
                        select_ns: 0,
                        saturation_ns: 0,
                    },
                    format!("{:?}", runner.stop_reason),
                ))
            }
        }
    }
    fn solve(
        self,
        g: &Graph,
        root: Id,
        prices: &CostTable,
        d: usize,
        cost: f64,
    ) -> Result<Report, String> {
        match self {
            Self::Spread(time) => {
                solve_with_reference(g, root, prices, d, None, Strategy::Both, Some(time), cost)
            }
            #[cfg(test)]
            Self::Reference(_, limit) => extract(g, root, prices, d, limit),
        }
    }
}
/// Exhaustive local pools serve as a reference only in the differential tests.
#[cfg(test)]
pub(super) fn epoch(
    graph: Graph,
    root: Id,
    prices: &CostTable,
    d: usize,
    width: usize,
    limit: Option<usize>,
) -> Result<Epoch, String> {
    if width == 0 {
        return Err("invalid epoch width".into());
    }
    sweep(
        graph,
        root,
        prices,
        d,
        &mut iterate::Marks::default(),
        1,
        Schedule::Reference(width, limit),
        |_, _| Ok(()),
    )
}

/// The observer sees the validated incumbent after every visit, including rollbacks.
pub fn optimize(
    graph: Graph,
    root: Id,
    prices: &CostTable,
    d: usize,
    observe: impl FnMut(usize, &Dag, &Round) -> Result<(), String>,
) -> Result<Dag, String> {
    optimize_with_limit(
        graph,
        root,
        prices,
        d,
        Duration::from_millis(DEFAULT_EXTRACT_MS),
        observe,
    )
}

/// Apply a per-pool extraction limit. Saturation and the outer deadline are independent.
/// Count `round.stats.truncated` over all observer calls, including rollbacks.
pub fn optimize_with_limit(
    mut graph: Graph,
    mut root: Id,
    prices: &CostTable,
    d: usize,
    time: Duration,
    mut observe: impl FnMut(usize, &Dag, &Round) -> Result<(), String>,
) -> Result<Dag, String> {
    let mut marks = iterate::Marks::default();
    const PASSES: usize = 4;
    for pass in 1..=PASSES {
        let step = sweep(
            graph,
            root,
            prices,
            d,
            &mut marks,
            pass,
            Schedule::Spread(time),
            |dag, r| observe(pass, dag, r),
        )?;
        if !step.improved || pass == PASSES {
            return Ok(step.dag);
        }
        (graph, root) = (step.graph, step.root);
    }
    unreachable!()
}

fn sweep(
    mut graph: Graph,
    mut root: Id,
    prices: &CostTable,
    d: usize,
    marks: &mut iterate::Marks,
    pass: usize,
    schedule: Schedule,
    mut observe: impl FnMut(&Dag, &Round) -> Result<(), String>,
) -> Result<Epoch, String> {
    if d > prices.config().max_depth {
        return Err("invalid epoch budget".into());
    }
    let (mut dag, mut pending) = compact(&graph, root)?;
    let start = dag.analyze(prices)?;
    if start.md > d {
        return Err("infeasible checkpoint".into());
    }
    // Keep all live operations, including those excluded from this pass.
    let mut layout = regions::Layout::new(&graph, root, pending.clone())?;
    if pass > 1 {
        pending.retain(|x| marks.affected.contains(x));
    }
    let mut cost = start.cost;
    let mut md = start.md;
    let mut improved = false;
    #[cfg(test)]
    let mut rounds = vec![];
    while let Some(&seed) = pending.first() {
        let mut change = None;
        let reduce = marks.cut.contains(&seed);
        let (sat, scope, trace, saturation) = schedule.open(&graph, &layout, seed, reduce)?;

        let canonical: HashSet<_> = graph.classes().map(|c| sat.find(c.id)).collect();
        let mut round = Round {
            seed,
            scope,
            before: pending.clone(),
            after: vec![],
            start_cost: cost,
            pool_cost: None,
            end_cost: cost,
            end_md: md,
            saturation,
            reason: trace.reason,
            select_ns: trace.select_ns,
            saturation_ns: trace.saturation_ns,
            stats: Stats::default(),

            outcome: String::new(),
            merged: graph.number_of_classes() - canonical.len(),
            remapped: vec![],
        };
        pending.remove(0);
        match schedule.solve(&sat, root, prices, d, cost) {
            Err(e) => round.outcome = format!("rejected: {e}"),
            Ok(Report { best, stats }) => {
                round.stats = stats;
                round.pool_cost = best.as_ref().map(|s| s.cost);
                match best {
                    None => {
                        round.outcome = if round.stats.truncated {
                            "limit"
                        } else {
                            "infeasible"
                        }
                        .into()
                    }
                    Some(sol) if sol.cost >= cost => round.outcome = "no improvement".into(),
                    Some(sol) => {
                        let next = sol.cost;
                        let next_md = sol.md;
                        match try_commit(
                            &sat,
                            root,
                            outputs(&graph, root)?,
                            sol,
                            prices,
                            &mut round,
                        ) {
                            Err(e) => round.outcome = format!("rejected: {e}"),
                            Ok((new, r, chosen, remaining, map, next_layout)) => {
                                let old = iterate::Image::read(&graph, root)?;
                                let image = iterate::Image::read(&new, r)?;
                                let mapping = old
                                    .nodes
                                    .iter()
                                    .filter_map(|(v, _)| map.get(&sat.find(*v)).map(|&j| (*v, j)))
                                    .collect();
                                change = Some(iterate::Delta::between(&old, image, mapping));
                                (graph, root, dag, pending, layout) =
                                    (new, r, chosen, remaining, next_layout);
                                cost = next;
                                md = next_md;
                                improved = true;
                                round.outcome = "committed".into();
                            }
                        }
                    }
                }
            }
        }
        if pending.len() >= round.before.len() {
            return Err("coverage stalled".into());
        }
        marks.record(seed, &round.scope, round.stats.truncated, change);
        round.after = pending.clone();
        round.end_cost = cost;
        round.end_md = md;

        observe(&dag, &round)?;
        #[cfg(test)]
        if matches!(schedule, Schedule::Reference(..)) {
            rounds.push(round);
        }
    }
    Ok(Epoch {
        graph,
        root,
        dag,
        improved,
        #[cfg(test)]
        rounds,
    })
}
