use super::*;
use crate::pricing::Analysis;
use egg::{RecExpr, RunnerLocal};
use fhe_cost_model::{Alignment, Analytical, TableConfig};
use std::collections::{BTreeMap, BTreeSet};

const N: usize = 16384;
fn prices(zero: bool) -> CostTable {
    let mut c = TableConfig::new(N, 1, 12);
    if zero {
        c.alignment = Alignment::ZeroCopy;
    }
    CostTable::analytical(c, Analytical::default()).unwrap()
}
fn raw(text: &str) -> (Graph, Id, Dag) {
    let expr = text.parse::<RecExpr<L>>().unwrap();
    let mut g = Graph::default();
    let r = g.add_expr(&expr);
    g.rebuild();
    (g, r, Dag::from_recexpr(&expr))
}
fn equate(g: &mut Graph, lhs: &str, rhs: &str) {
    let a = g.add_expr(&lhs.parse().unwrap());
    let b = g.add_expr(&rhs.parse().unwrap());
    g.union(a, b);
    g.rebuild();
}

// Exact expansion with multiplicity, suitable only for tiny test graphs.
type Poly = Vec<Vec<String>>;
fn meaning(dag: &Dag) -> Vec<Poly> {
    let mut values: Vec<Poly> = vec![];
    for node in dag.nodes() {
        let mut p = match *node {
            DagKey::Symbol(ref s) => vec![vec![s.clone()]],
            DagKey::Add(a, b) => [values[a].clone(), values[b].clone()].concat(),
            DagKey::Mul(a, b) => {
                let mut terms = vec![];
                for x in &values[a] {
                    for y in &values[b] {
                        let mut m = [x.clone(), y.clone()].concat();
                        m.sort();
                        terms.push(m);
                    }
                }
                terms
            }
            _ => panic!(),
        };
        p.sort();
        values.push(p);
    }
    dag.roots().iter().map(|&i| values[i].clone()).collect()
}

// Oracle: a mixed-radix Cartesian product over ALL classes, including dead
// alternatives. No F_min, reverse transitions, or search materializer here.
fn realize(g: &Graph, root: Id, pick: &BTreeMap<Id, usize>) -> (Dag, Vec<Id>) {
    fn visit(
        g: &Graph,
        v: Id,
        pick: &BTreeMap<Id, usize>,
        memo: &mut HashMap<Id, Id>,
        expr: &mut RecExpr<L>,
        ids: &mut Vec<Id>,
    ) -> Id {
        let v = g.find(v);
        if let Some(&id) = memo.get(&v) {
            return id;
        }
        let mut n = g[v].nodes[pick[&v]].clone();
        n.update_children(|c| visit(g, c, pick, memo, expr, ids));
        ids.push(v);
        let id = expr.add(n);
        memo.insert(v, id);
        id
    }
    let mut expr = RecExpr::default();
    let mut ids = vec![];
    visit(g, root, pick, &mut HashMap::new(), &mut expr, &mut ids);
    assert_eq!(ids.pop(), Some(g.find(root)));
    let dag = Dag::from_recexpr(&expr);
    assert_eq!(ids.len(), dag.nodes().len());
    (dag, ids)
}

type Selection = Vec<Option<usize>>;
type Frontier = Vec<(usize, usize, usize)>;
type Residual = BTreeSet<(Selection, u64, usize)>;
#[derive(Default)]
struct Audit {
    // (position, pending requests) -> prefix -> all feasible continuations
    cuts: BTreeMap<(usize, Frontier), BTreeMap<Selection, Residual>>,
}
impl Audit {
    // Reconstruct the frontier from the full-DAG consumer list across the cut.
    // This is independent of State::send and State::take.
    fn record(
        &mut self,
        order: &[Id],
        ids: &[Id],
        pick: &BTreeMap<Id, usize>,
        dag: &Dag,
        a: &Analysis,
        p: &CostTable,
    ) {
        let pos: HashMap<_, _> = order.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let mut plan = vec![None; order.len()];
        for &v in ids {
            plan[pos[&v]] = Some(pick[&v]);
        }
        for cut in 1..order.len() {
            let mut s = vec![];
            let mut fee = 0.;
            let mut depth = 0;
            for (id, &v) in ids.iter().enumerate() {
                let i = pos[&v];
                if i >= cut {
                    continue;
                }
                let t = &a.nodes[id];
                let (l, h) = t.demands.range().unwrap();
                fee += p.alignment_cost(l, h).unwrap();
                match dag.nodes()[id] {
                    DagKey::Mul(..) => fee += p.mul_cost(h + 1).unwrap(),
                    DagKey::Symbol(_) => depth = depth.max(h),
                    _ => (),
                }
                let mut q = vec![0; t.exports.len()];
                for c in &t.consumers {
                    if pos[&ids[c.parent]] >= cut {
                        q.push(
                            a.nodes[c.parent].demands.range().unwrap().1
                                + usize::from(matches!(dag.nodes()[c.parent], DagKey::Mul(..))),
                        );
                    }
                }
                if !q.is_empty() {
                    s.push((i, *q.iter().min().unwrap(), *q.iter().max().unwrap()));
                }
            }
            s.sort();
            self.cuts
                .entry((cut, s))
                .or_default()
                .entry(plan[cut..].to_vec())
                .or_default()
                .insert((plan[..cut].to_vec(), fee as u64, depth));
        }
    }
    fn check(self) -> (usize, usize, usize) {
        let mut seen = 0;
        let mut redundant = 0;
        let mut high_only = BTreeMap::new();
        let mut collisions = 0;
        for ((i, s), prefixes) in self.cuts {
            seen += prefixes.len();
            redundant += prefixes.len() - 1;
            let first = prefixes.values().next().unwrap();
            for other in prefixes.values() {
                assert_eq!(other, first, "different suffixes at {i} {s:?}");
            }
            let key = (i, s.iter().map(|&(j, _, h)| (j, h)).collect::<Vec<_>>());
            if let Some(prior) = high_only.insert(key, first.clone()) {
                if prior != *first {
                    collisions += 1;
                }
            }
        }
        (seen, redundant, collisions)
    }
}

#[derive(Default, Debug)]
struct Counts {
    assignments: usize,
    feasible: usize,
    leaves: usize,
    prefixes: usize,
    redundant: usize,
    high_only: usize,
    bound_cuts: usize,
}

// Independent structure-only enumeration. Each branch chooses a node for
// the first unresolved reachable class. Inactive classes cannot affect the DAG.
fn active_picks(g: &Graph, root: Id) -> Vec<BTreeMap<Id, usize>> {
    let mut stack = vec![(BTreeMap::new(), vec![root])];
    let mut all = vec![];
    while let Some((pick, mut unresolved)) = stack.pop() {
        let Some(v) = unresolved.pop() else {
            all.push(pick);
            continue;
        };
        let v = g.find(v);
        if pick.contains_key(&v) {
            stack.push((pick, unresolved));
            continue;
        }
        for (j, n) in g[v].nodes.iter().enumerate() {
            let mut next = pick.clone();
            next.insert(v, j);
            let mut todo = unresolved.clone();
            todo.extend_from_slice(n.children());
            stack.push((next, todo));
        }
    }
    all
}

// Compare every cut of each feasible witness against its independently
// reconstructed full DAG, including cuts skipped by the real traversal.
fn check_bounds(
    pool: &Pool,
    pick: &BTreeMap<Id, usize>,
    p: &CostTable,
    d: usize,
    a: &Analysis,
) -> usize {
    memo::ensure_exact(pool.ids.len(), p, d).unwrap();
    let mut floor = bound::Floor::new(pool.ids.len(), p, d);
    let mut s = State::initial(pool, p.config().max_depth);
    loop {
        let (cost, md) = floor.estimate(pool, p, &s).unwrap();
        assert!(
            cost <= a.cost && md <= a.md,
            "cut {}: {cost} {md} vs {} {}",
            s.next,
            a.cost,
            a.md
        );
        if s.next == 0 {
            assert_eq!((cost, md), (a.cost, a.md));
            return pool.ids.len() + 1;
        }
        s.next -= 1;
        let i = s.next;
        if let Some((l, h)) = s.pending[i].take() {
            let c = pool.choices[i]
                .iter()
                .find(|c| c.index == pick[&pool.ids[i]])
                .unwrap();
            s.take(i, c, l, h);
        }
    }
}

fn check(g: &Graph, root: Id, original: &Dag, d: usize, zero: bool, tot: &mut Counts) -> Vec<u64> {
    let p = prices(zero);
    let expected = meaning(original);
    let active = active_picks(g, root);
    let count = g
        .classes()
        .fold(1usize, |n, c| n.saturating_mul(c.nodes.len()));
    let picks: Vec<BTreeMap<Id, usize>> = if count <= 4096 {
        (0..count)
            .map(|mut x| {
                g.classes()
                    .map(|c| {
                        let j = x % c.nodes.len();
                        x /= c.nodes.len();
                        (c.id, j)
                    })
                    .collect()
            })
            .collect()
    } else {
        println!("Cartesian={count}, active-only={}", active.len());
        active.clone()
    };
    let mut observed = BTreeSet::new();
    let mut best = None;
    let mut costs = vec![];
    let mut audit = Audit::default();
    let mut live = BTreeSet::new();
    // Only the cut audit needs the production order. The oracle itself does not.
    let pool = Pool::new(g, root).unwrap();
    for pick in picks {
        let (dag, ids) = realize(g, root, &pick);
        let mut used: BTreeMap<_, _> = ids.iter().map(|v| (*v, pick[v])).collect();
        used.insert(g.find(root), 0);
        observed.insert(used);
        assert_eq!(meaning(&dag), expected);
        let a = dag.analyze(&p).unwrap();
        tot.assignments += 1;
        if a.md > d {
            continue;
        }
        tot.feasible += 1;
        live.insert(ids.iter().map(|v| (*v, pick[v])).collect::<Vec<_>>());
        let score = (a.cost as u64, a.md);
        costs.push(score.0 / N as u64);
        best = Some(best.map_or(score, |old| score.min(old)));
        tot.bound_cuts += check_bounds(&pool, &pick, &p, d, &a);
        audit.record(&pool.ids, &ids, &pick, &dag, &a, &p);
    }
    assert_eq!(observed, active.into_iter().collect());
    let (seen, duplicates, bad) = audit.check();
    tot.prefixes += seen;
    tot.redundant += duplicates;
    tot.high_only += bad;
    let r = extract(g, root, &p, d, None).unwrap();
    assert!(!r.stats.truncated);
    assert_eq!(r.stats.leaves, live.len());
    tot.leaves += r.stats.leaves;
    let found = r.best.map(|w| {
        assert_eq!(meaning(&w.dag), expected);
        assert_eq!(w.dag.stats().md, w.md);
        assert_eq!(w.dag.analyze(&p).unwrap().cost, w.cost);
        (w.cost as u64, w.md)
    });
    assert_eq!(best, found, "D={d} zero={zero}");
    let merged = extract_merged(g, root, &p, d, None).unwrap();
    assert!(!merged.stats.truncated);
    assert!(merged.stats.decisions <= r.stats.decisions);
    assert_eq!(
        merged.stats.probes,
        merged.stats.merged + merged.stats.entries + merged.stats.reopened + merged.stats.skipped
    );
    let score = merged.best.map(|w| {
        assert_eq!(meaning(&w.dag), expected);
        (w.cost as u64, w.md)
    });
    assert_eq!(score, best, "merged D={d} zero={zero}");
    for mode in [Strategy::Bound, Strategy::Both] {
        let x = solve(g, root, &p, d, None, mode).unwrap();
        assert!(!x.stats.truncated && x.stats.decisions <= r.stats.decisions);
        assert!(x.stats.pruned <= x.stats.bound_checks);
        assert_eq!(
            x.best.map(|w| {
                assert_eq!(meaning(&w.dag), expected);
                (w.cost as u64, w.md)
            }),
            best,
            "{mode:?} D={d} zero={zero}"
        );
    }
    for width in [1, usize::MAX] {
        let x = solve(g, root, &p, d, None, Strategy::Beam(width)).unwrap();
        assert!(x.stats.peak_beam <= width);
        assert_eq!(x.stats.truncated, x.stats.width_drops > 0);
        let score = x.best.map(|w| {
            assert_eq!(meaning(&w.dag), expected);
            (w.cost as u64, w.md)
        });
        assert_eq!(score.is_some(), best.is_some());
        assert!(score >= best);
        if width == usize::MAX || !x.stats.truncated {
            assert_eq!(score, best);
        }
    }
    if original.stats().md <= d {
        let file = frozen::encode(g, root, original, &p, d, &[], "test").unwrap();
        let snapshot = frozen::Frozen::parse(&file).unwrap();
        for mode in [false, true] {
            let result = snapshot.replay(mode, None).unwrap();
            assert_eq!(
                result.stats.decisions,
                if mode {
                    merged.stats.decisions
                } else {
                    r.stats.decisions
                }
            );
            assert_eq!(
                result.best.map(|(cost, md, dag)| {
                    assert_eq!(meaning(&dag), expected);
                    (cost as u64, md)
                }),
                best
            );
        }
    }
    costs.sort();
    costs
}

const JOINT: &str = "(outputs (* (* a c) b) (* (* a d) b))";
#[test]
fn joint_and_outside() {
    let (mut g, r, src) = raw(JOINT);
    equate(&mut g, "(* (* a c) b)", "(* (* a b) c)");
    equate(&mut g, "(* (* a d) b)", "(* (* a b) d)");
    let mut tot = Counts::default();
    for zero in [false, true] {
        assert!(check(&g, r, &src, 1, zero, &mut tot).is_empty());
        let scores = check(&g, r, &src, 2, zero, &mut tot);
        println!("joint D=2 zero={zero} sorted costs/N={scores:?}");
        assert_eq!(
            scores,
            if zero {
                vec![564, 820, 820, 820]
            } else {
                vec![564, 820, 828, 828]
            }
        );
    }
    let (mut g, r, src) = raw("(outputs (* a b) (* (* (* a b) c) d))");
    equate(&mut g, "(* (* (* a b) c) d)", "(* (* a b) (* c d))");
    for zero in [false, true] {
        for d in 1..=3 {
            let scores = check(&g, r, &src, d, zero, &mut tot);
            println!("outside D={d} zero={zero} costs/N={scores:?}");
            if !zero && d == 3 {
                assert_eq!(scores, vec![670, 800]);
            }
        }
    }
}

#[test]
fn endpoints_and_repeated_slots() {
    let (mut g, r, src) =
        raw("(outputs (* (* a b) c) (* (* a a) (* b b)) (* (* c c) (* d d)) a a)");
    equate(&mut g, "(* (* a b) c)", "(* a (* b c))");
    let mut tot = Counts::default();
    let fees = check(&g, r, &src, 2, false, &mut tot);
    println!("max-only witness costs/N={fees:?} {tot:?}");
    assert_eq!(fees[1] - fees[0], 8);
    assert!(tot.high_only > 0);
    let (g, r, src) = raw("(outputs a (+ a a) a)");
    assert_eq!(check(&g, r, &src, 0, false, &mut tot), vec![0]);
    let (g, r, src) = raw("(outputs (* (* (* (* (* (* a b) b) b) b) b) b) a)");
    assert!(check(&g, r, &src, 5, false, &mut tot).is_empty());
    assert_eq!(check(&g, r, &src, 6, false, &mut tot).len(), 1);
}

#[test]
fn seeded_pools() {
    let mut all = Counts::default();
    // Six independent switches change operands, output visibility and consumers.
    // Extra inactive choices deliberately exercise Cartesian duplicates.
    for seed in 0..64 {
        let b = if seed & 1 == 0 { "b" } else { "a" };
        let c = if seed & 2 == 0 { "c" } else { "(+ c d)" };
        let z = if seed & 4 == 0 { "a" } else { "(* a b)" };
        let pair = format!("(* (* a {b}) {c})");
        let sum = format!("(+ (* {z} d) (* {z} e))");
        let ctx = if seed & 8 == 0 {
            format!("(* {sum} {pair})")
        } else {
            format!("(+ {sum} {pair})")
        };
        let ext = if seed & 16 == 0 {
            format!("{pair} {pair}")
        } else {
            format!("(* {z} d) {sum}")
        };
        let extra = if seed & 32 == 0 { "a" } else { "(* e e)" };
        let text = format!("(outputs {ctx} {ext} {extra})");
        let (mut g, r, src) = raw(&text);
        equate(&mut g, &pair, &format!("(* a (* {b} {c}))"));
        equate(&mut g, &pair, &format!("(* (* a {c}) {b})"));
        equate(&mut g, &sum, &format!("(* {z} (+ d e))"));
        if seed & 8 == 0 {
            equate(&mut g, &ctx, &format!("(* (* {sum} (* a {b})) {c})"));
        }
        for zero in [false, true] {
            for d in 0..=4 {
                check(&g, r, &src, d, zero, &mut all);
            }
        }
        println!(
            "seed={seed} classes={} source={text}",
            g.number_of_classes()
        );
    }
    println!("seeded 64 pools x 2 prices x 5 budgets = 640 comparisons {all:?}");
    assert!(all.redundant > 0);
    assert!(all.feasible > all.leaves);
}

fn saturate(g: Graph, scope: Vec<Id>) -> Graph {
    RunnerLocal::default()
        .with_egraph(g)
        .with_local_scope(scope)
        .with_iter_limit(3)
        .with_node_limit(500)
        .run(&crate::rules::rules())
        .egraph
}
#[test]
fn union_and_external_fallback() {
    let (g, r, src) = raw("(outputs (* (* a b) c) (* (* a c) b) a)");
    let ids = outputs(&g, r).unwrap();
    assert_ne!(ids[0], ids[1]);
    let sat = saturate(g.clone(), vec![ids[0], g[ids[0]].nodes[0].children()[0]]);
    let merged = outputs(&sat, r).unwrap();
    assert_eq!(sat.find(merged[0]), sat.find(merged[1]));
    let mut t = Counts::default();
    for zero in [false, true] {
        check(&sat, r, &src, 2, zero, &mut t);
    }
    let p = prices(false);
    let sol = extract(&sat, r, &p, 2, None).unwrap().best.unwrap();
    assert_eq!(sol.dag.roots()[0], sol.dag.roots()[1]);
    let fallback = epoch(g.clone(), r, &p, 2, 4, Some(0)).unwrap();
    assert_eq!(fallback.rounds.len(), 4);
    assert!(fallback.rounds.iter().any(|x| x.merged > 0));
    for step in &fallback.rounds {
        assert_eq!(step.before[1..], step.after);
        assert!(step.stats.truncated && step.outcome == "limit");
    }
    assert_eq!(outputs(&fallback.graph, fallback.root).unwrap(), ids);
    let result = epoch(g, r, &p, 2, 4, None).unwrap();
    assert!(
        result
            .rounds
            .iter()
            .any(|x| x.merged > 0 && x.outcome == "committed")
    );
    assert_eq!(meaning(&result.dag), meaning(&src));
    println!(
        "union with fallback, original slots distinct, saturated first two equal. {:?}",
        result.rounds
    );
}

#[test]
fn repeated_prune_and_rejection() {
    let (g, r, src) = raw("(outputs (+ (* a b) (* a c)) (+ (* d e) (* d f)) (* i i) i i)");
    for zero in [false, true] {
        let p = prices(zero);
        let result = epoch(g.clone(), r, &p, 1, 4, None).unwrap();
        let rounds = &result.rounds;
        println!("continuous zero={zero} {rounds:?}");
        assert_eq!(meaning(&src), meaning(&result.dag));
        assert_eq!(result.dag.stats().mc, 3);
        assert_eq!(
            rounds.iter().filter(|r| r.outcome == "committed").count(),
            2
        );
        assert!(
            rounds
                .iter()
                .any(|x| x.remapped.iter().any(|(a, b)| a != b))
        );
        assert!(rounds.iter().any(|x| x.outcome == "no improvement"));
        assert!(rounds.windows(2).all(|w| w[0].after == w[1].before));
        assert!(rounds.last().unwrap().after.is_empty());
        for step in rounds {
            assert!(step.after.len() < step.before.len());
            if step.outcome == "committed" {
                assert!(step.end_cost < step.start_cost);
                assert!(
                    step.remapped
                        .iter()
                        .any(|(old, _)| step.scope.contains(old))
                );
            } else {
                assert_eq!(step.before[1..], step.after);
                assert_eq!(step.end_cost, step.start_cost);
            }
        }
    }
}

#[test]
fn local_vs_joint_real_saturation() {
    for (text, d) in [
        (JOINT, 2),
        ("(outputs (* (* a c) (* b d)) (* (* a e) (* b f)))", 2),
    ] {
        let (g, r, src) = raw(text);
        let p = prices(false);
        let local = epoch(g.clone(), r, &p, d, 4, None).unwrap();
        assert!(
            local
                .rounds
                .iter()
                .all(|x| x.outcome == "no improvement" && !x.stats.truncated)
        );
        let ops: Vec<_> = g
            .classes()
            .filter(|c| matches!(c.nodes[0], L::Mul(_)))
            .map(|c| c.id)
            .collect();
        let both = saturate(g, ops);
        let mut tot = Counts::default();
        let scores = check(&both, r, &src, d, false, &mut tot);
        let local_cost = local.dag.analyze(&p).unwrap().cost as u64 / N as u64;
        println!("local={local_cost} all-open={} {tot:?} {text}", scores[0]);
        assert_eq!(scores[0], if text == JOINT { 564 } else { 1076 });
        assert!(scores[0] < local_cost);
    }
}

#[test]
fn cyclic_union_and_cutoff() {
    let (mut g, r, _) = raw("(outputs (* a b))");
    let a = g.lookup(L::Symbol("a".into())).unwrap();
    g.union(a, outputs(&g, r).unwrap()[0]);
    g.rebuild();
    let p = prices(false);
    assert!(matches!(extract(&g,r,&p,2,None),Err(e) if e.contains("cyclic")));
    let (mut g, r, src) = raw(JOINT);
    equate(&mut g, "(* (* a c) b)", "(* (* a b) c)");
    equate(&mut g, "(* (* a d) b)", "(* (* a b) d)");
    let x = extract(&g, r, &p, 2, Some(8)).unwrap();
    assert!(x.stats.truncated);
    let first = x.best.unwrap();
    assert_eq!(meaning(&first.dag), meaning(&src));
    assert_eq!(first.cost, first.dag.analyze(&p).unwrap().cost);
}

#[test]
fn worse_single_implementation_must_rollback() {
    let (g, r, src) = raw("(outputs (+ a (+ b c)) (* (+ (+ a b) c) d) a b c)");
    let p = prices(false);
    let old = src.analyze(&p).unwrap().cost;
    assert_eq!(old, 166. * N as f64);
    let out = epoch(g, r, &p, 1, 4, None).unwrap();
    assert!(
        out.rounds
            .iter()
            .any(|x| x.merged > 0 && x.pool_cost == Some(170. * N as f64))
    );
    for step in &out.rounds {
        assert_eq!(step.before[1..], step.after);
        assert_eq!(step.outcome, "no improvement");
        assert_eq!(step.start_cost, old);
        assert_eq!(step.end_cost, old);
    }
    assert_eq!(meaning(&out.dag), meaning(&src));
    println!("mixed fallback: old=166, merged optimum=170, retained=166");

    // The D=11 pure product counterexample keeps the long chain fixed.
    let mut chain = "(* (* (* a b) c) (* a b))".to_string();
    for k in 2..=9 {
        chain = format!("(* {chain} t{k})");
    }
    let (mut g, r, src) = raw(&format!("(outputs (* (* a c) b) {chain} (* (* a c) z) b)"));
    equate(&mut g, "(* (* a c) b)", "(* (* a b) c)");
    equate(&mut g, "(* (* a c) b)", "(* a (* b c))");
    let vals = check(&g, r, &src, 11, false, &mut Counts::default());
    let before = src.analyze(&p).unwrap().cost as u64 / N as u64;
    println!("pure product D=11: old={before}, single={vals:?}");
    assert_eq!(vals[0] - before, 26);
    assert_eq!(before, 11932);
}

#[test]
fn independent_runner_pools() {
    // An independent source of candidates: run unmodified rules once on
    // four reachable operations, with varying ties, squares and consumers.
    let mut tot = Counts::default();
    let mut nontrivial = 0;
    for seed in 7700..7732u64 {
        let mut x = seed;
        let mut draw = || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            (x >> 32) as usize
        };
        let mut terms = vec![
            "a".to_owned(),
            "b".to_owned(),
            "c".to_owned(),
            "d".to_owned(),
        ];
        for i in 4..9 {
            let left = if i == 4 { draw() % i } else { i - 1 };
            let right = draw() % i;
            let op = if i == 4 || draw() % 2 == 0 { "*" } else { "+" };
            terms.push(format!("({op} {} {})", terms[left], terms[right]));
        }
        let text = format!("(outputs {} {} a)", terms[8], terms[4 + draw() % 4]);
        let (g, r, src) = raw(&text);
        let mut scope: Vec<_> = g
            .classes()
            .filter(|c| matches!(c.nodes[0], L::Mul(_) | L::Add(_)))
            .map(|c| c.id)
            .collect();
        scope.sort();
        scope.remove(draw() % scope.len());
        let sat = RunnerLocal::default()
            .with_egraph(g)
            .with_local_scope(scope.clone())
            .with_iter_limit(1)
            .run(&crate::rules::rules())
            .egraph;
        let d = src.stats().md;
        let k = sat.classes().filter(|c| c.nodes.len() > 1).count();
        nontrivial += usize::from(k > 0);
        println!("runner seed={seed} scope={scope:?} K={k} MD={d} source={text}");
        for zero in [false, true] {
            for budget in [d - 1, d] {
                check(&sat, r, &src, budget, zero, &mut tot);
            }
        }
    }
    println!(
        "runner 32 pools x 2 prices x 2 budgets = 128 comparisons nontrivial={nontrivial} {tot:?}"
    );
    assert!(nontrivial > 0);
}

#[test]
fn reject_damaged_pool_and_unrepresentable_prices() {
    let (mut g, r, src) = raw("(outputs (* (* a b) c) a a)");
    equate(&mut g, "(* (* a b) c)", "(* a (* b c))");
    let p = prices(false);
    let text = frozen::encode(&g, r, &src, &p, 2, &[r], "test").unwrap();
    let loaded = frozen::Frozen::parse(&text).unwrap();
    assert_eq!(loaded.scope, vec![(r, g.find(r))]);
    assert_eq!(loaded.root, g.find(r));
    assert_eq!(loaded.saturation, "test");
    assert!(frozen::Frozen::parse(&text.replacen("price ", "price 1 ", 1)).is_err());
    assert!(frozen::Frozen::parse(&text.replacen("* ", "* 99999 ", 1)).is_err());
    assert!(frozen::Frozen::parse(&text.replacen("slot ", "slot 99999 ", 1)).is_err());
    assert!(frozen::Frozen::parse(&text.replacen("incumbent ", "incumbent 1 ", 1)).is_err());
    let data = "N,L,bundle_us,modswitch_us\n16384,2,1.125,0\n16384,3,2,1\n";
    let c = CostTable::calibrated(
        TableConfig::new(N, 1, 2),
        data.as_bytes(),
        fhe_cost_model::Bundle::Direct,
    )
    .unwrap();
    assert!(extract_merged(&g, r, &c, 2, None).is_err());
    for mode in [Strategy::Bound, Strategy::Both] {
        assert!(solve(&g, r, &c, 2, None, mode).is_err());
        assert!(solve(&g, r, &p, 2, Some(0), mode).unwrap().stats.truncated);
    }
    assert!(extract(&g, r, &c, 2, None).unwrap().best.is_some());
}

#[test]
fn memo_reopens_lower_cost_and_md_and_respects_absence() {
    let p = prices(false);
    for d in [2, 255] {
        let mut memo = memo::Memo::new(3, &p, d, 0).unwrap();
        let mut stats = Stats::default();
        let mut s = State {
            next: 1,
            pending: vec![None, Some((0, 1))],
            selected: vec![None; 2],
            mul: vec![0; 12],
            align: vec![0; 12],
            md: 2,
        };
        s.mul[0] = 2;
        assert!(!memo.dominated(&s, &p, &mut stats).unwrap());
        assert!(memo.dominated(&s, &p, &mut stats).unwrap());
        s.mul[0] = 1;
        assert!(!memo.dominated(&s, &p, &mut stats).unwrap());
        s.md = 1;
        assert!(!memo.dominated(&s, &p, &mut stats).unwrap());
        s.send(0, 0);
        assert!(!memo.dominated(&s, &p, &mut stats).unwrap());
        s.pending[1] = Some((1, 1));
        assert!(!memo.dominated(&s, &p, &mut stats).unwrap());
        assert_eq!((stats.entries, stats.reopened, stats.merged), (3, 2, 1));
    }
}

#[test]
fn nonmonotone_bundle_and_late_md_improvement() {
    // Witness order: no sharing (4,2), shared chain (3,3), shared pair
    // (3,2). A cost-only >= cutoff loses the final MD improvement.
    let lhs = "(+ (* (* a b) (* c d)) e)";
    let (mut g, r, src) = raw(&format!("(outputs {lhs} (* a c))"));
    equate(&mut g, "(* (* a b) (* c d))", "(* (* (* a c) b) d)");
    equate(&mut g, lhs, "(+ (* (* a c) (* b d)) e)");
    let pool = Pool::new(&g, r).unwrap();
    for (costs, expected) in [([1, 1, 1], (3., 2)), ([7, 11, 1], (19., 3))] {
        let data = format!(
            "N,L,bundle_us,modswitch_us\n16384,2,{},0\n16384,3,{},0\n16384,4,{},0\n",
            costs[0], costs[1], costs[2]
        );
        let p = CostTable::calibrated(
            TableConfig::new(N, 1, 3),
            data.as_bytes(),
            fhe_cost_model::Bundle::Direct,
        )
        .unwrap();
        for pick in active_picks(&g, r) {
            let (dag, _) = realize(&g, r, &pick);
            assert_eq!(meaning(&dag), meaning(&src));
            check_bounds(&pool, &pick, &p, 3, &dag.analyze(&p).unwrap());
        }
        for mode in [
            Strategy::Dfs,
            Strategy::Merge,
            Strategy::Bound,
            Strategy::Both,
        ] {
            let x = solve(&g, r, &p, 3, None, mode).unwrap();
            if costs[0] == 1 {
                assert_eq!(x.stats.leaves, 3);
            }
            let w = x.best.unwrap();
            assert_eq!((w.cost, w.md), expected);
        }
    }
}

#[test]
fn time_width_and_decision_are_distinct() {
    let (mut g, r, src) = raw(JOINT);
    equate(&mut g, "(* (* a c) b)", "(* (* a b) c)");
    equate(&mut g, "(* (* a d) b)", "(* (* a b) d)");
    let p = prices(false);
    let data = frozen::encode(&g, r, &src, &p, 2, &[], "test").unwrap();
    let frozen = frozen::Frozen::parse(&data).unwrap();
    assert!(frozen.replay_mode(Strategy::Beam(0), None).is_err());
    for strategy in [
        Strategy::Dfs,
        Strategy::Both,
        Strategy::Beam(1),
        Strategy::Beam(128),
    ] {
        let z = frozen
            .replay_budgeted(strategy, None, Some(std::time::Duration::ZERO))
            .unwrap();
        assert!(
            z.stats.timed_out && z.stats.truncated && z.best.is_none() && !z.stats.decision_cut
        );
        let y = frozen.replay_mode(strategy, Some(0)).unwrap();
        assert!(y.stats.decision_cut && y.best.is_none() && !y.stats.timed_out);
        let x = frozen
            .replay_mode(strategy, Some(src.nodes().len()))
            .unwrap();
        assert!(x.stats.decision_cut && x.stats.first_ns.is_some() && !x.stats.timed_out);
        assert_eq!(meaning(&x.best.unwrap().2), meaning(&src));
        let a = frozen.replay_mode(strategy, None).unwrap();
        if strategy == Strategy::Beam(1) {
            assert!(a.stats.width_drops > 0 && a.stats.truncated);
            assert!(!a.stats.timed_out && !a.stats.decision_cut);
        } else {
            assert_eq!(a.best.unwrap().0, 564. * N as f64);
            assert!(!a.stats.truncated);
        }
    }
}

#[test]
fn outside_incumbent_does_not_enter_beam() {
    let (mut g, r, src) = raw("(outputs (+ a (+ b c)) (* (+ (+ a b) c) d) a b c)");
    equate(&mut g, "(+ a (+ b c))", "(+ (+ a b) c)");
    let p = prices(false);
    let f =
        frozen::Frozen::parse(&frozen::encode(&g, r, &src, &p, 1, &[], "test").unwrap()).unwrap();
    let x = f.replay_mode(Strategy::Beam(8), None).unwrap();
    assert_eq!(f.old_cost, 166. * N as f64);
    assert_eq!(x.best.unwrap().0, 170. * N as f64);
    assert!(x.stats.improved_ns.is_none());
}

#[test]
fn shared_consumer_changes_reverse_a_local_saving() {
    // Reduced from the d150_0 D=8/9 intervention. The two toggles are
    // explicit equivalent expressions, independent of runner coverage.
    let a = "(* p q)";
    let s = format!("(+ {a} b)");
    let r = format!("(* b {a})");
    let f = format!("(* {s} {a})");
    let e = format!("(+ (* {a} {a}) {r})");
    let chain = format!("(* (* {r} u) v)");
    let split = format!("(* (* b u) (* {a} v))");
    let base = format!("(outputs {a} b {r} (* {s} x) (* z {f}) {chain})");
    let (mut g, root, src) = raw(&base);
    let mut counts = Counts::default();
    let p = prices(false);
    assert_eq!(src.analyze(&p).unwrap().cost, 1940. * N as f64);
    equate(&mut g, &f, &e);
    assert_eq!(
        check(&g, root, &src, 4, false, &mut counts),
        vec![1932, 1940]
    );
    let first = solve(&g, root, &p, 4, None, Strategy::Both)
        .unwrap()
        .best
        .unwrap();
    assert_eq!(first.cost, 1932. * N as f64);
    // Fixing the first winner loses the factored alternative.
    let (mut late, r2, after) = raw(&base.replace(&f, &e));
    assert_eq!(meaning(&first.dag), meaning(&after));
    equate(&mut late, &chain, &split);
    assert_eq!(
        check(&late, r2, &after, 4, false, &mut counts),
        vec![1892, 1932]
    );
    equate(&mut g, &chain, &split);
    assert_eq!(
        check(&g, root, &src, 4, false, &mut counts),
        vec![1794, 1892, 1932, 1940]
    );
    assert_eq!(
        check(&g, root, &src, 3, false, &mut counts),
        vec![1794, 1892]
    );
    let joint = solve(&g, root, &p, 4, None, Strategy::Both)
        .unwrap()
        .best
        .unwrap();
    let delayed = solve(&late, r2, &p, 4, None, Strategy::Both)
        .unwrap()
        .best
        .unwrap();
    assert_eq!((delayed.cost - joint.cost) / N as f64, 98.);
    assert_eq!(joint.md, 3);
    println!("shared release D=4: old=1940 first=1932 fixed=1892 joint=1794 gap=98");
}
#[test]
fn checkpoint_neighbors_follow_only_live_operations_in_sorted_bfs_order() {
    let (mut g, r, _) = raw("(outputs (* (* a b) (* a b)) (+ (* a b) c) (* c d) (* c d) a)");
    let dead = g.add_expr(&"(* (* a b) c)".parse().unwrap());
    g.rebuild();
    let slots = outputs(&g, r).unwrap();
    let square = g.find(slots[0]);
    let sum = g.find(slots[1]);
    let alone = g.find(slots[2]);
    let inner = g.find(g[square].nodes[0].children()[0]);
    let live = operation_ids(&g, r).unwrap();
    assert_eq!(live.len(), 4);
    let layout = regions::Layout::new(&g, r, live).unwrap();
    let mut arms = [square, sum];
    arms.sort_unstable();
    for _ in 0..2 {
        assert_eq!(
            layout.neighbors(inner).unwrap().collect::<Vec<_>>(),
            [inner, arms[0], arms[1]]
        );
        assert_eq!(
            layout
                .neighbors(square)
                .unwrap()
                .take(2)
                .collect::<Vec<_>>(),
            [square, inner]
        );
        assert_eq!(
            layout.neighbors(alone).unwrap().collect::<Vec<_>>(),
            [alone]
        );
    }
    assert!(layout.neighbors(dead).is_err());
    assert!(layout.neighbors(slots[4]).is_err());
}
#[test]
fn changed_ancestor_transmits_request_without_direct_change() {
    use iterate::*;
    let (g, r, _) = raw("(outputs (+ (* a b) c) d)");
    let (h, s, _) = raw("(outputs (* d (+ (* a b) c)))");
    let x = Image::read(&g, r).unwrap();
    let y = Image::read(&h, s).unwrap();
    let map = x
        .nodes
        .iter()
        .map(|&(i, ref node)| {
            let j = y
                .nodes
                .iter()
                .find(|(_, new)| match (node, new) {
                    (L::Symbol(a), L::Symbol(b)) => a == b,
                    (L::Add(_), L::Add(_)) => true,
                    (L::Mul(_), L::Mul(_)) => {
                        y.depth[new.children().first().unwrap()] == 0
                            && y.depth[&new.children()[1]] == 0
                    }
                    _ => false,
                })
                .unwrap()
                .0;
            (i, j)
        })
        .collect();
    let delta = Delta::between(&x, y, map);
    let producer = delta
        .image
        .nodes
        .iter()
        .find(|(i, n)| matches!(n, L::Mul(_)) && delta.image.depth[i] == 1)
        .unwrap()
        .0;
    assert!(delta.endpoints.contains(&producer));
    assert!(!delta.direct.contains(&producer));
    assert_eq!(delta.fresh.len(), 1);
    assert!(delta.mapping.iter().any(|(a, b)| a != b));
}

#[test]
fn production_revisit_and_slot_order() {
    for zero in [false, true] {
        let (g, r, src) = raw("(outputs (+ (* a b) (* a c)) (+ (* d e) (* d f)) (* i i) i i)");
        let p = prices(zero);
        let mut last_pass = 0;
        let mut last = src.analyze(&p).unwrap().cost;
        let result = optimize(g, r, &p, 1, |pass, dag, round| {
            assert!(pass >= last_pass && pass <= 4);
            last_pass = pass;
            assert!(round.after.len() < round.before.len());
            assert_eq!(round.start_cost, last);
            last = round.end_cost;
            assert_eq!(last, dag.analyze(&p).unwrap().cost);
            assert!(round.end_md <= 1);
            assert_eq!(meaning(&src), meaning(dag));
            Ok(())
        })
        .unwrap();
        assert!(last_pass > 1);
        assert_eq!(result.stats().mc, 3);
    }
}
#[test]
fn empty_pass_and_infeasible_checkpoint() {
    let p = prices(false);
    let (g, r, src) = raw("(outputs a b a)");
    let d = optimize(g, r, &p, 0, |_, _, _| panic!()).unwrap();
    assert_eq!(meaning(&d), meaning(&src));
    let (g, r, _) = raw("(outputs (* a a))");
    assert!(optimize(g, r, &p, 0, |_, _, _| panic!()).is_err());
}
#[test]
fn spread_distinguishes_products_from_additions() {
    for (expr, expected) in [
        (JOINT, true),
        ("(outputs (* (* a c) b) (* (+ a d) b))", false),
        ("(outputs (* (* a c) b) (+ (* a d) b))", false),
        ("(outputs (* (* a c) (* b d)) (* (* a e) (* b f)))", true),
    ] {
        let (g, r, _) = raw(expr);
        let seed = outputs(&g, r).unwrap()[0];
        let layout = regions::Layout::new(&g, r, operation_ids(&g, r).unwrap()).unwrap();
        let base = layout.neighbors(seed).unwrap().take(4).collect::<Vec<_>>();
        let (_, scope, t, _) = regions::expand(&g, &layout, base.clone(), 3).unwrap();
        assert_eq!(t.reason == "create", expected);
        assert!(scope.len() <= base.len() + 3);
        let (_, small, t, _) = regions::expand(&g, &layout, base.clone(), 0).unwrap();
        assert_eq!(small, base);
        assert_eq!(t.reason, "none");
    }
}
#[test]
fn spread_rejects_tied_maximum() {
    let a = "(* p q)";
    let s = format!("(+ {a} b)");
    let r = format!("(* b {a})");
    let f = format!("(* {s} {a})");
    for (extra, want) in [
        ("", true),
        ("(* (* (* b (* p q)) i) j)", false),
        ("(* (* (* b (* p q)) u) k)", false),
    ] {
        let expr = format!("(outputs {a} b {r} (* {s} x) (* z {f}) (* (* {r} u) v) {extra})");
        let (g, root, _) = raw(&expr);
        let y = outputs(&g, root).unwrap()[4];
        let seed = g[y].nodes[0].children()[1];
        let layout = regions::Layout::new(&g, root, operation_ids(&g, root).unwrap()).unwrap();
        let base = layout.neighbors(seed).unwrap().take(4).collect();
        let (_, _, t, _) = regions::expand(&g, &layout, base, 3).unwrap();
        assert_eq!(t.reason == "release", want);
    }
}

// Distributing through the last sum costs more multiplications, but permits
// one less level. The cheaper fixed-N realization crosses an EVA boundary.
#[test]
fn price_whole_pool_at_achieved_md_not_the_budget() {
    for (low, terms) in [(2, 2), (6, 5)] {
        let x = (1..low).fold("x".to_owned(), |v, i| format!("(* {v} x{i})"));
        let add = |parts: Vec<String>| {
            parts
                .into_iter()
                .reduce(|a, b| format!("(+ {a} {b})"))
                .unwrap()
        };
        let sum = add((0..terms).map(|i| format!("b{i}")).collect());
        let shallow = add((0..terms).map(|i| format!("(* {x} (* a b{i}))")).collect());
        let deep = format!("(* (* {x} a) {sum})");
        let (mut g, r, src) = raw(&format!("(outputs {deep})"));
        equate(&mut g, &deep, &shallow);
        let d = low + 1;
        for zero in [true, false] {
            let fixed = prices(zero);
            let dynamic = CostTable::eva(
                d,
                if zero {
                    Alignment::ZeroCopy
                } else {
                    Alignment::Copy
                },
            )
            .unwrap();
            let expensive = solve(&g, r, &fixed, d, None, Strategy::Both)
                .unwrap()
                .best
                .unwrap();
            assert_eq!(expensive.md, d);
            let oracle = extract(&g, r, &dynamic, d, None).unwrap().best.unwrap();
            assert_eq!(oracle.md, low);
            assert!(oracle.cost < expensive.dag.analyze(&dynamic).unwrap().cost);
            for mode in [Strategy::Bound, Strategy::Merge, Strategy::Both] {
                let winner = solve(&g, r, &dynamic, d, None, mode).unwrap().best.unwrap();
                assert_eq!((winner.cost, winner.md), (oracle.cost, low));
                assert_eq!(meaning(&src), meaning(&winner.dag));
            }
            // A separate deep output keeps the same pair of alternatives
            // entirely in the higher band. Factoring should now win again.
            let forced = (1..=d).fold("z".to_owned(), |v, i| format!("(* {v} z{i})"));
            let (mut multi, root, _) = raw(&format!("(outputs {deep} {forced})"));
            equate(&mut multi, &deep, &shallow);
            let win = solve(&multi, root, &dynamic, d, None, Strategy::Both)
                .unwrap()
                .best
                .unwrap();
            assert_eq!(win.md, d);
            assert_eq!(win.dag.stats().mc, 2 * d);
        }
    }
}

#[test]
fn incomparable_prefixes_are_explored_across_degree_bands() {
    let p = CostTable::eva(7, Alignment::Copy).unwrap();
    let mut m = memo::Memo::new(50, &p, 7, 2).unwrap();
    let mut stats = Stats::default();
    let mut s = State {
        next: 0,
        pending: vec![Some((0, 1))],
        selected: vec![None],
        mul: vec![0; 7],
        align: vec![0; 7],
        md: 0,
    };
    s.mul[0] = 1;
    assert!(!m.dominated(&s, &p, &mut stats).unwrap());
    s.mul[0] = 0;
    s.align[0] = 38;
    // One multiplication beats 38 switches at N=8192, but loses at 32768.
    for (d, less) in [(2, true), (7, false)] {
        let t = p.for_depth(d);
        assert_eq!(
            t.mul_cost(1).unwrap() < 38. * t.modswitch_cost(1).unwrap(),
            less
        );
    }
    assert!(!m.dominated(&s, &p, &mut stats).unwrap());
    s.align[0] = 0;
    s.mul[0] = 1;
    assert!(!m.dominated(&s, &p, &mut stats).unwrap());
    assert!(m.dominated(&s, &p, &mut stats).unwrap());
}
