use egg::{EGraph, Id};
use egraph::{dag::DagKey, dag_parser::ProgramDag, snapshot::Snapshot};
use fhe_cost_model::{Analytical, CostTable, TableConfig};
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};

use local_scope_scheduler::{
    analyze_pruned_dag, choose_guided_scope, refill_unparticipated_guided,
};
mod budget;
mod cost;
mod local_scope_scheduler;
mod rules;
use egraph::{dag, dag_parser, lang};
const INPUT_DAG_PATH: &str = "dag.txt";
const OUTPUT_DIR: &str = "opt_dags";
const MAX_EPOCHS_MD: usize = 2;

fn flush_out() {
    let _ = io::stdout().flush();
}

fn run_phase1_md_checkpoints(
    raw_egraph: EGraph<lang::FheLang, ()>,
    raw_root: Id,
    slice: Option<(std::time::Instant, std::time::Duration)>,
    mut observe: impl FnMut(&EGraph<lang::FheLang, ()>, Id, usize) -> Result<(), String>,
) -> Result<BTreeMap<usize, (EGraph<lang::FheLang, ()>, Id)>, String> {
    println!("\n========== Phase 1: Critical-Path-Guided MD Reduction ==========");
    let mut current_egraph = raw_egraph;
    let mut current_root = current_egraph.find(raw_root);

    let init_metrics = analyze_pruned_dag(&current_egraph, current_root, None);
    let mut best_md = init_metrics.global_md;
    let mut checkpoints: BTreeMap<usize, (EGraph<lang::FheLang, ()>, Id)> = BTreeMap::new();
    checkpoints.insert(best_md, (current_egraph.clone(), current_root));
    println!(
        "[Phase 1] Initial MD = {best_md}, eclasses = {}",
        current_egraph.number_of_classes()
    );
    flush_out();

    for epoch in 1..=MAX_EPOCHS_MD {
        let epoch_start_md = best_md;
        let init_m = analyze_pruned_dag(&current_egraph, current_root, None);
        let mut unparticipated =
            refill_unparticipated_guided(&current_egraph, current_root, &init_m, None);
        let mut round = 1usize;

        while !unparticipated.is_empty() {
            let metrics = analyze_pruned_dag(&current_egraph, current_root, None);
            let scope =
                choose_guided_scope(&current_egraph, &unparticipated, current_root, &metrics);
            if scope.is_empty() {
                break;
            }

            let sat_egraph = if let Some((clock, cap)) = slice {
                let Some(left) = cap.checked_sub(clock.elapsed()) else {
                    return Ok(checkpoints);
                };
                egg::RunnerLocal::default()
                    .with_egraph(current_egraph.clone())
                    .with_local_scope(scope.clone())
                    .with_iter_limit(4)
                    .with_node_limit(current_egraph.total_size() + 2048)
                    .with_time_limit(left.min(std::time::Duration::from_millis(5)))
                    .run(&rules::rules())
                    .egraph
            } else {
                egg::RunnerLocal::default()
                    .with_egraph(current_egraph.clone())
                    .with_local_scope(scope.clone())
                    .with_iter_limit(100)
                    .with_node_limit(1_000_000)
                    .with_time_limit(std::time::Duration::from_secs(2))
                    .run(&rules::rules())
                    .egraph
            };
            let (_, _, info) = egg::Extractor::new(&sat_egraph, cost::MinMdTreeCost)
                .find_best_with_info(sat_egraph.find(current_root));
            let (pruned, new_root, next_unparticipated) =
                egg::prune(&sat_egraph, &info, &scope, &unparticipated);

            let post_metrics = analyze_pruned_dag(&pruned, new_root, None);
            current_egraph = pruned;
            current_root = new_root;
            unparticipated = next_unparticipated;

            if post_metrics.global_md < best_md {
                best_md = post_metrics.global_md;
                checkpoints
                    .entry(best_md)
                    .or_insert_with(|| (current_egraph.clone(), current_root));
                observe(&current_egraph, current_root, best_md)?;
            }

            println!(
                "[Phase 1][Epoch {epoch}][Round {round}] scope={}, remaining={}, MD={}, eclasses={}",
                scope.len(),
                unparticipated.len(),
                post_metrics.global_md,
                current_egraph.number_of_classes(),
            );
            flush_out();
            round += 1;
        }

        if best_md >= epoch_start_md {
            println!("[Phase 1] Converged at Epoch {epoch} with min MD = {best_md}.");
            flush_out();
            break;
        }
    }

    Ok(checkpoints)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args().nth(1).as_deref() == Some("--score") {
        let path = std::env::args()
            .nth(2)
            .ok_or("usage: egraph --score PATH [N]")?;
        let n = std::env::args()
            .nth(3)
            .map(|v| v.parse::<usize>())
            .transpose()?
            .unwrap_or(16384);
        let text = fs::read_to_string(&path)?;
        let graph = dag_parser::ProgramDag::parse(&text)?.to_dag()?;
        let md = graph.stats().md;
        let prices = fhe_cost_model::CostTable::analytical(
            fhe_cost_model::TableConfig::new(n, 1, md),
            fhe_cost_model::Analytical::default(),
        )?;
        let raw = graph.analyze(&prices)?;
        let norm = Snapshot::new(&graph, &prices, md)?;
        println!("Analytical N={n}, output_limbs=1, alignment=Copy, eager rescale");
        for (label, a) in [("explicit", &raw), ("shared", norm.analysis())] {
            println!(
                "{label}: MD={} cost={} {:?} mul={:?} switches={:?}",
                a.md, a.cost, a.unit, a.mul, a.switches
            );
        }
        return Ok(());
    }
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (input, output, zero_copy) = match args.as_slice() {
        [flag, src, dst, mode, ms] if flag=="--budget" || flag=="--budget-split" =>
            return budget::run(src,dst,mode,ms.parse()?,flag=="--budget-split"),
        [flag, mode] if flag=="--budget-worker" =>
            return budget::worker(mode,None),
        [flag,mode,ms] if flag=="--budget-worker" =>return budget::worker(mode,Some(ms.parse()?)),
        [] => (INPUT_DAG_PATH, format!("{OUTPUT_DIR}/best.txt"), false),
        [flag, src, dst] if matches!(flag.as_str(), "--optimize" | "--optimize-zero") => (src.as_str(), dst.clone(), flag=="--optimize-zero"),
        _ => return Err("usage: egraph [(--budget | --budget-split) INPUT NEW_DIR MODE MS | --score INPUT [N] | (--optimize | --optimize-zero) INPUT OUTPUT]".into()),
    };
    let parsed = ProgramDag::parse(&fs::read_to_string(input)?)?;
    let src = parsed.to_dag()?;
    let limit = src.stats().md;
    let mut config = TableConfig::new(16384, 1, limit);
    if zero_copy {
        config.alignment = fhe_cost_model::Alignment::ZeroCopy;
    }
    let prices = CostTable::analytical(config, Analytical::default())?;
    let mut best = Snapshot::new(&src, &prices, limit)?;
    let start = best.analysis().cost;
    let (graph, root) = parsed.to_egraph()?;
    let checkpoints = run_phase1_md_checkpoints(graph, root, None, |_, _, _| Ok(()))?;
    let min_md = *checkpoints.keys().next().unwrap();
    for d in min_md..=limit {
        let (_, (graph, root)) = checkpoints.range(..=d).next_back().unwrap();
        let dag = egraph::phase2::optimize(graph.clone(), *root, &prices, d, |_, _, _| Ok(()))?;
        let candidate = Snapshot::new(&dag, &prices, d)?;
        let a = candidate.analysis();
        let b = best.analysis();
        println!("budget={d} MD={} cost={}", a.md, a.cost);
        if (a.cost, a.md) < (b.cost, b.md) {
            best = candidate;
        }
    }
    let text = checked_text(&best, &prices)?;
    if args.is_empty() {
        fs::create_dir_all(OUTPUT_DIR)?;
    }
    fs::File::create_new(&output)?.write_all(text.as_bytes())?;
    let check = best.analysis();
    println!("MD {limit} -> {} cost {start} -> {}", check.md, check.cost);
    Ok(())
}
fn checked_text(best: &Snapshot, prices: &CostTable) -> Result<String, String> {
    let mut text = String::new();
    for (i, node) in best.dag().nodes().iter().enumerate() {
        let rhs = match node {
            DagKey::Symbol(x) => x.clone(),
            DagKey::Add(a, b) => format!("n{a} + n{b}"),
            DagKey::Mul(a, b) => format!("n{a} * n{b}"),
            _ => return Err("unsupported operation".into()),
        };
        text += &format!("n{i} = {rhs}\n");
    }
    let roots: Vec<_> = best.dag().roots().iter().map(|i| format!("n{i}")).collect();
    text += &format!("outputs = {}\n", roots.join(", "));
    let check = ProgramDag::parse(&text)?.to_dag()?.analyze(prices)?;
    if check.cost != best.analysis().cost || check.md != best.analysis().md {
        return Err("output verification failed".into());
    }
    Ok(text)
}
