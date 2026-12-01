use egg::{EGraph, Id, Language, RecExpr};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::{self, Write};
use std::thread;
use std::time::Instant;

use egraph_builder::{saturate_egraph_local, InputKind, SaturatedEGraph};
use hw_cost_extractor::HardwareCostExtractor;
use local_scope_scheduler::{
    analyze_pruned_dag, choose_guided_scope, refill_unparticipated_guided, seal_n16384_demo_costs,
    ScopeMode,
};
use optimizer::extract_md_prune;

mod cost;
mod dag;
mod dag_parser;
mod egraph_builder;
mod evaluator;
mod expr_parser;
mod hw_cost_extractor;
mod lang;
mod local_scope_scheduler;
mod md_mc_extractor;
mod optimizer;
mod print;
mod rules;

const INPUT_DAG_PATH: &str = "dag.txt";
const OUTPUT_DIR: &str = "opt_dags";
const MAX_EPOCHS_MD: usize = 2;
const MAX_EPOCHS_HW: usize = 3;
const MODSWITCH_COST: f64 = 0.0;

fn flush_out() {
    let _ = io::stdout().flush();
}

/// Serialize a RecExpr<FheLang> in the exact format of `dag.txt`:
///   n0 = a
///   ...
///   n8 = n0 + n1
///   n14 = n3 * n13
///   ...
///   output = n147   (or `outputs = n..., n...` when multiple outputs exist)
fn write_recexpr_dag_text(path: &str, expr: &RecExpr<lang::FheLang>) -> io::Result<()> {
    let mut file = fs::File::create(path)?;
    let nodes = expr.as_ref();
    if nodes.is_empty() {
        return Ok(());
    }
    let last_idx = nodes.len() - 1;
    for (id, node) in nodes.iter().enumerate() {
        let op = node.to_string();
        let children = node.children();
        if id == last_idx && (op.eq_ignore_ascii_case("outputs") || op.eq_ignore_ascii_case("output"))
        {
            if children.len() == 1 {
                writeln!(file, "output = n{}", usize::from(children[0]))?;
            } else {
                let outs = children
                    .iter()
                    .map(|c| format!("n{}", usize::from(*c)))
                    .collect::<Vec<_>>()
                    .join(", ");
                writeln!(file, "outputs = {outs}")?;
            }
            return Ok(());
        }
        match children.len() {
            0 => writeln!(file, "n{id} = {op}")?,
            1 => writeln!(file, "n{id} = {op} n{}", usize::from(children[0]))?,
            2 => writeln!(
                file,
                "n{id} = n{} {op} n{}",
                usize::from(children[0]),
                usize::from(children[1])
            )?,
            _ => {
                let args = children
                    .iter()
                    .map(|c| format!("n{}", usize::from(*c)))
                    .collect::<Vec<_>>()
                    .join(", ");
                writeln!(file, "n{id} = {op}({args})")?;
            }
        }
    }
    writeln!(file, "output = n{last_idx}")?;
    Ok(())
}

fn wrap_pruned_egraph(
    egraph: egg::EGraph<lang::FheLang, ()>,
    root: Id,
    node_count: usize,
    output_count: usize,
) -> SaturatedEGraph {
    let root = egraph.find(root);
    SaturatedEGraph {
        egraph,
        root,
        input: InputKind::Dag {
            node_count,
            output_count,
        },
        iterations: 0,
        stop_reason: "local saturation on current e-graph".to_string(),
    }
}

/// Prune `saturated` down to the selected DAG and remap `unparticipated` + `dirty` IDs.
fn prune_from_selected_nodes(
    saturated: &EGraph<lang::FheLang, ()>,
    root: Id,
    selected_nodes: &HashMap<Id, lang::FheLang>,
    local_scope: &[Id],
    unparticipated: &[Id],
    dirty: &HashSet<Id>,
) -> (EGraph<lang::FheLang, ()>, Id, Vec<Id>, HashSet<Id>) {
    let local_canonical: HashSet<Id> = local_scope.iter().map(|&id| saturated.find(id)).collect();
    let mut old_to_new: HashMap<Id, Id> = HashMap::new();
    let mut pruned = EGraph::<lang::FheLang, ()>::default();

    fn rebuild_selected(
        old_id: Id,
        saturated: &EGraph<lang::FheLang, ()>,
        selected_nodes: &HashMap<Id, lang::FheLang>,
        pruned: &mut EGraph<lang::FheLang, ()>,
        old_to_new: &mut HashMap<Id, Id>,
    ) -> Id {
        let canonical = saturated.find(old_id);
        if let Some(&new_id) = old_to_new.get(&canonical) {
            return new_id;
        }
        let mut node = selected_nodes
            .get(&canonical)
            .unwrap_or_else(|| panic!("selected DAG is missing eclass {canonical}"))
            .clone();
        node.update_children(|child| {
            rebuild_selected(child, saturated, selected_nodes, pruned, old_to_new)
        });
        let new_id = pruned.add(node);
        old_to_new.insert(canonical, new_id);
        new_id
    }

    let old_root = saturated.find(root);
    let new_root =
        rebuild_selected(old_root, saturated, selected_nodes, &mut pruned, &mut old_to_new);
    pruned.rebuild();
    let rebuilt_root = pruned.find(new_root);

    let mut new_unparticipated = Vec::new();
    let mut seen = HashSet::new();
    for &old_id in unparticipated {
        let canonical = saturated.find(old_id);
        if local_canonical.contains(&canonical) {
            continue;
        }
        let Some(&new_id) = old_to_new.get(&canonical) else {
            continue;
        };
        let new_id = pruned.find(new_id);
        if seen.insert(new_id) {
            new_unparticipated.push(new_id);
        }
    }
    new_unparticipated.sort_unstable();

    let mut new_dirty = HashSet::new();
    for &old_id in dirty.iter().chain(local_scope.iter()) {
        let canonical = saturated.find(old_id);
        if let Some(&new_id) = old_to_new.get(&canonical) {
            let mapped = pruned.find(new_id);
            if mapped != rebuilt_root {
                new_dirty.insert(mapped);
            }
        }
    }

    (pruned, rebuilt_root, new_unparticipated, new_dirty)
}

fn run_phase1_md_checkpoints(
    raw_egraph: EGraph<lang::FheLang, ()>,
    raw_root: Id,
    node_count: usize,
    output_count: usize,
) -> BTreeMap<usize, (EGraph<lang::FheLang, ()>, Id)> {
    println!("\n========== Phase 1: Critical-Path-Guided MD Reduction ==========");
    let mut current_egraph = raw_egraph;
    let mut current_root = current_egraph.find(raw_root);

    let init_metrics = analyze_pruned_dag(&current_egraph, current_root, None, &[]);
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
        let init_m = analyze_pruned_dag(&current_egraph, current_root, None, &[]);
        let mut unparticipated = refill_unparticipated_guided(
            &current_egraph,
            current_root,
            ScopeMode::ReduceMd,
            &init_m,
            None,
        );
        let mut round = 1usize;

        while !unparticipated.is_empty() {
            let metrics = analyze_pruned_dag(&current_egraph, current_root, None, &[]);
            let scope = choose_guided_scope(
                &current_egraph,
                &unparticipated,
                current_root,
                ScopeMode::ReduceMd,
                &metrics,
            );
            if scope.is_empty() {
                break;
            }

            let sat_egraph = saturate_egraph_local(current_egraph.clone(), scope.clone());
            let saturated = wrap_pruned_egraph(sat_egraph, current_root, node_count, output_count);

            let (pruned, new_root, next_unparticipated) =
                extract_md_prune(&saturated, scope.clone(), unparticipated.clone());

            let post_metrics = analyze_pruned_dag(&pruned, new_root, None, &[]);
            current_egraph = pruned;
            current_root = new_root;
            unparticipated = next_unparticipated;

            if post_metrics.global_md < best_md {
                best_md = post_metrics.global_md;
                checkpoints
                    .entry(best_md)
                    .or_insert_with(|| (current_egraph.clone(), current_root));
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

    checkpoints
}

#[derive(Clone, Debug)]
struct SweepOutcome {
    budget_d: usize,
    achieved_md: usize,
    achieved_mc: usize,
    best_cost: f64,
    best_expr: RecExpr<lang::FheLang>,
    elapsed_ms: u128,
}

/// Phase 2: Fast Hotspot-Cost-Guided Local Hardware-Cost Optimization for a fixed `md_limit = D`.
///
/// Speedups:
/// - Evaluates all checkpoints with `MD <= D` and starts from the lowest-cost feasible checkpoint.
/// - Skips MIP solve completely when local saturation adds zero new e-nodes/e-classes.
/// - Skips expensive EGraph rebuild (`prune_from_selected_nodes`) and `analyze_pruned_dag`
///   whenever a round yields zero cost improvement (`total_cost >= best_cost - 1e-9`).
/// - Uses dirty-neighborhood propagation in Epoch >= 2 so untouched subgraphs are not re-scanned.
fn run_phase2_hw_cost(
    checkpoints: &BTreeMap<usize, (EGraph<lang::FheLang, ()>, Id)>,
    node_count: usize,
    output_count: usize,
    md_limit: usize,
    level_mul_costs: &[f64],
) -> Result<SweepOutcome, String> {
    let t0 = Instant::now();

    // Pick the best feasible checkpoint (MD <= md_limit) with lowest initial hardware cost.
    let mut best_init: Option<(EGraph<lang::FheLang, ()>, Id, hw_cost_extractor::HardwareExtractionOutput)> = None;
    for (_, (ckpt_eg, ckpt_root)) in checkpoints.range(..=md_limit) {
        let sat = wrap_pruned_egraph(ckpt_eg.clone(), *ckpt_root, node_count, output_count);
        if let Ok(out) = HardwareCostExtractor::from_saturated(&sat).solve(
            md_limit,
            level_mul_costs,
            MODSWITCH_COST,
        ) {
            if best_init
                .as_ref()
                .map_or(true, |(_, _, prev)| out.total_cost < prev.total_cost - 1e-9)
            {
                best_init = Some((ckpt_eg.clone(), *ckpt_root, out));
            }
        }
    }

    let (mut current_egraph, start_root, init_out) = best_init
        .ok_or_else(|| format!("No feasible checkpoint found for budget D = {md_limit}"))?;
    let mut current_root = current_egraph.find(start_root);

    let mut best_expr = init_out.expr;
    let mut best_cost = init_out.total_cost;
    let mut best_md = init_out.md;
    let mut best_mc = init_out.mc;

    let mut dirty_classes: HashSet<Id> = HashSet::new();

    for epoch in 1..=MAX_EPOCHS_HW {
        let epoch_start_cost = best_cost;
        let mut metrics = analyze_pruned_dag(
            &current_egraph,
            current_root,
            Some(md_limit),
            level_mul_costs,
        );

        let restrict = if epoch == 1 {
            None
        } else {
            if dirty_classes.is_empty() {
                break;
            }
            Some(&dirty_classes)
        };

        let mut unparticipated = refill_unparticipated_guided(
            &current_egraph,
            current_root,
            ScopeMode::ReduceHardwareCost,
            &metrics,
            restrict,
        );
        dirty_classes.clear();

        while !unparticipated.is_empty() {
            let scope = choose_guided_scope(
                &current_egraph,
                &unparticipated,
                current_root,
                ScopeMode::ReduceHardwareCost,
                &metrics,
            );
            if scope.is_empty() {
                break;
            }

            let prev_nodes = current_egraph.total_size();
            let prev_classes = current_egraph.number_of_classes();
            let sat_egraph = saturate_egraph_local(current_egraph.clone(), scope.clone());

            // Fast-path 1: local saturation produced zero new e-nodes/e-classes -> skip MIP!
            if sat_egraph.total_size() == prev_nodes
                && sat_egraph.number_of_classes() == prev_classes
            {
                let scope_set: HashSet<Id> =
                    scope.iter().map(|&id| current_egraph.find(id)).collect();
                unparticipated.retain(|&id| !scope_set.contains(&current_egraph.find(id)));
                continue;
            }

            let saturated = wrap_pruned_egraph(sat_egraph, current_root, node_count, output_count);

            match HardwareCostExtractor::from_saturated(&saturated).solve(
                md_limit,
                level_mul_costs,
                MODSWITCH_COST,
            ) {
                Ok(out) if out.total_cost < best_cost - 1e-9 => {
                    // Strict improvement: prune egraph, update metrics, and record dirty neighborhood.
                    let (pruned, new_root, next_unparticipated, next_dirty) =
                        prune_from_selected_nodes(
                            &saturated.egraph,
                            saturated.root,
                            &out.selected_nodes,
                            &scope,
                            &unparticipated,
                            &dirty_classes,
                        );
                    current_egraph = pruned;
                    current_root = new_root;
                    unparticipated = next_unparticipated;
                    dirty_classes = next_dirty;

                    best_cost = out.total_cost;
                    best_md = out.md;
                    best_mc = out.mc;
                    best_expr = out.expr;

                    metrics = analyze_pruned_dag(
                        &current_egraph,
                        current_root,
                        Some(md_limit),
                        level_mul_costs,
                    );
                }
                _ => {
                    // Fast-path 2: zero improvement or timeout -> keep current_egraph as-is
                    // without rebuilding EGraph or recomputing DagMetrics!
                    let scope_set: HashSet<Id> =
                        scope.iter().map(|&id| current_egraph.find(id)).collect();
                    unparticipated.retain(|&id| !scope_set.contains(&current_egraph.find(id)));
                }
            }
        }

        if epoch_start_cost - best_cost <= 1e-6 {
            break;
        }
    }

    let elapsed_ms = t0.elapsed().as_millis();
    println!(
        "[Sweep][D={md_limit:2}] Done in {:5} ms -> MD={best_md:2}, MC={best_mc:2}, HW_Cost={best_cost:10.2} us",
        elapsed_ms
    );
    flush_out();

    Ok(SweepOutcome {
        budget_d: md_limit,
        achieved_md: best_md,
        achieved_mc: best_mc,
        best_cost,
        best_expr,
        elapsed_ms,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let total_t0 = Instant::now();
    let program = fs::read_to_string(INPUT_DAG_PATH)?;
    let parsed = dag_parser::ProgramDag::parse(&program)
        .map_err(|e| io::Error::other(format!("Failed to parse {INPUT_DAG_PATH}: {e}")))?;
    let node_count = parsed.node_count();
    let output_count = parsed.output_count();

    println!("Input DAG: {INPUT_DAG_PATH}");
    println!("Arithmetic/input nodes: {node_count}");

    let original = evaluator::evaluate_dag(&program)
        .map_err(|e| io::Error::other(format!("Failed to evaluate original DAG: {e}")))?;
    println!(
        "Original DAG stats: MD={}, MC={}, MD^2*MC={}, reachable_nodes={}",
        original.stats.md,
        original.stats.mc,
        original.stats.fhe_cost,
        original.stats.total_nodes
    );
    flush_out();

    let (raw_egraph, raw_root) = parsed
        .to_egraph()
        .map_err(|e| io::Error::other(format!("Failed to build raw EGraph: {e}")))?;

    // 1. Phase 1: Reduce MD and capture feasible checkpoints across the MD range.
    let checkpoints = run_phase1_md_checkpoints(raw_egraph, raw_root, node_count, output_count);

    // 2. Parallel Outer MD Sweep across all D in [D_min, D_orig].
    let d_min = *checkpoints.keys().next().unwrap_or(&0);
    let d_max = *checkpoints.keys().next_back().unwrap_or(&0);
    let budgets: Vec<usize> = (d_min..=d_max).collect();

    println!(
        "\n========== Parallel Outer MD Sweep (D = {d_min}..={d_max}, {} tasks) ==========",
        budgets.len()
    );
    flush_out();

    let outcomes: Vec<Result<SweepOutcome, String>> = thread::scope(|s| {
        let handles: Vec<_> = budgets
            .iter()
            .map(|&d| {
                let ckpts_ref = &checkpoints;
                s.spawn(move || {
                    let level_mul_costs = seal_n16384_demo_costs(d);
                    run_phase2_hw_cost(ckpts_ref, node_count, output_count, d, &level_mul_costs)
                })
            })
            .collect();

        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|_| Err("Worker thread panicked".to_string())))
            .collect()
    });

    // 3. Deduplicate best DAG per achieved MD state and save in exact `dag.txt` format.
    fs::create_dir_all(OUTPUT_DIR)?;
    let mut best_by_md: BTreeMap<usize, SweepOutcome> = BTreeMap::new();

    for res in outcomes {
        match res {
            Ok(out) => {
                best_by_md
                    .entry(out.achieved_md)
                    .and_modify(|existing| {
                        if out.best_cost < existing.best_cost - 1e-9 {
                            *existing = out.clone();
                        }
                    })
                    .or_insert(out);
            }
            Err(err) => {
                eprintln!("[Sweep] Skipped due to solver error: {err}");
            }
        }
    }

    println!("\n========== Pareto Summary (Optimal DAG per MD State) ==========");
    println!(
        "{:<6} {:<6} {:<14} {:<10} {:<30}",
        "MD", "MC", "HW_Cost (us)", "Time(ms)", "Saved_DAG_File"
    );
    for (md, out) in &best_by_md {
        let out_path = format!("{OUTPUT_DIR}/dag_md{md}.txt");
        write_recexpr_dag_text(&out_path, &out.best_expr)?;

        // Self-check: verify the saved file parses cleanly with ProgramDag::parse.
        let written = fs::read_to_string(&out_path)?;
        dag_parser::ProgramDag::parse(&written).map_err(|e| {
            io::Error::other(format!("Self-check failed on generated {out_path}: {e}"))
        })?;

        println!(
            "{:<6} {:<6} {:<14.2} {:<10} {:<30}",
            md, out.achieved_mc, out.best_cost, out.elapsed_ms, out_path
        );
    }

    println!(
        "\nAll {} MD-state optimal DAGs saved to `{OUTPUT_DIR}/` in {:.2}s total.",
        best_by_md.len(),
        total_t0.elapsed().as_secs_f64()
    );
    flush_out();

    Ok(())
}
