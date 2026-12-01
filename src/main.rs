use egg::{EGraph, Id, Language, RecExpr};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::{self, Write};

use egraph_builder::{saturate_egraph_local, InputKind, SaturatedEGraph};
use hw_cost_extractor::HardwareCostExtractor;
use local_scope_scheduler::{
    analyze_pruned_dag, choose_guided_scope, refill_unparticipated, seal_n16384_demo_costs,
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

// dag.txt is read from the current working directory.
const INPUT_DAG_PATH: &str = "dag.txt";
/// Maximum multi-pass epochs for Phase 1 (MD reduction) and Phase 2 (HW cost).
const MAX_EPOCHS_MD: usize = 3;
const MAX_EPOCHS_HW: usize = 5;
/// Optional per-level-drop cost for Eager ModSwitch (0.0 = pure Mul+Relin cost).
const MODSWITCH_COST: f64 = 0.0;

/// Serialize a RecExpr<FheLang> to the benchmark `n{i} = ... / outputs = ...` format.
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
        if id == last_idx && op.eq_ignore_ascii_case("outputs") {
            let outs = children
                .iter()
                .map(|c| format!("n{}", usize::from(*c)))
                .collect::<Vec<_>>()
                .join(", ");
            writeln!(file, "outputs = {outs}")?;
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
    writeln!(file, "outputs = n{last_idx}")?;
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

/// Self-contained prune mirroring `egg_local/src/prune.rs` semantics,
/// accepting `selected_nodes: &HashMap<Id, FheLang>` directly from `HardwareCostExtractor`.
fn prune_from_selected_nodes(
    saturated: &EGraph<lang::FheLang, ()>,
    root: Id,
    selected_nodes: &HashMap<Id, lang::FheLang>,
    local_scope: &[Id],
    unparticipated: &[Id],
) -> (EGraph<lang::FheLang, ()>, Id, Vec<Id>) {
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

    (pruned, rebuilt_root, new_unparticipated)
}

/// Phase 1: Critical-Path-Guided Local MD Reduction with Multi-Pass Epochs.
///
/// Records a checkpoint `(EGraph, root)` the first time each global MD `d` is reached,
/// so Phase 2 can start every `md_limit = D` sweep from a compact, already-feasible DAG.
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

    for epoch in 1..=MAX_EPOCHS_MD {
        let epoch_start_md = best_md;
        let mut unparticipated = refill_unparticipated(&current_egraph, current_root);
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
            round += 1;
        }

        if best_md >= epoch_start_md {
            println!("[Phase 1] Converged at Epoch {epoch} with min MD = {best_md}.");
            break;
        }
    }

    checkpoints
}

/// Phase 2: Hotspot-Cost-Guided Local Hardware-Cost Optimization for a fixed `md_limit = D`.
///
/// Strictly maintains `MD <= md_limit` and monotonically non-increasing global hardware cost.
fn run_phase2_hw_cost(
    start_egraph: EGraph<lang::FheLang, ()>,
    start_root: Id,
    node_count: usize,
    output_count: usize,
    md_limit: usize,
    level_mul_costs: &[f64],
) -> Result<(RecExpr<lang::FheLang>, f64, usize, usize), String> {
    println!("\n---------- Phase 2: Hardware-Cost Optimization (MD <= {md_limit}) ----------");

    let mut current_egraph = start_egraph;
    let mut current_root = current_egraph.find(start_root);

    // Baseline exact evaluation on the starting DAG.
    let init_sat =
        wrap_pruned_egraph(current_egraph.clone(), current_root, node_count, output_count);
    let init_out = HardwareCostExtractor::from_saturated(&init_sat).solve(
        md_limit,
        level_mul_costs,
        MODSWITCH_COST,
    )?;
    let mut best_expr = init_out.expr;
    let mut best_cost = init_out.total_cost;
    let mut best_md = init_out.md;
    let mut best_mc = init_out.mc;

    println!(
        "[Phase 2][D={md_limit}] Baseline: cost={best_cost:.2}, MD={best_md}, MC={best_mc}"
    );

    for epoch in 1..=MAX_EPOCHS_HW {
        let epoch_start_cost = best_cost;
        let mut unparticipated = refill_unparticipated(&current_egraph, current_root);
        let mut round = 1usize;

        while !unparticipated.is_empty() {
            let metrics = analyze_pruned_dag(
                &current_egraph,
                current_root,
                Some(md_limit),
                level_mul_costs,
            );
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

            let sat_egraph = saturate_egraph_local(current_egraph.clone(), scope.clone());
            let saturated = wrap_pruned_egraph(sat_egraph, current_root, node_count, output_count);

            let out = HardwareCostExtractor::from_saturated(&saturated).solve(
                md_limit,
                level_mul_costs,
                MODSWITCH_COST,
            )?;

            // Monotonic acceptance + prune.
            if out.total_cost <= best_cost + 1e-9 {
                let (pruned, new_root, next_unparticipated) = prune_from_selected_nodes(
                    &saturated.egraph,
                    saturated.root,
                    &out.selected_nodes,
                    &scope,
                    &unparticipated,
                );
                current_egraph = pruned;
                current_root = new_root;
                unparticipated = next_unparticipated;

                if out.total_cost < best_cost - 1e-9 {
                    best_cost = out.total_cost;
                    best_md = out.md;
                    best_mc = out.mc;
                    best_expr = out.expr;
                }
            } else {
                // Safeguard rollback: skip this scope without regressing.
                let failed_scope: HashSet<Id> = scope
                    .iter()
                    .map(|&id| current_egraph.find(id))
                    .collect();
                unparticipated.retain(|&id| !failed_scope.contains(&current_egraph.find(id)));
            }

            println!(
                "[Phase 2][D={md_limit}][Epoch {epoch}][Round {round}] scope={}, rem={}, best_cost={best_cost:.2}, MD={best_md}, MC={best_mc}",
                scope.len(),
                unparticipated.len(),
            );
            round += 1;
        }

        if epoch_start_cost - best_cost <= 1e-6 {
            println!(
                "[Phase 2][D={md_limit}] Converged at Epoch {epoch}: cost={best_cost:.2}, MD={best_md}, MC={best_mc}"
            );
            break;
        }
    }

    Ok((best_expr, best_cost, best_md, best_mc))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let program = fs::read_to_string(INPUT_DAG_PATH)?;
    let parsed = dag_parser::ProgramDag::parse(&program)
        .map_err(|e| io::Error::other(format!("Failed to parse {INPUT_DAG_PATH}: {e}")))?;
    let node_count = parsed.node_count();
    let output_count = parsed.output_count();

    println!("Input DAG: {INPUT_DAG_PATH}");
    println!("Arithmetic/input nodes: {node_count}");

    // Measure the original DAG as written, before any rewriting or extraction.
    let original = evaluator::evaluate_dag(&program)
        .map_err(|e| io::Error::other(format!("Failed to evaluate original DAG: {e}")))?;
    println!(
        "Original DAG stats: MD={}, MC={}, MD^2*MC={}, reachable_nodes={}",
        original.stats.md,
        original.stats.mc,
        original.stats.fhe_cost,
        original.stats.total_nodes
    );

    let (raw_egraph, raw_root) = parsed
        .to_egraph()
        .map_err(|e| io::Error::other(format!("Failed to build raw EGraph: {e}")))?;

    // 1. Phase 1: Reduce MD and capture feasible checkpoints across the MD range.
    let checkpoints = run_phase1_md_checkpoints(raw_egraph, raw_root, node_count, output_count);

    // 2. Outer MD Sweep: for each target budget D in [D_min, D_orig], run Phase 2.
    let d_min = *checkpoints.keys().next().unwrap_or(&0);
    let d_max = *checkpoints.keys().next_back().unwrap_or(&0);

    println!("\n========== Outer MD Sweep (D = {d_min}..={d_max}) ==========");
    let mut summary_rows: Vec<(usize, usize, usize, f64)> = Vec::new();

    for d in d_min..=d_max {
        // Pick the closest checkpoint whose MD <= d (largest key <= d).
        let Some((_, (ckpt_egraph, ckpt_root))) = checkpoints.range(..=d).next_back() else {
            continue;
        };

        // Decoupled hardware cost table: swap `seal_n16384_demo_costs(d)` with
        // `fhe_cost_model` queries once your full hardware model is calibrated.
        let level_mul_costs = seal_n16384_demo_costs(d);

        match run_phase2_hw_cost(
            ckpt_egraph.clone(),
            *ckpt_root,
            node_count,
            output_count,
            d,
            &level_mul_costs,
        ) {
            Ok((best_expr, best_cost, achieved_md, achieved_mc)) => {
                summary_rows.push((d, achieved_md, achieved_mc, best_cost));
                let out_path = format!("hw_opt_dag_D{d}.txt");
                write_recexpr_dag_text(&out_path, &best_expr)?;
            }
            Err(err) => {
                eprintln!("[Sweep][D={d}] Skipped due to solver error: {err}");
            }
        }
    }

    println!("\n========== Pareto Summary (Budget D vs Hardware Cost) ==========");
    println!("{:<8} {:<8} {:<8} {:<16}", "Budget_D", "MD", "MC", "HW_Cost (us)");
    for (d, md, mc, cost) in summary_rows {
        println!("{:<8} {:<8} {:<8} {:<16.2}", d, md, mc, cost);
    }

    Ok(())
}
