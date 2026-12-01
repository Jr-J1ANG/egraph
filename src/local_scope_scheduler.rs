//! Guided Local Scope Selection & Multi-Pass Driver for MD + Hardware-Cost Optimization.
//!
//! Works directly with `egg_local`'s `prune()` and `unparticipated` tracking:
//! - Phase 1 (`ScopeMode::ReduceMd`): Critical-Path-Guided (slack == 0) seed & parent selection.
//! - Phase 2 (`ScopeMode::ReduceHardwareCost`): Hotspot-Cost-Guided (highest W[l]) seed & parent selection.
//! - Multi-Pass (Epoch) loop: refills `unparticipated` after each full pass if global metric improved.

use crate::lang::FheLang;
use egg::{EGraph, Id, Language};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScopeMode {
    /// Phase 1: Focus on critical-path (slack == 0) multiplications to reduce global MD.
    ReduceMd,
    /// Phase 2: Focus on highest hardware-cost (lowest level / most limbs) multiplications.
    ReduceHardwareCost,
}

/// Per-eclass DAG metrics computed on a pruned (1-enode-per-eclass) EGraph.
#[derive(Clone, Debug)]
pub struct DagMetrics {
    pub asap: HashMap<Id, usize>,
    pub alap: HashMap<Id, usize>,
    pub slack: HashMap<Id, usize>,
    pub is_mul: HashMap<Id, bool>,
    /// Estimated hardware cost of each e-class (Mul gets W[alap - 1], others 0.0).
    pub hw_cost: HashMap<Id, f64>,
    pub global_md: usize,
}

/// Compute ASAP, ALAP, slack, and per-node hardware cost on a pruned EGraph.
///
/// `md_budget`: if `Some(D)` (Phase 2), ALAP is anchored at `D` (Eager ModSwitch semantics).
/// If `None` (Phase 1), ALAP is anchored at `global_md`.
pub fn analyze_pruned_dag(
    egraph: &EGraph<FheLang, ()>,
    root: Id,
    md_budget: Option<usize>,
    level_mul_costs: &[f64],
) -> DagMetrics {
    let root = egraph.find(root);

    // 1. Collect post-order topological traversal from root.
    let mut visited = HashSet::new();
    let mut post_order = Vec::new();
    fn dfs_post(
        id: Id,
        egraph: &EGraph<FheLang, ()>,
        visited: &mut HashSet<Id>,
        post_order: &mut Vec<Id>,
    ) {
        let id = egraph.find(id);
        if !visited.insert(id) {
            return;
        }
        if let Some(node) = egraph[id].nodes.first() {
            for &child in node.children() {
                dfs_post(child, egraph, visited, post_order);
            }
        }
        post_order.push(id);
    }
    dfs_post(root, egraph, &mut visited, &mut post_order);

    // 2. Forward pass: ASAP depth.
    let mut asap = HashMap::with_capacity(post_order.len());
    let mut is_mul = HashMap::with_capacity(post_order.len());
    for &id in &post_order {
        let Some(node) = egraph[id].nodes.first() else {
            asap.insert(id, 0);
            is_mul.insert(id, false);
            continue;
        };
        let mul = matches!(node, FheLang::Mul(_));
        is_mul.insert(id, mul);
        let max_child = node
            .children()
            .iter()
            .map(|&c| *asap.get(&egraph.find(c)).unwrap_or(&0))
            .max()
            .unwrap_or(0);
        asap.insert(id, max_child + if mul { 1 } else { 0 });
    }

    let global_md = *asap.get(&root).unwrap_or(&0);
    let target_d = md_budget.unwrap_or(global_md).max(global_md);

    // 3. Backward pass: ALAP depth (anchor root at target_d).
    let mut alap = HashMap::with_capacity(post_order.len());
    for &id in &post_order {
        alap.insert(id, target_d);
    }
    for &id in post_order.iter().rev() {
        let cur_alap = alap[&id];
        let mul = *is_mul.get(&id).unwrap_or(&false);
        let child_limit = cur_alap.saturating_sub(if mul { 1 } else { 0 });
        if let Some(node) = egraph[id].nodes.first() {
            for &child in node.children() {
                let c = egraph.find(child);
                let entry = alap.entry(c).or_insert(target_d);
                if child_limit < *entry {
                    *entry = child_limit;
                }
            }
        }
    }

    // 4. Slack and per-node hardware cost.
    let mut slack = HashMap::with_capacity(post_order.len());
    let mut hw_cost = HashMap::with_capacity(post_order.len());
    for &id in &post_order {
        let a = asap[&id];
        let l = alap[&id];
        slack.insert(id, l.saturating_sub(a));

        if *is_mul.get(&id).unwrap_or(&false) && l > 0 {
            let input_level = l - 1;
            let cost = level_mul_costs
                .get(input_level)
                .copied()
                .unwrap_or_else(|| *level_mul_costs.last().unwrap_or(&1.0));
            hw_cost.insert(id, cost);
        } else {
            hw_cost.insert(id, 0.0);
        }
    }

    DagMetrics {
        asap,
        alap,
        slack,
        is_mul,
        hw_cost,
        global_md,
    }
}

/// Guided parent lookup: instead of picking an arbitrary parent, prefer parents
/// that align with the current optimization objective (critical path or high cost).
fn find_guided_parent_enode(
    egraph: &EGraph<FheLang, ()>,
    child: Id,
    root: Id,
    mode: ScopeMode,
    metrics: &DagMetrics,
) -> Option<(Id, Id)> {
    let child = egraph.find(child);
    let root = egraph.find(root);

    let mut best: Option<((i64, i64), Id, Id)> = None;

    for parent_enode_id in egraph[child].parents() {
        let parent_class = egraph.find(parent_enode_id);
        if parent_class == root {
            continue;
        }
        let Some(parent_enode) = egraph.nodes().get(usize::from(parent_enode_id)) else {
            continue;
        };
        if !parent_enode
            .children()
            .iter()
            .any(|&id| egraph.find(id) == child)
        {
            continue;
        }

        let p_slack = *metrics.slack.get(&parent_class).unwrap_or(&usize::MAX);
        let p_mul = *metrics.is_mul.get(&parent_class).unwrap_or(&false);
        let p_cost_scaled = (*metrics.hw_cost.get(&parent_class).unwrap_or(&0.0) * 1000.0) as i64;

        let score = match mode {
            ScopeMode::ReduceMd => {
                let on_cp = if p_slack == 0 { 1 } else { 0 };
                let is_mul_bonus = if p_mul { 1 } else { 0 };
                (on_cp * 10 + is_mul_bonus, -(p_slack as i64))
            }
            ScopeMode::ReduceHardwareCost => {
                let is_arith = matches!(parent_enode, FheLang::Mul(_) | FheLang::Add(_));
                (p_cost_scaled, if is_arith { 1 } else { 0 })
            }
        };

        if best.map_or(true, |(best_score, _, _)| score > best_score) {
            best = Some((score, parent_class, parent_enode_id));
        }
    }

    best.map(|(_, p_class, p_enode)| (p_class, p_enode))
}

fn collect_subtree(
    egraph: &EGraph<FheLang, ()>,
    class_id: Id,
    enode_id: Option<Id>,
    depth: usize,
    root: Id,
    forced_child_enode: Option<(Id, Id)>,
    scope: &mut Vec<Id>,
    seen: &mut HashSet<Id>,
    expanded_depth: &mut HashMap<Id, usize>,
) {
    let class_id = egraph.find(class_id);
    let root = egraph.find(root);
    if class_id == root {
        return;
    }

    seen.insert(class_id);
    if expanded_depth
        .get(&class_id)
        .is_some_and(|&prev| prev >= depth)
    {
        return;
    }
    expanded_depth.insert(class_id, depth);

    let node = if let Some(id) = enode_id {
        egraph.nodes().get(usize::from(id))
    } else {
        egraph[class_id].nodes.first()
    };
    let Some(node) = node else {
        return;
    };

    if !scope.contains(&class_id) {
        scope.push(class_id);
    }
    if depth == 0 {
        return;
    }

    for &child_id in node.children() {
        let child = egraph.find(child_id);
        if child == root {
            continue;
        }
        let child_enode_id = forced_child_enode
            .filter(|(forced_class, _)| egraph.find(*forced_class) == child)
            .map(|(_, forced_enode)| forced_enode);
        collect_subtree(
            egraph,
            child,
            child_enode_id,
            depth - 1,
            root,
            None,
            scope,
            seen,
            expanded_depth,
        );
    }
}

/// Select the next `local_scope` from `unparticipated` using guided seed & parent selection.
///
/// Keeps the same 2-hop grandparent-rooted neighborhood (<= 7 e-classes) as `main.rs`
/// so local saturation stays fast and bounded.
pub fn choose_guided_scope(
    egraph: &EGraph<FheLang, ()>,
    unparticipated: &[Id],
    root: Id,
    mode: ScopeMode,
    metrics: &DagMetrics,
) -> Vec<Id> {
    let root = egraph.find(root);

    // 1. Pick the highest-priority seed from `unparticipated`.
    let seed = unparticipated
        .iter()
        .map(|&id| egraph.find(id))
        .filter(|&id| id != root)
        .max_by_key(|&id| {
            let slack = *metrics.slack.get(&id).unwrap_or(&usize::MAX);
            let is_mul = *metrics.is_mul.get(&id).unwrap_or(&false);
            let cost_scaled = (*metrics.hw_cost.get(&id).unwrap_or(&0.0) * 1000.0) as i64;
            let asap = *metrics.asap.get(&id).unwrap_or(&0) as i64;

            match mode {
                ScopeMode::ReduceMd => {
                    let on_cp = if slack == 0 { 1 } else { 0 };
                    let mul_prio = if is_mul { 1 } else { 0 };
                    (on_cp, mul_prio, -(slack as i64), asap)
                }
                ScopeMode::ReduceHardwareCost => {
                    let mul_prio = if is_mul { 1 } else { 0 };
                    (mul_prio, cost_scaled, -(slack as i64), -asap)
                }
            }
        });

    let Some(seed) = seed else {
        return Vec::new();
    };

    // 2. Climb up to 2 hops along guided parents to form a grandparent-rooted window.
    let (scope_root, scope_root_enode, forced_child_enode) =
        match find_guided_parent_enode(egraph, seed, root, mode, metrics) {
            Some((parent, parent_enode)) => {
                match find_guided_parent_enode(egraph, parent, root, mode, metrics) {
                    Some((grandparent, grandparent_enode)) => (
                        grandparent,
                        Some(grandparent_enode),
                        Some((parent, parent_enode)),
                    ),
                    None => (parent, Some(parent_enode), None),
                }
            }
            None => (seed, None, None),
        };

    let mut scope = Vec::new();
    let mut seen = HashSet::new();
    let mut expanded_depth = HashMap::new();
    collect_subtree(
        egraph,
        scope_root,
        scope_root_enode,
        2,
        root,
        forced_child_enode,
        &mut scope,
        &mut seen,
        &mut expanded_depth,
    );

    if seed != root && seen.insert(seed) {
        scope.push(seed);
    }
    scope.sort_unstable();
    scope
}

/// Refill `unparticipated` with all non-root canonical e-classes for the next Epoch.
pub fn refill_unparticipated(egraph: &EGraph<FheLang, ()>, root: Id) -> Vec<Id> {
    let root = egraph.find(root);
    let mut list: Vec<Id> = egraph
        .classes()
        .map(|c| egraph.find(c.id))
        .filter(|&id| id != root)
        .collect();
    list.sort_unstable();
    list.dedup();
    list
}

/// Ready-to-use demo cost table from your SEAL N=16384 (scale=2^40) benchmark:
/// Fixed (results1.csv) + Immediate/Relin (relin_results1.csv) in microseconds.
/// Index `l` = input ciphertext level (0 = freshest / 9 limbs, 7 = deepest / 2 limbs).
pub fn seal_n16384_demo_costs(md_limit: usize) -> Vec<f64> {
    // avg_us(mul) + avg_us(relin) for N=16384, scale=2^40
    const TABLE: [f64; 8] = [
        1509.85 + 16047.03, // level 0 (9 limbs)
        1339.57 + 13143.16, // level 1 (8 limbs)
        1175.06 + 10519.60, // level 2 (7 limbs)
        1002.63 + 8150.82,  // level 3 (6 limbs)
        834.10 + 6087.79,   // level 4 (5 limbs)
        669.01 + 4359.75,   // level 5 (4 limbs)
        486.05 + 2919.03,   // level 6 (3 limbs)
        308.03 + 1769.40,   // level 7 (2 limbs)
    ];
    (0..md_limit)
        .map(|l| TABLE.get(l).copied().unwrap_or(*TABLE.last().unwrap()))
        .collect()
}
