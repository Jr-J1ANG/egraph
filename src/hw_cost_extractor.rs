//! Global Level-Indexed Hardware-Cost DAG Extraction with an MD Upper Bound.
//!
//! For a saturated e-graph, a user-supplied `md_limit = D`, and a decoupled
//! hardware cost lookup table `level_mul_costs[0..D]` (where index `l` is the
//! input ciphertext level of a multiplication, i.e., l = 0 is the freshest /
//! most expensive level with the most RNS limbs, and l = D - 1 is the deepest /
//! cheapest level), this module solves the exact mixed-integer linear program:
//!
//!   minimise   sum_{n in Mul} sum_{d = min_depth(n)}^{D} W[d - 1] * y[n, d]
//!              + (optional) modswitch_cost * sum_edges slack_levels
//!   subject to extracted multiplication depth <= D
//!              valid rooted acyclic DAG with shared e-classes
//!
//! Design notes:
//! - Completely decoupled from `fhe_cost_model`: only takes `&[f64]`.
//! - Allows legal Eager ModSwitch (EVA / HECATE semantics): non-critical
//!   multiplications may be scheduled at a deeper level `d` (cheaper W[d-1])
//!   up to the global MD budget `D`. Set `modswitch_cost > 0.0` to penalize
//!   each proactive level drop, or `0.0` for pure multiplication cost.

use crate::egraph_builder::SaturatedEGraph;
use crate::lang::FheLang;

use egg::{EGraph, Id, Language, RecExpr};
use good_lp::highs;
use good_lp::{
    variable, Expression, ProblemVariables, Solution, SolutionStatus, SolverModel, Variable,
    WithTimeLimit,
};

use std::collections::{HashMap, HashSet, VecDeque};

/// Maximum wall-clock time for one Level-Indexed MIP solve.
const HW_COST_EXTRACTION_TIMEOUT_SECS: f64 = 1000.0;

/// Result of a Level-Indexed Hardware-Cost extraction.
#[derive(Clone, Debug)]
pub struct HardwareExtractionOutput {
    /// Extracted expression (DAG serialized as RecExpr).
    pub expr: RecExpr<FheLang>,
    /// Optimal global hardware cost (multiplication + optional modswitch).
    pub total_cost: f64,
    /// Actual achieved multiplicative depth (<= md_limit).
    pub md: usize,
    /// Actual multiplicative complexity (unique selected Mul e-classes).
    pub mc: usize,
    /// Canonical e-class ID -> selected e-node (for `egg::prune` / `ExtractorInfo`).
    pub selected_nodes: HashMap<Id, FheLang>,
    /// Canonical e-class ID -> scheduled output depth (for Mul, input level = depth - 1).
    pub node_depths: HashMap<Id, usize>,
}

/// Global MIP extractor minimizing hardware cost subject to `MD <= md_limit`.
pub struct HardwareCostExtractor<'a> {
    egraph: &'a EGraph<FheLang, ()>,
    root: Id,
}

#[derive(Clone)]
struct NodeRecord {
    owner: usize,
    node: FheLang,
    children: Vec<usize>,
    is_mul: bool,
    min_depth: usize,
    selected: Variable,
    /// For Mul e-nodes only: `(output_depth d, binary variable y[n, d])`
    /// where `d in min_depth..=md_limit` and input level is `d - 1`.
    level_vars: Vec<(usize, Variable)>,
}

impl<'a> HardwareCostExtractor<'a> {
    pub fn new(egraph: &'a EGraph<FheLang, ()>, root: Id) -> Self {
        Self {
            egraph,
            root: egraph.find(root),
        }
    }

    pub fn from_saturated(saturated: &'a SaturatedEGraph) -> Self {
        Self::new(&saturated.egraph, saturated.root)
    }

    /// Solve `min hardware_cost` subject to `MD <= md_limit`.
    ///
    /// - `md_limit`: global multiplicative depth upper bound `D`.
    /// - `level_mul_costs`: slice of length >= `D`, where `level_mul_costs[l]`
    ///   is the hardware cost (Fixed + Immediate) of a multiplication whose
    ///   inputs are at ciphertext level `l` (`0 <= l < D`).
    /// - `modswitch_cost`: optional per-level-drop cost for Eager ModSwitch
    ///   (pass `0.0` if ignored).
    pub fn solve(
        &self,
        md_limit: usize,
        level_mul_costs: &[f64],
        modswitch_cost: f64,
    ) -> Result<HardwareExtractionOutput, String> {
        if md_limit > 0 && level_mul_costs.len() < md_limit {
            return Err(format!(
                "level_mul_costs length ({}) is smaller than md_limit ({md_limit})",
                level_mul_costs.len()
            ));
        }

        let class_ids = collect_root_reachable_classes(self.egraph, self.root);
        if class_ids.is_empty() {
            return Err("Cannot extract from an empty e-graph".to_string());
        }

        let mut class_index = HashMap::with_capacity(class_ids.len());
        for (index, id) in class_ids.iter().copied().enumerate() {
            class_index.insert(id, index);
        }

        let root = self.egraph.find(self.root);
        let root_index = *class_index.get(&root).ok_or_else(|| {
            "The requested extraction root is not in the root-reachable e-class set".to_string()
        })?;
        let class_count = class_ids.len();

        let min_depth_lb = compute_min_depth_lower_bounds(self.egraph, &class_ids, &class_index);
        match min_depth_lb[root_index] {
            Some(lb) if lb <= md_limit => {}
            Some(lb) => {
                return Err(format!(
                    "MD bound {md_limit} is infeasible: root lower-bound MD is {lb}"
                ));
            }
            None => {
                return Err(
                    "The output root has no finite acyclic derivation in the saturated e-graph"
                        .to_string(),
                );
            }
        }

        let mut variables = ProblemVariables::new();

        // u[c] = 1 iff e-class c is used in the extracted DAG.
        let used: Vec<Variable> = (0..class_count)
            .map(|_| variables.add(variable().binary()))
            .collect();

        // Continuous depth witness h[c] in [0, D] and topological rank witness.
        let depth: Vec<Variable> = (0..class_count)
            .map(|_| variables.add(variable().min(0.0).max(md_limit as f64)))
            .collect();

        let rank: Vec<Variable> = (0..class_count)
            .map(|_| variables.add(variable().min(0.0).max(class_count as f64)))
            .collect();

        let mut records = Vec::<NodeRecord>::new();
        let mut nodes_by_class = vec![Vec::<usize>::new(); class_count];

        for (owner, class_id) in class_ids.iter().copied().enumerate() {
            'node: for node in &self.egraph[class_id].nodes {
                let mut children = Vec::with_capacity(node.children().len());
                let mut child_depth_lb = 0usize;

                for child in node.children() {
                    let canonical_child = self.egraph.find(*child);
                    let child_index = *class_index.get(&canonical_child).ok_or_else(|| {
                        format!(
                            "Canonical child e-class {:?} missing from root-reachable model",
                            canonical_child
                        )
                    })?;

                    if child_index == owner {
                        continue 'node;
                    }
                    let Some(lb) = min_depth_lb[child_index] else {
                        continue 'node;
                    };

                    child_depth_lb = child_depth_lb.max(lb);
                    children.push(child_index);
                }

                let is_mul = matches!(node, FheLang::Mul(_));
                let node_min_depth = child_depth_lb + if is_mul { 1 } else { 0 };
                if node_min_depth > md_limit {
                    continue;
                }

                let selected = variables.add(variable().binary());
                let mut level_vars = Vec::new();
                if is_mul {
                    for d in node_min_depth..=md_limit {
                        level_vars.push((d, variables.add(variable().binary())));
                    }
                }

                let record_index = records.len();
                records.push(NodeRecord {
                    owner,
                    node: node.clone(),
                    children,
                    is_mul,
                    min_depth: node_min_depth,
                    selected,
                    level_vars,
                });
                nodes_by_class[owner].push(record_index);
            }
        }

        if nodes_by_class[root_index].is_empty() {
            return Err(format!(
                "MD bound {md_limit} is infeasible: no root implementation remains after pruning"
            ));
        }

        let mut parent_records = vec![Vec::<usize>::new(); class_count];
        for (record_index, record) in records.iter().enumerate() {
            let mut unique_children = HashSet::new();
            for &child in &record.children {
                if unique_children.insert(child) {
                    parent_records[child].push(record_index);
                }
            }
        }

        // Objective: sum_{n in Mul} sum_{d} W[d - 1] * y[n, d] (+ optional modswitch cost).
        let mut objective = Expression::from(0.0);
        for record in &records {
            if record.is_mul {
                for &(d, y_var) in &record.level_vars {
                    let input_level = d - 1;
                    objective += level_mul_costs[input_level] * y_var;
                }
            }
        }

        // Optional Eager ModSwitch slack variables per (record, child) edge.
        let mut ms_edge_vars: Vec<(usize, usize, Variable)> = Vec::new();
        if modswitch_cost > 0.0 {
            for (rec_idx, record) in records.iter().enumerate() {
                // Skip virtual Outputs root or leaves
                if record.owner == root_index || record.children.is_empty() {
                    continue;
                }
                for &child in &record.children {
                    let ms_var = variables.add(variable().min(0.0).max(md_limit as f64));
                    objective += modswitch_cost * ms_var;
                    ms_edge_vars.push((rec_idx, child, ms_var));
                }
            }
        }

        let mut model = variables.minimise(objective).using(highs);

        // 1. Root must be used.
        model = model.with((used[root_index] - 1.0).eq(0.0));

        // 2. Every used e-class selects exactly one e-node: sum x[n] = u[c].
        for (class, record_indices) in nodes_by_class.iter().enumerate() {
            let mut selected_sum = Expression::from(0.0);
            for &record_index in record_indices {
                selected_sum += records[record_index].selected;
            }
            model = model.with((selected_sum - used[class]).eq(0.0));
        }

        // 3. Link depth and rank witnesses to used[c].
        for class in 0..class_count {
            model = model.with((depth[class] - (md_limit as f64) * used[class]).leq(0.0));
            if let Some(lb) = min_depth_lb[class] {
                model = model.with((depth[class] - (lb as f64) * used[class]).geq(0.0));
            }
            model = model.with((rank[class] - (class_count as f64) * used[class]).leq(0.0));
        }

        // 4. Child requirement & parent reachability.
        for record in &records {
            for &child in &record.children {
                model = model.with((record.selected - used[child]).leq(0.0));
            }
        }
        for class in 0..class_count {
            if class == root_index {
                continue;
            }
            let mut selected_parent_sum = Expression::from(0.0);
            for &record_index in &parent_records[class] {
                selected_parent_sum += records[record_index].selected;
            }
            model = model.with((used[class] - selected_parent_sum).leq(0.0));
        }

        // 5. Level-indexed binding for Mul e-nodes.
        let big_d = md_limit as f64;
        for record in &records {
            if !record.is_mul {
                continue;
            }
            let mut y_sum = Expression::from(0.0);
            let mut weighted_d = Expression::from(0.0);
            for &(d, y_var) in &record.level_vars {
                y_sum += y_var;
                weighted_d += (d as f64) * y_var;
            }
            // sum_d y[n, d] == x[n]
            model = model.with((y_sum - record.selected).eq(0.0));

            // When x[n] = 1, depth[owner] == sum_d d * y[n, d].
            model = model.with((depth[record.owner] - weighted_d.clone()).geq(0.0));
            model = model.with(
                (depth[record.owner] - weighted_d - big_d * (1.0 - record.selected)).leq(0.0),
            );
        }

        // 6. Acyclicity (rank) and multiplicative depth constraints.
        let rank_big_m = class_count as f64 + 1.0;
        for record in &records {
            let increment = if record.is_mul { 1.0 } else { 0.0 };

            if record.min_depth != 0 {
                model = model.with(
                    (depth[record.owner] - (record.min_depth as f64) * record.selected).geq(0.0),
                );
            }

            for &child in &record.children {
                let acyclic = rank[child] - rank[record.owner] + rank_big_m * record.selected;
                model = model.with(acyclic.leq(rank_big_m - 1.0));

                let depth_big_m = big_d + increment;
                let md_constraint =
                    depth[child] - depth[record.owner] + depth_big_m * record.selected;
                model = model.with(md_constraint.leq(depth_big_m - increment));
            }
        }

        // 7. Optional Eager ModSwitch level-drop constraints:
        //    ms >= (depth[owner] - increment) - depth[child] - D * (1 - x[n])
        for (rec_idx, child, ms_var) in ms_edge_vars {
            let record = &records[rec_idx];
            let increment = if record.is_mul { 1.0 } else { 0.0 };
            let expr = ms_var - (depth[record.owner] - increment - depth[child])
                + big_d * (1.0 - record.selected);
            model = model.with(expr.geq(0.0));
        }

        let solution = model
            .with_time_limit(HW_COST_EXTRACTION_TIMEOUT_SECS)
            .solve()
            .map_err(|error| {
                format!(
                    "Hardware-cost MIP failed for MD <= {md_limit} within {:.1}s (HiGHS: {error})",
                    HW_COST_EXTRACTION_TIMEOUT_SECS
                )
            })?;

        match solution.status() {
            SolutionStatus::Optimal => {}
            status => {
                return Err(format!(
                    "Hardware-cost MIP did not prove optimality for MD <= {md_limit}: {:?}",
                    status
                ));
            }
        }

        // Extract selected e-nodes, depths, MC, MD, and total cost.
        let mut selected_nodes: HashMap<Id, FheLang> = HashMap::new();
        let mut node_depths: HashMap<Id, usize> = HashMap::new();
        let mut mc = 0usize;
        let mut max_md = 0usize;
        let mut total_cost = 0.0f64;

        for (class_idx, &class_id) in class_ids.iter().enumerate() {
            if solution.value(used[class_idx]) < 0.5 {
                continue;
            }
            let d_val = solution.value(depth[class_idx]).round() as usize;
            node_depths.insert(class_id, d_val);
            if d_val > max_md {
                max_md = d_val;
            }

            let chosen_rec_idx = nodes_by_class[class_idx]
                .iter()
                .copied()
                .find(|&idx| solution.value(records[idx].selected) > 0.5)
                .ok_or_else(|| {
                    format!(
                        "Inconsistent MIP solution: used e-class {:?} has no selected e-node",
                        class_id
                    )
                })?;

            let rec = &records[chosen_rec_idx];
            selected_nodes.insert(class_id, rec.node.clone());
            if rec.is_mul {
                mc += 1;
                if let Some(&(chosen_d, _)) = rec
                    .level_vars
                    .iter()
                    .find(|&&(_, y_var)| solution.value(y_var) > 0.5)
                {
                    total_cost += level_mul_costs[chosen_d - 1];
                }
            }
        }

        let expr = build_rec_expr(root, self.egraph, &selected_nodes)?;

        Ok(HardwareExtractionOutput {
            expr,
            total_cost,
            md: max_md,
            mc,
            selected_nodes,
            node_depths,
        })
    }
}

fn collect_root_reachable_classes(egraph: &EGraph<FheLang, ()>, root: Id) -> Vec<Id> {
    let root = egraph.find(root);
    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    let mut order = Vec::new();

    if visited.insert(root) {
        queue.push_back(root);
    }

    while let Some(class_id) = queue.pop_front() {
        order.push(class_id);
        for node in &egraph[class_id].nodes {
            for &child in node.children() {
                let c = egraph.find(child);
                if visited.insert(c) {
                    queue.push_back(c);
                }
            }
        }
    }
    order
}

fn compute_min_depth_lower_bounds(
    egraph: &EGraph<FheLang, ()>,
    class_ids: &[Id],
    class_index: &HashMap<Id, usize>,
) -> Vec<Option<usize>> {
    let n = class_ids.len();
    let mut lb: Vec<Option<usize>> = vec![None; n];
    let mut changed = true;

    while changed {
        changed = false;
        for (idx, &class_id) in class_ids.iter().enumerate() {
            for node in &egraph[class_id].nodes {
                let mut max_child = 0usize;
                let mut all_ready = true;
                for &child in node.children() {
                    let c_idx = class_index[&egraph.find(child)];
                    if let Some(c_lb) = lb[c_idx] {
                        max_child = max_child.max(c_lb);
                    } else {
                        all_ready = false;
                        break;
                    }
                }
                if !all_ready {
                    continue;
                }
                let cand = max_child + if matches!(node, FheLang::Mul(_)) { 1 } else { 0 };
                if lb[idx].map_or(true, |cur| cand < cur) {
                    lb[idx] = Some(cand);
                    changed = true;
                }
            }
        }
    }
    lb
}

fn build_rec_expr(
    root: Id,
    egraph: &EGraph<FheLang, ()>,
    selected_nodes: &HashMap<Id, FheLang>,
) -> Result<RecExpr<FheLang>, String> {
    let mut expr = RecExpr::default();
    let mut memo: HashMap<Id, Id> = HashMap::new();

    fn dfs(
        id: Id,
        egraph: &EGraph<FheLang, ()>,
        selected_nodes: &HashMap<Id, FheLang>,
        expr: &mut RecExpr<FheLang>,
        memo: &mut HashMap<Id, Id>,
    ) -> Result<Id, String> {
        let canonical = egraph.find(id);
        if let Some(&new_id) = memo.get(&canonical) {
            return Ok(new_id);
        }
        let mut node = selected_nodes
            .get(&canonical)
            .ok_or_else(|| format!("Missing selected e-node for e-class {:?}", canonical))?
            .clone();

        let mut err = None;
        node.update_children(|child| match dfs(child, egraph, selected_nodes, expr, memo) {
            Ok(mapped) => mapped,
            Err(e) => {
                err = Some(e);
                child
            }
        });
        if let Some(e) = err {
            return Err(e);
        }

        let new_id = expr.add(node);
        memo.insert(canonical, new_id);
        Ok(new_id)
    }

    dfs(root, egraph, selected_nodes, &mut expr, &mut memo)?;
    Ok(expr)
}
