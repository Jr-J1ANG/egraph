//! Global Level-Indexed Hardware-Cost DAG Extraction with an MD Upper Bound.
//!
//! Fast MIP formulation for HiGHS:
//! 1. Tight per-class depth upper bounds `max_depth_ub[c]` (reverse pass from root <= D),
//!    restricting `y[n, d]` binary variables strictly to `node_min_depth..=max_depth_ub[owner]`.
//! 2. Single-node e-class variable sharing: e-classes with only 1 candidate e-node reuse
//!    `used[c]` directly as `selected[n]`, cutting binary variables and constraints in half.
//! 3. Tarjan SCC decomposition: `rank` big-M acyclicity variables/constraints are generated
//!    ONLY for e-classes inside non-trivial strongly connected components (cycles).
//! 4. Practical per-solve time limit (`5.0s`) so pathological local symmetry never stalls a sweep.

use crate::egraph_builder::SaturatedEGraph;
use crate::lang::FheLang;

use egg::{EGraph, Id, Language, RecExpr};
use good_lp::highs;
use good_lp::{
    variable, Expression, ProblemVariables, Solution, SolutionStatus, SolverModel, Variable,
    WithTimeLimit,
};

use std::collections::{HashMap, HashSet, VecDeque};

/// Per-solve wall-clock limit (seconds).
const HW_COST_EXTRACTION_TIMEOUT_SECS: f64 = 5.0;

/// Result of a Level-Indexed Hardware-Cost extraction.
#[derive(Clone, Debug)]
pub struct HardwareExtractionOutput {
    pub expr: RecExpr<FheLang>,
    pub total_cost: f64,
    pub md: usize,
    pub mc: usize,
    pub selected_nodes: HashMap<Id, FheLang>,
    pub node_depths: HashMap<Id, usize>,
}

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
    /// `(output_depth d, binary variable y[n, d])` for `d in min_depth..=max_depth_ub[owner]`.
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

        let max_depth_ub = compute_max_depth_upper_bounds(
            self.egraph,
            &class_ids,
            &class_index,
            root_index,
            md_limit,
        );

        // First pass: filter valid candidate e-nodes per e-class before creating MIP variables.
        #[derive(Clone)]
        struct FilteredCand {
            node: FheLang,
            children: Vec<usize>,
            is_mul: bool,
            min_depth: usize,
        }

        let mut filtered_by_class: Vec<Vec<FilteredCand>> = vec![Vec::new(); class_count];
        for (owner, class_id) in class_ids.iter().copied().enumerate() {
            let owner_ub = max_depth_ub[owner].min(md_limit);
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
                if node_min_depth > owner_ub {
                    continue;
                }

                filtered_by_class[owner].push(FilteredCand {
                    node: node.clone(),
                    children,
                    is_mul,
                    min_depth: node_min_depth,
                });
            }
        }

        if filtered_by_class[root_index].is_empty() {
            return Err(format!(
                "MD bound {md_limit} is infeasible: no root implementation remains after pruning"
            ));
        }

        let mut variables = ProblemVariables::new();

        let used: Vec<Variable> = (0..class_count)
            .map(|_| variables.add(variable().binary()))
            .collect();

        let depth: Vec<Variable> = (0..class_count)
            .map(|c| {
                let ub = max_depth_ub[c].min(md_limit) as f64;
                variables.add(variable().min(0.0).max(ub))
            })
            .collect();

        let mut records = Vec::<NodeRecord>::new();
        let mut nodes_by_class = vec![Vec::<usize>::new(); class_count];

        for (owner, cands) in filtered_by_class.into_iter().enumerate() {
            let owner_ub = max_depth_ub[owner].min(md_limit);
            let single_cand = cands.len() == 1;
            for cand in cands {
                // If an e-class has only 1 candidate e-node, reuse `used[owner]` directly!
                let selected = if single_cand {
                    used[owner]
                } else {
                    variables.add(variable().binary())
                };

                let mut level_vars = Vec::new();
                if cand.is_mul {
                    for d in cand.min_depth..=owner_ub {
                        level_vars.push((d, variables.add(variable().binary())));
                    }
                }

                let record_index = records.len();
                records.push(NodeRecord {
                    owner,
                    node: cand.node,
                    children: cand.children,
                    is_mul: cand.is_mul,
                    min_depth: cand.min_depth,
                    selected,
                    level_vars,
                });
                nodes_by_class[owner].push(record_index);
            }
        }

        // Identify cyclic SCCs so rank variables/constraints are added ONLY where cycles exist.
        let scc_id = compute_cyclic_sccs(class_count, &records);
        let mut rank: Vec<Option<Variable>> = vec![None; class_count];
        let mut scc_sizes: HashMap<usize, usize> = HashMap::new();
        for &sid in scc_id.iter().flatten() {
            *scc_sizes.entry(sid).or_insert(0) += 1;
        }
        for c in 0..class_count {
            if let Some(sid) = scc_id[c] {
                let sz = scc_sizes[&sid] as f64;
                rank[c] = Some(variables.add(variable().min(0.0).max(sz)));
            }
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

        let mut ms_edge_vars: Vec<(usize, usize, Variable)> = Vec::new();
        if modswitch_cost > 0.0 {
            for (rec_idx, record) in records.iter().enumerate() {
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

        // 2. Every used e-class selects exactly one e-node (skip trivial 1-node classes where selected == used).
        for (class, record_indices) in nodes_by_class.iter().enumerate() {
            if record_indices.len() == 1 {
                continue;
            }
            let mut selected_sum = Expression::from(0.0);
            for &record_index in record_indices {
                selected_sum += records[record_index].selected;
            }
            model = model.with((selected_sum - used[class]).eq(0.0));
        }

        // 3. Link depth and rank witnesses to used[c].
        for class in 0..class_count {
            let ub = max_depth_ub[class].min(md_limit) as f64;
            if ub > 0.0 {
                model = model.with((depth[class] - ub * used[class]).leq(0.0));
            }
            if let Some(lb) = min_depth_lb[class] {
                if lb > 0 {
                    model = model.with((depth[class] - (lb as f64) * used[class]).geq(0.0));
                }
            }
            if let (Some(r_var), Some(sid)) = (rank[class], scc_id[class]) {
                let sz = scc_sizes[&sid] as f64;
                model = model.with((r_var - sz * used[class]).leq(0.0));
            }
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
        for record in &records {
            if !record.is_mul {
                continue;
            }
            let owner_ub = max_depth_ub[record.owner].min(md_limit) as f64;
            let mut y_sum = Expression::from(0.0);
            let mut weighted_d = Expression::from(0.0);
            for &(d, y_var) in &record.level_vars {
                y_sum += y_var;
                weighted_d += (d as f64) * y_var;
            }
            model = model.with((y_sum - record.selected).eq(0.0));
            model = model.with((depth[record.owner] - weighted_d.clone()).geq(0.0));
            model = model.with(
                (depth[record.owner] - weighted_d - owner_ub * (1.0 - record.selected)).leq(0.0),
            );
        }

        // 6. Acyclicity (only within same cyclic SCC) and multiplicative depth constraints.
        for record in &records {
            let increment = if record.is_mul { 1.0 } else { 0.0 };
            let owner_scc = scc_id[record.owner];

            if record.min_depth != 0 {
                model = model.with(
                    (depth[record.owner] - (record.min_depth as f64) * record.selected).geq(0.0),
                );
            }

            for &child in &record.children {
                if let (Some(sid_o), Some(sid_c)) = (owner_scc, scc_id[child]) {
                    if sid_o == sid_c {
                        let r_owner = rank[record.owner].unwrap();
                        let r_child = rank[child].unwrap();
                        let r_big_m = scc_sizes[&sid_o] as f64 + 1.0;
                        let acyclic = r_child - r_owner + r_big_m * record.selected;
                        model = model.with(acyclic.leq(r_big_m - 1.0));
                    }
                }

                let child_ub = max_depth_ub[child].min(md_limit) as f64;
                let depth_big_m = child_ub + increment;
                let md_constraint =
                    depth[child] - depth[record.owner] + depth_big_m * record.selected;
                model = model.with(md_constraint.leq(depth_big_m - increment));
            }
        }

        // 7. Optional Eager ModSwitch level-drop constraints.
        let big_d = md_limit as f64;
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
                    "Hardware-cost MIP did not prove optimality for MD <= {md_limit} within {:.1}s: {:?}",
                    HW_COST_EXTRACTION_TIMEOUT_SECS, status
                ));
            }
        }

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

fn compute_max_depth_upper_bounds(
    egraph: &EGraph<FheLang, ()>,
    class_ids: &[Id],
    class_index: &HashMap<Id, usize>,
    root_index: usize,
    md_limit: usize,
) -> Vec<usize> {
    let n = class_ids.len();
    let mut ub = vec![0usize; n];
    ub[root_index] = md_limit;

    let mut changed = true;
    while changed {
        changed = false;
        for (owner, &class_id) in class_ids.iter().enumerate() {
            let cur_ub = ub[owner];
            for node in &egraph[class_id].nodes {
                let inc = if matches!(node, FheLang::Mul(_)) { 1 } else { 0 };
                let allowed_child_ub = cur_ub.saturating_sub(inc);
                for &child in node.children() {
                    let c_idx = class_index[&egraph.find(child)];
                    if allowed_child_ub > ub[c_idx] {
                        ub[c_idx] = allowed_child_ub;
                        changed = true;
                    }
                }
            }
        }
    }
    ub
}

fn compute_cyclic_sccs(class_count: usize, records: &[NodeRecord]) -> Vec<Option<usize>> {
    let mut adj = vec![Vec::<usize>::new(); class_count];
    for rec in records {
        for &child in &rec.children {
            adj[rec.owner].push(child);
        }
    }

    struct Tarjan<'a> {
        adj: &'a [Vec<usize>],
        index: usize,
        indices: Vec<Option<usize>>,
        lowlink: Vec<usize>,
        on_stack: Vec<bool>,
        stack: Vec<usize>,
        result: Vec<Option<usize>>,
        next_scc: usize,
    }

    impl<'a> Tarjan<'a> {
        fn strongconnect(&mut self, v: usize) {
            self.indices[v] = Some(self.index);
            self.lowlink[v] = self.index;
            self.index += 1;
            self.stack.push(v);
            self.on_stack[v] = true;

            for &w in &self.adj[v] {
                if self.indices[w].is_none() {
                    self.strongconnect(w);
                    self.lowlink[v] = self.lowlink[v].min(self.lowlink[w]);
                } else if self.on_stack[w] {
                    self.lowlink[v] = self.lowlink[v].min(self.indices[w].unwrap());
                }
            }

            if self.lowlink[v] == self.indices[v].unwrap() {
                let mut comp = Vec::new();
                loop {
                    let w = self.stack.pop().unwrap();
                    self.on_stack[w] = false;
                    comp.push(w);
                    if w == v {
                        break;
                    }
                }
                if comp.len() > 1 {
                    let sid = self.next_scc;
                    self.next_scc += 1;
                    for u in comp {
                        self.result[u] = Some(sid);
                    }
                }
            }
        }
    }

    let mut t = Tarjan {
        adj: &adj,
        index: 0,
        indices: vec![None; class_count],
        lowlink: vec![0; class_count],
        on_stack: vec![false; class_count],
        stack: Vec::new(),
        result: vec![None; class_count],
        next_scc: 0,
    };

    for v in 0..class_count {
        if t.indices[v].is_none() {
            t.strongconnect(v);
        }
    }

    t.result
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
