//! Exact full-graph oracle. Slots describe arithmetic; demands are per distinct parent.
use crate::dag::{Dag, DagId, DagKey};
use fhe_cost_model::{CostTable, Unit};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Consumer {
    pub parent: DagId,
    /// Bit 0: left input. Bit 1: right input. A square has both bits.
    pub slots: u8,
}

#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct Demands(Vec<(usize, usize)>);
impl Demands {
    pub fn counts(&self) -> &[(usize, usize)] {
        &self.0
    }
    pub fn range(&self) -> Option<(usize, usize)> {
        Some((self.0.first()?.0, self.0.last()?.0))
    }
    pub(crate) fn add(&mut self, q: usize) {
        match self.0.binary_search_by_key(&q, |p| p.0) {
            Ok(i) => self.0[i].1 += 1,
            Err(i) => self.0.insert(i, (q, 1)),
        }
    }
}

#[derive(Default, Debug)]
pub struct NodeState {
    pub forward: usize,
    pub consumers: Vec<Consumer>,
    pub exports: Vec<usize>,
    pub demands: Demands,
}
impl NodeState {
    pub fn slack(&self, budget: usize) -> Option<usize> {
        budget.checked_sub(self.forward + self.demands.range()?.1)
    }
}
#[derive(Debug)]
pub struct Analysis {
    /// Indexed by DAG id. Unreachable nodes have no demands or consumers.
    pub nodes: Vec<NodeState>,
    pub md: usize,
    pub mul: Vec<usize>,
    pub switches: Vec<usize>,
    pub cost: f64,
    pub unit: Unit,
}
impl Dag {
    /// Price the explicitly supplied graph without introducing any CSE.
    /// Includes inputs and additions in shared alignment. Histograms start at k=1.
    pub fn analyze(&self, prices: &CostTable) -> Result<Analysis, String> {
        let k = prices.config().max_depth;
        let mut nodes = Vec::with_capacity(self.nodes().len());
        for (id, node) in self.nodes().iter().enumerate() {
            let forward = match *node {
                DagKey::Symbol(_) => 0,
                DagKey::Add(a, b) | DagKey::Mul(a, b) if a < id && b < id => {
                    let prev: &[NodeState] = &nodes;
                    prev[a].forward.max(prev[b].forward)
                        + usize::from(matches!(node, DagKey::Mul(..)))
                }
                _ => {
                    return Err(format!(
                        "node {id}: expected topological ciphertext inputs and binary +/*"
                    ));
                }
            };
            nodes.push(NodeState {
                forward,
                ..Default::default()
            });
        }
        let mut md = 0;
        for (slot, &id) in self.roots().iter().enumerate() {
            let root = nodes.get_mut(id).ok_or("invalid output")?;
            root.exports.push(slot);
            root.demands.add(0);
            md = md.max(root.forward);
        }
        if md > k {
            return Err(format!("MD {md} exceeds table depth {k}"));
        }
        let mut mul = vec![0; k];
        let mut starts = vec![0; k + 1];
        let mut stops = vec![0; k + 1];
        for id in (0..nodes.len()).rev() {
            let Some((l, h)) = nodes[id].demands.range() else {
                continue;
            };
            starts[l] += 1;
            stops[h] += 1;
            let op = &self.nodes()[id];
            if let DagKey::Mul(a, b) | DagKey::Add(a, b) = *op {
                let q = if matches!(op, DagKey::Mul(..)) {
                    mul[h] += 1;
                    h + 1
                } else {
                    h
                };
                let mut send = |child: usize, slots| {
                    nodes[child].consumers.push(Consumer { parent: id, slots });
                    nodes[child].demands.add(q);
                };
                if a == b {
                    send(a, 3)
                } else {
                    send(a, 1);
                    send(b, 2)
                }
            }
        }
        let mut active = 0;
        let switches: Vec<_> = (0..k)
            .map(|i| {
                active += starts[i];
                active -= stops[i];
                active
            })
            .collect();
        let cost = prices.score(&mul, &switches).map_err(|e| e.to_string())?;
        Ok(Analysis {
            nodes,
            md,
            mul,
            switches,
            cost,
            unit: prices.unit(),
        })
    }
}
