//! Compact a live DAG, sharing commutative pairs without reordering its slots.
use crate::dag::{Dag, DagId, DagKey};
use crate::pricing::Analysis;
use fhe_cost_model::CostTable;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Op {
    Add,
    Mul,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Pair(Op, usize, usize);
impl Pair {
    // Only this lookup key is commutative. Keep DagKey and stored operand order intact.
    fn key(self) -> Self {
        Self(self.0, self.1.min(self.2), self.1.max(self.2))
    }
    fn node(self) -> DagKey {
        match self.0 {
            Op::Add => DagKey::Add(self.1, self.2),
            Op::Mul => DagKey::Mul(self.1, self.2),
        }
    }
    fn read(node: &DagKey) -> Option<Self> {
        match *node {
            DagKey::Add(a, b) => Some(Self(Op::Add, a, b)),
            DagKey::Mul(a, b) => Some(Self(Op::Mul, a, b)),
            _ => None,
        }
    }
}

pub struct Snapshot {
    dag: Dag,
    source_map: Vec<Option<DagId>>,
    state: Analysis,
}

impl Snapshot {
    pub fn new(src: &Dag, prices: &CostTable, limit: usize) -> Result<Self, String> {
        if limit > prices.config().max_depth {
            return Err("budget exceeds price coverage".into());
        }
        let mut live = vec![false; src.nodes().len()];
        for &r in src.roots() {
            *live.get_mut(r).ok_or("invalid output")? = true;
        }
        for i in (0..live.len()).rev() {
            if !live[i] {
                continue;
            }
            if let Some(Pair(_, a, b)) = Pair::read(&src.nodes()[i]) {
                if a >= i || b >= i {
                    return Err("non-topological input".into());
                }
                live[a] = true;
                live[b] = true;
            }
        }
        let mut source_map = vec![None; live.len()];
        let mut nodes = Vec::new();
        let mut inputs = HashMap::new();
        let mut pairs = HashMap::new();
        for (i, node) in src.nodes().iter().enumerate() {
            if !live[i] {
                continue;
            }
            let id = if let Some(Pair(op, a, b)) = Pair::read(node) {
                let p = Pair(op, source_map[a].unwrap(), source_map[b].unwrap());
                *pairs.entry(p.key()).or_insert_with(|| {
                    nodes.push(p.node());
                    nodes.len() - 1
                })
            } else if let DagKey::Symbol(s) = node {
                *inputs.entry(s).or_insert_with(|| {
                    nodes.push(node.clone());
                    nodes.len() - 1
                })
            } else {
                return Err(format!("unsupported operation at node {i}"));
            };
            source_map[i] = Some(id);
        }
        let dag = Dag::from_parts(
            nodes,
            src.roots()
                .iter()
                .map(|&i| source_map[i].unwrap())
                .collect(),
        );
        let state = dag.analyze(prices)?;
        if state.md > limit {
            return Err("starting DAG exceeds depth budget".into());
        }
        Ok(Self {
            dag,
            source_map,
            state,
        })
    }
    pub fn dag(&self) -> &Dag {
        &self.dag
    }
    pub fn source_map(&self) -> &[Option<DagId>] {
        &self.source_map
    }
    pub fn analysis(&self) -> &Analysis {
        &self.state
    }
}
