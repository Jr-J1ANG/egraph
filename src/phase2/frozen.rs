//! A replayable snapshot of the reachable class union, before any depth filtering.
//! The per-class e-node order and the original class IDs are part of the file.
//! Replay never calls the runner or relies on egg allocating the same IDs.
use super::*;
use crate::dag_parser::ProgramDag;
use fhe_cost_model::{Alignment, Analytical, TableConfig};
use std::fmt::Write;

pub struct Frozen {
    pool: Pool,
    nodes: HashMap<Id, Vec<L>>,
    pub old_cost: f64,
    pub budget: usize,
    prices: CostTable,
    pub root: Id,
    pub scope: Vec<(Id, Id)>,
    pub saturation: String,
}

pub struct Replay {
    pub best: Option<(f64, usize, Dag)>,
    pub stats: Stats,
}

pub fn dag_text(dag: &Dag) -> String {
    let mut text = String::new();
    for (i, node) in dag.nodes().iter().enumerate() {
        let rhs = match node {
            DagKey::Symbol(v) => v.to_owned(),
            DagKey::Add(a, b) => format!("n{a} + n{b}"),
            DagKey::Mul(a, b) => format!("n{a} * n{b}"),
            _ => unreachable!("arithmetic inputs were checked at capture"),
        };
        writeln!(text, "n{i} = {rhs}").unwrap();
    }
    let slots: Vec<_> = dag.roots().iter().map(|i| format!("n{i}")).collect();
    writeln!(text, "outputs = {}", slots.join(", ")).unwrap();
    text
}

pub(super) fn encode(
    g: &Graph,
    root: Id,
    old: &Dag,
    prices: &CostTable,
    d: usize,
    scope: &[Id],
    stop: &str,
) -> Result<String, String> {
    let pool = Pool::new(g, root)?;
    let cfg = prices.config();
    let mut s = format!(
        "P2A1 {} {} {} {} {:?}\n",
        cfg.polynomial_degree, cfg.output_limbs, cfg.max_depth, d, cfg.alignment
    );
    for row in prices.rows() {
        writeln!(s, "price {} {}", row.bundle, row.modswitch).unwrap();
    }
    writeln!(s, "stop {stop}").unwrap();
    // First pair is the primary seed. Store pre-union ID and its image.
    write!(s, "scope {}", scope.len()).unwrap();
    for &id in scope {
        write!(s, " {} {}", id, g.find(id)).unwrap();
    }
    writeln!(s, "\nroot {} {}", g.find(root), pool.slots.len()).unwrap();
    for &i in &pool.slots {
        writeln!(s, "slot {}", pool.ids[i]).unwrap();
    }
    writeln!(s, "classes {}", pool.ids.len()).unwrap();
    for &v in &pool.ids {
        writeln!(s, "class {v} {}", g[v].nodes.len()).unwrap();
        for n in &g[v].nodes {
            match n {
                L::Symbol(x) if !x.to_string().contains(char::is_whitespace) => {
                    writeln!(s, "s {x}")
                }
                L::Add([a, b]) => writeln!(s, "+ {} {}", g.find(*a), g.find(*b)),
                L::Mul([a, b]) => writeln!(s, "* {} {}", g.find(*a), g.find(*b)),
                _ => return Err("unsupported snapshot node".into()),
            }
            .unwrap();
        }
    }
    writeln!(s, "incumbent {}\nold", old.analyze(prices)?.cost).unwrap();
    s.push_str(&dag_text(old));
    Ok(s)
}

struct Tokens<'a>(std::str::SplitWhitespace<'a>);
impl<'a> Tokens<'a> {
    fn token(&mut self) -> Result<&'a str, String> {
        self.0.next().ok_or_else(|| "incomplete pool".into())
    }
    fn expect(&mut self, word: &str) -> Result<(), String> {
        if self.token()? != word {
            return Err(format!("expected {word}"));
        }
        Ok(())
    }
    fn num(&mut self) -> Result<usize, String> {
        self.token()?.parse().map_err(|_| "invalid number".into())
    }
    fn id(&mut self) -> Result<Id, String> {
        let v = self.num()?;
        if usize::from(Id::from(v)) != v {
            return Err("class ID overflow".into());
        }
        Ok(Id::from(v))
    }
    fn price(&mut self) -> Result<f64, String> {
        self.token()?.parse().map_err(|_| "invalid price".into())
    }
}

impl Frozen {
    /// Version 1 accepts the project's analytical defaults only. Refuse a
    /// different price table rather than silently changing the objective.
    pub fn parse(text: &str) -> Result<Self, String> {
        let (head, old) = text.split_once("\nold\n").ok_or("missing incumbent")?;
        let (header, body) = head
            .split_once("\nstop ")
            .ok_or("missing saturation status")?;
        let (stop, body) = body.split_once('\n').ok_or("missing pool")?;
        let mut t = Tokens(header.split_whitespace());
        t.expect("P2A1")?;
        let mut config = TableConfig::new(t.num()?, t.num()?, t.num()?);
        let budget = t.num()?;
        if budget > config.max_depth || config.max_depth > header.len() {
            return Err("invalid budget or table length".into());
        }
        config.alignment = match t.token()? {
            "Copy" => Alignment::Copy,
            "ZeroCopy" => Alignment::ZeroCopy,
            _ => return Err("unknown alignment".into()),
        };
        let prices =
            CostTable::analytical(config, Analytical::default()).map_err(|e| e.to_string())?;
        for row in prices.rows() {
            t.expect("price")?;
            if t.price()? != row.bundle || t.price()? != row.modswitch {
                return Err("price row mismatch".into());
            }
        }
        if t.0.next().is_some() {
            return Err("extra price data".into());
        }
        let mut t = Tokens(body.split_whitespace());
        t.expect("scope")?;
        let mut scope = vec![];
        for _ in 0..t.num()? {
            scope.push((t.id()?, t.id()?));
        }
        t.expect("root")?;
        let root = t.id()?;
        let mut slots = vec![];
        for _ in 0..t.num()? {
            t.expect("slot")?;
            slots.push(t.id()?);
        }
        t.expect("classes")?;
        let mut ids = vec![];
        let mut nodes = HashMap::new();
        for _ in 0..t.num()? {
            t.expect("class")?;
            let id = t.id()?;
            if id == root || nodes.contains_key(&id) {
                return Err("non-unique class".into());
            }
            let mut row = vec![];
            for _ in 0..t.num()? {
                let node = match t.token()? {
                    "s" => L::Symbol(t.token()?.into()),
                    "+" => L::Add([t.id()?, t.id()?]),
                    "*" => L::Mul([t.id()?, t.id()?]),
                    _ => return Err("bad e-node".into()),
                };
                row.push(node);
            }
            ids.push(id);
            nodes.insert(id, row);
        }
        t.expect("incumbent")?;
        let old_cost = t.price()?;
        if t.0.next().is_some() {
            return Err("trailing pool data".into());
        }
        let old = ProgramDag::parse(old)?.to_dag()?;
        let a = old.analyze(&prices)?;
        if a.cost != old_cost || a.md > budget || old.roots().len() != slots.len() {
            return Err("incumbent mismatch".into());
        }
        let pool = Pool::compile(ids, &slots, |v| &nodes[&v], |v| v)?;
        Ok(Self {
            pool,
            nodes,
            old_cost,
            budget,
            prices,
            root,
            scope,
            saturation: stop.to_owned(),
        })
    }

    pub fn replay(&self, merge: bool, limit: Option<usize>) -> Result<Replay, String> {
        self.replay_mode(
            if merge {
                Strategy::Merge
            } else {
                Strategy::Dfs
            },
            limit,
        )
    }

    pub fn replay_mode(&self, strategy: Strategy, limit: Option<usize>) -> Result<Replay, String> {
        self.replay_budgeted(strategy, limit, None)
    }

    pub fn replay_budgeted(
        &self,
        strategy: Strategy,
        limit: Option<usize>,
        time: Option<std::time::Duration>,
    ) -> Result<Replay, String> {
        let (winner, stats) = search(
            &self.pool,
            &self.prices,
            self.budget,
            limit,
            strategy,
            self.old_cost,
            time,
        )?;
        let best = if let Some((cost, w)) = winner {
            // Rebuild the live DAG without CSE, preserving each original slot.
            let mut map = HashMap::new();
            let mut keys = vec![];
            for (&v, pick) in self.pool.ids.iter().zip(w.selected) {
                let Some(index) = pick else {
                    continue;
                };
                let at = |c: Id| map.get(&c).copied().ok_or("missing selected dependency");
                let key = match self.nodes[&v][index] {
                    L::Symbol(s) => DagKey::Symbol(s.to_string()),
                    L::Add([a, b]) => DagKey::Add(at(a)?, at(b)?),
                    L::Mul([a, b]) => DagKey::Mul(at(a)?, at(b)?),
                    _ => return Err("unexpected frozen node".into()),
                };
                map.insert(v, keys.len());
                keys.push(key);
            }
            let slots = self
                .pool
                .slots
                .iter()
                .map(|&i| map.get(&self.pool.ids[i]).copied().ok_or("missing output"))
                .collect::<Result<_, _>>()?;
            let dag = Dag::from_parts(keys, slots);
            let a = dag.analyze(&self.prices)?;
            if a.md != w.md
                || a.md > self.budget
                || a.cost != cost
                || a.mul != w.mul
                || a.switches != w.align
                || a.nodes.iter().any(|n| n.demands.range().is_none())
            {
                return Err("replayed graph verification failed".into());
            }
            Some((cost, a.md, dag))
        } else {
            None
        };
        Ok(Replay { best, stats })
    }
}
