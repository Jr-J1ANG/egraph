use super::*;

/// Optimistic cost of a partial selection. Call only after ensure_exact.
/// High requests propagate through the intersection of feasible alternatives.
/// The scratch space is shared by siblings but reset at every cut.
pub(super) struct Floor {
    align: Vec<f64>,
    bundle: Vec<f64>,
    forced: Vec<Option<usize>>,
}
impl Floor {
    pub(super) fn new(n: usize, prices: &CostTable, d: usize) -> Self {
        let mut align = vec![0.];
        let mut bundle = vec![f64::INFINITY; d + 1];
        for (i, row) in prices.rows().iter().take(d).enumerate() {
            align.push(align[i] + row.modswitch);
            bundle[i] = row.bundle;
        }
        // The final h can rise, and a deeper bundle can be cheaper.
        for i in (0..d).rev() {
            bundle[i] = bundle[i].min(bundle[i + 1]);
        }
        Self {
            align,
            bundle,
            forced: vec![None; n],
        }
    }

    pub(super) fn estimate(
        &mut self,
        pool: &Pool,
        prices: &CostTable,
        s: &State,
    ) -> Result<(f64, usize), String> {
        let mut cost = prices
            .score_fixed(&s.mul, &s.align)
            .map_err(|e| e.to_string())?;
        let mut md = s.md;
        let d = self.align.len() - 1;
        self.forced[..s.next].fill(None);
        for i in (0..s.next).rev() {
            let h = match (s.pending[i], self.forced[i]) {
                (None, None) => continue,
                (None, Some(h)) => h,
                (Some((l, h)), q) => {
                    // The observed low can only decrease. A propagated lower
                    // bound on a new request is NOT an observed low endpoint.
                    let h = h.max(q.unwrap_or(0));
                    cost += self.align[h] - self.align[l];
                    h
                }
            };
            let row = &pool.choices[i];
            md = md.max(h + row[0].depth);
            if md > d {
                return Ok((f64::INFINITY, md));
            }
            let feasible = &row[..row.partition_point(|c| c.depth <= d - h)];
            let must_mul = feasible.iter().all(|c| c.mul);
            if must_mul {
                cost += self.bundle[h];
            }
            let q = h + usize::from(must_mul);
            // Every final choice lies in feasible. All its common children
            // will be needed, once per class even for squares or shared DAGs.
            for &j in &feasible[0].children {
                if feasible[1..].iter().all(|c| c.children.contains(&j)) {
                    self.forced[j] = Some(self.forced[j].unwrap_or(0).max(q));
                }
            }
        }
        Ok((cost, md))
    }
}
