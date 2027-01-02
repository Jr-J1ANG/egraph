//! Beam layers share a topological cut, including for inactive classes.
//! A completed minimum-depth witness survives any subsequent time/width cut.
use super::*;
use std::collections::hash_map::Entry;

struct Candidate {
    state: State,
    paid: (u64, usize),
    lower: (u64, usize),
}

pub(super) fn run(
    pool: &Pool,
    prices: &CostTable,
    d: usize,
    width: usize,
    p: &mut Progress,
) -> Result<(), String> {
    if width == 0 {
        return Err("beam width must be positive".into());
    }
    memo::ensure_exact(pool.ids.len(), prices, d)?;
    if p.expired() {
        return Ok(());
    }
    // Save the state immediately before the first real choice. The seed is
    // a feasible incumbent, never a substitute for searching its own path.
    let mut seed = State::initial(pool, prices.config().max_depth);
    let mut fork = None;
    p.stats.peak_stack = 1;
    while seed.next > 0 {
        let i = seed.next - 1;
        if let Some((l, h)) = seed.pending[i] {
            if !p.decision() {
                return Ok(());
            }
            let row = &pool.choices[i];
            let n = row.partition_point(|c| c.depth <= d - h);
            p.stats.depth_rejects += row.len() - n;
            if n == 0 {
                return Ok(());
            }
            if n > 1 && fork.is_none() {
                fork = Some(seed.clone());
                p.stats.peak_stack = 2;
            }
            seed.pending[i] = None;
            seed.take(i, &row[0], l, h);
        }
        seed.next = i;
    }
    if !p.leaf(prices, seed)? {
        return Ok(());
    }
    let Some(first) = fork else {
        return Ok(());
    };
    let mut floor = bound::Floor::new(pool.ids.len(), prices, d);
    let mut front = vec![first];
    p.stats.peak_beam = 1;
    let mut ids: HashMap<Vec<u8>, usize> = HashMap::new();
    let mut layer: Vec<Candidate> = vec![];
    while !front.is_empty() {
        if p.expired() {
            return Ok(());
        }
        let i = front[0].next - 1;
        // Fold the forced run up to the next possible split into this step.
        let mut cut = i;
        while cut > 0 && pool.choices[cut - 1].get(1).is_none_or(|c| c.depth > d) {
            cut -= 1;
        }
        ids.clear();
        let count = front.len();
        for (j, mut parent) in front.drain(..).enumerate() {
            debug_assert_eq!(parent.next, i + 1);
            parent.next = i;
            let req = parent.pending[i].take();
            let row = &pool.choices[i];
            let feasible = if let Some((_, h)) = req {
                if !p.decision() {
                    return Ok(());
                }
                let n = row.partition_point(|c| c.depth <= d - h);
                p.stats.depth_rejects += row.len() - n;
                n
            } else {
                1
            };
            let mut src = Some(parent);
            'choices: for pick in 0..feasible {
                if p.expired() {
                    return Ok(());
                }
                let mut s = if pick + 1 == feasible {
                    src.take().unwrap()
                } else {
                    src.as_ref().unwrap().clone()
                };
                p.stats.peak_stack = p
                    .stats
                    .peak_stack
                    .max(count - j + layer.len() + usize::from(src.is_some()));
                if let Some((l, h)) = req {
                    s.take(i, &row[pick], l, h);
                }
                while s.next > cut {
                    s.next -= 1;
                    let t = s.next;
                    let Some((l, h)) = s.pending[t].take() else {
                        continue;
                    };
                    if !p.decision() {
                        return Ok(());
                    }
                    let row = &pool.choices[t];
                    if row[0].depth > d - h {
                        p.stats.depth_rejects += row.len();
                        continue 'choices;
                    }
                    p.stats.depth_rejects += row.len() - 1;
                    s.take(t, &row[0], l, h);
                }
                if cut == 0 {
                    if !p.leaf(prices, s)? {
                        return Ok(());
                    }
                    continue;
                }
                let paid = (
                    prices.score(&s.mul, &s.align).map_err(|e| e.to_string())? as u64,
                    s.md,
                );
                let key = memo::pending_key(&s.pending[..cut], d < 255);
                p.stats.probes += 1;
                let slot = ids.entry(key);
                if let Entry::Occupied(ref e) = slot
                    && layer[*e.get()].paid <= paid
                {
                    p.stats.merged += 1;
                    continue;
                }
                p.stats.bound_checks += 1;
                let lb = floor.estimate(pool, prices, &s)?;
                let (cost, best) = p.winner.as_ref().unwrap();
                if lb >= (*cost, best.md) {
                    p.stats.pruned += 1;
                    continue;
                }
                let candidate = Candidate {
                    state: s,
                    paid,
                    lower: (lb.0 as u64, lb.1),
                };
                match slot {
                    Entry::Occupied(e) => {
                        layer[*e.get()] = candidate;
                        p.stats.reopened += 1;
                    }
                    Entry::Vacant(e) => {
                        e.insert(layer.len());
                        layer.push(candidate);
                        p.stats.entries += 1;
                    }
                }
            }
        }
        // Stable ordering gives deterministic ties in original candidate order.
        layer.sort_by_key(|x| (x.lower, x.paid));
        if layer.len() > width {
            p.stats.width_drops += layer.len() - width;
            p.stats.truncated = true;
            layer.truncate(width);
        }
        front.extend(layer.drain(..).map(|x| x.state));
        p.stats.peak_beam = p.stats.peak_beam.max(front.len());
    }
    Ok(())
}
