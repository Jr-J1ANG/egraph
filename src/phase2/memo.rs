use super::*;
use std::collections::hash_map::Entry;

// A fixed pool and D have a fixed encoding. Key length encodes the cut.
// An absent request must differ from a real (0,0) output request.
pub(super) struct Memo {
    prefixes: HashMap<Vec<u8>, (u64, usize)>,
    narrow: bool,
    key_bytes: usize,
}

pub(super) fn ensure_exact(classes: usize, prices: &CostTable, d: usize) -> Result<(), String> {
    // Every class can pay at most one bundle and one copy of each boundary.
    // Bound all possible histogram sums, including those of partial plans.
    let mut bundle = 0u128;
    let mut align = 0u128;
    const MAX: u128 = 1 << 53;
    for row in prices.rows().iter().take(d) {
        if [row.bundle, row.modswitch]
            .iter()
            .any(|x| *x < 0. || x.fract() != 0. || *x > MAX as f64)
        {
            return Err("exact pruning requires exactly representable integer prices".into());
        }
        bundle = bundle.max(row.bundle as u128);
        align += row.modswitch as u128;
    }
    if (bundle + align).saturating_mul(classes as u128) > MAX {
        return Err("exact pruning cannot guarantee lossless prefix scores".into());
    }

    Ok(())
}

pub(super) fn pending_key(pending: &[Option<(usize, usize)>], narrow: bool) -> Vec<u8> {
    let mut key = Vec::with_capacity(
        pending.len()
            * if narrow {
                2
            } else {
                2 * std::mem::size_of::<usize>()
            },
    );
    for &q in pending {
        let (l, h) = q.unwrap_or((usize::MAX, usize::MAX));
        if narrow {
            key.extend_from_slice(&[l as u8, h as u8]);
        } else {
            key.extend_from_slice(&l.to_le_bytes());
            key.extend_from_slice(&h.to_le_bytes());
        }
    }
    key
}

impl Memo {
    pub(super) fn new(classes: usize, prices: &CostTable, d: usize) -> Result<Self, String> {
        ensure_exact(classes, prices, d)?;
        Ok(Self {
            prefixes: HashMap::new(),
            narrow: d < 255,
            key_bytes: 0,
        })
    }
    pub(super) fn dominated(
        &mut self,
        s: &State,
        prices: &CostTable,
        stats: &mut Stats,
    ) -> Result<bool, String> {
        let key = pending_key(&s.pending[..=s.next], self.narrow);
        let paid = prices.score(&s.mul, &s.align).map_err(|e| e.to_string())?;
        let value = (paid as u64, s.md);
        stats.probes += 1;
        match self.prefixes.entry(key) {
            Entry::Occupied(mut slot) if value < *slot.get() => {
                // DFS keeps the actual cheaper witness in the current State.
                slot.insert(value);
                stats.reopened += 1;
            }
            Entry::Occupied(_) => {
                stats.merged += 1;
                return Ok(true);
            }
            Entry::Vacant(slot) => {
                // Limit memory spent on keys. Uncached states are still explored.
                if self.key_bytes + slot.key().len() <= 16 * 1024 * 1024 && stats.entries < 65536 {
                    self.key_bytes += slot.key().len();
                    slot.insert(value);
                    stats.entries += 1;
                } else {
                    stats.skipped += 1;
                }
            }
        }
        Ok(false)
    }
}
