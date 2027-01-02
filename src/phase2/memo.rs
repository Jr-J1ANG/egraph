use super::*;
use std::collections::hash_map::Entry;

// A fixed pool and D have a fixed encoding. Key length encodes the cut.
// An absent request must differ from a real (0,0) output request.
pub(super) struct Memo {
    prefixes: HashMap<Vec<u8>, ([u64; fhe_cost_model::EVA_BANDS.len()], usize)>,
    min_md: usize,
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
    pub(super) fn new(
        classes: usize,
        prices: &CostTable,
        d: usize,
        min_md: usize,
    ) -> Result<Self, String> {
        for band in prices.bands(min_md) {
            ensure_exact(classes, band, d)?;
        }
        Ok(Self {
            prefixes: HashMap::new(),
            min_md,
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
        // Equal pending demands imply identical possible suffixes. Prefix
        // order can flip with N, so require dominance in every reachable band.
        let mut paid = [0; fhe_cost_model::EVA_BANDS.len()];
        for (x, band) in paid.iter_mut().zip(prices.bands(self.min_md)) {
            *x = band
                .score_fixed(&s.mul, &s.align)
                .map_err(|e| e.to_string())? as u64;
        }
        let value = (paid, s.md);
        stats.probes += 1;
        match self.prefixes.entry(key) {
            Entry::Occupied(mut slot) => {
                let (prev, md) = slot.get();
                if *md <= s.md && prev.iter().zip(paid).all(|(&a, b)| a <= b) {
                    stats.merged += 1;
                    return Ok(true);
                }
                // Incomparable witnesses are both explored. Keeping only the
                // latest affects cache hits, never the set of feasible suffixes.
                slot.insert(value);
                stats.reopened += 1;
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
