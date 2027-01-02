//! Adaptive scheduling for reverse-demand extraction. An ID belongs to exactly one materialized graph.
//! Carry IDs only through verified old -> saturated -> pruned correspondences.
use super::*;
use std::collections::{BTreeMap as Map, BTreeSet as Set};
/// Snapshot of a compact, live checkpoint. Keep both edge occurrences of a
/// square and all ordered output positions. Demand extrema need only one
/// request per distinct child, as in the extractor.
pub struct Image {
    pub nodes: Vec<(Id, L)>,
    pub depth: Map<Id, usize>,
    ends: Map<Id, (usize, usize)>,
    users: Map<Id, Vec<Id>>,
    outputs: Map<Id, Vec<usize>>,
}
impl Image {
    pub fn read(g: &Graph, r: Id) -> Result<Self, String> {
        let pool = Pool::new(g, r)?;
        let mut state = State::initial(&pool, pool.ids.len());
        let mut image = Self {
            nodes: vec![],
            depth: Map::new(),
            ends: Map::new(),
            users: Map::new(),
            outputs: Map::new(),
        };
        for (k, &pos) in pool.slots.iter().enumerate() {
            let v = pool.ids[pos];
            image.outputs.entry(v).or_default().push(k);
        }
        for i in (0..pool.ids.len()).rev() {
            let v = pool.ids[i];
            let [choice] = pool.choices[i].as_slice() else {
                return Err("ambiguous checkpoint".into());
            };
            let (lo, hi) = state.pending[i].take().ok_or("missing demand")?;
            state.take(i, choice, lo, hi);
            image.ends.insert(v, (lo, hi));
            image.depth.insert(v, choice.depth);
            let mut n = g[v].nodes[0].clone();
            n.update_children(|u| g.find(u));
            for &u in n.children() {
                image.users.entry(u).or_default().push(v);
            }
            image.nodes.push((v, n));
        }
        for ids in image.users.values_mut() {
            ids.sort_unstable();
        }
        image.nodes.sort_unstable_by_key(|row| row.0);
        Ok(image)
    }
}

pub struct Delta {
    pub mapping: Map<Id, Id>,
    #[cfg(test)]
    pub image: Image,
    #[cfg(test)]
    pub fresh: Set<Id>,
    pub direct: Set<Id>,
    pub depths: Set<Id>,
    pub endpoints: Set<Id>,
}

fn translated(xs: &[Id], m: &Map<Id, Id>) -> Option<Vec<Id>> {
    let mut out: Vec<_> = xs
        .iter()
        .map(|i| m.get(i).copied())
        .collect::<Option<_>>()?;
    out.sort_unstable();
    Some(out)
}
impl Delta {
    pub(super) fn between(old: &Image, image: Image, mapping: Map<Id, Id>) -> Self {
        let mut sources = Map::<_, Vec<_>>::new();
        for (i, node) in &old.nodes {
            if let Some(&j) = mapping.get(i) {
                sources.entry(j).or_default().push((*i, node));
            }
        }
        #[cfg(test)]
        let mut fresh = Set::new();
        let mut direct = Set::new();
        let mut depths = Set::new();
        let mut endpoints = Set::new();
        for &(j, ref n) in &image.nodes {
            if !matches!(n, L::Add(_) | L::Mul(_)) {
                continue;
            }
            let Some(pred) = sources.get(&j) else {
                #[cfg(test)]
                fresh.insert(j);
                direct.insert(j);
                continue;
            };
            if pred.len() != 1 {
                direct.insert(j);
            }
            for &(i, p) in pred {
                if old.depth[&i] != image.depth[&j] {
                    depths.insert(j);
                }
                if old.ends[&i] != image.ends[&j] {
                    endpoints.insert(j);
                }
                let mut children = n.children().to_vec();
                children.sort_unstable();
                let us = old.users.get(&i).map_or(&[][..], Vec::as_slice);
                let now = image.users.get(&j).map_or(&[][..], Vec::as_slice);
                // A disappeared edge endpoint counts as a change even if a
                // different node was assigned that numeric ID after prune.
                if !p.matches(n)
                    || translated(p.children(), &mapping).as_deref() != Some(children.as_slice())
                    || translated(us, &mapping).as_deref() != Some(now)
                    || old.outputs.get(&i) != image.outputs.get(&j)
                {
                    direct.insert(j);
                }
            }
        }
        Self {
            #[cfg(test)]
            image,
            mapping,
            #[cfg(test)]
            fresh,
            direct,
            depths,
            endpoints,
        }
    }
}

#[derive(Clone, Default)]
pub(super) struct Marks {
    // Once invalidated, a recorded footprint can be dropped until the next visit.
    scopes: Map<Id, Set<Id>>,
    pub affected: Set<Id>,
    pub cut: Set<Id>,
}
fn carry(xs: &Set<Id>, m: &Map<Id, Id>) -> Set<Id> {
    xs.iter().filter_map(|i| m.get(i).copied()).collect()
}
impl Marks {
    fn update(&mut self, d: &Delta) {
        self.cut = carry(&self.cut, &d.mapping);
        self.affected = carry(&self.affected, &d.mapping);
        self.affected.extend(&d.direct);
        self.affected.extend(&d.depths);
        self.affected.extend(&d.endpoints);
        for (seed, scope) in std::mem::take(&mut self.scopes) {
            let Some(&next) = d.mapping.get(&seed) else {
                continue;
            };
            if self.affected.contains(&next) {
                continue;
            }
            let after = carry(&scope, &d.mapping);
            if after.len() != scope.len()
                || after.iter().any(|v| {
                    d.direct.contains(v) || d.depths.contains(v) || d.endpoints.contains(v)
                })
            {
                self.affected.insert(next);
            } else {
                self.scopes.insert(next, after);
            }
        }
    }
}
impl Marks {
    pub fn record(&mut self, seed: Id, scope: &[Id], truncated: bool, delta: Option<Delta>) {
        self.cut.remove(&seed);
        if truncated {
            self.cut.insert(seed);
        }
        self.affected.remove(&seed);
        self.scopes.insert(seed, scope.iter().copied().collect());
        if let Some(d) = delta {
            self.update(&d);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn footprint_covers_changed_and_vanished_neighbors() {
        let mut c = Marks::default();
        let [a, b, k, x, y, z] = [1usize, 2, 3, 5, 6, 7].map(Id::from);
        c.record(a, &[a, b], true, None);
        c.record(k, &[k, x], false, None);
        let img = Image {
            nodes: vec![],
            depth: Map::new(),
            ends: Map::new(),
            users: Map::new(),
            outputs: Map::new(),
        };
        // Old x dies. New x happens to have the very same integer label.
        let d = Delta {
            image: img,
            mapping: Map::from([(a, x), (b, y), (k, z)]),
            fresh: Set::new(),
            direct: Set::new(),
            depths: Set::new(),
            endpoints: Set::from([y]),
        };
        c.update(&d);
        assert_eq!(c.affected, Set::from([x, y, z]));
        assert!(c.cut.contains(&x));
        assert!(!c.cut.contains(&z));
        c.record(x, &[x], false, None);
        assert!(!c.cut.contains(&x));
        assert!(!c.affected.contains(&x));
        assert!(c.affected.contains(&z));
    }
}
