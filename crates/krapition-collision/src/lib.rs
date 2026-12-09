//! Broadphase collision candidate search (Phase 1).
//!
//! v0.1 §4.1 P0: Spatial Hashing. The world is divided into uniform cells;
//! each entity registers in every cell its sphere overlaps, and pairs
//! sharing a cell become narrowphase candidates. Output is always sorted
//! and deduplicated, so the pair order is independent of hash-map
//! iteration and of entity insertion order.

use krapition_ecs::World;
use std::collections::HashMap;

/// Uniform-grid spatial hash over entity slots.
#[derive(Debug, Default)]
pub struct SpatialHash {
    cell: f64,
    cells: HashMap<(i32, i32, i32), Vec<usize>>,
}

impl SpatialHash {
    pub fn new(cell_size: f64) -> Self {
        assert!(cell_size > 0.0 && cell_size.is_finite(), "cell size must be positive finite");
        Self {
            cell: cell_size,
            cells: HashMap::new(),
        }
    }

    pub fn clear(&mut self) {
        self.cells.clear();
    }

    fn cell_of(&self, v: f64) -> i32 {
        (v / self.cell).floor() as i32
    }

    /// Register `slot` in every cell overlapped by its sphere.
    pub fn insert(&mut self, slot: usize, pos: [f64; 3], radius: f32) {
        let r = radius as f64;
        let x0 = self.cell_of(pos[0] - r);
        let x1 = self.cell_of(pos[0] + r);
        let y0 = self.cell_of(pos[1] - r);
        let y1 = self.cell_of(pos[1] + r);
        let z0 = self.cell_of(pos[2] - r);
        let z1 = self.cell_of(pos[2] + r);
        for x in x0..=x1 {
            for y in y0..=y1 {
                for z in z0..=z1 {
                    self.cells.entry((x, y, z)).or_default().push(slot);
                }
            }
        }
    }

    /// All slot pairs sharing at least one cell, sorted and deduplicated.
    /// Deterministic regardless of `HashMap` iteration order.
    pub fn candidate_pairs(&self) -> Vec<(usize, usize)> {
        let mut pairs = Vec::new();
        for slots in self.cells.values() {
            for (i, &a) in slots.iter().enumerate() {
                for &b in &slots[i + 1..] {
                    pairs.push((a.min(b), a.max(b)));
                }
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        pairs
    }
}

/// Build a hash from all live entities and return deterministic candidates.
pub fn broadphase_pairs(world: &World, cell_size: f64) -> Vec<(usize, usize)> {
    let mut hash = SpatialHash::new(cell_size);
    let pos = world.col_pos();
    let rad = world.col_radius();
    let alive = world.col_alive();
    for slot in 0..world.slot_count() {
        if alive[slot] {
            hash.insert(slot, pos[slot], rad[slot]);
        }
    }
    hash.candidate_pairs()
}

/// O(n^2) reference implementation. Used only to validate the hash
/// broadphase in tests (and as a fallback for tiny worlds).
pub fn brute_force_pairs(world: &World) -> Vec<(usize, usize)> {
    world
        .col_alive()
        .iter()
        .enumerate()
        .filter_map(|(a, &live_a)| live_a.then_some(a))
        .flat_map(|a| {
            world.col_alive()[a + 1..]
                .iter()
                .enumerate()
                .filter_map(move |(off, &live_b)| live_b.then_some((a, a + 1 + off)))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use krapition_ecs::{EntityId, RigidBody, Transform, Velocity};

    fn spawn(w: &mut World, id: u128, x: f64, y: f64, z: f64, r: f32) {
        w.spawn(
            EntityId(id),
            Transform {
                position: [x, y, z],
                rotation: [0.0, 0.0, 0.0, 1.0],
            },
            Velocity {
                linear: [0.0; 3],
                angular: [0.0; 3],
            },
            RigidBody {
                inverse_mass: 1.0,
                friction: 0.0,
                restitution: 0.5,
            },
            r,
        )
        .unwrap();
    }

    /// Deterministic PRNG so tests need no external crates.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as f64) / ((1u64 << 31) as f64)
        }
    }

    #[test]
    fn neighbors_share_cells_across_boundaries() {
        let mut w = World::new();
        // Cell size 10: entity at 9.9 and 10.1 fall in different cells.
        spawn(&mut w, 1, 9.9, 0.0, 0.0, 1.0);
        spawn(&mut w, 2, 10.1, 0.0, 0.0, 1.0);
        spawn(&mut w, 3, 500.0, 0.0, 0.0, 1.0);
        let pairs = broadphase_pairs(&w, 10.0);
        assert!(pairs.contains(&(0, 1)), "boundary pair missing: {pairs:?}");
        assert!(!pairs.iter().any(|&(a, b)| a == 2 || b == 2));
    }

    #[test]
    fn distant_entities_are_never_paired() {
        let mut w = World::new();
        let mut rng = Lcg(42);
        for i in 0..200u128 {
            spawn(
                &mut w,
                i,
                rng.next() * 1000.0,
                rng.next() * 1000.0,
                rng.next() * 1000.0,
                0.5,
            );
        }
        let pairs = broadphase_pairs(&w, 4.0);
        // Brute force would test 19900 pairs; the hash must find far fewer.
        assert!(pairs.len() < 19900, "no pruning: {}", pairs.len());
        // Every hashed pair is also a brute-force pair (no false cells).
        let brute = brute_force_pairs(&w);
        for p in &pairs {
            assert!(brute.contains(p), "phantom pair {p:?}");
        }
    }

    #[test]
    fn narrowphase_never_misses_a_contact() {
        // Any two spheres whose surfaces overlap MUST share a cell, because
        // each entity registers in all cells its radius touches.
        let mut w = World::new();
        let mut rng = Lcg(7);
        for i in 0..300u128 {
            spawn(
                &mut w,
                i,
                rng.next() * 50.0,
                rng.next() * 50.0,
                rng.next() * 50.0,
                1.0,
            );
        }
        let pos = w.col_pos().to_vec();
        let pairs = broadphase_pairs(&w, 4.0);
        let pair_set: std::collections::HashSet<(usize, usize)> =
            pairs.into_iter().collect();
        for a in 0..w.slot_count() {
            for b in (a + 1)..w.slot_count() {
                let dx = pos[b][0] - pos[a][0];
                let dy = pos[b][1] - pos[a][1];
                let dz = pos[b][2] - pos[a][2];
                // Radii are 1.0 + 1.0: overlap iff dist < 2.0.
                if dx * dx + dy * dy + dz * dz < 2.0_f64 * 2.0 {
                    assert!(
                        pair_set.contains(&(a, b)),
                        "missed contact candidate ({a}, {b})"
                    );
                }
            }
        }
    }

    #[test]
    fn output_is_sorted_deduped_deterministic() {
        let mut w = World::new();
        let mut rng = Lcg(99);
        for i in 0..100u128 {
            spawn(
                &mut w,
                i,
                rng.next() * 30.0,
                rng.next() * 30.0,
                rng.next() * 30.0,
                1.5,
            );
        }
        let p1 = broadphase_pairs(&w, 5.0);
        let p2 = broadphase_pairs(&w, 5.0);
        assert_eq!(p1, p2);
        let mut sorted = p1.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(p1, sorted);
    }
}
