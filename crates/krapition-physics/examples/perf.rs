//! Phase 0 perf smoke: integration throughput + pair-collision throughput.
//! Run: cargo run --release -p krapition-physics --example perf

use krapition_ecs::{EntityId, RigidBody, Transform, Velocity, World};
use krapition_physics::{Chunk, detect_collisions, resolve_contacts};
use std::time::Instant;

/// Deterministic PRNG (LCG); no external crates needed.
struct Lcg(u64);
impl Lcg {
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f64) / ((1u64 << 31) as f64)
    }
}

fn main() {
    let mut rng = Lcg(0x1234_5678_9ABC_DEF0);

    // 100k entities spread over a 100m cube: integration benchmark.
    let mut world = World::new();
    for i in 0..100_000u128 {
        world
            .spawn(
                EntityId(i),
                Transform {
                    position: [
                        rng.next_f64() * 100.0,
                        rng.next_f64() * 100.0,
                        rng.next_f64() * 100.0,
                    ],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                },
                Velocity {
                    linear: [
                        (rng.next_f64() * 4.0 - 2.0) as f32,
                        (rng.next_f64() * 4.0 - 2.0) as f32,
                        (rng.next_f64() * 4.0 - 2.0) as f32,
                    ],
                    angular: [0.0; 3],
                },
                RigidBody {
                    inverse_mass: 1.0,
                    friction: 0.0,
                    restitution: 0.5,
                },
                0.5,
            )
            .unwrap();
    }
    let mut chunk = Chunk::new(world, [0.0, -9.81, 0.0]);
    let t0 = Instant::now();
    chunk.step_until(1.0 / 60.0).unwrap();
    let dt = t0.elapsed();
    println!(
        "integrate 100k entities one 1/60s step: {:?} ({:.0} entities/s)",
        dt,
        100_000.0 / dt.as_secs_f64()
    );

    // 5k entities in a dense 20m cube: O(n^2) broadphase benchmark.
    let mut dense = World::new();
    for i in 0..5_000u128 {
        dense
            .spawn(
                EntityId(1_000_000 + i),
                Transform {
                    position: [
                        rng.next_f64() * 20.0,
                        rng.next_f64() * 20.0,
                        rng.next_f64() * 20.0,
                    ],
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
                0.5,
            )
            .unwrap();
    }
    let t0 = Instant::now();
    let contacts = detect_collisions(&dense, 2.0);
    let dt_detect = t0.elapsed();
    let pairs = 5_000u64 * 4_999 / 2;
    println!(
        "broadphase(hash) 5k entities ({} pairs): {:?}, {} contacts ({:.0} pairs/s)",
        pairs,
        dt_detect,
        contacts.len(),
        pairs as f64 / dt_detect.as_secs_f64()
    );
    // Reference: brute-force pair enumeration on the same world.
    let t0 = Instant::now();
    let brute = krapition_collision::brute_force_pairs(&dense);
    let dt_brute = t0.elapsed();
    println!(
        "broadphase(brute) 5k entities: {:?} for {} pairs ({:.1}x slower)",
        dt_brute,
        brute.len(),
        dt_brute.as_secs_f64() / dt_detect.as_secs_f64().max(1e-9)
    );
    let t0 = Instant::now();
    resolve_contacts(&mut dense, &contacts);
    println!("resolve {} contacts: {:?}", contacts.len(), t0.elapsed());
}
