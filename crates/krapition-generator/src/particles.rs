//! Particle cloud generator: a large set of mutually interacting bodies,
//! the Phase-1 demo world (local interactions showcase distribution wins).

use krapition_ecs::{EntityId, RigidBody, Transform, Velocity, World};

/// Deterministic PRNG (LCG). Same seed -> same sequence on every platform.
#[derive(Debug, Clone)]
pub struct SeededRng(u64);

impl SeededRng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f64) / ((1u64 << 31) as f64)
    }
    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + self.next_f64() * (hi - lo)
    }
}

#[derive(Debug, Clone)]
pub struct ParticleSpec {
    pub count: usize,
    /// World-space bounding box (min, max).
    pub bounds: ([f64; 3], [f64; 3]),
    /// Initial speed range (m/s), uniform random direction.
    pub speed: (f32, f32),
    pub radius: f32,
    pub mass: f32,
    pub restitution: f32,
}

#[derive(Debug, Clone)]
pub struct Particle {
    pub id: EntityId,
    pub transform: Transform,
    pub velocity: Velocity,
    pub body: RigidBody,
    pub radius: f32,
}

/// Generate `spec.count` particles deterministically from `seed`.
/// Entity IDs are `seed || index` packed into u128 (seed in high bits).
pub fn generate_particles(seed: u64, spec: &ParticleSpec) -> Vec<Particle> {
    let mut rng = SeededRng::new(seed);
    let (lo, hi) = (spec.bounds.0, spec.bounds.1);
    let inv_mass = if spec.mass <= 0.0 { 0.0 } else { 1.0 / spec.mass };
    (0..spec.count)
        .map(|i| {
            let theta = rng.range(0.0, std::f64::consts::TAU);
            let z = rng.range(-1.0, 1.0);
            let r_xy = (1.0 - z * z).max(0.0).sqrt();
            let speed = rng.range(spec.speed.0 as f64, spec.speed.1 as f64) as f32;
            Particle {
                id: EntityId(((seed as u128) << 64) | (i as u128)),
                transform: Transform {
                    position: [
                        rng.range(lo[0], hi[0]),
                        rng.range(lo[1], hi[1]),
                        rng.range(lo[2], hi[2]),
                    ],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                },
                velocity: Velocity {
                    linear: [
                        (r_xy * theta.cos()) as f32 * speed,
                        (r_xy * theta.sin()) as f32 * speed,
                        z as f32 * speed,
                    ],
                    angular: [0.0; 3],
                },
                body: RigidBody {
                    inverse_mass: inv_mass,
                    friction: 0.0,
                    restitution: spec.restitution,
                },
                radius: spec.radius,
            }
        })
        .collect()
}

/// Spawn every generated particle into `world`.
pub fn populate(world: &mut World, particles: &[Particle]) {
    for p in particles {
        world
            .spawn(p.id, p.transform, p.velocity, p.body, p.radius)
            .expect("generator produced duplicate ids");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> ParticleSpec {
        ParticleSpec {
            count: 1000,
            bounds: ([-50.0, 0.0, -50.0], [50.0, 100.0, 50.0]),
            speed: (0.0, 5.0),
            radius: 0.5,
            mass: 1.0,
            restitution: 0.3,
        }
    }

    #[test]
    fn same_seed_same_world() {
        let a = generate_particles(12345, &spec());
        let b = generate_particles(12345, &spec());
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.id, y.id);
            assert_eq!(x.transform.position, y.transform.position);
            assert_eq!(x.velocity.linear, y.velocity.linear);
        }
    }

    #[test]
    fn different_seeds_differ() {
        let a = generate_particles(1, &spec());
        let b = generate_particles(2, &spec());
        assert_ne!(
            a[0].transform.position,
            b[0].transform.position,
            "seeds must diverge"
        );
    }

    #[test]
    fn particles_stay_in_bounds_and_ids_unique() {
        let spec = spec();
        let ps = generate_particles(9, &spec);
        let mut ids = std::collections::HashSet::new();
        for p in &ps {
            assert!(ids.insert(p.id.0), "duplicate id");
            for d in 0..3 {
                assert!(
                    p.transform.position[d] >= spec.bounds.0[d]
                        && p.transform.position[d] <= spec.bounds.1[d],
                    "out of bounds: {:?}",
                    p.transform.position
                );
                let s = p.velocity.linear[d].abs();
                assert!(s <= spec.speed.1 + 1e-4, "speed out of range: {s}");
            }
        }
        let mut world = World::new();
        populate(&mut world, &ps);
        assert_eq!(world.alive_count(), spec.count);
    }
}
