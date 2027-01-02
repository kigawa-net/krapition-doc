//! Sphere-sphere collision detection and impulse response (Phase 0 scope).
//!
//! Broadphase is intentionally O(n^2) pair enumeration in deterministic
//! `(i, j)` slot order. Spatial hashing (v0.1 §4.1 P0) is Phase 1 work.
//! Narrowphase supports spheres only; AABB and the rest follow in later phases.

use krapition_ecs::World;

/// Contact between two entity slots, in deterministic detection order.
#[derive(Debug, Clone)]
pub struct Contact {
    pub a: usize,
    pub b: usize,
    pub normal: [f64; 3],
    pub penetration: f64,
}

/// Detect all overlapping sphere pairs. Candidates come from the spatial
/// hash broadphase ([`krapition_collision::broadphase_pairs`]); output order
/// is deterministic ascending `(a, b)` slot pairs.
pub fn detect_collisions(world: &World, cell_size: f64) -> Vec<Contact> {
    let mut out = Vec::new();
    let pos = world.col_pos();
    let rad = world.col_radius();
    for (a, b) in krapition_collision::broadphase_pairs(world, cell_size) {
        // 半径 0 以下のエンティティは衝突しない（草むらなど装飾用）
        if rad[a] <= 0.0 || rad[b] <= 0.0 {
            continue;
        }
        let dx = pos[b][0] - pos[a][0];
        let dy = pos[b][1] - pos[a][1];
        let dz = pos[b][2] - pos[a][2];
        let dist_sq = dx * dx + dy * dy + dz * dz;
        let rr = (rad[a] + rad[b]) as f64;
        if dist_sq < rr * rr && dist_sq > 0.0 {
            let dist = dist_sq.sqrt();
            out.push(Contact {
                a,
                b,
                normal: [dx / dist, dy / dist, dz / dist],
                penetration: rr - dist,
            });
        }
    }
    out
}

/// Resolve contacts with impulse dynamics (restitution = min of the pair)
/// plus split positional correction by inverse mass. Static entities
/// (`inverse_mass == 0`) are never moved.
pub fn resolve_contacts(world: &mut World, contacts: &[Contact]) {
    for c in contacts {
        world.resolve_contact(c.a, c.b, c.normal, c.penetration);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use krapition_ecs::{EntityId, RigidBody, Transform, Velocity, World};

    fn body(mass: f32, restitution: f32) -> RigidBody {
        RigidBody {
            inverse_mass: if mass <= 0.0 { 0.0 } else { 1.0 / mass },
            friction: 0.0,
            restitution,
        }
    }

    fn spawn(
        w: &mut World,
        id: u128,
        x: f64,
        vx: f32,
        mass: f32,
        restitution: f32,
    ) {
        w.spawn(
            EntityId(id),
            Transform {
                position: [x, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
            },
            Velocity {
                linear: [vx, 0.0, 0.0],
                angular: [0.0; 3],
            },
            body(mass, restitution),
            1.1,
        )
        .unwrap();
    }

    #[test]
    fn head_on_elastic_swaps_velocities() {
        let mut w = World::new();
        // Overlapping (dist 2.0 < 1.1 + 1.1), approaching at ±1 m/s.
        spawn(&mut w, 1, -1.0, 1.0, 1.0, 1.0);
        spawn(&mut w, 2, 1.0, -1.0, 1.0, 1.0);
        let contacts = detect_collisions(&w, 4.0);
        assert_eq!(contacts.len(), 1);
        resolve_contacts(&mut w, &contacts);
        let v = w.col_vel();
        assert!((v[0][0] - -1.0).abs() < 1e-5, "a vel = {:?}", v[0]);
        assert!((v[1][0] - 1.0).abs() < 1e-5, "b vel = {:?}", v[1]);
    }

    #[test]
    fn separating_pair_gets_no_impulse() {
        let mut w = World::new();
        spawn(&mut w, 1, -1.0, -1.0, 1.0, 1.0);
        spawn(&mut w, 2, 1.0, 1.0, 1.0, 1.0);
        let contacts = detect_collisions(&w, 4.0);
        assert_eq!(contacts.len(), 1);
        resolve_contacts(&mut w, &contacts);
        let v = w.col_vel();
        assert!((v[0][0] - -1.0).abs() < 1e-5);
        assert!((v[1][0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn zero_radius_entity_is_ignored() {
        let mut w = World::new();
        let tf = |x: f64| Transform {
            position: [x, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
        };
        let vel = |vx: f32| Velocity {
            linear: [vx, 0.0, 0.0],
            angular: [0.0; 3],
        };
        // 装飾（radius 0）は衝突対象外
        w.spawn(EntityId(1), tf(-1.0), vel(0.0), body(0.0, 0.0), 0.0).unwrap();
        w.spawn(EntityId(2), tf(1.0), vel(-1.0), body(1.0, 0.0), 1.1).unwrap();
        let contacts = detect_collisions(&w, 4.0);
        assert!(contacts.is_empty());
    }

    #[test]
    fn static_entity_is_not_moved() {
        let mut w = World::new();
        spawn(&mut w, 1, -1.0, 0.0, 0.0, 1.0); // static wall, zero velocity
        spawn(&mut w, 2, 1.0, -2.0, 1.0, 1.0);
        let before = w.col_pos()[0];
        let contacts = detect_collisions(&w, 4.0);
        assert_eq!(contacts.len(), 1);
        resolve_contacts(&mut w, &contacts);
        assert_eq!(w.col_pos()[0], before);
        // Moving body bounces back with restitution 1.
        assert!((w.col_vel()[1][0] - 2.0).abs() < 1e-5);
    }
}
