//! Border ghosts and exits: pure selection + one-sided collision.

use crate::Bounds;
use krapition_physics::Chunk;
use krapition_protocol::{EntityState, GhostEntity};

/// Entities outside `bounds` (ownership must move elsewhere).
pub fn exiting(
    world: &krapition_physics::krapition_ecs::World,
    bounds: &Bounds,
) -> Vec<krapition_physics::krapition_ecs::EntityId> {
    let mut out = Vec::new();
    let pos = world.col_pos();
    let alive = world.col_alive();
    for slot in 0..world.slot_count() {
        if alive[slot] && !bounds.contains(pos[slot]) {
            out.push(world.id_at(slot));
        }
    }
    out.sort_by_key(|id| id.0);
    out
}

/// Read-only copies of entities within `margin` of the border, sorted by
/// entity id for deterministic processing on both sides.
pub fn export_ghosts(
    world: &krapition_physics::krapition_ecs::World,
    bounds: &Bounds,
    margin: f64,
    time: f64,
) -> Vec<GhostEntity> {
    let mut ghosts = Vec::new();
    let pos = world.col_pos();
    let vel = world.col_vel();
    let rad = world.col_radius();
    let inv = world.col_inv_mass();
    let rest = world.col_restitution();
    let alive = world.col_alive();
    for slot in 0..world.slot_count() {
        if !alive[slot] || !bounds.contains(pos[slot]) {
            continue;
        }
        if bounds.margin_to_border(pos[slot]) <= margin + rad[slot] as f64 {
            ghosts.push(GhostEntity {
                id: world.id_at(slot),
                position: pos[slot],
                velocity: vel[slot],
                radius: rad[slot],
                inverse_mass: inv[slot],
                restitution: rest[slot],
                time,
            });
        }
    }
    ghosts.sort_by_key(|g| g.id.0);
    ghosts
}

/// True when `next` carries no meaningful change over the previously sent
/// `prev` ghost set: same entities in the same (id-sorted) order, every
/// position within 1cm, every velocity within 1cm/s, identical static
/// properties. `time` is intentionally ignored — the clock advances every
/// round even when nothing moves.
///
/// Used by the sync path to skip GhostBatch sends on a static border
/// (v0.2 §10 bandwidth direction, v0.3-1 thresholds).
pub fn ghosts_unchanged(prev: &[GhostEntity], next: &[GhostEntity]) -> bool {
    if prev.len() != next.len() {
        return false;
    }
    prev.iter().zip(next.iter()).all(|(p, n)| {
        p.id == n.id
            && krapition_physics::converged(p.position, n.position)
            && krapition_physics::converged_vel(p.velocity, n.velocity)
            && p.radius == n.radius
            && p.inverse_mass == n.inverse_mass
            && p.restitution == n.restitution
    })
}

/// Snapshot an entity's full state for handoff.
pub fn entity_state(
    world: &krapition_physics::krapition_ecs::World,
    id: krapition_physics::krapition_ecs::EntityId,
) -> Option<EntityState> {
    let slot = world.slot_of(id)?;
    if !world.is_slot_alive(slot) {
        return None;
    }
    Some(EntityState {
        id,
        transform: krapition_physics::krapition_ecs::Transform {
            position: world.col_pos()[slot],
            rotation: [0.0, 0.0, 0.0, 1.0],
        },
        velocity: krapition_physics::krapition_ecs::Velocity {
            linear: world.col_vel()[slot],
            angular: [0.0; 3],
        },
        body: krapition_physics::krapition_ecs::RigidBody {
            inverse_mass: world.col_inv_mass()[slot],
            friction: 0.0,
            restitution: world.col_restitution()[slot],
        },
        radius: world.col_radius()[slot],
    })
}

/// Local contacts (full two-sided) plus one-sided ghost contacts.
/// `cell_size` is the broadphase grid step for local pairs.
pub fn resolve_with_ghosts(chunk: &mut Chunk, ghosts: &[GhostEntity], cell_size: f64) {
    let contacts = krapition_physics::detect_collisions(chunk.world(), cell_size);
    krapition_physics::resolve_contacts(chunk.world_mut(), &contacts);
    let world = chunk.world_mut();
    let n = world.slot_count();
    for slot in 0..n {
        if !world.is_slot_alive(slot) {
            continue;
        }
        let p = world.col_pos()[slot];
        let r = world.col_radius()[slot];
        for g in ghosts {
            let dx = g.position[0] - p[0];
            let dy = g.position[1] - p[1];
            let dz = g.position[2] - p[2];
            let dist_sq = dx * dx + dy * dy + dz * dz;
            let rr = (r + g.radius) as f64;
            if dist_sq < rr * rr && dist_sq > 0.0 {
                let dist = dist_sq.sqrt();
                // Normal points from the local entity to the ghost,
                // matching the two-sided convention in `resolve_contact`.
                world.resolve_vs_external(
                    slot,
                    g.inverse_mass,
                    g.velocity,
                    g.restitution,
                    [
                        (g.position[0] - p[0]) / dist,
                        (g.position[1] - p[1]) / dist,
                        (g.position[2] - p[2]) / dist,
                    ],
                    rr - dist,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use krapition_physics::krapition_ecs::{
        EntityId, RigidBody, Transform, Velocity, World,
    };

    fn world_two() -> World {
        let mut w = World::new();
        let spawn = |w: &mut World, id: u128, x: f64| {
            w.spawn(
                EntityId(id),
                Transform {
                    position: [x, 50.0, 50.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                },
                Velocity {
                    linear: [0.0; 3],
                    angular: [0.0; 3],
                },
                RigidBody {
                    inverse_mass: 1.0,
                    friction: 0.0,
                    restitution: 1.0,
                },
                1.0,
            )
            .unwrap();
        };
        spawn(&mut w, 1, 98.0); // near the x=100 face
        spawn(&mut w, 2, 50.0); // deep interior
        w
    }

    fn bounds() -> Bounds {
        Bounds {
            min: [0.0, 0.0, 0.0],
            max: [100.0, 100.0, 100.0],
        }
    }

    #[test]
    fn only_border_entities_become_ghosts() {
        let w = world_two();
        let g = export_ghosts(&w, &bounds(), 3.0, 1.0);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].id, EntityId(1));
        assert!(exiting(&w, &bounds()).is_empty());
    }

    #[test]
    fn outside_entities_are_exits() {
        let mut w = world_two();
        w.spawn(
            EntityId(9),
            Transform {
                position: [101.0, 50.0, 50.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
            },
            Velocity {
                linear: [0.0; 3],
                angular: [0.0; 3],
            },
            RigidBody {
                inverse_mass: 1.0,
                friction: 0.0,
                restitution: 1.0,
            },
            1.0,
        )
        .unwrap();
        assert_eq!(exiting(&w, &bounds()), vec![EntityId(9)]);
        // Exits are never ghosts.
        assert!(export_ghosts(&w, &bounds(), 5.0, 0.0)
            .iter()
            .all(|g| g.id != EntityId(9)));
    }

    #[test]
    fn ghost_collision_reverses_local() {
        // Local sphere at x=99 moving +x; ghost sphere at x=101 moving -x
        // (as if mirrored from the neighbor chunk). Elastic, equal mass.
        let mut w = World::new();
        w.spawn(
            EntityId(1),
            Transform {
                position: [99.0, 50.0, 50.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
            },
            Velocity {
                linear: [2.0, 0.0, 0.0],
                angular: [0.0; 3],
            },
            RigidBody {
                inverse_mass: 1.0,
                friction: 0.0,
                restitution: 1.0,
            },
            1.1,
        )
        .unwrap();
        let ghosts = vec![GhostEntity {
            id: EntityId(2),
            position: [101.0, 50.0, 50.0],
            velocity: [-2.0, 0.0, 0.0],
            radius: 1.1,
            inverse_mass: 1.0,
            restitution: 1.0,
            time: 0.0,
        }];
        let mut chunk = Chunk::new(w, [0.0, 0.0, 0.0]);
        resolve_with_ghosts(&mut chunk, &ghosts, 4.0);
        // One-sided elastic response: local velocity flips like the
        // two-sided case (relative speed 4, equal mass, e=1).
        let v = chunk.world().col_vel()[0][0];
        assert!((v - -2.0).abs() < 1e-4, "v = {v}");
    }

    #[test]
    fn state_roundtrip_preserves_entity() {
        let w = world_two();
        let st = entity_state(&w, EntityId(1)).unwrap();
        assert_eq!(st.transform.position, [98.0, 50.0, 50.0]);
        assert!(entity_state(&w, EntityId(404)).is_none());
    }

    fn ghost_one() -> GhostEntity {
        GhostEntity {
            id: EntityId(1),
            position: [98.0, 50.0, 50.0],
            velocity: [2.0, 0.0, 0.0],
            radius: 0.5,
            inverse_mass: 1.0,
            restitution: 0.3,
            time: 1.0,
        }
    }

    #[test]
    fn unchanged_ignores_clock_but_catches_motion() {
        use std::slice::from_ref;
        let base = ghost_one();
        // Same state, later clock: unchanged.
        let later = GhostEntity { time: 2.0, ..base.clone() };
        assert!(ghosts_unchanged(from_ref(&base), from_ref(&later)));
        // Sub-threshold drift (5mm, 5mm/s): unchanged.
        let drift = GhostEntity {
            position: [98.005, 50.0, 50.0],
            velocity: [2.005, 0.0, 0.0],
            time: 3.0,
            ..base.clone()
        };
        assert!(ghosts_unchanged(from_ref(&base), from_ref(&drift)));
        // 5cm move: changed.
        let moved = GhostEntity {
            position: [98.05, 50.0, 50.0],
            ..base.clone()
        };
        assert!(!ghosts_unchanged(from_ref(&base), from_ref(&moved)));
        // 0.5 m/s velocity change: changed.
        let sped = GhostEntity {
            velocity: [2.0, 0.5, 0.0],
            ..base.clone()
        };
        assert!(!ghosts_unchanged(from_ref(&base), from_ref(&sped)));
        // Membership changes: changed.
        assert!(!ghosts_unchanged(from_ref(&base), &[]));
        assert!(!ghosts_unchanged(&[], from_ref(&base)));
        let other_id = GhostEntity {
            id: EntityId(2),
            ..base.clone()
        };
        assert!(!ghosts_unchanged(from_ref(&base), from_ref(&other_id)));
        // Static property change: changed.
        let heavy = GhostEntity {
            inverse_mass: 0.5,
            ..base
        };
        let base2 = ghost_one();
        assert!(!ghosts_unchanged(from_ref(&base2), from_ref(&heavy)));
    }
}
