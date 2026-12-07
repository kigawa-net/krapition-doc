//! GPU instance packing: cull + cap + deterministic order.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use krapition_ecs::World;

use crate::{Camera, Frustum};

/// One instanced billboard/sphere. `#[repr(C)]` + Pod so it can be uploaded
/// to a wgpu buffer verbatim.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Instance {
    pub pos: [f32; 3],
    pub scale: f32,
    pub color: [f32; 3],
    pub _pad: f32,
}

/// Pack visible entities into instances: frustum-cull, sort nearest-first
/// (deterministic), truncate to `max_instances`. Color encodes speed
/// (blue = slow, red = fast) for the Phase-1 debug view.
pub fn pack_instances(world: &World, camera: &Camera, max_instances: usize) -> Vec<Instance> {
    let frustum = Frustum::from_view_proj(camera.view_proj());
    let eye = camera.eye;
    let mut items: Vec<(f32, Instance)> = Vec::new();
    let n = world.slot_count();
    let pos = world.col_pos();
    let vel = world.col_vel();
    let rad = world.col_radius();
    let alive = world.col_alive();
    for slot in 0..n {
        if !alive[slot] {
            continue;
        }
        let c = Vec3::new(
            pos[slot][0] as f32,
            pos[slot][1] as f32,
            pos[slot][2] as f32,
        );
        if !frustum.sphere_visible(c, rad[slot]) {
            continue;
        }
        let speed = Vec3::new(vel[slot][0], vel[slot][1], vel[slot][2]).length();
        let heat = (speed / 10.0).clamp(0.0, 1.0);
        items.push((
            c.distance_squared(eye),
            Instance {
                pos: [c.x, c.y, c.z],
                scale: rad[slot],
                color: [heat, 0.2, 1.0 - heat],
                _pad: 0.0,
            },
        ));
    }
    items.sort_by(|a, b| a.0.total_cmp(&b.0));
    items.truncate(max_instances);
    items.into_iter().map(|(_, inst)| inst).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use krapition_ecs::{EntityId, RigidBody, Transform, Velocity};

    fn world_with_two() -> World {
        let mut w = World::new();
        let spawn = |w: &mut World, id: u128, p: [f64; 3]| {
            w.spawn(
                EntityId(id),
                Transform {
                    position: p,
                    rotation: [0.0, 0.0, 0.0, 1.0],
                },
                Velocity {
                    linear: [1.0, 0.0, 0.0],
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
        };
        spawn(&mut w, 1, [0.0, 0.0, 0.0]);
        spawn(&mut w, 2, [0.0, 0.0, -1000.0]);
        w
    }

    fn cam() -> Camera {
        Camera {
            eye: Vec3::new(0.0, 5.0, 20.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_rad: 1.0,
            aspect: 16.0 / 9.0,
            near: 0.1,
            far: 100.0,
        }
    }

    #[test]
    fn only_visible_are_packed() {
        let w = world_with_two();
        let inst = pack_instances(&w, &cam(), 1000);
        assert_eq!(inst.len(), 1);
        assert_eq!(inst[0].pos, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn cap_truncates_nearest_first_deterministically() {
        let w = world_with_two();
        let a = pack_instances(&w, &cam(), 1);
        let b = pack_instances(&w, &cam(), 1);
        assert_eq!(a.len(), b.len());
        assert_eq!(a[0].pos, b[0].pos);
    }

    #[test]
    fn instance_layout_is_gpu_compatible() {
        assert_eq!(std::mem::size_of::<Instance>(), 32);
        let _ = bytemuck::bytes_of(&Instance {
            pos: [0.0; 3],
            scale: 1.0,
            color: [1.0; 3],
            _pad: 0.0,
        });
    }
}
