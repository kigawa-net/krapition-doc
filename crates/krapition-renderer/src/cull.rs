//! Frustum culling extracted from the view-projection matrix.

use glam::{Mat4, Vec3, Vec4};

/// Six inward-facing half-spaces (left, right, bottom, top, near, far).
#[derive(Debug, Clone)]
pub struct Frustum {
    planes: [Vec4; 6],
}

impl Frustum {
    /// Extract planes from a row-major-agnostic Mat4 via the Gribb/Hartmann
    /// method (works on `m.transpose()` rows, i.e. clip-space axes).
    pub fn from_view_proj(m: Mat4) -> Self {
        let t = m.transpose();
        let (r0, r1, r2, r3) = (t.x_axis, t.y_axis, t.z_axis, t.w_axis);
        let norm = |v: Vec4| v / Vec3::new(v.x, v.y, v.z).length();
        Self {
            planes: [
                norm(r3 + r0),
                norm(r3 - r0),
                norm(r3 + r1),
                norm(r3 - r1),
                norm(r3 + r2),
                norm(r3 - r2),
            ],
        }
    }

    /// True when the sphere is (partially) inside the frustum.
    pub fn sphere_visible(&self, center: Vec3, radius: f32) -> bool {
        self.planes.iter().all(|p| {
            p.x * center.x + p.y * center.y + p.z * center.z + p.w >= -radius
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Camera;

    fn setup() -> Frustum {
        let cam = Camera {
            eye: Vec3::new(0.0, 5.0, 20.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_rad: 1.0,
            aspect: 16.0 / 9.0,
            near: 0.1,
            far: 100.0,
        };
        Frustum::from_view_proj(cam.view_proj())
    }

    #[test]
    fn origin_is_visible_behind_is_not() {
        let f = setup();
        assert!(f.sphere_visible(Vec3::ZERO, 0.5));
        // Far behind the camera.
        assert!(!f.sphere_visible(Vec3::new(0.0, 5.0, 60.0), 0.5));
        // Far beyond `far`.
        assert!(!f.sphere_visible(Vec3::new(0.0, 0.0, -200.0), 0.5));
    }
}
