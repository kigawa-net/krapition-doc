//! Orbit camera producing a wgpu-compatible view-projection matrix.
//!
//! Matrices are built locally (right-handed, Y-up, wgpu depth range 0..1)
//! to avoid coupling to math-crate camera API churn. `glam` is used only
//! for vector/quaternion storage.

use glam::{Mat4, Vec3};

/// Y-up orbit camera.
#[derive(Debug, Clone, Copy)]
pub struct Camera {
    pub eye: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_y_rad: f32,
    pub aspect: f32,
    pub near: f32,
    pub far: f32,
}

impl Camera {
    /// Column-major view-projection, ready to upload to wgpu.
    pub fn view_proj(&self) -> Mat4 {
        perspective_zo_rh(self.fov_y_rad, self.aspect, self.near, self.far)
            * look_at_rh(self.eye, self.target, self.up)
    }
}

/// Right-handed look-at. Returned column-major.
fn look_at_rh(eye: Vec3, center: Vec3, up: Vec3) -> Mat4 {
    let f = (center - eye).normalize();
    let s = f.cross(up).normalize();
    let u = s.cross(f);
    // Row-major rows, transposed into column-major storage.
    Mat4::from_cols_array_2d(&[
        [s.x, u.x, -f.x, 0.0],
        [s.y, u.y, -f.y, 0.0],
        [s.z, u.z, -f.z, 0.0],
        [-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0],
    ])
}

/// Right-handed perspective with zero-to-one depth (wgpu/WebGPU convention).
fn perspective_zo_rh(fov_y: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let f = 1.0 / (0.5 * fov_y).tan();
    Mat4::from_cols_array_2d(&[
        [f / aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, far / (near - far), -1.0],
        [0.0, 0.0, far * near / (near - far), 0.0],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cam() -> Camera {
        Camera {
            eye: Vec3::new(0.0, 0.0, 10.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_rad: 1.0,
            aspect: 1.0,
            near: 0.1,
            far: 100.0,
        }
    }

    #[test]
    fn target_maps_to_origin_in_view_space() {
        let view = look_at_rh(cam().eye, cam().target, cam().up);
        let p = view * glam::Vec4::new(0.0, 0.0, 0.0, 1.0);
        assert!((p.x).abs() < 1e-5 && (p.y).abs() < 1e-5);
        assert!((p.z + 10.0).abs() < 1e-5, "target 10m ahead: {p:?}");
    }

    #[test]
    fn ndc_depth_is_within_zero_to_one() {
        // Camera sits at z=10: world z maps to view depth (10 - z).
        let vp = cam().view_proj();
        for z in [9.0f32, -40.0, -80.0] {
            let c = vp * glam::Vec4::new(0.0, 0.0, z, 1.0);
            let ndc_z = c.z / c.w;
            assert!(
                (0.0..=1.0).contains(&ndc_z),
                "z={z}: ndc_z={ndc_z} (wgpu range 0..1)"
            );
        }
    }

    #[test]
    fn near_and_far_map_to_zero_and_one() {
        // near=0.1 -> world z=9.9, far=100 -> world z=-90.
        let vp = cam().view_proj();
        for (z, expected) in [(9.9f32, 0.0), (-90.0, 1.0)] {
            let c = vp * glam::Vec4::new(0.0, 0.0, z, 1.0);
            let ndc_z = c.z / c.w;
            assert!(
                (ndc_z - expected).abs() < 1e-4,
                "z={z}: ndc_z={ndc_z}, want {expected}"
            );
        }
    }
}
