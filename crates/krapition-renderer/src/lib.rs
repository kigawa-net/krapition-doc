//! Renderer scaffolding (Phase 1).
//!
//! CPU-side scene preparation is pure and tested (`camera`, `cull`,
//! `instances`). The wgpu backend (`gpu`) compiles but requires a real GPU
//! to run; it is not exercised in headless CI.

pub mod camera;
pub mod cull;
pub mod gpu;
pub mod instances;
pub mod mesh;
pub mod offscreen;

pub use camera::Camera;
pub use cull::Frustum;
pub use instances::{Instance, pack_instances};
pub use mesh::{Mesh, MeshInstance};
pub use offscreen::OffscreenRenderer;
