//! Spatial partitioning: bounds, border ghosts, exits (v0.2 §4/§5).
//!
//! Pure algorithms over [`World`]/[`Chunk`]. Node wiring (adjacency maps,
//! ghost stores, handoff transport) lives in `krapition-cluster`.

pub mod bounds;
pub mod ghosts;

pub use bounds::Bounds;
pub use ghosts::{
    entity_state, exiting, export_ghosts, ghosts_unchanged, resolve_with_ghosts,
};
