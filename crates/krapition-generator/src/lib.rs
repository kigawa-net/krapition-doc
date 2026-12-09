//! World generators (Phase 1): deterministic initial states from a seed.
//!
//! v0.1 §10 / v0.2 §1: a Generator maps (seed, rules) -> initial World.
//! Generation is a pure function of the seed so any node can reproduce the
//! same initial state without transferring it.

pub mod particles;

pub use particles::{ParticleSpec, generate_particles, populate};
