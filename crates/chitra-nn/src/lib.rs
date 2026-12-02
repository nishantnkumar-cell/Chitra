//! The number crunching behind Chitra's AI upscaling: readers for model
//! files (PyTorch `.pth` and safetensors), a small JSON parser, SHA-256, and
//! the processor engines for each network.
//!
//! It is a crate of its own so it can be built for speed (opt-level 3) while
//! the rest of Chitra is built for size.

pub mod compact;
pub mod conv;
pub mod dat;
pub mod json;
pub mod nerve;
pub mod pth;
pub mod rrdb;
pub mod sha;
