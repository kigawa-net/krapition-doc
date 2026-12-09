//! Axis-aligned chunk bounds.

/// Spatial extent owned by one chunk (v0.2 §4 unit of ownership).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounds {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl Bounds {
    pub fn contains(&self, p: [f64; 3]) -> bool {
        (0..3).all(|d| p[d] >= self.min[d] && p[d] < self.max[d])
    }

    /// Shortest distance from an interior point to any face.
    /// Returns 0.0 for exterior points.
    pub fn margin_to_border(&self, p: [f64; 3]) -> f64 {
        if !self.contains(p) {
            return 0.0;
        }
        (0..3)
            .map(|d| (p[d] - self.min[d]).min(self.max[d] - p[d]))
            .fold(f64::INFINITY, f64::min)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b() -> Bounds {
        Bounds {
            min: [0.0, 0.0, 0.0],
            max: [100.0, 100.0, 100.0],
        }
    }

    #[test]
    fn contains_is_half_open() {
        assert!(b().contains([0.0, 0.0, 0.0]));
        assert!(b().contains([99.9, 50.0, 50.0]));
        assert!(!b().contains([100.0, 50.0, 50.0]));
        assert!(!b().contains([-0.1, 50.0, 50.0]));
    }

    #[test]
    fn margin_is_min_face_distance() {
        assert!((b().margin_to_border([99.0, 50.0, 50.0]) - 1.0).abs() < 1e-9);
        assert!((b().margin_to_border([50.0, 50.0, 50.0]) - 50.0).abs() < 1e-9);
        assert_eq!(b().margin_to_border([150.0, 50.0, 50.0]), 0.0);
    }
}
