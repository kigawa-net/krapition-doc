//! In-process metrics (Phase 5): counters, gauges, histograms with a
//! Prometheus-compatible text exposition. Std-only, lock-guarded;
//! contention-free enough for contest scale (single writer per node).

use std::collections::HashMap;
use std::sync::Mutex;

/// Default histogram buckets (seconds): frame/step-time oriented.
pub const DEFAULT_BUCKETS: &[f64] = &[0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0];

#[derive(Debug, Clone, Default)]
struct Histogram {
    bounds: Vec<f64>,
    counts: Vec<u64>, // per-bucket cumulative not required; raw counts here
    sum: f64,
    count: u64,
}

#[derive(Debug, Default)]
struct Inner {
    counters: HashMap<String, u64>,
    gauges: HashMap<String, f64>,
    histograms: HashMap<String, Histogram>,
}

#[derive(Debug, Default)]
pub struct Registry {
    inner: Mutex<Inner>,
}

#[derive(Debug, Clone, Default)]
pub struct Snapshot {
    pub counters: HashMap<String, u64>,
    pub gauges: HashMap<String, f64>,
    /// name -> (bounds, counts, sum, count)
    pub histograms: HashMap<String, (Vec<f64>, Vec<u64>, f64, u64)>,
}

impl Registry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Monotonic counter add.
    pub fn counter(&self, name: &str, delta: u64) {
        *self.inner.lock().unwrap().counters.entry(name.to_string()).or_default() += delta;
    }

    /// Point-in-time gauge set.
    pub fn gauge(&self, name: &str, value: f64) {
        self.inner.lock().unwrap().gauges.insert(name.to_string(), value);
    }

    /// Histogram observation (seconds). First call fixes the buckets.
    pub fn observe(&self, name: &str, value: f64) {
        self.observe_with(name, DEFAULT_BUCKETS, value);
    }

    pub fn observe_with(&self, name: &str, bounds: &[f64], value: f64) {
        let mut inner = self.inner.lock().unwrap();
        let h = inner.histograms.entry(name.to_string()).or_insert_with(|| Histogram {
            bounds: bounds.to_vec(),
            counts: vec![0; bounds.len()],
            sum: 0.0,
            count: 0,
        });
        for (i, b) in h.bounds.iter().enumerate() {
            if value <= *b {
                h.counts[i] += 1;
                break; // first matching bucket only; exposition cumulates
            }
        }
        h.sum += value;
        h.count += 1;
    }

    pub fn snapshot(&self) -> Snapshot {
        let inner = self.inner.lock().unwrap();
        Snapshot {
            counters: inner.counters.clone(),
            gauges: inner.gauges.clone(),
            histograms: inner
                .histograms
                .iter()
                .map(|(k, h)| (k.clone(), (h.bounds.clone(), h.counts.clone(), h.sum, h.count)))
                .collect(),
        }
    }

    /// Prometheus text exposition (counter `_total`, gauge, histogram with
    /// cumulative buckets + `_sum` / `_count`).
    pub fn render_prometheus(&self) -> String {
        fn esc(name: &str) -> String {
            name.chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '_' || c == ':' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect()
        }
        let snap = self.snapshot();
        let mut out = String::new();
        let mut counters: Vec<_> = snap.counters.iter().collect();
        counters.sort_unstable_by(|a, b| a.0.cmp(b.0));
        for (name, v) in counters {
            let n = esc(name);
            out.push_str(&format!("# TYPE {n}_total counter\n{n}_total {v}\n"));
        }
        let mut gauges: Vec<_> = snap.gauges.iter().collect();
        gauges.sort_unstable_by(|a, b| a.0.cmp(b.0));
        for (name, v) in gauges {
            let n = esc(name);
            out.push_str(&format!("# TYPE {n} gauge\n{n} {v}\n"));
        }
        let mut hists: Vec<_> = snap.histograms.iter().collect();
        hists.sort_unstable_by(|a, b| a.0.cmp(b.0));
        for (name, (bounds, counts, sum, count)) in hists {
            let n = esc(name);
            out.push_str(&format!("# TYPE {n} histogram\n"));
            let mut cum = 0u64;
            for (b, c) in bounds.iter().zip(counts.iter()) {
                cum += *c;
                out.push_str(&format!("{n}_bucket{{le=\"{b}\"}} {cum}\n"));
            }
            out.push_str(&format!("{n}_bucket{{le=\"+Inf\"}} {count}\n"));
            out.push_str(&format!("{n}_sum {sum}\n{n}_count {count}\n"));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counter_accumulates() {
        let r = Registry::new();
        r.counter("events_applied", 3);
        r.counter("events_applied", 2);
        assert_eq!(r.snapshot().counters["events_applied"], 5);
    }

    #[test]
    fn gauge_overwrites() {
        let r = Registry::new();
        r.gauge("sim_time", 1.5);
        r.gauge("sim_time", 2.5);
        assert_eq!(r.snapshot().gauges["sim_time"], 2.5);
    }

    #[test]
    fn histogram_buckets_are_cumulative_in_exposition() {
        let r = Registry::new();
        r.observe_with("step", &[0.01, 0.1], 0.005);
        r.observe_with("step", &[0.01, 0.1], 0.05);
        r.observe_with("step", &[0.01, 0.1], 5.0);
        let snap = r.snapshot();
        let (_, counts, sum, count) = &snap.histograms["step"];
        assert_eq!(*count, 3);
        assert!((sum - 5.055).abs() < 1e-9);
        assert_eq!(*counts, vec![1, 1]); // raw per-bucket hits (cumulative in exposition)
        let text = r.render_prometheus();
        assert!(text.contains("step_bucket{le=\"0.01\"} 1"));
        assert!(text.contains("step_bucket{le=\"0.1\"} 2"));
        assert!(text.contains("step_bucket{le=\"+Inf\"} 3"));
    }

    #[test]
    fn exposition_names_and_types() {
        let r = Registry::new();
        r.counter("log batches", 7);
        r.gauge("peer count", 3.0);
        let text = r.render_prometheus();
        assert!(text.contains("# TYPE log_batches_total counter"));
        assert!(text.contains("log_batches_total 7"));
        assert!(text.contains("# TYPE peer_count gauge"));
        assert!(text.contains("peer_count 3"));
    }

    #[test]
    fn snapshot_is_isolated() {
        let r = Registry::new();
        r.counter("c", 1);
        let s = r.snapshot();
        r.counter("c", 100);
        assert_eq!(s.counters["c"], 1);
        assert_eq!(r.snapshot().counters["c"], 101);
    }
}
