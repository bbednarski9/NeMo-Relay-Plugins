// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded, raw-duration median baselines for configured harnesses and all traffic.

/// Maximum number of configured harness cohorts.
pub const MAX_HARNESSES: usize = 8;
/// Number of recent observations retained by each median baseline.
pub const MEDIAN_WINDOW: usize = 256;

/// Validate the small, ordered vocabulary used to assign harness indices.
pub fn validate_harnesses(labels: &[String]) -> Result<(), String> {
    if labels.len() > MAX_HARNESSES {
        return Err(format!(
            "at most {MAX_HARNESSES} harnesses may be configured"
        ));
    }
    for (index, label) in labels.iter().enumerate() {
        if label.is_empty()
            || label.len() > 64
            || !label.bytes().all(|byte| {
                byte.is_ascii_lowercase() || byte.is_ascii_digit() || b"-_.".contains(&byte)
            })
        {
            return Err(
                "harness labels must contain 1..64 lowercase ASCII letters, digits, '-', '_' or '.'"
                    .into(),
            );
        }
        if labels[..index].contains(label) {
            return Err("harness labels must be unique".into());
        }
    }
    Ok(())
}

/// A raw-millisecond median and the bounded window that supports it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MedianPrediction {
    pub estimate_ms: f64,
    pub samples: u64,
    pub source: &'static str,
}

/// Fixed storage for a rolling window; every slot is valid once it is full.
#[derive(Clone, Debug)]
struct MedianWindow {
    values: [u64; MEDIAN_WINDOW],
    len: usize,
    next: usize,
}

impl Default for MedianWindow {
    fn default() -> Self {
        Self {
            values: [0; MEDIAN_WINDOW],
            len: 0,
            next: 0,
        }
    }
}

impl MedianWindow {
    fn observe(&mut self, gap_ms: u64) {
        self.values[self.next] = gap_ms;
        self.next = (self.next + 1) % MEDIAN_WINDOW;
        self.len = (self.len + 1).min(MEDIAN_WINDOW);
    }

    fn predict(&self, min_samples: u64, source: &'static str) -> Option<MedianPrediction> {
        if self.len == 0 || (self.len as u64) < min_samples {
            return None;
        }
        let mut values = self.values;
        values[..self.len].sort_unstable();
        let middle = self.len / 2;
        let estimate_ms = if self.len.is_multiple_of(2) {
            let lower = values[middle - 1];
            let upper = values[middle];
            // A widened sum avoids overflow and rounds only once before exact halving.
            (u128::from(lower) + u128::from(upper)) as f64 / 2.0
        } else {
            values[middle] as f64
        };
        Some(MedianPrediction {
            estimate_ms,
            samples: self.len as u64,
            source,
        })
    }
}

/// One bounded rolling window per configured index, plus a shared fallback.
#[derive(Clone, Debug)]
pub struct HarnessMedians {
    harnesses: [MedianWindow; MAX_HARNESSES],
    global: MedianWindow,
}

impl Default for HarnessMedians {
    fn default() -> Self {
        Self::new()
    }
}

impl HarnessMedians {
    /// Start with empty cohorts; no estimate is available before observations arrive.
    pub fn new() -> Self {
        Self {
            harnesses: std::array::from_fn(|_| MedianWindow::default()),
            global: MedianWindow::default(),
        }
    }

    /// Record a completed gap under the producing request's frozen harness index.
    /// Missing or out-of-range indices contribute only to the global window.
    pub fn observe(&mut self, index: Option<usize>, gap_ms: u64) {
        self.global.observe(gap_ms);
        if let Some(window) = index.and_then(|index| self.harnesses.get_mut(index)) {
            window.observe(gap_ms);
        }
    }

    /// Prefer a sufficiently populated harness window, then the global window.
    /// The sample count reports retained observations, rather than lifetime traffic.
    pub fn predict(&self, index: Option<usize>, min_samples: u64) -> Option<MedianPrediction> {
        index
            .and_then(|index| self.harnesses.get(index))
            .and_then(|window| window.predict(min_samples, "harness_median"))
            .or_else(|| self.global.predict(min_samples, "global_median"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn labels(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn cold_harness_uses_global_until_its_own_window_is_ready() {
        let mut medians = HarnessMedians::new();
        assert!(medians.predict(Some(0), 3).is_none());
        assert!(medians.predict(None, 0).is_none());
        for gap in [100, 200, 300] {
            medians.observe(None, gap);
        }
        assert_eq!(
            medians.predict(Some(0), 3),
            Some(MedianPrediction {
                estimate_ms: 200.0,
                samples: 3,
                source: "global_median",
            })
        );
        medians.observe(Some(0), 10);
        medians.observe(Some(0), 20);
        assert_eq!(medians.predict(Some(0), 3).unwrap().source, "global_median");
        medians.observe(Some(0), 30);
        assert_eq!(
            medians.predict(Some(0), 3),
            Some(MedianPrediction {
                estimate_ms: 20.0,
                samples: 3,
                source: "harness_median",
            })
        );
    }

    #[test]
    fn known_cohorts_are_isolated_and_unknown_indices_only_update_global() {
        let mut medians = HarnessMedians::default();
        for gap in [10, 20, 30] {
            medians.observe(Some(0), gap);
        }
        for gap in [100, 200, 300] {
            medians.observe(Some(1), gap);
        }
        medians.observe(None, 1000);
        medians.observe(Some(MAX_HARNESSES), 2000);
        assert_eq!(medians.predict(Some(0), 3).unwrap().estimate_ms, 20.0);
        assert_eq!(medians.predict(Some(1), 3).unwrap().estimate_ms, 200.0);
        for index in [None, Some(2), Some(MAX_HARNESSES), Some(usize::MAX)] {
            let fallback = medians.predict(index, 3).unwrap();
            assert_eq!(fallback.source, "global_median");
            assert_eq!(fallback.samples, 8);
            assert_eq!(fallback.estimate_ms, 150.0);
        }
    }

    #[test]
    fn rolling_windows_retain_only_the_latest_observations() {
        let mut medians = HarnessMedians::new();
        for _ in 0..MEDIAN_WINDOW {
            medians.observe(Some(0), 1);
        }
        for _ in 0..MEDIAN_WINDOW {
            medians.observe(Some(0), 9000);
        }
        for index in [Some(0), None] {
            let prediction = medians.predict(index, MEDIAN_WINDOW as u64).unwrap();
            assert_eq!(prediction.estimate_ms, 9000.0);
            assert_eq!(prediction.samples, MEDIAN_WINDOW as u64);
            assert!(medians.predict(index, MEDIAN_WINDOW as u64 + 1).is_none());
        }
        assert_eq!(medians.harnesses.len(), MAX_HARNESSES);
    }

    #[test]
    fn even_medians_preserve_half_milliseconds_and_avoid_integer_overflow() {
        let mut medians = HarnessMedians::new();
        medians.observe(Some(0), 0);
        medians.observe(Some(0), 1);
        assert_eq!(medians.predict(Some(0), 1).unwrap().estimate_ms, 0.5);
        let mut large = HarnessMedians::new();
        large.observe(Some(0), u64::MAX);
        large.observe(Some(0), u64::MAX - 1);
        let estimate = large.predict(Some(0), 1).unwrap().estimate_ms;
        assert!(estimate.is_finite());
        assert_eq!(estimate, u64::MAX as f64);
        let mut rounded = HarnessMedians::new();
        rounded.observe(Some(0), (1_u64 << 53) + 1);
        rounded.observe(Some(0), (1_u64 << 53) + 3);
        assert_eq!(
            rounded.predict(Some(0), 1).unwrap().estimate_ms,
            ((1_u64 << 53) + 2) as f64
        );
    }

    #[test]
    fn vocabulary_accepts_only_unique_bounded_ascii_labels() {
        assert!(validate_harnesses(&[]).is_ok());
        assert!(validate_harnesses(&labels(&["codex", "harbor-2.0", "cli_agent"])).is_ok());
        assert!(validate_harnesses(&["a".repeat(64)]).is_ok());
        assert!(
            validate_harnesses(
                &(0..MAX_HARNESSES)
                    .map(|i| format!("h{i}"))
                    .collect::<Vec<_>>()
            )
            .is_ok()
        );
        for invalid in ["", "Codex", "a b", "a\tb", "a\nb", "a/b", "h\u{00e9}"] {
            assert!(validate_harnesses(&labels(&[invalid])).is_err());
        }
        assert!(validate_harnesses(&["a".repeat(65)]).is_err());
        assert!(validate_harnesses(&labels(&["codex", "codex"])).is_err());
        assert!(
            validate_harnesses(
                &(0..=MAX_HARNESSES)
                    .map(|i| format!("h{i}"))
                    .collect::<Vec<_>>()
            )
            .is_err()
        );
    }
}
