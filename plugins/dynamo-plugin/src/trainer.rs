// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded background updates with one model writer and immutable prediction snapshots.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, TryAcquireError, mpsc};

use crate::think_time::{Features, OnlineLearner, PredictionModel, UpdateOutcome};

#[derive(Clone, Debug)]
struct Publication {
    model: Arc<dyn PredictionModel>,
    at: Instant,
}

#[derive(Debug, Default)]
struct Counters {
    accepted: AtomicU64,
    applied: AtomicU64,
    rejected: AtomicU64,
    queue_full: AtomicU64,
    stopped: AtomicU64,
    discarded: AtomicU64,
    pending: AtomicU64,
    active: AtomicU64,
}

#[derive(Debug)]
struct Shared {
    publication: RwLock<Publication>,
    admission: Arc<Semaphore>,
    alive: AtomicBool,
    counters: Counters,
}

impl Shared {
    fn publication(&self) -> Publication {
        self.publication
            .read()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
    }

    fn publish(&self, model: Arc<dyn PredictionModel>) {
        let next = Publication {
            model,
            at: Instant::now(),
        };
        let previous = {
            let mut publication = self
                .publication
                .write()
                .unwrap_or_else(|error| error.into_inner());
            std::mem::replace(&mut *publication, next)
        };
        // Releasing a previous model must not hold up readers of the new publication.
        drop(previous);
    }
}

/// Point-in-time counters are approximate under concurrency; snapshots themselves are immutable.
#[derive(Clone, Debug)]
pub(crate) struct TrainerStats {
    pub(crate) accepted: u64,
    pub(crate) applied: u64,
    /// Invalid submissions and updates rejected by the underlying model.
    pub(crate) rejected: u64,
    pub(crate) queue_full: u64,
    pub(crate) stopped: u64,
    pub(crate) discarded: u64,
    pub(crate) pending: u64,
    pub(crate) active: u64,
    pub(crate) alive: bool,
    pub(crate) snapshot_samples: u64,
    pub(crate) snapshot_age_ms: u64,
}

impl TrainerStats {
    pub(crate) fn as_json(&self) -> Value {
        json!({
            "accepted": self.accepted, "applied": self.applied,
            "rejected": self.rejected, "queue_full": self.queue_full,
            "stopped": self.stopped, "discarded": self.discarded,
            "pending": self.pending, "active": self.active, "alive": self.alive,
            "snapshot_samples": self.snapshot_samples,
            "snapshot_age_ms": self.snapshot_age_ms,
        })
    }
}

#[derive(Clone, Copy, Debug)]
enum JobState {
    Queued,
    Active,
    Settled,
}

#[derive(Debug)]
struct Job {
    features: Features,
    target: f64,
    permit: Option<OwnedSemaphorePermit>,
    shared: Arc<Shared>,
    state: JobState,
}

impl Job {
    fn begin(&mut self) {
        self.shared.counters.pending.fetch_sub(1, Ordering::Relaxed);
        self.shared.counters.active.fetch_add(1, Ordering::Relaxed);
        self.state = JobState::Active;
    }

    fn settle(&mut self) {
        drop(self.permit.take());
        self.shared.counters.active.fetch_sub(1, Ordering::Relaxed);
        self.state = JobState::Settled;
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        drop(self.permit.take());
        match self.state {
            JobState::Queued => {
                self.shared.counters.pending.fetch_sub(1, Ordering::Relaxed);
            }
            JobState::Active => {
                self.shared.counters.active.fetch_sub(1, Ordering::Relaxed);
            }
            JobState::Settled => return,
        }
        self.shared
            .counters
            .discarded
            .fetch_add(1, Ordering::Relaxed);
    }
}

/// A nonblocking producer and reader of the last fully published model.
#[derive(Clone, Debug)]
pub(crate) struct TrainerHandle {
    sender: mpsc::Sender<Job>,
    shared: Arc<Shared>,
}

impl TrainerHandle {
    pub(crate) fn stats(&self) -> TrainerStats {
        let counters = &self.shared.counters;
        let publication = self.shared.publication();
        TrainerStats {
            accepted: counters.accepted.load(Ordering::Relaxed),
            applied: counters.applied.load(Ordering::Relaxed),
            rejected: counters.rejected.load(Ordering::Relaxed),
            queue_full: counters.queue_full.load(Ordering::Relaxed),
            stopped: counters.stopped.load(Ordering::Relaxed),
            discarded: counters.discarded.load(Ordering::Relaxed),
            pending: counters.pending.load(Ordering::Relaxed),
            active: counters.active.load(Ordering::Relaxed),
            alive: self.shared.alive.load(Ordering::Acquire),
            snapshot_samples: publication.model.samples(),
            snapshot_age_ms: u64::try_from(publication.at.elapsed().as_millis())
                .unwrap_or(u64::MAX),
        }
    }

    fn submit(&self, features: &Features, target: f64) -> UpdateOutcome {
        let counters = &self.shared.counters;
        if !self.shared.alive.load(Ordering::Acquire) {
            counters.stopped.fetch_add(1, Ordering::Relaxed);
            return UpdateOutcome::Stopped;
        }
        if !target.is_finite()
            || target < 0.0
            || !features
                .iter()
                .all(|value| value.is_finite() && (0.0..=1.0).contains(value))
        {
            counters.rejected.fetch_add(1, Ordering::Relaxed);
            return UpdateOutcome::Rejected;
        }
        let slot = match self.sender.try_reserve() {
            Ok(slot) => slot,
            Err(mpsc::error::TrySendError::Full(_)) => {
                counters.queue_full.fetch_add(1, Ordering::Relaxed);
                return UpdateOutcome::QueueFull;
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                counters.stopped.fetch_add(1, Ordering::Relaxed);
                return UpdateOutcome::Stopped;
            }
        };
        let permit = match Arc::clone(&self.shared.admission).try_acquire_owned() {
            Ok(permit) => permit,
            Err(TryAcquireError::NoPermits) => {
                counters.queue_full.fetch_add(1, Ordering::Relaxed);
                return UpdateOutcome::QueueFull;
            }
            Err(TryAcquireError::Closed) => {
                counters.stopped.fetch_add(1, Ordering::Relaxed);
                return UpdateOutcome::Stopped;
            }
        };
        counters.accepted.fetch_add(1, Ordering::Relaxed);
        counters.pending.fetch_add(1, Ordering::Relaxed);
        slot.send(Job {
            features: *features,
            target,
            permit: Some(permit),
            shared: Arc::clone(&self.shared),
            state: JobState::Queued,
        });
        UpdateOutcome::Queued
    }
}

impl OnlineLearner for TrainerHandle {
    fn predict(&self, features: &Features) -> f64 {
        self.snapshot().predict(features)
    }

    fn samples(&self) -> u64 {
        self.snapshot().samples()
    }

    fn snapshot(&self) -> Arc<dyn PredictionModel> {
        self.shared.publication().model
    }

    fn update(&mut self, features: &Features, target: f64) -> UpdateOutcome {
        self.submit(features, target)
    }
}

/// Owns the only mutable model; run this future with the plugin component's task ownership.
#[derive(Debug)]
pub(crate) struct TrainerWorker {
    receiver: mpsc::Receiver<Job>,
    shared: Arc<Shared>,
    model: Box<dyn OnlineLearner>,
}

impl TrainerWorker {
    pub(crate) async fn run(mut self) {
        while let Some(mut job) = self.receiver.recv().await {
            job.begin();
            // These bounded updates are synchronous: cancellation takes effect at the next yield.
            if matches!(
                self.model.update(&job.features, job.target),
                UpdateOutcome::Applied
            ) {
                let snapshot = self.model.snapshot();
                self.shared.publish(snapshot);
                self.shared.counters.applied.fetch_add(1, Ordering::Relaxed);
            } else {
                self.shared
                    .counters
                    .rejected
                    .fetch_add(1, Ordering::Relaxed);
            }
            job.settle();
            tokio::task::yield_now().await;
        }
    }
}

impl Drop for TrainerWorker {
    fn drop(&mut self) {
        // This also runs if run() was never polled or registration could not spawn its future.
        self.shared.alive.store(false, Ordering::Release);
        self.shared.admission.close();
        self.receiver.close();
    }
}

/// Bound all admitted labels, including the running update; the supplied model learns synchronously.
pub(crate) fn channel(
    model: Box<dyn OnlineLearner>,
    capacity: usize,
) -> Result<(TrainerHandle, TrainerWorker), String> {
    if capacity == 0 || capacity > Semaphore::MAX_PERMITS {
        return Err("trainer capacity must be positive and fit the semaphore range".into());
    }
    let shared = Arc::new(Shared {
        publication: RwLock::new(Publication {
            model: model.snapshot(),
            at: Instant::now(),
        }),
        admission: Arc::new(Semaphore::new(capacity)),
        alive: AtomicBool::new(true),
        counters: Counters::default(),
    });
    let (sender, receiver) = mpsc::channel(capacity);
    Ok((
        TrainerHandle {
            sender,
            shared: Arc::clone(&shared),
        },
        TrainerWorker {
            receiver,
            shared,
            model,
        },
    ))
}

#[cfg(test)]
mod tests {
    use std::sync::{Condvar, Mutex};
    use std::time::Duration;

    use super::*;
    use crate::think_time::FEATURE_COUNT;

    #[derive(Debug, Default)]
    struct Gate {
        started: AtomicBool,
        released: Mutex<bool>,
        wake: Condvar,
    }

    impl Gate {
        fn wait(&self) {
            let mut released = self.released.lock().unwrap();
            self.started.store(true, Ordering::Release);
            while !*released {
                released = self.wake.wait(released).unwrap();
            }
        }

        fn release(&self) {
            *self.released.lock().unwrap() = true;
            self.wake.notify_all();
        }
    }

    struct ReleaseOnDrop(Arc<Gate>);

    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            self.0.release();
        }
    }

    #[derive(Debug)]
    struct MockSnapshot {
        value: f64,
        samples: u64,
    }

    impl PredictionModel for MockSnapshot {
        fn predict(&self, _: &Features) -> f64 {
            self.value
        }

        fn samples(&self) -> u64 {
            self.samples
        }
    }

    #[derive(Debug, Default)]
    struct MockLearner {
        value: f64,
        samples: u64,
        gate: Option<Arc<Gate>>,
    }

    impl OnlineLearner for MockLearner {
        fn predict(&self, _: &Features) -> f64 {
            self.value
        }

        fn update(&mut self, _: &Features, target: f64) -> UpdateOutcome {
            if target == 2.0 {
                return UpdateOutcome::Rejected;
            }
            self.value = target;
            if let Some(gate) = &self.gate {
                gate.wait();
            }
            assert_ne!(target, 3.0, "intentional model panic");
            self.samples += 1;
            UpdateOutcome::Applied
        }

        fn samples(&self) -> u64 {
            self.samples
        }

        fn snapshot(&self) -> Arc<dyn PredictionModel> {
            Arc::new(MockSnapshot {
                value: self.value,
                samples: self.samples,
            })
        }
    }

    fn features() -> Features {
        let mut features = [0.0; FEATURE_COUNT];
        features[0] = 1.0;
        features
    }

    async fn wait_until(condition: impl Fn() -> bool) {
        tokio::time::timeout(Duration::from_secs(2), async {
            while !condition() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("trainer condition timed out");
    }

    #[test]
    fn dropping_an_unpolled_worker_future_discards_queued_labels() {
        let (mut handle, worker) = channel(Box::new(MockLearner::default()), 2).unwrap();
        assert!(matches!(
            handle.update(&features(), 0.5),
            UpdateOutcome::Queued
        ));
        assert!(matches!(
            handle.update(&features(), 0.7),
            UpdateOutcome::Queued
        ));
        drop(worker.run());
        let stats = handle.stats();
        assert!(!stats.alive);
        assert_eq!(stats.accepted, 2);
        assert_eq!(stats.discarded, 2);
        assert_eq!(stats.pending, 0);
        assert_eq!(stats.active, 0);
        assert!(matches!(
            handle.update(&features(), 0.9),
            UpdateOutcome::Stopped
        ));
        assert_eq!(handle.samples(), 0);
        assert_eq!(handle.stats().as_json()["discarded"], 2);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn total_admission_counts_running_work_and_publishes_only_complete_snapshots() {
        let gate = Arc::new(Gate::default());
        let _release = ReleaseOnDrop(Arc::clone(&gate));
        let (mut handle, worker) = channel(
            Box::new(MockLearner {
                gate: Some(Arc::clone(&gate)),
                ..MockLearner::default()
            }),
            2,
        )
        .unwrap();
        let frozen = handle.snapshot();
        assert!(matches!(
            handle.update(&features(), 0.5),
            UpdateOutcome::Queued
        ));
        assert!(matches!(
            handle.update(&features(), 0.7),
            UpdateOutcome::Queued
        ));
        assert!(matches!(
            handle.update(&features(), 0.9),
            UpdateOutcome::QueueFull
        ));
        let task = tokio::spawn(worker.run());
        wait_until(|| gate.started.load(Ordering::Acquire)).await;
        assert_eq!(handle.stats().active, 1);
        assert_eq!(handle.stats().pending, 1);
        assert!(matches!(
            handle.update(&features(), 0.9),
            UpdateOutcome::QueueFull
        ));
        // The private model has changed its value, but has not completed its update.
        assert_eq!(handle.predict(&features()), 0.0);
        assert_eq!(handle.samples(), 0);
        gate.release();
        wait_until(|| handle.stats().applied == 2 && handle.stats().active == 0).await;
        assert_eq!(handle.predict(&features()), 0.7);
        assert_eq!(handle.samples(), 2);
        assert_eq!(frozen.predict(&features()), 0.0);
        assert_eq!(frozen.samples(), 0);
        drop(handle);
        task.await.unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancelling_a_producer_does_not_release_a_running_update_slot() {
        let gate = Arc::new(Gate::default());
        let _release = ReleaseOnDrop(Arc::clone(&gate));
        let (mut handle, worker) = channel(
            Box::new(MockLearner {
                gate: Some(Arc::clone(&gate)),
                ..MockLearner::default()
            }),
            1,
        )
        .unwrap();
        let task = tokio::spawn(worker.run());
        let mut producer_handle = handle.clone();
        let producer = tokio::spawn(async move {
            assert!(matches!(
                producer_handle.update(&features(), 0.5),
                UpdateOutcome::Queued
            ));
            std::future::pending::<()>().await;
        });
        wait_until(|| gate.started.load(Ordering::Acquire)).await;
        producer.abort();
        assert!(producer.await.unwrap_err().is_cancelled());
        assert!(matches!(
            handle.update(&features(), 0.7),
            UpdateOutcome::QueueFull
        ));
        assert_eq!(handle.stats().active, 1);
        gate.release();
        wait_until(|| handle.stats().applied == 1 && handle.stats().active == 0).await;
        drop(handle);
        task.await.unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn abort_waits_for_native_update_then_discards_queued_work_and_can_restart() {
        let gate = Arc::new(Gate::default());
        let _release = ReleaseOnDrop(Arc::clone(&gate));
        let (mut handle, worker) = channel(
            Box::new(MockLearner {
                gate: Some(Arc::clone(&gate)),
                ..MockLearner::default()
            }),
            2,
        )
        .unwrap();
        assert_eq!(handle.update(&features(), 0.5), UpdateOutcome::Queued);
        assert_eq!(handle.update(&features(), 0.7), UpdateOutcome::Queued);
        let mut task = tokio::spawn(worker.run());
        wait_until(|| gate.started.load(Ordering::Acquire)).await;
        task.abort();
        assert!(
            tokio::time::timeout(Duration::from_millis(20), &mut task)
                .await
                .is_err()
        );
        assert_eq!(handle.stats().active, 1);
        gate.release();
        assert!(task.await.unwrap_err().is_cancelled());
        let stats = handle.stats();
        assert!(!stats.alive);
        assert_eq!(stats.applied, 1);
        assert_eq!(stats.discarded, 1);
        assert_eq!(stats.pending, 0);
        assert_eq!(stats.active, 0);
        assert_eq!(handle.predict(&features()), 0.5);
        assert!(matches!(
            handle.update(&features(), 0.9),
            UpdateOutcome::Stopped
        ));

        let (mut replacement, replacement_worker) =
            channel(Box::new(MockLearner::default()), 1).unwrap();
        let replacement_task = tokio::spawn(replacement_worker.run());
        assert_eq!(replacement.update(&features(), 0.25), UpdateOutcome::Queued);
        wait_until(|| replacement.stats().applied == 1).await;
        assert_eq!(replacement.predict(&features()), 0.25);
        drop(replacement);
        replacement_task.await.unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn invalid_and_model_rejected_updates_never_publish() {
        assert!(channel(Box::new(MockLearner::default()), 0).is_err());
        assert!(channel(Box::new(MockLearner::default()), usize::MAX).is_err());
        let (mut handle, worker) = channel(Box::new(MockLearner::default()), 2).unwrap();
        let frozen = handle.snapshot();
        for target in [f64::NAN, f64::INFINITY, -1.0] {
            assert!(matches!(
                handle.update(&features(), target),
                UpdateOutcome::Rejected
            ));
        }
        let mut invalid = features();
        invalid[1] = f64::NAN;
        assert!(matches!(
            handle.update(&invalid, 0.5),
            UpdateOutcome::Rejected
        ));
        let task = tokio::spawn(worker.run());
        assert!(matches!(
            handle.update(&features(), 2.0),
            UpdateOutcome::Queued
        ));
        wait_until(|| handle.stats().rejected == 5 && handle.stats().active == 0).await;
        assert_eq!(handle.stats().accepted, 1);
        assert_eq!(handle.stats().applied, 0);
        assert!(Arc::ptr_eq(&frozen, &handle.snapshot()));
        drop(handle);
        task.await.unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn model_panic_stops_training_and_preserves_the_last_snapshot() {
        let (mut handle, worker) = channel(Box::new(MockLearner::default()), 2).unwrap();
        let task = tokio::spawn(worker.run());
        assert_eq!(handle.update(&features(), 0.5), UpdateOutcome::Queued);
        wait_until(|| handle.stats().applied == 1).await;
        assert_eq!(handle.update(&features(), 3.0), UpdateOutcome::Queued);
        assert!(task.await.unwrap_err().is_panic());
        let stats = handle.stats();
        assert!(!stats.alive);
        assert_eq!(stats.active, 0);
        assert_eq!(stats.pending, 0);
        assert_eq!(stats.discarded, 1);
        assert_eq!(stats.applied, 1);
        assert_eq!(handle.predict(&features()), 0.5);
        assert_eq!(handle.samples(), 1);
        assert!(matches!(
            handle.update(&features(), 0.7),
            UpdateOutcome::Stopped
        ));
    }
}
