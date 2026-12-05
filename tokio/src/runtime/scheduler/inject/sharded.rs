//! A sharded inject queue for the multi-thread scheduler.
//!
//! Tasks live in a configurable number of shards, each with its own mutex,
//! closed bit, and length atomic, so concurrent pushers contend on
//! `1/num_shards` of a shard lock each instead of a single queue-wide mutex.
//! Each thread sticks to one randomly chosen shard: pushes go to it, and pop
//! scans start from it, covering the ring so every shard is eventually
//! drained.
//!
//! A word array tracks which shards are non-empty. For queues larger than a
//! single word, a separate atomic counts non-empty shards. Availability is
//! updated under the corresponding shard lock. The parking-worker protocol
//! must re-check emptiness with one atomic load, not a staggered word scan
//! that a concurrent push could slip behind.

use super::{Pop, Shared, Synced};

use crate::loom::sync::atomic::AtomicUsize;
use crate::loom::sync::Mutex;
use crate::runtime::task;
use crate::util::cacheline::CachePadded;

use std::sync::atomic::Ordering::Relaxed;

/// Returns this thread's sticky shard value, chosen randomly the first time
/// the thread touches a sharded queue. The value is reduced modulo the shard
/// count per queue.
#[cfg(not(loom))]
fn thread_shard_value() -> usize {
    use std::cell::Cell;

    std::thread_local! {
        static SHARD_VALUE: Cell<usize> = const { Cell::new(usize::MAX) };
    }

    SHARD_VALUE.with(|cell| {
        let mut value = cell.get();

        if value == usize::MAX {
            value = crate::runtime::context::thread_rng_n(u32::MAX) as usize;
            cell.set(value);
        }

        value
    })
}

const BITS_PER_WORD: usize = usize::BITS as usize;

#[cfg(not(loom))]
const ENV_SHARDS: &str = "TOKIO_UNSTABLE_SHARDED_INJECT_QUEUE_SHARDS";

/// Match Tokio's worker-count validation, but do not read TOKIO_WORKER_THREADS:
/// the default shard count follows available CPUs independently of workers.
#[cfg(not(loom))]
fn shard_count(value: Result<String, std::env::VarError>, available_cpus: usize) -> usize {
    match value {
        Ok(value) => {
            let count = value.parse::<usize>().unwrap_or_else(|e| {
                panic!("\"{ENV_SHARDS}\" must be usize, error: {e}, value: {value}")
            });
            assert!(count > 0, "\"{ENV_SHARDS}\" cannot be set to 0");
            count
        }
        Err(std::env::VarError::NotPresent) => available_cpus,
        Err(std::env::VarError::NotUnicode(value)) => {
            panic!("\"{ENV_SHARDS}\" must be valid unicode, error: {value:?}")
        }
    }
}

struct NonEmpty {
    words: Box<[CachePadded<AtomicUsize>]>,
    // Used only when more than one word is required. This preserves the
    // single-word fast path while making the parking re-check independent
    // of the number of shards. Only empty/non-empty transitions update it.
    count: CachePadded<AtomicUsize>,
}

impl NonEmpty {
    fn new(shards: usize) -> Self {
        Self {
            words: (0..shards.div_ceil(BITS_PER_WORD))
                .map(|_| CachePadded::new(AtomicUsize::new(0)))
                .collect(),
            count: CachePadded::new(AtomicUsize::new(0)),
        }
    }

    fn is_empty(&self) -> bool {
        if self.words.len() == 1 {
            self.words[0].load(Relaxed) == 0
        } else {
            self.count.load(Relaxed) == 0
        }
    }

    // Both updates must run under the affected shard's lock. In particular,
    // a pop must not decrement the count before its push has incremented it.
    fn set(&self, index: usize) {
        let bit = 1 << (index % BITS_PER_WORD);
        let old = self.words[index / BITS_PER_WORD].fetch_or(bit, Relaxed);
        if old & bit == 0 && self.words.len() > 1 {
            self.count.fetch_add(1, Relaxed);
        }
    }

    fn clear(&self, index: usize) {
        let bit = 1 << (index % BITS_PER_WORD);
        let old = self.words[index / BITS_PER_WORD].fetch_and(!bit, Relaxed);
        if old & bit != 0 && self.words.len() > 1 {
            self.count.fetch_sub(1, Relaxed);
        }
    }

    /// Scan set bits in shard order, starting at `start` and wrapping once.
    /// Each word is loaded once. A candidate may become empty before its
    /// shard is locked; the caller must check it under that shard's lock.
    fn candidates(&self, start: usize) -> impl Iterator<Item = usize> + '_ {
        let first_word = start / BITS_PER_WORD;
        let first_mask = self.words[first_word].load(Relaxed);
        let suffix = usize::MAX << (start % BITS_PER_WORD);

        std::iter::once((first_word, first_mask & suffix))
            .chain((1..self.words.len()).map(move |offset| {
                let word = (first_word + offset) % self.words.len();
                (word, self.words[word].load(Relaxed))
            }))
            .chain(std::iter::once((first_word, first_mask & !suffix)))
            .flat_map(|(word, mut mask)| {
                std::iter::from_fn(move || {
                    if mask == 0 {
                        return None;
                    }
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    Some(word * BITS_PER_WORD + bit)
                })
            })
    }
}

struct Shard<T: 'static> {
    shared: Shared<T>,
    synced: Mutex<Synced>,
}

pub(crate) struct ShardedInject<T: 'static> {
    /// Each shard is padded to its own cache line so that one shard's lock
    /// and length traffic does not falsely share with its neighbors'.
    shards: Box<[CachePadded<Shard<T>>]>,

    non_empty: NonEmpty,
}

impl<T: 'static> ShardedInject<T> {
    pub(crate) fn from_env() -> Self {
        // A production-sized queue is impractical for scheduler loom models.
        // Explicit constructors in queue tests still exercise multiple words.
        #[cfg(loom)]
        let num_shards = 1;
        #[cfg(not(loom))]
        let num_shards = shard_count(
            std::env::var(ENV_SHARDS),
            std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get),
        );
        Self::new(num_shards)
    }

    pub(crate) fn new(num_shards: usize) -> ShardedInject<T> {
        assert!(num_shards > 0, "inject queue must have at least one shard");

        ShardedInject {
            shards: (0..num_shards)
                .map(|_| {
                    let (shared, synced) = Shared::new();
                    CachePadded::new(Shard {
                        shared,
                        synced: Mutex::new(synced),
                    })
                })
                .collect(),
            non_empty: NonEmpty::new(num_shards),
        }
    }

    /// Pick a shard to push to: each thread sticks to one randomly chosen
    /// shard. Concurrent pushers are spread across shards, while a single
    /// pusher fills a single shard so a popper can grab its tasks in one
    /// batch. A worker's
    /// overflowed tasks likewise always go to that worker's own shard.
    #[cfg(not(loom))]
    fn push_shard(&self) -> usize {
        thread_shard_value() % self.shards.len()
    }

    // Loom scheduler models use a deterministic shard.
    #[cfg(loom)]
    fn push_shard(&self) -> usize {
        0
    }

    /// Pick the shard a pop scan starts from: each thread starts at its own
    /// sticky shard, so concurrent poppers spread across the shards, and a
    /// worker drains its own overflow first.
    #[cfg(not(loom))]
    fn scan_start(&self) -> usize {
        thread_shard_value() % self.shards.len()
    }

    #[cfg(loom)]
    fn scan_start(&self) -> usize {
        0
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.non_empty.is_empty()
    }

    pub(crate) fn len(&self) -> usize {
        self.non_empty
            .candidates(0)
            .map(|index| self.shards[index].shared.len())
            .sum()
    }

    /// Returns `true` only once every shard is closed: `close` closes the
    /// shards in index order, and this reads the last one, so an observer
    /// that sees the queue closed cannot race with a shard that is still
    /// accepting pushes. The shutdown drain relies on this: it runs only
    /// after workers observe the close, at which point a push to any shard
    /// either landed before that shard closed (and the drain collects it) or
    /// was rejected.
    pub(crate) fn is_closed(&self) -> bool {
        let shard = &self.shards[self.shards.len() - 1];
        let synced = shard.synced.lock();
        shard.shared.is_closed(&synced)
    }

    /// Closes every shard, returns `true` if the queue was open when the
    /// transition was made.
    pub(crate) fn close(&self) -> bool {
        let mut ret = false;

        for shard in self.shards.iter() {
            let mut synced = shard.synced.lock();
            ret |= shard.shared.close(&mut synced);
        }

        ret
    }

    /// Pushes a value into one of the shards.
    ///
    /// This does nothing if the queue is closed.
    pub(crate) fn push(&self, task: task::Notified<T>) {
        self.push_at(self.push_shard(), task);
    }

    fn push_at(&self, index: usize, task: task::Notified<T>) {
        let shard = &self.shards[index];

        let mut synced = shard.synced.lock();
        let was_empty = shard.shared.is_empty();

        // safety: passing the `Synced` this shard's `Shared` was created with
        unsafe { shard.shared.push(&mut synced, task) };

        if was_empty && !shard.shared.is_empty() {
            self.non_empty.set(index);
        }
    }

    pub(crate) fn pop(&self) -> Option<task::Notified<T>> {
        if self.is_empty() {
            return None;
        }

        for index in self.non_empty.candidates(self.scan_start()) {
            let shard = &self.shards[index];
            let mut synced = shard.synced.lock();

            // safety: passing the `Synced` this shard's `Shared` was created
            // with
            let task = unsafe { shard.shared.pop(&mut synced) };

            if shard.shared.is_empty() {
                self.non_empty.clear(index);
            }

            if task.is_some() {
                return task;
            }

            // The shard was emptied (and its bit cleared) after the mask was
            // loaded; move on to the next candidate.
        }

        None
    }

    /// Pushes several values into a single shard, preserving their order.
    ///
    /// This does nothing if the queue is closed.
    pub(crate) fn push_batch<I>(&self, iter: I)
    where
        I: Iterator<Item = task::Notified<T>>,
    {
        self.push_batch_at(self.push_shard(), iter);
    }

    fn push_batch_at<I>(&self, index: usize, iter: I)
    where
        I: Iterator<Item = task::Notified<T>>,
    {
        let shard = &self.shards[index];

        // Publish the non-empty bit before releasing the shard lock, just
        // like push. Pops clear the bit under the same lock, so the bit
        // cannot be published after another thread has drained the batch.
        // safety: passing the `Synced` this shard's `Shared` was created with
        unsafe {
            shard.shared.push_batch(&shard.synced, iter, || {
                self.non_empty.set(index);
            });
        }
    }

    /// Pops up to `n` values from the queue, scanning as many shards as it
    /// takes to fill the batch. `f` is called once per shard that
    /// contributes, with an iterator over that shard's values; it may not be
    /// called at all if every shard is empty.
    pub(crate) fn pop_n(&self, n: usize, mut f: impl FnMut(Pop<'_, T>)) {
        if n == 0 || self.is_empty() {
            return;
        }

        let mut remaining = n;
        for index in self.non_empty.candidates(self.scan_start()) {
            if remaining == 0 {
                return;
            }

            let shard = &self.shards[index];
            let mut synced = shard.synced.lock();

            // safety: passing the `Synced` this shard's `Shared` was created
            // with
            let tasks = unsafe { shard.shared.pop_n(&mut synced, remaining) };
            remaining -= tasks.len();

            if tasks.len() > 0 {
                f(tasks);
            }

            if shard.shared.is_empty() {
                self.non_empty.clear(index);
            }
        }
    }

    /// Pops every task from every shard into `dst`. Each shard is drained
    /// atomically with respect to concurrent pushes, but the drain as a
    /// whole is not: a task pushed concurrently may land in an
    /// already-drained shard and be missed. The taskdump tracer tolerates
    /// this, as such a task is already notified and is skipped by the trace.
    #[cfg(all(tokio_unstable, feature = "taskdump"))]
    pub(crate) fn drain_into(&self, dst: &mut Vec<task::Notified<T>>) {
        for (index, shard) in self.shards.iter().enumerate() {
            let mut synced = shard.synced.lock();

            // safety: passing the `Synced` this shard's `Shared` was created
            // with
            while let Some(task) = unsafe { shard.shared.pop(&mut synced) } {
                dst.push(task);
            }

            self.non_empty.clear(index);
        }
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;
    use crate::runtime::tests::{unowned, NoopSchedule};

    #[test]
    fn shard_count_uses_exact_cpu_default_and_override() {
        for cpus in [1, 16, 65, 192, 384, 513] {
            assert_eq!(shard_count(Err(std::env::VarError::NotPresent), cpus), cpus);
            assert_eq!(shard_count(Ok(cpus.to_string()), 4), cpus);
        }
    }

    #[test]
    fn shard_count_rejects_invalid_values() {
        for value in ["", "0", "-1", "1.5", "abc", "384 ", "18446744073709551616"] {
            assert!(std::panic::catch_unwind(|| shard_count(Ok(value.into()), 384)).is_err());
        }
        assert!(std::panic::catch_unwind(|| {
            shard_count(Err(std::env::VarError::NotUnicode("invalid".into())), 384)
        })
        .is_err());
    }

    #[test]
    fn environment_shard_count_child() {
        let Ok(expected) = std::env::var("TOKIO_TEST_INJECT_SHARDS_EXPECTED") else {
            return;
        };
        let expected = if expected == "cpu" {
            std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
        } else {
            expected.parse().unwrap()
        };
        let queue = ShardedInject::<NoopSchedule>::from_env();
        assert_eq!(queue.shards.len(), expected);
    }

    #[test]
    fn environment_controls_exact_shard_count() {
        // Environment changes are isolated to child processes, so parallel
        // tests and runtime construction in this process cannot observe them.
        for value in [None, Some("16"), Some("65"), Some("192"), Some("384")] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child
                .arg("--exact")
                .arg(
                    concat!(module_path!(), "::environment_shard_count_child")
                        .trim_start_matches("tokio::"),
                )
                .env("TOKIO_TEST_INJECT_SHARDS_EXPECTED", value.unwrap_or("cpu"))
                .env("TOKIO_WORKER_THREADS", "2");
            if let Some(value) = value {
                child.env(ENV_SHARDS, value);
            } else {
                child.env_remove(ENV_SHARDS);
            }
            let output = child.output().unwrap();
            assert!(output.status.success(), "child failed: {output:?}");
            assert!(
                String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                "child test did not run: {output:?}"
            );
        }
    }

    #[test]
    fn availability_scans_word_boundaries_and_wraps_once() {
        for shards in [1, 16, BITS_PER_WORD, BITS_PER_WORD + 1, 192, 384, 513] {
            let availability = NonEmpty::new(shards);
            assert!(availability.is_empty());
            for index in 0..shards {
                availability.set(index);
                // Repeated publication must not double-count a shard.
                availability.set(index);
            }
            for start in 0..shards {
                let actual: Vec<_> = availability.candidates(start).collect();
                let expected: Vec<_> = (start..shards).chain(0..start).collect();
                assert_eq!(actual, expected);
            }
            for index in 0..shards {
                availability.clear(index);
                availability.clear(index);
                assert_eq!(availability.is_empty(), index + 1 == shards);
            }
            assert_eq!(availability.candidates(0).count(), 0);
        }
    }

    #[test]
    fn multiword_queue_batches_close_and_drain() {
        let queue = ShardedInject::new(384);
        let indices = [0, BITS_PER_WORD - 1, BITS_PER_WORD, 191, 383];
        for index in indices {
            queue.push_at(index, unowned(async {}).0);
            queue.push_batch_at(index, (0..3).map(|_| unowned(async {}).0));
        }
        assert_eq!(queue.len(), 20);
        assert!(!queue.is_empty());
        queue.pop_n(0, |_| panic!("an empty request must not consume tasks"));
        assert_eq!(queue.len(), 20);
        assert!(queue.pop().is_some());
        let mut popped = 0;
        queue.pop_n(6, |tasks| popped += tasks.count());
        assert_eq!(popped, 6);
        assert_eq!(queue.len(), 13);

        assert!(queue.close());
        assert!(queue.is_closed());
        assert!(!queue.close());
        for index in indices {
            queue.push_at(index, unowned(async {}).0);
            queue.push_batch_at(index, (0..2).map(|_| unowned(async {}).0));
        }
        assert_eq!(queue.len(), 13);
        // Dropping each iterator must drain its batch and clear availability.
        queue.pop_n(usize::MAX, |_| {});
        assert!(queue.is_empty());
        assert_eq!(queue.len(), 0);
        assert!(queue.pop().is_none());
    }
}

#[cfg(all(test, loom))]
mod loom_tests {
    use super::*;
    use crate::runtime::tests::unowned;
    use loom::sync::Arc;
    use loom::thread;

    #[test]
    fn multiword_batch_push_races_with_pops() {
        loom::model(|| {
            let queue = Arc::new(ShardedInject::new(BITS_PER_WORD + 1));
            queue.push_at(0, unowned(async {}).0);
            let producer = {
                let queue = queue.clone();
                thread::spawn(move || {
                    queue.push_batch_at(BITS_PER_WORD, std::iter::once(unowned(async {}).0));
                })
            };
            let consumer = {
                let queue = queue.clone();
                thread::spawn(move || usize::from(queue.pop().is_some()))
            };
            let mut popped = usize::from(queue.pop().is_some());
            popped += consumer.join().unwrap();
            producer.join().unwrap();
            let remaining = 2 - popped;
            assert_eq!(queue.len(), remaining);
            assert_eq!(queue.is_empty(), remaining == 0);
            for _ in 0..remaining {
                assert!(queue.pop().is_some());
            }
            assert!(queue.is_empty());
        });
    }

    #[test]
    fn multiword_batch_push_races_with_close() {
        loom::model(|| {
            let queue = Arc::new(ShardedInject::new(BITS_PER_WORD + 1));
            let producer = {
                let queue = queue.clone();
                thread::spawn(move || {
                    queue.push_batch_at(BITS_PER_WORD, (0..2).map(|_| unowned(async {}).0));
                })
            };
            queue.close();
            producer.join().unwrap();
            assert!(queue.is_closed());
            let remaining = queue.len();
            assert!(remaining == 0 || remaining == 2);
            assert_eq!(queue.is_empty(), remaining == 0);
            queue.pop_n(2, |tasks| {
                assert_eq!(tasks.count(), remaining);
            });
            assert!(queue.is_empty());
        });
    }
}
