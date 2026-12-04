#![cfg(all(
    tokio_unstable,
    feature = "rt-multi-thread",
    feature = "sync",
    feature = "time"
))]

use std::sync::{mpsc, Arc, Barrier};
use std::time::Duration;
use tokio::runtime::Builder;
use tokio::sync::Notify;

#[test]
fn external_threads_wake_registered_tasks() {
    const PRODUCERS: usize = 8;
    const TASKS_PER_PRODUCER: usize = 64;
    const TASKS: usize = PRODUCERS * TASKS_PER_PRODUCER;

    let runtime = Builder::new_multi_thread()
        .worker_threads(4)
        .enable_sharded_inject_queue()
        .enable_time()
        .build()
        .unwrap();
    let notifications: Vec<_> = (0..TASKS).map(|_| Arc::new(Notify::new())).collect();
    let (ready_tx, ready_rx) = mpsc::channel();
    let handles: Vec<_> = notifications
        .iter()
        .enumerate()
        .map(|(id, notify)| {
            let notify = notify.clone();
            let ready_tx = ready_tx.clone();
            runtime.spawn(async move {
                let notified = notify.notified();
                tokio::pin!(notified);
                // Register the waiter before releasing the producer. This
                // exercises remote wakeups rather than stored permits.
                notified.as_mut().enable();
                ready_tx.send(()).unwrap();
                notified.await;
                id
            })
        })
        .collect();

    drop(ready_tx);
    for _ in 0..TASKS {
        ready_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    }

    let barrier = Barrier::new(PRODUCERS);
    std::thread::scope(|scope| {
        for batch in notifications.chunks(TASKS_PER_PRODUCER) {
            let barrier = &barrier;
            scope.spawn(move || {
                barrier.wait();
                for notify in batch {
                    notify.notify_one();
                }
            });
        }
    });

    let sum = runtime.block_on(async {
        tokio::time::timeout(Duration::from_secs(10), async {
            let mut sum = 0;
            for handle in handles {
                sum += handle.await.unwrap();
            }
            sum
        })
        .await
        .expect("remotely notified tasks must complete")
    });
    assert_eq!(sum, TASKS * (TASKS - 1) / 2);
}
