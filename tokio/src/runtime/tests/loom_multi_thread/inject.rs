use crate::runtime::scheduler::inject::ShardedInject;
use crate::runtime::tests::unowned;

use loom::sync::Arc;
use loom::thread;

#[test]
fn batch_push_races_with_pops() {
    loom::model(|| {
        let queue = Arc::new(ShardedInject::new(1));
        queue.push(unowned(async {}).0);

        let producer = {
            let queue = queue.clone();
            thread::spawn(move || queue.push_batch(std::iter::once(unowned(async {}).0)))
        };
        let consumer = {
            let queue = queue.clone();
            thread::spawn(move || usize::from(queue.pop().is_some()))
        };

        let mut popped = usize::from(queue.pop().is_some());
        popped += consumer.join().unwrap();
        producer.join().unwrap();

        // A pop may have read the old non-empty bit before another pop
        // drains the queue. Publishing the batch bit after unlocking could
        // then leave a set bit after both tasks have already been removed.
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
fn batch_push_races_with_close() {
    loom::model(|| {
        let queue = Arc::new(ShardedInject::new(1));
        let producer = {
            let queue = queue.clone();
            thread::spawn(move || queue.push_batch((0..2).map(|_| unowned(async {}).0)))
        };

        queue.close();
        producer.join().unwrap();
        assert!(queue.is_closed());

        let remaining = queue.len();
        assert!(remaining == 0 || remaining == 2);
        assert_eq!(queue.is_empty(), remaining == 0);
        for _ in 0..remaining {
            assert!(queue.pop().is_some());
        }
        assert!(queue.is_empty());
    });
}
