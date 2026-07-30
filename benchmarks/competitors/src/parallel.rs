use std::sync::atomic::{AtomicUsize, Ordering};

pub(crate) fn parallel_for<F>(count: usize, workers: usize, action: F)
where
    F: Fn(usize) + Sync,
{
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers.min(count).max(1) {
            let action = &action;
            let next = &next;
            scope.spawn(move || {
                loop {
                    let position = next.fetch_add(1, Ordering::Relaxed);
                    if position >= count {
                        break;
                    }
                    action(position);
                }
            });
        }
    });
}

pub(crate) fn parallel_map<T, F>(count: usize, workers: usize, action: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    let next = AtomicUsize::new(0);
    let mut slots = Vec::with_capacity(count);
    slots.extend(std::iter::repeat_with(|| None).take(count));
    let slots = std::sync::Mutex::new(slots);
    std::thread::scope(|scope| {
        for _ in 0..workers.min(count).max(1) {
            let action = &action;
            let next = &next;
            let slots = &slots;
            scope.spawn(move || {
                loop {
                    let position = next.fetch_add(1, Ordering::Relaxed);
                    if position >= count {
                        break;
                    }
                    slots.lock().expect("output lock")[position] = Some(action(position));
                }
            });
        }
    });
    slots
        .into_inner()
        .expect("output lock")
        .into_iter()
        .map(|slot| slot.expect("worker filled output"))
        .collect()
}
