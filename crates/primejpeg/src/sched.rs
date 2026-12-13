//! Deadline-ordered jobs run by the threads of the current pool: idle threads take the job
//! with the earliest deadline, a waiting thread runs jobs itself, and threads spin for a
//! while before they leave. A job may name a lane, one to a thread: among jobs with one
//! deadline a thread takes its own lane's before another's, so work that shares data stays
//! on the core that has it.
//!
//! Threads of the pool are called in as jobs are queued and join a run as they come free,
//! at any time while it lasts. One that finds nothing to do leaves rather than sleep: it
//! may have come in from inside other parallel work, a sink's for one, which waits for it.
//! [`inside`] tells code that runs both ways which way it is running.

use std::any::Any;
use std::cell::Cell;
use std::collections::BinaryHeap;
use std::marker::PhantomData;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Condvar, Mutex, MutexGuard, TryLockError};

pub(crate) type Job<'a> = Box<dyn FnOnce() + Send + 'a>;

/// How long a thread with nothing to run looks for a job before it sleeps: about the gap
/// between one round of jobs and the next. Longer looking costs more than it saves on many
/// cores, where every idle thread's looking slows the shared cache the busy ones read.
const SPIN: std::time::Duration = std::time::Duration::from_micros(20);

/// Looks for `found` to hold for `SPIN`, further apart each time; whether it came to.
fn spin(found: impl Fn() -> bool) -> bool {
    // WebAssembly has no clock to read; there a count of rounds stands in for the time.
    let start = (!cfg!(target_family = "wasm")).then(std::time::Instant::now);
    let mut pause = 1;
    for round in 1u32.. {
        if found() {
            return true;
        }
        for _ in 0..pause {
            std::hint::spin_loop();
        }
        pause = (pause * 2).min(64);
        if round % 8 == 0 && start.map_or(round >= 64, |s| s.elapsed() >= SPIN) {
            break;
        }
    }
    found()
}

struct Entry<'a> {
    at: (u64, u64),
    job: Job<'a>,
}

impl PartialEq for Entry<'_> {
    fn eq(&self, o: &Self) -> bool {
        self.at == o.at
    }
}

impl Eq for Entry<'_> {}

impl PartialOrd for Entry<'_> {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

impl Ord for Entry<'_> {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.at.cmp(&self.at)
    }
}

#[derive(Default)]
struct Heap<'a> {
    jobs: BinaryHeap<Entry<'a>>,
    /// Jobs with a lane, by lane; the caller of [`run`] has the last one.
    lanes: Vec<BinaryHeap<Entry<'a>>>,
    seq: u64,
}

impl<'a> Heap<'a> {
    fn push(&mut self, deadline: u64, lane: Option<usize>, job: Job<'a>) {
        let at = (deadline, self.seq);
        self.seq += 1;
        match lane {
            Some(k) => {
                let n = self.lanes.len();
                self.lanes[k % n].push(Entry { at, job })
            }
            None => self.jobs.push(Entry { at, job }),
        }
    }
}

struct Queue<'a> {
    heap: Mutex<Heap<'a>>,
    queued: AtomicUsize,
    started: AtomicUsize,
    /// Threads called in and not yet gone.
    active: AtomicUsize,
    done: AtomicUsize,
    waiting: AtomicBool,
    signal: Mutex<()>,
    finished: Condvar,
    stop: AtomicBool,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    workers: usize,
}

/// Jobs that live as long as `'a`; see [`run`].
pub(crate) struct Pool<'p, 'a> {
    q: &'p Queue<'a>,
    /// Calls one more thread of the rayon pool in.
    call: Option<&'p (dyn Fn() + Sync)>,
}

thread_local! {
    static BUSY: Cell<bool> = const { Cell::new(false) };
    static LANE: Cell<usize> = const { Cell::new(0) };
}

/// Whether this thread is running a job of a pool, or the function a pool was made for.
pub(crate) fn inside() -> bool {
    BUSY.get()
}

/// Runs `f` with a pool whose jobs run on the calling thread while it waits and on up to
/// `workers` other threads of the current rayon pool. `f` starts at once, and the threads
/// are called in as jobs come, for as long as it runs.
pub(crate) fn run<'a, R>(workers: usize, f: impl FnOnce(&Pool<'_, 'a>) -> R) -> R {
    let threads = workers.min(rayon::current_num_threads().saturating_sub(1));
    let q = Queue {
        heap: Mutex::new(Heap {
            lanes: (0..=threads).map(|_| BinaryHeap::new()).collect(),
            ..Heap::default()
        }),
        queued: AtomicUsize::new(0),
        started: AtomicUsize::new(0),
        active: AtomicUsize::new(0),
        done: AtomicUsize::new(0),
        waiting: AtomicBool::new(false),
        signal: Mutex::new(()),
        finished: Condvar::new(),
        stop: AtomicBool::new(false),
        panic: Mutex::new(None),
        workers: threads,
    };
    let outer = (BUSY.replace(true), LANE.replace(threads));
    let r = if q.workers == 0 {
        panic::catch_unwind(AssertUnwindSafe(|| f(&Pool { q: &q, call: None })))
    } else {
        rayon::in_place_scope(|s| {
            let q = &q;
            let call = || s.spawn(move |_| q.serve());
            let pool = Pool {
                q,
                call: Some(&call),
            };
            let r = panic::catch_unwind(AssertUnwindSafe(|| f(&pool)));
            q.stop.store(true, SeqCst);
            r
        })
    };
    BUSY.set(outer.0);
    LANE.set(outer.1);
    r.unwrap_or_else(|e| panic::resume_unwind(e))
}

pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl<'a> Pool<'_, 'a> {
    /// Queues `job`; jobs with earlier deadlines run first, equal deadlines in queue order.
    pub(crate) fn spawn(&self, deadline: u64, job: impl FnOnce() + Send + 'a) {
        self.push(deadline, [(None, Box::new(job) as Job<'a>)].into_iter());
    }

    fn push(&self, deadline: u64, jobs: impl Iterator<Item = (Option<usize>, Job<'a>)>) {
        let q = self.q;
        let mut h = lock(&q.heap);
        for (lane, job) in jobs {
            h.push(deadline, lane, job);
            q.queued.fetch_add(1, SeqCst);
        }
        drop(h);
        let Some(call) = self.call else {
            return;
        };
        // A thread for each queued job, as far as there are threads.
        while q.active.load(SeqCst) < q.workers.min(q.queued.load(SeqCst)) {
            let a = q.active.load(SeqCst);
            if q.active.compare_exchange(a, a + 1, SeqCst, SeqCst).is_ok() {
                call();
            }
        }
    }

    /// Runs queued jobs on this thread until `ready` holds; a panicking job panics here.
    pub(crate) fn wait(&self, ready: impl Fn() -> bool) {
        let q = self.q;
        q.settle(&|| ready() || lock(&q.panic).is_some());
        q.rethrow();
    }
}

/// Jobs that may borrow what lives for `'s` and queue more of their own; see
/// [`Pool::scope`].
pub(crate) struct Scope<'p, 's, 'a> {
    pool: Pool<'p, 'a>,
    left: AtomicUsize,
    /// Invariant in `'s`, so that what the jobs borrow lives for the whole of the scope.
    life: PhantomData<fn(&'s ()) -> &'s ()>,
}

impl<'a> Pool<'_, 'a> {
    /// Runs `f` with a scope whose jobs may borrow what outlives this call and queue more
    /// jobs through it; returns once `f` and every job of the scope have finished.
    pub(crate) fn scope<'s, R>(&self, f: impl FnOnce(&Scope<'_, 's, 'a>) -> R) -> R {
        let s = Scope {
            pool: Pool {
                q: self.q,
                call: self.call,
            },
            left: AtomicUsize::new(0),
            life: PhantomData,
        };
        let r = panic::catch_unwind(AssertUnwindSafe(|| f(&s)));
        self.q.settle(&|| s.left.load(SeqCst) == 0);
        self.q.rethrow();
        r.unwrap_or_else(|e| panic::resume_unwind(e))
    }
}

impl<'s, 'a> Scope<'_, 's, 'a> {
    /// Queues `job` with `deadline`, in `lane` if it names one; see [`Pool::spawn`].
    pub(crate) fn spawn(
        &self,
        deadline: u64,
        lane: Option<usize>,
        job: impl FnOnce(&Self) + Send + 's,
    ) {
        struct Left<'l>(&'l AtomicUsize);
        impl Drop for Left<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, SeqCst);
            }
        }
        self.left.fetch_add(1, SeqCst);
        let left = Left(&self.left);
        let job: Job<'_> = Box::new(move || {
            let _left = left;
            job(self);
        });
        // SAFETY: only the lifetime changes; `Pool::scope` returns only after every job of
        // the scope has run or been dropped, and what the jobs borrow outlives that call.
        let job = unsafe { std::mem::transmute::<Job<'_>, Job<'a>>(job) };
        self.pool.push(deadline, [(lane, job)].into_iter());
    }
}

impl<'a> Queue<'a> {
    /// The job this thread runs next: one with the earliest deadline, from its own lane
    /// if one is there, else one without a lane, else another lane's. None while another
    /// thread has the queue: the caller looks again rather than sleep on the lock.
    fn pop(&self) -> Option<Job<'a>> {
        if self.queued.load(SeqCst) == 0 {
            return None;
        }
        let me = LANE.get();
        let mut h = match self.heap.try_lock() {
            Ok(h) => h,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return None,
        };
        let due = |q: &BinaryHeap<Entry<'a>>| q.peek().map(|e| e.at);
        // Deadline first, then whose job it is, then queue order.
        let own = h.lanes.get(me).and_then(due).map(|at| (at.0, 0, at.1, me));
        let free = due(&h.jobs).map(|at| (at.0, 1, at.1, usize::MAX));
        let other = (0..h.lanes.len())
            .filter(|&k| k != me)
            .filter_map(|k| due(&h.lanes[k]).map(|at| (at.0, 2, at.1, k)));
        let (.., k) = other.chain(own).chain(free).min()?;
        let e = match h.lanes.get_mut(k) {
            Some(lane) => lane.pop(),
            None => h.jobs.pop(),
        }?;
        self.queued.fetch_sub(1, SeqCst);
        Some(e.job)
    }

    fn call(&self, job: Job<'a>) {
        if let Err(e) = panic::catch_unwind(AssertUnwindSafe(job)) {
            lock(&self.panic).get_or_insert(e);
        }
        self.done.fetch_add(1, SeqCst);
        if self.waiting.load(SeqCst) {
            drop(lock(&self.signal));
            self.finished.notify_all();
        }
    }

    /// Runs jobs on a thread called in, until it finds none for a while.
    fn serve(&self) {
        // A thread already in a run, this one or another, stays with it.
        if self.stop.load(SeqCst) || BUSY.replace(true) {
            self.active.fetch_sub(1, SeqCst);
            return;
        }
        LANE.set(self.started.fetch_add(1, SeqCst) % self.workers);
        loop {
            while !self.stop.load(SeqCst) {
                if let Some(job) = self.pop() {
                    self.call(job);
                    continue;
                }
                if !spin(|| self.queued.load(SeqCst) != 0 || self.stop.load(SeqCst)) {
                    break;
                }
            }
            self.active.fetch_sub(1, SeqCst);
            // Whoever queued a job while this thread was leaving counted it in still.
            let a = self.active.load(SeqCst);
            let stay = self.queued.load(SeqCst) > a && a < self.workers && !self.stop.load(SeqCst);
            if !stay
                || self
                    .active
                    .compare_exchange(a, a + 1, SeqCst, SeqCst)
                    .is_err()
            {
                break;
            }
        }
        BUSY.set(false);
    }

    fn settle(&self, ready: &impl Fn() -> bool) {
        loop {
            let seen = self.done.load(SeqCst);
            if ready() {
                return;
            }
            if let Some(job) = self.pop() {
                self.call(job);
                continue;
            }
            if spin(|| self.done.load(SeqCst) != seen || self.queued.load(SeqCst) != 0) {
                continue;
            }
            let g = lock(&self.signal);
            self.waiting.store(true, SeqCst);
            if self.done.load(SeqCst) == seen && self.queued.load(SeqCst) == 0 {
                drop(self.finished.wait(g).unwrap_or_else(|e| e.into_inner()));
            }
            self.waiting.store(false, SeqCst);
        }
    }

    fn rethrow(&self) {
        if let Some(e) = lock(&self.panic).take() {
            panic::resume_unwind(e);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;
    use std::thread;

    fn pool(n: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
    }

    #[test]
    fn earliest_deadline_runs_first() {
        let order = Mutex::new(Vec::new());
        pool(1).install(|| {
            run(usize::MAX, |p| {
                for d in [5u64, 1, 3, 1, 0] {
                    let order = &order;
                    p.spawn(d, move || lock(order).push(d));
                }
                p.wait(|| lock(&order).len() == 5);
            })
        });
        assert_eq!(*lock(&order), [0, 1, 1, 3, 5]);
    }

    #[test]
    fn scopes_borrow_and_spawns_finish_on_every_pool() {
        for n in [1, 2, 7] {
            let sum = AtomicU64::new(0);
            pool(n).install(|| {
                run(usize::MAX, |p| {
                    let sum = &sum;
                    for k in 0..100u64 {
                        p.spawn(k, move || {
                            sum.fetch_add(k, SeqCst);
                        });
                    }
                    for round in 0..50 {
                        let parts: Vec<AtomicU64> = (0..16).map(|_| AtomicU64::new(0)).collect();
                        p.scope(|s| {
                            for (i, v) in parts.iter().enumerate() {
                                // Each job queues another, which finishes before the scope.
                                s.spawn(round, Some(i), move |s| {
                                    s.spawn(round, None, move |_| {
                                        v.store(i as u64 * round, SeqCst);
                                    })
                                });
                            }
                        });
                        let total: u64 = parts.iter().map(|v| v.load(SeqCst)).sum();
                        assert_eq!(total, 120 * round);
                    }
                    p.wait(|| sum.load(SeqCst) == 4950);
                })
            });
        }
    }

    #[test]
    fn threads_busy_when_a_run_starts_join_it_later() {
        use std::collections::HashSet;
        use std::time::Duration;
        let p4 = pool(4);
        let ids = Mutex::new(Vec::new());
        p4.install(|| {
            // The other three threads are held up when the run starts.
            let held = AtomicUsize::new(0);
            rayon::scope(|s| {
                for _ in 0..3 {
                    s.spawn(|_| {
                        held.fetch_add(1, SeqCst);
                        thread::sleep(Duration::from_millis(20));
                    });
                }
                while held.load(SeqCst) < 3 {
                    thread::yield_now();
                }
                run(usize::MAX, |p| {
                    let ids = &ids;
                    for k in 0..40u64 {
                        p.spawn(k, move || {
                            assert!(inside());
                            thread::sleep(Duration::from_millis(5));
                            lock(ids).push(thread::current().id());
                        });
                    }
                    p.wait(|| lock(ids).len() == 40);
                })
            })
        });
        let ran: HashSet<_> = lock(&ids).iter().copied().collect();
        assert!(ran.len() > 1);
    }

    #[test]
    fn nested_parallel_work_inside_jobs_finishes() {
        use rayon::prelude::*;
        let p8 = pool(8);
        for _ in 0..200 {
            let ran = AtomicUsize::new(0);
            p8.install(|| {
                run(usize::MAX, |p| {
                    p.scope(|s| {
                        for k in 0..64u64 {
                            let ran = &ran;
                            s.spawn(k, None, move |_| {
                                let n: u64 = (0..1000u64).into_par_iter().map(|x| x ^ k).sum();
                                assert_ne!(n, 1);
                                ran.fetch_add(1, SeqCst);
                            });
                        }
                    });
                })
            });
            assert_eq!(ran.load(SeqCst), 64);
        }
    }

    #[test]
    fn a_panicking_job_panics_the_caller_after_the_others_finish() {
        let ran = AtomicUsize::new(0);
        let r = panic::catch_unwind(AssertUnwindSafe(|| {
            pool(4).install(|| {
                run(usize::MAX, |p| {
                    let ran = &ran;
                    p.scope(|s| {
                        for i in 0..8 {
                            s.spawn(0, None, move |_| {
                                assert_ne!(i, 3);
                                ran.fetch_add(1, SeqCst);
                            });
                        }
                    });
                })
            })
        }));
        assert!(r.is_err());
        assert_eq!(ran.load(SeqCst), 7);
    }
}
