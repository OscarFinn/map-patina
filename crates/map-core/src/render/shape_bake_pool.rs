//! Shape bakes off the caller's thread: workers pull queued shapes off a
//! shared queue, trace and bake each one, and deliver the build products for
//! the render thread to place in the atlas. A worker touches nothing but the
//! geometry it was handed — never the engine, the allocator, the atlas or
//! wgpu — so a bake costs the pushing thread only the queueing.

use std::collections::HashSet;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use glam::DVec2;

use super::shape_bake::{BakeGrid, OrientedBox, bake, bbox, oriented_box, resolve};
use super::shape_cache::ShapeKey;
use super::shape_outline::OutlineElement;
use super::shapes::ShapeGeometry;

/// Threads the pool leaves alone: the render thread and the one pushing.
const BAKE_THREADS_RESERVED: usize = 2;

/// Most workers the pool ever runs. A push's shapes are independent, so more
/// threads keep paying off, but the pool is one tenant among several.
const BAKE_THREADS_MAX: usize = 4;

/// Workers this machine gets — every core but the reserved ones, at least
/// one, never more than the cap.
pub(super) fn bake_thread_count() -> usize {
    thread::available_parallelism()
        .map_or(1, |cores| cores.get())
        .saturating_sub(BAKE_THREADS_RESERVED)
        .clamp(1, BAKE_THREADS_MAX)
}

/// One shape's bake as a worker receives it: geometry already rebased to
/// `reference`. `generation` is stamped by `request`, not the caller.
pub(super) struct BakeJob {
    pub key: ShapeKey,
    pub geometry: ShapeGeometry,
    pub reference: DVec2,
    pub texels_across: u32,
    pub generation: u64,
}

/// Everything a bake produced for one shape, in the job's own reference.
pub(super) struct BuiltShape {
    pub outline: Vec<OutlineElement>,
    pub bbox_min: DVec2,
    pub bbox_max: DVec2,
    pub oriented: OrientedBox,
    pub grid: BakeGrid,
}

/// What one job produced. One travels per shape baked, so the built
/// variant stays inline rather than boxed.
#[allow(clippy::large_enum_variant)]
pub(super) enum BakeProducts {
    Built(BuiltShape),
    /// No ink or no depth of its own: there is nothing to place.
    NoInk,
    /// The gate turned the job away before it started.
    Skipped,
}

/// One finished job, delivered back to the render thread. `elapsed` is the
/// worker's own wall time on it.
pub(super) struct BakeDone {
    pub key: ShapeKey,
    pub reference: DVec2,
    pub generation: u64,
    pub products: BakeProducts,
    pub elapsed: Duration,
}

/// What a worker checks before starting: the generation a job must still
/// match, and the keys still worth baking. A queue can outlive what asked
/// for it, and the check is what keeps a worker off dead work.
#[derive(Default)]
pub(super) struct BakeGate {
    generation: u64,
    wanted: HashSet<ShapeKey>,
}

impl BakeGate {
    fn allows(&self, job: &BakeJob) -> bool {
        job.generation == self.generation && self.wanted.contains(&job.key)
    }
}

/// Runs `job` unless the gate turns it away. The calls are the whole bake:
/// resolve the geometry into pieces and an outline, measure its two boxes,
/// fill its grid.
fn run_job(job: BakeJob, gate: &Mutex<BakeGate>) -> BakeDone {
    let started = Instant::now();
    let products = if gate.lock().unwrap().allows(&job) {
        let (pieces, outline) = resolve(&job.geometry);
        match (
            bbox(&pieces),
            oriented_box(&pieces),
            bake(&pieces, &outline, job.texels_across),
        ) {
            (Some((bbox_min, bbox_max)), Some(oriented), Some(grid)) => {
                BakeProducts::Built(BuiltShape {
                    outline,
                    bbox_min,
                    bbox_max,
                    oriented,
                    grid,
                })
            }
            _ => BakeProducts::NoInk,
        }
    } else {
        BakeProducts::Skipped
    };
    BakeDone {
        key: job.key,
        reference: job.reference,
        generation: job.generation,
        products,
        elapsed: started.elapsed(),
    }
}

/// Where queued bakes run. `request` never blocks; results surface via
/// `drain_completed` on whatever later frame they are ready.
pub(super) trait ShapeBakeSource {
    /// Hands `job` to whichever worker picks it up next.
    fn request(&self, job: BakeJob);

    /// Replaces the keys workers will still bake for. Anything queued whose
    /// key is absent is skipped rather than baked.
    fn set_wanted(&self, wanted: HashSet<ShapeKey>);

    /// Retires every job already queued or running: their results carry the
    /// old generation and are dropped on arrival.
    fn cancel_all(&self);

    /// The generation a result must carry to still be worth landing.
    fn generation(&self) -> u64;

    /// Every job finished since the last call. Never blocks.
    fn drain_completed(&self) -> Vec<BakeDone>;
}

/// A fixed set of worker threads, spawned with the pool and joined on drop.
pub(super) struct ShapeBakePool {
    request_tx: Sender<BakeJob>,
    completion_rx: Receiver<BakeDone>,
    gate: Arc<Mutex<BakeGate>>,
    workers: Vec<JoinHandle<()>>,
}

impl ShapeBakePool {
    /// Spawns `thread_count` workers, each baking whatever jobs arrive until
    /// the pool is dropped.
    pub fn new(thread_count: usize) -> Self {
        let (request_tx, request_rx) = mpsc::channel::<BakeJob>();
        let request_rx = Arc::new(Mutex::new(request_rx));
        let (completion_tx, completion_rx) = mpsc::channel();
        let gate = Arc::new(Mutex::new(BakeGate::default()));

        let workers = (0..thread_count)
            .map(|_| {
                let request_rx = Arc::clone(&request_rx);
                let completion_tx = completion_tx.clone();
                let gate = Arc::clone(&gate);
                thread::spawn(move || {
                    loop {
                        // Lock only long enough to pull one job; the bake runs
                        // unlocked so workers don't serialise on it.
                        let next = request_rx.lock().unwrap().recv();
                        let Ok(job) = next else {
                            break; // every request_tx (the pool's) dropped: shut down.
                        };
                        if completion_tx.send(run_job(job, &gate)).is_err() {
                            break; // completion_rx (the pool's) dropped: nothing to deliver to.
                        }
                    }
                })
            })
            .collect();

        ShapeBakePool {
            request_tx,
            completion_rx,
            gate,
            workers,
        }
    }
}

impl ShapeBakeSource for ShapeBakePool {
    fn request(&self, mut job: BakeJob) {
        job.generation = self.gate.lock().unwrap().generation;
        // Only fails once every worker has exited, which happens during/after
        // `drop` — nothing left to hand `job` to either way.
        let _ = self.request_tx.send(job);
    }

    fn set_wanted(&self, wanted: HashSet<ShapeKey>) {
        self.gate.lock().unwrap().wanted = wanted;
    }

    fn cancel_all(&self) {
        self.gate.lock().unwrap().generation += 1;
    }

    fn generation(&self) -> u64 {
        self.gate.lock().unwrap().generation
    }

    fn drain_completed(&self) -> Vec<BakeDone> {
        self.completion_rx.try_iter().collect()
    }
}

impl Drop for ShapeBakePool {
    /// Replacing `request_tx` disconnects every worker's blocking `recv()`,
    /// then `join` so no detached thread outlives the pool.
    fn drop(&mut self) {
        self.request_tx = mpsc::channel().0;
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
pub(super) use inline::InlineBakePool;

#[cfg(test)]
mod inline {
    use std::collections::VecDeque;

    use super::*;

    /// A pool with no threads: a job runs on the calling thread, and only
    /// when a test asks for it. The gate applies exactly as it does to a
    /// worker, so a skip is reachable here too.
    pub(in crate::render) struct InlineBakePool {
        gate: Mutex<BakeGate>,
        queued: Mutex<VecDeque<BakeJob>>,
        done: Mutex<Vec<BakeDone>>,
    }

    impl InlineBakePool {
        pub fn new() -> Arc<Self> {
            Arc::new(InlineBakePool {
                gate: Mutex::new(BakeGate::default()),
                queued: Mutex::new(VecDeque::new()),
                done: Mutex::new(Vec::new()),
            })
        }

        /// Jobs waiting to be run.
        pub fn queued(&self) -> usize {
            self.queued.lock().unwrap().len()
        }

        /// Runs the job queued longest, if any. Returns whether one ran.
        pub fn complete_next(&self) -> bool {
            let next = self.queued.lock().unwrap().pop_front();
            let Some(job) = next else {
                return false;
            };
            self.done.lock().unwrap().push(run_job(job, &self.gate));
            true
        }

        /// Runs everything queued right now.
        pub fn complete_all(&self) {
            while self.complete_next() {}
        }
    }

    impl ShapeBakeSource for Arc<InlineBakePool> {
        fn request(&self, mut job: BakeJob) {
            job.generation = self.gate.lock().unwrap().generation;
            self.queued.lock().unwrap().push_back(job);
        }

        fn set_wanted(&self, wanted: HashSet<ShapeKey>) {
            self.gate.lock().unwrap().wanted = wanted;
        }

        fn cancel_all(&self) {
            self.gate.lock().unwrap().generation += 1;
        }

        fn generation(&self) -> u64 {
            self.gate.lock().unwrap().generation
        }

        fn drain_completed(&self) -> Vec<BakeDone> {
            std::mem::take(&mut *self.done.lock().unwrap())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::shape_bake::BAKE_TEXELS_ACROSS;
    use super::*;
    use crate::render::shape_test_shapes::square_at;

    fn job(geometry: ShapeGeometry, texels_across: u32) -> BakeJob {
        BakeJob {
            key: ShapeKey::from(&geometry),
            geometry,
            reference: DVec2::ZERO,
            texels_across,
            generation: 0,
        }
    }

    #[test]
    fn the_thread_count_reserves_cores_and_stays_under_the_cap() {
        let count = bake_thread_count();
        assert!(count >= 1, "a pool always has a worker");
        assert!(count <= BAKE_THREADS_MAX);
        let cores = thread::available_parallelism().map_or(1, |c| c.get());
        assert!(
            count <= cores.saturating_sub(BAKE_THREADS_RESERVED).max(1),
            "the reserved cores are left alone"
        );
    }

    #[test]
    fn a_wanted_job_bakes_and_an_unwanted_one_is_skipped() {
        let pool = InlineBakePool::new();
        let wanted = square_at(0.0, 0.0, 1.0, 0.2);
        let dropped = square_at(5.0, 0.0, 1.0, 0.2);
        let source = Arc::clone(&pool);

        source.set_wanted(HashSet::from([ShapeKey::from(&wanted)]));
        source.request(job(wanted, BAKE_TEXELS_ACROSS));
        source.request(job(dropped, BAKE_TEXELS_ACROSS));
        assert_eq!(pool.queued(), 2);
        pool.complete_all();

        let done = source.drain_completed();
        assert_eq!(done.len(), 2);
        assert!(matches!(done[0].products, BakeProducts::Built { .. }));
        assert!(matches!(done[1].products, BakeProducts::Skipped));
        assert!(source.drain_completed().is_empty(), "drained once");
    }

    #[test]
    fn cancel_all_retires_a_job_queued_before_it() {
        let pool = InlineBakePool::new();
        let shape = square_at(0.0, 0.0, 1.0, 0.2);
        let source = Arc::clone(&pool);

        source.set_wanted(HashSet::from([ShapeKey::from(&shape)]));
        source.request(job(shape, BAKE_TEXELS_ACROSS));
        let stale = source.generation();
        source.cancel_all();
        assert_ne!(source.generation(), stale);

        pool.complete_all();
        let done = source.drain_completed();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].generation, stale, "the result carries its own");
        assert!(matches!(done[0].products, BakeProducts::Skipped));
    }
}
