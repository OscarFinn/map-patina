//! Generic off-render-thread job pool: a fixed set of worker threads pull
//! requested `TileId`s off a shared queue, run a caller-supplied job per tile,
//! and deliver the result back for later draining. Owns only the threading —
//! no opinion on what the job does (disk read, network fetch, decode,
//! tessellate, ...), so the same pool backs every `TileSource` built on it.

use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use super::id::TileId;
use super::mesh::TileMesh;

/// Runs `job` for every requested tile on a fixed pool of `thread_count`
/// worker threads, message-passing throughout: a tile id in, an
/// `Option<TileMesh>` out, never a shared reference to either side's data.
pub(crate) struct WorkerPool {
    request_tx: Sender<TileId>,
    completion_rx: Receiver<(TileId, Option<TileMesh>)>,
    workers: Vec<JoinHandle<()>>,
}

impl WorkerPool {
    /// Spawns `thread_count` workers, each running `job` for whatever tile
    /// ids arrive via `request` until the pool is dropped.
    pub fn new<F>(thread_count: usize, job: F) -> Self
    where
        F: Fn(TileId) -> Option<TileMesh> + Send + Sync + 'static,
    {
        let (request_tx, request_rx) = mpsc::channel::<TileId>();
        let request_rx = Arc::new(Mutex::new(request_rx));
        let (completion_tx, completion_rx) = mpsc::channel();
        let job = Arc::new(job);

        let workers = (0..thread_count)
            .map(|_| {
                let request_rx = Arc::clone(&request_rx);
                let completion_tx = completion_tx.clone();
                let job = Arc::clone(&job);
                thread::spawn(move || {
                    loop {
                        // Lock only long enough to pull one id; the actual job
                        // runs unlocked so workers don't serialise on it.
                        let next = request_rx.lock().unwrap().recv();
                        let Ok(id) = next else {
                            break; // every request_tx (the pool's) dropped: shut down.
                        };
                        let mesh = job(id);
                        if completion_tx.send((id, mesh)).is_err() {
                            break; // completion_rx (the pool's) dropped: nothing to deliver to.
                        }
                    }
                })
            })
            .collect();

        WorkerPool {
            request_tx,
            completion_rx,
            workers,
        }
    }

    /// Hands `tile` to whichever worker picks it up next. Fire-and-forget: the
    /// result surfaces later via `drain_completed`, never blocking the caller.
    pub fn request(&self, tile: TileId) {
        // Only fails once every worker has already exited, which only happens
        // during/after `drop` — nothing left to hand `tile` to either way.
        let _ = self.request_tx.send(tile);
    }

    /// Every completion delivered since the last call, in delivery order.
    /// Never blocks: an empty result means nothing has finished yet.
    pub fn drain_completed(&self) -> Vec<(TileId, Option<TileMesh>)> {
        self.completion_rx.try_iter().collect()
    }
}

impl Drop for WorkerPool {
    /// Clean, deterministic shutdown: replacing `request_tx` drops the real
    /// sender, which is every worker's only way to unblock from `recv()` (it
    /// otherwise blocks indefinitely waiting for the next request). Once every
    /// worker has observed the disconnect and exited, `join` them so no
    /// detached thread outlives the pool.
    fn drop(&mut self) {
        self.request_tx = mpsc::channel().0;
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}
