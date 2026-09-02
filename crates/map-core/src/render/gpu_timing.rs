//! GPU-clock pass timings: timestamps at each render pass's boundaries,
//! resolved into a small ring of readback buffers, read without ever
//! blocking a frame. The GPU's own view of the work — what the CPU stage
//! timings cannot see.
//!
//! Results always arrive `frame_lag` frames after the frame they measure:
//! a timestamp is only readable once its submission finishes, and the
//! resolve must ride the NEXT frame's command buffer (measured on Metal:
//! a same-buffer resolve reads pass-begin values but zeros at pass-end).
//! Readings are validated; a missing sample drops the frame's reading
//! rather than reporting zero. A pass with no draws writes no end
//! timestamp, so empty content legitimately produces no readings.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use wgpu::{Buffer, BufferUsages, CommandEncoder, Device, QuerySet, Queue};

/// Ring slots. A slot spans three frames of the claim→resolve→map cycle;
/// the fourth is headroom for late surface-route callbacks. A busy slot
/// just skips that frame's measurement.
const RING: usize = 4;

/// Query slots each frame reserves in the shared query set.
const QUERIES_PER_FRAME: u32 = 7;

/// Bytes one frame's queries resolve to (`wgpu::QUERY_SIZE` per query).
const BYTES_PER_FRAME: u64 = QUERIES_PER_FRAME as u64 * wgpu::QUERY_SIZE as u64;

// Query indices within one frame's block.
const Q_STRENGTH_HULL_BEGIN: u32 = 0;
const Q_STRENGTH_HULL_END: u32 = 1;
const Q_BASEMAP_BEGIN: u32 = 2;
const Q_BASEMAP_END: u32 = 3;
const Q_SHAPE_BEGIN: u32 = 4;
const Q_SHAPE_END: u32 = 5;
/// Split point between the strength draw and the hull draw of their shared
/// pass — written only where inside-pass timestamps are supported. Last in
/// the block so the resolved range stays contiguous from the base with or
/// without it.
const Q_STRENGTH_HULL_MID: u32 = 6;

// `map_async` outcome, published by the callback and read by `collect`.
const MAP_WAITING: u8 = 0;
const MAP_READY: u8 = 1;
const MAP_FAILED: u8 = 2;

/// What the adapter can measure, sampled once at device creation and
/// reported by the caller's perf sink (`map-ffi`'s `metric=gpu_ts_support`)
/// so every run records what its numbers could possibly contain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuTimestampSupport {
    /// Adapter backend name (`wgpu::Backend::to_str`) — a plain string so
    /// callers can log it without depending on wgpu.
    pub backend: &'static str,
    /// `Features::TIMESTAMP_QUERY`: timestamps at render-pass boundaries.
    /// Without it nothing here runs at all.
    pub timestamps: bool,
    /// `Features::TIMESTAMP_QUERY_INSIDE_PASSES`: a timestamp between two
    /// draws of one pass, i.e. the strength/hull split inside their shared
    /// pass. Generally absent on tile-based mobile GPUs, which can only
    /// sample at stage boundaries.
    pub inside_passes: bool,
}

impl GpuTimestampSupport {
    /// Reads the two timestamp features out of what an adapter offers.
    /// `inside_passes` implies `timestamps`: the inside-pass feature is
    /// useless without pass-boundary queries to bracket it, and wgpu
    /// requires both to be requested together.
    pub(super) fn detect(backend: &'static str, available: wgpu::Features) -> Self {
        let timestamps = available.contains(wgpu::Features::TIMESTAMP_QUERY);
        Self {
            backend,
            timestamps,
            inside_passes: timestamps
                && available.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES),
        }
    }

    /// The instrumentation features to add to a device request — only ever
    /// ones the adapter already advertises, so asking for them can never
    /// make device creation fail.
    pub(super) fn required_features(&self) -> wgpu::Features {
        let mut features = wgpu::Features::empty();
        if self.timestamps {
            features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        if self.inside_passes {
            features |= wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
        }
        features
    }
}

/// One frame's GPU-measured pass durations, in microseconds on the GPU's own
/// clock. Reported by the caller's perf sink (`map-ffi`'s
/// `metric=gpu_pass_stages`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuPassTimings {
    /// Frames between the frame these numbers describe and the frame
    /// reporting them: 1 on the offscreen route (which waits for the
    /// submission carrying the previous frame's resolve), more on the
    /// surface route, which waits for nothing.
    pub frame_lag: u32,
    /// The strength field + hull fill pass, begin to end — one wgpu pass
    /// over disjoint channels of one target (see the `render` module doc).
    pub strength_hull_us: u64,
    /// The basemap ("Tile Pass"), begin to end.
    pub basemap_us: u64,
    /// The shape pass, begin to end. `None` on a frame where it drew
    /// nothing: an empty pass writes no end timestamp on some GPUs, and a
    /// zero there would read as a real, very fast pass.
    pub shape_us: Option<u64>,
    /// Outermost begin to outermost end: the whole span the frame's passes
    /// occupy on the GPU. Not the sum of the two above and not necessarily
    /// larger than either — a tile-based GPU overlaps consecutive passes, so
    /// the parts can add up to more than the whole.
    pub frame_total_us: u64,
    /// The strength draw alone, `None` without inside-pass support.
    pub strength_us: Option<u64>,
    /// The hull-fill draw alone, `None` without inside-pass support.
    pub hull_us: Option<u64>,
}

/// The query indices one frame writes, handed back by `begin_frame` and
/// carried through pass encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FrameQueries {
    /// First query index of the frame's block in the shared query set.
    base: u32,
    /// Whether the mid-pass split query is written this frame.
    mid: bool,
}

impl FrameQueries {
    pub(super) fn strength_hull_begin(&self) -> u32 {
        self.base + Q_STRENGTH_HULL_BEGIN
    }

    pub(super) fn strength_hull_end(&self) -> u32 {
        self.base + Q_STRENGTH_HULL_END
    }

    pub(super) fn basemap_begin(&self) -> u32 {
        self.base + Q_BASEMAP_BEGIN
    }

    pub(super) fn basemap_end(&self) -> u32 {
        self.base + Q_BASEMAP_END
    }

    pub(super) fn shape_begin(&self) -> u32 {
        self.base + Q_SHAPE_BEGIN
    }

    pub(super) fn shape_end(&self) -> u32 {
        self.base + Q_SHAPE_END
    }

    /// Index for the strength/hull split timestamp, `None` where the
    /// adapter can't write one inside a pass.
    pub(super) fn strength_hull_mid(&self) -> Option<u32> {
        self.mid.then_some(self.base + Q_STRENGTH_HULL_MID)
    }
}

/// One in-flight frame's buffers plus what is known about them.
struct Slot {
    /// `resolve_query_set` destination (GPU-private: `QUERY_RESOLVE`
    /// buffers can't be mapped, hence the copy into `readback`).
    resolve: Buffer,
    readback: Buffer,
    state: SlotState,
    /// Frame index (`GpuTiming::frames` at claim time) this slot measures.
    frame: u64,
    /// Written by the `map_async` callback, read by `collect`.
    map_status: Arc<AtomicU8>,
}

/// A slot's place in the claim -> sample -> resolve -> map -> read cycle.
/// Each transition happens one frame after the last (see the module doc on
/// why the resolve can't ride along with the sampling command buffer).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SlotState {
    /// Free to claim.
    Idle,
    /// Claimed by a frame whose commands aren't submitted yet.
    Encoding,
    /// Timestamps submitted; the resolve belongs in a later command buffer.
    Sampled,
    /// Resolve encoded into the frame currently being submitted.
    Resolving,
    /// `map_async` issued, waiting for the GPU.
    Pending,
}

/// The timestamp query set plus its readback ring — built on the first
/// enable and kept for the engine's life, so toggling instrumentation back
/// on never re-allocates.
pub(super) struct GpuTiming {
    query_set: QuerySet,
    slots: Vec<Slot>,
    /// Frames encoded since construction; also picks the ring slot.
    frames: u64,
    /// Slot claimed by the frame currently being encoded.
    encoding: Option<usize>,
    /// Nanoseconds per timestamp tick (`Queue::get_timestamp_period`).
    period_ns: f32,
    inside_passes: bool,
    /// Whether the incomplete-reading warning has been logged. Once per
    /// engine: the condition repeats every frame (an empty pass never
    /// samples its end), and the point is to explain missing lines, not to
    /// count them.
    warned_incomplete: bool,
}

impl GpuTiming {
    /// Allocates the query set and the ring. Only ever called on a device
    /// created with `Features::TIMESTAMP_QUERY`.
    pub(super) fn new(device: &Device, queue: &Queue, inside_passes: bool) -> Self {
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("Pass Timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: QUERIES_PER_FRAME * RING as u32,
        });
        let slots = (0..RING)
            .map(|i| Slot {
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("Pass Timestamp Resolve {i}")),
                    size: BYTES_PER_FRAME,
                    usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                readback: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("Pass Timestamp Readback {i}")),
                    size: BYTES_PER_FRAME,
                    usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                state: SlotState::Idle,
                frame: 0,
                map_status: Arc::new(AtomicU8::new(MAP_WAITING)),
            })
            .collect();

        Self {
            query_set,
            slots,
            frames: 0,
            encoding: None,
            period_ns: queue.get_timestamp_period(),
            inside_passes,
            warned_incomplete: false,
        }
    }

    pub(super) fn query_set(&self) -> &QuerySet {
        &self.query_set
    }

    /// Claims this frame's ring slot, or returns `None` when that slot's
    /// previous result hasn't come back yet — the frame then encodes
    /// exactly as it would with instrumentation off. The frame counter
    /// advances either way, so `frame_lag` stays a true frame count.
    pub(super) fn begin_frame(&mut self) -> Option<FrameQueries> {
        let slot = (self.frames % RING as u64) as usize;
        let frame = self.frames;
        self.frames += 1;

        if self.slots[slot].state != SlotState::Idle {
            return None;
        }
        self.slots[slot].state = SlotState::Encoding;
        self.slots[slot].frame = frame;
        self.encoding = Some(slot);

        Some(FrameQueries {
            base: slot as u32 * QUERIES_PER_FRAME,
            mid: self.inside_passes,
        })
    }

    /// Encodes the copy of every already-submitted frame's queries into its
    /// slot's readback buffer. Called at the top of a frame's encoding, so
    /// the resolve lands in a command buffer strictly after the one that
    /// sampled — the module doc explains why the sampling buffer can't do
    /// its own resolve.
    pub(super) fn resolve_sampled(&mut self, encoder: &mut CommandEncoder) {
        let count = self.query_count();
        let bytes = count as u64 * wgpu::QUERY_SIZE as u64;
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if slot.state != SlotState::Sampled {
                continue;
            }
            let base = index as u32 * QUERIES_PER_FRAME;
            encoder.resolve_query_set(&self.query_set, base..base + count, &slot.resolve, 0);
            encoder.copy_buffer_to_buffer(&slot.resolve, 0, &slot.readback, 0, bytes);
            slot.state = SlotState::Resolving;
        }
    }

    /// Whether any slot's queries still need resolving — lets the caller
    /// skip `resolve_sampled` entirely on a frame with nothing to copy.
    pub(super) fn has_sampled(&self) -> bool {
        self.slots.iter().any(|s| s.state == SlotState::Sampled)
    }

    /// Advances everything the submission just made possible: the frame
    /// that sampled becomes resolvable, and every slot whose resolve rode
    /// along starts its `map_async`. Call after `Queue::submit`; the map
    /// completes on the GPU's own schedule and never blocks the caller.
    pub(super) fn start_readback(&mut self) {
        if let Some(index) = self.encoding.take() {
            self.slots[index].state = SlotState::Sampled;
        }
        for slot in &mut self.slots {
            if slot.state != SlotState::Resolving {
                continue;
            }
            slot.state = SlotState::Pending;
            slot.map_status.store(MAP_WAITING, Ordering::Release);
            let status = Arc::clone(&slot.map_status);
            slot.readback
                .map_async(wgpu::MapMode::Read, .., move |res| {
                    let value = if res.is_ok() { MAP_READY } else { MAP_FAILED };
                    status.store(value, Ordering::Release);
                });
        }
    }

    /// Whether any slot is waiting on the GPU — the caller polls the device
    /// (non-blocking) only when there is something to poll for.
    pub(super) fn has_pending(&self) -> bool {
        self.slots.iter().any(|s| s.state == SlotState::Pending)
    }

    /// Queries a frame writes, and so the length of the resolved range.
    fn query_count(&self) -> u32 {
        if self.inside_passes {
            QUERIES_PER_FRAME
        } else {
            QUERIES_PER_FRAME - 1
        }
    }

    /// Reads back every slot the GPU has finished, freeing them, and
    /// returns the newest one's timings (`None` when nothing came back).
    /// More than one slot can land on the same frame after a stall; only
    /// the newest is reported, since older ones describe frames already
    /// superseded.
    pub(super) fn collect(&mut self) -> Option<GpuPassTimings> {
        let current = self.frames.saturating_sub(1);
        let mut newest: Option<(u64, GpuPassTimings)> = None;

        for slot in &mut self.slots {
            if slot.state != SlotState::Pending {
                continue;
            }
            match slot.map_status.load(Ordering::Acquire) {
                MAP_READY => {
                    let ticks = read_ticks(&slot.readback);
                    slot.readback.unmap();
                    slot.state = SlotState::Idle;
                    let Some(ticks) = ticks else {
                        log::warn!("gpu_timing: mapped timestamp range unreadable");
                        continue;
                    };
                    let timings = timings_from_ticks(
                        &ticks,
                        self.inside_passes,
                        self.period_ns,
                        frame_lag(current, slot.frame),
                    );
                    // An incomplete reading is dropped, not reported: a
                    // missing sample would otherwise show up as a
                    // convincing zero-microsecond pass.
                    let Some(timings) = timings else {
                        if !self.warned_incomplete {
                            self.warned_incomplete = true;
                            log::warn!(
                                "gpu_timing: dropping frames with incomplete GPU timestamps \
                                 (expected while a render pass has nothing to draw)"
                            );
                        }
                        continue;
                    };
                    if newest.is_none_or(|(frame, _)| slot.frame >= frame) {
                        newest = Some((slot.frame, timings));
                    }
                }
                MAP_FAILED => {
                    // Nothing to unmap: the buffer was never mapped. The
                    // slot is simply returned to the ring, one measurement
                    // lost.
                    log::warn!("gpu_timing: timestamp readback map failed");
                    slot.state = SlotState::Idle;
                }
                _ => {}
            }
        }

        newest.map(|(_, timings)| timings)
    }
}

/// Reads a mapped readback buffer's query results, `None` if the range
/// can't be viewed (the caller unmaps either way). Byte-wise rather than a
/// slice cast: the mapped range carries no alignment guarantee a `u64`
/// slice could rely on.
fn read_ticks(readback: &Buffer) -> Option<[u64; QUERIES_PER_FRAME as usize]> {
    let view = readback.slice(..).get_mapped_range().ok()?;
    let mut ticks = [0u64; QUERIES_PER_FRAME as usize];
    for (i, tick) in ticks.iter_mut().enumerate() {
        let start = i * wgpu::QUERY_SIZE as usize;
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(&view[start..start + 8]);
        *tick = u64::from_ne_bytes(bytes);
    }
    Some(ticks)
}

/// How many frames back the frame a slot measured is, from the frame
/// reporting it.
fn frame_lag(current_frame: u64, slot_frame: u64) -> u32 {
    current_frame
        .saturating_sub(slot_frame)
        .min(u32::MAX as u64) as u32
}

/// Ticks -> microseconds at the queue's timestamp period (nanoseconds per
/// tick; 1.0 on Apple silicon, a driver-reported value elsewhere).
fn ticks_to_us(ticks: u64, period_ns: f32) -> u64 {
    (ticks as f64 * period_ns as f64 / 1000.0).round() as u64
}

/// Turns one frame's raw tick readings into durations, or `None` if the
/// reading isn't trustworthy: a zero means the GPU never wrote that sample
/// (Metal leaves unsampled counters at zero) and a pair running backwards
/// means the two ticks aren't comparable. Both would otherwise pass for a
/// real, very fast frame, which is exactly the wrong answer to the question
/// these numbers exist to settle.
fn timings_from_ticks(
    ticks: &[u64; QUERIES_PER_FRAME as usize],
    inside_passes: bool,
    period_ns: f32,
    frame_lag: u32,
) -> Option<GpuPassTimings> {
    let begin = ticks[Q_STRENGTH_HULL_BEGIN as usize];
    let strength_hull_end = ticks[Q_STRENGTH_HULL_END as usize];
    let basemap_begin = ticks[Q_BASEMAP_BEGIN as usize];
    let basemap_end = ticks[Q_BASEMAP_END as usize];
    let shape_begin = ticks[Q_SHAPE_BEGIN as usize];
    let shape_end = ticks[Q_SHAPE_END as usize];
    let mid = ticks[Q_STRENGTH_HULL_MID as usize];

    // Only each pass's own pair has to run forwards. The two passes do NOT:
    // measured on Apple silicon, the basemap pass's begin (start of its
    // vertex stage) regularly precedes the strength pass's end (end of its
    // fragment stage) — a tile-based GPU overlaps consecutive passes in its
    // pipeline. So the frame's span is the outermost begin to the outermost
    // end, and the two pass durations can sum to more than it.
    if [begin, strength_hull_end, basemap_begin, basemap_end].contains(&0)
        || strength_hull_end < begin
        || basemap_end < basemap_begin
    {
        return None;
    }
    if inside_passes && (mid == 0 || mid < begin || mid > strength_hull_end) {
        return None;
    }

    // The shape pass stands on its own: a frame with no shapes, no location
    // and no debug outlines draws nothing there, which is not a reason to
    // drop the two passes that did run.
    let shape_ran = shape_begin != 0 && shape_end >= shape_begin;
    let last_end = if shape_ran {
        strength_hull_end.max(basemap_end).max(shape_end)
    } else {
        strength_hull_end.max(basemap_end)
    };

    Some(GpuPassTimings {
        frame_lag,
        strength_hull_us: ticks_to_us(strength_hull_end - begin, period_ns),
        basemap_us: ticks_to_us(basemap_end - basemap_begin, period_ns),
        shape_us: shape_ran.then(|| ticks_to_us(shape_end - shape_begin, period_ns)),
        frame_total_us: ticks_to_us(last_end - begin.min(basemap_begin), period_ns),
        strength_us: inside_passes.then(|| ticks_to_us(mid - begin, period_ns)),
        hull_us: inside_passes.then(|| ticks_to_us(strength_hull_end - mid, period_ns)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_reads_both_features_off_an_adapter_that_has_them() {
        let support = GpuTimestampSupport::detect(
            "vulkan",
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES,
        );
        assert!(support.timestamps);
        assert!(support.inside_passes);
    }

    #[test]
    fn detect_reports_stage_boundary_only_adapters_as_no_inside_passes() {
        let support = GpuTimestampSupport::detect("metal", wgpu::Features::TIMESTAMP_QUERY);
        assert!(support.timestamps);
        assert!(!support.inside_passes);
    }

    #[test]
    fn inside_passes_alone_is_not_usable_without_pass_boundary_queries() {
        let support =
            GpuTimestampSupport::detect("gl", wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES);
        assert!(!support.timestamps);
        assert!(
            !support.inside_passes,
            "the split needs the surrounding pass timestamps to bracket it"
        );
    }

    #[test]
    fn an_adapter_with_no_timestamps_asks_for_no_features() {
        let support = GpuTimestampSupport::detect("gl", wgpu::Features::empty());
        assert_eq!(support.required_features(), wgpu::Features::empty());
    }

    #[test]
    fn requested_features_never_exceed_what_the_adapter_offers() {
        for available in [
            wgpu::Features::empty(),
            wgpu::Features::TIMESTAMP_QUERY,
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES,
            wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES,
        ] {
            let requested = GpuTimestampSupport::detect("test", available).required_features();
            assert!(
                available.contains(requested),
                "requested {requested:?} beyond available {available:?}"
            );
        }
    }

    /// Mirrors `begin_frame`'s slot choice and block base without a device.
    fn block(frame: u64) -> (usize, u32) {
        let slot = (frame % RING as u64) as usize;
        (slot, slot as u32 * QUERIES_PER_FRAME)
    }

    #[test]
    fn ring_slots_cycle_and_each_owns_a_distinct_query_block() {
        let blocks: Vec<(usize, u32)> = (0..RING as u64 * 2).map(block).collect();
        let first_cycle = &blocks[..RING];
        assert_eq!(first_cycle, &blocks[RING..], "the ring repeats");

        let mut bases: Vec<u32> = first_cycle.iter().map(|&(_, base)| base).collect();
        bases.sort_unstable();
        bases.dedup();
        assert_eq!(bases.len(), RING, "every slot has its own query block");
        assert!(
            bases
                .last()
                .is_some_and(|&b| b + QUERIES_PER_FRAME <= QUERIES_PER_FRAME * RING as u32),
            "the last block fits inside the query set"
        );
    }

    #[test]
    fn frame_queries_index_within_their_own_block() {
        let queries = FrameQueries {
            base: 2 * QUERIES_PER_FRAME,
            mid: true,
        };
        let indices = [
            queries.strength_hull_begin(),
            queries.strength_hull_end(),
            queries.basemap_begin(),
            queries.basemap_end(),
            queries.shape_begin(),
            queries.shape_end(),
            queries.strength_hull_mid().expect("mid is on"),
        ];
        for index in indices {
            assert!((queries.base..queries.base + QUERIES_PER_FRAME).contains(&index));
        }
        let mut unique = indices.to_vec();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), indices.len(), "no index is reused");
    }

    #[test]
    fn without_inside_passes_the_split_query_is_absent_from_the_block() {
        let queries = FrameQueries {
            base: 0,
            mid: false,
        };
        assert_eq!(queries.strength_hull_mid(), None);
        assert!(
            queries.shape_end() < QUERIES_PER_FRAME - 1,
            "every pass-boundary query still sits below the split slot, so a \
             shortened resolve range covers every written query"
        );
    }

    /// The block's shape is what the resolve range and every stored reading
    /// depend on: three passes bracketed, plus the optional split, last.
    #[test]
    fn the_frames_query_block_holds_three_passes_and_the_split() {
        assert_eq!(QUERIES_PER_FRAME, 7);
        let queries = FrameQueries { base: 0, mid: true };
        assert_eq!(
            [
                queries.strength_hull_begin(),
                queries.strength_hull_end(),
                queries.basemap_begin(),
                queries.basemap_end(),
                queries.shape_begin(),
                queries.shape_end(),
                queries.strength_hull_mid().expect("mid is on"),
            ],
            [0, 1, 2, 3, 4, 5, 6]
        );
    }

    #[test]
    fn the_shape_pass_is_reported_when_it_ran_and_dropped_when_it_drew_nothing() {
        let mut ticks = complete_ticks();
        assert_eq!(
            timings_from_ticks(&ticks, false, 1.0, 0)
                .expect("the other passes still read")
                .shape_us,
            None,
            "an empty shape pass leaves its own pair unwritten"
        );

        ticks[Q_SHAPE_BEGIN as usize] = 4_300;
        ticks[Q_SHAPE_END as usize] = 5_300_000;
        let timings = timings_from_ticks(&ticks, false, 1.0, 0).expect("a complete reading");
        assert_eq!(timings.shape_us, Some(5_296));
        assert_eq!(
            timings.frame_total_us,
            (5_300_000 - 1_000) / 1_000,
            "the frame's span reaches the shape pass's own end"
        );
    }

    #[test]
    fn frame_lag_counts_frames_between_measurement_and_report() {
        assert_eq!(frame_lag(7, 7), 0, "read back in its own frame");
        assert_eq!(frame_lag(9, 7), 2);
        assert_eq!(frame_lag(3, 9), 0, "never negative");
    }

    #[test]
    fn ticks_convert_at_the_queue_period() {
        // Apple silicon / Vulkan-in-ns: one tick is one nanosecond.
        assert_eq!(ticks_to_us(2_500, 1.0), 3, "rounds to nearest µs");
        assert_eq!(ticks_to_us(8_333_000, 1.0), 8_333);
        // A driver reporting 41.66ns per tick.
        assert_eq!(ticks_to_us(24_000, 41.66), 1_000);
        assert_eq!(ticks_to_us(0, 1.0), 0);
    }

    #[test]
    fn pass_durations_come_out_of_the_boundary_ticks() {
        let mut ticks = [0u64; QUERIES_PER_FRAME as usize];
        ticks[Q_STRENGTH_HULL_BEGIN as usize] = 1_000_000;
        ticks[Q_STRENGTH_HULL_MID as usize] = 1_400_000;
        ticks[Q_STRENGTH_HULL_END as usize] = 1_600_000;
        ticks[Q_BASEMAP_BEGIN as usize] = 1_700_000;
        ticks[Q_BASEMAP_END as usize] = 4_200_000;

        let timings = timings_from_ticks(&ticks, true, 1.0, 2).expect("a complete reading");
        assert_eq!(timings.frame_lag, 2);
        assert_eq!(timings.strength_hull_us, 600);
        assert_eq!(timings.basemap_us, 2_500);
        assert_eq!(timings.frame_total_us, 3_200);
        assert_eq!(timings.strength_us, Some(400));
        assert_eq!(timings.hull_us, Some(200));
    }

    #[test]
    fn without_inside_passes_only_the_combined_pass_is_reported() {
        let mut ticks = [0u64; QUERIES_PER_FRAME as usize];
        ticks[Q_STRENGTH_HULL_BEGIN as usize] = 100;
        ticks[Q_STRENGTH_HULL_END as usize] = 700;
        ticks[Q_BASEMAP_BEGIN as usize] = 800;
        ticks[Q_BASEMAP_END as usize] = 1_100;

        let timings = timings_from_ticks(&ticks, false, 1.0, 1).expect("a complete reading");
        assert_eq!(timings.strength_us, None);
        assert_eq!(timings.hull_us, None);
        assert_eq!(timings.strength_hull_us, 1, "600ns rounds to 1µs");
    }

    /// The four boundary ticks of a good frame, for the rejection tests to
    /// spoil one at a time.
    fn complete_ticks() -> [u64; QUERIES_PER_FRAME as usize] {
        let mut ticks = [0u64; QUERIES_PER_FRAME as usize];
        ticks[Q_STRENGTH_HULL_BEGIN as usize] = 1_000;
        ticks[Q_STRENGTH_HULL_MID as usize] = 1_400;
        ticks[Q_STRENGTH_HULL_END as usize] = 1_600;
        ticks[Q_BASEMAP_BEGIN as usize] = 1_700;
        ticks[Q_BASEMAP_END as usize] = 4_200;
        ticks
    }

    #[test]
    fn an_unwritten_sample_is_rejected_rather_than_reported_as_a_fast_pass() {
        for index in [
            Q_STRENGTH_HULL_BEGIN,
            Q_STRENGTH_HULL_END,
            Q_BASEMAP_BEGIN,
            Q_BASEMAP_END,
        ] {
            let mut ticks = complete_ticks();
            ticks[index as usize] = 0;
            assert_eq!(
                timings_from_ticks(&ticks, false, 1.0, 0),
                None,
                "query {index} unwritten must not produce a reading"
            );
        }
    }

    #[test]
    fn a_pair_running_backwards_is_rejected() {
        let mut ticks = complete_ticks();
        ticks[Q_STRENGTH_HULL_END as usize] = ticks[Q_STRENGTH_HULL_BEGIN as usize] - 1;
        assert_eq!(timings_from_ticks(&ticks, false, 1.0, 0), None);
    }

    /// A tile-based GPU starts the second pass before the first has finished
    /// — a real reading, not a broken one, and the frame span has to be the
    /// outermost pair rather than second-end minus first-begin.
    #[test]
    fn overlapping_passes_are_measured_not_rejected() {
        let mut ticks = complete_ticks();
        ticks[Q_STRENGTH_HULL_BEGIN as usize] = 1_000_000;
        ticks[Q_STRENGTH_HULL_MID as usize] = 1_500_000;
        ticks[Q_STRENGTH_HULL_END as usize] = 2_000_000;
        ticks[Q_BASEMAP_BEGIN as usize] = 1_400_000;
        ticks[Q_BASEMAP_END as usize] = 1_900_000;

        let timings = timings_from_ticks(&ticks, false, 1.0, 1).expect("a complete reading");
        assert_eq!(timings.strength_hull_us, 1_000);
        assert_eq!(timings.basemap_us, 500);
        assert_eq!(
            timings.frame_total_us, 1_000,
            "outermost begin to outermost end, not the later pass's end"
        );
    }

    #[test]
    fn a_missing_split_sample_rejects_the_frame_only_where_it_was_asked_for() {
        let mut ticks = complete_ticks();
        ticks[Q_STRENGTH_HULL_MID as usize] = 0;
        assert_eq!(
            timings_from_ticks(&ticks, true, 1.0, 0),
            None,
            "the split was requested, so a missing one invalidates the frame"
        );
        assert!(
            timings_from_ticks(&ticks, false, 1.0, 0).is_some(),
            "without inside-pass support that query is never written and never read"
        );
    }

    #[test]
    fn a_split_outside_its_own_pass_is_rejected() {
        let mut ticks = complete_ticks();
        ticks[Q_STRENGTH_HULL_MID as usize] = ticks[Q_BASEMAP_END as usize];
        assert_eq!(timings_from_ticks(&ticks, true, 1.0, 0), None);
    }
}
