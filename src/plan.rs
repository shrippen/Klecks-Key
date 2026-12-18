//! What the render loop does in which order, and how big a Hann window the card allows. No torch.
//!
//! A clip of N frames is cut into Hann windows (`window` frames, one every `stride`). The loop takes the frames in
//! cycles. In each cycle every model group runs once over what the cycle holds, so one group at a time may sit on
//! the card:
//!
//! ```text
//! cycle k:  take in frames ─► foundations (RVM, C-RADIO, MoGe) ─► stage 1 on each window that is whole
//!           ─► stage 2 on the frames no later window touches ─► results out
//! ```
//!
//! A window that reaches past the cycle waits for the next one, with the views and features of its frames.

// keeper.rs and render.rs use all but `LOOP_VERSION` next; until then only the tests call them.
#![allow(dead_code)]

/// The model's shape is a multiple of this, the picture padded.
const QUANTUM: usize = 128;
/// RVM runs over at most this many frames at a time.
const RVM_STEP: usize = 8;
const FOUNDATION_STEP: usize = 4;
/// Raise it when a change of the loop changes the pixels: a keying of an older loop is not resumed.
pub const LOOP_VERSION: u32 = 2;
/// About; the cycle is the next multiple of what Hann windows and RVM steps need.
const CYCLE_FRAMES: usize = 96;
/// Frames the model sees together.
const MIN_WINDOW: usize = 2;
const MAX_WINDOW: usize = 80;
/// The groups together, beside what the largest of them needs to work.
const MODEL_GB: f64 = 5.5;
const GIB: f64 = (1u64 << 30) as f64;
const BF16_BYTES: f64 = 2.0;
const CHANNELS: f64 = 3.0;
const MEGA: f64 = 1e6;

/// Peak GPU memory in GiB of one model group over a window of `frames`, by megapixels of the padded picture: the
/// measured table of CorridorKey's `runtime.py` for its low-VRAM mode (a group at a time), which this loop runs.
const FRAMES: [f64; 7] = [1.0, 2.0, 4.0, 8.0, 24.0, 48.0, 80.0];
const PEAK_GB: [(f64, [f64; 7]); 4] = [
    (0.98, [2.71, 2.78, 2.94, 3.25, 4.54, 6.57, 9.50]),
    (2.21, [2.80, 2.97, 3.35, 4.12, 7.69, 13.20, 20.56]),
    (3.93, [2.92, 3.23, 3.85, 5.09, 10.09, 17.57, 27.75]),
    (8.36, [3.25, 3.92, 5.28, 8.38, 20.78, 39.66, 64.65]),
];
const MARGIN_SCALE: f64 = 1.1;
const MARGIN_GB: f64 = 0.3;
/// What CUDA and torch hold beside the tensors, measured on a 3090.
const CONTEXT_GB: f64 = 0.6;

/// Hann window `index` over frames `first` to `end` (end excluded); after it, frames below `final_` are done.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window {
    pub index: usize,
    pub first: usize,
    pub end: usize,
    pub final_: usize,
}

/// Frames `first` to `end` (excluded) are taken in; then `windows` run, in order.
#[derive(Clone, Debug, PartialEq)]
pub struct Cycle {
    pub first: usize,
    pub end: usize,
    pub windows: Vec<Window>,
}

/// The model's shape: each side up to the next multiple of QUANTUM.
pub fn padded(height: usize, width: usize) -> (usize, usize) {
    let side = |size: usize| QUANTUM.max(size.div_ceil(QUANTUM) * QUANTUM);
    (side(height), side(width))
}

/// (left, right, top, bottom) that centre the picture in `padded`, as upstream's `center_pad_to_shape`.
pub fn pads(height: usize, width: usize) -> (usize, usize, usize, usize) {
    let (full_h, full_w) = padded(height, width);
    let (top, left) = ((full_h - height) / 2, (full_w - width) / 2);
    (left, full_w - width - left, top, full_h - height - top)
}

/// Each Hann window overlaps the next by half.
pub fn stride_of(window: usize) -> usize {
    1.max(window / 2)
}

/// First frame of each Hann window, as upstream's `video_io.window_starts`.
pub fn window_starts(total: usize, window: usize, stride: usize) -> Vec<usize> {
    if total <= window {
        return vec![0];
    }
    let mut starts: Vec<usize> = (0..=total - window).step_by(stride).collect();
    if starts.last() != Some(&(total - window)) {
        starts.push(total - window);
    }
    starts
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// At least CYCLE_FRAMES and `window`, rounded up to what the windows (one per `stride`) and RVM steps divide evenly.
pub fn cycle_frames(window: usize, stride: usize) -> usize {
    let unit = stride / gcd(stride, RVM_STEP) * RVM_STEP;
    CYCLE_FRAMES.max(window).div_ceil(unit) * unit
}

/// The cycles of a clip: every frame taken in once, every window run once, in order.
pub fn make_cycles(total: usize, window: usize, stride: usize, cycle: usize) -> Vec<Cycle> {
    let starts = window_starts(total, window, stride);
    let windows: Vec<Window> = starts
        .iter()
        .enumerate()
        .map(|(index, first)| Window {
            index,
            first: *first,
            end: (first + window).min(total),
            final_: starts.get(index + 1).copied().unwrap_or(total),
        })
        .collect();

    let mut cycles = Vec::new();
    let (mut first, mut waiting) = (0, 0);
    while first < total {
        let end = (first + cycle).min(total);
        let mut run = Vec::new();
        while waiting < windows.len() && windows[waiting].end <= end {
            run.push(windows[waiting]);
            waiting += 1;
        }
        cycles.push(Cycle {
            first,
            end,
            windows: run,
        });
        first = end;
    }
    cycles
}

/// Piecewise linear through `points`, extended past the ends from the last two (upstream's `_interp`).
fn lerp(x: f64, points: &[(f64, f64)]) -> f64 {
    for pair in points.windows(2) {
        let ((x0, y0), (x1, y1)) = (pair[0], pair[1]);
        if x <= x1 || pair[1] == points[points.len() - 1] {
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0);
        }
    }
    points[0].1
}

/// Estimated peak GiB of a model group over a window of `frames` frames (upstream's `estimate_peak_vram_gb`).
pub fn peak_gb(megapixels: f64, frames: usize) -> f64 {
    let frames = (frames as f64).max(FRAMES[0]);
    let by_frames: Vec<(f64, f64)> = FRAMES
        .iter()
        .enumerate()
        .map(|(i, at)| {
            let points: Vec<(f64, f64)> =
                PEAK_GB.iter().map(|(mp, peaks)| (*mp, peaks[i])).collect();
            (*at, lerp(megapixels, &points).max(PEAK_GB[0].1[i]))
        })
        .collect();
    lerp(frames, &by_frames)
}

/// What a window of `window` needs on the card: the peak with upstream's margin, plus the views a cycle holds.
///
/// The views are two per frame of the cycle (display for the foundations, model for the rest) and the model
/// views of the frames a window still waits on.
pub fn need_gb(height: usize, width: usize, frames: usize, window: usize) -> f64 {
    let (full_h, full_w) = padded(height, width);
    let peak = peak_gb((full_h * full_w) as f64 / MEGA, window.min(frames));
    let view = (full_h * full_w) as f64 * CHANNELS * BF16_BYTES / GIB;
    let held = (2 * cycle_frames(window, stride_of(window)) + window) as f64;
    peak * MARGIN_SCALE + MARGIN_GB + held * view
}

/// What a single frame needs with one model group at a time on the card.
pub fn frame_least_gb(height: usize, width: usize) -> f64 {
    let (full_h, full_w) = padded(height, width);
    peak_gb((full_h * full_w) as f64 / MEGA, 1) * MARGIN_SCALE + MARGIN_GB
}

/// What a single frame needs with the whole model on the card.
pub fn frame_need_gb(height: usize, width: usize) -> f64 {
    MODEL_GB + frame_least_gb(height, width)
}

/// The longest window that fits `free_gb`; 0: none.
pub fn largest_window(free_gb: f64, height: usize, width: usize, frames: usize) -> usize {
    (MIN_WINDOW..=MAX_WINDOW)
        .filter(|window| need_gb(height, width, frames, *window) <= free_gb)
        .max()
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (total, window, stride, cycle)
    const SHAPES: [(usize, usize, usize, usize); 8] = [
        (1, 24, 12, 96),
        (7, 8, 4, 96),
        (24, 24, 12, 96),
        (100, 24, 12, 96),
        (120, 24, 12, 48),
        (250, 80, 40, 120),
        (97, 16, 8, 96),
        (300, 48, 24, 96),
    ];

    fn near(found: f64, wanted: f64, tolerance: f64) {
        assert!(
            (found - wanted).abs() <= tolerance,
            "{found} is not {wanted}"
        );
    }

    #[test]
    fn padded_shape_and_pads_centre_the_picture() {
        assert_eq!(padded(1080, 1920), (1152, 1920));
        assert_eq!(pads(1080, 1920), (0, 0, 36, 36));
        assert_eq!(padded(12, 16), (128, 128));
        assert_eq!(pads(12, 16), (56, 56, 58, 58));
        // an odd rest goes to the far side, as upstream's centre pad
        assert_eq!(pads(1081, 1920), (0, 0, 35, 36));
    }

    #[test]
    fn window_starts_like_upstream() {
        assert_eq!(window_starts(10, 24, 12), [0]);
        assert_eq!(window_starts(24, 24, 12), [0]);
        assert_eq!(window_starts(60, 24, 12), [0, 12, 24, 36]);
        // the last window sits at the end
        assert_eq!(window_starts(50, 24, 12), [0, 12, 24, 26]);
    }

    #[test]
    fn cycle_length_fits_windows_and_rvm_steps() {
        for (window, stride, cycle) in [(24, 12, 96), (80, 40, 120), (8, 4, 96), (48, 24, 96)] {
            assert_eq!(cycle_frames(window, stride), cycle);
            assert_eq!(cycle % RVM_STEP, 0);
            assert_eq!(cycle % stride, 0);
            assert!(cycle >= window);
        }
    }

    #[test]
    fn cycles_take_every_frame_in_once() {
        for (total, window, stride, cycle) in SHAPES {
            let cycles = make_cycles(total, window, stride, cycle);

            assert_eq!(cycles[0].first, 0);
            assert_eq!(cycles[cycles.len() - 1].end, total);
            assert!(cycles.windows(2).all(|pair| pair[0].end == pair[1].first));
            assert!(cycles.iter().all(|c| c.end - c.first <= cycle));
        }
    }

    #[test]
    fn every_window_runs_once_in_order_when_it_is_whole() {
        for (total, window, stride, cycle) in SHAPES {
            let cycles = make_cycles(total, window, stride, cycle);
            let run: Vec<Window> = cycles.iter().flat_map(|c| c.windows.clone()).collect();

            let firsts: Vec<usize> = run.iter().map(|w| w.first).collect();
            assert_eq!(firsts, window_starts(total, window, stride));
            let indexes: Vec<usize> = run.iter().map(|w| w.index).collect();
            assert_eq!(indexes, (0..run.len()).collect::<Vec<_>>());
            for c in &cycles {
                // its frames are in
                assert!(c.windows.iter().all(|w| w.end <= c.end));
            }
        }
    }

    #[test]
    fn flush_limits_free_every_frame_once() {
        for (total, window, stride, cycle) in SHAPES {
            let cycles = make_cycles(total, window, stride, cycle);
            let run: Vec<Window> = cycles.iter().flat_map(|c| c.windows.clone()).collect();

            let finals: Vec<usize> = run.iter().map(|w| w.final_).collect();
            assert!(finals.windows(2).all(|pair| pair[0] <= pair[1]));
            // after the last window nothing waits
            assert_eq!(finals[finals.len() - 1], total);
            // a frame is final when the next window no longer reaches it
            for pair in run.windows(2) {
                assert_eq!(pair[0].final_, pair[1].first);
            }
            let before = std::iter::once(0).chain(finals.iter().copied());
            let frames_done: usize = before.zip(finals.iter()).map(|(a, b)| b - a).sum();
            assert_eq!(frames_done, total);
        }
    }

    #[test]
    fn last_window_may_wait_for_the_last_cycle() {
        let cycles = make_cycles(100, 24, 12, 96);

        // 0..96 holds windows up to 72; the one at 76 ends at 100
        let counts: Vec<usize> = cycles.iter().map(|c| c.windows.len()).collect();
        assert_eq!(counts, [7, 1]);
    }

    #[test]
    fn nothing_runs_before_a_window_is_whole() {
        let cycles = make_cycles(200, 80, 40, 40);

        assert!(cycles[0].windows.is_empty());
        // whole once 80 frames are in
        assert_eq!(cycles[1].windows[0].first, 0);
    }

    #[test]
    fn peak_matches_upstream_table_at_its_points() {
        near(peak_gb(0.98, 8), 3.25, 1e-9);
        near(peak_gb(2.21, 24), 7.69, 1e-9);
        near(peak_gb(8.36, 80), 64.65, 1e-9);
        assert!(peak_gb(0.98, 8) < peak_gb(0.98, 16));
        assert!(peak_gb(0.98, 16) < peak_gb(0.98, 24));
    }

    #[test]
    fn peak_grows_with_picture_and_window() {
        assert!(peak_gb(2.07, 24) > peak_gb(1.0, 24));
        assert!(peak_gb(2.07, 48) > peak_gb(2.07, 24));
    }

    #[test]
    fn largest_window_from_free_memory() {
        let sizes: Vec<usize> = [1.0, 4.0, 8.0, 12.0, 16.0, 24.0, 40.0, 80.0]
            .iter()
            .map(|free| largest_window(*free, 1080, 1920, 600))
            .collect();

        assert!(sizes.windows(2).all(|pair| pair[0] <= pair[1]));
        // nothing fits
        assert_eq!(sizes[0], 0);
        assert_eq!(sizes[sizes.len() - 1], MAX_WINDOW);
    }

    #[test]
    fn largest_window_leaves_the_margin() {
        let window = largest_window(20.0, 1080, 1920, 600);

        assert_eq!(window, 53);
        assert!(need_gb(1080, 1920, 600, window) <= 20.0);
        assert!(20.0 < need_gb(1080, 1920, 600, window + 1));
    }

    #[test]
    fn a_frame_with_the_whole_model_needs_more_than_a_group() {
        near(
            frame_need_gb(1080, 1920),
            MODEL_GB + 2.8 * MARGIN_SCALE + MARGIN_GB,
            0.1,
        );
        near(
            frame_least_gb(1080, 1920),
            frame_need_gb(1080, 1920) - MODEL_GB,
            1e-6,
        );
        assert!(frame_need_gb(1080, 1920) < frame_need_gb(2160, 3840));
    }

    #[test]
    fn a_short_clip_needs_less() {
        assert!(need_gb(1080, 1920, 10, 80) < need_gb(1080, 1920, 600, 80));
    }
}
