//! The render loop around the CorridorKey 2.0 model. Derived from CorridorKey 2.0 (`runtime.py`), see NOTICE.md.
//!
//! Same numbers as CorridorKey's `infer.py --low_vram` (the model, dtypes and order of the maths are its), but:
//!   - each frame goes to the card once; the display (sRGB) and model (asinh) views are made there and kept for all
//!     passes;
//!   - the passes run per cycle of frames (`plan.rs`), not one pass over the whole clip each: no files in between;
//!   - a matte that shows nobody is no hint for the next window (`carry_on`), so who enters later is found.
//!
//! ```text
//! frame ─► GPU ─► display view ─► RVM, C-RADIO, MoGe ─► features (RAM)
//!             └─► model view ─► stage 1 per Hann window ─► batons (RAM) ─► stage 2 ─► results out
//! ```
//!
//! The loop knows no socket: the frames come from a `Feed`, the results go to it. Gradients must be off (`keeper.rs`).

use std::collections::BTreeMap;

use tch::{Device, Kind, Tensor};

use crate::corridor::{self, Done, Edge, Fail, Group, Meta, Model, Place, RvmState, Stage1Input};
use crate::plan::{self, Window};

const CARD: Device = Device::Cuda(0);
/// CorridorKey's default for the hint carried between windows.
const HINT_QUALITY: f64 = 0.95;
const NO_HINT: f64 = -1.0;
/// A matte that stays below this shows nobody.
const EMPTY_MATTE: f64 = 0.05;
const EPS: f64 = 1e-6;
/// CorridorKey renders BGR.
const RGB_ORDER: [i64; 3] = [2, 1, 0];
/// RVM sees the frame at a quarter of its size.
const RVM_SHRINK: i64 = 4;

/// Why the loop stopped before its end.
#[derive(Debug)]
pub enum Stop {
    /// The feed says why: it keeps the cause itself.
    Source,
    Fail(Fail),
}

impl From<Fail> for Stop {
    fn from(fail: Fail) -> Stop {
        Stop::Fail(fail)
    }
}

pub type Went<T> = Result<T, Stop>;

/// How much of the model sits on the card while a group works.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Residence {
    Whole,
    /// The group that works, the others in RAM.
    Groups,
}

/// Mattes kept as hints for the next windows, by frame.
pub type Carry = BTreeMap<usize, Tensor>;

/// The size of a job.
pub struct Run {
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    pub window: usize,
}

/// What the loop takes from the outside and gives back.
pub trait Feed {
    /// The next plate: height x width x 3, float16, RGB, linear, on the CPU.
    fn plate(&mut self, frame: usize) -> Went<Tensor>;

    /// A finished frame: float32 RGB (height x width x 3) and alpha (height x width x 1), linear.
    fn put(&mut self, frame: usize, foreground: Tensor, alpha: Tensor) -> Went<()>;

    fn residence(&self) -> Residence;

    /// Asked before each window; an Err ends the job.
    fn check(&mut self) -> Went<()>;

    /// Before the hints of a window are made from `carry`.
    fn before_hints(&mut self, carry: &mut Carry);

    /// After them: what the feed adds or changes (`hint` 1 x T x 1 x H x W, `quality` 1 x T).
    fn after_hints(&mut self, window: &Window, carry: &Carry, hint: &mut Tensor, quality: &mut Tensor);
}

/// (display, model) views of a linear H x W x 3 frame on the card: CHW, bf16, padded as CorridorKey's reader does.
///
/// Display: sRGB of the frame, clipped to 0..1 (RVM, C-RADIO, MoGe). Model: asinh of the linear frame (stage 1 and 2).
pub fn views(frame: &Tensor, pad: (usize, usize, usize, usize)) -> Done<(Tensor, Tensor)> {
    let linear = frame.to_kind(Kind::Float).permute([2, 0, 1]).unsqueeze(0);
    let (left, right, top, bottom) = pad;
    let pads = [left as i64, right as i64, top as i64, bottom as i64];
    let display = corridor::srgb(&linear.clamp_min(0.0))?.clamp(0.0, 1.0);
    let model = corridor::asinh(&linear)?;
    let padded = |view: Tensor| view.pad(pads, "reflect", None).get(0).to_kind(Kind::BFloat16);
    Ok((padded(display), padded(model)))
}

/// Keeps the mattes `aux` (T x 1 x H x W) of the frames from `first` on as hints for the next window, an empty
/// one not.
///
/// An empty hint says "nobody here": someone who enters the shot later would stay transparent to its end.
pub fn carry_on(carry: &mut Carry, first: usize, aux: &Tensor) {
    for (frame, matte) in (first..).zip(aux.unbind(0)) {
        if matte.max().double_value(&[]) < EMPTY_MATTE {
            carry.remove(&frame);
            continue;
        }
        carry.insert(frame, matte.copy());
    }
}

/// Frames as a map by number.
type ByFrame = BTreeMap<usize, Tensor>;

/// The hint pictures (1 x T x 1 x H x W) and their quality (1 x T) for the window: earlier windows' alpha from
/// `carry`, then what the feed adds.
pub fn hints(feed: &mut dyn Feed, carry: &mut Carry, window: &Window, shape: (usize, usize), device: Device) -> (Tensor, Tensor) {
    let (height, width) = (shape.0 as i64, shape.1 as i64);
    let count = (window.end - window.first) as i64;
    feed.before_hints(carry);
    let mut hint = Tensor::zeros([1, count, 1, height, width], (Kind::BFloat16, device));
    let mut quality = Tensor::zeros([1, count], (Kind::BFloat16, device));
    let mut present = false;
    for (j, t) in (window.first..window.end).enumerate() {
        let Some(carried) = carry.get(&t) else {
            continue;
        };
        hint.get(0).get(j as i64).copy_(carried);
        let _ = quality.get(0).get(j as i64).fill_(HINT_QUALITY);
        present = true;
    }
    if !present {
        let _ = quality.fill_(NO_HINT);
    }
    feed.after_hints(window, carry, &mut hint, &mut quality);
    (hint, quality)
}

/// A frame whose window is done: its mean baton and its model view, waiting for stage 2.
struct Ready {
    frame: usize,
    baton: Tensor,
    view: Tensor,
}

/// One job: the model, the frames coming in, the results going out.
pub struct Loop<'a> {
    model: &'a Model,
    feed: &'a mut dyn Feed,
    total: usize,
    window: usize,
    stride: usize,
    shape: (usize, usize),
    pad: (usize, usize, usize, usize),
    meta: Meta,
    has_rvm: bool,
    rvm_state: RvmState,
    display: ByFrame,
    model_view: ByFrame,
    rvm_feat: ByFrame,
    moge: ByFrame,
    cradio: ByFrame,
    live_acc: ByFrame,
    live_w: BTreeMap<usize, f64>,
    carry: Carry,
}

impl<'a> Loop<'a> {
    pub fn new(model: &'a Model, run: &Run, feed: &'a mut dyn Feed) -> Done<Loop<'a>> {
        let shape = plan::padded(run.height, run.width);
        let pad = plan::pads(run.height, run.width);
        Ok(Loop {
            model,
            feed,
            total: run.frames,
            window: run.window,
            stride: plan::stride_of(run.window),
            shape,
            pad,
            meta: Meta::new((run.height, run.width), shape, pad)?,
            has_rvm: model.has_rvm()?,
            rvm_state: RvmState::none(),
            display: ByFrame::new(),
            model_view: ByFrame::new(),
            rvm_feat: ByFrame::new(),
            moge: ByFrame::new(),
            cradio: ByFrame::new(),
            live_acc: ByFrame::new(),
            live_w: BTreeMap::new(),
            carry: Carry::new(),
        })
    }

    /// Puts `group` on the card, and the others off it unless the whole model may stay.
    fn put_on_card(&self, group: Group) -> Done<()> {
        if self.feed.residence() == Residence::Whole {
            return Group::ALL.iter().try_for_each(|each| self.model.place(*each, Place::Card));
        }
        for other in Group::ALL.iter().filter(|other| **other != group) {
            self.model.place(*other, Place::Ram)?;
        }
        corridor::empty_cache()?;
        self.model.place(group, Place::Card)
    }

    pub fn run(&mut self) -> Went<()> {
        let cycle = plan::cycle_frames(self.window, self.stride);
        let cycles = plan::make_cycles(self.total, self.window, self.stride, cycle);
        let starts = plan::window_starts(self.total, self.window, self.stride);
        assert_eq!(starts, corridor::window_starts(self.total, self.window, self.stride)?);
        for step in cycles {
            self.take(step.first, step.end)?;
            self.features(step.first, step.end)?;
            let mut ready = Vec::new();
            if !step.windows.is_empty() {
                self.put_on_card(Group::Stage1)?;
            }
            for window in &step.windows {
                self.stage1(window, starts.len(), &mut ready)?;
            }
            if !ready.is_empty() {
                self.refine(ready)?;
            }
        }
        Ok(())
    }

    /// Each frame to the card once, its two views made there.
    fn take(&mut self, first: usize, end: usize) -> Went<()> {
        for frame in first..end {
            let plate = self.feed.plate(frame)?.to_device(CARD);
            let (display, model) = views(&plate, self.pad)?;
            self.display.insert(frame, display);
            self.model_view.insert(frame, model);
        }
        Ok(())
    }

    /// RVM (recurrent, from frame 0), C-RADIO and MoGe features of the frames, kept in RAM; then the display views go.
    fn features(&mut self, first: usize, end: usize) -> Went<()> {
        self.put_on_card(Group::Foundations)?;
        self.rvm_pass(first, end)?;
        self.vfm_pass(first, end)?;
        self.display.clear();
        Ok(())
    }

    fn stack(source: &ByFrame, first: usize, end: usize) -> Tensor {
        let frames: Vec<&Tensor> = (first..end).map(|frame| &source[&frame]).collect();
        Tensor::stack(&frames, 0)
    }

    fn rvm_pass(&mut self, first: usize, end: usize) -> Done<()> {
        if !self.has_rvm {
            return Ok(());
        }
        let (height, width) = (self.shape.0 as i64, self.shape.1 as i64);
        let (mean, std) = self.model.rvm_norm()?;
        let norm = |tensor: Tensor| tensor.view([1, 1, -1, 1, 1]).to_kind(Kind::Float).to_device(Device::Cpu);
        let (mean, std) = (norm(mean), norm(std).clamp_min(EPS));
        let step = self.window.min(plan::RVM_STEP);
        for t0 in (first..end).step_by(step) {
            let t1 = (t0 + step).min(end);
            let count = (t1 - t0) as i64;
            let rgb = Self::stack(&self.display, t0, t1).unsqueeze(0).to_kind(Kind::Float);
            let small = rgb
                .reshape([count, 3, height, width])
                .upsample_bilinear2d([height / RVM_SHRINK, width / RVM_SHRINK], false, None, None)
                .reshape([1, count, 3, height / RVM_SHRINK, width / RVM_SHRINK])
                .clamp(0.0, 1.0);
            let (features, state) = self.model.rvm(&small, &self.rvm_state)?;
            self.rvm_state = state;
            let features = (features.to_kind(Kind::Float).to_device(Device::Cpu) - &mean) / &std;
            for j in 0..count {
                self.rvm_feat.insert(t0 + j as usize, features.get(0).get(j).to_kind(Kind::Half));
            }
        }
        Ok(())
    }

    fn vfm_pass(&mut self, first: usize, end: usize) -> Done<()> {
        for t0 in (first..end).step_by(plan::FOUNDATION_STEP) {
            let t1 = (t0 + plan::FOUNDATION_STEP).min(end);
            let count = (t1 - t0) as i64;
            let rgb = Self::stack(&self.display, t0, t1).unsqueeze(0);
            let (radio, moge) = corridor::foundation_inputs(&rgb)?;
            let flat = |tensor: Tensor| {
                let size = tensor.size();
                let (height, width) = (size[size.len() - 2], size[size.len() - 1]);
                tensor.reshape([count, 3, height, width])
            };
            let (moge, cradio) = self.model.foundations(&flat(radio), &flat(moge))?;
            let moge = moge.to_kind(Kind::Float).to_device(Device::Cpu);
            let cradio = cradio.map(|found| found.to_kind(Kind::Float).to_device(Device::Cpu));
            for j in 0..count {
                self.moge.insert(t0 + j as usize, moge.get(j));
                if let Some(cradio) = &cradio {
                    self.cradio.insert(t0 + j as usize, cradio.get(j));
                }
            }
        }
        Ok(())
    }

    /// Stage 1 over one Hann window; frames no later window touches go to `ready` with their baton.
    fn stage1(&mut self, window: &Window, windows: usize, ready: &mut Vec<Ready>) -> Went<()> {
        self.feed.check()?;
        let (first, end) = (window.first, window.end);
        let (height, width) = (self.shape.0 as i64, self.shape.1 as i64);
        let (hint, quality) = hints(&mut *self.feed, &mut self.carry, window, self.shape, CARD);
        let rgb = Self::stack(&self.model_view, first, end).unsqueeze(0);
        let on_card = |source: &ByFrame| Self::stack(source, first, end).unsqueeze(0).to_device(CARD).to_kind(Kind::Float);
        let moge = on_card(&self.moge);
        let cradio = on_card(&self.cradio);
        let rvm = self.has_rvm.then(|| on_card(&self.rvm_feat));
        let (baton, aux) = self.model.stage1(Stage1Input {
            rgb: &rgb,
            hint: &hint,
            quality: &quality,
            moge: &moge,
            cradio: Some(&cradio),
            rvm: rvm.as_ref(),
        })?;
        let baton = baton.get(0).to_kind(Kind::Float);

        let aux = aux.get(0).narrow(1, 0, 1).to_kind(Kind::Float);
        let aux = aux.upsample_bilinear2d([height, width], false, None, None);
        let aux = aux.clamp(0.0, 1.0).to_kind(Kind::BFloat16);
        carry_on(&mut self.carry, first, &aux);
        self.carry.retain(|old, _| *old >= window.final_);

        self.average(window, windows, &baton)?;
        self.flush(window.final_, ready);
        Ok(())
    }

    /// Adds the window's baton, weighted by the taper, to what the frames have so far.
    fn average(&mut self, window: &Window, windows: usize, baton: &Tensor) -> Done<()> {
        let count = window.end - window.first;
        let edge = match (window.index == 0, window.index == windows - 1) {
            (true, true) => Edge::Only,
            (true, false) => Edge::First,
            (false, true) => Edge::Last,
            (false, false) => Edge::Inner,
        };
        let weights = corridor::taper(count, self.window.saturating_sub(self.stride), edge)?;
        let on_card = weights.to_device(CARD).view([count as i64, 1, 1, 1]);
        let weighted = (baton * on_card).to_device(Device::Cpu);
        for (j, t) in (window.first..window.end).enumerate() {
            let weight = weights.get(j as i64).double_value(&[]);
            let part = weighted.get(j as i64);
            if let Some(sum) = self.live_acc.get_mut(&t) {
                let _ = sum.g_add_(&part);
                *self.live_w.entry(t).or_default() += weight;
                continue;
            }
            self.live_acc.insert(t, part.copy());
            self.live_w.insert(t, weight);
        }
        Ok(())
    }

    /// Frames below `limit` are final: their baton is the weighted mean of the windows that saw them.
    fn flush(&mut self, limit: usize, ready: &mut Vec<Ready>) {
        let done: Vec<usize> = self.live_acc.keys().copied().filter(|t| *t < limit).collect();
        for frame in done {
            let sum = self.live_acc.remove(&frame).expect("a sum");
            let weight = self.live_w.remove(&frame).expect("a weight").max(EPS);
            // numpy divides a float32 array by the float32 of the number
            let baton = (sum / f64::from(weight as f32)).to_kind(Kind::Half);
            let view = self.model_view.remove(&frame).expect("a view");
            ready.push(Ready { frame, baton, view });
            self.moge.remove(&frame);
            self.cradio.remove(&frame);
            self.rvm_feat.remove(&frame);
        }
    }

    /// Stage 2 and the render of the final frames; their results go out.
    fn refine(&mut self, ready: Vec<Ready>) -> Went<()> {
        self.put_on_card(Group::Stage2)?;
        for each in ready {
            let baton = each.baton.unsqueeze(0).unsqueeze(0).to_device(CARD).to_kind(Kind::Float);
            let view = each.view.unsqueeze(0).unsqueeze(0);
            let logits = self.model.stage2(&view, &baton)?;
            let rendered = corridor::render(&self.meta, &logits.get(0))?;
            let order = Tensor::from_slice(&RGB_ORDER);
            let foreground = rendered.fg.get(0).index_select(2, &order);
            self.feed.put(each.frame, foreground, rendered.alpha.get(0))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::corridorkey;

    /// A ramp from below 0 to above 1: the views are padded like the model wants, the display view is clipped.
    #[test]
    fn views_have_the_models_shape_and_range() {
        let Some(install) = corridorkey() else {
            eprintln!("skipped: no CorridorKey");
            return;
        };
        corridor::start(&install).unwrap();
        let (height, width) = (100, 120);
        let ramp = Tensor::linspace(-0.5, 30.0, height * width * 3, (Kind::Float, Device::Cpu));
        let frame = ramp.reshape([height, width, 3]).to_kind(Kind::Half);

        let (display, model) = views(&frame, plan::pads(100, 120)).unwrap();
        assert_eq!(display.size(), [3, 128, 128]);
        assert_eq!(model.size(), [3, 128, 128]);
        assert_eq!((display.kind(), model.kind()), (Kind::BFloat16, Kind::BFloat16));
        assert!(display.min().double_value(&[]) >= 0.0 && display.max().double_value(&[]) <= 1.0);
        // reflected at the top: the row above the picture is the row below its first
        let rows = |view: &Tensor, row: i64| view.select(1, row).to_kind(Kind::Float);
        assert_eq!(rows(&model, 13), rows(&model, 15));
    }
}
