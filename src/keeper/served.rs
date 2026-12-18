//! What a client may ask beyond one plain run of the loop: a hint on any frame, both strengths, an end; and the
//! pictures that go in and out. The loop's `Feed`, for one job.

use std::collections::BTreeMap;

use tch::{Kind, Tensor};

use crate::link::{Job, Refused};
use crate::plan::{self, Window};
use crate::render::{Carry, Feed, Residence, Stop, Went};
use crate::service::{Clip, Fault, Plate};

/// Colour channels of a plate.
const RGB: usize = 3;
const HALF_BYTES: usize = 2;
/// A hint that stays below this shows nobody, as in `render::carry_on`.
const EMPTY_MATTE: f64 = 0.05;

/// Where a finished key goes: its frame number and its bytes, RGBA of float32.
pub type Give<'a> = &'a mut dyn FnMut(usize, Vec<u8>) -> Result<(), Fault>;

pub struct Served<'a> {
    frames: &'a mut dyn Iterator<Item = Result<Plate, Fault>>,
    give: Give<'a>,
    clip: Option<&'a Clip<'a>>,
    residence: Residence,
    size: (usize, usize),
    strength: f64,
    carry_strength: f64,
    /// Frame -> hint, padded like the views, in RAM.
    given: BTreeMap<usize, Tensor>,
    /// Why the loop stopped, when the feed was the cause.
    pub fault: Option<Fault>,
}

impl<'a> Served<'a> {
    pub fn new(
        job: &Job,
        frames: &'a mut dyn Iterator<Item = Result<Plate, Fault>>,
        give: Give<'a>,
        clip: Option<&'a Clip<'a>>,
        residence: Residence,
    ) -> Served<'a> {
        Served {
            frames,
            give,
            clip,
            residence,
            size: (job.height as usize, job.width as usize),
            strength: job.hint_strength,
            carry_strength: job.carry_strength,
            given: BTreeMap::new(),
            fault: None,
        }
    }

    fn stopped(&mut self, fault: Fault) -> Stop {
        self.fault = Some(fault);
        Stop::Source
    }

    /// The hint behind a plate as a padded bf16 picture; None when it shows nobody (or is none).
    fn hint_of(&self, bytes: &[u8]) -> Option<Tensor> {
        let (height, width) = (self.size.0 as i64, self.size.1 as i64);
        if bytes.is_empty() {
            return None;
        }
        let hint = Tensor::from_data_size(bytes, &[height, width], Kind::Half);
        let highest = hint.max().double_value(&[]);
        // NaN is not above anything
        if highest.is_nan() || highest < EMPTY_MATTE {
            return None;
        }
        let (left, right, top, bottom) = plan::pads(self.size.0, self.size.1);
        let pads = [left as i64, right as i64, top as i64, bottom as i64];
        let padded = hint.clamp(0.0, 1.0).constant_pad_nd(pads);
        Some(padded.unsqueeze(0).to_kind(Kind::BFloat16))
    }
}

impl Feed for Served<'_> {
    fn plate(&mut self, frame: usize) -> Went<Tensor> {
        let plate = match self.frames.next() {
            Some(Ok(plate)) => plate,
            Some(Err(fault)) => return Err(self.stopped(fault)),
            None => return Err(self.stopped(Fault::Failed("the clip has fewer plates than frames".into()))),
        };
        let (height, width) = (self.size.0 as i64, self.size.1 as i64);
        let plate_bytes = self.size.0 * self.size.1 * RGB * HALF_BYTES;
        if plate.pixels.len() < plate_bytes {
            return Err(self.stopped(Fault::Refused(Refused::new(crate::link::BAD, "a plate that is too short"))));
        }
        let (colour, hint) = plate.pixels.split_at(plate_bytes);
        if let Some(hint) = self.hint_of(hint) {
            self.given.insert(frame, hint);
        }
        Ok(Tensor::from_data_size(colour, &[height, width, RGB as i64], Kind::Half))
    }

    /// A frame's foreground and alpha together: RGBA, float32, little endian.
    fn put(&mut self, frame: usize, foreground: Tensor, alpha: Tensor) -> Went<()> {
        let key = Tensor::cat(&[foreground, alpha], 2).to_kind(Kind::Float).contiguous();
        let bytes = key.numel() * Kind::Float.elt_size_in_bytes();
        let mut out = vec![0u8; bytes];
        key.reshape([-1]).view_dtype(Kind::Uint8).copy_data_u8(&mut out, bytes);
        match (self.give)(frame, out) {
            Ok(()) => Ok(()),
            Err(fault) => Err(self.stopped(fault)),
        }
    }

    fn residence(&self) -> Residence {
        self.residence
    }

    fn check(&mut self) -> Went<()> {
        let Some(clip) = self.clip else {
            return Ok(());
        };
        match clip.check() {
            Ok(()) => Ok(()),
            Err(fault) => Err(self.stopped(fault)),
        }
    }

    fn before_hints(&mut self, carry: &mut Carry) {
        if self.carry_strength <= 0.0 {
            carry.clear();
        }
    }

    /// As upstream: a carried matte goes before the client's own hint, unless its strength is 0.
    fn after_hints(&mut self, window: &Window, carry: &Carry, hint: &mut Tensor, quality: &mut Tensor) {
        let frames = window.first..window.end;
        let carried: Vec<bool> = frames.clone().map(|t| carry.contains_key(&t)).collect();
        let own: Vec<bool> = frames
            .clone()
            .zip(&carried)
            .map(|(t, held)| self.given.contains_key(&t) && !held)
            .collect();
        if own.contains(&true) && !carried.contains(&true) {
            // "no hint on this frame" instead of "no hint at all"
            let _ = quality.zero_();
        }
        for (j, t) in frames.enumerate() {
            let slot = j as i64;
            if own[j] {
                hint.get(0).get(slot).copy_(&self.given[&t]);
                let _ = quality.get(0).get(slot).fill_(self.strength);
            } else if carried[j] {
                let _ = quality.get(0).get(slot).fill_(self.carry_strength);
            }
        }
        self.given.retain(|t, _| *t >= window.final_);
    }
}
