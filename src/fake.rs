//! A keyer without a model or a card, for developing a client: `klecks-key --fake`. Green is background, all else
//! subject.

use serde_json::Value;

use crate::link::{Head, Job};
use crate::service::{Clip, Fault, Keyer, Plate};

const HINT_PULL: f64 = 0.5;
/// How quickly more green than red and blue turns into background.
const SOFTNESS: f32 = 8.0;
const RGB: usize = 3;
const HALF_BYTES: usize = 2;
const FLOAT_BYTES: usize = 4;
/// What `estimate` says: neither is measured.
const NEED_GB: f64 = 1.0;
const FREE_GB: f64 = 8.0;

pub struct FakeKeyer;

/// A float16 as float32: the sign, 5 bits of exponent, 10 of fraction.
fn half(bits: u16) -> f32 {
    const EXPONENT_BIAS_SHIFT: u32 = 127 - 15;
    const SUBNORMAL_UNIT: f32 = 1.0 / (1u32 << 24) as f32;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let fraction = u32::from(bits & 0x3ff);
    let magnitude = match exponent {
        0 => fraction as f32 * SUBNORMAL_UNIT,
        0x1f if fraction == 0 => f32::INFINITY,
        0x1f => f32::NAN,
        _ => f32::from_bits(((exponent + EXPONENT_BIAS_SHIFT) << 23) | (fraction << 13)),
    };
    if bits & 0x8000 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

fn halves(pixels: &[u8]) -> impl Iterator<Item = f32> + '_ {
    let (pairs, _) = pixels.as_chunks::<HALF_BYTES>();
    pairs.iter().map(|pair| half(u16::from_le_bytes(*pair)))
}

/// RGBA of float32 from a plate (and the hint behind it): alpha 0 where green dominates, less where the hint is 0.
fn key(job: &Job, pixels: &[u8]) -> Vec<u8> {
    let count = (job.height * job.width) as usize;
    let values: Vec<f32> = halves(pixels).collect();
    let (plate, hint) = values.split_at(count * RGB);
    // half as opaque outside a hint of full strength
    let pull = (HINT_PULL * job.hint_strength) as f32;

    let mut out = Vec::with_capacity(count * (RGB + 1) * FLOAT_BYTES);
    for (at, rgb) in plate.as_chunks::<RGB>().0.iter().enumerate() {
        let green = rgb[1] - rgb[0].max(rgb[2]);
        let mut alpha = (1.0 - SOFTNESS * green).clamp(0.0, 1.0);
        if let Some(seen) = hint.get(at) {
            alpha *= 1.0 - pull * (1.0 - seen);
        }
        for sample in rgb.iter().chain([&alpha]) {
            out.extend_from_slice(&sample.to_le_bytes());
        }
    }
    out
}

impl Keyer for FakeKeyer {
    fn loaded(&self) -> bool {
        true
    }

    fn load(&self, _still: &dyn Fn() -> Result<(), Fault>) -> Result<(), Fault> {
        Ok(())
    }

    fn claim(&self, _job: &Job) {}

    fn frame(&self, job: &Job, pixels: &[u8]) -> Result<Vec<u8>, Fault> {
        Ok(key(job, pixels))
    }

    fn clip(
        &self,
        job: &Job,
        frames: &mut dyn Iterator<Item = Result<Plate, Fault>>,
        clip: &Clip,
    ) -> Result<(), Fault> {
        clip.started(job.window);
        for (number, plate) in frames.enumerate() {
            clip.give(Value::from(number), &key(job, &plate?.pixels))?;
        }
        Ok(())
    }

    fn estimate(&self, job: &Job) -> Result<Head, Fault> {
        let mut found = Head::new();
        found.insert("need_gb".into(), Value::from(NEED_GB));
        found.insert("free_gb".into(), Value::from(FREE_GB));
        found.insert("window".into(), Value::from(job.window));
        Ok(found)
    }

    fn park(&self) {}

    fn unload(&self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plate of one pixel and its hint, as float16 bits.
    fn pixels(values: &[u16]) -> Vec<u8> {
        values.iter().flat_map(|bits| bits.to_le_bytes()).collect()
    }

    fn floats(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<FLOAT_BYTES>()
            .0
            .iter()
            .map(|four| f32::from_le_bytes(*four))
            .collect()
    }

    const ONE: u16 = 0x3C00;
    const ZERO: u16 = 0;
    const HALF: u16 = 0x3800;
    /// What POINT_NINE and POINT_ONE are as float32: float16 cannot say 0.9 and 0.1.
    const NINE_AS_F32: u32 = 0x3F66_6000;
    const ONE_AS_F32: u32 = 0x3DCC_C000;
    const POINT_NINE: u16 = 0x3B33;
    const POINT_ONE: u16 = 0x2E66;

    #[test]
    fn float16_is_read_as_numpy_does() {
        assert_eq!(half(ONE), 1.0);
        assert_eq!(half(0xC000), -2.0);
        assert_eq!(half(HALF), 0.5);
        assert_eq!(half(POINT_NINE), f32::from_bits(NINE_AS_F32));
        assert_eq!(half(POINT_ONE), f32::from_bits(ONE_AS_F32));
        assert_eq!(half(1), 2f32.powi(-24));
        assert_eq!(half(0x7C00), f32::INFINITY);
        assert!(half(0x7E00).is_nan());
    }

    #[test]
    fn green_is_background_all_else_subject() {
        let job = Job {
            height: 1,
            width: 2,
            ..Job::default()
        };
        let plate = pixels(&[POINT_ONE, POINT_NINE, POINT_ONE, ONE, ZERO, ZERO]);
        let key = floats(&key(&job, &plate));
        assert_eq!(key.len(), 8);
        assert_eq!(key[3], 0.0, "green");
        assert_eq!(key[7], 1.0, "red");
        let (nine, one) = (f32::from_bits(NINE_AS_F32), f32::from_bits(ONE_AS_F32));
        assert_eq!(&key[..3], &[one, nine, one]);
    }

    #[test]
    fn the_hint_pulls_alpha_down_outside_it() {
        let job = Job {
            hint: true,
            hint_strength: 1.0,
            ..Job::default()
        };
        let outside = floats(&key(&job, &pixels(&[ONE, ZERO, ZERO, ZERO])));
        assert_eq!(outside[3], 0.5);
        let inside = floats(&key(&job, &pixels(&[ONE, ZERO, ZERO, ONE])));
        assert_eq!(inside[3], 1.0);
    }
}
