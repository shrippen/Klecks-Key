//! The keeper without a card: which hints the loop gives the model, what passes between the client and the loop,
//! the second try when the card is full, when the room is asked for, the fetch of models. What needs the model is
//! in `oracle.rs`.

use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use tch::{Device, Kind, Tensor};

use super::served::Served;
use super::*;
use crate::plan::Window;
use crate::render::{self, Carry, Feed};
use crate::testing::Scratch;

const SIZE: usize = 64;
const PCI: &str = "0000:0D:00.0";

/// Float16 bytes of the values.
fn half_bytes(values: &[f32]) -> Vec<u8> {
    let halves = Tensor::from_slice(values).to_kind(Kind::Half);
    let bytes = values.len() * 2;
    let mut out = vec![0u8; bytes];
    halves.view_dtype(Kind::Uint8).copy_data_u8(&mut out, bytes);
    out
}

fn plate_of(pixels: Vec<u8>) -> Result<Plate, Fault> {
    Ok(Plate { head: Head::new(), pixels })
}

fn nothing(_: usize, _: Vec<u8>) -> Result<(), Fault> {
    Ok(())
}

/// The first window's hint quality per frame; `levels`: the hint's value per frame, None: no hint.
fn quality(levels: &[Option<f32>], carried: &[usize], carry_strength: f64) -> Vec<f32> {
    let job = Job {
        height: SIZE as u64,
        width: SIZE as u64,
        frames: levels.len() as u64,
        window: levels.len() as u64,
        hint_strength: 0.8,
        carry_strength,
        ..Job::default()
    };
    let plates: Vec<Result<Plate, Fault>> = levels
        .iter()
        .map(|level| {
            let mut values = vec![0.0; SIZE * SIZE * 3];
            values.extend(vec![level.unwrap_or(0.0); SIZE * SIZE * usize::from(level.is_some())]);
            plate_of(half_bytes(&values))
        })
        .collect();
    let mut frames = plates.into_iter();
    let mut give = nothing;
    let mut served = Served::new(&job, &mut frames, &mut give, None, Residence::Groups);
    for frame in 0..levels.len() {
        assert!(served.plate(frame).is_ok());
    }
    let shape = plan::padded(SIZE, SIZE);
    let mut carry = Carry::new();
    for frame in carried {
        let matte = Tensor::ones([1, shape.0 as i64, shape.1 as i64], (Kind::BFloat16, Device::Cpu));
        carry.insert(*frame, matte);
    }
    let window = Window { index: 0, first: 0, end: levels.len(), final_: levels.len() };
    let (_, found) = render::hints(&mut served, &mut carry, &window, shape, Device::Cpu);
    let found = Vec::<f32>::try_from(found.get(0).to_kind(Kind::Float)).unwrap();
    found.iter().map(|value| (value * 100.0).round() / 100.0).collect()
}

#[test]
fn hints_per_frame() {
    assert_eq!(quality(&[None; 4], &[], 0.95), [-1.0; 4]);
    assert_eq!(quality(&[None, Some(1.0), None, Some(1.0)], &[], 0.95), [0.0, 0.8, 0.0, 0.8]);
    // a hint that shows nobody is none
    assert_eq!(quality(&[Some(0.0), Some(0.04), Some(0.0), Some(0.0)], &[], 0.95), [-1.0; 4]);
    assert_eq!(quality(&[Some(0.0), Some(1.0), Some(1.0), Some(1.0)], &[], 0.95), [0.0, 0.8, 0.8, 0.8]);
    // a carried matte goes before the client's own hint
    assert_eq!(quality(&[Some(1.0); 4], &[0, 1], 0.9), [0.9, 0.9, 0.8, 0.8]);
    // unless its strength is 0
    let levels = [Some(1.0), Some(1.0), None, Some(1.0)];
    assert_eq!(quality(&levels, &[0, 1], 0.0), [0.8, 0.8, 0.0, 0.8]);
}

#[test]
fn empty_matte_is_not_carried_on() {
    let matte = |level: f64| Tensor::full([2, 1, 8, 8], level, (Kind::BFloat16, Device::Cpu));
    let mut carry = Carry::new();
    carry.insert(4, Tensor::ones([1, 8, 8], (Kind::BFloat16, Device::Cpu)));
    carry.insert(5, Tensor::ones([1, 8, 8], (Kind::BFloat16, Device::Cpu)));

    render::carry_on(&mut carry, 4, &matte(0.04));
    assert!(carry.is_empty(), "nobody: no hint, and the old ones go");
    render::carry_on(&mut carry, 4, &matte(0.6));
    assert_eq!(carry.keys().copied().collect::<Vec<_>>(), [4, 5]);
}

#[test]
fn finished_key_keeps_its_bits() {
    let (height, width) = (18, 32);
    let job = Job { height: height as u64, width: width as u64, ..Job::default() };
    let colour = Tensor::rand([height, width, 3], (Kind::Float, Device::Cpu));
    let alpha = Tensor::rand([height, width, 1], (Kind::Float, Device::Cpu));
    let mut frames = std::iter::empty();
    let mut keys: Vec<Vec<u8>> = Vec::new();
    let mut give = |_: usize, key: Vec<u8>| {
        keys.push(key);
        Ok(())
    };
    let mut served = Served::new(&job, &mut frames, &mut give, None, Residence::Groups);
    assert!(served.put(0, colour.shallow_clone(), alpha.shallow_clone()).is_ok());
    drop(served);

    let mut wanted = Vec::new();
    let both = Vec::<f32>::try_from(Tensor::cat(&[colour, alpha], 2).reshape([-1])).unwrap();
    both.iter().for_each(|value| wanted.extend(value.to_le_bytes()));
    assert_eq!(keys, [wanted]);
}

/// A card and a model that are not there: what the keeper asks of them is noted.
struct Stub {
    tries: Mutex<Vec<Residence>>,
    to_ram: AtomicUsize,
    /// The loop fails with a full card this many times first.
    full_times: AtomicUsize,
    /// (free, total) bytes; None: a card so full that not even CUDA's context fits.
    memory: Option<(u64, u64)>,
}

impl Stub {
    fn new(full_times: usize, memory: Option<(u64, u64)>) -> Arc<Stub> {
        Arc::new(Stub { tries: Mutex::new(Vec::new()), to_ram: AtomicUsize::new(0), full_times: AtomicUsize::new(full_times), memory })
    }

    fn tries(&self) -> Vec<Residence> {
        self.tries.lock().unwrap().clone()
    }
}

const BIG_CARD: u64 = 100 << 30;

impl Door for Arc<Stub> {
    fn loaded(&self) -> bool {
        true
    }

    fn load(&self, _: &Path) -> Done<()> {
        match self.memory {
            Some(_) => Ok(()),
            None => Err(Fail::Broke("CUDA error: out of memory".into())),
        }
    }

    fn to_ram(&self) -> Done<()> {
        self.to_ram.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn forget(&self) -> Done<()> {
        Ok(())
    }

    /// Echoes each plate back as the foreground, and its red as the alpha.
    fn go(&self, run: &Run, feed: &mut Served) -> Went<()> {
        self.tries.lock().unwrap().push(feed.residence());
        if self.full_times.load(Ordering::Relaxed) > 0 {
            self.full_times.fetch_sub(1, Ordering::Relaxed);
            return Err(Stop::Fail(Fail::NoRoom("full".into())));
        }
        for frame in 0..run.frames {
            let seen = feed.plate(frame)?.to_kind(Kind::Float);
            assert_eq!(seen.size(), [run.height as i64, run.width as i64, 3]);
            let alpha = seen.narrow(2, 0, 1);
            feed.put(frame, seen.shallow_clone(), alpha)?;
        }
        Ok(())
    }

    fn card(&self) -> Done<corridor::Card> {
        Ok(corridor::Card { total_bytes: 24 << 30, pci: PCI.into() })
    }

    fn free_total(&self) -> Done<(u64, u64)> {
        self.memory.ok_or_else(|| Fail::Broke("CUDA error: out of memory".into()))
    }

    fn reserved(&self) -> Done<u64> {
        Ok(0)
    }
}

struct Fixture {
    scratch: Scratch,
    keeper: Keeper,
}

fn keeper_of(stub: &Arc<Stub>) -> Fixture {
    let scratch = Scratch::new();
    let reserve = Reserve::new(&scratch.path().join("reserve")).unwrap();
    let keeper = Keeper::with(Box::new(stub.clone()), reserve, PathBuf::new(), Models::Present, Log::new().memory());
    Fixture { scratch, keeper }
}

impl Fixture {
    /// What the room file says: pid, MiB, card; empty when nothing is asked for.
    fn room(&self) -> String {
        fs::read_to_string(self.scratch.path().join("reserve")).unwrap()
    }

    fn mib(&self, gb: f64) -> String {
        let mib = ((gb + plan::CONTEXT_GB) * 1024.0).round_ties_even() as i64;
        format!("{} {mib} {PCI}\n", std::process::id())
    }
}

fn pixel_plate() -> (Job, Vec<u8>) {
    let (height, width) = (90, 120);
    let mut values = Vec::new();
    for row in 0..height {
        for column in 0..width {
            let rgb = if column < 60 { [0.1, 0.4, 0.2] } else { [0.5, 0.3, 0.7] };
            let more = if row >= 60 { 0.1 } else { 0.0 };
            values.extend(rgb.map(|value| value + more));
        }
    }
    (Job { height, width, window: 2, ..Job::default() }, half_bytes(&values))
}

fn key_at(key: &[u8], width: usize, row: usize, column: usize) -> Vec<f32> {
    let at = (row * width + column) * 4 * 4;
    key[at..at + 16].as_chunks::<4>().0.iter().map(|four| f32::from_le_bytes(*four)).collect()
}

fn near(found: &[f32], wanted: &[f32]) {
    let apart = found.iter().zip(wanted).all(|(a, b)| (a - b).abs() < 1e-3);
    assert!(apart, "{found:?} is not {wanted:?}");
}

#[test]
fn pixels_between_client_and_loop() {
    let (job, pixels) = pixel_plate();
    let stub = Stub::new(0, Some((BIG_CARD, BIG_CARD)));
    let key = keeper_of(&stub).keeper.frame(&job, &pixels).unwrap();
    assert_eq!(key.len(), 90 * 120 * 16);
    near(&key_at(&key, 120, 20, 10), &[0.1, 0.4, 0.2, 0.1]);
    near(&key_at(&key, 120, 20, 110), &[0.5, 0.3, 0.7, 0.5]);
    near(&key_at(&key, 120, 80, 10), &[0.2, 0.5, 0.3, 0.2]);
    near(&key_at(&key, 120, 20, 59), &[0.1, 0.4, 0.2, 0.1]);
    near(&key_at(&key, 120, 20, 60), &[0.5, 0.3, 0.7, 0.5]);
}

fn memory(error: Result<Vec<u8>, Fault>) -> String {
    match error {
        Ok(_) => "keyed".into(),
        Err(Fault::Refused(refused)) => refused.reason.into(),
        Err(Fault::Failed(text)) => text,
        Err(Fault::Cancelled) => "cancelled".into(),
    }
}

#[test]
fn full_card_is_tried_again_with_one_group_at_a_time() {
    let (job, pixels) = pixel_plate();
    let whole_then_groups = vec![Residence::Whole, Residence::Groups];
    let run = |full_times: usize, job: &Job| {
        let stub = Stub::new(full_times, Some((BIG_CARD, BIG_CARD)));
        let outcome = memory(keeper_of(&stub).keeper.frame(job, &pixels));
        (outcome, stub.tries(), stub.to_ram.load(Ordering::Relaxed))
    };

    // first with the whole model on the card, then a group at a time
    assert_eq!(run(1, &job), ("keyed".into(), whole_then_groups.clone(), 1));
    assert_eq!(run(2, &job), (link::MEMORY.into(), whole_then_groups, 2));
    let low = Job { low_memory: true, ..job };
    assert_eq!(run(1, &low), (link::MEMORY.into(), vec![Residence::Groups], 1));
}

#[test]
fn room_is_asked_for_and_given_back_when_nobody_works() {
    let stub = Stub::new(0, Some((BIG_CARD, BIG_CARD)));
    let place = keeper_of(&stub);
    let job = Job { height: 64, width: 64, ..Job::default() };

    for leave in [Keeper::park as fn(&Keeper), Keeper::unload] {
        place.keeper.claim(&job);
        assert!(place.room().contains(PCI));
        leave(&place.keeper);
        assert_eq!(place.room(), "", "the service may live on for half an hour; Resolve should have the card by then");
    }
}

#[test]
fn room_is_asked_for_on_a_full_card() {
    // Just then it is needed; without it Resolve never hears of it and the next job fails the same way.
    let stub = Stub::new(0, None);
    let place = keeper_of(&stub);
    let (height, width) = (1080, 1920);
    let wanted = [
        (Job { height, width, ..Job::default() }, plan::frame_need_gb(1080, 1920)),
        (Job { height, width, low_memory: true, ..Job::default() }, plan::frame_least_gb(1080, 1920)),
        (Job { height, width, frames: 200, window: 8, ..Job::default() }, plan::need_gb(1080, 1920, 200, 8)),
    ];
    for (job, gb) in &wanted {
        place.keeper.claim(job);
        assert_eq!(place.room(), place.mib(*gb));
    }

    let still = || Ok(());
    match place.keeper.load(&still) {
        Err(Fault::Refused(refused)) => assert_eq!(refused.reason, link::MEMORY),
        _ => panic!("the card has no room, and that is said"),
    }
    let job = Job { height, width, frames: 200, window: 8, ..Job::default() };
    assert_eq!(place.keeper.estimate(&job).unwrap()["window"], 0);
}

fn script(scratch: &Scratch, name: &str, text: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = scratch.path().join(name);
    fs::write(&path, format!("#!/bin/sh\n{text}")).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
    path
}

/// What `fetch_models` does with a stand-in for `setup.sh` that "downloads" the models, fails, or takes for ever.
#[test]
fn missing_models_are_fetched() {
    let scratch = Scratch::new();
    let log = Log::new().memory();
    let every = Duration::from_millis(100);
    let asked = scratch.path().join("asked");
    let fine = || Ok(());

    let good = Models::Fetch(script(&scratch, "good", &format!("echo \"$1\" > {}", asked.display())));
    assert!(fetch_models(&good, every, &log, &fine).is_ok());
    assert_eq!(fs::read_to_string(&asked).unwrap().trim(), "--models");

    let bad = Models::Fetch(script(&scratch, "bad", "echo no room >&2; exit 1"));
    match fetch_models(&bad, every, &log, &fine) {
        Err(Fault::Refused(refused)) => {
            assert_eq!(refused.reason, link::FAILED);
            assert_eq!(refused.text, "the models could not be fetched: no room");
        }
        _ => panic!("a script that fails is refused"),
    }
    assert!(log.said().contains("no room"));

    let pid = scratch.path().join("pid");
    let slow = Models::Fetch(script(&scratch, "slow", &format!("echo $$ > {}; sleep 600", pid.display())));
    let stop = || Err(Fault::Cancelled);
    assert!(matches!(fetch_models(&slow, every, &log, &stop), Err(Fault::Cancelled)));
    let left = fs::read_to_string(&pid).unwrap();
    assert!(!Path::new("/proc").join(left.trim()).exists(), "the download must stop with the job");
}
