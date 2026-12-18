//! The keyer with the model: single frames and clips through `render.rs`'s loop.
//!
//! ```text
//! plate ─► loop ─► alpha and foreground, at the plate's size
//! ```
//!
//! A single frame is a clip of one. For it the whole model stays on the card when that fits, so the next one is
//! quick; a clip changes the model's groups per cycle, as `render.rs` does. The room it needs on the card is asked
//! for in `reserve.rs`'s file; it is given back when the model is parked or dropped.

#[cfg(test)]
mod oracle;
mod served;
#[cfg(test)]
mod tests;

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::process::CommandExt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::Value;

use self::served::Served;
use crate::corridor::{self, Done, Fail, Group, Model, Place};
use crate::journal::Log;
use crate::link::{self, Head, Job, Refused};
use crate::plan;
use crate::render::{Loop, Residence, Run, Stop, Went};
use crate::reserve::Reserve;
use crate::service::{Clip, Fault, Keyer, Plate};

/// How often a client hears that the models still come.
const STILL: Duration = Duration::from_secs(10);
/// How often a download is looked at.
const LOOK: Duration = Duration::from_millis(100);
/// Characters of a failure's text that go to the client: its end.
const TEXT_LIMIT: usize = 2000;
const GIB: f64 = (1u64 << 30) as f64;
const MODELS: &str = "--models";

/// The process group of the running download, for the end of the service.
static DOWNLOAD: Mutex<Option<i32>> = Mutex::new(None);

/// Stops a download that runs: it is a child of the script, and would go on alone.
pub fn stop_download() {
    let running = DOWNLOAD.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(group) = *running {
        unsafe { libc::killpg(group, libc::SIGTERM) };
    }
}

/// Where the models come from when they are missing.
pub enum Models {
    /// `setup.sh` fetches what is missing.
    Fetch(PathBuf),
    /// They are there.
    #[cfg(test)]
    Present,
}

/// What the keyer needs of the model and the card: CorridorKey and torch behind it, or a stand-in in the tests.
trait Door: Send + Sync {
    fn loaded(&self) -> bool;
    fn load(&self, install: &Path) -> Done<()>;
    /// All groups off the card, the memory given back.
    fn to_ram(&self) -> Done<()>;
    /// The model gone from memory.
    fn forget(&self) -> Done<()>;
    fn go(&self, run: &Run, feed: &mut Served) -> Went<()>;
    fn card(&self) -> Done<corridor::Card>;
    fn free_total(&self) -> Done<(u64, u64)>;
    fn reserved(&self) -> Done<u64>;
}

/// The model of CorridorKey, in the interpreter.
struct Real {
    model: Mutex<Option<Arc<Model>>>,
}

impl Real {
    fn model(&self) -> Option<Arc<Model>> {
        self.model.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }
}

impl Door for Real {
    fn loaded(&self) -> bool {
        self.model().is_some()
    }

    fn load(&self, install: &Path) -> Done<()> {
        let model = Arc::new(corridor::load(install)?);
        *self.model.lock().unwrap_or_else(PoisonError::into_inner) = Some(model);
        Ok(())
    }

    fn to_ram(&self) -> Done<()> {
        let Some(model) = self.model() else {
            return Ok(());
        };
        for group in Group::ALL {
            model.place(group, Place::Ram)?;
        }
        corridor::tidy()
    }

    fn forget(&self) -> Done<()> {
        *self.model.lock().unwrap_or_else(PoisonError::into_inner) = None;
        corridor::tidy()
    }

    fn go(&self, run: &Run, feed: &mut Served) -> Went<()> {
        let Some(model) = self.model() else {
            return Err(Stop::Fail(Fail::Broke("the model is not loaded".into())));
        };
        // torch's grad mode is the same thread's for Python and for tch
        tch::no_grad(|| Loop::new(&model, run, feed)?.run())
    }

    fn card(&self) -> Done<corridor::Card> {
        corridor::card()
    }

    fn free_total(&self) -> Done<(u64, u64)> {
        corridor::free_total()
    }

    fn reserved(&self) -> Done<u64> {
        corridor::reserved()
    }
}

/// Why a run did not finish.
enum Ended {
    NoRoom,
    Fault(Fault),
}

pub struct Keeper {
    door: Box<dyn Door>,
    reserve: Reserve,
    install: PathBuf,
    models: Models,
    still: Duration,
    log: Log,
}

fn failed(fail: &Fail) -> Fault {
    Fault::Failed(last_chars(fail.text(), TEXT_LIMIT))
}

fn last_chars(text: &str, count: usize) -> String {
    let skip = text.chars().count().saturating_sub(count);
    text.chars().skip(skip).collect()
}

fn frame_gb(job: &Job) -> f64 {
    // A frame asks for room for the whole model: one group at a time costs seconds a frame, so others make room.
    if job.low_memory {
        return plan::frame_least_gb(job.height as usize, job.width as usize);
    }
    plan::frame_need_gb(job.height as usize, job.width as usize)
}

fn window_gb(job: &Job, window: usize) -> f64 {
    plan::need_gb(job.height as usize, job.width as usize, job.frames as usize, window)
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Has `setup.sh` fetch the models that are missing, from their makers; nothing when all are there.
fn fetch_models(
    models: &Models,
    every: Duration,
    log: &Log,
    still: &dyn Fn() -> Result<(), Fault>,
) -> Result<(), Fault> {
    #[allow(irrefutable_let_patterns)] // `Present` exists in the tests only
    let Models::Fetch(setup) = models else {
        return Ok(());
    };
    let name = format!("kk-fetch-{}-{:?}", std::process::id(), Instant::now());
    let said_at = std::env::temp_dir().join(name.replace([' ', '{', '}', ':', ','], "-"));
    let said = File::options()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&said_at)
        .map_err(|error| Fault::Failed(error.to_string()))?;
    let _ = fs::remove_file(&said_at);
    let copy = |said: &File| said.try_clone().map_err(|error| Fault::Failed(error.to_string()));
    let mut run = Command::new(setup)
        .arg(MODELS)
        .stdin(Stdio::null())
        .stdout(Stdio::from(copy(&said)?))
        .stderr(Stdio::from(copy(&said)?))
        .process_group(0)
        .spawn()
        .map_err(|error| Fault::Failed(format!("{}: {error}", setup.display())))?;
    let group = run.id() as i32;
    *lock(&DOWNLOAD) = Some(group);

    let mut last = Instant::now();
    let code = loop {
        match run.try_wait() {
            Ok(Some(code)) => break code,
            Ok(None) => thread::sleep(LOOK),
            Err(error) => return Err(Fault::Failed(error.to_string())),
        }
        if last.elapsed() < every {
            continue;
        }
        last = Instant::now();
        if let Err(fault) = still() {
            // what is there stays for the next time
            unsafe { libc::killpg(group, libc::SIGTERM) };
            let _ = run.wait();
            *lock(&DOWNLOAD) = None;
            return Err(fault);
        }
    };
    *lock(&DOWNLOAD) = None;
    if code.success() {
        return Ok(());
    }
    let mut text = Vec::new();
    let mut said = said;
    let _ = said.seek(SeekFrom::Start(0)).and_then(|_| said.read_to_end(&mut text));
    let text = String::from_utf8_lossy(&text).trim().to_string();
    log.error(&format!("the models could not be fetched:\n{text}"));
    let text = format!("the models could not be fetched: {}", last_chars(&text, TEXT_LIMIT));
    Err(Fault::Refused(Refused::new(link::FAILED, text)))
}

impl Keeper {
    /// Starts the interpreter and torch (seconds); the service has its socket open by now.
    pub fn new(reserve: Reserve, install: PathBuf, models: Models, log: Log) -> Result<Keeper, String> {
        corridor::start(&install).map_err(|fail| fail.text().to_string())?;
        let door = Real { model: Mutex::new(None) };
        Ok(Keeper::with(Box::new(door), reserve, install, models, log))
    }

    fn with(door: Box<dyn Door>, reserve: Reserve, install: PathBuf, models: Models, log: Log) -> Keeper {
        Keeper { door, reserve, install, models, still: STILL, log }
    }

    /// Must not touch the card: on a full one not even CUDA's context fits, and `mem_get_info` makes it.
    fn hold(&self, job: &Job, need_gb: f64) {
        let held = self.door.card().and_then(|card| {
            let share = job.memory_share * card.total_bytes as f64 / GIB;
            self.reserve
                .hold((need_gb + plan::CONTEXT_GB).min(share), &card.pci)
                .map_err(|error| Fail::Broke(error.to_string()))
        });
        if let Err(fail) = held {
            self.log.error(&format!("the room on the card could not be asked for: {}", fail.text()));
        }
    }

    fn withdraw(&self) {
        if let Err(error) = self.reserve.withdraw() {
            self.log.error(&format!("the room on the card could not be given back: {error}"));
        }
    }

    /// What this process may use: free now or its own already, at most the client's share of the card.
    fn budget_gb(&self, job: &Job) -> Result<f64, Fault> {
        let (free, total) = match self.door.free_total() {
            Ok(found) => found,
            Err(fail) if fail.card_full() => return Ok(0.0),
            Err(fail) => return Err(failed(&fail)),
        };
        let own = self.door.reserved().map_err(|fail| failed(&fail))?;
        Ok(((free + own) as f64).min(job.memory_share * total as f64) / GIB)
    }

    fn largest(&self, job: &Job) -> Result<usize, Fault> {
        let budget = self.budget_gb(job)?;
        Ok(plan::largest_window(budget, job.height as usize, job.width as usize, job.frames as usize))
    }

    /// The model from the card into RAM; the room stays asked for, the next job may be a moment away.
    fn unload_groups(&self) {
        if let Err(fail) = self.door.to_ram() {
            self.log.error(&format!("the model could not leave the card: {}", fail.text()));
        }
    }

    fn forget(&self) {
        if let Err(fail) = self.door.forget() {
            self.log.error(&format!("the model could not be dropped: {}", fail.text()));
        }
    }

    /// One run of the loop over `frames`, each key to `give`.
    fn run(
        &self,
        job: &Job,
        window: usize,
        frames: &mut dyn Iterator<Item = Result<Plate, Fault>>,
        give: served::Give,
        clip: Option<&Clip>,
        residence: Residence,
    ) -> Result<(), Ended> {
        let run = Run {
            frames: job.frames as usize,
            height: job.height as usize,
            width: job.width as usize,
            window,
        };
        let mut served = Served::new(job, frames, give, clip, residence);
        let went = catch_unwind(AssertUnwindSafe(|| self.door.go(&run, &mut served)));
        let fail = match went {
            Ok(Ok(())) => return Ok(()),
            Ok(Err(Stop::Source)) => {
                let fault = served.fault.take().unwrap_or(Fault::Cancelled);
                return Err(Ended::Fault(fault));
            }
            Ok(Err(Stop::Fail(fail))) => fail,
            Err(payload) => Fail::of_panic(payload),
        };
        if matches!(fail, Fail::NoRoom(_)) {
            return Err(Ended::NoRoom);
        }
        Err(Ended::Fault(failed(&fail)))
    }
}

impl Keyer for Keeper {
    fn loaded(&self) -> bool {
        self.door.loaded()
    }

    fn load(&self, still: &dyn Fn() -> Result<(), Fault>) -> Result<(), Fault> {
        fetch_models(&self.models, self.still, &self.log, still)?;
        if let Err(fail) = self.door.load(&self.install) {
            if !fail.card_full() {
                return Err(failed(&fail));
            }
            // only now: the error itself held what was loaded so far
            drop(fail);
            self.forget();
            return Err(Refused::new(link::MEMORY, "the card has no room for the model").into());
        }
        self.unload_groups();
        Ok(())
    }

    /// Room for one frame, or for the window a clip would like.
    fn claim(&self, job: &Job) {
        if job.frames == 1 {
            return self.hold(job, frame_gb(job));
        }
        self.hold(job, window_gb(job, job.window as usize));
    }

    fn frame(&self, job: &Job, pixels: &[u8]) -> Result<Vec<u8>, Fault> {
        let resident = !job.low_memory
            && plan::frame_need_gb(job.height as usize, job.width as usize) <= self.budget_gb(job)?;
        let tries: &[Residence] = if resident { &[Residence::Whole, Residence::Groups] } else { &[Residence::Groups] };
        for residence in tries {
            let mut answer = None;
            let mut give = |_: usize, key: Vec<u8>| {
                answer = Some(key);
                Ok(())
            };
            let plate = Plate { head: Head::new(), pixels: pixels.to_vec() };
            let mut once = std::iter::once(Ok(plate));
            match self.run(job, 1, &mut once, &mut give, None, *residence) {
                Ok(()) => return answer.ok_or_else(|| Fault::Failed("no key came out".into())),
                Err(Ended::Fault(fault)) => return Err(fault),
                Err(Ended::NoRoom) => self.unload_groups(),
            }
            if *residence == Residence::Groups {
                return Err(Refused::new(link::MEMORY, "the card has no room for this frame").into());
            }
        }
        Err(Fault::Failed("no way to key the frame".into()))
    }

    fn clip(
        &self,
        job: &Job,
        frames: &mut dyn Iterator<Item = Result<Plate, Fault>>,
        clip: &Clip,
    ) -> Result<(), Fault> {
        // it tries even when the estimate says no
        let window = plan::MIN_WINDOW.max((job.window as usize).min(self.largest(job)?));
        self.hold(job, window_gb(job, window));
        clip.started(window as u64);
        let mut after = frame_gb(job);
        let mut give = |frame: usize, key: Vec<u8>| clip.give(Value::from(frame), &key);
        let ended = self.run(job, window, frames, &mut give, Some(clip), Residence::Groups);
        let result = match ended {
            Ok(()) => Ok(()),
            Err(Ended::Fault(fault)) => Err(fault),
            Err(Ended::NoRoom) => {
                self.unload_groups();
                // the client may try again, and others make room until then
                after = window_gb(job, job.window as usize);
                Err(Refused::new(link::MEMORY, "the card has no room for this clip").into())
            }
        };
        self.hold(job, after);
        result
    }

    fn estimate(&self, job: &Job) -> Result<Head, Fault> {
        let mut found = Head::new();
        found.insert("need_gb".into(), Value::from(window_gb(job, job.window as usize)));
        found.insert("free_gb".into(), Value::from(self.budget_gb(job)?));
        found.insert("window".into(), Value::from(self.largest(job)?));
        Ok(found)
    }

    fn park(&self) {
        self.withdraw();
        self.unload_groups();
    }

    fn unload(&self) {
        self.withdraw();
        self.forget();
    }
}
