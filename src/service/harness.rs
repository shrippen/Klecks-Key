//! What the tests of the queue share, as `tests/harness.py` of the Python service: the keyer of the tests, the
//! running service and the waits that look into it.

use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::json;

use super::*;
use crate::testing::{PATIENCE, Scratch, until};

pub(super) const BIG_KEY: usize = 30_000_000;
/// 8 MB of pixels: more than the socket holds.
pub(super) const BIG: (u64, u64) = (1024, 1366);
pub(super) const SMALL: (u64, u64) = (1, 1);
pub(super) const PIXEL_BYTES: usize = 6;
pub(super) const QUIET_FOR_TESTS_S: f64 = 0.3;
pub(super) const SHORT_SEND_S: f64 = 0.2;
pub(super) const SECOND: Duration = Duration::from_secs(1);

/// What the greeting of the test service says.
pub(super) fn hello() -> Head {
    obj(json!({"service": link::SERVICE_VERSION, "loop": 1, "commit": "c"}))
}

pub(super) fn estimate() -> Value {
    json!({"ask": "estimate", "id": 1, "height": 1, "width": 1, "frames": 1, "window": 8})
}

pub(super) fn used() -> Value {
    json!({"hint": false, "hint_strength": 0.95})
}

pub(super) fn obj(value: Value) -> Head {
    match value {
        Value::Object(head) => head,
        other => panic!("{other} is no object"),
    }
}

/// `first` with the fields of `more` over or behind it.
pub(super) fn with(first: Value, more: Value) -> Value {
    let mut head = obj(first);
    head.extend(obj(more));
    Value::Object(head)
}

pub(super) fn plate(n: u8) -> Vec<u8> {
    vec![n; PIXEL_BYTES]
}

/// A flag one thread sets and another waits for, as Python's `threading.Event`.
pub(super) struct Event {
    on: Mutex<bool>,
    changed: Condvar,
}

impl Event {
    pub(super) fn new(on: bool) -> Event {
        Event {
            on: Mutex::new(on),
            changed: Condvar::new(),
        }
    }

    pub(super) fn put(&self, on: bool) {
        *self.on.lock().unwrap() = on;
        self.changed.notify_all();
    }

    pub(super) fn set(&self) {
        self.put(true);
    }

    pub(super) fn clear(&self) {
        self.put(false);
    }

    pub(super) fn is_set(&self) -> bool {
        *self.on.lock().unwrap()
    }

    pub(super) fn wait(&self, timeout: Duration) -> bool {
        let on = self.on.lock().unwrap();
        *self
            .changed
            .wait_timeout_while(on, timeout, |on| !*on)
            .unwrap()
            .0
    }

    pub(super) fn wait_for_ever(&self) {
        let on = self.on.lock().unwrap();
        let _on = self.changed.wait_while(on, |on| !*on).unwrap();
    }
}

/// Python's `threading.Semaphore(0)`.
pub(super) struct Ticks {
    count: Mutex<usize>,
    changed: Condvar,
}

impl Ticks {
    pub(super) fn new() -> Ticks {
        Ticks {
            count: Mutex::new(0),
            changed: Condvar::new(),
        }
    }

    pub(super) fn acquire(&self) {
        let count = self.count.lock().unwrap();
        let mut count = self.changed.wait_while(count, |count| *count == 0).unwrap();
        *count -= 1;
    }

    pub(super) fn release(&self) {
        *self.count.lock().unwrap() += 1;
        self.changed.notify_all();
    }
}

pub(super) type Check<'a> = &'a dyn Fn() -> Result<(), Fault>;
pub(super) type LoadFn = dyn Fn(Check) -> Result<(), Fault> + Send + Sync;
pub(super) type FrameFn = dyn Fn(&Job, &[u8]) -> Result<Vec<u8>, Fault> + Send + Sync;
pub(super) type ClipFn = dyn Fn(&Job, &mut dyn Iterator<Item = Result<Plate, Fault>>, &Clip) -> Result<(), Fault>
    + Send
    + Sync;
pub(super) type EstimateFn = dyn Fn(&Job) -> Result<Head, Fault> + Send + Sync;

/// What a test puts in the place of the keyer's own work.
#[derive(Default)]
pub(super) struct Over {
    pub(super) load: Option<Arc<LoadFn>>,
    pub(super) frame: Option<Arc<FrameFn>>,
    pub(super) clip: Option<Arc<ClipFn>>,
    pub(super) estimate: Option<Arc<EstimateFn>>,
}

/// Answers a frame with its own pixels, and notes their first byte; `gate` closed holds the work.
pub(super) struct TestKeyer {
    pub(super) gate: Event,
    pub(super) began: Event,
    pub(super) log: Mutex<Vec<String>>,
    pub(super) loaded: AtomicBool,
    pub(super) claimed: Mutex<Vec<String>>,
    pub(super) over: Mutex<Over>,
}

impl TestKeyer {
    pub(super) fn new() -> TestKeyer {
        TestKeyer {
            gate: Event::new(true),
            began: Event::new(false),
            log: Mutex::new(Vec::new()),
            loaded: AtomicBool::new(false),
            claimed: Mutex::new(Vec::new()),
            over: Mutex::new(Over::default()),
        }
    }

    pub(super) fn hold(&self, check: Check) -> Result<(), Fault> {
        self.loaded.store(true, Ordering::SeqCst);
        self.began.set();
        while !self.gate.wait(Duration::from_millis(10)) {
            check()?;
        }
        Ok(())
    }

    pub(super) fn log(&self) -> Vec<String> {
        self.log.lock().unwrap().clone()
    }

    pub(super) fn note(&self, text: impl Into<String>) {
        self.log.lock().unwrap().push(text.into());
    }

    pub(super) fn claimed(&self) -> Vec<String> {
        self.claimed.lock().unwrap().clone()
    }

    pub(super) fn set_loaded(&self) {
        self.loaded.store(true, Ordering::SeqCst);
    }
}

impl Keyer for TestKeyer {
    fn loaded(&self) -> bool {
        self.loaded.load(Ordering::SeqCst)
    }

    fn load(&self, still: Check) -> Result<(), Fault> {
        let over = self.over.lock().unwrap().load.clone();
        if let Some(over) = over {
            return over(still);
        }
        self.set_loaded();
        Ok(())
    }

    fn claim(&self, job: &Job) {
        self.claimed.lock().unwrap().push(job.width.to_string());
    }

    fn frame(&self, job: &Job, pixels: &[u8]) -> Result<Vec<u8>, Fault> {
        let over = self.over.lock().unwrap().frame.clone();
        if let Some(over) = over {
            return over(job, pixels);
        }
        self.hold(&|| Ok(()))?;
        self.note(format!("frame {}", pixels[0]));
        Ok(pixels.to_vec())
    }

    fn clip(
        &self,
        job: &Job,
        frames: &mut dyn Iterator<Item = Result<Plate, Fault>>,
        clip: &Clip,
    ) -> Result<(), Fault> {
        let over = self.over.lock().unwrap().clip.clone();
        if let Some(over) = over {
            return over(job, frames, clip);
        }
        self.set_loaded();
        clip.started(job.window);
        for plate in frames {
            let plate = plate?;
            self.hold(&|| clip.check())?;
            clip.give(plate.head["plate"].clone(), &plate.pixels)?;
        }
        Ok(())
    }

    fn estimate(&self, job: &Job) -> Result<Head, Fault> {
        let over = self.over.lock().unwrap().estimate.clone();
        if let Some(over) = over {
            return over(job);
        }
        Ok(obj(
            json!({"need_gb": 1.0, "free_gb": 2.0, "window": job.window}),
        ))
    }

    fn park(&self) {
        self.note("park");
    }

    fn unload(&self) {
        self.note("drop");
        self.loaded.store(false, Ordering::SeqCst);
    }
}

/// Whether the wait is for a release that is there, or for none.
#[derive(Clone, Copy)]
pub(super) enum Releasing {
    Yes,
    No,
}

/// How many plates of a clip the test sends after its head.
#[derive(Clone, Copy)]
pub(super) enum Sent {
    All,
    Only(u64),
}

/// Whether a clip is already running when the test goes on.
#[derive(Clone, Copy)]
pub(super) enum Runs {
    Yes,
    No,
}

/// Whether the client of a test ends by hanging up, or by cancelling.
#[derive(Clone, Copy)]
pub(super) enum Ends {
    HangsUp,
    Cancels,
}

pub(super) struct Running {
    pub(super) keyer: Arc<TestKeyer>,
    pub(super) service: Arc<Service>,
    pub(super) log: Log,
    pub(super) path: PathBuf,
    pub(super) lock: PathBuf,
    pub(super) thread: thread::JoinHandle<()>,
    _scratch: Scratch,
}

impl Running {
    pub(super) fn new() -> Running {
        Running::with(Times {
            quiet: QUIET_FOR_TESTS_S,
            ..Times::default()
        })
    }

    pub(super) fn with(times: Times) -> Running {
        let scratch = Scratch::new();
        let path = scratch.path().join("s");
        let lock = scratch.path().join("card.lock");
        let listener = UnixListener::bind(&path).unwrap();
        let keyer = Arc::new(TestKeyer::new());
        let log = Log::new().memory();
        let service = Service::new(
            keyer.clone(),
            hello(),
            CardLock::new(&lock).unwrap(),
            times,
            log.clone(),
        );
        let running = Arc::clone(&service);
        let thread = thread::spawn(move || running.run(listener));
        Running {
            keyer,
            service,
            log,
            path,
            lock,
            thread,
            _scratch: scratch,
        }
    }

    /// With the times of the test overridden: `Running::times(|times| times.park_after = 0.1)`.
    pub(super) fn times(change: impl FnOnce(&mut Times)) -> Running {
        let mut times = Times {
            quiet: QUIET_FOR_TESTS_S,
            ..Times::default()
        };
        change(&mut times);
        Running::with(times)
    }

    pub(super) fn client(&self) -> Arc<Link> {
        let client = connect(&self.path);
        assert_eq!(head(&client), Value::Object(hello()));
        client
    }

    /// The raw stream of a client, too, for what a Link cannot send.
    pub(super) fn raw_client(&self) -> (Arc<Link>, UnixStream) {
        let sock = UnixStream::connect(&self.path).unwrap();
        sock.set_read_timeout(Some(PATIENCE)).unwrap();
        let raw = sock.try_clone().unwrap();
        let client = Arc::new(Link::new(sock, link::SEND_WAIT_S).unwrap());
        assert_eq!(head(&client), Value::Object(hello()));
        (client, raw)
    }

    pub(super) fn said(&self) -> String {
        self.log.said()
    }

    pub(super) fn alive(&self) -> bool {
        !self.thread.is_finished()
    }

    pub(super) fn wait_ended(&self) {
        until(|| self.thread.is_finished());
    }

    pub(super) fn wait_waiting(&self, count: usize) {
        until(|| self.service.lock().waiting.len() == count);
    }

    pub(super) fn wait_idle(&self) {
        until(|| self.service.lock().running.is_none());
    }

    pub(super) fn wait_stopped(&self) {
        until(|| {
            self.service
                .lock()
                .running
                .as_ref()
                .is_some_and(|task| task.ended().is_some())
        });
    }

    pub(super) fn wait_releasing(&self, releasing: Releasing) {
        let wanted = matches!(releasing, Releasing::Yes);
        until(|| !self.service.lock().releasing.is_empty() == wanted);
    }

    /// The running clip holds `count` plates not yet keyed.
    pub(super) fn wait_plates(&self, count: usize) {
        until(|| {
            self.service
                .lock()
                .running
                .as_ref()
                .is_some_and(|task| task.plates.len() == count)
        });
    }

    pub(super) fn wait_plates_full(&self) {
        until(|| {
            self.service
                .lock()
                .running
                .as_ref()
                .is_some_and(|task| task.plates.is_full())
        });
    }

    /// A clip, running or waiting, whose plates fill the queue.
    pub(super) fn wait_clip_backed_up(&self) {
        until(|| self.tasks().iter().any(|task| task.plates.is_full()));
    }

    pub(super) fn wait_no_clip(&self) {
        until(|| !self.tasks().iter().any(|task| task.is_clip()));
    }

    pub(super) fn running_job(&self) -> Arc<Task> {
        self.service
            .lock()
            .running
            .clone()
            .expect("a job that runs")
    }

    pub(super) fn tasks(&self) -> Vec<Arc<Task>> {
        let state = self.service.lock();
        state
            .running
            .iter()
            .chain(state.waiting.iter())
            .cloned()
            .collect()
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        self.keyer.gate.set();
    }
}

/// As a program does: over the socket, with the greeting still to read.
pub(super) fn connect(path: &Path) -> Arc<Link> {
    let sock = UnixStream::connect(path).unwrap();
    sock.set_read_timeout(Some(PATIENCE)).unwrap();
    Arc::new(Link::new(sock, link::SEND_WAIT_S).unwrap())
}

pub(super) fn head(client: &Link) -> Value {
    Value::Object(client.receive().unwrap().expect("a message").0)
}

pub(super) fn message(client: &Link) -> (Value, Vec<u8>) {
    let (head, pixels) = client.receive().unwrap().expect("a message");
    (Value::Object(head), pixels)
}

/// The next one that is not the notice of a load.
pub(super) fn answer(client: &Link) -> (Value, Vec<u8>) {
    let found = message(client);
    if found.0["status"] == "loading" {
        message(client)
    } else {
        found
    }
}

pub(super) fn statuses(client: &Link, count: usize) -> Vec<String> {
    (0..count)
        .map(|_| {
            head(client)["status"]
                .as_str()
                .unwrap_or_default()
                .to_string()
        })
        .collect()
}

pub(super) fn say(client: &Link, value: Value) {
    client.send(&obj(value), &[]).unwrap();
}

pub(super) fn try_frame(
    client: &Link,
    number: u8,
    (height, width): (u64, u64),
    more: Value,
) -> io::Result<()> {
    let head = with(
        json!({"ask": "frame", "id": number, "height": height, "width": width}),
        more,
    );
    client.send(
        &obj(head),
        &vec![number; PIXEL_BYTES * (height * width) as usize],
    )
}

pub(super) fn ask_frame(client: &Link, number: u8) {
    try_frame(client, number, SMALL, json!({})).unwrap();
}

pub(super) fn ask_frame_with(client: &Link, number: u8, size: (u64, u64), more: Value) {
    try_frame(client, number, size, more).unwrap();
}

pub(super) fn ask_clip(client: &Link, frames: u64, sent: Sent) {
    say(
        client,
        json!({"ask": "clip", "id": 7, "height": 1, "width": 1, "frames": frames, "window": 4}),
    );
    let sent = match sent {
        Sent::All => frames,
        Sent::Only(count) => count,
    };
    for n in 0..sent {
        client
            .send(&obj(json!({"plate": n})), &plate(n as u8))
            .unwrap();
    }
}

pub(super) fn take(lock: &File) -> bool {
    unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) == 0 }
}

pub(super) fn after_begins(said: &str) -> &str {
    said.rsplit_once("begins").map_or("", |(_, rest)| rest)
}

pub(super) fn on_frame(
    running: &Running,
    work: impl Fn(&Job, &[u8]) -> Result<Vec<u8>, Fault> + Send + Sync + 'static,
) {
    running.keyer.over.lock().unwrap().frame = Some(Arc::new(work));
}

pub(super) fn on_clip<F>(running: &Running, work: F)
where
    F: Fn(&Job, &mut dyn Iterator<Item = Result<Plate, Fault>>, &Clip) -> Result<(), Fault>
        + Send
        + Sync
        + 'static,
{
    running.keyer.over.lock().unwrap().clip = Some(Arc::new(work));
}
