//! Who gets the keying model when. No torch: the keyer comes from outside (`keeper.rs`), so tests give their own.
//!
//! ```text
//! connection threads ──► queue ──► one worker thread ──► keyer (the card)
//!              └─ release: the queue is refused, the running job ends, the model goes
//! ```
//!
//! One job runs at a time, in the order asked. A frame is a preview: it is refused while a clip runs, and a newer
//! one of the same client takes the place of one that has not begun.

#[cfg(test)]
mod checks;
#[cfg(test)]
mod harness;
mod task;
#[cfg(test)]
mod tests;

use std::any::Any;
use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::Value;

pub use self::task::Plate;
use self::task::{HUNG_UP, OVER, PlatesOf, Task};
use crate::journal::Log;
use crate::link::{self, Head, Job, Link, Refused};

/// Frames of a clip waiting here.
const READ_AHEAD: usize = 8;
/// Without a job: the card's memory goes back, the model waits in RAM.
const PARK_AFTER_S: f64 = 300.0;
/// Without a job: the service ends.
const END_AFTER_S: f64 = 1800.0;
/// After the last client hung up: the service ends; some programs connect anew for every job.
const LEFT_AFTER_S: f64 = 10.0;
/// After a release nobody gets the card: the one who asked takes the lock.
const QUIET_S: f64 = 5.0;
/// How often a blocked thread looks whether its job was stopped.
const LOOK: Duration = Duration::from_millis(200);
/// Characters of a failure's trace that go to the client: its end.
const TEXT_LIMIT: usize = 2000;
const HELD_TEXT: &str = "the card is kept for another program";
/// Deep JSON in a head, which the parser reads recursively (see `link.rs`), needs room.
const CONNECTION_STACK: usize = 16 << 20;

/// Why a job stopped before its end.
#[derive(Debug)]
pub enum Fault {
    /// The client hung up or asked for it, or another program wants the card.
    Cancelled,
    Refused(Refused),
    /// Anything else: its text is the end of the trace for the client.
    Failed(String),
}

impl From<Refused> for Fault {
    fn from(refused: Refused) -> Fault {
        Fault::Refused(refused)
    }
}

/// What does the work; jobs and pixels were checked. `frame` and `clip` fail with Refused, or Cancelled when
/// `check` does.
pub trait Keyer: Send + Sync {
    /// The model is in memory.
    fn loaded(&self) -> bool;

    /// Into memory; asked before a job when it is not `loaded`. `still` goes on telling the client, or fails with
    /// Cancelled.
    fn load(&self, still: &dyn Fn() -> Result<(), Fault>) -> Result<(), Fault>;

    /// Asks other programs to leave the job its room on the card; before `load`. Holds until `park` or `drop`.
    fn claim(&self, job: &Job);

    /// The key of one frame.
    fn frame(&self, job: &Job, pixels: &[u8]) -> Result<Vec<u8>, Fault>;

    /// Takes the clip's frames as they come, hands each key to `clip.give`.
    fn clip(
        &self,
        job: &Job,
        frames: &mut dyn Iterator<Item = Result<Plate, Fault>>,
        clip: &Clip,
    ) -> Result<(), Fault>;

    /// What a clip needs on the card.
    fn estimate(&self, job: &Job) -> Result<Head, Fault>;

    /// Off the card, quickly back.
    fn park(&self);

    /// Off the card and out of RAM. (`drop` in the Python Protocol; a method of that name is shadowed by `Arc`'s.)
    fn unload(&self);
}

/// What a keyer sees of the clip it keys.
pub struct Clip<'a> {
    task: &'a Task,
}

impl Clip<'_> {
    pub fn started(&self, window: u64) {
        let mut more = Head::new();
        more.insert("window".into(), Value::from(window));
        self.task.answer(link::STARTED, &[], more);
    }

    pub fn give(&self, frame: Value, pixels: &[u8]) -> Result<(), Fault> {
        let mut more = Head::new();
        more.insert("frame".into(), frame);
        self.task.answer(link::FRAME, pixels, more);
        self.check()
    }

    pub fn check(&self) -> Result<(), Fault> {
        self.task.check()
    }
}

/// Who may use the card: a file in the service's folder, locked with flock. The kernel frees it after a crash.
///
/// The service holds it shared while its model is on the card. A program that needs the card for itself asks for
/// `release` and then tries the exclusive lock, again and again until it has it.
pub struct CardLock {
    file: File,
    held: bool,
}

impl CardLock {
    pub fn new(path: &Path) -> io::Result<CardLock> {
        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        Ok(CardLock { file, held: false })
    }

    fn take(&mut self) -> bool {
        if self.held {
            return true;
        }
        self.held =
            unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) } == 0;
        self.held
    }

    fn free(&mut self) {
        unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_UN) };
        self.held = false;
    }
}

/// How long the service waits for what; the tests shorten them.
#[derive(Clone, Copy)]
pub struct Times {
    pub park_after: f64,
    pub end_after: f64,
    pub quiet: f64,
    pub left_after: f64,
    pub send_wait: f64,
}

impl Default for Times {
    fn default() -> Times {
        Times {
            park_after: PARK_AFTER_S,
            end_after: END_AFTER_S,
            quiet: QUIET_S,
            left_after: LEFT_AFTER_S,
            send_wait: link::SEND_WAIT_S,
        }
    }
}

/// What `_turn` guards in the Python service: who has the card.
struct State {
    card: CardLock,
    waiting: VecDeque<Arc<Task>>,
    running: Option<Arc<Task>>,
    /// Who waits for the card; nobody slips in before them.
    releasing: Vec<Arc<Task>>,
    quiet_until: Option<Instant>,
    /// No more jobs.
    ending: bool,
    /// The worker stops.
    ended: bool,
    last_use: Instant,
    /// Connected now.
    clients: usize,
    /// When the last one hung up; None while one is there or before the first.
    left_at: Option<Instant>,
}

/// A refusal: its reason and its text.
type Refusal = (&'static str, String);

/// The panic's message, for the client: a keyer that panics is a keyer that failed.
fn panic_text(panic: Box<dyn Any + Send>) -> String {
    let text = panic.downcast_ref::<&str>().map(|text| text.to_string());
    text.or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a panic".to_string())
}

/// The end of a text: its last `limit` characters.
fn last_chars(text: &str, limit: usize) -> String {
    let count = text.chars().count();
    text.chars().skip(count.saturating_sub(limit)).collect()
}

/// Python's `repr` of a string: `'it'`, or `"it's"` when only that quote is in it.
fn repr_text(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(quote);
    for letter in text.chars() {
        match letter {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other if other == quote => out.extend(['\\', other]),
            other => out.push(other),
        }
    }
    out.push(quote);
    out
}

/// Python's `repr` of what a client sent as its question, for the text of a refusal.
fn repr(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => "None".into(),
        Some(Value::Bool(flag)) => if *flag { "True" } else { "False" }.into(),
        Some(Value::String(text)) => repr_text(text),
        Some(Value::Array(items)) => {
            let items: Vec<String> = items.iter().map(|item| repr(Some(item))).collect();
            format!("[{}]", items.join(", "))
        }
        Some(Value::Object(fields)) => {
            let fields: Vec<String> = fields
                .iter()
                .map(|(name, item)| {
                    format!(
                        "{}: {}",
                        repr(Some(&Value::from(name.as_str()))),
                        repr(Some(item))
                    )
                })
                .collect();
            format!("{{{}}}", fields.join(", "))
        }
        Some(number) => number.to_string(),
    }
}

/// `_turn` guards who has the card. Nothing is sent to a client while it is held: a slow one would stop all others.
pub struct Service {
    keyer: Arc<dyn Keyer>,
    hello: Head,
    times: Times,
    log: Log,
    turn: Mutex<State>,
    changed: Condvar,
}

impl Service {
    pub fn new(
        keyer: Arc<dyn Keyer>,
        hello: Head,
        card: CardLock,
        times: Times,
        log: Log,
    ) -> Arc<Service> {
        let state = State {
            card,
            waiting: VecDeque::new(),
            running: None,
            releasing: Vec::new(),
            quiet_until: None,
            ending: false,
            ended: false,
            last_use: Instant::now(),
            clients: 0,
            left_at: None,
        };
        Arc::new(Service {
            keyer,
            hello,
            times,
            log,
            turn: Mutex::new(state),
            changed: Condvar::new(),
        })
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.turn.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Serves until there was no job for long, or all clients have left.
    pub fn run(self: &Arc<Self>, listener: UnixListener) {
        let service = Arc::clone(self);
        thread::spawn(move || service.accept(&listener));
        self.work();
    }

    // --- connection threads ---

    fn accept(self: &Arc<Self>, listener: &UnixListener) {
        loop {
            let Ok((sock, _)) = listener.accept() else {
                return;
            };
            self.spawn_serve(sock);
        }
    }

    fn spawn_serve(self: &Arc<Self>, sock: UnixStream) {
        let Ok(client) = Link::new(sock, self.times.send_wait) else {
            return;
        };
        let service = Arc::clone(self);
        let built = thread::Builder::new()
            .stack_size(CONNECTION_STACK)
            .spawn(move || service.serve(Arc::new(client)));
        if let Err(error) = built {
            self.log.error(&format!("no thread for a client: {error}"));
        }
    }

    fn serve(self: &Arc<Self>, client: Arc<Link>) {
        {
            let mut state = self.lock();
            if state.ending {
                // without a hello: the client starts the next service
                return client.close();
            }
            state.clients += 1;
            state.left_at = None;
        }
        // an error is a hang-up in the middle of a message: the same as hung up
        let _ = self.talk(&client);
        self.leave(&client);
        client.close();
    }

    fn talk(self: &Arc<Self>, client: &Arc<Link>) -> io::Result<()> {
        client.send(&self.hello, &[])?;
        let mut clip: Option<Arc<Task>> = None;
        while let Some((head, pixels)) = client.receive()? {
            if head.contains_key("plate") {
                if let Some(task) = &clip {
                    task.feed(Plate { head, pixels })?;
                }
                continue;
            }
            let task = Arc::new(Task::new(
                Arc::clone(client),
                head,
                pixels,
                self.log.clone(),
            ));
            if task.is_clip() {
                clip = Some(Arc::clone(&task));
            }
            self.take(task)?;
        }
        Ok(())
    }

    fn take(self: &Arc<Self>, task: Arc<Task>) -> io::Result<()> {
        let ask = task.head.get("ask");
        match ask.and_then(Value::as_str) {
            Some(link::ASK_FRAME | link::ASK_CLIP) => return self.enqueue(task),
            Some(link::ASK_RELEASE) => self.release(task),
            Some(link::ASK_PARK) => self.park(&task),
            Some(link::ASK_ESTIMATE) => self.estimate(&task),
            Some(link::ASK_CANCEL) => self.cancel(&task),
            Some(link::ASK_END) => self.end(&task),
            _ => task.refuse(link::BAD, &format!("nothing known about {}", repr(ask))),
        }
        Ok(())
    }

    fn enqueue(&self, task: Arc<Task>) -> io::Result<()> {
        let wrong = task
            .read()
            .err()
            .map(|error| self.why(Fault::Refused(error)));
        let mut dropped = Vec::new();
        let refusal = {
            let mut state = self.lock();
            if state.ending {
                // hung up: the client starts the next one
                return Err(io::Error::new(
                    io::ErrorKind::ConnectionAborted,
                    "the service ends",
                ));
            }
            let refusal = wrong.or_else(|| self.against(&mut state, &task));
            if refusal.is_none() {
                if !task.is_clip() {
                    let same =
                        |other: &Task| Arc::ptr_eq(&other.link, &task.link) && !other.is_clip();
                    dropped = Self::take_out(&mut state, same, link::DROPPED);
                }
                state.waiting.push_back(Arc::clone(&task));
                self.changed.notify_all();
            }
            refusal
        };
        if let Some((reason, text)) = refusal {
            task.stop(reason);
            task.refuse(reason, &text);
        }
        for old in dropped {
            old.refuse(link::DROPPED, "a newer frame was asked for");
        }
        Ok(())
    }

    /// Why the job is not taken. Call with `turn`.
    fn against(&self, state: &mut State, task: &Task) -> Option<Refusal> {
        if !Self::may_use(state) {
            return Some((link::HELD, HELD_TEXT.into()));
        }
        // a job, unlike an estimate
        state.last_use = Instant::now();
        let others = state.running.iter().chain(state.waiting.iter());
        if !task.is_clip() && others.into_iter().any(|other| other.is_clip()) {
            return Some((link::BUSY, "a clip is being keyed".into()));
        }
        None
    }

    /// Removes waiting jobs, ended. Call with `turn`, refuse them after it.
    fn take_out(
        state: &mut State,
        which: impl Fn(&Task) -> bool,
        why: &'static str,
    ) -> Vec<Arc<Task>> {
        let (found, kept): (Vec<Arc<Task>>, Vec<Arc<Task>>) =
            state.waiting.drain(..).partition(|task| which(task));
        state.waiting = kept.into();
        for task in &found {
            task.end(why);
        }
        found
    }

    /// Whether the card is kept for who asked for its release. Call with `turn`.
    fn kept(state: &State) -> bool {
        !state.releasing.is_empty()
            || state
                .quiet_until
                .is_some_and(|until| Instant::now() < until)
    }

    /// Whether this service has the card or gets it now. Call with `turn`.
    fn may_use(state: &mut State) -> bool {
        !Self::kept(state) && state.card.take()
    }

    /// Refuses what waits, stops what runs if asked to; the rest in a thread, as this one has plates to read.
    fn release(self: &Arc<Self>, task: Arc<Task>) {
        let refused = {
            let mut state = self.lock();
            state.releasing.push(Arc::clone(&task));
            let refused = Self::take_out(&mut state, |_| true, link::HELD);
            if let Some(running) = &state.running
                && link::truthy(task.head.get("stop"))
            {
                running.stop(link::HELD);
            }
            refused
        };
        // each on its own: a client that does not read must not hold up the release
        for other in refused {
            thread::spawn(move || other.refuse(link::HELD, HELD_TEXT));
        }
        let service = Arc::clone(self);
        thread::spawn(move || service.empty(&task));
    }

    /// Waits for what runs, empties the card, then answers; gives up when the one who asked does.
    fn empty(&self, task: &Arc<Task>) {
        {
            let state = self.lock();
            let waiting = |state: &mut State| state.running.is_some() && task.ended().is_none();
            let mut state = self
                .changed
                .wait_while(state, waiting)
                .unwrap_or_else(PoisonError::into_inner);
            state.releasing.retain(|other| !Arc::ptr_eq(other, task));
            if task.ended().is_none() {
                self.keyer.unload();
                state.card.free();
                state.quiet_until =
                    Some(Instant::now() + Duration::from_secs_f64(self.times.quiet));
                self.log.info("the card was released for another program");
            }
        }
        if task.ended().is_some() {
            return task.tell_end();
        }
        task.tell(link::DONE);
    }

    /// Call with `turn`.
    fn has_work(state: &State) -> bool {
        state.running.is_some() || !state.waiting.is_empty() || !state.releasing.is_empty()
    }

    /// The model waits in RAM. Call with `turn`, while nothing runs.
    fn leave_card(&self, state: &mut State) {
        self.keyer.park();
        state.card.free();
    }

    /// Leaves the card at once unless there is work; the next job brings the model back.
    fn park(&self, task: &Task) {
        let busy = {
            let mut state = self.lock();
            let busy = Self::has_work(&state);
            if !busy && state.card.held {
                self.leave_card(&mut state);
                self.log.info("the model left the card for another program");
            }
            busy
        };
        if busy {
            return task.refuse(link::BUSY, "a job waits or runs");
        }
        task.tell(link::DONE);
    }

    /// Ends the client's job of that id; one that runs is answered when it has stopped.
    fn cancel(&self, task: &Task) {
        let meant = |other: &Task| {
            Arc::ptr_eq(&other.link, &task.link) && other.head.get("id") == task.head.get("id")
        };
        let stopped = {
            let mut state = self.lock();
            let stopped = Self::take_out(&mut state, meant, link::CANCELLED);
            self.stop(&state, meant, link::CANCELLED);
            stopped
        };
        for other in stopped {
            other.tell_end();
        }
    }

    /// Stops the running job and waiting releases. Call with `turn`.
    fn stop(&self, state: &State, which: impl Fn(&Task) -> bool, why: &'static str) {
        for task in state.running.iter().chain(state.releasing.iter()) {
            if which(task) {
                task.stop(why);
            }
        }
        self.changed.notify_all();
    }

    /// Ends the service unless it has work: nobody's job is taken away.
    fn end(&self, task: &Task) {
        let busy = {
            let mut state = self.lock();
            let busy = Self::has_work(&state);
            state.ending = state.ending || !busy;
            busy
        };
        if busy {
            return task.refuse(link::BUSY, "a job waits or runs");
        }
        task.tell(link::DONE);
        // only now: the process ends with the worker
        self.lock().ended = true;
        self.changed.notify_all();
    }

    fn estimate(&self, task: &Task) {
        if let Err(error) = task.read() {
            let (reason, text) = self.why(Fault::Refused(error));
            return task.refuse(reason, &text);
        }
        let found = {
            let mut state = self.lock();
            let had = state.card.held;
            let found = self.found(&mut state, task);
            if !had {
                // nothing was put on the card
                state.card.free();
            }
            found
        };
        match found {
            Ok(found) => {
                task.answer(link::DONE, &[], found);
            }
            Err((reason, text)) => task.refuse(reason, &text),
        }
    }

    /// What the keyer says of the job, or why not. Call with `turn`.
    fn found(&self, state: &mut State, task: &Task) -> Result<Head, Refusal> {
        if !Self::may_use(state) {
            return Err((link::HELD, HELD_TEXT.into()));
        }
        // a panic is a keyer that failed, as in a job: caught here, before it poisons `turn`
        let found = catch_unwind(AssertUnwindSafe(|| self.keyer.estimate(task.job())));
        let found = found.unwrap_or_else(|panic| Err(Fault::Failed(panic_text(panic))));
        found.map_err(|error| self.why(error))
    }

    fn leave(&self, client: &Arc<Link>) {
        let left = {
            let mut state = self.lock();
            let from_it = |task: &Task| Arc::ptr_eq(&task.link, client);
            let left = Self::take_out(&mut state, from_it, HUNG_UP);
            state.clients -= 1;
            if state.clients == 0 {
                state.left_at = Some(Instant::now());
            }
            // wakes the worker, too
            self.stop(&state, from_it, HUNG_UP);
            left
        };
        for task in left {
            task.note(&format!("{HUNG_UP} before its turn"));
        }
    }

    /// Reason and text of the refusal for what a keyer raised.
    fn why(&self, fault: Fault) -> Refusal {
        match fault {
            Fault::Refused(refused) => (refused.reason, refused.text),
            Fault::Cancelled => (link::FAILED, "cancelled".into()),
            Fault::Failed(text) => {
                self.log.error(&format!("a job failed\n{text}"));
                (link::FAILED, last_chars(text.trim(), TEXT_LIMIT))
            }
        }
    }

    // --- the worker ---

    fn work(&self) {
        while let Some(task) = self.next() {
            self.run_job(&task);
            let mut state = self.lock();
            state.running = None;
            state.last_use = Instant::now();
            self.changed.notify_all();
        }
    }

    /// The next job; parks the model and leaves the card while there is none. None: no job for long, or all
    /// clients have left.
    fn next(&self) -> Option<Arc<Task>> {
        let mut state = self.lock();
        while state.waiting.is_empty() {
            let now = Instant::now();
            let idle = now.duration_since(state.last_use).as_secs_f64();
            let alone = state
                .left_at
                .is_some_and(|at| now.duration_since(at).as_secs_f64() >= self.times.left_after);
            if state.card.held && !alone && idle >= self.times.park_after {
                self.leave_card(&mut state);
                self.log.info("no job for long: the model left the card");
            }
            if state.ended || alone || idle >= self.times.end_after {
                // the end of the process empties the card and frees its lock
                state.ending = true;
                return None;
            }
            let mut wait = if state.card.held {
                self.times.park_after
            } else {
                self.times.end_after
            } - idle;
            if let Some(at) = state.left_at {
                wait = wait.min(self.times.left_after - now.duration_since(at).as_secs_f64());
            }
            let wait = Duration::from_secs_f64(wait.max(0.0));
            state = self
                .changed
                .wait_timeout(state, wait)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        let task = state.waiting.pop_front()?;
        state.running = Some(Arc::clone(&task));
        Some(task)
    }

    fn run_job(&self, task: &Task) {
        task.note("begins");
        let done = catch_unwind(AssertUnwindSafe(|| self.do_job(task)));
        let done = done.unwrap_or_else(|panic| Err(Fault::Failed(panic_text(panic))));
        match done {
            Ok(()) => {}
            Err(Fault::Cancelled) => task.tell_end(),
            Err(error) => {
                let (reason, text) = self.why(error);
                task.refuse(reason, &text);
            }
        }
        task.end(OVER);
    }

    fn do_job(&self, task: &Task) -> Result<(), Fault> {
        task.check()?;
        self.keyer.claim(task.job());
        if !self.keyer.loaded() {
            task.loading()?;
            self.keyer.load(&|| task.loading())?;
            self.log.info("the model was loaded");
        }
        let reached = if task.is_clip() {
            let mut plates: PlatesOf = task.plates();
            self.keyer.clip(task.job(), &mut plates, &Clip { task })?;
            task.tell(link::DONE)
        } else {
            let key = self.keyer.frame(task.job(), &task.pixels)?;
            task.check()?;
            task.answer(link::DONE, &key, task.job().used())
        };
        task.note(if reached { "done" } else { HUNG_UP });
        Ok(())
    }
}
