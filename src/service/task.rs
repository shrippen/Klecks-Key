//! A job a client waits for, and the plates of a clip that wait for the keyer.

use std::collections::VecDeque;
use std::io;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use serde_json::Value;

use super::{Fault, LOOK, READ_AHEAD};
use crate::journal::Log;
use crate::link::{self, Head, Hint, Job, Link, Refused, truthy};

/// Characters of a refusal's text that the log keeps: its last line, cut.
const REASON_LIMIT: usize = 200;
/// What the log says of a job, if it is a number.
const SAID: [&str; 5] = ["id", "width", "height", "frames", "window"];
/// No number of a job is above it.
const SAID_LIMIT: f64 = 1_000_000.0;
pub const HUNG_UP: &str = "its client hung up";
/// It was answered.
pub const OVER: &str = "over";
/// Digits a number of the log has, as Python's `:g`.
const SIGNIFICANT: usize = 6;
const SMALLEST_EXPONENT: i32 = -4;

/// One frame of a clip as it came: its head and its pixels.
pub struct Plate {
    pub head: Head,
    pub pixels: Vec<u8>,
}

/// The plates of one clip that wait for the keyer: at most READ_AHEAD, the connection's thread waits for room.
pub struct Plates {
    queue: Mutex<VecDeque<Plate>>,
    room: Condvar,
    news: Condvar,
}

impl Plates {
    fn new() -> Plates {
        Plates {
            queue: Mutex::new(VecDeque::new()),
            room: Condvar::new(),
            news: Condvar::new(),
        }
    }

    fn queue(&self) -> MutexGuard<'_, VecDeque<Plate>> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Err gives the plate back: there was no room in time.
    pub(super) fn put(&self, plate: Plate, timeout: Duration) -> Result<(), Plate> {
        let queue = self.queue();
        let (mut queue, _) = self
            .room
            .wait_timeout_while(queue, timeout, |queue| queue.len() >= READ_AHEAD)
            .unwrap_or_else(PoisonError::into_inner);
        if queue.len() >= READ_AHEAD {
            return Err(plate);
        }
        queue.push_back(plate);
        self.news.notify_one();
        Ok(())
    }

    fn get(&self, timeout: Duration) -> Option<Plate> {
        let queue = self.queue();
        let (mut queue, _) = self
            .news
            .wait_timeout_while(queue, timeout, |queue| queue.is_empty())
            .unwrap_or_else(PoisonError::into_inner);
        let plate = queue.pop_front();
        self.room.notify_one();
        plate
    }

    fn clear(&self) {
        self.queue().clear();
        self.room.notify_all();
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.queue().len()
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[cfg(test)]
    pub fn is_full(&self) -> bool {
        self.len() >= READ_AHEAD
    }
}

/// A job a client waits for.
pub struct Task {
    pub link: Arc<Link>,
    pub head: Head,
    pub pixels: Vec<u8>,
    /// Once `head` was read; only of what the model is asked.
    job: OnceLock<Job>,
    /// Why nothing more is done with it: the reason of a refusal, HUNG_UP or OVER; see `stop`.
    ended: Mutex<Option<&'static str>>,
    asked: Instant,
    pub plates: Plates,
    log: Log,
}

/// Python's `format(value, "g")`: six significant digits, no trailing zeros.
fn general(value: f64) -> String {
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0".into()
        } else {
            "0".into()
        };
    }
    let scientific = format!("{value:.*e}", SIGNIFICANT - 1);
    let (mantissa, exponent) = scientific.split_once('e').expect("an exponent");
    let exponent: i32 = exponent.parse().expect("a number");
    let trim = |text: &str| -> String {
        if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            text.to_string()
        }
    };
    if exponent < SMALLEST_EXPONENT || exponent >= SIGNIFICANT as i32 {
        return format!(
            "{}e{}{:02}",
            trim(mantissa),
            if exponent < 0 { '-' } else { '+' },
            exponent.abs()
        );
    }
    let decimals = (SIGNIFICANT as i32 - 1 - exponent) as usize;
    trim(&format!("{value:.decimals$}"))
}

/// The number of a field of the head, as the log says it; flags count as 0 and 1, as Python's `isinstance(True, int)`.
fn number_of(value: Option<&Value>) -> Option<f64> {
    match value? {
        Value::Number(number) => number.as_f64(),
        Value::Bool(flag) => Some(f64::from(u8::from(*flag))),
        _ => None,
    }
}

impl Task {
    pub fn new(link: Arc<Link>, head: Head, pixels: Vec<u8>, log: Log) -> Task {
        Task {
            link,
            head,
            pixels,
            job: OnceLock::new(),
            ended: Mutex::new(None),
            asked: Instant::now(),
            plates: Plates::new(),
            log,
        }
    }

    fn ask(&self) -> Option<&str> {
        self.head.get("ask").and_then(Value::as_str)
    }

    pub fn is_clip(&self) -> bool {
        self.ask() == Some(link::ASK_CLIP)
    }

    /// The job once `read` has run.
    pub fn job(&self) -> &Job {
        self.job.get().expect("a job that was read")
    }

    /// The only way a job ends, from any thread; the first reason counts.
    pub fn stop(&self, why: &'static str) {
        let mut ended = self.ended.lock().unwrap_or_else(PoisonError::into_inner);
        ended.get_or_insert(why);
    }

    pub fn ended(&self) -> Option<&'static str> {
        *self.ended.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether it reached the client; one that is gone ends the job.
    pub fn answer(&self, status: &str, pixels: &[u8], more: Head) -> bool {
        let mut head = Head::new();
        head.insert(
            "id".into(),
            self.head.get("id").cloned().unwrap_or(Value::Null),
        );
        head.insert("status".into(), Value::from(status));
        head.extend(more);
        if self.link.send(&head, pixels).is_err() {
            self.stop(HUNG_UP);
            return false;
        }
        true
    }

    /// An answer that is only its status.
    pub fn tell(&self, status: &str) -> bool {
        self.answer(status, &[], Head::new())
    }

    pub fn loading(&self) -> Result<(), Fault> {
        self.check()?;
        self.tell(link::LOADING);
        Ok(())
    }

    /// Into the log. Of what the client sent only numbers, and the text of a refusal: the rest may be long or private.
    pub fn note(&self, outcome: &str) {
        let ask = self
            .ask()
            .filter(|ask| matches!(*ask, link::ASK_FRAME | link::ASK_CLIP))
            .unwrap_or("request");
        let said: Vec<String> = SAID
            .iter()
            .filter_map(|name| Some((name, number_of(self.head.get(*name))?)))
            .filter(|(_, value)| value.abs() < SAID_LIMIT)
            .map(|(name, value)| format!("{name} {}", general(value)))
            .collect();
        let after = self.asked.elapsed().as_secs_f64();
        self.log.info(&format!(
            "{ask} {}: {outcome}, {after:.1} s after it was asked",
            said.join(", ")
        ));
    }

    pub fn refuse(&self, reason: &'static str, text: &str) {
        let last = text.rsplit('\n').next().unwrap_or_default();
        let last: String = last.chars().take(REASON_LIMIT).collect();
        self.note(&format!("{reason} ({last})"));
        let mut more = Head::new();
        more.insert("reason".into(), Value::from(reason));
        more.insert("text".into(), Value::from(text));
        self.answer(link::REFUSED, &[], more);
    }

    /// The log, and the client if there is one, hear why a job was stopped.
    pub fn tell_end(&self) {
        match self.ended() {
            Some(HUNG_UP) => self.note(HUNG_UP),
            Some(reason) => self.refuse(reason, "stopped"),
            None => {}
        }
    }

    /// Refuses a wrong question.
    pub fn read(&self) -> Result<(), Refused> {
        let job = Job::read(&self.head)?;
        if self.ask() == Some(link::ASK_FRAME) {
            job.check(&self.pixels, Hint::from(job.hint))?;
        }
        let _ = self.job.set(job);
        Ok(())
    }

    pub fn check(&self) -> Result<(), Fault> {
        match self.ended() {
            Some(_) => Err(Fault::Cancelled),
            None => Ok(()),
        }
    }

    /// Nothing more is done with it; plates that still come are read and forgotten.
    pub fn end(&self, why: &'static str) {
        self.stop(why);
        self.plates.clear();
    }

    /// Connection thread: a frame of the clip; waits while the loop has enough, gives up with the job or the client.
    pub fn feed(&self, plate: Plate) -> io::Result<()> {
        let mut plate = plate;
        while self.ended().is_none() {
            let Err(back) = self.plates.put(plate, LOOK) else {
                break;
            };
            plate = back;
            if self.link.gone() {
                return Err(io::Error::new(
                    io::ErrorKind::ConnectionAborted,
                    "hung up with plates unread",
                ));
            }
        }
        if let Some(why) = self.ended() {
            // it may have ended while this plate waited
            self.end(why);
        }
        Ok(())
    }

    pub fn plates(&self) -> PlatesOf<'_> {
        PlatesOf {
            task: self,
            left: self.job().frames,
        }
    }
}

/// The plates of a clip in order, as the keyer takes them; an Err ends the clip.
pub struct PlatesOf<'a> {
    task: &'a Task,
    left: u64,
}

impl Iterator for PlatesOf<'_> {
    type Item = Result<Plate, Fault>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.left == 0 {
            return None;
        }
        self.left -= 1;
        Some(self.wait())
    }
}

impl PlatesOf<'_> {
    fn wait(&self) -> Result<Plate, Fault> {
        let plate = loop {
            self.task.check()?;
            if let Some(plate) = self.task.plates.get(LOOK) {
                break plate;
            }
        };
        let hint = Hint::from(truthy(plate.head.get("hint")));
        self.task.job().check(&plate.pixels, hint)?;
        Ok(plate)
    }
}
