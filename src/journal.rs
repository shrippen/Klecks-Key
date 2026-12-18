//! The service's log: when it began and ended, each job with its outcome, errors with their trace. No picture.
//!
//! It stays on this computer: `service.log` of about 1 MB and two older ones. Clients throw stderr away, so without
//! it nobody learns why a job failed.

use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, Seek, SeekFrom, Write};
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

const STATE_ENV: &str = "XDG_STATE_HOME";
const FOLDER: &str = "klecks-key";
const NAME: &str = "service.log";
const FOLDER_MODE: u32 = 0o700;
const SIZE_LIMIT: u64 = 1_000_000;
const OLDER_FILES: usize = 2;
/// Characters; what is longer loses its middle.
const MESSAGE_LIMIT: usize = 20_000;
const CUT: &str = "\n[...]\n";

/// What a line of the log says it is, in the order of Python's `logging`.
#[derive(Clone, Copy, PartialEq, PartialOrd)]
enum Level {
    Info,
    Warning,
    Error,
}

impl Level {
    fn name(self) -> &'static str {
        match self {
            Level::Info => "INFO",
            Level::Warning => "WARNING",
            Level::Error => "ERROR",
        }
    }
}

/// What goes to stderr, too. Nothing that each job says: a client that gives a pipe and never reads it stops us.
#[derive(Clone, Copy)]
pub enum OnStderr {
    /// For a person at a terminal.
    All,
    // The model keyer (next PR) logs to the file and says only errors on stderr.
    #[allow(dead_code)]
    Errors,
}

/// `service.log` and its older files: rotated by size, as Python's `RotatingFileHandler`.
struct Rotating {
    path: PathBuf,
    file: File,
    limit: u64,
}

impl Rotating {
    fn open(path: PathBuf, limit: u64) -> io::Result<Rotating> {
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        Ok(Rotating { path, file, limit })
    }

    fn older(&self, number: usize) -> PathBuf {
        let mut name = self.path.clone().into_os_string();
        name.push(format!(".{number}"));
        PathBuf::from(name)
    }

    /// `service.log` becomes `.1`, `.1` becomes `.2`, the last one goes.
    fn roll(&mut self) -> io::Result<()> {
        for number in (1..OLDER_FILES).rev() {
            let from = self.older(number);
            if from.exists() {
                fs::rename(from, self.older(number + 1))?;
            }
        }
        fs::rename(&self.path, self.older(1))?;
        self.file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        Ok(())
    }

    fn write(&mut self, text: &str) -> io::Result<()> {
        let line = format!("{text}\n");
        let size = self.file.seek(SeekFrom::End(0))?;
        if size + line.len() as u64 >= self.limit {
            self.roll()?;
        }
        self.file.write_all(line.as_bytes())
    }
}

#[derive(Default)]
struct Sinks {
    /// The lowest level it takes, and where it goes.
    stderr: Option<(Level, Box<dyn Write + Send>)>,
    file: Option<Rotating>,
    /// For tests: the messages as they were given.
    memory: Option<Vec<String>>,
}

/// The log of one service; clones write to the same places.
#[derive(Clone, Default)]
pub struct Log {
    sinks: Arc<Mutex<Sinks>>,
}

/// Where the file is: `$XDG_STATE_HOME`, else `~/.local/state`.
pub fn path() -> PathBuf {
    let state = std::env::var_os(STATE_ENV).filter(|state| !state.is_empty());
    let base = state.map(PathBuf::from).unwrap_or_else(|| {
        let home = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_default();
        home.join(".local").join("state")
    });
    base.join(FOLDER).join(NAME)
}

/// The time as Python's `asctime` writes it: local, with milliseconds.
fn stamp() -> String {
    let mut now = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    let mut local: libc::tm = unsafe { std::mem::zeroed() };
    unsafe {
        libc::clock_gettime(libc::CLOCK_REALTIME, &mut now);
        libc::localtime_r(&now.tv_sec, &mut local);
    }
    let (year, month) = (local.tm_year + 1900, local.tm_mon + 1);
    let (hour, minute, second) = (local.tm_hour, local.tm_min, local.tm_sec);
    let millis = now.tv_nsec / 1_000_000;
    format!(
        "{year:04}-{month:02}-{:02} {hour:02}:{minute:02}:{second:02},{millis:03}",
        local.tm_mday
    )
}

/// A line longer than the limit loses its middle.
fn shortened(text: String) -> String {
    let length = text.chars().count();
    if length <= MESSAGE_LIMIT {
        return text;
    }
    let half = MESSAGE_LIMIT / 2;
    let head: String = text.chars().take(half).collect();
    let tail: String = text.chars().skip(length - half).collect();
    format!("{head}{CUT}{tail}")
}

impl Log {
    pub fn new() -> Log {
        Log::default()
    }

    fn sinks(&self) -> std::sync::MutexGuard<'_, Sinks> {
        self.sinks.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn to_stderr(&self, what: OnStderr) {
        self.to_writer(what, Box::new(io::stderr()));
    }

    fn to_writer(&self, what: OnStderr, writer: Box<dyn Write + Send>) {
        let lowest = match what {
            OnStderr::All => Level::Info,
            OnStderr::Errors => Level::Error,
        };
        self.sinks().stderr = Some((lowest, writer));
    }

    /// Only the one service that runs may call this: two writers would break the turn of the files.
    // The model keyer (next PR) logs to the file.
    #[allow(dead_code)]
    pub fn to_file(&self) {
        self.to_file_at(&path(), SIZE_LIMIT);
    }

    /// Keying goes on without a log: a place that cannot be written is said as a warning.
    pub fn to_file_at(&self, path: &Path, limit: u64) {
        let opened = path
            .parent()
            .map_or(Ok(()), |folder| {
                DirBuilder::new()
                    .recursive(true)
                    .mode(FOLDER_MODE)
                    .create(folder)
            })
            .and_then(|()| Rotating::open(path.to_path_buf(), limit));
        match opened {
            Ok(file) => self.sinks().file = Some(file),
            Err(error) => self.warning(&format!("no log file: {error}")),
        }
    }

    #[cfg(test)]
    pub fn memory(&self) -> Log {
        self.sinks().memory = Some(Vec::new());
        self.clone()
    }

    /// What the log was given so far, as lines of a text; only of a log made with `memory`.
    #[cfg(test)]
    pub fn said(&self) -> String {
        self.sinks()
            .memory
            .as_ref()
            .map(|lines| lines.join("\n"))
            .unwrap_or_default()
    }

    pub fn info(&self, text: &str) {
        self.emit(Level::Info, text);
    }

    pub fn warning(&self, text: &str) {
        self.emit(Level::Warning, text);
    }

    pub fn error(&self, text: &str) {
        self.emit(Level::Error, text);
    }

    fn emit(&self, level: Level, text: &str) {
        let mut sinks = self.sinks();
        if let Some(lines) = sinks.memory.as_mut() {
            lines.push(text.to_string());
        }
        let line = shortened(format!("{} {} {text}", stamp(), level.name()));
        if let Some((lowest, writer)) = sinks.stderr.as_mut()
            && level >= *lowest
        {
            let _ = writeln!(writer, "{line}");
        }
        if let Some(file) = sinks.file.as_mut() {
            let _ = file.write(&line);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Scratch;

    /// Where a test's stderr goes.
    #[derive(Clone, Default)]
    struct Pipe(Arc<Mutex<Vec<u8>>>);

    impl Write for Pipe {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn file_in(scratch: &Scratch) -> PathBuf {
        scratch.path().join("state").join(FOLDER).join(NAME)
    }

    #[test]
    fn the_log_stays_small() {
        let scratch = Scratch::new();
        let path = file_in(&scratch);
        let log = Log::new();
        log.to_file_at(&path, 1000);
        for number in 0..200 {
            log.info(&format!("line {number} of a long day"));
        }
        let mut files: Vec<String> = fs::read_dir(path.parent().unwrap())
            .unwrap()
            .map(|file| file.unwrap().file_name().into_string().unwrap())
            .collect();
        files.sort();
        assert_eq!(files, ["service.log", "service.log.1", "service.log.2"]);
        assert!(fs::read_to_string(&path).unwrap().contains("line 199 "));
    }

    #[test]
    fn one_long_message_is_shortened() {
        let scratch = Scratch::new();
        let path = file_in(&scratch);
        let log = Log::new();
        log.to_file_at(&path, SIZE_LIMIT);
        log.error(&format!(
            "began {} ended",
            "x".repeat(2 * SIZE_LIMIT as usize)
        ));
        let written = fs::read_to_string(&path).unwrap();
        assert!(
            written.len() < 2 * MESSAGE_LIMIT
                && written.contains("began")
                && written.contains("ended")
        );
    }

    #[test]
    fn nobody_else_reads_it() {
        let scratch = Scratch::new();
        let path = file_in(&scratch);
        Log::new().to_file_at(&path, SIZE_LIMIT);
        let mode = fs::metadata(path.parent().unwrap()).unwrap().permissions();
        assert_eq!(
            std::os::unix::fs::PermissionsExt::mode(&mode) & 0o777,
            FOLDER_MODE
        );
    }

    #[test]
    fn a_job_says_nothing_on_stderr() {
        // A client that does not read it would stop the service once the pipe is full.
        let (log, pipe) = (Log::new(), Pipe::default());
        log.to_writer(OnStderr::Errors, Box::new(pipe.clone()));
        log.info("a job");
        log.error("a failure");
        let said = String::from_utf8(pipe.0.lock().unwrap().clone()).unwrap();
        assert!(said.contains("a failure") && !said.contains("a job"));
    }

    #[test]
    fn the_stand_in_says_all_on_stderr_in_the_line_of_python() {
        let (log, pipe) = (Log::new(), Pipe::default());
        log.to_writer(OnStderr::All, Box::new(pipe.clone()));
        log.info("a job");
        let said = String::from_utf8(pipe.0.lock().unwrap().clone()).unwrap();
        // 2026-12-18 11:02:35,583 INFO a job
        let (time, rest) = said.split_at(23);
        assert_eq!(rest, " INFO a job\n");
        let shape: Vec<char> = time
            .chars()
            .map(|c| if c.is_ascii_digit() { '0' } else { c })
            .collect();
        assert_eq!(shape.iter().collect::<String>(), "0000-00-00 00:00:00,000");
    }

    #[test]
    fn without_a_place_for_it() {
        let scratch = Scratch::new();
        let state = scratch.path().join("state");
        fs::write(&state, "a file where the folder should be").unwrap();
        let (log, pipe) = (Log::new(), Pipe::default());
        log.to_writer(OnStderr::All, Box::new(pipe.clone()));
        log.to_file_at(&state.join(FOLDER).join(NAME), SIZE_LIMIT);
        log.info("keying goes on");
        assert!(
            String::from_utf8(pipe.0.lock().unwrap().clone())
                .unwrap()
                .contains("WARNING no log file: ")
        );
    }

    #[test]
    fn the_file_is_where_the_state_folder_says() {
        assert!(path().ends_with(Path::new(FOLDER).join(NAME)));
    }
}
