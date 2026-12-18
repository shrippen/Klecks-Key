//! The keying service: CorridorKey 2.0 kept loaded for every program of the user that asks.
//!
//! One per user: a second one ends at once. Who gets the card when is in `service.rs`, the model in `keeper.rs`,
//! what is said on the socket in `link.rs`. `--fake` has no model and no card, for developing a client.

mod fake;
mod journal;
mod link;
mod plan;
mod reserve;
mod service;
#[cfg(test)]
mod testing;

use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::{Arc, Once};
use std::thread;

use serde_json::Value;

use crate::fake::FakeKeyer;
use crate::journal::{Log, OnStderr};
use crate::link::Head;
use crate::service::{CardLock, Service, Times};

const FOLDER: &str = "klecks-key";
const SOCKET: &str = "key.sock";
const LOCK: &str = "key.lock";
const CARD_LOCK: &str = "card.lock";
/// No model, no card: for developing a client.
const FAKE: &str = "--fake";
const INSTALL_ENV: &str = "CORRIDORKEY_DIR";
const FOLDER_MODE: u32 = 0o700;
const SOCKET_MODE: u32 = 0o600;
const NOT_PORTED: &str = "the model keyer is not ported yet; use --fake";
const USAGE_ERROR: u8 = 2;
const FAILURE: u8 = 1;

/// The user's own folder for the socket; nobody else can enter it.
fn folder() -> Result<PathBuf, String> {
    let base = std::env::var_os("XDG_RUNTIME_DIR").filter(|base| !base.is_empty());
    let base = base.ok_or("XDG_RUNTIME_DIR is not set")?;
    let path = Path::new(&base).join(FOLDER);
    match DirBuilder::new().mode(FOLDER_MODE).create(&path) {
        Err(error) if error.kind() != io::ErrorKind::AlreadyExists => Err(error.to_string()),
        _ => Ok(path),
    }
}

/// CorridorKey's commit of the installation; empty if there is none.
fn commit() -> String {
    let install = std::env::var_os(INSTALL_ENV).filter(|install| !install.is_empty());
    let install = install.map(PathBuf::from).unwrap_or_else(|| {
        let home = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_default();
        home.join(".local")
            .join("share")
            .join("klecks")
            .join("corridorkey")
    });
    let found = Command::new("git")
        .arg("-C")
        .arg(install)
        .args(["rev-parse", "HEAD"])
        .output();
    found
        .map(|found| String::from_utf8_lossy(&found.stdout).trim().to_string())
        .unwrap_or_default()
}

/// Takes the lock of the one service; None: another one serves.
fn only_one(place: &Path) -> io::Result<Option<File>> {
    let lock = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(place.join(LOCK))?;
    let locked = unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if locked == 0 {
        return Ok(Some(lock));
    }
    let error = io::Error::last_os_error();
    if error.kind() == io::ErrorKind::WouldBlock {
        Ok(None)
    } else {
        Err(error)
    }
}

/// Listens at once, before anything slow: an early client waits for the hello instead of being turned away.
fn listen(path: &Path) -> io::Result<UnixListener> {
    let _ = fs::remove_file(path);
    let listener = UnixListener::bind(path)?;
    fs::set_permissions(path, fs::Permissions::from_mode(SOCKET_MODE))?;
    Ok(listener)
}

/// What the end of the service does, once, whichever thread gets there first.
fn finish(socket: &Path, log: &Log) {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let _ = fs::remove_file(socket);
        log.info("the service ended");
    });
}

/// SIGTERM ends the service as an error where it works: the socket goes, the end is logged.
fn on_term(socket: PathBuf, log: Log) {
    let mut terms: libc::sigset_t = unsafe { std::mem::zeroed() };
    unsafe {
        libc::sigemptyset(&mut terms);
        libc::sigaddset(&mut terms, libc::SIGTERM);
        libc::pthread_sigmask(libc::SIG_BLOCK, &terms, std::ptr::null_mut());
    }
    thread::spawn(move || {
        let mut got = 0;
        unsafe { libc::sigwait(&terms, &mut got) };
        finish(&socket, &log);
        std::process::exit(0);
    });
}

fn serve(place: &Path, listener: UnixListener, log: &Log) -> io::Result<()> {
    let card = CardLock::new(&place.join(CARD_LOCK))?;
    let commit = commit();
    let shown = format!(
        "{{'service': {}, 'loop': {}, 'commit': '{commit}'}}",
        link::SERVICE_VERSION,
        plan::LOOP_VERSION
    );
    let mut head = Head::new();
    head.insert("service".into(), Value::from(link::SERVICE_VERSION));
    head.insert("loop".into(), Value::from(plan::LOOP_VERSION));
    head.insert("commit".into(), Value::from(commit));
    log.info(&format!("the service began: {shown}"));
    let service = Service::new(
        Arc::new(FakeKeyer),
        head,
        card,
        Times::default(),
        log.clone(),
    );
    service.run(listener);
    Ok(())
}

/// Which keyer serves: the stand-in of `--fake`, or the model.
#[derive(Clone, Copy, PartialEq)]
enum Keying {
    Fake,
    Model,
}

fn run(keying: Keying) -> Result<u8, String> {
    if keying == Keying::Model {
        return Err(NOT_PORTED.into());
    }
    let place = folder()?;
    let Some(_lock) = only_one(&place).map_err(|error| error.to_string())? else {
        // another one serves
        return Ok(0);
    };
    let socket = place.join(SOCKET);
    let listener = listen(&socket).map_err(|error| error.to_string())?;

    let log = Log::new();
    log.to_stderr(OnStderr::All);
    on_term(socket.clone(), log.clone());
    let served = serve(&place, listener, &log);
    if let Err(error) = &served {
        log.error(&format!("the service broke off: {error}"));
    }
    finish(&socket, &log);
    Ok(if served.is_ok() { 0 } else { FAILURE })
}

fn main() -> ExitCode {
    let fake = std::env::args().skip(1).any(|word| word == FAKE);
    let keying = if fake { Keying::Fake } else { Keying::Model };
    match run(keying) {
        Ok(code) => ExitCode::from(code),
        Err(text) => {
            eprintln!("{text}");
            ExitCode::from(if keying == Keying::Fake { FAILURE } else { USAGE_ERROR })
        }
    }
}
