//! Asks other programs to leave room on the card: a file they may read (`PROTOCOL.md`, "Room on the card").
//!
//! DaVinci Resolve keeps all the memory it once had and fills the card, so the model finds none. A library in
//! Resolve that reads this file (resolve-linux-vst has one) makes it give back what it only hoards.

// keeper.rs holds the room for the model next; until then only the tests call it.
#![allow(dead_code)]

use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;

const MIB_PER_GIB: f64 = 1024.0;
const FILE_MODE: u32 = 0o600;

/// Counts while this process holds the file's lock; the kernel frees it after a crash, so no old reserve stays.
pub struct Reserve {
    file: File,
}

impl Reserve {
    pub fn new(path: &Path) -> io::Result<Reserve> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .mode(FILE_MODE)
            .custom_flags(libc::O_CLOEXEC)
            .open(path)?;
        file.set_len(0)?;
        // A reader holds it for a moment only.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Reserve { file })
    }

    /// This process needs `gib` on the card with that PCI address, what it occupies already included.
    pub fn hold(&self, gib: f64, card: &str) -> io::Result<()> {
        let mib = (gib * MIB_PER_GIB).round_ties_even() as i64;
        self.write(&format!("{} {mib} {card}\n", std::process::id()))
    }

    pub fn withdraw(&self) -> io::Result<()> {
        self.write("")
    }

    /// The new text over the old one, then the rest cut off: a reader in between sees a whole first line.
    fn write(&self, text: &str) -> io::Result<()> {
        self.file.write_all_at(text.as_bytes(), 0)?;
        self.file.set_len(text.len() as u64)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Read;
    use std::path::PathBuf;
    use std::process::Command;

    use super::*;
    use crate::testing::Scratch;

    const CARD: &str = "0000:0D:00.0";
    /// Set in the helper process of `killed_service_asks_nothing`: where its reserve is.
    const HELPER_ENV: &str = "KLECKS_KEY_RESERVE_HELPER";

    /// As a reader does: None when nobody holds the lock.
    fn read(path: &Path) -> Option<String> {
        let mut file = File::open(path).expect("the reserve file");
        let locked = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) };
        if locked == 0 {
            return None;
        }
        let mut text = String::new();
        file.read_to_string(&mut text).expect("readable");
        Some(text)
    }

    fn path(scratch: &Scratch) -> PathBuf {
        scratch.path().join("reserve")
    }

    #[test]
    fn reader_sees_process_size_and_card() {
        let scratch = Scratch::new();
        let path = path(&scratch);
        let held = Reserve::new(&path).unwrap();
        assert_eq!(read(&path).as_deref(), Some(""));

        held.hold(12.5, CARD).unwrap();
        let pid = std::process::id();
        assert_eq!(read(&path), Some(format!("{pid} 12800 {CARD}\n")));
        held.hold(0.5, CARD).unwrap();
        // a shorter text must not keep the end of the longer one
        assert_eq!(read(&path), Some(format!("{pid} 512 {CARD}\n")));

        held.withdraw().unwrap();
        assert_eq!(read(&path).as_deref(), Some(""));
    }

    /// Not a test: the process that `killed_service_asks_nothing` starts, which holds a reserve and dies.
    #[test]
    fn reserve_holder_that_dies() {
        let Some(path) = std::env::var_os(HELPER_ENV) else {
            return;
        };
        Reserve::new(Path::new(&path))
            .unwrap()
            .hold(4.0, CARD)
            .unwrap();
        unsafe { libc::kill(libc::getpid(), libc::SIGKILL) };
    }

    #[test]
    fn killed_service_asks_nothing() {
        let scratch = Scratch::new();
        let path = path(&scratch);
        let exe = std::env::current_exe().unwrap();
        let status = Command::new(exe)
            .args(["--exact", "reserve::tests::reserve_holder_that_dies"])
            .env(HELPER_ENV, &path)
            .status()
            .unwrap();
        assert!(!status.success());
        assert!(fs::read_to_string(&path).unwrap().contains(CARD));
        assert_eq!(read(&path), None);
    }
}
