//! The keyer against the keys of its Python predecessor, on the card: the same plates must give the same keys.
//!
//! `KLECKS_KEY_ORACLE` names a folder with the plates and the keys the Python keeper made once, with torch's
//! deterministic algorithms (`a.plate`, `a.key`, `b.key`, `c.plates`, `c.keys`, and two runs without them: `*_nd1`,
//! `*_nd2`); without it, CorridorKey or a card the test skips. Run it with
//! `cargo test --release oracle -- --nocapture`.

use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;

use serde_json::{Value, json};

use super::{Keeper, Models};
use crate::corridor;
use crate::journal::Log;
use crate::link::{self, Head, Link};
use crate::reserve::Reserve;
use crate::service::{CardLock, Service, Times};
use crate::testing::{Scratch, corridorkey};

const ORACLE_ENV: &str = "KLECKS_KEY_ORACLE";
/// A frame of a Z8 at half size.
const BIG: (usize, usize) = (2322, 4128);
const SMALL: usize = 512;
const FRAMES: usize = 12;
const WINDOW: usize = 8;
const HINT_FRAME: usize = 3;
const HALF_BYTES: usize = 2;
const KEY_BYTES: usize = 4 * 4;
const LONG_S: f64 = 600.0;

fn folder() -> Option<PathBuf> {
    let found = PathBuf::from(std::env::var_os(ORACLE_ENV)?);
    found.is_dir().then_some(found)
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|four| f32::from_le_bytes(*four)).collect()
}

/// The largest difference of two keys, and where it is.
fn apart(got: &[u8], wanted: &[u8]) -> f32 {
    assert_eq!(got.len(), wanted.len(), "the keys differ in size");
    let (got, wanted) = (floats(got), floats(wanted));
    got.iter().zip(&wanted).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

struct Served {
    client: Link,
    _scratch: Scratch,
}

fn head(value: Value) -> Head {
    match value {
        Value::Object(head) => head,
        other => panic!("{other} is no object"),
    }
}

/// A service with the real keyer, in this process.
fn serve(install: &Path) -> Served {
    let scratch = Scratch::new();
    let socket = scratch.path().join("s");
    let listener = UnixListener::bind(&socket).unwrap();
    let log = Log::new().memory();
    let reserve = Reserve::new(&scratch.path().join("reserve")).unwrap();
    let keeper = Keeper::new(reserve, install.to_path_buf(), Models::Present, log.clone()).unwrap();
    let card = CardLock::new(&scratch.path().join("card.lock")).unwrap();
    let service = Service::new(Arc::new(keeper), head(json!({"service": link::SERVICE_VERSION})), card, Times::default(), log);
    thread::spawn(move || service.run(listener));
    let sock = UnixStream::connect(&socket).unwrap();
    sock.set_read_timeout(Some(std::time::Duration::from_secs_f64(LONG_S))).unwrap();
    let client = Link::new(sock, link::SEND_WAIT_S).unwrap();
    client.receive().unwrap().expect("the hello");
    Served { client, _scratch: scratch }
}

impl Served {
    /// The next message that is not the notice of a load.
    fn next(&self) -> (Head, Vec<u8>) {
        loop {
            let found = self.client.receive().unwrap().expect("a message");
            if found.0["status"] != "loading" {
                return found;
            }
        }
    }

    fn frame(&self, plate: &[u8], low_memory: bool) -> Vec<u8> {
        let ask = json!({"ask": "frame", "id": 1, "height": BIG.0, "width": BIG.1, "low_memory": low_memory});
        self.client.send(&head(ask), plate).unwrap();
        let (answer, key) = self.next();
        assert_eq!(answer["status"], "done", "{answer:?}");
        key
    }

    fn clip(&self, plates: &[u8]) -> Vec<u8> {
        let ask = json!({"ask": "clip", "id": 2, "height": SMALL, "width": SMALL, "frames": FRAMES, "window": WINDOW});
        self.client.send(&head(ask), &[]).unwrap();
        let plain = SMALL * SMALL * 3 * HALF_BYTES;
        let mut at = 0;
        for number in 0..FRAMES {
            let size = plain + if number == HINT_FRAME { SMALL * SMALL * HALF_BYTES } else { 0 };
            let note = json!({"plate": number, "hint": number == HINT_FRAME});
            self.client.send(&head(note), &plates[at..at + size]).unwrap();
            at += size;
        }
        let (started, _) = self.next();
        assert_eq!(started["status"], "started", "{started:?}");
        let mut keys = Vec::new();
        loop {
            let (answer, key) = self.next();
            if answer["status"] != "frame" {
                assert_eq!(answer["status"], "done", "{answer:?}");
                return keys;
            }
            assert_eq!(answer["frame"], keys.len() / (SMALL * SMALL * KEY_BYTES));
            keys.extend(key);
        }
    }
}

#[test]
fn keys_equal_the_python_keepers() {
    let (Some(folder), Some(install)) = (folder(), corridorkey()) else {
        eprintln!("skipped: no {ORACLE_ENV} or no CorridorKey");
        return;
    };
    // The Python keeper's keys were made so, too: its own two runs differ otherwise (see below).
    corridor::start(&install).unwrap();
    corridor::deterministic().unwrap();
    let served = serve(&install);
    let read = |name: &str| std::fs::read(folder.join(name)).unwrap();

    let big = read("a.plate");
    let whole = served.frame(&big, false);
    let low = served.frame(&big, true);
    let clip = served.clip(&read("c.plates"));
    let a = apart(&whole, &read("a.key"));
    let b = apart(&low, &read("b.key"));
    let c = apart(&clip, &read("c.keys"));
    eprintln!("max abs difference: a (4128x2322 resident) {a}, b (low_memory) {b}, c (clip of 12) {c}");
    let (nd1, nd2) = (read("a_nd1.key"), read("a_nd2.key"));
    eprintln!("not deterministic, the Python keeper against its own second run: a {}", apart(&nd1, &nd2));

    assert_eq!((a, b, c), (0.0, 0.0, 0.0));
}

const TIMED_RUNS: usize = 5;

/// Not a test: the time of a resident frame of 4128x2322, median of five after one warm-up (the Python keeper's
/// twin is in the oracle's `oracle.py`). `cargo test --release time_a_frame -- --ignored --nocapture`.
#[test]
#[ignore]
fn time_a_frame() {
    let (Some(folder), Some(install)) = (folder(), corridorkey()) else {
        return;
    };
    let served = serve(&install);
    let big = std::fs::read(folder.join("a.plate")).unwrap();
    served.frame(&big, false);
    let mut seconds = Vec::new();
    for _ in 0..TIMED_RUNS {
        let begin = std::time::Instant::now();
        served.frame(&big, false);
        seconds.push(begin.elapsed().as_secs_f64());
    }
    eprintln!("frames: {seconds:.3?}");
    seconds.sort_by(f64::total_cmp);
    eprintln!("median of {TIMED_RUNS}: {:.3} s", seconds[TIMED_RUNS / 2]);
}
