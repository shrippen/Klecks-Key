//! The bytes on the keying service's socket. Clients frame their messages themselves, see PROTOCOL.md.
//!
//! A message is SIZES (bytes of the head, bytes of the pixels), the head (JSON), the pixels. What heads there are,
//! with their fields and answers, is in PROTOCOL.md only.

use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::sync::{Mutex, PoisonError};

use serde::Deserialize;
use serde_json::{Map, Value};

/// Raise it when an older client would misread or miss something.
pub const SERVICE_VERSION: u32 = 1;

const HEAD_SIZE_BYTES: usize = 4;
const SIZES_BYTES: usize = HEAD_SIZE_BYTES + 8;
/// A client that takes nothing for this long is gone.
pub const SEND_WAIT_S: f64 = 60.0;
const HEAD_LIMIT: u64 = 1 << 16;
/// Levels of nesting a head may have; deeper ones end their connection. Python stops near 1000 too.
const MAX_DEPTH: usize = 1000;
const PIXELS_LIMIT: u64 = 1 << 31;
const MICROS: f64 = 1e6;

pub const ASK_FRAME: &str = "frame";
pub const ASK_CLIP: &str = "clip";
pub const ASK_ESTIMATE: &str = "estimate";
pub const ASK_RELEASE: &str = "release";
pub const ASK_PARK: &str = "park";
pub const ASK_CANCEL: &str = "cancel";
pub const ASK_END: &str = "end";

pub const DONE: &str = "done";
/// The model was not in memory: the first answer of a job may take minutes.
pub const LOADING: &str = "loading";
pub const STARTED: &str = "started";
pub const FRAME: &str = "frame";
pub const REFUSED: &str = "refused";

/// Somebody keeps the card for something else.
pub const HELD: &str = "held";
/// A clip is being keyed.
pub const BUSY: &str = "busy";
/// The same client asked for a newer frame before this one began.
pub const DROPPED: &str = "dropped";
pub const CANCELLED: &str = "cancelled";
// The model keeper (next PR) refuses with it.
#[allow(dead_code)]
pub const MEMORY: &str = "memory";
pub const BAD: &str = "bad";
pub const FAILED: &str = "failed";

const RGB: u64 = 3;
/// Of a plate and a hint: float16.
const SAMPLE_BYTES: u64 = 2;
/// 1 or more.
const WHOLE: [&str; 4] = ["height", "width", "frames", "window"];
/// A frame is a clip of one: it names only these.
const WHOLE_OF_FRAME: usize = 2;
/// Above 0, at most 1.
const SHARES: [&str; 1] = ["memory_share"];
/// 0 to 1.
const STRENGTHS: [&str; 2] = ["hint_strength", "carry_strength"];

/// The head of a message: a JSON object, its fields in the order they came.
pub type Head = Map<String, Value>;

/// Why a job is not done: `reason` for the program, the text for its log.
#[derive(Debug)]
pub struct Refused {
    pub reason: &'static str,
    pub text: String,
}

impl Refused {
    pub fn new(reason: &'static str, text: impl Into<String>) -> Refused {
        Refused {
            reason,
            text: text.into(),
        }
    }
}

/// Whether a hint follows the plate.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Hint {
    Without,
    With,
}

impl From<bool> for Hint {
    fn from(hint: bool) -> Hint {
        if hint { Hint::With } else { Hint::Without }
    }
}

/// What a client asks of the model, read and checked once for every keyer; the defaults are those of PROTOCOL.md.
#[derive(Clone, Debug, PartialEq)]
pub struct Job {
    pub height: u64,
    pub width: u64,
    pub frames: u64,
    pub window: u64,
    pub hint: bool,
    pub hint_strength: f64,
    pub carry_strength: f64,
    pub memory_share: f64,
    pub low_memory: bool,
}

/// Python's `bool(value)`, which the Python service applied to `hint`, `low_memory` and `stop`.
pub fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Number(number)) => number.as_f64() != Some(0.0),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(fields)) => !fields.is_empty(),
    }
}

/// A whole number of 1 or more; JSON integers only, as Python's `type(x) is int`.
fn whole_of(value: &Value) -> Option<u64> {
    value.as_u64().filter(|number| *number >= 1)
}

/// A number, not a flag, in the range; a share must be above 0, not just at least.
fn strength_of(name: &str, value: &Value) -> Option<f64> {
    let number = value
        .as_f64()
        .filter(|number| (0.0..=1.0).contains(number))?;
    if SHARES.contains(&name) && number == 0.0 {
        return None;
    }
    Some(number)
}

/// Python's `value != 1`: any number or flag that equals 1 passes.
fn is_whole_size(value: &Value) -> bool {
    match value {
        Value::Number(number) => number.as_f64() == Some(1.0),
        Value::Bool(flag) => *flag,
        _ => false,
    }
}

impl Job {
    /// Refuses a wrong question. A frame is a clip of one, whatever it says of `frames` and `window`.
    pub fn read(head: &Head) -> Result<Job, Refused> {
        let is_frame = head.get("ask").and_then(Value::as_str) == Some(ASK_FRAME);
        let named = if is_frame {
            &WHOLE[..WHOLE_OF_FRAME]
        } else {
            &WHOLE[..]
        };
        let mut job = Job::default();
        for name in named {
            let Some(value) = head.get(*name) else {
                return Err(Refused::new(BAD, format!("{name} is missing")));
            };
            let Some(number) = whole_of(value) else {
                return Err(Refused::new(
                    BAD,
                    format!("{name} is a whole number above 0"),
                ));
            };
            match *name {
                "height" => job.height = number,
                "width" => job.width = number,
                "frames" => job.frames = number,
                _ => job.window = number,
            }
        }

        // A field of before: ignored, it would give another key than asked.
        if head.get("scale").is_some_and(|scale| !is_whole_size(scale)) {
            let text =
                "scale is gone: the model works at the plate's size, so send a smaller plate";
            return Err(Refused::new(BAD, text));
        }

        for name in SHARES.iter().chain(STRENGTHS.iter()) {
            let Some(value) = head.get(*name) else {
                continue;
            };
            let lowest = if SHARES.contains(name) {
                "above 0"
            } else {
                "at least 0"
            };
            let Some(number) = strength_of(name, value) else {
                return Err(Refused::new(
                    BAD,
                    format!("{name} is {lowest} and at most 1"),
                ));
            };
            match *name {
                "memory_share" => job.memory_share = number,
                "hint_strength" => job.hint_strength = number,
                _ => job.carry_strength = number,
            }
        }

        job.hint = truthy(head.get("hint"));
        job.low_memory = truthy(head.get("low_memory"));
        Ok(job)
    }

    /// Refuses `pixels` that are not a plate of this size, with the hint behind it if there is one.
    pub fn check(&self, pixels: &[u8], hint: Hint) -> Result<(), Refused> {
        let channels = RGB + u64::from(hint == Hint::With);
        let wanted =
            u128::from(self.height) * u128::from(self.width) * u128::from(channels * SAMPLE_BYTES);
        if pixels.len() as u128 == wanted {
            return Ok(());
        }
        Err(Refused::new(
            BAD,
            format!("{} bytes of pixels instead of {wanted}", pixels.len()),
        ))
    }

    /// What the answer to a frame repeats.
    pub fn used(&self) -> Head {
        let mut used = Head::new();
        used.insert("hint".into(), Value::Bool(self.hint));
        used.insert("hint_strength".into(), Value::from(self.hint_strength));
        used
    }
}

impl Default for Job {
    fn default() -> Job {
        Job {
            height: 1,
            width: 1,
            frames: 1,
            window: 1,
            hint: false,
            hint_strength: 0.95,
            carry_strength: 0.95,
            memory_share: 1.0,
            low_memory: false,
        }
    }
}

/// The other side hung up in the middle of a message, or sent none.
fn broken(text: &str) -> io::Error {
    io::Error::new(io::ErrorKind::ConnectionAborted, text.to_string())
}

/// What to do when the other side ends before the first byte of a read.
#[derive(Clone, Copy, PartialEq)]
enum Eof {
    Allowed,
    Broken,
}

/// One connection. Several threads may send, one may receive.
pub struct Link {
    sock: UnixStream,
    sending: Mutex<()>,
}

impl Link {
    pub fn new(sock: UnixStream, send_wait_s: f64) -> io::Result<Link> {
        let timeval = libc::timeval {
            tv_sec: send_wait_s.trunc() as libc::time_t,
            tv_usec: (send_wait_s.fract() * MICROS) as libc::suseconds_t,
        };
        let size = std::mem::size_of::<libc::timeval>() as libc::socklen_t;
        let set = unsafe {
            let at = std::ptr::from_ref(&timeval).cast::<libc::c_void>();
            libc::setsockopt(
                sock.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_SNDTIMEO,
                at,
                size,
            )
        };
        if set != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Link {
            sock,
            sending: Mutex::new(()),
        })
    }

    /// A failure may leave half a message behind, so it ends the connection.
    pub fn send(&self, head: &Head, pixels: &[u8]) -> io::Result<()> {
        let text = serde_json::to_vec(head).map_err(io::Error::from)?;
        let mut first = Vec::with_capacity(SIZES_BYTES + text.len());
        first.extend_from_slice(&(text.len() as u32).to_le_bytes());
        first.extend_from_slice(&(pixels.len() as u64).to_le_bytes());
        first.extend_from_slice(&text);

        let _sending = self.sending.lock().unwrap_or_else(PoisonError::into_inner);
        let mut sock = &self.sock;
        let sent = sock.write_all(&first).and_then(|()| {
            if pixels.is_empty() {
                Ok(())
            } else {
                sock.write_all(pixels)
            }
        });
        if sent.is_err() {
            self.shut();
        }
        sent
    }

    /// Whether the other side hung up, also while messages of it are still unread.
    pub fn gone(&self) -> bool {
        let mut poll = libc::pollfd {
            fd: self.sock.as_raw_fd(),
            events: libc::POLLRDHUP,
            revents: 0,
        };
        let found = unsafe { libc::poll(&mut poll, 1, 0) };
        found > 0
    }

    /// The next message; None when the other side hung up.
    pub fn receive(&self) -> io::Result<Option<(Head, Vec<u8>)>> {
        let Some(sizes) = self.read(SIZES_BYTES, Eof::Allowed)? else {
            return Ok(None);
        };
        let head_size = u64::from(u32::from_le_bytes(
            sizes[..HEAD_SIZE_BYTES].try_into().expect("4 bytes"),
        ));
        let pixels_size = u64::from_le_bytes(sizes[HEAD_SIZE_BYTES..].try_into().expect("8 bytes"));
        if head_size > HEAD_LIMIT || pixels_size > PIXELS_LIMIT {
            return Err(broken("no message of the keying service"));
        }
        let text = self
            .read(head_size as usize, Eof::Broken)?
            .unwrap_or_default();
        let head = parse_head(&text)?;
        let pixels = self
            .read(pixels_size as usize, Eof::Broken)?
            .unwrap_or_default();
        Ok(Some((head, pixels)))
    }

    /// Ends a `receive` that waits in another thread, too.
    pub fn close(&self) {
        self.shut();
    }

    fn shut(&self) {
        let _ = self.sock.shutdown(std::net::Shutdown::Both);
    }

    fn read(&self, size: usize, eof: Eof) -> io::Result<Option<Vec<u8>>> {
        let mut data = vec![0u8; size];
        let mut got = 0;
        let mut sock = &self.sock;
        while got < size {
            let step = match sock.read(&mut data[got..]) {
                Ok(step) => step,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            };
            if step > 0 {
                got += step;
                continue;
            }
            if eof == Eof::Allowed && got == 0 {
                return Ok(None);
            }
            return Err(broken("the other side hung up in a message"));
        }
        Ok(Some(data))
    }
}

/// Python's `json.loads` takes bare `NaN` and `Infinity`; serde_json does not. They become strings, which every
/// field that wants a number refuses with the same text as it would a NaN.
fn quote_specials(text: &[u8]) -> Vec<u8> {
    const SPECIALS: [&[u8]; 3] = [b"NaN", b"-Infinity", b"Infinity"];
    let mut out = Vec::with_capacity(text.len());
    let (mut inside, mut escaped, mut at) = (false, false, 0);
    while at < text.len() {
        let byte = text[at];
        if inside {
            inside = !(byte == b'"' && !escaped);
            escaped = byte == b'\\' && !escaped;
            out.push(byte);
            at += 1;
            continue;
        }
        let special = SPECIALS.iter().find(|word| text[at..].starts_with(word));
        if let Some(word) = special {
            out.extend_from_slice(b"\"");
            out.extend_from_slice(word);
            out.extend_from_slice(b"\"");
            at += word.len();
            continue;
        }
        inside = byte == b'"';
        out.push(byte);
        at += 1;
    }
    out
}

/// How deep the head's arrays and objects go, strings left out: `{"a": [[1]]}` is 3.
fn depth(text: &[u8]) -> usize {
    let (mut level, mut deepest, mut inside, mut escaped) = (0usize, 0usize, false, false);
    for &byte in text {
        if inside {
            // in a string: only its end counts, an escaped quote is none
            inside = escaped || byte != b'"';
            escaped = !escaped && byte == b'\\';
            continue;
        }
        match byte {
            b'"' => inside = true,
            b'[' | b'{' => {
                level += 1;
                deepest = deepest.max(level);
            }
            b']' | b'}' => level = level.saturating_sub(1),
            _ => {}
        }
    }
    deepest
}

/// The head as an object. Deeper than MAX_DEPTH it is no JSON: the parser recurses, a deeper one would overflow the
/// thread's stack and abort the whole service.
fn parse_head(text: &[u8]) -> io::Result<Head> {
    if depth(text) >= MAX_DEPTH {
        return Err(broken("a head that is no JSON"));
    }
    let mut parser = serde_json::Deserializer::from_slice(text);
    parser.disable_recursion_limit();
    let parsed = Value::deserialize(&mut parser).and_then(|value| parser.end().map(|()| value));
    let value = match parsed {
        Ok(value) => value,
        Err(_) => {
            let quoted = quote_specials(text);
            let mut parser = serde_json::Deserializer::from_slice(&quoted);
            parser.disable_recursion_limit();
            let parsed =
                Value::deserialize(&mut parser).and_then(|value| parser.end().map(|()| value));
            parsed.map_err(|_| broken("a head that is no JSON"))?
        }
    };
    match value {
        Value::Object(head) => Ok(head),
        _ => Err(broken("a head that is no object")),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// A head nested as deep as 64 KiB allow ends only its connection: it once overflowed the thread's stack and
    /// aborted the whole service (SIGABRT). Python stops near 1000 levels.
    #[test]
    fn too_deep_a_head_is_no_json() {
        let deep = |levels: usize| format!("{{\"ask\": {}{}}}", "[".repeat(levels), "]".repeat(levels));
        let full = deep((HEAD_LIMIT as usize - 20) / 2);
        let error = parse_head(full.as_bytes()).unwrap_err();
        assert_eq!(error.to_string(), "a head that is no JSON");
        assert!(parse_head(deep(MAX_DEPTH).as_bytes()).is_err());
        assert!(parse_head(deep(900).as_bytes()).is_ok());
    }

    fn head(value: Value) -> Head {
        match value {
            Value::Object(head) => head,
            other => panic!("{other} is no object"),
        }
    }

    fn pair() -> (Link, UnixStream) {
        let (ours, theirs) = UnixStream::pair().unwrap();
        (Link::new(ours, SEND_WAIT_S).unwrap(), theirs)
    }

    #[test]
    fn a_message_goes_over_the_socket_in_the_framing_of_the_protocol() {
        let (sender, other) = pair();
        sender
            .send(&head(json!({"id": 1, "status": "done"})), &[7, 8, 9])
            .unwrap();
        let text = br#"{"id":1,"status":"done"}"#;
        let mut wanted = (text.len() as u32).to_le_bytes().to_vec();
        wanted.extend_from_slice(&3u64.to_le_bytes());
        wanted.extend_from_slice(text);
        wanted.extend_from_slice(&[7, 8, 9]);
        let mut got = vec![0; wanted.len()];
        (&other).read_exact(&mut got).unwrap();
        assert_eq!(got, wanted);
    }

    #[test]
    fn what_is_sent_is_received_and_the_end_is_none() {
        let (sender, other) = pair();
        let receiver = Link::new(other, SEND_WAIT_S).unwrap();
        sender
            .send(&head(json!({"ask": "frame", "id": 5})), &[1, 2])
            .unwrap();
        let (found, pixels) = receiver.receive().unwrap().unwrap();
        assert_eq!(
            (Value::Object(found), pixels),
            (json!({"ask": "frame", "id": 5}), vec![1, 2])
        );
        sender.close();
        assert!(receiver.receive().unwrap().is_none());
    }

    #[test]
    fn answers_keep_the_order_of_their_fields_and_floats_stay_floats() {
        let (sender, other) = pair();
        let mut answer = Head::new();
        answer.insert("id".into(), Value::from(1));
        answer.insert("status".into(), Value::from("done"));
        answer.insert("hint_strength".into(), Value::from(1.0));
        answer.insert("hint".into(), Value::from(false));
        sender.send(&answer, &[]).unwrap();
        let mut got = vec![0; 12 + 62];
        let got_len = (&other).read(&mut got).unwrap();
        let text = String::from_utf8_lossy(&got[12..got_len]);
        assert_eq!(
            text,
            r#"{"id":1,"status":"done","hint_strength":1.0,"hint":false}"#
        );
    }

    #[test]
    fn a_message_that_is_none_ends_the_connection() {
        for bytes in [
            &b"GET / HTTP/1.1\r\n\r\n"[..],
            &[2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b'[', b']'][..],
        ] {
            let (receiver, mut other) = pair();
            other.write_all(bytes).unwrap();
            assert!(receiver.receive().is_err());
        }
    }

    #[test]
    fn a_message_cut_short_is_broken_not_ended() {
        let (receiver, mut other) = pair();
        other.write_all(&[9, 0, 0, 0]).unwrap();
        drop(other);
        assert!(receiver.receive().is_err());
    }

    #[test]
    fn bare_nan_and_infinity_are_read_as_what_no_number_field_takes() {
        let text = br#"{"a": NaN, "b": [-Infinity, Infinity], "c": "NaN is a word"}"#;
        let found = parse_head(text).unwrap();
        assert_eq!(
            Value::Object(found),
            json!({"a": "NaN", "b": ["-Infinity", "Infinity"], "c": "NaN is a word"})
        );
    }

    #[test]
    fn deep_heads_are_read() {
        let deep = "[".repeat(900) + &"]".repeat(900);
        assert!(parse_head(format!(r#"{{"a": {deep}}}"#).as_bytes()).is_ok());
    }

    #[test]
    fn truthiness_is_that_of_python() {
        let yes = [
            json!(true),
            json!(1),
            json!(0.5),
            json!("a"),
            json!([0]),
            json!({"a": 0}),
        ];
        let no = [
            json!(false),
            json!(0),
            json!(0.0),
            json!(""),
            json!([]),
            json!({}),
            Value::Null,
        ];
        assert!(yes.iter().all(|value| truthy(Some(value))));
        assert!(no.iter().all(|value| !truthy(Some(value))));
        assert!(!truthy(None));
    }

    #[test]
    fn a_job_reads_its_fields_and_the_defaults() {
        let job = Job::read(&head(json!({"ask": "clip", "height": 4, "width": 6, "frames": 9, "window": 3, "memory_share": 1}))).unwrap();
        assert_eq!(
            (job.height, job.width, job.frames, job.window),
            (4, 6, 9, 3)
        );
        assert_eq!(
            (
                job.memory_share,
                job.hint_strength,
                job.hint,
                job.low_memory
            ),
            (1.0, 0.95, false, false)
        );

        // a frame is a clip of one, whatever it says of `frames` and `window`
        let frame = Job::read(&head(
            json!({"ask": "frame", "height": 4, "width": 6, "frames": 0, "window": "x"}),
        ))
        .unwrap();
        assert_eq!((frame.frames, frame.window), (1, 1));

        let wrong = Job::read(&head(
            json!({"ask": "frame", "height": 4, "width": 6, "memory_share": 0}),
        ))
        .unwrap_err();
        assert_eq!(wrong.text, "memory_share is above 0 and at most 1");
    }

    #[test]
    fn pixels_must_be_a_plate_and_its_hint() {
        let job = Job::default();
        assert!(job.check(&[0; 6], Hint::Without).is_ok());
        assert_eq!(
            job.check(&[0; 6], Hint::With).unwrap_err().text,
            "6 bytes of pixels instead of 8"
        );
    }
}
