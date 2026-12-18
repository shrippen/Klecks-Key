//! What the service logs, and what it checks of a question before its turn: the twins of the rest of
//! `tests/test_service.py`.

use std::io::{Read, Write};

use serde_json::json;

use super::harness::*;
use super::*;
use crate::testing::until;

#[test]
fn the_log_tells_how_each_job_went() {
    // A line when a job begins, as the service may die in it, and one with its outcome; the trace of a failure.
    let running = Running::new();
    let client = running.client();
    ask_frame_with(&client, 1, (4, 6), json!({}));
    assert_eq!(answer(&client).0["status"], "done");
    until(|| {
        running
            .said()
            .contains("frame id 1, width 6, height 4: done, ")
    });
    assert!(
        running
            .said()
            .contains("frame id 1, width 6, height 4: begins")
    );

    on_frame(&running, |_, _| {
        Err(Fault::Failed("RuntimeError: CUDA out of memory".into()))
    });
    ask_frame(&client, 2);
    assert_eq!(head(&client)["reason"], "failed");
    let said = running.said();
    assert!(
        said.contains("frame id 2, width 1, height 1: failed (RuntimeError: CUDA out of memory), ")
    );
    assert!(said.contains("a job failed\nRuntimeError: CUDA out of memory"));
    assert!(!said.contains("pixels"));
}

#[test]
fn the_log_tells_of_clients_that_went() {
    // One that hung up while its key was sent has no key; one that waited had no turn.
    let running = Running::new();
    running.keyer.gate.clear();
    let (first, second) = (running.client(), running.client());
    ask_frame(&first, 1);
    until(|| running.keyer.began.is_set());
    ask_frame(&second, 2);
    running.wait_waiting(1);
    second.close();
    until(|| {
        running
            .said()
            .contains("frame id 2, width 1, height 1: its client hung up before its turn, ")
    });

    first.close();
    running.keyer.gate.set();
    until(|| after_begins(&running.said()).contains("frame id 1, width 1, height 1: "));
    assert!(
        running
            .said()
            .contains("frame id 1, width 1, height 1: its client hung up, ")
    );
}

#[test]
fn a_message_without_a_job_is_refused() {
    let running = Running::new();
    let client = running.client();
    say(&client, json!({"id": 1}));
    assert_eq!(head(&client)["reason"], "bad");
}

#[test]
fn the_log_says_hung_up_only_of_one_that_did() {
    // A cancel that comes while the key is sent changes nothing for the client: it has its key.
    let running = Running::new();
    on_frame(&running, |_, _| Ok(vec![0; BIG_KEY]));
    let client = running.client();
    ask_frame(&client, 1);
    until(|| running.service.lock().running.is_some());
    thread::sleep(Duration::from_millis(100));
    // the key is stuck in the socket's buffer: the cancel comes in the middle of its sending
    say(&client, json!({"ask": "cancel", "id": 1}));
    thread::sleep(Duration::from_millis(200));
    assert_eq!(answer(&client).0["status"], "done");
    until(|| {
        running
            .said()
            .contains("frame id 1, width 1, height 1: done, ")
            || running.said().contains("hung up")
    });
    assert!(!running.said().contains("hung up"));
}

fn the_log_says_hung_up_of_one_that_left_its_key(ask: &'static str) {
    // A key too big for the socket's buffer: the sending fails when the client closes in the middle of it.
    let running = Running::new();
    running.keyer.set_loaded();
    on_frame(&running, |_, _| Ok(vec![0; BIG_KEY]));
    on_clip(&running, |_, _, clip| {
        clip.give(json!(0), &vec![0; BIG_KEY])
    });
    let (client, mut raw) = running.raw_client();
    let head = json!({"ask": ask, "id": 1, "height": 1, "width": 1, "frames": 3, "window": 1});
    let pixels = if ask == "frame" { plate(1) } else { Vec::new() };
    client.send(&obj(head), &pixels).unwrap();
    assert_eq!(raw.read(&mut [0u8; 1]).unwrap(), 1);
    client.close();
    until(|| after_begins(&running.said()).contains(&format!("{ask} id 1")));
    let said = running.said();
    assert!(after_begins(&said).contains("its client hung up"), "{said}");
}

#[test]
fn the_log_says_hung_up_of_one_that_left_its_key_of_a_frame() {
    the_log_says_hung_up_of_one_that_left_its_key("frame");
}

#[test]
fn the_log_says_hung_up_of_one_that_left_its_key_of_a_clip() {
    the_log_says_hung_up_of_one_that_left_its_key("clip");
}

#[test]
fn a_client_cannot_fill_the_log() {
    // Only sizes and numbers of a job are written; what else it sends may be long, private or deep.
    let running = Running::new();
    let deep = (0..900).fold(json!([]), |inside, _| json!([inside]));
    let client = running.client();
    let secret = "/home/x/secret.mov".repeat(1000);
    let first =
        json!({"ask": "frame", "id": secret, "width": deep, "height": u64::MAX, "window": true});
    say(&client, first);
    assert_eq!(head(&client)["reason"], "bad");
    let second = json!({"ask": "frame", "id": secret, "width": 1, "height": 1, "window": deep});
    client.send(&obj(second), &plate(1)).unwrap();
    assert_eq!(answer(&client).0["status"], "done");
    until(|| running.said().contains("done"));
    let said = running.said();
    assert!(
        !said.contains("secret") && said.len() < 500,
        "{}",
        said.len()
    );
}

#[test]
fn wrong_question_is_refused_before_its_turn() {
    // Not somewhere in the keyer, where it looks like a fault of the service.
    let cases = [
        (json!({"height": null}), "height is a whole number above 0"),
        (json!({"width": 1.5}), "width is a whole number above 0"),
        (json!({"frames": 0}), "frames is a whole number above 0"),
        (json!({"window": true}), "window is a whole number above 0"),
        (
            json!({"scale": 0.5}),
            "scale is gone: the model works at the plate's size, so send a smaller plate",
        ),
        (
            json!({"memory_share": 1.1}),
            "memory_share is above 0 and at most 1",
        ),
        (
            json!({"hint_strength": -0.1}),
            "hint_strength is at least 0 and at most 1",
        ),
        (
            json!({"carry_strength": "1"}),
            "carry_strength is at least 0 and at most 1",
        ),
    ];
    let running = Running::new();
    let client = running.client();
    for (change, text) in cases {
        for ask in ["clip", "estimate"] {
            say(
                &client,
                with(with(estimate(), json!({"ask": ask})), change.clone()),
            );
            let wanted = json!({"id": 1, "status": "refused", "reason": "bad", "text": text});
            assert_eq!(head(&client), wanted, "{change} for {ask}");
        }
    }
    assert!(!running.keyer.began.is_set());
}

#[test]
fn wrong_question_of_a_number_that_is_none() {
    // Python's json.dumps writes NaN, which a parser for JSON refuses: it is read, and refused as a wrong field.
    let running = Running::new();
    let (client, mut raw) = running.raw_client();
    for ask in ["clip", "estimate"] {
        let text = format!(
            r#"{{"ask":"{ask}","id":1,"height":1,"width":1,"frames":1,"window":8,"carry_strength":NaN}}"#
        );
        raw.write_all(&(text.len() as u32).to_le_bytes()).unwrap();
        raw.write_all(&0u64.to_le_bytes()).unwrap();
        raw.write_all(text.as_bytes()).unwrap();
        let wanted = json!({"id": 1, "status": "refused", "reason": "bad", "text": "carry_strength is at least 0 and at most 1"});
        assert_eq!(head(&client), wanted);
    }
    assert!(!running.keyer.began.is_set());
}

#[test]
fn missing_field_is_named() {
    let running = Running::new();
    let client = running.client();
    say(
        &client,
        json!({"ask": "clip", "id": 1, "height": 1, "width": 1, "frames": 2}),
    );
    assert_eq!(head(&client)["text"], "window is missing");
    client
        .send(
            &obj(json!({"ask": "frame", "id": 2, "width": 1})),
            &plate(0),
        )
        .unwrap();
    assert_eq!(head(&client)["text"], "height is missing");
}

#[test]
fn pixels_of_another_size_are_refused() {
    let running = Running::new();
    running.keyer.set_loaded();
    let client = running.client();
    ask_frame_with(&client, 1, SMALL, json!({"hint": true}));
    let wanted = json!({"id": 1, "status": "refused", "reason": "bad", "text": "6 bytes of pixels instead of 8"});
    assert_eq!(head(&client), wanted);
    ask_clip(&client, 2, Sent::Only(1));
    client
        .send(&obj(json!({"plate": 1, "hint": true})), &plate(1))
        .unwrap();
    assert_eq!(statuses(&client, 2), ["started", "frame"]);
    assert_eq!(head(&client)["text"], "6 bytes of pixels instead of 8");
}

/// The fields of PROTOCOL.md's tables that have a default (`false` or a number), with it.
fn protocol_defaults() -> Vec<(String, String)> {
    let text =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("PROTOCOL.md")).unwrap();
    let mut said = Vec::new();
    for line in text.lines() {
        let Some((name, rest)) = line.strip_prefix("| `").and_then(|row| row.split_once("` | ")) else {
            continue;
        };
        let default = rest.split(" |").next().unwrap_or_default();
        let is_default = default == "false"
            || (!default.is_empty() && default.chars().all(|c| c.is_ascii_digit() || c == '.'));
        if name.chars().all(|c| c.is_alphanumeric() || c == '_') && is_default {
            said.push((name.to_string(), default.to_string()));
        }
    }
    said
}

/// What a job read from a bare frame has for the field `name`.
fn job_default(job: &Job, name: &str) -> String {
    match name {
        "hint" => job.hint.to_string(),
        "low_memory" => job.low_memory.to_string(),
        "hint_strength" => job.hint_strength.to_string(),
        "carry_strength" => job.carry_strength.to_string(),
        "memory_share" => job.memory_share.to_string(),
        other => panic!("{other} has a default in PROTOCOL.md and none here"),
    }
}

#[test]
fn defaults_are_those_of_the_protocol() {
    // PROTOCOL.md names each field's default in its tables.
    let said = protocol_defaults();
    let job = Job::read(&obj(json!({"ask": "frame", "height": 1, "width": 1}))).unwrap();
    assert_eq!(said.len(), 5);
    for (name, default) in said {
        let found = job_default(&job, &name);
        let same = if default == "false" {
            found == default
        } else {
            found.parse::<f64>() == default.parse::<f64>()
        };
        assert!(same, "{name}: {found} is not {default}");
    }
}
