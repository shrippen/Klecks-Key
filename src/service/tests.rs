//! The keying service's queue: who gets the card, who is refused, what a hang-up ends (a test keyer, no card).
//!
//! The twins of `tests/test_service.py` (the rest is in `checks.rs`).

use std::fs::File;
use std::io::Write;

use serde_json::json;

use super::harness::*;
use super::*;
use crate::testing::{PATIENCE, until};

#[test]
fn frame_comes_back_with_what_was_used() {
    let running = Running::new();
    running.keyer.set_loaded();
    let client = running.client();
    ask_frame_with(&client, 3, SMALL, json!({"hint_strength": 0.5}));
    let wanted = json!({"id": 3, "status": "done", "hint": false, "hint_strength": 0.5});
    assert_eq!(message(&client), (wanted, plate(3)));
}

#[test]
fn room_is_asked_for_before_the_model_is_loaded() {
    let running = Running::new();
    let keyer = Arc::clone(&running.keyer);
    let load = move |_: Check| {
        keyer.claimed.lock().unwrap().push("load".into());
        Ok(())
    };
    running.keyer.over.lock().unwrap().load = Some(Arc::new(load));
    let client = running.client();
    ask_frame_with(&client, 1, (1, 2), json!({}));
    answer(&client);
    assert_eq!(running.keyer.claimed(), ["2", "load"]);
}

#[test]
fn clip_gives_every_frame_while_it_is_sent() {
    let running = Running::new();
    running.keyer.set_loaded();
    let client = running.client();
    let count = 3 * READ_AHEAD as u64;
    thread::scope(|scope| {
        scope.spawn(|| ask_clip(&client, count, Sent::All));
        assert_eq!(
            head(&client),
            json!({"id": 7, "status": "started", "window": 4})
        );
        for n in 0..count {
            let wanted = json!({"id": 7, "status": "frame", "frame": n});
            assert_eq!(message(&client), (wanted, plate(n as u8)));
        }
        assert_eq!(head(&client)["status"], "done");
    });
}

#[test]
fn newer_frame_takes_the_place_of_a_waiting_one() {
    let running = Running::new();
    running.keyer.set_loaded();
    running.keyer.gate.clear();
    let (client, other) = (running.client(), running.client());
    ask_frame(&client, 1);
    assert!(running.keyer.began.wait(PATIENCE));
    ask_frame(&other, 9);
    running.wait_waiting(1);
    ask_frame(&client, 2);
    ask_frame(&client, 3);
    let wanted = json!({"id": 2, "status": "refused", "reason": "dropped", "text": "a newer frame was asked for"});
    assert_eq!(head(&client), wanted);
    running.keyer.gate.set();
    assert_eq!(
        [head(&client)["id"].clone(), head(&client)["id"].clone()],
        [json!(1), json!(3)]
    );
    assert_eq!(head(&other)["id"], 9);
    assert_eq!(running.keyer.log(), ["frame 1", "frame 9", "frame 3"]);
}

#[test]
fn frame_is_refused_during_a_clip() {
    let running = Running::new();
    running.keyer.gate.clear();
    let (client, keying) = (running.client(), running.client());
    ask_clip(&keying, 1, Sent::All);
    assert!(running.keyer.began.wait(PATIENCE));
    ask_frame(&client, 1);
    assert_eq!(head(&client)["reason"], "busy");
}

#[test]
fn hang_up_ends_a_clip() {
    let running = Running::new();
    running.keyer.set_loaded();
    running.keyer.gate.clear();
    let gone = running.client();
    ask_clip(&gone, 1, Sent::All);
    assert!(running.keyer.began.wait(PATIENCE));
    gone.close();

    let client = running.client();
    // its turn comes only when the clip above is over
    ask_clip(&client, 1, Sent::Only(0));
    assert_eq!(head(&client)["status"], "started");
}

#[test]
fn release_empties_the_card_for_the_lock() {
    // As Klecks takes the card for a splat run: ask, then take the lock.
    let running = Running::new();
    running.keyer.gate.clear();
    let (client, waiting, klecks) = (running.client(), running.client(), running.client());
    ask_clip(&client, 1, Sent::All);
    assert!(running.keyer.began.wait(PATIENCE));
    ask_clip(&waiting, 1, Sent::All);
    running.wait_waiting(1);
    {
        let lock = File::open(&running.lock).unwrap();
        assert!(!take(&lock), "a job runs");
        say(&klecks, json!({"ask": "release", "id": 1, "stop": true}));
        assert_eq!(head(&klecks), json!({"id": 1, "status": "done"}));
        assert_eq!(running.keyer.log().last().map(String::as_str), Some("drop"));
        assert_eq!(statuses(&client, 2), ["loading", "started"]);
        assert_eq!(
            [
                head(&client)["reason"].clone(),
                head(&waiting)["reason"].clone()
            ],
            ["held", "held"]
        );

        ask_frame(&client, 2);
        assert_eq!(
            head(&client)["reason"],
            "held",
            "the holder needs a moment to take the lock"
        );
        assert!(take(&lock));
        thread::sleep(Duration::from_secs_f64(QUIET_FOR_TESTS_S));
        ask_frame(&client, 3);
        assert_eq!(head(&client)["reason"], "held");
        say(&client, estimate());
        assert_eq!(head(&client)["reason"], "held");
    }

    // the lock is free, as after a crash of its holder
    running.keyer.gate.set();
    ask_frame(&client, 5);
    assert_eq!(statuses(&client, 2), ["loading", "done"]);
}

#[test]
fn release_without_stop_waits_for_the_job() {
    let running = Running::new();
    running.keyer.gate.clear();
    let (client, klecks) = (running.client(), running.client());
    ask_frame(&client, 1);
    assert!(running.keyer.began.wait(PATIENCE));
    say(&klecks, json!({"ask": "release", "id": 1}));
    thread::sleep(Duration::from_millis(100));
    assert!(!running.keyer.log().contains(&"drop".to_string()));
    running.keyer.gate.set();
    assert_eq!(statuses(&client, 2), ["loading", "done"]);
    assert_eq!(head(&klecks)["status"], "done");
    assert_eq!(running.keyer.log(), ["frame 1", "drop"]);
}

#[test]
fn park_leaves_the_card_until_the_next_job() {
    // As resolve-linux-vst asks for it when Resolve's encoder finds no room.
    let running = Running::new();
    let (client, resolve) = (running.client(), running.client());
    ask_frame(&client, 1);
    assert_eq!(statuses(&client, 2), ["loading", "done"]);
    running.wait_idle();
    say(&resolve, json!({"ask": "park", "id": 1}));
    assert_eq!(head(&resolve), json!({"id": 1, "status": "done"}));
    assert_eq!(running.keyer.log(), ["frame 1", "park"]);
    assert!(take(&File::open(&running.lock).unwrap()));

    ask_frame(&client, 2);
    assert_eq!(
        head(&client)["status"],
        "done",
        "neither refused nor loaded again"
    );
}

#[test]
fn park_takes_no_job_away() {
    let running = Running::new();
    running.keyer.set_loaded();
    running.keyer.gate.clear();
    let (client, resolve) = (running.client(), running.client());
    ask_frame(&client, 1);
    assert!(running.keyer.began.wait(PATIENCE));
    say(&resolve, json!({"ask": "park", "id": 1}));
    assert_eq!(head(&resolve)["reason"], "busy");
    running.keyer.gate.set();
    assert_eq!(head(&client)["status"], "done");
    assert!(!running.keyer.log().contains(&"park".to_string()));
}

#[test]
fn estimate_and_unknown_question() {
    let running = Running::new();
    let client = running.client();
    // an older Klecks still sends that scale
    for ask in [estimate(), with(estimate(), json!({"scale": 1.0}))] {
        say(&client, ask);
        let wanted =
            json!({"id": 1, "status": "done", "need_gb": 1.0, "free_gb": 2.0, "window": 8});
        assert_eq!(head(&client), wanted);
    }
    say(&client, json!({"ask": "sing", "id": 2}));
    assert_eq!(head(&client)["reason"], "bad");
}

#[test]
fn garbage_ends_only_its_own_connection() {
    let running = Running::new();
    running.keyer.set_loaded();
    let mut sock = UnixStream::connect(&running.path).unwrap();
    sock.write_all(b"GET / HTTP/1.1\r\n\r\n").unwrap();
    let client = running.client();
    ask_frame(&client, 1);
    assert_eq!(head(&client)["status"], "done");
}

#[test]
fn idle_service_parks_the_model_then_ends() {
    let running = Running::times(|times| (times.park_after, times.end_after) = (0.1, 0.4));
    running.keyer.set_loaded();
    let client = running.client();
    ask_frame(&client, 1);
    assert_eq!(head(&client)["status"], "done");
    running.wait_ended();
    assert_eq!(running.keyer.log(), ["frame 1", "park"]);
}

#[test]
fn service_ends_soon_after_the_last_client_left() {
    // A host that was closed must not keep the card for minutes.
    let running = Running::times(|times| times.left_after = 0.2);
    running.keyer.set_loaded();
    let (first, last) = (running.client(), running.client());
    ask_frame(&first, 1);
    assert_eq!(head(&first)["status"], "done");

    first.close();
    thread::sleep(Duration::from_millis(500));
    assert!(running.alive(), "a client is still there");

    last.close();
    running.wait_ended();
    assert_eq!(
        running.keyer.log(),
        ["frame 1"],
        "parking would only take time"
    );
}

#[test]
fn who_comes_at_the_end_is_hung_up_without_a_hello() {
    // Programs start the service again only when no hello came; after it their job would be lost.
    let running = Running::times(|times| times.left_after = 0.1);
    running.client().close();
    running.wait_ended();
    assert!(connect(&running.path).receive().unwrap().is_none());
}

#[test]
fn a_client_back_in_time_keeps_the_service() {
    // Programs open a connection for every job.
    let running = Running::times(|times| times.left_after = 0.5);
    running.keyer.set_loaded();
    running.client().close();
    let client = running.client();
    thread::sleep(Duration::from_millis(800));
    ask_frame(&client, 1);
    assert_eq!(head(&client)["status"], "done");
}

#[test]
fn service_waits_for_its_first_client() {
    let running = Running::times(|times| times.left_after = 0.1);
    thread::sleep(Duration::from_millis(400));
    assert!(running.alive());
}

#[test]
fn an_estimate_is_no_job() {
    // A program that asks again and again until a clip fits must not keep the model on the card.
    let running = Running::times(|times| (times.park_after, times.end_after) = (0.3, 0.9));
    running.keyer.set_loaded();
    let client = running.client();
    ask_frame(&client, 1);
    assert_eq!(head(&client)["status"], "done");

    let asked_until = Instant::now() + 3 * SECOND;
    while running.alive() && Instant::now() < asked_until {
        // an error: it ended
        if client
            .send(&obj(estimate()), &[])
            .and_then(|()| client.receive())
            .is_err()
        {
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }

    thread::sleep(Duration::from_millis(500));
    assert_eq!(running.keyer.log(), ["frame 1", "park"]);
    assert!(!running.alive());
}

#[test]
fn parked_model_leaves_the_lock() {
    let running = Running::times(|times| times.park_after = 0.1);
    let client = running.client();
    ask_frame(&client, 1);
    assert_eq!(answer(&client).0["status"], "done");
    let lock = File::open(&running.lock).unwrap();
    assert!(!take(&lock), "the model is on the card");
    until(|| take(&lock));
    assert_eq!(running.keyer.log(), ["frame 1", "park"]);
}

#[test]
fn end_stops_an_idle_service_only() {
    // So a client can make room for a newer version, and never takes another client's work away.
    let running = Running::new();
    running.keyer.gate.clear();
    let (client, other) = (running.client(), running.client());
    running.keyer.set_loaded();
    ask_frame(&other, 1);
    assert!(running.keyer.began.wait(PATIENCE));
    say(&client, json!({"ask": "end", "id": 2}));
    assert_eq!(head(&client)["reason"], "busy");

    running.keyer.gate.set();
    assert_eq!(head(&other)["status"], "done");
    running.wait_idle();
    say(&client, json!({"ask": "end", "id": 3}));
    assert_eq!(head(&client), json!({"id": 3, "status": "done"}));
    running.wait_ended();
}

#[test]
fn long_load_keeps_telling_and_can_be_stopped() {
    // The first one may download the models: the client must see that it goes on, and may give up.
    let running = Running::new();
    let ticks = Arc::new(Ticks::new());
    let waiting = Arc::clone(&ticks);
    let load = move |still: Check| -> Result<(), Fault> {
        loop {
            waiting.acquire();
            still()?;
        }
    };
    running.keyer.over.lock().unwrap().load = Some(Arc::new(load));
    let client = running.client();
    ask_frame(&client, 1);
    ticks.release();
    assert_eq!(statuses(&client, 2), ["loading", "loading"]);
    say(&client, json!({"ask": "cancel", "id": 1}));
    running.wait_stopped();
    ticks.release();
    assert_eq!(head(&client)["reason"], "cancelled");
}

#[test]
fn failure_tells_where() {
    let running = Running::new();
    running.keyer.set_loaded();
    on_frame(&running, |_, _| panic!("KeyError: 'a bug'"));
    let client = running.client();
    ask_frame(&client, 1);
    assert_eq!(
        head(&client)["reason"],
        "failed",
        "a bug of the service is no wrong question"
    );
    on_frame(&running, |_, pixels| {
        Ok(vec![0; 1 / (pixels.len() - pixels.len())])
    });
    ask_frame(&client, 2);
    let answer = head(&client);
    assert_eq!(answer["reason"], "failed");
    assert!(
        answer["text"]
            .as_str()
            .unwrap()
            .ends_with("attempt to divide by zero")
    );
}

#[test]
fn client_that_stops_reading_loses_the_card() {
    let running = Running::times(|times| times.send_wait = SHORT_SEND_S);
    running.keyer.set_loaded();
    let (stuck, client) = (running.client(), running.client());
    // its answer is never read
    ask_frame_with(&stuck, 1, BIG, json!({}));
    until(|| !running.keyer.log().is_empty());
    ask_frame(&client, 2);
    assert_eq!(
        head(&client),
        with(json!({"id": 2, "status": "done"}), used())
    );
}

#[test]
fn cancel_ends_one_job_and_keeps_the_connection() {
    let running = Running::new();
    running.keyer.set_loaded();
    running.keyer.gate.clear();
    let client = running.client();
    ask_clip(&client, 2, Sent::All);
    assert!(running.keyer.began.wait(PATIENCE));
    say(&client, json!({"ask": "cancel", "id": 7}));
    assert_eq!(head(&client)["status"], "started");
    assert_eq!(
        head(&client),
        json!({"id": 7, "status": "refused", "reason": "cancelled", "text": "stopped"})
    );
    running.keyer.gate.set();
    ask_frame(&client, 8);
    assert_eq!(head(&client)["id"], 8);
}

#[test]
fn cancel_takes_a_waiting_clip_out_of_the_queue() {
    let running = Running::new();
    running.keyer.set_loaded();
    running.keyer.gate.clear();
    let (other, client) = (running.client(), running.client());
    ask_frame(&other, 1);
    assert!(running.keyer.began.wait(PATIENCE));
    ask_clip(&client, 2, Sent::All);
    say(&client, json!({"ask": "cancel", "id": 7}));
    assert_eq!(
        head(&client)["reason"],
        "cancelled",
        "said while the other client's job still runs"
    );
    ask_frame(&client, 8);
    running.keyer.gate.set();
    assert_eq!(
        head(&client),
        with(json!({"id": 8, "status": "done"}), used()),
        "the clip no longer counts"
    );
}

/// The connection's thread stops reading when enough plates wait; a hang-up must end the clip all the same.
fn hang_up_is_seen_behind_waiting_plates(runs: Runs) {
    let running = Running::new();
    running.keyer.set_loaded();
    running.keyer.gate.clear();
    let (other, gone) = (running.client(), running.client());
    if matches!(runs, Runs::No) {
        ask_frame(&other, 1);
        assert!(running.keyer.began.wait(PATIENCE));
    }
    ask_clip(&gone, 3 * READ_AHEAD as u64, Sent::All);
    running.wait_clip_backed_up();
    gone.close();
    running.wait_no_clip();
}

#[test]
fn hang_up_is_seen_behind_waiting_plates_of_a_running_clip() {
    hang_up_is_seen_behind_waiting_plates(Runs::Yes);
}

#[test]
fn hang_up_is_seen_behind_waiting_plates_of_a_waiting_clip() {
    hang_up_is_seen_behind_waiting_plates(Runs::No);
}

#[test]
fn release_lets_its_own_clip_end() {
    // The plates come on the connection that asked for the release.
    let running = Running::new();
    running.keyer.set_loaded();
    let client = running.client();
    ask_clip(&client, 5, Sent::Only(2));
    assert_eq!(statuses(&client, 3), ["started", "frame", "frame"]);
    say(&client, json!({"ask": "release", "id": 9}));
    for n in 2..5 {
        client.send(&obj(json!({"plate": n})), &plate(n)).unwrap();
    }
    assert_eq!(statuses(&client, 4), ["frame", "frame", "frame", "done"]);
    assert_eq!(head(&client), json!({"id": 9, "status": "done"}));
}

fn release_given_up_frees_the_service(ends: Ends) {
    let running = Running::new();
    running.keyer.set_loaded();
    running.keyer.gate.clear();
    let (keying, klecks, client) = (running.client(), running.client(), running.client());
    ask_frame(&keying, 1);
    assert!(running.keyer.began.wait(PATIENCE));
    say(&klecks, json!({"ask": "release", "id": 2}));
    running.wait_releasing(Releasing::Yes);
    match ends {
        Ends::HangsUp => klecks.close(),
        Ends::Cancels => {
            say(&klecks, json!({"ask": "cancel", "id": 2}));
            assert_eq!(head(&klecks)["reason"], "cancelled");
        }
    }
    running.wait_releasing(Releasing::No);
    ask_frame(&client, 3);
    running.keyer.gate.set();
    assert_eq!(head(&client)["status"], "done");
}

#[test]
fn release_given_up_by_hanging_up_frees_the_service() {
    release_given_up_frees_the_service(Ends::HangsUp);
}

#[test]
fn release_given_up_by_cancelling_frees_the_service() {
    release_given_up_frees_the_service(Ends::Cancels);
}

#[test]
fn stopped_by_a_release_that_is_given_up() {
    // The client did not cancel, so it must not be told so.
    let running = Running::new();
    running.keyer.set_loaded();
    running.keyer.gate.clear();
    let (keying, klecks) = (running.client(), running.client());
    let keyer = Arc::clone(&running.keyer);
    on_clip(&running, move |_, _, clip| {
        keyer.began.set();
        keyer.gate.wait_for_ever();
        clip.check()
    });
    ask_clip(&keying, 1, Sent::All);
    assert!(running.keyer.began.wait(PATIENCE));
    say(&klecks, json!({"ask": "release", "id": 1, "stop": true}));
    running.wait_releasing(Releasing::Yes);
    klecks.close();
    running.wait_releasing(Releasing::No);
    running.keyer.gate.set();
    assert_eq!(head(&keying)["reason"], "held");
}

#[test]
fn own_cancel_stays_the_reason() {
    // A release that comes after it changes nothing.
    let running = Running::new();
    running.keyer.set_loaded();
    running.keyer.gate.clear();
    let (client, klecks) = (running.client(), running.client());
    ask_frame(&client, 1);
    assert!(running.keyer.began.wait(PATIENCE));
    say(&client, json!({"ask": "cancel", "id": 1}));
    running.wait_stopped();
    say(&klecks, json!({"ask": "release", "id": 2, "stop": true}));
    running.wait_releasing(Releasing::Yes);
    running.keyer.gate.set();
    assert_eq!(head(&client)["reason"], "cancelled");
}

#[test]
fn cancelled_frame_gives_no_key() {
    let running = Running::new();
    running.keyer.set_loaded();
    running.keyer.gate.clear();
    let client = running.client();
    ask_frame(&client, 1);
    assert!(running.keyer.began.wait(PATIENCE));
    say(&client, json!({"ask": "cancel", "id": 1}));
    running.wait_stopped();
    running.keyer.gate.set();
    assert_eq!(head(&client)["reason"], "cancelled");
}

#[test]
fn ended_clip_keeps_no_plates() {
    let running = Running::new();
    running.keyer.set_loaded();
    running.keyer.gate.clear();
    let client = running.client();
    ask_clip(&client, 6, Sent::All);
    assert!(running.keyer.began.wait(PATIENCE));
    running.wait_plates(5);
    let task = running.running_job();
    say(&client, json!({"ask": "cancel", "id": 7}));
    assert_eq!(statuses(&client, 2), ["started", "refused"]);
    running.wait_idle();
    assert!(task.plates.is_empty());
}

#[test]
fn ended_clip_keeps_no_plate_that_waited() {
    // The connection's thread waits with one more plate when the clip ends.
    let running = Running::new();
    running.keyer.set_loaded();
    running.keyer.gate.clear();
    let (client, klecks) = (running.client(), running.client());
    ask_clip(&client, 3 * READ_AHEAD as u64, Sent::All);
    running.wait_plates_full();
    let task = running.running_job();
    say(&klecks, json!({"ask": "release", "id": 1, "stop": true}));
    assert_eq!(head(&klecks)["status"], "done");
    // answered once all plates are read
    say(&client, json!({"ask": "sing", "id": 9}));
    assert_eq!(statuses(&client, 3), ["started", "refused", "refused"]);
    assert!(task.plates.is_empty());
}

#[test]
fn two_threads_may_end_a_job() {
    // The worker and the connection's thread empty the same queue; one may find it empty after a look at it.
    let (sock, _other) = UnixStream::pair().unwrap();
    let link = Arc::new(Link::new(sock, link::SEND_WAIT_S).unwrap());
    let task = Arc::new(Task::new(
        link,
        obj(json!({"ask": "clip"})),
        Vec::new(),
        Log::new(),
    ));
    for n in 0..READ_AHEAD as u8 {
        let plate = Plate {
            head: obj(json!({"plate": n})),
            pixels: plate(n),
        };
        assert!(task.plates.put(plate, Duration::ZERO).is_ok());
    }
    let ending: Vec<_> = (0..2)
        .map(|_| {
            let task = Arc::clone(&task);
            thread::spawn(move || task.end(OVER))
        })
        .collect();
    for thread in ending {
        thread.join().unwrap();
    }
    assert_eq!(task.ended(), Some(OVER));
    assert!(task.plates.is_empty());
}

#[test]
fn first_reason_of_an_end_counts() {
    let (sock, _other) = UnixStream::pair().unwrap();
    let link = Arc::new(Link::new(sock, link::SEND_WAIT_S).unwrap());
    let task = Task::new(link, obj(json!({"ask": "clip"})), Vec::new(), Log::new());
    task.stop(link::HELD);
    task.stop(HUNG_UP);
    task.end(OVER);
    assert_eq!(task.ended(), Some(link::HELD));
}

#[test]
fn key_cut_short_ends_the_connection() {
    // Nothing may follow half a key: the client would take it for the rest.
    let running = Running::times(|times| times.send_wait = SHORT_SEND_S);
    running.keyer.set_loaded();
    let stuck = running.client();
    ask_frame_with(&stuck, 1, BIG, json!({}));
    until(|| !running.keyer.log().is_empty());
    // the service gives up on the first key
    thread::sleep(Duration::from_millis(500));
    let result = try_frame(&stuck, 2, BIG, json!({})).and_then(|()| stuck.receive());
    assert!(result.is_err());
}

#[test]
fn slow_client_holds_up_nobody() {
    let running = Running::new();
    running.keyer.set_loaded();
    let (slow, client) = (running.client(), running.client());
    // its key is never read
    ask_frame_with(&slow, 1, BIG, json!({}));
    until(|| !running.keyer.log().is_empty());
    ask_frame(&slow, 2);
    // 2 is dropped, which nobody reads either
    ask_frame(&slow, 3);
    thread::sleep(Duration::from_millis(200));
    let began = Instant::now();
    say(&client, estimate());
    assert_eq!(head(&client)["status"], "done");
    let klecks = running.client();
    say(&klecks, json!({"ask": "cancel", "id": 1}));
    say(&klecks, estimate());
    assert_eq!(head(&klecks)["status"], "done");
    assert!(began.elapsed() < SECOND);
}

#[test]
fn estimate_does_not_keep_the_card() {
    let running = Running::new();
    let client = running.client();
    say(&client, estimate());
    assert_eq!(head(&client)["status"], "done");
    assert!(
        take(&File::open(&running.lock).unwrap()),
        "no model is on the card"
    );
}

#[test]
fn estimate_that_fails_is_answered() {
    let running = Running::new();
    running.keyer.over.lock().unwrap().estimate = Some(Arc::new(|_| {
        Err(Fault::Failed("RuntimeError: CUDA".into()))
    }));
    let client = running.client();
    say(&client, estimate());
    assert_eq!(head(&client)["reason"], "failed");
}

#[test]
fn estimate_that_panics_is_answered() {
    // A keyer's panic in an estimate once ended the connection's thread without an answer and without leaving: the
    // service then counted the client for ever and never ended.
    let running = Running::new();
    running.keyer.over.lock().unwrap().estimate = Some(Arc::new(|_| panic!("the card is gone")));
    let client = running.client();
    say(&client, estimate());
    let said = head(&client);
    assert_eq!(said["reason"], "failed");
    assert!(said["text"].as_str().unwrap().contains("the card is gone"));
    say(&client, estimate());
    assert_eq!(head(&client)["reason"], "failed", "the service still answers");
}
