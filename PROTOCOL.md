# The keying service's protocol, version 1

A process per user keeps CorridorKey 2.0 loaded and keys for every program of that user. Constants and framing:
`klecks_key/link.py`. A client in 30 lines: `klecks_key/example.py`. Without a card: `klecks-key --fake` (green is
background).

## Finding it

| What | Where |
|---|---|
| Socket (unix, stream) | `$XDG_RUNTIME_DIR/klecks-key/key.sock` |
| Starter | `~/.local/bin/klecks-key` |
| Lock of the card | `$XDG_RUNTIME_DIR/klecks-key/card.lock` |
| Room it needs on the card | `$XDG_RUNTIME_DIR/klecks-key/reserve` |

Connect. If nobody listens, run the starter detached (`setsid --fork`, its stderr to `/dev/null` or a file, never to a pipe
nobody reads: a full one stops the service; it keeps a log itself) and try again: the socket is there in under a
second, the hello after torch is imported (seconds, on a busy disk a minute). Two starters at once are no problem, the
second service leaves. Without a job for 5 minutes the model leaves the card, after 30 minutes the service ends: expect a
hang-up on an old connection and connect again. 10 seconds after the last client hung up it ends, too: stay connected
while you may ask again soon, hang up when you are done.

## Messages

    4 bytes: size of the head | 8 bytes: size of the pixels | head: JSON object, UTF-8 | pixels

Sizes are unsigned and little endian; a head has at most 64 KiB, pixels at most 2 GiB. The service speaks first:

    {"service": 1, "loop": 2, "commit": "485f5e9…"}

`service` is this protocol's version. A client that knows another one sends `end` and starts the service again, which is
then the installed one; refused as `busy` or still another version, it stops with a sentence for its user. `loop` changes
when the same clip would come out different, `commit` is CorridorKey's: keep both with a result you want to continue.

## Pixels

Top row first, channels interleaved, no padding, little endian.

| What | Samples | Channels |
|---|---|---|
| Plate | float16 | R G B, linear Rec.709, may exceed 1 |
| Hint | float16 | 1, 0 to 1, the subject is 1; follows the plate directly |
| Key | float32 | R G B A: linear foreground, not premultiplied, not despilled; alpha 0 to 1 |

The model works at the plate's size, and the key has it too. For a smaller one, send a smaller plate:
`scale`, a field of earlier services, is refused (`bad`) unless it is 1.

## Jobs

Every question has an `id` of the client's choice, which its answers repeat. One job runs at a time, in the order asked.

**`frame`**: one picture on its own, with the plate (and hint) as pixels.

| Field | Default | |
|---|---|---|
| `height`, `width` | | of the plate, 1 or more |
| `hint` | false | a hint follows the plate |
| `hint_strength` | 0.95 | 0 to 1 |
| `memory_share` | 1.0 | at most this share of the card: above 0, at most 1 |
| `low_memory` | false | never the whole model on the card; slower |

Answer: `done` with `hint`, `hint_strength` as used, and the key. A newer `frame` of the same connection takes the
place of one that has not begun (`dropped`). `hint` is true as well for one that shows
nobody. While a clip waits or runs, a `frame` is refused (`busy`).

**`clip`**: frames that see each other. Fields as above without `hint` and `low_memory`, and

| Field | Default | |
|---|---|---|
| `frames` | | how many follow, 1 or more |
| `window` | | frames the model sees together, at most; 1 or more |
| `carry_strength` | 0.95 | 0 to 1: how much the matte of one window guides the next; 0: each window by its own hints |

Then one message per frame, in order: `{"plate": n, "hint": bool}` with the pixels. Answers: `started` with the `window`
that fits the card, before any key; `frame` with `frame: n` and the key, in order; `done`. Keys come while plates still go:
**send and receive in two threads**, or both sides wait for each other. A hint may come with any frame; where a matte was
carried over, that one counts. A hint below 0.05 everywhere shows nobody and counts as no hint,
also for `frame`. From a reference frame in the middle, key twice: on from it, and back from it with the frames reversed.

**`estimate`**: `height`, `width`, `frames`, `window`, `memory_share`. Answer: `done` with `need_gb`, `free_gb`
(GiB; what the service itself occupies counts as free) and the largest `window` that fits now, 0 when none does. It is
no job: it keeps neither the model on the card nor the service.

**`cancel`**: `id` of a job of this connection, which then ends as refused (`cancelled`). No answer of its own. It is read
in its turn: behind the plates of a clip it counts when the service has taken those. Hanging up is noticed at once and
cancels all jobs of the connection: the way to stop a clip that still sends plates.

**`release`**: empties the card and the memory; what waits is refused, what runs ends first, or with `"stop": true`
at the next point where it can stop. Until then may pass: the loading of the model, the first stage of a cycle (about 96
frames), one window, and the key being sent. So wait for the answer, without a short time limit. Without `stop` it also
waits for a download of missing models, which has no time limit; with it, for at most 10 seconds of that. Meanwhile
everybody is refused (`held`). Answer: `done`. Hanging up or `cancel` withdraws it.

**`park`**: takes the model off the card and keeps it in RAM, as 5 minutes without a job do; the next job brings it back.
For a program that needs room for a moment. Answer: `done`, or refused (`busy`) when a job of anybody waits or runs. A
service older than this question refuses it as `bad`.

**`end`**: ends a service without work, so that another version can start. Answer: `done`, then the service hangs up; or
refused (`busy`) when a job of anybody waits or runs.

`{"id", "status": "loading"}` may come before the first answer of a job, once or again and again: the model is being loaded,
which takes 20 seconds to some minutes. When its files are missing they are downloaded first (5 GB); then it comes every 10
seconds. A client that takes nothing for 60 seconds is hung up. Nothing is remembered from one job to the next.

## Refusals

`{"id", "status": "refused", "reason", "text"}`; `text` is for a log; for `failed` it is the end of the
error's trace, or what the download of the models said.

| Reason | |
|---|---|
| `held` | another program has the card for itself |
| `busy` | a clip waits or runs; for `end` and `park`: any job |
| `dropped` | a newer frame took its place |
| `cancelled` | by the client |
| `memory` | does not fit the card |
| `bad` | the question is wrong: a field missing or out of its range, pixels of another size |
| `failed` | anything else |

## The card for oneself

A program that must not share the card takes `card.lock` (flock, exclusive). The service holds it shared while its model is
on the card, and refuses with `held` when it cannot get it. The kernel frees the lock when its holder ends, also by a crash.

1. Try the lock without waiting.
2. Taken? Send `release`, then go to 1. For 5 seconds after a `release` the service refuses everybody, so this ends.
3. Keep the file open for as long as the card is needed.

## Room on the card

A program that keeps more of the card than it needs can leave the service its room. The service
holds `$XDG_RUNTIME_DIR/klecks-key/reserve` locked (flock, exclusive). It is empty until the first job, then has one line:

    4711 4608 0000:0D:00.0        the service's process, MiB it needs, the card's PCI address

- The MiB include what the process already occupies (NVML tells): the rest should stay free.
- Who gets the lock (shared, without waiting) reads a file of a service that is gone: it asks nothing.
- The need is that of the job: one frame with the whole model on the card (one model part at a time with `low_memory`), or a clip's window. It stays between jobs, so the next frame finds its room
  (after a clip that ran, the room of one frame); after 5 minutes without one, and with `release` or `park`, it is withdrawn.
- Others may make room only a moment later. A clip on a full card may get a small window or be refused with `memory`; a
  second try finds more. An estimate asks for nothing.

In Resolve, [resolve-linux-vst](https://github.com/shrippen/resolve-linux-vst) follows it.
