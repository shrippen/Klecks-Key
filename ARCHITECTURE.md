# Architecture

How this repository is meant to be built. Where the code differs today is listed under
"Known deviations". Change this file in the PR that changes the structure.

## What it does

The green screen keying of Klecks: one service per user keeps the free CorridorKey 2.0 model loaded and keys
frames for every program of that user that asks on a unix socket (Klecks, an OFX plugin for Resolve and Fusion,
others). It takes frames in Linear Rec.709 and gives back the alpha and the raw foreground, nothing else. It is a
repository of its own only because it is derived from CorridorKey and stands under its licence (`NOTICE.md`).

## Building blocks

klecks-key is a Rust program (owner, 18.12.2026). Only CorridorKey's model stays Python: its code runs in an
interpreter embedded in the process (`corridor.rs`), and the tensors are shared with it on the card, not copied.

| Path | Its one task |
|---|---|
| `PROTOCOL.md` | The contract with clients, written for outsiders: where the socket is, the messages, the pixels, the jobs, the refusals, the lock of the card. |
| `src/link.rs` | The bytes on the socket: how a message is framed, the names of jobs, answers and refusal reasons, `SERVICE_VERSION`; what a job for the model says, read and checked once (`Job`). |
| `src/main.rs` | The process: one per user (a second one leaves), opens the socket, then starts the rest and picks the keyer. |
| `src/service.rs` | Whose turn it is: the queue, one job at a time, cancelling, `release`, `park`, the lock of the card, leaving the card and ending when idle. Defines what a keyer is (`Keyer`) and what it sees of a clip (`Clip`). |
| `src/journal.rs` | The service's log file and what limits it. |
| `src/reserve.rs` | The file that asks other programs to leave room on the card: its form and its lock. |
| `src/keeper.rs` | The keyer with the model: has `setup.sh` fetch missing models, loads it once, keeps it, moves it on and off the card; turns a job into a run of the loop (a hint on any frame, both strengths, an end). |
| `src/render.rs` | The loop over one job: frames in, window by window through the model's groups, each finished frame out at once; tensors on the card through `tch`. |
| `src/corridor.rs` | The only door to Python: loads CorridorKey's model, runs its groups and borrows its helpers (colour views, foundation inputs, the render of a result), with tensors handed over without a copy. |
| `src/plan.rs` | The loop's order (windows, cycles) and what a window needs on the card, as plain arithmetic; `LOOP_VERSION`. |
| `src/fake.rs`, `klecks_key/example.py` | For writing a client: a keyer without model or card (`klecks-key --fake`), and a whole client in 30 lines. |
| `Cargo.toml`, `Cargo.lock`, `build.rs` | The build: the crates and their versions; `build.rs` links the Python and libtorch of the installation `setup.sh` made. |
| `setup.sh`, `setup/` | The installation outside the repository: CorridorKey at the commit measured with, the weights, its Python with pinned packages, one patch, the build of this program, the starter `~/.local/bin/klecks-key`. |
| `tests/` | `test_serve.py`, `test_setup.py`: the program and the installation from outside, as a client sees them. Everything else is tested in Rust, beside its code; `src/testing.rs` holds what those tests share. |
| `README.md`, `NOTICE.md`, `LICENSE` | For whoever gets the repository: needs, setup, what the licence asks. |

## Layers

Each block uses only what its arrow points to.

```
 clients: Klecks' driver, the OFX plugin, example.py      other repositories, other processes
        │  PROTOCOL.md on the socket; card.lock to have the card alone
        ▼
 main.rs        the process, the socket ──► link.rs, plan.rs    their versions, for the hello
        │
        ▼
 service.rs     whose turn ──► link.rs    the bytes on the socket
        │  Keyer, Clip (the interface, defined in service.rs)
        ▼
 keeper.rs      the model, kept loaded ──► plan.rs    what fits the card        (fake.rs stands in its place)
        │                          └───► reserve.rs    asks others for room
        ▼
 render.rs      the loop over one job ──► plan.rs    order and memory
        │
        ▼
 corridor.rs    the door to Python
        │
        ▼
 CorridorKey 2.0 and torch, in the installation `setup.sh` made
```

- Nothing is imported between a client and this repository, in either direction: a client frames its messages
  itself (`example.py`). `PROTOCOL.md` is the contract; code that differs from it is a bug.
- Out go only alpha and the raw foreground, at the plate's size. No despill, cutout or checkerboard, no picture
  file read or written, no sentence for a user: a refusal carries a reason for the program and a text for a log.
- Python is entered in `corridor.rs` only; `tch` is used by `keeper.rs`, `render.rs` and `corridor.rs` only.
  `link.rs`, `journal.rs`, `reserve.rs`, `service.rs`, `main.rs`, `plan.rs` and `fake.rs` neither: the socket must
  be open and a second service gone before Python and torch start (seconds), so `main.rs` starts them late; the tests
  of the queue and of the plan, and `--fake` for a client's author, run without CorridorKey and without a card.
- `service.rs` knows a keyer only as `Keyer` and uses neither `keeper.rs` nor `fake.rs`; they use it for the
  interface, and `link.rs` for the refusal reasons. `main.rs`, `service.rs` and `keeper.rs` write to `journal.rs`'s
  log. `main.rs` alone puts them together.
- `render.rs` knows no socket and no service: frames come from something that gives the next one, results go to
  something that takes them. What a client may ask beyond one plain run of the loop is `keeper.rs`'s.
- No model is in this repository. `keeper.rs` calls `setup.sh --models` before it loads them, which fetches what is
  missing from CorridorKey's makers and the publishers they name; nothing else here uses the network.
- CorridorKey's code is used as installed, never copied or rewritten here, and changed only by
  `setup/autocast.patch`. Its functions, private ones too, are called in `corridor.rs` only.
- One job has the model at a time, in the order asked. Every wait ends when the client hangs up, or another
  program asks for the card; also when the client cancels, but a `cancel` is read in its turn, behind the plates sent
  before it.

## Where state lives

| It lives as long as | What | Where |
|---|---|---|
| one job | The frames' views and features, the mattes carried between windows, the client's hints, frames waiting, why it ended. | `render.rs`, in `keeper.rs` its loop and queues, `service.rs` (`Task`) |
| one connection | The socket; the clip its plates belong to. | `link.rs`, `service.rs` |
| the service | The model and where it is (card, RAM, gone); the queue, the running job, the last use, how many clients are connected, the quiet time after a `release`; the lock of the card. | `keeper.rs`, `service.rs` |
| on disk | The socket, two lock files and the room asked for (`reserve`) in `$XDG_RUNTIME_DIR/klecks-key/`; the installation; the log (`~/.local/state/klecks-key/service.log`, about 3 MB at most): each job's size and outcome, for people only, never read back. No settings, no results. | `main.rs`, `reserve.rs`, `setup.sh`, `journal.rs` |

Nothing of a job outlives it: no variable of a module, nothing on the keeper but the model. A client that wants
to continue a clip later keeps `loop` and `commit` of the hello with its result.

## Versions

- `SERVICE_VERSION` (`link.rs`, and the heading of `PROTOCOL.md`) rises when a client written for the old one
  would misread or miss something: another layout or meaning, a field that must be sent, another default, a new
  answer or refusal reason. Clients stop at a version they do not know, so it does not rise for a field with a
  default that keeps the old result, nor for a job an old client never asks.
- `LOOP_VERSION` (`plan.rs`) rises when the same clip would come out different, whatever the cause: the loop, the
  hints in `keeper.rs`, another CorridorKey commit or other weights.
- CorridorKey's commit and the weights' stand in `setup.sh`, the packages in `setup/constraints.txt`. The hello
  reports the commit the installation really has.

## Where new things go

| Change | Touch |
|---|---|
| A new kind of job | Its name in `link.rs`; `service.rs` (queued or answered at once, when refused); if it needs the model: `Keyer`, `keeper.rs` and `fake.rs`; `PROTOCOL.md`; a test with the test's own keyer. |
| A new field of a job | `PROTOCOL.md` with its default; `Job` in `link.rs`, which reads and checks it; `keeper.rs`, which follows it; `fake.rs` if it can honour it; a test. `render.rs` only if the loop itself must act differently. |
| A new answer or refusal reason | `link.rs`, `PROTOCOL.md`, `SERVICE_VERSION`. |
| A change of the pixels | `render.rs` (the loop) or `keeper.rs` (hints); `LOOP_VERSION`; the difference measured on green screen footage in the PR. |
| What a window needs, the order of a clip | `plan.rs` and its test. |
| Who gets the card when, idle times | `service.rs`; the times a client relies on also in `PROTOCOL.md`. |
| A new CorridorKey version | Commit and weights in `setup.sh`, `setup/constraints.txt`, whether `setup/autocast.patch` still fits or is needed; the functions `corridor.rs` borrows; the memory table in `plan.rs` (copied from CorridorKey's); `LOOP_VERSION`; `NOTICE.md` if what is derived changes. |
| A new client | Nothing here. It speaks `PROTOCOL.md`; what it lacks becomes a field or a job for all clients, never a case for one. |

## Known deviations

- The port to Rust is under way (owner, 18.12.2026: in few PRs, the service may not work in between). The keyer with
  the model is still Python: `klecks_key/` (`serve.py`, `service.py`, `keeper.py`, `render.py` and the rest) and its
  tests, started by `setup.sh`'s starter; the Rust program has only the keyer of `--fake` so far. `keeper.rs`,
  `render.rs`, `corridor.rs` and `build.rs` do not exist yet. The
  next PR ports them and deletes `klecks_key/` but `example.py`.
