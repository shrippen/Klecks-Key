# Architecture

How this repository is meant to be built. Where the code differs today is listed under
"Known deviations". Change this file in the PR that changes the structure.

## What it does

The green screen keying of Klecks: one service per user keeps the free CorridorKey 2.0 model loaded and keys
frames for every program of that user that asks on a unix socket (Klecks, an OFX plugin for Resolve and Fusion,
others). It takes frames in Linear Rec.709 and gives back the alpha and the raw foreground, nothing else. It is a
repository of its own only because it is derived from CorridorKey and stands under its licence (`NOTICE.md`).

## Building blocks

| Path | Its one task |
|---|---|
| `PROTOCOL.md` | The contract with clients, written for outsiders: where the socket is, the messages, the pixels, the jobs, the refusals, the lock of the card. |
| `klecks_key/link.py` | The bytes on the socket: how a message is framed, the names of jobs, answers and refusal reasons, `SERVICE_VERSION`. |
| `klecks_key/serve.py` | The process: one per user (a second one leaves), opens the socket, then loads the rest and picks the keyer. |
| `klecks_key/service.py` | Whose turn it is: the queue, one job at a time, cancelling, `release`, the lock of the card, leaving the card and ending when idle. Defines what a keyer is (`Keyer`, `Clip`). |
| `klecks_key/journal.py` | The service's log file and what limits it. |
| `klecks_key/keeper.py` | The keyer with the model: has `setup.sh` fetch missing models, loads it once, keeps it, moves it on and off the card; turns a job into a run of the loop (the model's resolution and back, a hint on any frame, what fits the card). |
| `klecks_key/render.py` | The loop over one job: frames in, window by window through the model's groups, each finished frame out at once. |
| `klecks_key/plan.py` | The loop's order (windows, cycles) and what a window needs on the card, as plain arithmetic; `LOOP_VERSION`. |
| `klecks_key/fake.py`, `example.py` | For writing a client: a keyer without model or card (`serve.py --fake`), and a whole client in 30 lines. |
| `setup.sh`, `setup/` | The installation outside the repository: CorridorKey at the commit measured with, the weights, its Python with pinned packages, one patch, the starter `~/.local/bin/klecks-key`. |
| `tests/` | Named after their module. Three kinds: anywhere (plan, service with a keyer of the test, `--fake` as a process); in CorridorKey's Python, skipped when it is not set up; on the card, skipped when it is in use. |
| `README.md`, `NOTICE.md`, `LICENSE` | For whoever gets the repository: needs, setup, what the licence asks. |

## Layers

Each block uses only what its arrow points to.

```
 clients: Klecks' driver, the OFX plugin, example.py      other repositories, other processes
        │  PROTOCOL.md on the socket; card.lock to have the card alone
        ▼
 serve.py       the process, the socket
        │
        ▼
 service.py     whose turn ──► link.py    the bytes on the socket
        │  Keyer, Clip (the interface, defined in service.py)
        ▼
 keeper.py      the model, kept loaded        (fake.py stands in its place)
        │
        ▼
 render.py      the loop over one job ──► plan.py    order and memory
        │
        ▼
 CorridorKey 2.0 and torch, in the installation `setup.sh` made
```

- Nothing is imported between a client and this repository, in either direction, `link.py` included: a client
  frames its messages itself (`example.py`). `PROTOCOL.md` is the contract; code that differs from it is a bug.
- Out go only alpha and the raw foreground, at the plate's size. No despill, cutout or checkerboard, no picture
  file read or written, no sentence for a user: a refusal carries a reason for the program and a text for a log.
- torch and the `corridorkey` package are imported by `render.py` and `keeper.py` only. `link.py`, `journal.py`,
  `service.py`, `serve.py` and `plan.py` use the standard library only, `fake.py` and `example.py` numpy besides. The reasons:
  the socket must be open and a second service gone before torch is loaded (seconds), so `serve.py` imports the
  rest late; the tests of the queue and of the plan, and `--fake` for a client's author, run without CorridorKey
  and without a card.
- `service.py` knows a keyer only as `Keyer` and imports neither `keeper.py` nor `fake.py`; they import it for
  the interface, and `link.py` for the refusal reasons. `serve.py`, `service.py` and `keeper.py` write to `journal.py`'s log. `serve.py` alone puts them together.
- `render.py` knows no socket and no service: frames come from something with `get`, results go to something
  with `put`. What a client may ask beyond one plain run of the loop is `keeper.py`'s.
- No model is in this repository. `keeper.py` calls `setup.sh --models` before it loads them, which fetches what is
  missing from CorridorKey's makers and the publishers they name; nothing else here uses the network.
- CorridorKey's code is used as installed, never copied here, and changed only by `setup/autocast.patch`. Its
  private functions are borrowed in `render.py` only.
- One job has the model at a time, in the order asked. Every wait ends when the client hangs up, or another
  program asks for the card; also when the client cancels, but a `cancel` is read in its turn, behind the plates sent
  before it.
- The modules run as scripts in CorridorKey's Python and import each other by bare name (`import plan`).

## Where state lives

| It lives as long as | What | Where |
|---|---|---|
| one job | The frames' views and features, the mattes carried between windows, the client's hints, keys half put together, frames waiting, the cancel flag. | `render.Loop`, in `keeper.py` its loop and queues, `service.Task` |
| one connection | The socket; the clip its plates belong to. | `link.Link`, `service.py` |
| the service | The model and where it is (card, RAM, gone); the queue, the running job, the last use, the quiet time after a `release`; the lock of the card. | `keeper.Keeper`, `service.Service`, `service.CardLock` |
| on disk | The socket and two lock files in `$XDG_RUNTIME_DIR/klecks-key/`; the installation; the log (`~/.local/state/klecks-key/service.log`, about 3 MB at most): each job's size and outcome, for people only, never read back. No settings, no results. | `serve.py`, `setup.sh`, `journal.py` |

Nothing of a job outlives it: no variable of a module, nothing on the keeper but the model. A client that wants
to continue a clip later keeps `loop` and `commit` of the hello with its result.

## Versions

- `SERVICE_VERSION` (`link.py`, and the heading of `PROTOCOL.md`) rises when a client written for the old one
  would misread or miss something: another layout or meaning, a field that must be sent, another default, a new
  answer or refusal reason. Clients stop at a version they do not know, so it does not rise for a field with a
  default that keeps the old result, nor for a job an old client never asks.
- `LOOP_VERSION` (`plan.py`) rises when the same clip would come out different, whatever the cause: the loop, the
  resizing or the hints in `keeper.py`, another CorridorKey commit or other weights.
- CorridorKey's commit and the weights' stand in `setup.sh`, the packages in `setup/constraints.txt`. The hello
  reports the commit the installation really has.

## Where new things go

| Change | Touch |
|---|---|
| A new kind of job | Its name in `link.py`; `service.py` (queued or answered at once, when refused); if it needs the model: `Keyer`, `keeper.py` and `fake.py`; `PROTOCOL.md`; a test with the test's own keyer. |
| A new field of a job | `PROTOCOL.md` with its default; `keeper.py`, where the job is read (`service.py` hands a job on unread); `fake.py` if it can honour it; a test. `render.py` only if the loop itself must act differently. |
| A new answer or refusal reason | `link.py`, `PROTOCOL.md`, `SERVICE_VERSION`. |
| A change of the pixels | `render.py` (the loop) or `keeper.py` (resizing, hints); `LOOP_VERSION`; the difference measured on green screen footage in the PR. |
| What a window needs, the order of a clip | `plan.py` and its test. |
| Who gets the card when, idle times | `service.py`; the times a client relies on also in `PROTOCOL.md`. |
| A new CorridorKey version | Commit and weights in `setup.sh`, `setup/constraints.txt`, whether `setup/autocast.patch` still fits or is needed; the private functions `render.py` borrows; the memory table in `plan.py` (copied from CorridorKey's); `LOOP_VERSION`; `NOTICE.md` if what is derived changes. |
| A new client | Nothing here. It speaks `PROTOCOL.md`; what it lacks becomes a field or a job for all clients, never a case for one. |

## Known deviations

- `render.py` can still be started on its own and talked to through pipes (`main`, the two pipe threads, the
  progress lines, `protocol.py`). Only `tests/test_card.py` still does; Klecks never started this copy. That entry
  and `protocol.py` are to go, the names of the two outputs (`Output`, `RGB`) to move into `render.py`. (`AUDIT.md`,
  finding 1.)
- For that entry the loop still renders cutout and checkerboard, despills, reads a hint from a picture file and
  prints progress lines; the service asks it for alpha and foreground only. Goes with the pipe entry. (`AUDIT.md`,
  finding 1.)
- Three uses are missing in the drawing above: `keeper.py` and `serve.py` import `plan.py`, `serve.py` imports
  `link.py`. (`AUDIT.md`, finding 9.)
