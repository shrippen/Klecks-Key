# klecks-key

Green screen keying for [Klecks](https://git.arianw.de/shrippen/Klecks) with **CorridorKey 2.0** by Corridor Digital.
A part of Klecks in its own repository for one reason: it is derived from CorridorKey and so under CorridorKey's
licence, not under Klecks' MIT licence. Read `NOTICE.md` before passing anything on.

It takes frames in Linear Rec.709 and gives back the alpha and the foreground. Despill, checkerboard, files and
everything the user sees are the business of the program that asks.

## Needs

- Linux, an NVIDIA card. At 1080p a window of 24 frames needs about 11.5 GB free, 48 frames about 18 GB, 16 frames go into 10 GB.
- `git`, `cargo` (Rust), and `uv` or Python 3.12.
- 12 GB of room, and some more for the build.

## Set up

```sh
./setup.sh           # may be stopped and run again, what is right stays
./setup.sh --check   # only looks
```

It fetches CorridorKey from its makers ([CorridorKey2.0](https://github.com/nikopueringer/CorridorKey2.0)) at the commit
this repository was measured with, the models from
[their page for it](https://huggingface.co/nikopueringer/CorridorKey2.0) and the publishers CorridorKey names, and puts CorridorKey's Python beside them, with the package versions of `setup/constraints.txt`. It builds this program against that Python and its libtorch
(`cargo build --release`, at low priority; the first build takes a few minutes). All of it
lies in `~/.local/share/klecks/corridorkey` (`CORRIDORKEY_DIR` names another place).

No model lies in this repository. When one is missing later, the service fetches it from there before its next job.

`setup/autocast.patch` corrects one place in CorridorKey that stops with an error under mixed precision with the PyTorch
used here.

## What is here

`ARCHITECTURE.md` says what each file is for, `PROTOCOL.md` how a program asks for a key; `klecks_key/example.py` is one.
The first program that asks starts the service (`~/.local/bin/klecks-key`, which sets the environment of the embedded
Python and starts `target/release/klecks-key`), one per user. It leaves the card after 5
minutes without work and ends after 30, or 10 seconds after the last program hung up. `klecks-key --fake` runs it without model and card.

What it did is in `~/.local/state/klecks-key/service.log`: when it began and ended, each job's size when it begins and
its outcome, errors with their trace. No pictures, about 3 MB at most, nothing is sent. `--fake` says it on the terminal only.

## Versions

- `LOOP_VERSION` (`plan.rs`) rises when the same clip would come out different. A program that continues a half
  finished clip compares it.
- The CorridorKey commit and the weights stand in `setup.sh`.

## Tests

```sh
cargo build --release && cargo test --release
uv run --no-project --python 3.12 --with pytest --with numpy pytest
```

The Rust tests cover the service and, without a card, the keeper; `cargo test --release keys_equal -- --nocapture` compares
the keys with those of the Python keeper this one replaced when `KLECKS_KEY_ORACLE` names their folder (`src/keeper/oracle.rs`).
The build needs the environment `setup.sh` gives it (`LIBTORCH_USE_PYTORCH=1 LIBTORCH_BYPASS_VERSION_CHECK=1`, the venv's
`bin` first in `PATH`, `PYO3_PYTHON`); see `program()` in `setup.sh`.  `tests/test_serve.py` starts the built program (`target/release/klecks-key`, or
`$KLECKS_KEY_BIN`) and speaks to it as a client. Tests that need CorridorKey run in its own Python and skip themselves when it is not set up. `tests/test_card.py` runs
the model (three minutes, 10 GB free on the card) and skips itself when there is less room.
