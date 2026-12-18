#!/usr/bin/env bash
# Sets up klecks-key: CorridorKey 2.0 from its makers, at the version this repository was measured with, the program
# built against its Python and libtorch, and the starter. May be run again: what is there and right stays. Takes about 11 GB and, the first time, the network.
#
#   ./setup.sh           set up
#   ./setup.sh --check   only say whether everything is in place (exit 1 when not)
#   ./setup.sh --models  only the models that are missing; the service asks for this before it loads them
#
# May be stopped at any time; the next run goes on from there. Each part it fetches is announced on a line
# "klecks-key: step corridorkey|packages|models|program" for a program that shows how far it is.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL="$(realpath -m "${CORRIDORKEY_DIR:-$HOME/.local/share/klecks/corridorkey}")"
STARTER="$(realpath -ms "${KLECKS_KEY_STARTER:-$HOME/.local/bin/klecks-key}")"
PROGRAM="$HERE/target/release/klecks-key"

SOURCE=https://github.com/nikopueringer/CorridorKey2.0
COMMIT=485f5e9ab759ead6138cc990776184b59d6ea971
WEIGHTS=cf44a8db3f024bb49fd59daa408848ccf05f7477  # the commit of the weights on Hugging Face
PATCH="$HERE/setup/autocast.patch"
PYTHON_VERSION=3.12  # numpy 1.26, which CorridorKey asks for, knows no newer one
TORCH_INDEX=https://download.pytorch.org/whl/cu132
PACKAGES_GB=7  # room for them

CONSTRAINTS="$HERE/setup/constraints.txt"
STARTER_MARK="Starts the klecks-key service"  # a starter without it is somebody else's

PYTHON="$INSTALL/.venv/bin/python"
PARTS=(  # a model's file and the MB it needs
    "weights/corridorkey_v2.safetensors 2600"
    "weights/foundation_stats.safetensors 1"
    "vfms/cradio/C-RADIOv4-SO400M/model.safetensors 1700"
    "vfms/moge/model.pt 400"
    "vfms/rvm/pretrain_rvm_small16_256_204031069.npz 300"
)

fail() {
    echo "klecks-key: $*" >&2
    exit 1
}

step() {
    echo "klecks-key: step $1"
}

# What was changed in the checkout: "nothing", "patch" (ours, and nothing else) or "other".
changes() {
    local now
    now="$(git -C "$INSTALL" diff-index -p HEAD | git patch-id --stable | cut -d' ' -f1)"
    if [ -z "$now" ]; then
        echo nothing
    elif [ "$now" = "$(git patch-id --stable < "$PATCH" | cut -d' ' -f1)" ]; then
        echo patch
    else
        echo other
    fi
}

at_commit() {
    [ "$(git -C "$INSTALL" rev-parse HEAD 2>/dev/null)" = "$COMMIT" ]
}

# The notes of packages whose copying was cut off: pip and uv write INSTALLER and RECORD last. Only of those this script
# puts in, and only in .venv itself: other tools write no INSTALLER.
packages_cut_off() {
    "$PYTHON" -c '
import re, sys, sysconfig
from pathlib import Path

def plain(name):
    return re.sub("[-_.]+", "-", name).lower()

ours = {plain(line.split("==")[0]) for line in open(sys.argv[1]) if "==" in line} | {"utils3d", "pip"}
for folder in Path(sysconfig.get_path("purelib")).glob("*.dist-info"):
    whole = (folder / "INSTALLER").exists() and (folder / "RECORD").exists()
    if plain(folder.name.split("-")[0]) in ours and not whole:
        print(folder)
' "$CONSTRAINTS" 2>/dev/null || true
}

has_pip() {
    "$PYTHON" -c 'import importlib.metadata as found, pip; found.version("pip")' 2>/dev/null
}

# The packages of constraints.txt that are not there in that version, one per line; CUDA builds ("2.15.0+cu132") count.
packages_missing() {
    "$PYTHON" -c '
import sys
from importlib.metadata import PackageNotFoundError, distribution

def there(name):
    try:
        found = distribution(name)
    except PackageNotFoundError:
        return None
    whole = found.read_text("INSTALLER") is not None and found.read_text("RECORD") is not None
    return found.version.split("+")[0] if whole else None

wanted = [line.strip() for line in open(sys.argv[1]) if "==" in line]
missing = [line for line in wanted if there(line.split("==")[0]) != line.split("==")[1]]
if there("utils3d") is None:
    missing.append("utils3d")
for line in missing:
    print(line)
' "$CONSTRAINTS" 2>/dev/null || echo "Python in $INSTALL/.venv"
}

# CorridorKey's own weights carry the commit they were downloaded at; the other models' are fixed by CorridorKey.
models_missing() {
    local entry part note
    for entry in "${PARTS[@]}"; do
        part="${entry% *}"
        note="$INSTALL/weights/.cache/huggingface/download/${part#weights/}.metadata"
        if [ ! -f "$INSTALL/$part" ]; then
            echo "$part"
        elif [ "${part%%/*}" = weights ] && [ "$(head -n 1 "$note" 2>/dev/null)" != "$WEIGHTS" ]; then
            echo "$part at ${WEIGHTS:0:8}"
        fi
    done
}

# Room for models_missing's lines, in whole GB.
models_gb() {
    local entry mb=0
    for entry in "${PARTS[@]}"; do
        if grep -q "^${entry% *}\( at \|$\)" <<< "$1"; then
            mb=$((mb + ${entry##* }))
        fi
    done
    echo $(( (mb + 1023) / 1024 ))
}

# The program embeds CorridorKey's Python: it needs that interpreter's home (not the venv's: the venv only names it)
# and CorridorKey's code; the program adds the venv's packages itself.
starter_text() {
    cat <<END
#!/bin/sh
# $STARTER_MARK; written by $HERE/setup.sh
export CORRIDORKEY_DIR="$INSTALL"
home="\$(sed -n 's/^home = //p' "$INSTALL/.venv/pyvenv.cfg")"
export PYTHONHOME="\$(dirname "\$home")"
export PYTHONPATH="$INSTALL"
exec "$PROGRAM" "\$@"
END
}

starter_right() {
    [ -x "$STARTER" ] && [ "$(cat "$STARTER")" = "$(starter_text)" ]
}

# What is missing, one line each; nothing when all is in place.
missing() {
    if at_commit; then
        case "$(changes)" in
            nothing) echo "the patch $(basename "$PATCH")" ;;
            other) echo "an unchanged CorridorKey ($INSTALL was changed)" ;;
        esac
    else
        echo "CorridorKey ${COMMIT:0:8} in $INSTALL"
    fi
    packages_missing
    models_missing
    [ -x "$PROGRAM" ] || echo "the program $PROGRAM"
    starter_right || echo "the starter $STARTER"
}

room() {
    local parent="$INSTALL" free
    while [ ! -d "$parent" ]; do
        parent="$(dirname "$parent")"
    done
    free="$(df --output=avail -BG "$parent" | tail -1 | tr -dc 0-9)"
    [ "$free" -ge "$1" ] || fail "$parent has $free GB free, $1 GB are needed"
}

# The makers' checkout at COMMIT. One that is there at another commit or with other changes is not touched.
fetch() {
    local part="$INSTALL.klecks-key-part"  # one cut off must not pass for a changed checkout
    if [ ! -e "$INSTALL" ]; then
        step corridorkey
        rm -rf "$part"
        mkdir -p "$(dirname "$INSTALL")"
        git clone --no-checkout "$SOURCE" "$part"
        git -C "$part" checkout --quiet "$COMMIT"
        git -C "$part" apply "$PATCH"
        mv "$part" "$INSTALL"
    fi
    at_commit || fail "$INSTALL is not CorridorKey ${COMMIT:0:8}; move it away and run this again"

    case "$(changes)" in
        nothing) git -C "$INSTALL" apply "$PATCH" ;;
        other) fail "$INSTALL was changed; undo that or move it away and run this again" ;;
    esac
}

packages() {
    local pip=("$PYTHON" -m pip) note
    step packages
    while read -r note; do
        rm -rf "$note"  # else the package passes for complete and is not put in again
    done < <(packages_cut_off)

    local empty=no  # then it may have been cut off while it was made, and is made again
    if [ ! -x "$PYTHON" ] || ! compgen -G "$INSTALL/.venv/lib/python*/site-packages/*.dist-info" >/dev/null; then
        empty=yes
    fi
    if command -v uv >/dev/null; then
        [ "$empty" = no ] || uv venv --allow-existing --python "$PYTHON_VERSION" "$INSTALL/.venv"
        pip=(env VIRTUAL_ENV="$INSTALL/.venv" uv pip)
    elif command -v "python$PYTHON_VERSION" >/dev/null; then
        has_pip || "python$PYTHON_VERSION" -m venv "$INSTALL/.venv"
    else
        fail "needs uv or python$PYTHON_VERSION"
    fi

    "${pip[@]}" install --index-url "$TORCH_INDEX" "$(grep '^torch==' "$CONSTRAINTS")" "$(grep '^torchvision==' "$CONSTRAINTS")"
    "${pip[@]}" install -r "$INSTALL/requirements.txt" -c "$CONSTRAINTS"
}

# From CorridorKey's own repository and the publishers it names, by its own script.
fetch_models() {
    step models
    # online, also when the service asks: it keys with Hugging Face offline
    env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE \
        "$PYTHON" "$INSTALL/scripts/download_weights.py" --corridorkey_revision "$WEIGHTS"
}

models_only() {
    local left
    left="$(models_missing)"
    [ -n "$left" ] || return 0
    at_commit || fail "$INSTALL is not CorridorKey ${COMMIT:0:8}; run $HERE/setup.sh"
    room "$(models_gb "$left")"
    fetch_models
}

# The program, against the Python and libtorch of the installation; cargo keeps what is up to date.
program() {
    step program
    command -v cargo >/dev/null || fail "needs cargo (Rust)"
    local low=()
    command -v nice >/dev/null && low+=(nice -n 19)
    command -v ionice >/dev/null && low+=(ionice -c3)
    PATH="$INSTALL/.venv/bin:$PATH" CORRIDORKEY_DIR="$INSTALL" PYO3_PYTHON="$PYTHON" \
        LIBTORCH_USE_PYTORCH=1 LIBTORCH_BYPASS_VERSION_CHECK=1 \
        "${low[@]}" cargo build --release --manifest-path "$HERE/Cargo.toml" >&2
    [ -x "$PROGRAM" ] || fail "the build made no $PROGRAM"
}

starter() {
    mkdir -p "$(dirname "$STARTER")"
    starter_text > "$STARTER.klecks-key-part"
    chmod +x "$STARTER.klecks-key-part"
    mv "$STARTER.klecks-key-part" "$STARTER"
}

check() {
    local left
    left="$(missing)"
    [ -z "$left" ] || fail "missing: ${left//$'\n'/, }"
    echo "klecks-key: everything is in place"
}

command -v git >/dev/null || fail "needs git"
if [ "${1:-}" = --check ]; then
    check
    exit 0
fi
if [ "${1:-}" = --models ]; then
    models_only
    exit 0
fi
[ $# -eq 0 ] || fail "unknown argument: $1"
if [ -e "$STARTER" ] && ! grep -q "$STARTER_MARK" "$STARTER"; then
    fail "$STARTER is not from klecks-key; move it away, or name another place in KLECKS_KEY_STARTER"
fi

no_packages="$(packages_missing)"
no_models="$(models_missing)"
room $(( (${#no_packages} > 0) * PACKAGES_GB + $(models_gb "$no_models") ))
fetch
[ -z "$no_packages" ] || packages
[ -z "$no_models" ] || fetch_models
program
starter
check
