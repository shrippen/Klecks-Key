#!/usr/bin/env bash
# Sets up klecks-key: CorridorKey 2.0 from its makers, at the version this repository was measured with, and the
# starter. May be run again: what is there and right stays. Takes about 11 GB and, the first time, the network.
#
#   ./setup.sh           set up
#   ./setup.sh --check   only say whether everything is in place (exit 1 when not)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL="${CORRIDORKEY_DIR:-$HOME/.local/share/klecks/corridorkey}"
STARTER="${KLECKS_KEY_STARTER:-$HOME/.local/bin/klecks-key}"

SOURCE=https://github.com/nikopueringer/CorridorKey2.0
COMMIT=485f5e9ab759ead6138cc990776184b59d6ea971
WEIGHTS=cf44a8db3f024bb49fd59daa408848ccf05f7477  # the commit of the weights on Hugging Face
PATCH="$HERE/setup/autocast.patch"
PYTHON_VERSION=3.12  # numpy 1.26, which CorridorKey asks for, knows no newer one
TORCH_INDEX=https://download.pytorch.org/whl/cu132
NEEDED_GB=12  # with the downloads on the way

PYTHON="$INSTALL/.venv/bin/python"
PARTS=(
    weights/corridorkey_v2.safetensors
    weights/foundation_stats.safetensors
    vfms/cradio/C-RADIOv4-SO400M/model.safetensors
    vfms/moge/model.pt
    vfms/rvm/pretrain_rvm_small16_256_204031069.npz
)

fail() {
    echo "klecks-key: $*" >&2
    exit 1
}

patched() {
    git -C "$INSTALL" apply --check --reverse "$PATCH" 2>/dev/null
}

# What is missing, one line each; nothing when all is in place.
missing() {
    [ "$(git -C "$INSTALL" rev-parse HEAD 2>/dev/null)" = "$COMMIT" ] || echo "CorridorKey ${COMMIT:0:8} in $INSTALL"
    patched || echo "the patch $(basename "$PATCH")"
    "$PYTHON" -c 'import torch, transformers, timm, utils3d' 2>/dev/null || echo "the Python packages in $INSTALL/.venv"
    for part in "${PARTS[@]}"; do
        [ -f "$INSTALL/$part" ] || echo "$part"
    done
    [ -x "$STARTER" ] || echo "the starter $STARTER"
}

room() {
    local parent="$INSTALL" free
    while [ ! -d "$parent" ]; do
        parent="$(dirname "$parent")"
    done
    free="$(df --output=avail -BG "$parent" | tail -1 | tr -dc 0-9)"
    [ "$free" -ge "$NEEDED_GB" ] || fail "$parent has $free GB free, $NEEDED_GB GB are needed"
}

# The makers' checkout at COMMIT. One that is there at another commit or with other changes is not touched.
fetch() {
    if [ ! -e "$INSTALL" ]; then
        mkdir -p "$(dirname "$INSTALL")"
        git clone --no-checkout "$SOURCE" "$INSTALL"
        git -C "$INSTALL" checkout --quiet "$COMMIT"
    fi
    [ "$(git -C "$INSTALL" rev-parse HEAD 2>/dev/null)" = "$COMMIT" ] ||
        fail "$INSTALL is not CorridorKey ${COMMIT:0:8}; move it away and run this again"

    patched || git -C "$INSTALL" apply "$PATCH" || fail "$INSTALL was changed, the patch does not fit; move it away and run this again"
}

packages() {
    local pip=("$PYTHON" -m pip)
    if command -v uv >/dev/null; then
        [ -x "$PYTHON" ] || uv venv --python "$PYTHON_VERSION" "$INSTALL/.venv"
        pip=(env VIRTUAL_ENV="$INSTALL/.venv" uv pip)
    elif command -v "python$PYTHON_VERSION" >/dev/null; then
        [ -x "$PYTHON" ] || "python$PYTHON_VERSION" -m venv "$INSTALL/.venv"
    else
        fail "needs uv or python$PYTHON_VERSION"
    fi

    "${pip[@]}" install --index-url "$TORCH_INDEX" "$(grep '^torch==' "$HERE/setup/constraints.txt")" "$(grep '^torchvision==' "$HERE/setup/constraints.txt")"
    "${pip[@]}" install -r "$INSTALL/requirements.txt" -c "$HERE/setup/constraints.txt"
}

starter() {
    mkdir -p "$(dirname "$STARTER")"
    cat > "$STARTER" <<END
#!/bin/sh
# Starts the klecks-key service; written by $HERE/setup.sh
export CORRIDORKEY_DIR="$INSTALL"
exec "$PYTHON" "$HERE/klecks_key/serve.py" "\$@"
END
    chmod +x "$STARTER"
}

if [ "${1:-}" = --check ]; then
    left="$(missing)"
    [ -z "$left" ] || fail "missing: ${left//$'\n'/, }"
    echo "klecks-key: everything is in place"
    exit 0
fi
[ $# -eq 0 ] || fail "unknown argument: $1"

command -v git >/dev/null || fail "needs git"
left="$(missing)"
if [ -n "$left" ]; then
    [ -f "$INSTALL/${PARTS[0]}" ] || room
    fetch
    "$PYTHON" -c 'import torch, transformers, timm, utils3d' 2>/dev/null || packages
    "$PYTHON" "$INSTALL/scripts/download_weights.py" --corridorkey_revision "$WEIGHTS"
fi
starter
exec "$0" --check
