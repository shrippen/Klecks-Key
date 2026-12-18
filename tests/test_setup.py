"""setup.sh against a made-up installation: what it takes for right, what it leaves alone. Nothing is downloaded."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).parents[1]
CODE = "one = 1\ntwo = 2\nthree = 3\n"
PATCHED = CODE.replace("two = 2", "two = 22")
IN_PLACE = "everything is in place"
WEIGHTS = "f00d"

# Stands for the installation's Python: the packages it "has" are in a file beside it.
PYTHON = """#!/usr/bin/env bash
if [ "$1" = -c ] && [[ "$2" == *"def there"* ]]; then
    exec python3 - "$3" "$(dirname "$0")/packages" <<'END'
import sys
wanted, have = (set(open(p).read().split()) for p in sys.argv[1:])
for line in sorted(wanted - have):
    print(line)
END
fi
"""

# Stands for cargo: notes what it was asked and under which environment, and "builds" the program.
CARGO = """#!/usr/bin/env bash
echo "$* | $CORRIDORKEY_DIR | $LIBTORCH_USE_PYTORCH $LIBTORCH_BYPASS_VERSION_CHECK | $PYO3_PYTHON | ${PATH%%:*}" >> "$(dirname "$0")/built"
args="$*"
manifest="${args#*--manifest-path }"
program="$(dirname "$manifest")/target/release/klecks-key"
mkdir -p "$(dirname "$program")"
echo built > "$program"
chmod +x "$program"
"""


def _git(folder: Path, *args: str) -> str:
    cmd = ["git", "-C", folder, "-c", "user.name=t", "-c", "user.email=t@t", *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def place(tmp_path):
    """A copy of the script with its constants set to a made-up CorridorKey, which is complete but for the starter."""
    install = tmp_path / "ck"
    (install / "corridorkey").mkdir(parents=True)
    (install / ".gitignore").write_text("/weights\n/vfms\n/.venv\n")
    code = install / "corridorkey/blocks.py"
    code.write_text(CODE)
    _git(tmp_path, "init", "-q", str(install))
    _git(install, "add", "-A")
    _git(install, "commit", "-qm", "one")
    code.write_text(PATCHED)

    repo = tmp_path / "repo"
    (repo / "setup").mkdir(parents=True)
    (repo / "setup/autocast.patch").write_text(_git(install, "diff"))
    (repo / "setup/constraints.txt").write_text("torch==2.0\ntimm==1.0\n")
    script = (REPO / "setup.sh").read_text()
    script = re.sub(r"^COMMIT=\S+", "COMMIT=" + _git(install, "rev-parse", "HEAD").strip(), script, flags=re.M)
    script = re.sub(r"^WEIGHTS=\S+", f"WEIGHTS={WEIGHTS}", script, flags=re.M)
    (repo / "setup.sh").write_text(script)
    (repo / "setup.sh").chmod(0o755)
    (repo / "Cargo.toml").write_text("")
    (repo / "target/release").mkdir(parents=True)
    (repo / "target/release/klecks-key").write_text("built")
    (repo / "target/release/klecks-key").chmod(0o755)
    cargo = tmp_path / "tools/cargo"
    cargo.parent.mkdir()
    cargo.write_text(CARGO)
    cargo.chmod(0o755)

    parts = re.search(r"^PARTS=\(.*?^\)", script, re.S | re.M)[0]
    for part in re.findall(r'^ +"(\S+) \d+"$', parts, re.M):
        (install / part).parent.mkdir(parents=True, exist_ok=True)
        (install / part).write_text("x")
        if part.startswith("weights/"):
            meta = install / "weights/.cache/huggingface/download" / f"{Path(part).name}.metadata"
            meta.parent.mkdir(parents=True, exist_ok=True)
            meta.write_text(f"{WEIGHTS}\netag\n1.0\n")
    python = install / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(PYTHON)
    python.chmod(0o755)
    (python.parent / "packages").write_text("torch==2.0\ntimm==1.0\n")
    return tmp_path


def _setup(place: Path, *args: str, install: str | None = None, command: tuple = ("./setup.sh",)) -> subprocess.CompletedProcess:
    env = {**os.environ, "PATH": f"{place}/tools:{os.environ['PATH']}", "CORRIDORKEY_DIR": install or str(place / "ck"), "KLECKS_KEY_STARTER": str(place / "bin/klecks-key")}
    return subprocess.run([*command, *args], cwd=place / "repo", env=env, capture_output=True, text=True, timeout=60)


def test_a_complete_installation_only_gets_its_starter(place):
    assert _setup(place, "--check").stderr == f"klecks-key: missing: the starter {place}/bin/klecks-key\n"

    assert IN_PLACE in _setup(place).stdout
    assert IN_PLACE in _setup(place, "--check").stdout
    assert f'exec "{place}/repo/target/release/klecks-key"' in (place / "bin/klecks-key").read_text()


def test_an_unpatched_checkout_gets_the_patch(place):
    code = place / "ck/corridorkey/blocks.py"
    code.write_text(CODE)
    assert "patch" in _setup(place, "--check").stderr

    assert _setup(place).returncode == 0
    assert code.read_text() == PATCHED


@pytest.mark.parametrize("text", [PATCHED + "four = 4\n", CODE + "four = 4\n"], ids=["with the patch", "without it"])
def test_a_changed_checkout_is_refused_and_left_alone(place, text):
    _setup(place)
    code = place / "ck/corridorkey/blocks.py"
    code.write_text(text)

    for args in (("--check",), ()):
        done = _setup(place, *args)
        assert done.returncode == 1
        assert "changed" in done.stderr
    assert code.read_text() == text


def test_other_versions_are_not_in_place(place):
    _setup(place)
    packages = place / "ck/.venv/bin/packages"
    packages.write_text("torch==2.0\ntimm==0.9\n")
    done = _setup(place, "--check")
    assert done.returncode == 1
    assert "timm==1.0" in done.stderr

    packages.write_text("torch==2.0\ntimm==1.0\n")
    meta = place / "ck/weights/.cache/huggingface/download/corridorkey_v2.safetensors.metadata"
    meta.write_text("beef\netag\n1.0\n")
    done = _setup(place, "--check")
    assert done.returncode == 1
    assert "corridorkey_v2.safetensors" in done.stderr


def test_runs_through_bash_and_with_a_relative_folder(place):
    shutil.move(place / "ck", place / "repo/ck")
    done = _setup(place, install="ck", command=("bash", "setup.sh"))

    assert done.returncode == 0, done.stderr
    assert f'PYTHONPATH="{place}/repo/ck"' in (place / "bin/klecks-key").read_text()


def test_a_foreign_starter_stays(place):
    starter = place / "bin/klecks-key"
    starter.parent.mkdir()
    starter.write_text("#!/bin/sh\necho mine\n")
    starter.chmod(0o755)

    assert _setup(place, "--check").returncode == 1
    assert _setup(place).returncode == 1
    assert "mine" in starter.read_text()


def test_a_starter_of_a_moved_repository_is_made_again(place):
    _setup(place)
    shutil.move(place / "repo", place / "elsewhere")
    (place / "elsewhere").rename(place / "new")
    (place / "repo").symlink_to(place / "new")  # `_setup` runs there

    assert _setup(place, "--check", command=(str(place / "new/setup.sh"),)).returncode == 1
    assert _setup(place, command=(str(place / "new/setup.sh"),)).returncode == 0
    assert str(place / "new/target/release/klecks-key") in (place / "bin/klecks-key").read_text()


def test_models_alone(place):
    """What the service asks for when a model is gone: only that is fetched, from the makers' script."""
    script = place / "ck/scripts/download_weights.py"
    script.parent.mkdir()
    script.write_text("")
    weights = place / "ck/weights/corridorkey_v2.safetensors"
    python = place / "ck/.venv/bin/python"
    python.write_text(PYTHON + f'echo "$@" >> {place}/asked\necho x > {weights}\n')
    assert _setup(place, "--models").returncode == 0
    assert not (place / "asked").exists(), "nothing is missing"

    weights.unlink()
    assert _setup(place, "--models").returncode == 0
    assert (place / "asked").read_text() == f"{script} --corridorkey_revision {WEIGHTS}\n"
    assert not (place / "bin/klecks-key").exists()


def test_models_are_fetched_online_from_an_offline_service(place, monkeypatch):
    """The service keys with Hugging Face offline; its fetch inherited that, and every download failed."""
    script = place / "ck/scripts/download_weights.py"
    script.parent.mkdir()
    script.write_text("")
    python = place / "ck/.venv/bin/python"
    python.write_text(PYTHON + f'echo "${{HF_HUB_OFFLINE:-}}${{TRANSFORMERS_OFFLINE:-}}" > {place}/offline\n')
    (place / "ck/weights/corridorkey_v2.safetensors").unlink()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    done = _setup(place, "--models")
    assert done.returncode == 0, done.stderr
    assert (place / "offline").read_text() == "\n"


def test_room_for_what_is_missing_only(place):
    """After a download that was cut short, the rest must not need the room of all."""
    tool = place / "tools/df"
    tool.parent.mkdir(exist_ok=True)
    tool.write_text("#!/bin/sh\necho Avail\necho 1G\n")
    tool.chmod(0o755)
    (place / "ck/scripts").mkdir()
    small, large = (place / "ck" / part for part in ("vfms/rvm/pretrain_rvm_small16_256_204031069.npz", "vfms/cradio/C-RADIOv4-SO400M/model.safetensors"))
    python = place / "ck/.venv/bin/python"
    python.write_text(PYTHON + f"echo x > {small}\n")
    command = ("env", f"PATH={tool.parent}:{os.environ['PATH']}", "./setup.sh")

    small.unlink()
    assert _setup(place, "--models", command=command).returncode == 0
    large.unlink()
    assert "1 GB free, 2 GB are needed" in _setup(place, "--models", command=command).stderr


def _uv(place: Path, script: str) -> tuple:
    """The command that runs setup.sh with a made-up uv, which first notes how it was called in `asked`."""
    tool = place / "tools/uv"
    tool.parent.mkdir(exist_ok=True)
    tool.write_text(f'#!/bin/sh\necho "$@" >> {place}/asked\n{script}\n')
    tool.chmod(0o755)
    return ("env", f"PATH={tool.parent}:{os.environ['PATH']}", "./setup.sh")


def _dist(site: Path, name: str, *files: str) -> Path:
    folder = site / f"{name}.dist-info"
    folder.mkdir(parents=True)
    (folder / "METADATA").write_text(f"Name: {name.split('-')[0]}\nVersion: {name.split('-')[1]}\n")
    for file in files:
        (folder / file).touch()
    return folder


def test_a_package_cut_off_is_put_in_again(place):
    """INSTALLER and RECORD are written last: without them a package looks complete and is not."""
    venv = place / "ck/.venv"
    shutil.rmtree(venv)
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", venv], check=True)
    site = next((venv / "lib").glob("python*/site-packages"))
    whole = _dist(site, "torch-2.0", "INSTALLER", "RECORD")
    _dist(site, "utils3d-1.0", "INSTALLER", "RECORD")
    half = _dist(site, "timm-1.0", "RECORD")
    (site / "mine").touch()
    assert "missing: timm==1.0," in _setup(place, "--check").stderr

    done = _setup(place, command=_uv(place, f'[ "$2" = install ] && mkdir -p {half} && cp {whole}/* {half} && printf "Name: timm\\nVersion: 1.0\\n" > {half}/METADATA || true'))

    assert done.returncode == 0, done.stderr
    assert "klecks-key: step packages\n" in done.stdout
    assert (site / "mine").exists()
    assert IN_PLACE in _setup(place, "--check").stdout


def test_packages_that_cannot_be_loaded_cost_nothing(place):
    """No network, twice: what was there stays, also another's package without INSTALLER (python-installer writes none),
    in the environment and in the Python it is made from."""
    venv, base = place / "ck/.venv", place / "base"
    shutil.rmtree(venv)
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", venv], check=True)
    site = next((venv / "lib").glob("python*/site-packages"))
    (site / "base.pth").write_text(f"import site; site.PREFIXES.append({str(base)!r})\n")  # as --system-site-packages does
    base_site = base / site.relative_to(venv)
    (site / "mine").touch()
    others = [_dist(site, "tabulate-0.9", "RECORD"), _dist(base_site, "timm-1.0", "RECORD")]
    command = _uv(place, "exit 1")

    for _ in range(2):
        assert _setup(place, command=command).returncode == 1
    assert (site / "mine").exists()
    assert all(folder.exists() for folder in others)


def test_a_pip_cut_off_is_made_again(place):
    """Without uv: a pip half copied may start and then fail."""
    venv = place / "ck/.venv"
    shutil.rmtree(venv)
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", venv], check=True)
    site = next((venv / "lib").glob("python*/site-packages"))
    _dist(site, "pip-25.0", "RECORD")
    (site / "pip").mkdir()
    (site / "pip/__main__.py").write_text("raise SystemExit(0)")
    tools = place / "tools"
    tools.mkdir(exist_ok=True)
    for name in ("bash", "env", "git", "realpath", "dirname", "grep", "cut", "df", "tail", "head", "tr", "cat", "rm", "basename", "mkdir", "chmod"):
        (tools / name).symlink_to(shutil.which(name))
    (tools / "python3.12").write_text(f'#!/bin/sh\necho "$@" >> {place}/asked\nexit 1\n')
    (tools / "python3.12").chmod(0o755)

    _setup(place, command=("env", f"PATH={tools}", "./setup.sh"))

    assert (place / "asked").read_text() == f"-m venv {venv}\n"


def test_a_cut_off_clone_is_fetched_anew(place):
    source = place / "source"
    shutil.move(place / "ck", source)
    script = place / "repo/setup.sh"
    script.write_text(re.sub(r"^SOURCE=\S+", f"SOURCE={source}", script.read_text(), flags=re.M))
    half, others = place / "ck.klecks-key-part", place / "ck.part"
    for folder in (half, others):
        folder.mkdir()
        (folder / "file").touch()

    done = _setup(place, command=_uv(place, "exit 1"))  # it ends at the packages

    assert "klecks-key: step corridorkey\n" in done.stdout
    assert (place / "ck/corridorkey/blocks.py").read_text() == PATCHED
    assert not half.exists() and not (place / "ck/file").exists()
    assert (others / "file").exists()


def test_the_program_is_built_against_the_installations_python_and_libtorch(place):
    program = place / "repo/target/release/klecks-key"
    program.unlink()
    assert f"missing: the program {program}, the starter" in _setup(place, "--check").stderr

    assert _setup(place).returncode == 0
    built = (place / "tools/built").read_text().splitlines()
    manifest = place / "repo/Cargo.toml"
    ck = place / "ck"
    assert built == [f"build --release --manifest-path {manifest} | {ck} | 1 1 | {ck}/.venv/bin/python | {ck}/.venv/bin"]
    assert program.exists()


def test_the_starter_gives_the_program_its_python(place):
    assert _setup(place).returncode == 0
    (place / "ck/.venv/pyvenv.cfg").write_text("home = /opt/python/bin\nversion = 3.12\n")
    program = place / "repo/target/release/klecks-key"
    program.write_text('#!/bin/sh\necho "$PYTHONHOME|$PYTHONPATH|$CORRIDORKEY_DIR|$*"\n')

    done = subprocess.run([place / "bin/klecks-key", "--fake"], capture_output=True, text=True)
    ck = place / "ck"
    assert done.stdout == f"/opt/python|{ck}|{ck}|--fake\n"
