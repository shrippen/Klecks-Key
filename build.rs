//! Links the Python and libtorch of the installation `setup.sh` made (`ARCHITECTURE.md`, "Building blocks").
//!
//! The tensors are libtorch's, the model's code runs in an interpreter in the process: both come from CorridorKey's
//! `.venv`. Build with the environment `setup.sh` sets (`LIBTORCH_USE_PYTORCH=1`, the venv first in PATH).

use std::path::{Path, PathBuf};

const INSTALL_ENV: &str = "CORRIDORKEY_DIR";
const PYTHON_LIB: &str = "python3.12";
const TORCH_LIB: &str = "lib/python3.12/site-packages/torch/lib";

/// Where CorridorKey is installed: `$CORRIDORKEY_DIR` or the default of `setup.sh`.
fn install() -> PathBuf {
    if let Some(found) = std::env::var_os(INSTALL_ENV).filter(|found| !found.is_empty()) {
        return PathBuf::from(found);
    }
    let home = std::env::var_os("HOME").expect("HOME is not set");
    Path::new(&home).join(".local/share/klecks/corridorkey")
}

/// The `lib` folder of the interpreter the venv was made from. `pyvenv.cfg` names its `bin` as `home`; uv's own
/// sysconfig of that interpreter names another place.
fn python_lib(venv: &Path) -> PathBuf {
    let config = std::fs::read_to_string(venv.join("pyvenv.cfg")).expect("the venv's pyvenv.cfg");
    let home = config
        .lines()
        .find_map(|line| line.strip_prefix("home = "))
        .expect("home in pyvenv.cfg");
    Path::new(home.trim()).join("../lib")
}

fn main() {
    println!("cargo:rerun-if-env-changed={INSTALL_ENV}");
    let venv = install().join(".venv");
    println!("cargo:rerun-if-changed={}", venv.join("pyvenv.cfg").display());
    let python = python_lib(&venv);
    let torch = venv.join(TORCH_LIB);

    println!("cargo:rustc-link-search=native={}", python.display());
    println!("cargo:rustc-link-lib=dylib={PYTHON_LIB}");
    // Without this the linker drops libtorch_cuda: no symbol of it is used, and CUDA ops then fail with
    // "aten::empty_strided ... CUDA backend".
    println!("cargo:rustc-link-arg=-Wl,--no-as-needed,-ltorch_cuda,--as-needed");
    println!(
        "cargo:rustc-link-arg=-Wl,-rpath,{}:{}",
        python.display(),
        torch.display()
    );
}
