//! What the tests of several modules share.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// How long a test waits for something that must happen.
pub const PATIENCE: Duration = Duration::from_secs(5);

static COUNT: AtomicUsize = AtomicUsize::new(0);

/// A folder of its own, short enough for a socket's path, gone with it.
pub struct Scratch {
    path: PathBuf,
}

impl Scratch {
    pub fn new() -> Scratch {
        let number = COUNT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("kk-{}-{number}", std::process::id()));
        std::fs::create_dir_all(&path).expect("a scratch folder");
        Scratch { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Waits until `true` returns true; fails the test when it takes longer than PATIENCE.
pub fn until(mut found: impl FnMut() -> bool) {
    let end = Instant::now() + PATIENCE;
    while !found() {
        assert!(Instant::now() < end, "did not happen");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// CorridorKey's installation, for the tests that need Python and torch; None: it is not set up here, the test
/// skips. The environment is the one the starter of `setup.sh` gives the program.
pub fn corridorkey() -> Option<PathBuf> {
    static FOUND: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOUND.get_or_init(set_python_env).clone()
}

fn set_python_env() -> Option<PathBuf> {
    let install = std::env::var_os("CORRIDORKEY_DIR")
        .filter(|install| !install.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            let home = std::env::var_os("HOME")?;
            Some(Path::new(&home).join(".local/share/klecks/corridorkey"))
        })?;
    let venv = install.join(".venv");
    let config = std::fs::read_to_string(venv.join("pyvenv.cfg")).ok()?;
    let home = config.lines().find_map(|line| line.strip_prefix("home = "))?;
    let prefix = Path::new(home.trim()).parent()?.to_path_buf();
    // Before the first call into Python; nothing else reads these here.
    unsafe {
        std::env::set_var("PYTHONHOME", prefix);
        std::env::set_var("PYTHONPATH", &install);
        std::env::set_var("CORRIDORKEY_DIR", &install);
    }
    Some(install)
}
