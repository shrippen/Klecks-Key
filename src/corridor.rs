//! The only door to Python: CorridorKey's model and the helpers of its package, in domain terms.
//!
//! ```text
//! render.rs / keeper.rs ──► Model, srgb(), render(), card facts ──► interpreter in this process ──► corridorkey, torch
//! ```
//!
//! Tensors are `tch`'s; they go over without a copy (`pyo3-tch`), so a tensor on the card is the same memory on
//! both sides. CorridorKey's code is used as installed, its private functions too: they are called here and
//! nowhere else. The interpreter finds its home and packages from the environment the starter of `setup.sh` sets.

use std::path::Path;
use std::sync::Once;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PySet, PySlice, PyTuple};
use pyo3_tch::PyTensor;
use tch::Tensor;

/// What CorridorKey's own code must not reach for: the network.
const OFFLINE: [&str; 2] = ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"];
const DEVICE: &str = "cuda";
/// What CorridorKey renders here: no despill, cutout or checkerboard.
const OUTPUTS: [&str; 2] = ["alpha", "fg"];
const OUT_OF_MEMORY: &str = "out of memory";

/// Why a call into Python did not work.
#[derive(Debug)]
pub enum Fail {
    /// torch's own `OutOfMemoryError`.
    NoRoom(String),
    /// Anything else: the text is the trace.
    Broke(String),
}

impl Fail {
    pub fn text(&self) -> &str {
        match self {
            Fail::NoRoom(text) | Fail::Broke(text) => text,
        }
    }

    /// Is the card full? Where CUDA's context does not fit, torch raises another error than its OutOfMemoryError.
    pub fn card_full(&self) -> bool {
        matches!(self, Fail::NoRoom(_)) || self.text().contains(OUT_OF_MEMORY)
    }

    /// What a panic of `tch` (its calls panic on any error of libtorch) said.
    pub fn of_panic(payload: Box<dyn std::any::Any + Send>) -> Fail {
        let text = match payload.downcast::<String>() {
            Ok(text) => *text,
            Err(other) => match other.downcast::<&str>() {
                Ok(text) => text.to_string(),
                Err(_) => "a panic".to_string(),
            },
        };
        if text.contains(OUT_OF_MEMORY) {
            return Fail::NoRoom(text);
        }
        Fail::Broke(text)
    }
}

pub type Done<T> = Result<T, Fail>;

/// The three groups of the model; one at a time may sit on the card.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Group {
    Foundations,
    Stage1,
    Stage2,
}

impl Group {
    pub const ALL: [Group; 3] = [Group::Foundations, Group::Stage1, Group::Stage2];

    fn name(self) -> &'static str {
        match self {
            Group::Foundations => "foundations",
            Group::Stage1 => "stage1",
            Group::Stage2 => "stage2",
        }
    }
}

/// Where a group sits.
#[derive(Clone, Copy, PartialEq)]
pub enum Place {
    Card,
    Ram,
}

/// What an end of a Hann window does to its weights: the first has no ramp up, the last none down.
#[derive(Clone, Copy, PartialEq)]
pub enum Edge {
    Inner,
    First,
    Last,
    Only,
}

/// Facts about the card that need no context on it.
pub struct Card {
    pub total_bytes: u64,
    /// The PCI address as NVIDIA's libraries write it: 0000:0D:00.0.
    pub pci: String,
}

/// RVM's recurrent state, which the next call takes back.
pub struct RvmState(Py<PyAny>);

/// CorridorKey's model: the three groups, and what the loop reads of them.
pub struct Model {
    model: Py<PyAny>,
}

/// A finished frame as CorridorKey renders it: linear float32, 1 x height x width x 3 (BGR) and x 1.
pub struct Rendered {
    pub fg: Tensor,
    pub alpha: Tensor,
}

/// What CorridorKey's render needs to know of a job's size.
pub struct Meta(Py<PyDict>);

/// What stage 1 takes: the views, the hint and its quality, the features.
pub struct Stage1Input<'a> {
    pub rgb: &'a Tensor,
    pub hint: &'a Tensor,
    pub quality: &'a Tensor,
    pub moge: &'a Tensor,
    pub cradio: Option<&'a Tensor>,
    pub rvm: Option<&'a Tensor>,
}

fn fail(py: Python<'_>, error: PyErr) -> Fail {
    let class = py.import("torch").and_then(|torch| torch.getattr("cuda")?.getattr("OutOfMemoryError"));
    let full = class.is_ok_and(|class| error.is_instance(py, &class));
    let text = py
        .import("traceback")
        .and_then(|traceback| traceback.call_method1("format_exception", (error.value(py),)))
        .and_then(|lines| lines.extract::<Vec<String>>())
        .map(|lines| lines.concat())
        .unwrap_or_else(|_| error.to_string());
    let text = text.trim().to_string();
    if full {
        return Fail::NoRoom(text);
    }
    Fail::Broke(text)
}

/// Runs `job` with the interpreter; an exception becomes a `Fail`.
fn with<T>(job: impl for<'py> FnOnce(Python<'py>) -> PyResult<T>) -> Done<T> {
    Python::attach(|py| job(py).map_err(|error| fail(py, error)))
}

fn arg(tensor: &Tensor) -> PyTensor {
    PyTensor(tensor.shallow_clone())
}

fn tensor(found: &Bound<'_, PyAny>) -> PyResult<Tensor> {
    Ok(found.extract::<PyTensor>()?.0)
}

fn call_tensor(module: &str, name: &str, input: &Tensor) -> Done<Tensor> {
    with(|py| tensor(&py.import(module)?.getattr(name)?.call1((arg(input),))?))
}

/// Runs `body` inside the context managers, as Python's `with a, b:`.
fn within<'py, T>(
    py: Python<'py>,
    managers: &[Bound<'py, PyAny>],
    body: impl FnOnce() -> PyResult<T>,
) -> PyResult<T> {
    for manager in managers {
        manager.call_method0("__enter__")?;
    }
    let result = body();
    for manager in managers.iter().rev() {
        manager.call_method1("__exit__", (py.None(), py.None(), py.None()))?;
    }
    result
}

fn autocast<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
    let torch = py.import("torch")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", torch.getattr("bfloat16")?)?;
    torch.getattr("autocast")?.call((DEVICE,), Some(&kwargs))
}

/// The interpreter and torch, once: the service starts them late, after its socket is open (seconds).
pub fn start(install: &Path) -> Done<()> {
    static ONCE: Once = Once::new();
    let mut result = Ok(());
    ONCE.call_once(|| {
        result = with(|py| {
            let environment = py.import("os")?.getattr("environ")?;
            for name in OFFLINE {
                environment.set_item(name, "1")?;
            }
            venv_only(py, install)?;
            py.import("torch")?;
            Ok(())
        });
    });
    result
}

/// The interpreter's `major.minor`, as in the venv's `lib/python3.12`.
fn version(py: Python<'_>) -> PyResult<String> {
    let info = py.import("sys")?.getattr("version_info")?;
    let (major, minor): (u8, u8) = (info.get_item(0)?.extract()?, info.get_item(1)?.extract()?);
    Ok(format!("{major}.{minor}"))
}

/// Folders of packages that are not the venv's: the base interpreter's and the user's (`pip install --user`).
fn foreign_sites(py: Python<'_>) -> PyResult<[String; 2]> {
    let base: String = py.import("sys")?.getattr("base_prefix")?.extract()?;
    let user: String = py.import("site")?.call_method0("getusersitepackages")?.extract()?;
    Ok([format!("{base}/lib/python{}/site-packages", version(py)?), user])
}

/// The venv's packages only, as for its own Python. The interpreter is not the venv's own, so it neither reads the
/// venv's `.pth` files by itself (setuptools' shim brings `distutils`, which C-RADIO imports) nor leaves out others.
fn venv_only(py: Python<'_>, install: &Path) -> PyResult<()> {
    let site = py.import("site")?;
    site.setattr("ENABLE_USER_SITE", false)?;
    let foreign = foreign_sites(py)?;
    let path = py.import("sys")?.getattr("path")?;
    let all: Vec<String> = path.extract()?;
    let kept: Vec<String> = all.into_iter().filter(|entry| !foreign.contains(entry)).collect();
    path.set_item(PySlice::full(py), kept)?;
    let packages = install.join(format!(".venv/lib/python{}/site-packages", version(py)?));
    site.call_method1("addsitedir", (packages,))?;
    Ok(())
}

/// Loads the model onto the card, for low-VRAM use. A full card is `Fail::card_full`.
pub fn load(install: &Path) -> Done<Model> {
    with(|py| {
        let runtime = py.import("corridorkey.runtime")?;
        let root = py.import("pathlib")?.getattr("Path")?.call1((install,))?;
        let paths = runtime.getattr("RuntimePaths")?.call_method1("from_package", (root, py.None()))?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("device", DEVICE)?;
        let model = runtime.getattr("load_model")?.call((paths,), Some(&kwargs))?;
        let config = runtime.getattr("InferenceConfig")?.call0()?;
        runtime.getattr("configure_low_vram_inference")?.call1((&model, config))?;
        Ok(Model { model: model.unbind() })
    })
}

/// Python's garbage and torch's cache of the card's memory: what a dropped model or loop still holds.
pub fn tidy() -> Done<()> {
    with(|py| {
        py.import("gc")?.call_method0("collect")?;
        py.import("torch")?.getattr("cuda")?.call_method0("empty_cache")?;
        Ok(())
    })
}

/// torch's cache of the card's memory.
pub fn empty_cache() -> Done<()> {
    with(|py| {
        py.import("torch")?.getattr("cuda")?.call_method0("empty_cache")?;
        Ok(())
    })
}

/// The card's size and address; makes no context on the card.
pub fn card() -> Done<Card> {
    with(|py| {
        let found = py.import("torch")?.getattr("cuda")?.call_method1("get_device_properties", (DEVICE,))?;
        let number = |name: &str| found.getattr(name)?.extract::<u64>();
        Ok(Card {
            total_bytes: number("total_memory")?,
            pci: format!(
                "{:04X}:{:02X}:{:02X}.0",
                number("pci_domain_id")?,
                number("pci_bus_id")?,
                number("pci_device_id")?
            ),
        })
    })
}

/// (free, total) bytes on the card now; makes a context there.
pub fn free_total() -> Done<(u64, u64)> {
    with(|py| py.import("torch")?.getattr("cuda")?.call_method0("mem_get_info")?.extract())
}

/// What this process holds on the card already, in bytes (torch's cache included).
pub fn reserved() -> Done<u64> {
    with(|py| py.import("torch")?.getattr("cuda")?.call_method0("memory_reserved")?.extract())
}

/// CorridorKey's `window_starts`, which the plan must equal.
pub fn window_starts(total: usize, window: usize, stride: usize) -> Done<Vec<usize>> {
    with(|py| py.import("corridorkey.video_io")?.getattr("window_starts")?.call1((total, window, stride))?.extract())
}

/// The window's weights over its frames, a ramp where it overlaps its neighbours (CPU, float32).
pub fn taper(count: usize, overlap: usize, edge: Edge) -> Done<Tensor> {
    with(|py| {
        let torch = py.import("torch")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("is_first", matches!(edge, Edge::First | Edge::Only))?;
        kwargs.set_item("is_last", matches!(edge, Edge::Last | Edge::Only))?;
        kwargs.set_item("device", "cpu")?;
        kwargs.set_item("dtype", torch.getattr("float32")?)?;
        let taper = py.import("corridorkey.video_io")?.getattr("taper_weights")?;
        tensor(&taper.call((count, overlap), Some(&kwargs))?)
    })
}

/// The display view: sRGB of a linear picture.
pub fn srgb(linear: &Tensor) -> Done<Tensor> {
    call_tensor("corridorkey.color_utils", "linear_to_srgb", linear)
}

/// The model view: signed asinh of a linear picture.
pub fn asinh(linear: &Tensor) -> Done<Tensor> {
    call_tensor("corridorkey.color_utils", "linear_to_asinh", linear)
}

/// What C-RADIO and MoGe are fed: the frames (B, T, 3, H, W) shrunk by area.
pub fn foundation_inputs(rgb: &Tensor) -> Done<(Tensor, Tensor)> {
    with(|py| {
        let both = py.import("corridorkey.runtime")?.getattr("_build_foundation_inputs")?.call1((arg(rgb),))?;
        let (radio, moge): (PyTensor, PyTensor) = both.extract()?;
        Ok((radio.0, moge.0))
    })
}

impl Meta {
    /// A job of `size` plates, padded to `shape` by `pad` (left, right, top, bottom).
    pub fn new(size: (usize, usize), shape: (usize, usize), pad: (usize, usize, usize, usize)) -> Done<Meta> {
        with(|py| {
            let meta = PyDict::new(py);
            for key in ["native_hw", "output_hw", "model_native_hw"] {
                meta.set_item(key, size)?;
            }
            meta.set_item("shape_hw", shape)?;
            meta.set_item("pad", pad)?;
            Ok(Meta(meta.unbind()))
        })
    }
}

impl RvmState {
    pub fn none() -> RvmState {
        Python::attach(|py| RvmState(py.None()))
    }
}

impl Model {
    /// Puts `group` on the card or in RAM.
    pub fn place(&self, group: Group, place: Place) -> Done<()> {
        with(|py| {
            let module = self.model.bind(py).getattr(group.name())?;
            module.call_method0(if place == Place::Card { "cuda" } else { "cpu" })?;
            Ok(())
        })
    }

    /// Does the model have an RVM? (It may be left out.)
    pub fn has_rvm(&self) -> Done<bool> {
        with(|py| Ok(!self.model.bind(py).getattr("foundations")?.getattr("rvm")?.is_none()))
    }

    /// Does stage 1 take C-RADIO features?
    pub fn has_cradio(&self) -> Done<bool> {
        with(|py| Ok(self.model.bind(py).getattr("stage1")?.getattr("cradio_dim")?.extract::<i64>()? > 0))
    }

    /// RVM's mean and standard deviation of its features, as the model holds them.
    pub fn rvm_norm(&self) -> Done<(Tensor, Tensor)> {
        with(|py| {
            let foundations = self.model.bind(py).getattr("foundations")?;
            Ok((tensor(&foundations.getattr("rvm_mean")?)?, tensor(&foundations.getattr("rvm_std")?)?))
        })
    }

    /// RVM over `small` frames (1, T, 3, h, w) after the earlier ones, recurrent: its features and the new state.
    pub fn rvm(&self, small: &Tensor, state: &RvmState) -> Done<(Tensor, RvmState)> {
        with(|py| {
            let rvm = self.model.bind(py).getattr("foundations")?.getattr("rvm")?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("state", state.0.bind(py))?;
            let (features, next) = within(py, &[autocast(py)?], || {
                let both = rvm.call((arg(small),), Some(&kwargs))?;
                Ok((both.get_item(0)?, both.get_item(1)?))
            })?;
            Ok((tensor(&features)?, RvmState(next.unbind())))
        })
    }

    /// C-RADIO and MoGe features of a batch of frames: (moge, cradio).
    pub fn foundations(&self, radio: &Tensor, moge: &Tensor) -> Done<(Tensor, Option<Tensor>)> {
        let cradio = self.has_cradio()?;
        with(|py| {
            let foundations = self.model.bind(py).getattr("foundations")?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("rgb_cradio", arg(radio))?;
            kwargs.set_item("rgb_moge", arg(moge))?;
            let found = within(py, &[autocast(py)?], || foundations.call((), Some(&kwargs)))?;
            let moge = tensor(&found.get_item("moge")?)?;
            let cradio = if cradio { Some(tensor(&found.get_item("cradio")?)?) } else { None };
            Ok((moge, cradio))
        })
    }

    /// Stage 1 over a window: (baton, aux), each (1, T, ...).
    pub fn stage1(&self, input: Stage1Input<'_>) -> Done<(Tensor, Tensor)> {
        with(|py| {
            let stage1 = self.model.bind(py).getattr("stage1")?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("cradio_feat", input.cradio.map(arg))?;
            kwargs.set_item("rvm_feat", input.rvm.map(arg))?;
            kwargs.set_item("t_stride", 1.0)?;
            kwargs.set_item("hint_quality", arg(input.quality))?;
            let args = (arg(input.rgb), arg(input.hint), arg(input.moge));
            let out = within(py, &[autocast(py)?], || stage1.call(args, Some(&kwargs)))?;
            Ok((tensor(&out.get_item("baton")?)?, tensor(&out.get_item("aux")?)?))
        })
    }

    /// Stage 2 over one frame's model view (1, 1, 3, H, W) and baton: the logits.
    pub fn stage2(&self, view: &Tensor, baton: &Tensor) -> Done<Tensor> {
        with(|py| {
            let stage2 = self.model.bind(py).getattr("stage2")?;
            let torch = py.import("torch")?;
            let managers = [torch.getattr("inference_mode")?.call0()?, autocast(py)?];
            let logits = within(py, &managers, || stage2.call1((arg(view), arg(baton))))?;
            let logits = if logits.is_instance_of::<PyTuple>() { logits.get_item(0)? } else { logits };
            tensor(&logits)
        })
    }
}

/// CorridorKey's render of stage 2's logits (1, 4, H, W) to linear float32 alpha and foreground.
pub fn render(meta: &Meta, logits: &Tensor) -> Done<Rendered> {
    with(|py| {
        let outputs = PySet::new(py, OUTPUTS)?;
        let render = py.import("corridorkey.runtime")?.getattr("_render_predictions_exr_torch")?;
        let found = render.call1((meta.0.bind(py), outputs, py.None(), arg(logits)))?;
        let from_numpy = py.import("torch")?.getattr("from_numpy")?;
        let fg = tensor(&from_numpy.call1((found.get_item("fg")?,))?)?;
        let alpha = tensor(&from_numpy.call1((found.get_item("alpha")?,))?)?;
        Ok(Rendered { fg, alpha })
    })
}

/// Makes torch's kernels deterministic, for the tests that compare two runs bit for bit; some kernels
/// (atomics in a backward or a scatter) otherwise differ a little from run to run, with the same program.
#[cfg(test)]
pub fn deterministic() -> Done<()> {
    // before the first cuBLAS handle
    unsafe { std::env::set_var("CUBLAS_WORKSPACE_CONFIG", ":4096:8") };
    with(|py| {
        py.import("torch")?.call_method1("use_deterministic_algorithms", (true,))?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::corridorkey;

    /// Packages come from the venv, as for its own Python: once the base interpreter's site-packages and the user's
    /// (`pip install --user`) came first, so other versions than setup's could key.
    #[test]
    fn packages_come_from_the_venv() {
        let Some(install) = corridorkey() else {
            eprintln!("skipped: no CorridorKey");
            return;
        };
        start(&install).unwrap();
        let venv = install.join(".venv").to_string_lossy().into_owned();
        let (path, foreign, user) = with(|py| {
            let path: Vec<String> = py.import("sys")?.getattr("path")?.extract()?;
            let user = py.import("site")?.getattr("ENABLE_USER_SITE")?.is_truthy()?;
            Ok((path, foreign_sites(py)?, user))
        })
        .unwrap();
        let first = path.iter().position(|entry| entry.contains("site-packages")).unwrap();
        assert!(path[first].starts_with(&venv), "{path:?}");
        assert!(!path.iter().any(|entry| foreign.contains(entry)), "{path:?} {foreign:?}");
        assert!(!user, "the user's site is off");
    }
}
