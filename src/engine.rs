//! Finding the trainer and what it runs on. Order for each: a path given
//! explicitly (flag, then environment), then beside vperf-gs, then a sibling
//! checkout, then PATH. An explicit path that does not exist is an error,
//! never silently replaced by something else.

use crate::args::Cli;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug)]
pub struct Engine {
    /// A perf-gs source checkout (holds src/trainer). None when the trainer is
    /// installed into the Python found.
    pub home: Option<PathBuf>,
    pub python: Option<PathBuf>,
    /// slangpy's version when the trainer imports, or what Python said when it did not.
    pub import: Option<Result<String, String>>,
    pub colmap: Option<PathBuf>,
}

fn exe(name: &str) -> String {
    if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    }
}

fn on_path(file: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|d| d.join(file)).find(|p| p.is_file())
}

fn env(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|v| !v.is_empty())
}

fn explicit(what: &str, flag: &Option<String>, key: &str, ok: fn(&Path) -> bool) -> Result<Option<PathBuf>, String> {
    let Some(s) = flag.clone().or_else(|| env(key)) else { return Ok(None) };
    let p = PathBuf::from(&s);
    if ok(&p) {
        Ok(Some(std::path::absolute(&p).unwrap_or(p)))
    } else {
        Err(format!("{what} was set to {s}, which is not there"))
    }
}

fn is_home(dir: &Path) -> bool {
    dir.join("src").join("trainer").join("frontend").join("app.py").is_file()
}

fn venv_python(dir: &Path) -> PathBuf {
    if cfg!(windows) {
        dir.join("Scripts").join("python.exe")
    } else {
        dir.join("bin").join("python")
    }
}

/// Whether this checkout of the trainer has the depth loss (--depth-weight,
/// --depth-dir), which the published perf-gs does not: it is a fork's addition.
pub fn has_depth_loss(home: &Path) -> bool {
    home.join("src").join("trainer").join("data").join("depth.py").is_file()
}

/// What the trainer needs in its environment whichever way it is started.
pub fn python_env(home: Option<&Path>) -> Vec<(&'static str, OsString)> {
    let mut v: Vec<(&'static str, OsString)> = vec![
        // Progress lines as they happen, and no code-page failures on a pipe.
        ("PYTHONUNBUFFERED", "1".into()),
        ("PYTHONIOENCODING", "utf-8".into()),
    ];
    if let Some(h) = home {
        let src = h.join("src");
        let joined = match std::env::var_os("PYTHONPATH") {
            Some(old) if !old.is_empty() => std::env::join_paths(std::iter::once(src.clone()).chain(std::env::split_paths(&old))).unwrap_or(src.into()),
            _ => src.into(),
        };
        v.push(("PYTHONPATH", joined));
    }
    v
}

pub fn locate(cli: &Cli, exe_dir: &Path) -> Result<Engine, String> {
    // The executable's folder and up to four above it, so a build run from
    // target/release still finds its neighbours.
    let roots: Vec<&Path> = exe_dir.ancestors().take(5).collect();

    let home = match explicit("the engine", &cli.engine, "VPERFGS_ENGINE", is_home)? {
        Some(p) => Some(p),
        None => roots.iter().flat_map(|r| [r.join("engine"), r.join("perf-gs")]).find(|p| is_home(p)),
    };
    let python = match explicit("python", &cli.python, "VPERFGS_PYTHON", Path::is_file)? {
        Some(p) => Some(p),
        None => home
            .iter()
            .map(|h| venv_python(&h.join(".venv")))
            .chain([exe_dir.join("python").join(exe("python"))])
            .find(|p| p.is_file())
            .or_else(|| ["python", "python3"].iter().find_map(|n| on_path(&exe(n)))),
    };
    let import = python.as_deref().map(|py| {
        let mut cmd = Command::new(py);
        cmd.args(["-c", "import slangpy, trainer.frontend.cli; print(slangpy.__version__)"]);
        cmd.envs(python_env(home.as_deref()));
        match cmd.output() {
            // The last line: slangpy may print warnings of its own before it.
            Ok(o) if o.status.success() => Ok(String::from_utf8_lossy(&o.stdout).lines().last().unwrap_or("").trim().to_string()),
            Ok(o) => Err(String::from_utf8_lossy(&o.stderr).lines().last().unwrap_or("it exited without a word").trim().to_string()),
            Err(e) => Err(format!("it could not be started: {e}")),
        }
    });
    let colmap = match explicit("colmap", &cli.colmap, "VPERFGS_COLMAP", Path::is_file)? {
        Some(p) => Some(p),
        None => on_path(&exe("colmap")).or_else(|| if cfg!(windows) { on_path("colmap.bat") } else { None }),
    };
    Ok(Engine { home, python, import, colmap })
}

/// Everything this run needs and does not have, each with what to do about it.
pub fn missing(e: &Engine, undistort: bool) -> Vec<String> {
    let mut m = Vec::new();
    match (&e.python, &e.import) {
        (None, _) => m.push("python 3.10 or newer: pass --python or set VPERFGS_PYTHON".into()),
        (Some(py), Some(Err(why))) => {
            let fix = match &e.home {
                Some(h) => format!("run: \"{}\" -m pip install -e \"{}\"", py.display(), h.display()),
                None => "get the perf-gs source (github.com/electronicarts/perf-gs) beside vperf-gs, or pass --engine, then pip install -e it".into(),
            };
            m.push(format!("the perf-gs trainer does not import in {} ({why}); {fix}", py.display()));
        }
        _ => {}
    }
    if undistort && e.colmap.is_none() {
        m.push(
            "colmap, to undistort the images: put it on PATH, pass --colmap or set VPERFGS_COLMAP \
             (or rebuild the dataset with a pinhole camera model)"
                .into(),
        );
    }
    m
}
