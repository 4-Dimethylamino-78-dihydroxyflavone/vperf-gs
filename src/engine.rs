//! Finding the trainer and what it runs on. Order for each: a path given
//! explicitly (flag, then environment), then beside vperf-gs, then a sibling
//! checkout, then PATH, then what vperf-gs set up itself (setup.rs). An
//! explicit path that does not exist is an error, never silently replaced by
//! something else.

use crate::args::Cli;
use crate::setup;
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
    /// The packages of the Python vperf-gs set up, when it is that one.
    pub packages: Option<PathBuf>,
    /// --engine or --python, or their variables, chose it: it is used or it is an error.
    pub chosen: bool,
    /// A checkout found first whose trainer does not import, and why.
    pub passed_over: Option<String>,
    pub colmap: Option<PathBuf>,
}

impl Engine {
    pub fn python_env(&self) -> Vec<(&'static str, OsString)> {
        python_env(self.home.as_deref(), self.packages.as_deref())
    }

    /// Whether to set a trainer up: none that was found works, and none was asked for by name.
    pub fn wants_setup(&self) -> bool {
        setup::SUPPORTED && !self.chosen && self.packages.is_none() && !matches!(self.import, Some(Ok(_)))
    }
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

pub fn is_home(dir: &Path) -> bool {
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

/// Whether the blue-noise table that the ultrafast preset uses is where the
/// trainer looks for it; it downloads it otherwise.
pub fn has_noise(home: Option<&Path>, out: &Path) -> bool {
    home.into_iter().chain([out]).any(|d| d.join(".stbn").join("assets").join("stbn_scalar_2Dx1Dx1D_128x128x64.npy").is_file())
}

/// Whether this run uses that table, going by the preset and by what is handed to the trainer as it is.
pub fn uses_noise(preset: &str, extra: &[String]) -> bool {
    let given = |flag: &str| {
        let values = extra.iter().enumerate().filter_map(|(n, x)| match x.strip_prefix(flag)? {
            "" => extra.get(n + 1).map(String::as_str),
            v => v.strip_prefix('='),
        });
        values.last()
    };
    given("--stbn-pixel-fraction").map_or(preset == "ultrafast", |f| f.parse().map_or(true, |f: f64| f < 1.0))
        && given("--stbn-source").map_or(true, |s| s == "nvidia")
        && given("--stbn-file").map_or(true, str::is_empty)
}

/// What the trainer needs in its environment whichever way it is started.
/// With `packages` it is the Python vperf-gs set up, which is to take nothing
/// from another Python on the machine.
pub fn python_env(home: Option<&Path>, packages: Option<&Path>) -> Vec<(&'static str, OsString)> {
    let mut v: Vec<(&'static str, OsString)> = vec![
        // Progress lines as they happen, and no code-page failures on a pipe.
        ("PYTHONUNBUFFERED", "1".into()),
        ("PYTHONIOENCODING", "utf-8".into()),
    ];
    if let (Some(h), Some(p)) = (home, packages) {
        // A folder name with a semicolon in it is the one thing that cannot be joined.
        v.push(("PYTHONPATH", std::env::join_paths([h.join("src"), p.to_path_buf()]).unwrap_or_default()));
        // Empty counts as not set.
        v.push(("PYTHONHOME", OsString::new()));
        v.push(("PYTHONNOUSERSITE", "1".into()));
    } else if let Some(h) = home {
        let src = h.join("src");
        let joined = match std::env::var_os("PYTHONPATH") {
            Some(old) if !old.is_empty() => std::env::join_paths(std::iter::once(src.clone()).chain(std::env::split_paths(&old))).unwrap_or(src.into()),
            _ => src.into(),
        };
        v.push(("PYTHONPATH", joined));
    }
    v
}

/// Import `modules`, slangpy among them: its version, or what Python said when it could not.
pub fn imports(python: &Path, env: &[(&'static str, OsString)], modules: &str) -> Result<String, String> {
    let mut cmd = Command::new(python);
    cmd.args(["-c", &format!("import {modules}; print(slangpy.__version__)")]);
    cmd.envs(env.iter().map(|(k, v)| (k, v)));
    match cmd.output() {
        // The last line: slangpy may print warnings of its own before it.
        Ok(o) if o.status.success() => Ok(String::from_utf8_lossy(&o.stdout).lines().last().unwrap_or("").trim().to_string()),
        Ok(o) => Err(String::from_utf8_lossy(&o.stderr).lines().last().unwrap_or("it exited without a word").trim().to_string()),
        Err(e) => Err(format!("it could not be started: {e}")),
    }
}

pub fn locate(cli: &Cli, exe_dir: &Path) -> Result<Engine, String> {
    // The executable's folder and up to four above it, so a build run from
    // target/release still finds its neighbours.
    let roots: Vec<&Path> = exe_dir.ancestors().take(5).collect();

    let mut home = match explicit("the engine", &cli.engine, "VPERFGS_ENGINE", is_home)? {
        Some(p) => Some(p),
        None => roots.iter().flat_map(|r| [r.join("engine"), r.join("perf-gs")]).find(|p| is_home(p)),
    };
    let mut python = match explicit("python", &cli.python, "VPERFGS_PYTHON", Path::is_file)? {
        Some(p) => Some(p),
        None => home
            .iter()
            .map(|h| venv_python(&h.join(".venv")))
            .chain([exe_dir.join("python").join(exe("python"))])
            .find(|p| p.is_file())
            .or_else(|| ["python", "python3"].iter().find_map(|n| on_path(&exe(n)))),
    };
    let modules = "slangpy, trainer.frontend.cli";
    let mut import = python.as_deref().map(|py| imports(py, &python_env(home.as_deref(), None), modules));
    let chosen = [(&cli.engine, "VPERFGS_ENGINE"), (&cli.python, "VPERFGS_PYTHON")].iter().any(|(flag, key)| flag.is_some() || env(key).is_some());
    let (mut packages, mut passed_over) = (None, None);
    if !chosen && !matches!(import, Some(Ok(_))) {
        if let (Some(h), Some(Err(why))) = (&home, &import) {
            passed_over = Some(format!("the trainer in {} does not import ({why})", h.display()));
        }
        if let Some(own) = setup::find_trainer() {
            import = Some(imports(&own.python, &python_env(Some(&own.home), Some(&own.packages)), modules));
            (home, python, packages) = (Some(own.home), Some(own.python), Some(own.packages));
        }
    }
    let colmap = match explicit("colmap", &cli.colmap, "VPERFGS_COLMAP", Path::is_file)? {
        Some(p) => Some(p),
        None => on_path(&exe("colmap")).or_else(|| if cfg!(windows) { on_path("colmap.bat") } else { None }).or_else(setup::find_colmap),
    };
    Ok(Engine { home, python, import, packages, chosen, passed_over, colmap })
}

/// Everything this run needs, does not have and cannot set up, each with
/// what to do about it.
pub fn missing(e: &Engine, undistort: bool) -> Vec<String> {
    let mut m = Vec::new();
    match (&e.python, &e.import) {
        _ if e.wants_setup() => {} // setup::plan_line says whether it can be
        // It imported on the day it was set up.
        (_, Some(Err(why))) if e.packages.is_some() => {
            let dir = e.packages.as_deref().and_then(Path::parent).unwrap_or(Path::new(""));
            let fix = match dir.parent().is_none_or(setup::fits) {
                true => format!("delete {} and run again to set it up anew", dir.display()),
                false => format!("{} is too long a path for Windows: move vperf-gs and its runtime folder to a shorter one", dir.display()),
            };
            m.push(format!("the trainer vperf-gs set up does not import any more ({why}); {fix}"));
        }
        (None, _) => m.push("python 3.10 or newer: pass --python or set VPERFGS_PYTHON".into()),
        (Some(py), Some(Err(why))) => {
            let fix = match &e.home {
                Some(h) => format!("run: \"{}\" -m pip install -e \"{}\"", py.display(), h.display()),
                None => "get the perf-gs source (github.com/electronicarts/perf-gs) beside vperf-gs, or pass --engine, then pip install -e it".into(),
            };
            let own = if setup::SUPPORTED { "; or leave --engine and --python out, and vperf-gs sets up its own" } else { "" };
            m.push(format!("the perf-gs trainer does not import in {} ({why}); {fix}{own}", py.display()));
        }
        _ => {}
    }
    match undistort && e.colmap.is_none() {
        true if setup::SUPPORTED => {}
        true => m.push(
            "colmap, to undistort the images: put it on PATH, pass --colmap or set VPERFGS_COLMAP \
             (or rebuild the dataset with a pinhole camera model)"
                .into(),
        ),
        false => {}
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn which_runs_use_the_noise_table() {
        let uses = |preset: &str, extra: &str| uses_noise(preset, &extra.split_whitespace().map(String::from).collect::<Vec<_>>());
        assert!(uses("ultrafast", "") && !uses("balanced", ""));
        assert!(uses("ultrafast", "--stbn-seed 3") && uses("balanced", "--stbn-pixel-fraction 0.5"));
        assert!(!uses("ultrafast", "--stbn-pixel-fraction=1") && !uses("ultrafast", "--stbn-source white") && !uses("ultrafast", "--stbn-file t.npy"));
    }
}
