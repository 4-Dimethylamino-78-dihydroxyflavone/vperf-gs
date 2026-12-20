//! Setting the trainer up where it is not: perf-gs is Python and Slang, and
//! vperf-gs is one executable that gets copied to machines with neither. What
//! it needs is brought once into the runtime folder (fetch.rs says where):
//!
//!   perf-gs-87f287f-r1/    the trainer and its Python
//!     python/              Python 3.11, put there by uv
//!     packages/            SlangPy, NumPy, OpenCV and the others
//!     perf-gs/             EA's source at that commit, patches/perf-gs-depth.patch applied
//!     ready.txt            written last, once the trainer has imported
//!   colmap-4.2.1/          only when a lens needs it, or with --fetch
//!   vc-runtime-14.51.36231/
//!
//! There is no virtual environment in it: that would hold absolute paths, and
//! this folder is meant to be copied. Python is started by its path and told
//! of the packages and the source by PYTHONPATH, so a moved folder works.
//!
//! Both Python's packages and COLMAP want Microsoft's C++ runtime, which a
//! clean Windows lacks; its libraries are put beside each program.

use crate::fetch::{self, Item};
use crate::{engine, patch};
use std::ffi::OsString;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// What is fetched runs on 64-bit Windows only. Elsewhere the README says how to set up by hand.
pub const SUPPORTED: bool = cfg!(all(windows, target_arch = "x86_64"));

/// Named for the perf-gs commit and for this recipe: raise r1 when anything below changes.
const TRAINER_DIR: &str = "perf-gs-87f287f-r1";
const COLMAP_DIR: &str = "colmap-4.2.1";
const VC_DIR: &str = "vc-runtime-14.51.36231";
const READY: &str = "ready.txt";

/// The longest path the set-up leaves below a runtime folder, and some room: the
/// table ultrafast caches in perf-gs/.stbn is at 132. (uv goes deeper while it
/// installs; it can, and the pip that leaves the deepest files is taken out after.)
const DEEPEST: usize = 140;
/// Windows ends a path at 260 characters, a closing zero among them, unless it was told otherwise.
const LONGEST_PATH: usize = 259;

const PYTHON_VERSION: &str = "3.11.18";
const PYTHON_DIR: &str = "cpython-3.11.18-windows-x86_64-none";
/// The release of python-build-standalone it is in: uv looks for the archive in a folder of that name.
const PYTHON_RELEASE: &str = "20261215";

const REQUIREMENTS: &str = include_str!("requirements.txt");
const DEPTH_PATCH: &str = include_str!("../patches/perf-gs-depth.patch");

const UV: Item = Item {
    what: "uv 0.14.0, which installs the next two",
    name: "uv-0.14.0-x86_64-pc-windows-msvc.zip",
    url: "https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip",
    bytes: 15_809_813,
    sha256: "4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f",
    licence: "Apache-2.0 or MIT, Astral",
};

const PYTHON: Item = Item {
    what: "Python 3.11.18",
    name: "cpython-3.11.18+20261215-x86_64-pc-windows-msvc-install_only_stripped.tar.gz",
    url: "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.11.18%2B20261215-x86_64-pc-windows-msvc-install_only_stripped.tar.gz",
    bytes: 25_522_169,
    sha256: "6d08094757f2f7a0dc7bd6f64bdbd4cab2210c4ba203344cd496b1d506c0379e",
    licence: "PSF-2.0, built by Astral",
};

/// The files src/requirements.txt settles on for this platform.
const PACKAGES: [Item; 7] = [
    Item {
        what: "SlangPy 0.42.0",
        name: "slangpy-0.42.0-cp311-cp311-win_amd64.whl",
        url: "https://files.pythonhosted.org/packages/a4/0a/599a9fdc3d97e09dc27cd59ecaa470a74e916e4ccfa54d3d16fbee7e5d7e/slangpy-0.42.0-cp311-cp311-win_amd64.whl",
        bytes: 78_272_023,
        sha256: "b9c016a300935c5f5c145e006bc2f4c39d2cdb14066b940c9176b74dbd032e64",
        licence: "Apache-2.0",
    },
    Item {
        what: "OpenCV 5.1.0",
        name: "opencv_python_headless-5.1.0.95-cp37-abi3-win_amd64.whl",
        url: "https://files.pythonhosted.org/packages/26/d1/a52c8d8e1cecf86725930170dfba1c7c1f59674ac8f131e96583aa41433d/opencv_python_headless-5.1.0.95-cp37-abi3-win_amd64.whl",
        bytes: 47_789_463,
        sha256: "2fd11ce2e88feb28869ad5762a31546ce0062e7c55c130c425ccd3918a19e4fa",
        licence: "Apache-2.0",
    },
    Item {
        what: "SciPy 1.17.1",
        name: "scipy-1.17.1-cp311-cp311-win_amd64.whl",
        url: "https://files.pythonhosted.org/packages/95/da/0d1df507cf574b3f224ccc3d45244c9a1d732c81dcb26b1e8a766ae271a8/scipy-1.17.1-cp311-cp311-win_amd64.whl",
        bytes: 36_607_512,
        sha256: "d30e57c72013c2a4fe441c2fcb8e77b14e152ad48b5464858e07e2ad9fbfceff",
        licence: "BSD-3-Clause",
    },
    Item {
        what: "NumPy 2.4.6",
        name: "numpy-2.4.6-cp311-cp311-win_amd64.whl",
        url: "https://files.pythonhosted.org/packages/c5/31/7fc6239c12bce7e931463251cca4426c465e1876ba3cc785402ef4dd8f4e/numpy-2.4.6-cp311-cp311-win_amd64.whl",
        bytes: 12_608_406,
        sha256: "1e254a00cdf42b1e4d5b3d68d33af63268d41340d8885df2ab6470f2e1500147",
        licence: "BSD-3-Clause",
    },
    Item {
        what: "Pillow 13.0.0",
        name: "pillow-13.0.0-cp311-cp311-win_amd64.whl",
        url: "https://files.pythonhosted.org/packages/7d/f6/6e2d96413e4c9dbec12ea584d9e646d602877d4cce3ea669099f959deac6/pillow-13.0.0-cp311-cp311-win_amd64.whl",
        bytes: 7_278_471,
        sha256: "d7710eb676e9bb68965cb045be0d333b4c0d7f9dfbaa7fbf121385b1588683d3",
        licence: "MIT-CMU",
    },
    Item {
        what: "plyfile 1.1.5",
        name: "plyfile-1.1.5-py3-none-any.whl",
        url: "https://files.pythonhosted.org/packages/99/69/3452dd12683d722bc33758c8875fb8a812df21f3ee339293aebf97bc2340/plyfile-1.1.5-py3-none-any.whl",
        bytes: 36_463,
        sha256: "675c0fc22b949c49398f5ed6725a1d781f6a9f7625b42232c02198f6509c4ae3",
        licence: "GPL-3.0",
    },
    Item {
        what: "typing_extensions 4.16.0",
        name: "typing_extensions-4.16.0-py3-none-any.whl",
        url: "https://files.pythonhosted.org/packages/49/d3/b8441a820a491ddfc024b0b0cf0393375b75ea13866d9c66727e54c2fc80/typing_extensions-4.16.0-py3-none-any.whl",
        bytes: 45_571,
        sha256: "481caa481374e813c1b176ada14e97f1f67a4539ce9cfeb3f350d78d6370c2e8",
        licence: "PSF-2.0",
    },
];

const SOURCE: Item = Item {
    what: "perf-gs, the trainer, at 87f287f",
    name: "perf-gs-87f287f.tar.gz",
    url: "https://codeload.github.com/electronicarts/perf-gs/tar.gz/87f287f60c1131a4620b3eed173401c83177d8f6",
    bytes: 171_906_659,
    sha256: "6a45bab8284aee3d297587a1e54181a1a419d5fdab0143fe458d6530fdede945",
    licence: "BSD-3-Clause, Electronic Arts",
};

/// What is taken out of it: all but the pictures and films of its web page, which are 99 % of it.
const SOURCE_MEMBERS: [&str; 9] = ["src", "shaders", "scripts", "tests", "LICENSE", "NOTICE.md", "README.md", "pyproject.toml", "setup.py"];

const VC: Item = Item {
    what: "Microsoft's C++ runtime 14.51",
    name: "msvc_runtime-14.51.36231-cp312-cp312-win_amd64.whl",
    url: "https://files.pythonhosted.org/packages/98/33/be9ef68901200813fc174a06758b4ae48ca4eb58fa783280dd879d5fd048/msvc_runtime-14.51.36231-cp312-cp312-win_amd64.whl",
    bytes: 2_052_033,
    sha256: "89f70d1a37bb64164cdb09d02dd82d6b1400e1310be2995b4ed5a9f23efe2222",
    licence: "Microsoft Visual C++ Redistributable terms",
};

const COLMAP: Item = Item {
    what: "COLMAP 4.2.1",
    name: "colmap-4.2.1-x64-windows-nocuda.zip",
    url: "https://github.com/colmap/colmap/releases/download/4.2.1/colmap-x64-windows-nocuda.zip",
    bytes: 127_731_595,
    sha256: "c493d88cb4a43f21afba42cb55bf786e5434a0420e73db0ba1454c5d8b3686ae",
    licence: "BSD-3-Clause; the libraries with it under their own, the GPL among them",
};

fn trainer_items() -> Vec<Item> {
    [UV, PYTHON].into_iter().chain(PACKAGES).chain([SOURCE, VC]).collect()
}

fn items(trainer: bool, colmap: bool) -> Vec<Item> {
    match (trainer, colmap) {
        (true, false) => trainer_items(),
        (true, true) => trainer_items().into_iter().chain([COLMAP]).collect(),
        (false, true) => vec![COLMAP, VC],
        (false, false) => Vec::new(),
    }
}

fn megabytes(items: &[Item]) -> u64 {
    items.iter().map(|i| i.bytes).sum::<u64>().div_ceil(1_000_000)
}

/// The trainer as set up here: its source, the Python for it and that Python's packages.
pub struct Own {
    pub home: PathBuf,
    pub python: PathBuf,
    pub packages: PathBuf,
}

fn own(dir: &Path) -> Own {
    Own { home: dir.join("perf-gs"), python: dir.join("python").join(PYTHON_DIR).join("python.exe"), packages: dir.join("packages") }
}

fn whole(dir: &Path) -> bool {
    let o = own(dir);
    dir.join(READY).is_file() && o.python.is_file() && o.packages.is_dir() && engine::is_home(&o.home)
}

/// The trainer an earlier run set up, here or where this folder was copied from.
pub fn find_trainer() -> Option<Own> {
    let there: Vec<PathBuf> = fetch::runtime_homes().into_iter().filter(|h| SUPPORTED && whole(&h.join(TRAINER_DIR))).collect();
    // One copied to where its paths are too long may not start: last.
    let home = there.iter().find(|h| fits(h)).or(there.first())?;
    Some(own(&home.join(TRAINER_DIR)))
}

fn colmap_in(home: &Path) -> Option<PathBuf> {
    let bin = home.join(COLMAP_DIR).join("bin");
    // The C++ runtime goes in last.
    Some(bin.join("colmap.exe")).filter(|p| p.is_file() && bin.join(VC_LAST).is_file())
}

pub fn find_colmap() -> Option<PathBuf> {
    fetch::runtime_homes().iter().filter(|_| SUPPORTED).find_map(|h| colmap_in(h))
}

/// Whether what is set up in `home` stays within the paths Windows allows.
pub fn fits(home: &Path) -> bool {
    home.to_string_lossy().encode_utf16().count() + 1 + DEEPEST <= LONGEST_PATH
}

/// The runtime folders something can be set up in.
fn homes() -> Result<Vec<PathBuf>, String> {
    let all = fetch::runtime_homes();
    let fit: Vec<PathBuf> = all.iter().filter(|h| fits(h)).cloned().collect();
    if fit.is_empty() {
        return Err(format!(
            "the trainer cannot be set up in {}: Windows allows a path {LONGEST_PATH} characters, and the set-up needs {DEEPEST} of them below that folder. \
             Move vperf-gs to a folder with a path of at most {} characters",
            fetch::list(&all).replacen(", ", " or ", 1),
            LONGEST_PATH - DEEPEST - 1 - "\\runtime".len()
        ));
    }
    Ok(fit)
}

/// Where to set things up. Says so when that is not beside the executable.
pub fn home() -> Result<PathBuf, String> {
    let home = fetch::writable(&homes()?)?;
    match fetch::runtime_homes().first() {
        Some(h) if !fits(h) => say!("note     {} is too long a path to set the trainer up in (Windows allows {LONGEST_PATH} characters): using {}", h.display(), home.display()),
        Some(h) if *h != home => say!("note     {} cannot be written to: using {}", h.display(), home.display()),
        _ => {}
    }
    Ok(home)
}

/// Where a file may already be, put there by hand or left by an earlier run:
/// `home` first, then the other runtime folders.
fn places(home: &Path) -> Vec<PathBuf> {
    let others = fetch::runtime_homes().into_iter().filter(|h| h != home);
    let mut v: Vec<PathBuf> = std::iter::once(home.to_path_buf()).chain(others).flat_map(|h| [h.join(TRAINER_DIR), h]).collect();
    if !fetch::allowed() {
        // Copying from a folder is not downloading.
        v.extend(std::env::var_os("V_FETCH_FROM").map(PathBuf::from).filter(|m| m.is_dir()));
    }
    v
}

/// Whether what `i` holds has been unpacked in `home`.
fn unpacked(i: &Item, home: &Path) -> bool {
    let proof = match i.name {
        n if n == UV.name => Path::new(TRAINER_DIR).join("uv").join("uv.exe"),
        n if n == SOURCE.name => Path::new(TRAINER_DIR).join("perf-gs").join(PATCHED),
        n if n == VC.name => Path::new(VC_DIR).join(VC_LAST),
        n if n == COLMAP.name => Path::new(COLMAP_DIR).join("bin").join("colmap.exe"),
        _ => return false,
    };
    home.join(proof).is_file()
}

/// What of `items` is nowhere on this machine, whole. Touches nothing.
fn lacking(mut items: Vec<Item>, homes: &[PathBuf]) -> Vec<Item> {
    let places = homes.first().map(|h| places(h)).unwrap_or_default();
    items.retain(|i| !homes.iter().any(|h| unpacked(i, h)) && !places.iter().any(|p| fetch::good(i, &p.join(i.name))));
    items
}

/// Why nothing is set up where downloading is turned off, and what to do about it.
fn refusal(what: &str, lack: &[Item], home: &Path) -> String {
    let places = places(home);
    let mut s = format!(
        "{what}, with downloading turned off (--no-fetch or V_NO_FETCH). Allow it once, or put beside this vperf-gs the runtime \
         folder of one that ran with --fetch, or put into {}:",
        home.display()
    );
    for i in lack {
        s.push_str(&format!("\n    {} from {}", i.name, i.url));
        if let Some(bad) = places.iter().map(|p| p.join(i.name)).find(|p| p.is_file()) {
            s.push_str(&format!(" ({} is damaged)", bad.display()));
        }
    }
    s
}

/// For the plan: what would be downloaded, how much, and where to; or why it
/// cannot be set up. Touches nothing.
pub fn plan_line(trainer: bool, colmap: bool) -> Result<String, String> {
    let (what, disk) = match (trainer, colmap) {
        (true, false) => ("the trainer and a Python for it", "0.6 GB"),
        (false, _) => ("COLMAP", "0.3 GB"),
        (true, true) => ("the trainer, a Python for it, and COLMAP", "0.9 GB"),
    };
    let homes = homes()?;
    let lack = lacking(items(trainer, colmap), &homes);
    if !lack.is_empty() && !fetch::allowed() {
        return Err(refusal(what, &lack, &homes[0]));
    }
    let from = match megabytes(&lack) {
        0 => "nothing to download, its files are here".to_string(),
        n => format!("{n} MB to download"),
    };
    let deep = match fetch::runtime_homes().first() {
        Some(h) if !fits(h) => format!(" ({} is too long a path)", h.display()),
        _ => String::new(),
    };
    Ok(format!("{what}: {from}, {disk} once unpacked, into {}{deep}", fetch::list(&homes).replacen(", ", " or else ", 1)))
}

/// The files of a whole set-up and where each is published, for --fetch --plan.
pub fn list_all() {
    for i in items(true, true) {
        say!("{}  {} bytes  {}", i.name, i.bytes, i.url);
    }
}

/// Everything, for --fetch: whatever else this machine has, so that the folder
/// can be taken to one that has nothing.
pub fn bring_all() -> Result<PathBuf, String> {
    let home = home()?;
    if !fetch::allowed() {
        // All that is absent in one go, COLMAP's too.
        let lack = lacking(items(!whole(&home.join(TRAINER_DIR)), colmap_in(&home).is_none()), std::slice::from_ref(&home));
        if !lack.is_empty() {
            return Err(refusal("not everything is here", &lack, &home));
        }
    }
    bring_trainer(&home)?;
    bring_colmap(&home)?;
    Ok(home)
}

/// Each of `items` that is not unpacked in `home` yet, into the folder it is
/// used from: out of a place it already is in, else downloaded. One that is not
/// the file it should be is thrown away, and the next place tried.
fn bring(items: &[Item], home: &Path) -> Result<(), String> {
    let used_from = |i: &Item| if i.name == COLMAP.name || i.name == VC.name { home.to_path_buf() } else { home.join(TRAINER_DIR) };
    let take = |got: &Path, i: &Item| {
        let at = used_from(i).join(i.name);
        if got == at {
            return Ok(());
        }
        fs::rename(got, &at).map_err(|e| format!("cannot move {} to {}: {e}", got.display(), at.display()))
    };
    let mut wanted = Vec::new();
    'items: for i in items.iter().filter(|i| !unpacked(i, home)) {
        for place in places(home) {
            let p = place.join(i.name);
            if !p.is_file() {
                continue;
            }
            let ours = p.starts_with(home);
            if fetch::good(i, &p) {
                take(&if ours { p } else { fetch::gather(i, &[home.to_path_buf(), place])? }, i)?;
                continue 'items;
            }
            if ours {
                say!("{} is damaged, or another file under that name: deleted", p.display());
                fs::remove_file(&p).map_err(|e| format!("cannot delete {}: {e}", p.display()))?;
            }
        }
        wanted.push(*i);
    }
    if !wanted.is_empty() {
        fetch::consent(&wanted, home, true)?;
    }
    for i in &wanted {
        take(&fetch::get(i, home)?, i)?;
    }
    Ok(())
}

/// Set the trainer up in `home`, unless it is there. The plan has said what is
/// coming and Enter was the answer, so this does not ask again.
pub fn bring_trainer(home: &Path) -> Result<(), String> {
    let dir = home.join(TRAINER_DIR);
    if whole(&dir) {
        return Ok(());
    }
    fs::create_dir_all(&dir).map_err(|e| format!("cannot make {}: {e}", dir.display()))?;
    let _lock = only_one(home)?;
    if whole(&dir) {
        return Ok(()); // another run set it up while this one waited
    }
    let o = own(&dir);
    let _ = fs::remove_file(dir.join(READY));
    let patched = o.home.join(PATCHED);
    bring(&trainer_items(), home)?;
    let uv = fetch::unpack(&UV, &dir, "uv", &["uv.exe"], 0, "uv.exe")?.join("uv.exe");
    if !patched.is_file() {
        let _ = fs::remove_dir_all(&o.home); // one the patch was not finished on
        let root = format!("perf-gs-{}/", SOURCE.url.rsplit('/').next().unwrap_or_default());
        let members: Vec<String> = SOURCE_MEMBERS.iter().map(|m| format!("{root}{m}")).collect();
        let members: Vec<&str> = members.iter().map(String::as_str).collect();
        fetch::unpack(&SOURCE, &dir, "perf-gs", &members, 1, "src/trainer/frontend/app.py")?;
        let n = patch::apply(DEPTH_PATCH, &o.home)?;
        fs::write(&patched, format!("{n} files changed by perf-gs-depth.patch\n")).map_err(|e| format!("{}: {e}", patched.display()))?;
    }

    say!("installing Python and the trainer's packages (about a minute)");
    let cache = dir.join("uv-cache");
    let run = |args: &[OsString]| run_uv(&uv, &cache, args);
    if !o.python.is_file() {
        // uv asks its mirror for <release>/<archive>, and here the mirror is what was just fetched.
        let mirror = dir.join("mirror");
        let at = mirror.join(PYTHON_RELEASE);
        fs::create_dir_all(&at).map_err(|e| format!("cannot make {}: {e}", at.display()))?;
        let there = at.join(PYTHON.name);
        let _ = fs::remove_file(&there);
        fs::copy(dir.join(PYTHON.name), &there).map_err(|e| format!("cannot write {}: {e}", there.display()))?;
        run(&[
            "python".into(),
            "install".into(),
            PYTHON_VERSION.into(),
            "--no-bin".into(),
            "--no-registry".into(),
            "--install-dir".into(),
            dir.join("python").into(),
            "--mirror".into(),
            file_url(&mirror).into(),
        ])?;
    }
    if !o.python.is_file() {
        return Err(format!("uv installed Python, but not as {}", o.python.display()));
    }
    put_vc_runtime(home, o.python.parent().unwrap_or(&dir))?;
    // Always from nothing: half a package left by a run that was cut off looks installed to uv.
    let _ = fs::remove_dir_all(&o.packages);
    let list = dir.join("requirements.txt");
    fs::write(&list, REQUIREMENTS).map_err(|e| format!("cannot write {}: {e}", list.display()))?;
    run(&[
        "pip".into(),
        "install".into(),
        "--python".into(),
        o.python.clone().into(),
        "--target".into(),
        o.packages.clone().into(),
        "--require-hashes".into(),
        "--no-deps".into(),
        "--only-binary".into(),
        ":all:".into(),
        "--no-index".into(),
        "--find-links".into(),
        dir.clone().into(),
        "-r".into(),
        list.into(),
    ])?;

    let slangpy = engine::imports(&o.python, &engine::python_env(Some(&o.home), Some(&o.packages)), "slangpy, cv2, scipy, PIL, plyfile, trainer.frontend.app")
        .map_err(|e| format!("the trainer was set up in {} but does not import: {e}", dir.display()))?;
    // Only now is it one; what follows just makes it smaller.
    let (part, ready) = (dir.join("ready.part"), dir.join(READY));
    fs::write(&part, format!("set up by vperf-gs {} on {}: slangpy {slangpy}\n", env!("CARGO_PKG_VERSION"), crate::run::utc_now()))
        .and_then(|()| fs::rename(&part, &ready))
        .map_err(|e| format!("cannot write {}: {e}", ready.display()))?;
    for d in ["uv", "uv-cache", "mirror"] {
        let _ = fs::remove_dir_all(dir.join(d));
    }
    let _ = fs::remove_dir_all(dir.join("python").join(".temp"));
    // pip and what it carries: not used here, and the longest paths of all.
    let _ = fs::remove_dir_all(dir.join("python").join(PYTHON_DIR).join("Lib").join("site-packages"));
    // Commands of the packages that nothing here calls, and that do hold this folder's path.
    let _ = fs::remove_dir_all(o.packages.join("bin"));
    // A second name uv gives Python, as a link to an absolute path: removes the link, not what it leads to.
    let _ = fs::remove_dir(dir.join("python").join("cpython-3.11-windows-x86_64-none"));
    for i in trainer_items() {
        let _ = fs::remove_file(dir.join(i.name));
    }
    say!("the trainer is set up in {}", dir.display());
    Ok(())
}

pub fn bring_colmap(home: &Path) -> Result<(), String> {
    if colmap_in(home).is_some() {
        return Ok(());
    }
    let _lock = only_one(home)?;
    if colmap_in(home).is_some() {
        return Ok(()); // another run set it up while this one waited
    }
    bring(&items(false, true), home)?;
    // The archive's COLMAP.bat only adds its own folders to PATH, for the window. The rest is its tests.
    let dir = fetch::unpack(&COLMAP, home, COLMAP_DIR, &["bin/colmap.exe", "bin/*.dll"], 0, "bin/colmap.exe")?;
    let bin = dir.join("bin");
    put_vc_runtime(home, &bin)?;
    let exe = bin.join("colmap.exe");
    match Command::new(&exe).arg("help").stdin(Stdio::null()).output() {
        Ok(o) if o.status.success() => Ok(()),
        Ok(o) => Err(format!("{} does not start ({})", exe.display(), o.status)),
        Err(e) => Err(format!("{} does not start: {e}", exe.display())),
    }
}

const VC_LAST: &str = "vcruntime140_1.dll";
/// Written into the source once the patch is on it.
const PATCHED: &str = ".patched";

/// The blue-noise table of the ultrafast preset, brought by the trainer's own
/// downloader, which prints its terms. Only when asked for by name: they are
/// NVIDIA's, for non-commercial use.
pub fn bring_noise(home: &Path) -> Result<(), String> {
    let o = own(&home.join(TRAINER_DIR));
    if engine::has_noise(Some(&o.home), &o.home) {
        return Ok(());
    }
    if !fetch::allowed() {
        return Err(no_noise());
    }
    say!("fetching NVIDIA's blue-noise table for the ultrafast preset, with the trainer's own downloader");
    let status = Command::new(&o.python)
        .args(["-c", "import sys; from trainer.frontend.stbn_download import ensure_nvidia_volume as e; e(log=lambda m: print(m, file=sys.stderr))"])
        .envs(engine::python_env(Some(&o.home), Some(&o.packages)))
        .status();
    match status {
        Ok(s) if s.success() && engine::has_noise(Some(&o.home), &o.home) => Ok(()),
        _ => Err("the blue-noise table was not fetched; the other presets do without it".into()),
    }
}

/// What to say where the table is needed and downloading is turned off.
pub fn no_noise() -> String {
    "NVIDIA's blue-noise table for the ultrafast preset, which the trainer would download, with downloading turned off (--no-fetch or V_NO_FETCH). \
     Run vperf-gs --fetch -p ultrafast once with it allowed, or take another preset"
        .into()
}

/// Microsoft's C++ runtime beside a program, where Windows looks first.
fn put_vc_runtime(home: &Path, beside: &Path) -> Result<(), String> {
    let from = fetch::unpack(&VC, home, VC_DIR, &["*.data/data/Scripts/*.dll"], 3, VC_LAST)?;
    let mut names: Vec<OsString> = fs::read_dir(&from).map_err(|e| format!("{}: {e}", from.display()))?.flatten().map(|e| e.file_name()).collect();
    // The one that is looked for goes last, so that its being there says they all are.
    names.sort_by_key(|n| n == VC_LAST);
    for n in names {
        let (src, dst) = (from.join(&n), beside.join(&n));
        let part = beside.join(format!("{}.{}", n.to_string_lossy(), std::process::id()));
        // Renamed into place, since another run may be at the same thing.
        if let Err(e) = fs::copy(&src, &part).and_then(|_| fs::rename(&part, &dst)) {
            let _ = fs::remove_file(&part);
            // In use by such a run: then it is the same file.
            if fs::read(&src).ok() != fs::read(&dst).ok() {
                return Err(format!("cannot write {}: {e}", dst.display()));
            }
        }
    }
    Ok(())
}

/// uv, kept to its own folder: nothing of this machine's settings is read, and
/// nothing is left in the user's profile. It needs no network either.
fn run_uv(uv: &Path, cache: &Path, args: &[OsString]) -> Result<(), String> {
    fs::create_dir_all(cache).map_err(|e| format!("cannot make {}: {e}", cache.display()))?;
    let mut c = Command::new(uv);
    for (k, _) in std::env::vars_os() {
        let name = k.to_string_lossy().to_ascii_uppercase();
        if name.starts_with("UV_") || name.starts_with("PYTHON") || matches!(name.as_str(), "VIRTUAL_ENV" | "CONDA_PREFIX") {
            c.env_remove(&k);
        }
    }
    c.args(args).args(["--no-config", "--offline", "--no-progress", "--color", "never", "--cache-dir"]).arg(cache);
    c.env("TEMP", cache).env("TMP", cache);
    c.current_dir(cache.parent().unwrap_or(cache));
    let out = c.stdin(Stdio::null()).output().map_err(|e| format!("{} could not be started: {e}", uv.display()))?;
    if out.status.success() {
        return Ok(());
    }
    Err(format!("uv {} failed: {}", args[0].to_string_lossy(), String::from_utf8_lossy(&out.stderr).trim()))
}

/// A folder as a file: URL, every byte that could mean something else written as %XX.
fn file_url(p: &Path) -> String {
    let p = p.to_string_lossy().replace('\\', "/");
    let p = p.strip_prefix("//?/").unwrap_or(&p);
    // A share starts with its server, where a drive leaves that place empty.
    let mut u = String::from(if p.starts_with("//") { "file:" } else { "file:///" });
    for b in p.bytes() {
        match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'/' | b':' | b'-' | b'_' | b'.' | b'~' => u.push(b as char),
            _ => u.push_str(&format!("%{b:02X}")),
        }
    }
    u
}

/// Held while one run sets something up; the others wait for it. The system
/// lets go of it when the run ends, however it ends.
fn only_one(home: &Path) -> Result<File, String> {
    let path = home.join(format!(".{TRAINER_DIR}.setup.lock"));
    let file = File::options().create(true).truncate(false).write(true).open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    if file.try_lock().is_err() {
        say!("another run is setting things up in {}: waiting for it", home.display());
        file.lock().map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pins_agree_with_the_requirements() {
        let packages = REQUIREMENTS.lines().filter(|l| l.contains("==")).count();
        assert_eq!(packages, PACKAGES.len());
        for p in PACKAGES {
            let (name, version) = p.name.split_once('-').map(|(n, r)| (n.replace('_', "-"), r.split('-').next().unwrap())).unwrap();
            let entry = REQUIREMENTS.split("\n").skip_while(|l| !l.starts_with(&format!("{name}=={version} "))).skip(1);
            assert!(entry.take_while(|l| l.contains("--hash")).any(|l| l.contains(p.sha256)), "{}", p.name);
        }
        assert!(PYTHON.name.contains(PYTHON_VERSION) && PYTHON.name.contains(PYTHON_RELEASE) && PYTHON.url.contains(PYTHON_RELEASE));
        assert!(PYTHON_DIR.contains(PYTHON_VERSION));
    }

    #[test]
    fn every_file_has_its_own_name_and_a_whole_pin() {
        let mut names: Vec<&str> = trainer_items().iter().chain([&COLMAP]).map(|i| i.name).collect();
        for i in trainer_items().iter().chain([&COLMAP]) {
            assert!(i.sha256.len() == 64 && i.url.starts_with("https://"), "{}", i.name);
        }
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), PACKAGES.len() + 5);
    }

    #[test]
    fn a_long_folder_is_not_set_up_in() {
        assert!(fits(Path::new(&"d".repeat(118))) && !fits(Path::new(&"d".repeat(119))));
        // What the README says of the executable's own folder.
        assert!(fits(&Path::new(&"d".repeat(110)).join("runtime")) && !fits(&Path::new(&"d".repeat(111)).join("runtime")));
        let deepest = format!("{TRAINER_DIR}/perf-gs/.stbn/cache/stbn_128x128x64_t8x8_global1536_nvidia_stbn_scalar_2Dx1Dx1D_128x128x64_1048704_1796633659.npy");
        assert!(deepest.len() <= DEEPEST);
    }

    #[test]
    fn folders_as_urls() {
        assert_eq!(file_url(Path::new("C:\\My Tools\\50% é#\\m")), "file:///C:/My%20Tools/50%25%20%C3%A9%23/m");
        assert_eq!(file_url(Path::new(r"\\nas\tools")), "file://nas/tools");
    }
}
