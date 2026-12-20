//! vperf-gs: a COLMAP dataset in, a trained Gaussian splat out.
//!
//! stdout carries the answer (the splat's path); everything else goes to
//! stderr with a `[vperf-gs]` prefix. Exit 0 on success, 1 on any failure.

macro_rules! say {
    ($($a:tt)*) => { eprintln!("[vperf-gs] {}", format_args!($($a)*)) };
}

mod args;
mod colmap;
mod engine;
mod fetch;
mod intake;
mod json;
mod lens;
mod mem;
mod patch;
mod plan;
mod ply;
mod probe;
mod reach;
mod run;
mod setup;
mod sha256;
mod stage;
mod undistort;
mod win;

use intake::Scene;
use lens::Lens;
use std::ffi::OsString;
use std::io::{BufRead, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

/// Starts the trainer with its position step scaled (plan::step_scale).
const TRAIN_SCRIPT: &str = include_str!("train.py");

fn main() -> ExitCode {
    // Started by a drop or a double-click: the window closes when we exit,
    // so wait for a key unless --yes says nobody is watching.
    let mut wait = win::owns_console();
    let code = match real_main(&mut wait) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            if !e.is_empty() {
                say!("error: {e}");
            }
            ExitCode::FAILURE
        }
    };
    if wait {
        eprint!("[vperf-gs] press Enter to close ");
        let _ = std::io::stderr().flush();
        let _ = std::io::stdin().lock().read_line(&mut String::new());
    }
    code
}

fn os(s: impl Into<OsString>) -> OsString {
    s.into()
}

fn commas(n: u64) -> String {
    let d = n.to_string();
    let mut o = String::new();
    for (i, c) in d.chars().enumerate() {
        if i > 0 && (d.len() - i) % 3 == 0 {
            o.push(',');
        }
        o.push(c);
    }
    o
}

fn plural(n: usize, word: &str) -> String {
    format!("{n} {word}{}", if n == 1 { "" } else { "s" })
}

/// A path as the reader thinks of it: relative to the dataset when inside it.
fn within(p: &Path, base: &Path) -> String {
    match p.strip_prefix(base) {
        Ok(r) if r.as_os_str().is_empty() => ".".into(),
        Ok(r) => r.display().to_string(),
        Err(_) => p.display().to_string(),
    }
}

fn report(s: &Scene) {
    let views = s.model.images.len();
    say!("dataset  {}  ({})", s.input.display(), s.kind.label());
    let models = match s.models.as_slice() {
        [(name, _)] => name.to_string(),
        many => many.iter().map(|(n, c)| format!("{c} {n}")).collect::<Vec<_>>().join(", "),
    };
    let points = s.model.points.map(|n| format!("{} points", commas(n))).unwrap_or_else(|| "no points".into());
    say!(
        "model    {}, {}: {}, {} ({models}), {points}",
        within(&s.model_dir, &s.input),
        s.model.format.name(),
        plural(views, "view"),
        plural(s.cameras_used, "camera")
    );
    // An empty model has no images or lens to describe.
    if views > 0 {
        say!(
            "images   {}: {} of {views} found, {}x{}",
            within(&s.image_dir, &s.input),
            s.files.iter().flatten().count(),
            s.size.0,
            s.size.1
        );
    }
    match s.lens {
        _ if views == 0 => {}
        Lens::Pinhole => say!("lens     pinhole: used as it is"),
        Lens::Negligible(px) => say!("lens     distortion of at most {px:.2} px: read as a pinhole"),
        Lens::Distorted(Some(px)) => say!("lens     distortion of up to {px:.0} px: the images are undistorted first"),
        Lens::Distorted(None) => say!("lens     distorted: the images are undistorted first"),
        Lens::Fisheye => say!("lens     fisheye: undistorted first, which costs the outer field of view"),
        Lens::Spherical => say!("lens     spherical"),
    }
    for n in &s.notes {
        say!("note     {n}");
    }
    for w in &s.warnings {
        say!("warning  {w}");
    }
    for e in &s.errors {
        say!("problem  {e}");
    }
}

fn write_json(target: &str, text: &str) -> Result<(), String> {
    if target == "-" {
        print!("{text}");
        Ok(())
    } else {
        std::fs::write(target, text).map_err(|e| format!("cannot write {target}: {e}"))
    }
}

/// The vertex count a PLY's header declares.
fn splat_count(ply: &Path) -> Option<u64> {
    let mut head = vec![0u8; 4096];
    let n = std::fs::File::open(ply).ok()?.read(&mut head).ok()?;
    String::from_utf8_lossy(&head[..n]).lines().find_map(|l| l.strip_prefix("element vertex ")?.trim().parse().ok())
}

fn real_main(wait: &mut bool) -> Result<(), String> {
    let cli = args::parse(std::env::args().skip(1))?;
    if cli.yes {
        *wait = false;
    }
    if cli.help {
        print!("{}", args::USAGE);
        return Ok(());
    }
    if cli.version {
        println!("vperf-gs {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if cli.no_fetch {
        fetch::turn_off();
    }
    if cli.fetch {
        if !setup::SUPPORTED {
            return Err("--fetch brings programs for 64-bit Windows; the README says how to set the trainer up elsewhere".into());
        }
        if cli.plan {
            setup::list_all();
            return Ok(());
        }
        let home = setup::bring_all()?;
        if cli.preset.as_deref() == Some("ultrafast") {
            setup::bring_noise(&home)?;
        }
        say!("all of it is in {}", home.display());
        if fetch::runtime_homes().first() != Some(&home) {
            say!("note     that is not beside vperf-gs: to take it along, copy it there as a folder named runtime");
        }
        return Ok(());
    }
    let Some(input) = &cli.input else {
        eprint!("{}", args::USAGE);
        return Err(String::new());
    };
    let input = std::path::absolute(input).map_err(|e| format!("cannot resolve {input}: {e}"))?;
    if !input.is_dir() {
        return Err(format!("{} is not a folder", input.display()));
    }

    // What we were given.
    let scene = intake::inspect(&input, cli.images.as_deref().map(Path::new))?;
    report(&scene);
    let preset = cli.preset.as_deref().unwrap_or("balanced");
    let views = scene.model.images.len();
    // The cloud the splats start from: the dataset's dense one when it has
    // one, since a sparse model leaves the trainer to invent most of the scene.
    let named;
    let cloud = match cli.points.as_deref() {
        None => scene.dense.as_ref(),
        Some("sparse") => None,
        Some("dense") => Some(scene.dense.as_ref().ok_or("--points dense: this dataset has no dense cloud (a dense/ folder written by Spirula Studio)")?),
        Some(file) => {
            named = ply::open(Path::new(file))?;
            Some(&named)
        }
    };
    let seeds = cloud.map(|c| cli.seed_points.unwrap_or_else(|| plan::seed_points(c.count, plan::budget(preset))).min(c.count));
    // A dense seed gets a budget of its own count: the trainer can then add
    // splats only into the room its own pruning frees, and what it keeps sits
    // on surfaces. Room to grow is where the stray ones came from.
    let locked = seeds.filter(|_| cli.max_splats.is_none());

    // What the command line left open is set to what the benchmarks found
    // best, and from there to what fits in the memory that is free.
    let room = mem::available();
    let free = room.map(|f| mem::gib(f.total()));
    let estimate = |divisor: u32, budget: u64| {
        let size = plan::train_size(scene.size, divisor);
        mem::estimate_gib(budget, preset, size, views, plan::sort_pairs(size, budget))
    };
    let fit = plan::fit(scene.size.0.max(scene.size.1), (cli.downsample, cli.max_splats), locked.unwrap_or(plan::budget(preset)), free, &estimate);
    let (divisor, budget) = (fit.divisor, fit.budget);
    let train = plan::train_size(scene.size, divisor);

    let seed = cloud.zip(seeds).map(|(c, n)| (c, n.min(budget)));
    match seed {
        Some((c, keep)) if keep < c.count => {
            say!("seed     {}: {} points, {} of them used, spread evenly", within(&c.path, &input), commas(c.count), commas(keep))
        }
        Some((c, _)) => say!("seed     {}: {} points", within(&c.path, &input), commas(c.count)),
        None if scene.dense.is_some() => say!("seed     the model's own points; the dense cloud is left out"),
        None => {}
    }
    if locked.is_some() {
        say!("budget   {} splats, the seed's own count: the trainer can add splats only where it has pruned, which keeps stray ones down", commas(budget));
    }
    if seed.is_some_and(|(c, _)| !c.has_colour()) {
        say!("note     the seed cloud has no colours: the splats start grey");
    }

    let problems = scene.errors.len();
    if cli.check {
        if let Some(t) = &cli.json {
            write_json(t, &json::report(&scene, divisor, train, budget, seed, None))?;
        }
        return match problems {
            0 => Ok(()),
            n => Err(format!("the dataset has {}", plural(n, "problem"))),
        };
    }
    if problems > 0 {
        return Err(format!("the dataset has {}; nothing was run", plural(problems, "problem")));
    }

    // The trainer reports this one as a VRAM shortfall, which it is not.
    if let (Some(seeds), None) = (scene.model.points.filter(|n| *n > budget), seed) {
        return Err(format!(
            "the splat budget of {} is below the {} points the model starts from; nothing was run{}",
            commas(budget),
            commas(seeds),
            if cli.max_splats.is_some() { "" } else { " (the budget was cut to fit the memory that is free: pass --max-splats)" }
        ));
    }

    // Where it goes and what runs.
    let out = match &cli.out {
        Some(o) => std::path::absolute(o).map_err(|e| format!("cannot resolve {o}: {e}"))?,
        None => plan::default_output(&input),
    };
    let stage = out.join("stage");
    let run_dir = out.join("outputs").join("train").join(plan::RUN_NAME);
    let splat = out.join("splat.ply");
    if splat.exists() {
        return Err(format!("{} already holds a trained splat; pass another -o, or delete it first", out.display()));
    }
    // What a run of ours that did not finish leaves behind. run.txt is how we
    // know the folder is one we made; anything else we do not touch.
    let ours = std::fs::read_to_string(out.join("run.txt")).is_ok_and(|t| t.starts_with("vperf-gs "));
    let leftovers: Vec<PathBuf> = [stage.clone(), out.join("outputs")].into_iter().filter(|p| p.exists()).collect();
    if !leftovers.is_empty() && !ours {
        return Err(format!("{} already holds {}; pass another -o, or delete it first", out.display(), within(&leftovers[0], &out)));
    }
    let undistort = scene.lens.needs_undistort();
    // Our own remap where the lens is one OpenCV shares with COLMAP; COLMAP's undistorter otherwise.
    let own = match (undistort, cli.undistort.as_deref()) {
        (false, _) | (true, Some("colmap")) => None,
        (true, asked) => match (undistort::plan(&scene, divisor), asked) {
            (None, Some(_)) => return Err("--undistort opencv: this lens model is not one OpenCV shares; use --undistort colmap".into()),
            (cameras, _) => cameras,
        },
    };
    let with_colmap = undistort && own.is_none();
    let exe = std::env::current_exe().map_err(|e| format!("cannot find my own path: {e}"))?;
    let mut eng = engine::locate(&cli, exe.parent().unwrap_or(Path::new(".")))?;
    let (fetch_trainer, fetch_colmap) = (eng.wants_setup(), setup::SUPPORTED && with_colmap && eng.colmap.is_none());

    say!("output   {}", out.display());
    let size = if with_colmap {
        format!("about {}x{} after undistortion", train.0, train.1)
    } else {
        format!("{}x{}", train.0, train.1)
    };
    let held = match cli.holdout {
        0 => "every view trains".to_string(),
        n => format!("1 view in {n} held out for PSNR"),
    };
    // A preset's steps are set for a few dozen views; more views get more.
    let trained = views - if cli.holdout > 0 { views.div_ceil(cli.holdout as usize) } else { 0 };
    let iters = cli.iters.or_else(|| plan::steps(preset, trained));
    let steps = match (cli.iters, iters) {
        (None, Some(n)) => format!("{} steps for {trained} views, ", commas(n)),
        _ => String::new(),
    };
    say!("train    preset {preset}, 1/{divisor} size ({size}), up to {} splats, {steps}{held}", commas(budget));
    if let Some(why) = &eng.passed_over {
        say!("note     {why}: left alone");
    }
    // Copied there: the set-up itself goes no deeper than Windows allows.
    if let Some(dir) = eng.packages.as_deref().and_then(Path::parent).filter(|d| !d.parent().is_none_or(setup::fits)) {
        say!("warning  {} is too long a path for Windows: the trainer may fail to load its libraries; move vperf-gs and its runtime folder to a shorter one", dir.display());
    }
    match (&eng.home, &eng.import) {
        _ if fetch_trainer => say!("engine   none that works here yet"),
        (Some(h), Some(Ok(v))) => say!("engine   {}  (slangpy {v})", h.display()),
        (None, Some(Ok(v))) => say!("engine   installed in python  (slangpy {v})"),
        (Some(h), _) => say!("engine   {}  (does not import)", h.display()),
        (None, _) => say!("engine   not found"),
    }
    match &eng.python {
        _ if fetch_trainer => {}
        Some(p) => say!("python   {}", p.display()),
        None => say!("python   not found"),
    }
    if with_colmap {
        match &eng.colmap {
            Some(p) => say!("colmap   {}", p.display()),
            None => say!("colmap   not found"),
        }
    }
    // An estimate, so it warns and does not refuse.
    let need = estimate(divisor, budget);
    if let (Some((d, b)), Some(free)) = (fit.wanted, free) {
        let mut cut = Vec::new();
        if d != divisor {
            cut.push(format!("1/{divisor} size in place of 1/{d}"));
        }
        if b != budget {
            cut.push(format!("{} splats in place of {}", commas(budget), commas(b)));
        }
        say!("fit      {} to fit: {free:.1} GiB are free to commit and the first choice needs about {:.1}", cut.join(" and "), estimate(d, b));
    }
    let short = match free {
        Some(free) => {
            let how = match room.filter(|f| f.growth > 0) {
                Some(f) => format!(" ({:.1} now, and the page file can grow by {:.1})", mem::gib(f.now), mem::gib(f.growth)),
                None => String::new(),
            };
            say!("memory   {free:.1} GiB free to commit{how}, the trainer needs about {need:.1}");
            if free < need {
                say!("warning  that is likely not enough: close other programs, or lower --max-splats, or raise -r");
            }
            free < need
        }
        None => false,
    };
    let mut missing = engine::missing(&eng, with_colmap);
    let set_up = (fetch_trainer || fetch_colmap).then(|| setup::plan_line(fetch_trainer, fetch_colmap));
    if let Some(Err(why)) = &set_up {
        missing.push(why.clone());
    }
    // The trainer downloads this one itself, and knows nothing of --no-fetch.
    let no_noise = engine::uses_noise(preset, &cli.extra) && !engine::has_noise(eng.home.as_deref().filter(|_| !fetch_trainer), &out);
    if no_noise && !fetch::allowed() {
        missing.push(setup::no_noise());
    }
    for m in &missing {
        say!("missing  {m}");
    }
    if !missing.is_empty() {
        return Err(format!("{} missing; nothing was run", plural(missing.len(), "thing")));
    }
    if let Some(Ok(what)) = &set_up {
        say!("fetch    {what}");
    }
    if no_noise {
        say!("fetch    NVIDIA's blue-noise table, which this preset uses: 28 MB, downloaded by the trainer when it starts; for non-commercial use only");
    }
    // The dataset's depth maps: used when a weight says so and nothing stands in the way.
    let depth_weight = cli.depth_weight.unwrap_or(plan::DEPTH_WEIGHT);
    let no_depth = if scene.depths.is_none() {
        Some("the dataset has no depths/ folder with a map for any of its views")
    } else if with_colmap {
        Some("COLMAP's undistorter does not take depth maps through the lens (--undistort opencv does, for the lenses it knows)")
    } else if !fetch_trainer && !eng.home.as_deref().is_some_and(engine::has_depth_loss) {
        Some("this trainer has no depth loss; perf-gs-depth.patch, which comes with vperf-gs, adds it (see the README)")
    } else {
        None
    };
    let depth: Option<(f64, PathBuf, usize)> = match (depth_weight > 0.0, no_depth, &scene.depths) {
        (true, None, Some((dir, maps))) => {
            say!("depth    weight {depth_weight}: {maps} of {views} views have a depth map");
            Some((depth_weight, dir.clone(), *maps))
        }
        (true, Some(why), _) if cli.depth_weight.is_some() => return Err(format!("--depth-weight: {why}; nothing was run")),
        (true, Some(why), Some(_)) => {
            say!("note     the depth maps are not used: {why}");
            None
        }
        (false, _, Some((_, maps))) => {
            say!("depth    {maps} depth maps in the dataset, not used: --depth-weight 0");
            None
        }
        _ => None,
    };
    // Our own remap takes the maps through the lens with the images; without one they are read where they are.
    let depth_dir = depth.as_ref().map(|(_, dir, _)| if own.is_some() { stage.join("depths") } else { dir.clone() });
    if cli.plan {
        return Ok(());
    }
    if !cli.yes && std::io::stdin().is_terminal() && std::io::stderr().is_terminal() {
        eprint!("[vperf-gs] press Enter to train, Ctrl+C to stop ");
        let _ = std::io::stderr().flush();
        let _ = std::io::stdin().lock().read_line(&mut String::new());
    }

    // What is not here yet, before anything of the run is written.
    if fetch_trainer || fetch_colmap {
        let home = setup::home()?;
        if fetch_trainer {
            setup::bring_trainer(&home)?;
        }
        if fetch_colmap {
            setup::bring_colmap(&home)?;
        }
        eng = engine::locate(&cli, exe.parent().unwrap_or(Path::new(".")))?;
        if let Some(m) = engine::missing(&eng, with_colmap).first() {
            return Err(format!("{m}; nothing was run"));
        }
    }

    // Run.
    let t0 = Instant::now();
    for p in &leftovers {
        say!("note     clearing {} left by a run that did not finish", within(p, &out));
        std::fs::remove_dir_all(p).map_err(|e| format!("cannot clear {}: {e}", p.display()))?;
    }
    std::fs::create_dir_all(&out).map_err(|e| format!("cannot create {}: {e}", out.display()))?;
    let mut runner = run::Runner::new(&out, &format!("dataset {}\noutput  {}", input.display(), out.display()))?;
    let python = eng.python.as_deref().expect("checked by missing()");
    // What was decided here, since a repeat on another day may decide otherwise.
    runner.note(&format!(
        "\n[plan]\npreset {preset}, 1/{divisor} size ({}x{}), up to {budget} splats{}\n{}",
        train.0,
        train.1,
        seed.map(|(c, n)| format!(", {n} seed points from {}", c.path.display())).unwrap_or_default(),
        match free {
            Some(free) => format!("{free:.1} GiB free to commit, about {need:.1} needed"),
            None => format!("about {need:.1} GiB needed"),
        }
    ));

    // Undistorting writes the images at the training size, so the trainer
    // then reads them as they are.
    let seeded = |n: Option<u64>| n.map(|n| format!("; seeded with {} points", commas(n))).unwrap_or_default();
    let (engine_divisor, rendered) = if let Some(cameras) = &own {
        // The script and its job stay beside the run, so the command in run.txt can be repeated.
        let (script, job) = (out.join("undistort.py"), out.join("undistort.json"));
        std::fs::write(&script, undistort::SCRIPT).map_err(|e| format!("cannot write {}: {e}", script.display()))?;
        let maps = depth.as_ref().zip(depth_dir.as_deref()).map(|((_, from, _), to)| (from.as_path(), to));
        undistort::write_job(&scene, cameras, &stage.join("images"), maps, &job)?;
        runner.stage("undistorting the images", python, &[os(&script), os(&job)], &out, &eng.python_env())?;
        let with = seeded(stage::write_model(&scene, &stage, Some(cameras), seed)?);
        // Read back what was staged: every image is there and is the size its camera says.
        let flat = intake::inspect(&stage, None)?;
        if let Some(e) = flat.errors.first() {
            return Err(format!("the undistorted scene in {} is not usable: {e}", stage.display()));
        }
        say!("staged   {} undistorted at {}x{}{with}", plural(flat.model.images.len(), "view"), flat.size.0, flat.size.1);
        runner.note(&format!("\n[stage]\n{} undistorted to PINHOLE at {}x{}{with}", plural(flat.model.images.len(), "view"), flat.size.0, flat.size.1));
        (1, flat.size)
    } else if undistort {
        let colmap = eng.colmap.as_deref().expect("checked by missing()");
        let mut a = vec![
            os("image_undistorter"),
            os("--image_path"),
            os(&scene.image_dir),
            os("--input_path"),
            os(&scene.model_dir),
            os("--output_path"),
            os(&stage),
            os("--output_type"),
            os("COLMAP"),
        ];
        if divisor > 1 {
            a.extend([os("--max_image_size"), os(train.0.max(train.1).to_string())]);
        }
        runner.stage("undistorting the images with COLMAP", colmap, &a, &out, &[])?;
        let flat = intake::inspect(&stage, None)?;
        if let Some(e) = flat.errors.first() {
            return Err(format!("the undistorted scene in {} is not usable: {e}", stage.display()));
        }
        // Undistorting leaves the world frame alone, so the seed cloud still fits.
        let with = seeded(stage::write_model(&flat, &stage, None, seed)?);
        say!("staged   {} undistorted at {}x{}{with}", plural(flat.model.images.len(), "view"), flat.size.0, flat.size.1);
        runner.note(&format!("\n[stage]\n{} undistorted to PINHOLE at {}x{}{with}", plural(flat.model.images.len(), "view"), flat.size.0, flat.size.1));
        (1, flat.size)
    } else {
        let (linked, copied) = stage::link_images(&scene, &stage)?;
        let with = seeded(stage::write_model(&scene, &stage, None, seed)?);
        let how = match copied {
            0 => format!("{} linked", plural(linked, "image")),
            _ => format!("{} linked, {copied} copied", plural(linked, "image")),
        };
        say!("staged   {how}; model rewritten as binary PINHOLE{with}");
        runner.note(&format!("\n[stage]\n{how}; model rewritten as binary PINHOLE in {}{with}", stage.display()));
        (divisor, train)
    };

    // How far the trainer moves a splat in a step, which it sets from the
    // camera path alone. Read from what was staged: the cameras as they will
    // be trained and the points the splats start from.
    let step = match cli.step_scale {
        Some(x) => {
            say!("step     x{x}, as asked");
            runner.note(&format!("
[step]
position step x{x}, as asked"));
            x
        }
        None => match reach::measure(&stage.join("sparse").join("0"))? {
            Some(r) => {
                let (x, across) = (plan::step_scale(r.extent, r.distance), r.extent / r.distance);
                if x < 1.0 {
                    say!("step     x{x:.2}: the camera path is {across:.1} viewing distances across, and the trainer sizes its steps for {}", plan::STEP_PATH_RATIO);
                } else {
                    say!("step     the trainer's own: the camera path is {across:.1} viewing distances across");
                }
                runner.note(&format!("
[step]
position step x{x:.2}: camera path radius {:.3}, viewing distance {:.3}", r.extent, r.distance));
                x
            }
            None => 1.0,
        },
    };
    // The trainer has no flag for it, so it is started through a script that
    // sets it. Like the remapper, the script stays beside the run.
    let mut a = if step == 1.0 {
        vec![os("-m"), os("trainer.frontend.app")]
    } else {
        let script = out.join("train.py");
        std::fs::write(&script, TRAIN_SCRIPT).map_err(|e| format!("cannot write {}: {e}", script.display()))?;
        vec![os(&script), os(format!("{step:.3}"))]
    };
    a.extend([
        os("--scene"),
        os(&stage),
        os("--no-viewer"),
        os("--save-ply"),
        os("--run-name"),
        os(plan::RUN_NAME),
        os("--preset"),
        os(preset),
        os("--downsample"),
        os(engine_divisor.to_string()),
    ]);
    match cli.holdout {
        // The trainer's own default keeps every 8th view out; a receptor trains on what it is given.
        0 => a.extend([os("--eval"), os("0")]),
        n => a.extend([os("--eval"), os("1"), os("--eval-holdout-stride"), os(n.to_string()), os("--final-test-psnr")]),
    }
    // The budget goes to the trainer only when it is not the preset's own.
    let max_splats = (budget != plan::budget(preset)).then_some(budget);
    for (flag, v) in [("--iters", iters), ("--max-splats", max_splats)] {
        if let Some(v) = v {
            a.extend([os(flag), os(v.to_string())]);
        }
    }
    if let Some(b) = &cli.backend {
        a.extend([os("--backend"), os(b)]);
    }
    if let (Some((weight, _, maps)), Some(dir)) = (&depth, &depth_dir) {
        a.extend([os("--depth-weight"), os(weight.to_string()), os("--depth-dir"), os(dir)]);
        runner.note(&format!("
[depth]
weight {weight}, {maps} depth maps, read from {}", dir.display()));
    }
    // The trainer's own sort is sized for small images; past it, renders lose splats silently.
    let sort_given = cli.extra.iter().any(|x| x == "--max-sort-pairs" || x.starts_with("--max-sort-pairs="));
    if let (false, Some(pairs)) = (sort_given, plan::sort_pairs(rendered, budget)) {
        a.extend([os("--max-sort-pairs"), os(pairs.to_string())]);
    }
    a.extend(cli.extra.iter().map(os));
    // The trainer writes outputs/train/<run> under its working directory.
    runner.stage("training", python, &a, &out, &eng.python_env()).map_err(|e| {
        // The trainer names neither cause itself: it aborts on a Vulkan
        // assertion, or OpenCV fails to allocate one image.
        let free = mem::available().map(|f| mem::gib(f.total()));
        match free {
            Some(f) if short || f < need => format!(
                "{e}; the system had {f:.1} GiB left to commit against about {need:.1} needed, which is the usual cause \
                 (see {}). Close other programs, or lower --max-splats, or raise -r",
                run_dir.join("errors.log").display()
            ),
            _ => format!("{e}; see {}", run_dir.join("errors.log").display()),
        }
    })?;

    // Collect: the splat to <output>/splat.ply, the trainer's own files to <output>/train.
    let ply = run_dir.join("output.ply");
    if !ply.is_file() {
        return Err(format!("the trainer finished but left no output.ply; see {}", run_dir.join("errors.log").display()));
    }
    let mv = |from: &Path, to: &Path| std::fs::rename(from, to).map_err(|e| format!("cannot move {} to {}: {e}", from.display(), to.display()));
    mv(&ply, &splat)?;
    let kept: PathBuf = out.join("train");
    mv(&run_dir, &kept)?;
    for d in [out.join("outputs").join("train"), out.join("outputs")] {
        let _ = std::fs::remove_dir(d); // only when empty
    }
    if !cli.keep_stage {
        // Hard links and files this run made; the dataset's own images are untouched.
        let _ = std::fs::remove_dir_all(&stage);
    }

    // The trainer mentions this once, deep in its log; it means the splat was
    // trained on renders with splats missing.
    let logged = std::fs::read_to_string(kept.join("log.jsonl")).unwrap_or_default();
    let figure = |key: &str| logged.split(key).nth(1).and_then(|t| t.split([',', '}']).next()).and_then(|t| t.trim().parse::<u64>().ok());
    if let (Some(dropped), Some(peak)) = (figure("\"sort_overflows\":").filter(|n| *n > 0), figure("\"peak_sort_pairs\":")) {
        say!(
            "warning  {} training steps drew fewer splats than there were: the sort needed {} pairs. Run again with -- --max-sort-pairs {}",
            commas(dropped),
            commas(peak),
            peak + peak / 4
        );
    }

    let secs = t0.elapsed().as_secs_f32();
    let splats = splat_count(&splat);
    let mb = std::fs::metadata(&splat).map(|m| m.len() as f64 / 1e6).unwrap_or(0.0);
    let psnr = (cli.holdout > 0).then(|| std::fs::read_to_string(kept.join("test_psnr.json")).ok()).flatten();
    if cli.holdout > 0 {
        match &psnr {
            Some(text) => {
                // One number is lifted out for the log; the file has the rest.
                let db = text.split("\"psnr_srgb\":").nth(1).and_then(|t| t.split([',', '}']).next()).and_then(|t| t.trim().parse::<f64>().ok());
                match db {
                    Some(db) => say!("holdout  {db:.2} dB PSNR on the held-out views ({})", kept.join("test_psnr.json").display()),
                    None => say!("holdout  results in {}", kept.join("test_psnr.json").display()),
                }
            }
            None => say!("warning  --holdout was set but the trainer wrote no test_psnr.json"),
        }
    }
    match splats {
        Some(n) => say!("done in {secs:.1} s: {} splats, {mb:.1} MB", commas(n)),
        None => say!("done in {secs:.1} s: {mb:.1} MB"),
    }
    runner.note(&format!("\ndone in {secs:.1} s: {}", splat.display()));
    if let Some(t) = cli.json.as_deref().filter(|t| *t != "-") {
        let outcome = json::Outcome { splat: &splat, splats, seconds: secs, psnr };
        write_json(t, &json::report(&scene, divisor, train, budget, seed, Some(&outcome)))?;
    }
    println!("{}", splat.display());
    Ok(())
}
