//! Command line, parsed by hand like the other bricks: `<dataset> [output]`,
//! flags anywhere, `--flag value` or `--flag=value`.

pub const PRESETS: [&str; 4] = ["ultrafast", "balanced", "quality", "quality+"];
pub const BACKENDS: [&str; 2] = ["vulkan", "d3d12"];

pub const USAGE: &str = "\
vperf-gs - a COLMAP dataset in, a trained Gaussian splat out

USAGE
  vperf-gs <dataset> [output]
  <dataset> is a dvlt output folder, a Spirula Studio dataset, or any COLMAP scene.
  Drop one on the executable to train it with the defaults.

OPTIONS
  -o, --out <dir>         output folder (default: beside the dataset, <dataset>_out_perfgs)
  -p, --preset <name>     ultrafast, balanced, quality or quality+ (default balanced)
  -r, --downsample <n>    train at 1/n of the image size: 1, 2, 4, 8 or auto (default auto:
                          a long side of 2048 px or under, smaller when memory is short)
      --iters <N>         training steps, instead of the preset's
      --max-splats <N>    splat budget (default: the seed's own count when the splats start
                          from a dense cloud, else the preset's; less when memory is short)
      --points <which>    the cloud the splats start from: dense, sparse, or a PLY file
                          (default: the dataset's dense cloud when it has one)
      --seed-points <N>   how many points of that cloud to start from, spread evenly
                          (default: half the preset's splat budget at most)
      --holdout <N>       keep every Nth view out of training and report PSNR on those
                          (default 0: every view trains)
      --undistort <how>   opencv or colmap, for a lens with distortion (default: opencv,
                          run in the trainer's Python; colmap where the lens needs it)
      --step-scale <x>    multiply the trainer's position step by x; 1 leaves it alone
                          (default: cut when the camera path is long next to the
                          distance to what the cameras see)
      --depth-weight <w>  how hard the dataset's depth maps (depths/, one a view) pull on
                          the splats, 0 for not at all (default 0.5, where the dataset
                          has maps and the trainer has the depth loss)
      --images <dir>      the image folder, when it is not beside the model
      --backend <name>    vulkan or d3d12 (default vulkan)
      --check             inspect the dataset, report, run nothing (needs no trainer)
      --json <path>       write the dataset report, and the result, as JSON (- for stdout)
      --keep-stage        keep <output>/stage instead of deleting it after a good run
  -y, --yes               do not ask before running, do not wait at the end
      --plan              show what would run and exit
      --engine <dir>      perf-gs source checkout        (env VPERFGS_ENGINE)
      --python <path>     python the trainer runs in     (env VPERFGS_PYTHON)
      --colmap <path>     colmap, to undistort lenses    (env VPERFGS_COLMAP)
      --fetch             make runtime/ beside vperf-gs complete now, and exit: the trainer,
                          a Python for it and COLMAP, even where this machine has them
                          elsewhere; copy both to take them to one with no network.
                          With -p ultrafast its noise table too; with --plan only list
                          the files and where each is published.
                          Without --fetch a run downloads what it needs and does not find
      --no-fetch          never download anything, use what is there (env V_NO_FETCH=1)
  -h, --help              this text
  -V, --version           version
  --                      everything after this goes to the trainer as it is

OUTPUT
  stdout  the path of the trained splat (<output>/splat.ply), one line, on success
  stderr  everything else, prefixed [vperf-gs]
  exit    0 on success, 1 on any failure (with --check: 1 when the dataset has a problem)
";

#[derive(Default, Debug, PartialEq)]
pub struct Cli {
    pub input: Option<String>,
    pub out: Option<String>,
    pub preset: Option<String>,
    /// None is auto.
    pub downsample: Option<u32>,
    pub iters: Option<u64>,
    pub max_splats: Option<u64>,
    /// None is the dataset's dense cloud when it has one, else its sparse points.
    pub points: Option<String>,
    /// None is plan::seed_points' share of the budget.
    pub seed_points: Option<u64>,
    pub holdout: u32,
    /// None is our own remap where the lens allows it.
    pub undistort: Option<String>,
    /// None is plan::step_scale's reading of the staged scene.
    pub step_scale: Option<f64>,
    /// None is plan::DEPTH_WEIGHT.
    pub depth_weight: Option<f64>,
    pub images: Option<String>,
    pub backend: Option<String>,
    pub check: bool,
    pub json: Option<String>,
    pub keep_stage: bool,
    pub yes: bool,
    pub plan: bool,
    pub engine: Option<String>,
    pub python: Option<String>,
    pub colmap: Option<String>,
    pub fetch: bool,
    pub no_fetch: bool,
    pub help: bool,
    pub version: bool,
    pub extra: Vec<String>,
}

fn one_of(flag: &str, v: String, choices: &[&str]) -> Result<String, String> {
    if choices.contains(&v.as_str()) {
        Ok(v)
    } else {
        Err(format!("{flag} must be one of {}, got: {v}", choices.join(", ")))
    }
}

fn whole<T: std::str::FromStr>(flag: &str, v: &str) -> Result<T, String> {
    v.parse().map_err(|_| format!("{flag} must be a whole number, got: {v}"))
}

pub fn parse(args: impl IntoIterator<Item = String>) -> Result<Cli, String> {
    let mut c = Cli::default();
    let mut it = args.into_iter();
    let mut positional = Vec::new();
    while let Some(arg) = it.next() {
        if arg == "--" {
            c.extra.extend(it.by_ref());
            break;
        }
        // --flag=value carries its value with it.
        let (flag, mut inline) = match arg.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f.to_string(), Some(v.to_string())),
            _ => (arg.clone(), None),
        };
        let mut value = |c_it: &mut dyn Iterator<Item = String>| {
            inline.take().or_else(|| c_it.next()).ok_or_else(|| format!("{flag} needs a value"))
        };
        match flag.as_str() {
            "-o" | "--out" => c.out = Some(value(&mut it)?),
            "-p" | "--preset" => c.preset = Some(one_of("--preset", value(&mut it)?, &PRESETS)?),
            "-r" | "--downsample" => {
                let v = value(&mut it)?;
                c.downsample = match v.as_str() {
                    "auto" => None,
                    "1" | "2" | "4" | "8" => Some(whole("--downsample", &v)?),
                    _ => return Err(format!("--downsample must be 1, 2, 4, 8 or auto, got: {v}")),
                };
            }
            "--iters" => c.iters = Some(whole("--iters", &value(&mut it)?)?),
            "--max-splats" => c.max_splats = Some(whole("--max-splats", &value(&mut it)?)?),
            "--holdout" => {
                c.holdout = whole("--holdout", &value(&mut it)?)?;
                if c.holdout == 1 {
                    return Err("--holdout 1 would keep every view out of training; use 0 for none, or 2 and up".into());
                }
            }
            "--points" => c.points = Some(value(&mut it)?),
            "--seed-points" => c.seed_points = Some(whole("--seed-points", &value(&mut it)?)?),
            "--undistort" => c.undistort = Some(one_of("--undistort", value(&mut it)?, &["opencv", "colmap"])?),
            "--step-scale" => {
                let v = value(&mut it)?;
                c.step_scale = Some(v.parse().ok().filter(|x: &f64| x.is_finite() && *x > 0.0).ok_or_else(|| format!("--step-scale must be a number above 0, got: {v}"))?);
            }
            "--depth-weight" => {
                let v = value(&mut it)?;
                c.depth_weight = Some(v.parse().ok().filter(|x: &f64| x.is_finite() && *x >= 0.0).ok_or_else(|| format!("--depth-weight must be a number, 0 or above, got: {v}"))?);
            }
            "--images" => c.images = Some(value(&mut it)?),
            "--backend" => c.backend = Some(one_of("--backend", value(&mut it)?, &BACKENDS)?),
            "--json" => c.json = Some(value(&mut it)?),
            "--engine" => c.engine = Some(value(&mut it)?),
            "--python" => c.python = Some(value(&mut it)?),
            "--colmap" => c.colmap = Some(value(&mut it)?),
            "--check" => c.check = true,
            "--keep-stage" => c.keep_stage = true,
            "-y" | "--yes" => c.yes = true,
            "--plan" => c.plan = true,
            "--fetch" => c.fetch = true,
            "--no-fetch" => c.no_fetch = true,
            "-h" | "--help" | "/?" => c.help = true,
            "-V" | "--version" => c.version = true,
            f if f.starts_with('-') && f.len() > 1 => return Err(format!("unknown option: {f}  (vperf-gs --help lists them)")),
            _ => positional.push(arg),
        }
    }
    let mut p = positional.into_iter();
    c.input = p.next();
    if let Some(second) = p.next() {
        if c.out.is_some() {
            return Err(format!("the output folder was given twice: -o and {second}"));
        }
        c.out = Some(second);
    }
    if let Some(third) = p.next() {
        return Err(format!("one dataset at a time: do not know what to do with {third}"));
    }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> Result<Cli, String> {
        parse(s.split_whitespace().map(String::from))
    }

    #[test]
    fn positionals_and_flags_in_any_order() {
        let c = p("-p quality scene --downsample=2 out -y").unwrap();
        assert_eq!((c.input.as_deref(), c.out.as_deref()), (Some("scene"), Some("out")));
        assert_eq!((c.preset.as_deref(), c.downsample, c.yes), (Some("quality"), Some(2), true));
    }

    #[test]
    fn auto_is_the_default_downsample() {
        assert_eq!(p("scene").unwrap().downsample, None);
        assert_eq!(p("scene -r auto").unwrap().downsample, None);
        assert!(p("scene -r 3").is_err());
    }

    #[test]
    fn everything_after_two_dashes_is_the_trainers() {
        let c = p("scene -- --seed 7 -y").unwrap();
        assert_eq!(c.extra, ["--seed", "7", "-y"]);
        assert!(!c.yes);
    }

    #[test]
    fn mistakes_are_named() {
        assert!(p("scene -p fast").unwrap_err().contains("ultrafast"));
        assert!(p("scene --iters").unwrap_err().contains("needs a value"));
        assert!(p("scene --frobnicate").unwrap_err().contains("unknown option"));
        assert!(p("a b c").unwrap_err().contains("one dataset"));
        assert!(p("a b -o c").unwrap_err().contains("twice"));
        assert!(p("a --holdout 1").is_err());
        assert!(p("a --step-scale 0").unwrap_err().contains("above 0"));
        assert_eq!(p("a --step-scale=0.25").unwrap().step_scale, Some(0.25));
        assert!(p("a --depth-weight -1").unwrap_err().contains("0 or above"));
        assert_eq!(p("a --depth-weight 0.05").unwrap().depth_weight, Some(0.05));
        assert_eq!(p("a").unwrap().depth_weight, None);
    }
}
