//! Decisions made before anything runs: where the output goes and at what
//! size the trainer sees the images.

use std::path::{Path, PathBuf};

/// The engine's own run name; its folder becomes `<output>/train`.
pub const RUN_NAME: &str = "run";

/// `<dataset>_out_perfgs` beside the dataset, the way vdvlt writes `_out_dvlt`.
pub fn default_output(input: &Path) -> PathBuf {
    let name = input.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "scene".into());
    input.with_file_name(format!("{name}_out_perfgs"))
}

/// The long side, in pixels, a run trains at when it can. On the benchmark
/// scene the held-out score was level from 1016 px to 4067 px (within the
/// 0.25 dB two seeds differ by) while memory went from 5 to 19 GiB, so this
/// is the top of what was shown to pay, not a point where quality peaked.
pub const LONG_SIDE: u64 = 2048;

/// The smallest long side the benchmark found level with the largest. A run
/// short of memory gives up image size down to here before anything else.
pub const LONG_SIDE_FLOOR: u64 = 960;

/// The smallest splat budget a run short of memory is cut to. The benchmark
/// scene scored the same with 1,000,000 as with 2,600,000.
pub const BUDGET_FLOOR: u64 = 1_000_000;

/// The share of the memory still free that a run may plan to take. The rest
/// is for the estimate being an estimate, and for the programs already open.
pub const HEADROOM: f64 = 0.85;

/// The image divisor and splat budget a run gets.
#[derive(Debug, PartialEq)]
pub struct Fit {
    pub divisor: u32,
    pub budget: u64,
    /// What it would have been with memory to spare, when that differs.
    pub wanted: Option<(u32, u64)>,
}

/// The divisor that brings `long_side` to LONG_SIDE or under: 1, 2, 4 or 8.
pub fn first_divisor(long_side: u64) -> u32 {
    [1, 2, 4].into_iter().find(|d| long_side / u64::from(*d) <= LONG_SIDE).unwrap_or(8)
}

/// Chooses what the command line left open so that the run fits in `free`
/// GiB of memory. `asked` is the divisor and the budget the command line
/// fixed, `preset_budget` the preset's own, and `need` the estimate in GiB
/// for a divisor and a budget.
///
/// The order things are given up in is the order the benchmark found them
/// free: image size down to LONG_SIDE_FLOOR, then the splat budget down to
/// BUDGET_FLOOR, and only then image size below what was measured.
pub fn fit(long_side: u64, asked: (Option<u32>, Option<u64>), preset_budget: u64, free: Option<f64>, need: impl Fn(u32, u64) -> f64) -> Fit {
    let wanted = (asked.0.unwrap_or_else(|| first_divisor(long_side)), asked.1.unwrap_or(preset_budget));
    let (mut divisor, mut budget) = wanted;
    if let Some(free) = free {
        let short = |d: u32, b: u64| need(d, b) > free * HEADROOM;
        while asked.0.is_none() && divisor < 8 && long_side / u64::from(divisor * 2) >= LONG_SIDE_FLOOR && short(divisor, budget) {
            divisor *= 2;
        }
        while asked.1.is_none() && budget > BUDGET_FLOOR && short(divisor, budget) {
            budget = budget.saturating_sub(400_000).max(BUDGET_FLOOR);
        }
        while asked.0.is_none() && divisor < 8 && short(divisor, budget) {
            divisor *= 2;
        }
    }
    Fit { divisor, budget, wanted: (wanted != (divisor, budget)).then_some(wanted) }
}

/// The splat budget a preset trains to.
pub fn budget(preset: &str) -> u64 {
    match preset {
        "ultrafast" => 1_850_000,
        "balanced" => 2_600_000,
        _ => 4_000_000,
    }
}

/// Training steps for each view trained on. A preset's fixed 3000 steps are
/// 62 a view on the 48-view benchmark scene and 7 a view on a 405-view one,
/// which they left 2 dB short of what four times the steps reached.
pub const STEPS_A_VIEW: u64 = 30;

/// The most steps a run is stretched to; past it, pass --iters.
pub const STEPS_CAP: u64 = 30_000;

/// The steps to ask the trainer for when its preset's own are too few for
/// this many views. None leaves the preset alone, as does quality+, which
/// stops by itself once it has converged.
pub fn steps(preset: &str, trained_views: usize) -> Option<u64> {
    let own = match preset {
        "quality+" => return None,
        "quality" => 3500,
        _ => 3000,
    };
    let wanted = (trained_views as u64 * STEPS_A_VIEW).min(STEPS_CAP);
    (wanted > own).then_some(wanted)
}

/// How hard a dataset's depth maps pull on the splats when --depth-weight is
/// not given, where the dataset has them and the trainer has the loss. On a
/// walk along a wall 3.3 % of the splats floated without the maps, 2.4 % at
/// 0.5 and 2.2 % at 2, for 0.06 and 0.15 dB of held-out score; around a book
/// 0.51 % without and 0.23 % at 0.5, the score 0.1 dB up. 0.5 is the weight
/// that cost nothing measurable on either.
pub const DEPTH_WEIGHT: f64 = 0.5;

/// How many viewing distances across a camera path's radius may be before
/// the trainer's position step is cut. The trainer moves a splat's centre by
/// a share of that radius each step, which fits cameras circling an object:
/// three such sets measured 1.4 to 1.7 here. A walk along a wall measured 5.2,
/// and there 16 % of the splats ended in space the cameras had seen through.
/// With the step at a third it was 3.8 %, at a tenth 1.9 %, and the held-out
/// score did not move. The circling sets scored the same at a third.
pub const STEP_PATH_RATIO: f64 = 1.5;

/// The smallest the step is cut to: the smallest that was measured.
pub const STEP_SCALE_FLOOR: f64 = 0.1;

/// What the trainer's position step is multiplied by, for cameras that range
/// over `extent` (the trainer's own figure) and stand `distance` from what
/// they see: the step a path of STEP_PATH_RATIO distances would have had.
/// Never above 1, since nothing was measured that says a small step is a loss.
pub fn step_scale(extent: f64, distance: f64) -> f64 {
    if !(extent > 0.0 && distance > 0.0) {
        return 1.0;
    }
    (STEP_PATH_RATIO * distance / extent).clamp(STEP_SCALE_FLOOR, 1.0)
}

/// The share of a preset's splat budget a dense seed is thinned to. Held-out
/// PSNR was level from 81,000 to 2,600,000 seed points on a 463-view set and
/// from 25,000 to 404,000 on a 55-view one; what a larger seed costs is time
/// and memory, and the trainer prunes most of it away.
pub const SEED_SHARE: f64 = 0.5;

/// How many points of a seed cloud holding `available` are used, for a
/// preset with this `budget`.
pub fn seed_points(available: u64, budget: u64) -> u64 {
    available.min((budget as f64 * SEED_SHARE) as u64)
}

/// The trainer sizes its splat-tile sort from the splat budget alone, which
/// fits the 1-2 megapixel benchmark images it was tuned on. Larger images
/// overflow it and the renders lose splats without a word. Measured: the peak
/// is 6 to 9 pairs a pixel from 0.75 to 5.3 megapixels on 55 views, and 12 on
/// 463 views seeded with 1.3 million points.
pub const SORT_PAIRS_PER_PIXEL: u64 = 16;

/// The sort capacity to ask for, when the trainer's own would not hold the image.
pub fn sort_pairs(train: (u64, u64), budget: u64) -> Option<u64> {
    let own = (budget * 6).max(16_776_960);
    let need = train.0 * train.1 * SORT_PAIRS_PER_PIXEL;
    (need > own).then_some(need)
}

/// The size the trainer renders at, by the engine's own rounding (floor).
pub fn train_size(size: (u64, u64), divisor: u32) -> (u64, u64) {
    (size.0 / u64::from(divisor), size.1 / u64::from(divisor))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_sits_beside_the_dataset() {
        assert_eq!(default_output(Path::new("a/scene_out_dvlt")), Path::new("a/scene_out_dvlt_out_perfgs"));
    }

    #[test]
    fn divisor_is_one_the_engine_takes() {
        for (long, divisor) in [(640, 1), (2048, 1), (4032, 2), (6048, 4), (8192, 4), (20_000, 8)] {
            assert_eq!(first_divisor(long), divisor, "{long}");
        }
        assert_eq!(train_size((4032, 3024), 2), (2016, 1512));
    }

    /// A stand-in estimate: a GiB for each megapixel of long side squared, and one for each million splats.
    fn need(long: u64) -> impl Fn(u32, u64) -> f64 {
        move |d, b| ((long / u64::from(d)).pow(2) as f64 + b as f64) / 1e6
    }

    #[test]
    fn a_run_with_memory_to_spare_gets_what_the_benchmark_chose() {
        assert_eq!(fit(4000, (None, None), 2_600_000, Some(100.0), need(4000)), Fit { divisor: 2, budget: 2_600_000, wanted: None });
        // Nothing to go by: the same.
        assert_eq!(fit(4000, (None, None), 2_600_000, None, need(4000)).divisor, 2);
    }

    #[test]
    fn a_run_short_of_memory_gives_up_size_then_budget_then_size_again() {
        // 4000 px: 1/2 needs 4 + 2.6, 1/4 needs 1 + 2.6.
        let at = |free: f64| fit(4000, (None, None), 2_600_000, Some(free / HEADROOM), need(4000));
        assert_eq!(at(4.0), Fit { divisor: 4, budget: 2_600_000, wanted: Some((2, 2_600_000)) });
        // 1/8 would be under the floor, so the budget goes first.
        assert_eq!(at(2.5), Fit { divisor: 4, budget: 1_400_000, wanted: Some((2, 2_600_000)) });
        assert_eq!(at(1.5), Fit { divisor: 8, budget: 1_000_000, wanted: Some((2, 2_600_000)) });
        // Nothing fits: the smallest there is, and the caller warns.
        assert_eq!(at(0.1), Fit { divisor: 8, budget: 1_000_000, wanted: Some((2, 2_600_000)) });
    }

    #[test]
    fn what_the_command_line_fixed_is_left_alone() {
        assert_eq!(fit(4000, (Some(1), None), 2_600_000, Some(1.0), need(4000)), Fit { divisor: 1, budget: 1_000_000, wanted: Some((1, 2_600_000)) });
        assert_eq!(fit(4000, (None, Some(3_000_000)), 2_600_000, Some(1.0), need(4000)).budget, 3_000_000);
        assert_eq!(fit(4000, (Some(1), Some(3_000_000)), 2_600_000, Some(1.0), need(4000)).wanted, None);
    }

    #[test]
    fn many_views_get_more_steps_and_few_keep_the_presets() {
        assert_eq!(steps("balanced", 48), None);
        assert_eq!(steps("balanced", 405), Some(405 * STEPS_A_VIEW));
        assert_eq!(steps("balanced", 5000), Some(STEPS_CAP));
        assert_eq!(steps("quality+", 405), None);
    }

    #[test]
    fn a_long_path_gets_a_smaller_step_and_a_circling_one_is_left_alone() {
        // The measured sets: path radius and viewing distance.
        assert_eq!(step_scale(1.325, 0.967), 1.0, "55 views around a book");
        assert_eq!(step_scale(1.104, 0.755), 1.0, "463 views around an object");
        assert!((step_scale(1.134, 0.219) - 0.29).abs() < 0.005, "307 views along a wall");
        assert_eq!(step_scale(100.0, 1.0), STEP_SCALE_FLOOR);
        // Nothing to go by: the trainer's own.
        assert_eq!(step_scale(0.0, 1.0), 1.0);
        assert_eq!(step_scale(1.0, f64::NAN), 1.0);
    }

    #[test]
    fn a_large_cloud_is_thinned_and_a_small_one_is_not() {
        assert_eq!(seed_points(24_000, 2_600_000), 24_000);
        assert_eq!(seed_points(5_467_356, 2_600_000), 1_300_000);
    }

    #[test]
    fn the_sort_is_sized_from_the_image_once_it_outgrows_the_budget() {
        assert_eq!(sort_pairs((1008, 756), 2_600_000), None);
        assert_eq!(sort_pairs((2016, 1512), 2_600_000), Some(2016 * 1512 * 16));
        assert_eq!(sort_pairs((2016, 1512), 9_000_000), None);
    }
}
