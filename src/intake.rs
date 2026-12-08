//! Finding the dataset inside whatever folder was given, and saying what is
//! wrong with it before a trainer is started on it.

use crate::colmap::{self, Camera, Model};
use crate::lens::{self, Lens};
use crate::ply::{self, Cloud};
use crate::probe;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Component, Path, PathBuf};

/// Where a model may sit under the folder given, first match wins: a COLMAP
/// or Spirula scene, a dvlt output folder, an undistorter's output, a bare
/// model folder.
const MODEL_DIRS: [&str; 6] = ["sparse/0", "colmap/sparse/0", "sparse", "colmap/sparse", "colmap", ""];

const IMAGE_EXTS: [&str; 8] = ["jpg", "jpeg", "png", "tif", "tiff", "bmp", "webp", "exr"];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Dvlt,
    Spirula,
    Colmap,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Dvlt => "dvlt",
            Kind::Spirula => "spirula",
            Kind::Colmap => "colmap",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Kind::Dvlt => "dvlt output",
            Kind::Spirula => "Spirula Studio dataset",
            Kind::Colmap => "COLMAP scene",
        }
    }
}

pub struct Scene {
    pub input: PathBuf,
    pub kind: Kind,
    pub model_dir: PathBuf,
    pub image_dir: PathBuf,
    pub model: Model,
    /// The file behind each entry of model.images, where there is one.
    pub files: Vec<Option<PathBuf>>,
    pub cameras_used: usize,
    /// Camera model name and how many cameras in use have it.
    pub models: Vec<(&'static str, usize)>,
    /// The most common camera size among the views.
    pub size: (u64, u64),
    /// The lens furthest from a pinhole among the cameras in use.
    pub lens: Lens,
    /// A dense cloud the dataset carries beside its model (Spirula Studio's dense/roma.ply).
    pub dense: Option<Cloud>,
    /// The folder of per-view depth maps the dataset carries (Spirula Studio's depths/),
    /// and how many of the views have one.
    pub depths: Option<(PathBuf, usize)>,
    pub notes: Vec<String>,
    pub warnings: Vec<String>,
    pub errors: Vec<String>,
}

/// The scene folder a model folder belongs to: above sparse/<n> or sparse/.
fn scene_root(model_dir: &Path) -> &Path {
    let named = |p: &Path, s: &str| p.file_name().is_some_and(|n| n == s);
    let numbered = model_dir.file_name().is_some_and(|n| n.to_string_lossy().bytes().all(|b| b.is_ascii_digit()));
    match model_dir.parent() {
        Some(p) if numbered && named(p, "sparse") => p.parent().unwrap_or(p),
        Some(p) if named(model_dir, "sparse") => p,
        _ => model_dir,
    }
}

fn kind_of(root: &Path, model_dir: &Path) -> Kind {
    let dvlt = root.file_name().is_some_and(|n| n == "colmap") && root.parent().is_some_and(|p| p.join("poses.json").is_file());
    let spirula = root.join(".spirula-dataset.json").is_file()
        || root.join("matches.bin").is_file()
        || root.join("features").is_dir()
        || model_dir.join("gauge.txt").is_file();
    if dvlt {
        Kind::Dvlt
    } else if spirula {
        Kind::Spirula
    } else {
        Kind::Colmap
    }
}

/// A name from a model file must stay inside the image folder.
fn stays_inside(name: &str) -> bool {
    Path::new(name).components().all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
}

fn count_images(dir: &Path, depth: u32) -> usize {
    let Ok(entries) = std::fs::read_dir(dir) else { return 0 };
    entries
        .flatten()
        .map(|e| {
            let p = e.path();
            if p.is_dir() {
                if depth > 0 { count_images(&p, depth - 1) } else { 0 }
            } else {
                let ext = p.extension().map(|x| x.to_string_lossy().to_ascii_lowercase());
                usize::from(ext.is_some_and(|x| IMAGE_EXTS.contains(&x.as_str())))
            }
        })
        .sum()
}

fn first_few(names: &[&str]) -> String {
    let mut s = names.iter().take(3).copied().collect::<Vec<_>>().join(", ");
    if names.len() > 3 {
        s.push_str(", ...");
    }
    s
}

pub fn inspect(input: &Path, images: Option<&Path>) -> Result<Scene, String> {
    let model_dir = MODEL_DIRS
        .iter()
        // Joined a part at a time, so the path carries this system's separators.
        .map(|d| d.split('/').filter(|part| !part.is_empty()).fold(input.to_path_buf(), |p, part| p.join(part)))
        .find(|d| colmap::format_of(d).is_some())
        .ok_or_else(|| {
            format!(
                "no COLMAP model under {}: looked for cameras and images (.bin or .txt) in sparse/0, \
                 colmap/sparse/0, sparse, colmap/sparse, colmap and the folder itself",
                input.display()
            )
        })?;
    let model = colmap::read(&model_dir)?;
    let root = scene_root(&model_dir).to_path_buf();
    let image_dir = match images {
        Some(p) if p.is_dir() => std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf()),
        Some(p) => return Err(format!("--images was set to {}, which is not a folder", p.display())),
        None => [root.join("images"), model_dir.join("images")]
            .into_iter()
            .find(|p| p.is_dir())
            .ok_or_else(|| format!("the model is at {} but there is no images folder at {}: pass --images <dir>", model_dir.display(), root.join("images").display()))?,
    };

    let mut s = Scene {
        input: input.to_path_buf(),
        kind: kind_of(&root, &model_dir),
        model_dir,
        image_dir,
        model,
        files: Vec::new(),
        cameras_used: 0,
        models: Vec::new(),
        size: (0, 0),
        lens: Lens::Pinhole,
        dense: None,
        depths: None,
        notes: Vec::new(),
        warnings: Vec::new(),
        errors: Vec::new(),
    };
    check(&mut s, &root);
    Ok(s)
}

fn check(s: &mut Scene, root: &Path) {
    let m = &s.model;
    if m.images.is_empty() || m.cameras.is_empty() {
        s.errors.push(format!(
            "the model holds {} cameras and {} images: the reconstruction is empty",
            m.cameras.len(),
            m.images.len()
        ));
        return;
    }
    let cams: HashMap<u32, &Camera> = m.cameras.iter().map(|c| (c.id, c)).collect();

    // Poses and the cameras they name.
    let orphans: Vec<&str> = m.images.iter().filter(|i| !cams.contains_key(&i.camera_id)).map(|i| i.name.as_str()).collect();
    if !orphans.is_empty() {
        s.errors.push(format!("{} images name a camera the model does not have ({})", orphans.len(), first_few(&orphans)));
    }
    let broken: Vec<&str> = m
        .images
        .iter()
        .filter(|i| !i.q.iter().chain(&i.t).all(|v| v.is_finite()) || i.q.iter().map(|v| v * v).sum::<f64>() < 1e-12)
        .map(|i| i.name.as_str())
        .collect();
    if !broken.is_empty() {
        s.errors.push(format!("{} images have a pose that is not a number or a zero rotation ({})", broken.len(), first_few(&broken)));
    }
    let escaping: Vec<&str> = m.images.iter().filter(|i| !stays_inside(&i.name)).map(|i| i.name.as_str()).collect();
    if !escaping.is_empty() {
        s.errors.push(format!("{} image names point outside the image folder ({})", escaping.len(), first_few(&escaping)));
    }
    let mut seen = HashSet::new();
    let twice: Vec<&str> = m.images.iter().filter(|i| !seen.insert(i.name.as_str())).map(|i| i.name.as_str()).collect();
    if !twice.is_empty() {
        s.errors.push(format!("{} image names appear more than once ({})", twice.len(), first_few(&twice)));
    }

    // The cameras the views use: models, sizes, lens.
    let mut models: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut sizes: HashMap<(u64, u64), usize> = HashMap::new();
    let mut used = HashSet::new();
    for c in m.images.iter().filter_map(|i| cams.get(&i.camera_id)) {
        *sizes.entry((c.width, c.height)).or_default() += 1;
        if used.insert(c.id) {
            *models.entry(colmap::model_name(c.model)).or_default() += 1;
            s.lens = s.lens.worst(lens::assess(c));
        }
    }
    s.cameras_used = used.len();
    s.models = models.into_iter().collect();
    // Ties go to the larger size, so the answer does not depend on map order.
    s.size = sizes.iter().max_by_key(|(size, n)| (**n, size.0 * size.1)).map(|(size, _)| *size).unwrap_or((0, 0));
    if sizes.len() > 1 {
        s.notes.push(format!("the cameras come in {} sizes; the trainer renders at the most common, {}x{}", sizes.len(), s.size.0, s.size.1));
    }
    if s.lens == Lens::Spherical {
        s.errors.push("an EQUIRECTANGULAR camera cannot be trained as pinhole views here; Spirula Studio trains it as it is".into());
    }

    // The image files: present, and the shape their camera says.
    let (mut missing, mut turned, mut misshapen, mut scaled, mut unread) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0usize);
    for im in &m.images {
        let file = if stays_inside(&im.name) {
            [s.image_dir.join(&im.name), root.join(&im.name)].into_iter().find(|p| p.is_file())
        } else {
            None
        };
        match (&file, cams.get(&im.camera_id)) {
            (None, _) => missing.push(im.name.as_str()),
            (Some(f), Some(c)) => match probe::image_size(f) {
                None => unread += 1,
                Some(size) if size == (c.width, c.height) => {}
                Some((w, h)) if (w, h) == (c.height, c.width) => turned.push(im.name.as_str()),
                Some((w, h)) => {
                    let ratio = (w * c.height) as f64 / (h * c.width).max(1) as f64;
                    let list = if (ratio - 1.0).abs() > 0.01 { &mut misshapen } else { &mut scaled };
                    list.push((im.name.as_str(), (w, h), (c.width, c.height)));
                }
            },
            _ => {}
        }
        s.files.push(file);
    }
    if !missing.is_empty() {
        s.errors.push(format!(
            "{} of {} images in the model are not in {} ({})",
            missing.len(),
            m.images.len(),
            s.image_dir.display(),
            first_few(&missing)
        ));
    }
    if !turned.is_empty() {
        s.errors.push(format!(
            "{} images are turned a quarter relative to their camera ({}): they were rotated after the reconstruction",
            turned.len(),
            first_few(&turned)
        ));
    }
    if let Some((name, (w, h), (cw, ch))) = misshapen.first() {
        s.errors.push(format!(
            "{} images do not have their camera's shape (first: {name} is {w}x{h}, its camera {cw}x{ch}): these are not the images the model was built from",
            misshapen.len()
        ));
    }
    if let Some((name, (w, h), (cw, ch))) = scaled.first() {
        s.notes.push(format!(
            "{} images are their camera's shape at another size (first: {name} is {w}x{h}, its camera {cw}x{ch}); the trainer resamples them",
            scaled.len()
        ));
    }
    if unread > 0 {
        s.notes.push(format!("the size of {unread} images was not checked (not JPEG or PNG)"));
    }

    let on_disk = count_images(&s.image_dir, 3);
    if on_disk > m.images.len() {
        let extra = on_disk - m.images.len();
        let (noun, verb) = if extra == 1 { ("image", "is") } else { ("images", "are") };
        s.notes.push(format!("{extra} {noun} in the folder {verb} not in the model (not registered) and left out"));
    }
    if root.join("masks").is_dir() {
        s.notes.push("masks/ is not read: this trainer only knows an image's own alpha channel".into());
    }
    if let Some(dense) = dense_cloud(&root.join("dense")) {
        match ply::open(&dense) {
            Ok(c) if c.count > 0 => s.dense = Some(c),
            Ok(_) => s.notes.push(format!("dense/{} holds no points and is not used", dense.file_name().unwrap_or_default().to_string_lossy())),
            Err(e) => s.warnings.push(format!("the dense cloud is not used: {e}")),
        }
    }
    let depths = root.join("depths");
    if depths.is_dir() {
        let maps = s.model.images.iter().filter(|im| depth_map(&depths, &im.name).is_file()).count();
        if maps > 0 {
            s.depths = Some((depths, maps));
        }
    }
    match (s.model.points, &s.dense) {
        (_, Some(_)) => {}
        (None, None) => s.warnings.push("the model has no points3D file: the splats start without a seed cloud".into()),
        (Some(0), None) => s.warnings.push("points3D is empty: the splats start without a seed cloud".into()),
        (Some(_), None) => {}
    }
}

/// Where a view's depth map is: its image's file name with a .png extension,
/// which is how Spirula Studio writes them and how the trainer looks them up.
pub fn depth_map(dir: &Path, image_name: &str) -> PathBuf {
    dir.join(Path::new(image_name).with_extension("png").file_name().unwrap_or_default())
}

/// The dense cloud Spirula Studio left in a dataset's `dense/`, in the model's
/// own frame. Older versions keep the current one as `roma.ply`. Newer ones
/// write each as `<date>_<time>_<preset>.ply` with a `.json` of the same name
/// that says whether it finished; of those, the latest by name.
fn dense_cloud(dir: &Path) -> Option<PathBuf> {
    let current = dir.join("roma.ply");
    if current.is_file() {
        return Some(current);
    }
    let finished = |ply: &Path| {
        std::fs::read_to_string(ply.with_extension("json")).is_ok_and(|t| t.split_whitespace().collect::<String>().contains("\"complete\":true"))
    };
    std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("ply")) && p.is_file() && finished(p))
        .max_by(|a, b| a.file_name().cmp(&b.file_name()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_depth_map_is_named_after_its_image() {
        let d = Path::new("depths");
        assert_eq!(depth_map(d, "IMG_0001.JPG"), d.join("IMG_0001.png"));
        assert_eq!(depth_map(d, "left/frame.0001.jpeg"), d.join("frame.0001.png"));
    }

    #[test]
    fn the_dense_cloud_is_the_current_one_or_the_latest_that_finished() {
        let d = std::env::temp_dir().join(format!("vperf-gs-dense-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        assert_eq!(dense_cloud(&d), None);
        let put = |name: &str, text: &str| std::fs::write(d.join(name), text).unwrap();
        put("2026-12-08_032650_custom.ply", "");
        put("2026-12-08_032650_custom.json", "{\n    \"version\": 3,\n    \"complete\": true\n}");
        put("2026-12-08_050000_custom.ply", "");
        put("2026-12-08_050000_custom.json", "{\"complete\": false}");
        put("2026-12-09_notes.ply", "");
        assert_eq!(dense_cloud(&d), Some(d.join("2026-12-08_032650_custom.ply")), "not the unfinished one, nor the one with no record");
        put("2026-12-08_060000_high.ply", "");
        put("2026-12-08_060000_high.json", "{\"complete\":true}");
        assert_eq!(dense_cloud(&d), Some(d.join("2026-12-08_060000_high.ply")));
        put("roma.ply", "");
        assert_eq!(dense_cloud(&d), Some(d.join("roma.ply")));
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn roots() {
        let r = |p: &str| scene_root(Path::new(p)).to_string_lossy().replace('\\', "/");
        assert_eq!(r("a/scene/sparse/0"), "a/scene");
        assert_eq!(r("a/out/colmap/sparse/0"), "a/out/colmap");
        assert_eq!(r("a/undistorted/sparse"), "a/undistorted");
        assert_eq!(r("a/scans/7"), "a/scans/7");
        assert_eq!(r("a/model"), "a/model");
    }

    #[test]
    fn names_stay_inside() {
        assert!(stays_inside("cam0/frame 1.jpg"));
        assert!(!stays_inside("../secret.jpg"));
        assert!(!stays_inside("/etc/x.jpg"));
        assert!(!stays_inside("C:\\x.jpg") || cfg!(not(windows)));
    }
}
