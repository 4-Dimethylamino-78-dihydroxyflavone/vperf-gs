//! Undistorting without COLMAP: the pinhole each camera becomes is worked out
//! here, and the pixels are remapped by a short script in the trainer's own
//! Python, which already has OpenCV. It decodes each JPEG at the reduced size
//! the training needs and remaps on every core, where COLMAP's undistorter
//! decodes and resamples every image at full size.

use crate::colmap::Camera;
use crate::intake::Scene;
use crate::json::string;
use crate::lens;
use crate::plan;
use std::collections::HashSet;
use std::path::Path;

/// The remapper, written beside the run so its command in run.txt can be repeated.
pub const SCRIPT: &str = include_str!("undistort.py");

/// Each camera in use with the pinhole it is remapped to at 1/`divisor` size,
/// or None when one of them has a lens this cannot flatten (a fisheye, a model
/// OpenCV does not share): those go to COLMAP.
pub fn plan(scene: &Scene, divisor: u32) -> Option<Vec<(Camera, Camera)>> {
    let used: HashSet<u32> = scene.model.images.iter().map(|i| i.camera_id).collect();
    scene
        .model
        .cameras
        .iter()
        .filter(|c| used.contains(&c.id))
        .map(|c| Some((c.clone(), lens::flattened(c, plan::train_size((c.width, c.height), divisor))?)))
        .collect()
}

fn numbers(v: &[f64]) -> String {
    format!("[{}]", v.iter().map(|x| format!("{x:?}")).collect::<Vec<_>>().join(", "))
}

/// The job the script reads: where the images are and go, each camera's lens
/// in OpenCV's terms and its pinhole, and each view's camera. `depths` is the
/// folder of depth maps to take through the same lenses, and where they go.
pub fn write_job(scene: &Scene, cameras: &[(Camera, Camera)], out_images: &Path, depths: Option<(&Path, &Path)>, job: &Path) -> Result<(), String> {
    let mut o = String::from("{\n");
    o.push_str(&format!("  \"images\": {},\n", string(&scene.image_dir.to_string_lossy())));
    o.push_str(&format!("  \"out\": {},\n", string(&out_images.to_string_lossy())));
    if let Some((from, to)) = depths {
        o.push_str(&format!("  \"depths\": {},\n", string(&from.to_string_lossy())));
        o.push_str(&format!("  \"depths_out\": {},\n", string(&to.to_string_lossy())));
    }
    o.push_str("  \"cameras\": [\n");
    let rows: Vec<String> = cameras
        .iter()
        .map(|(source, flat)| {
            let k = lens::as_pinhole_parameters(source).expect("plan() kept only perspective cameras");
            let dist = lens::opencv_coefficients(source).expect("plan() kept only models OpenCV shares");
            format!(
                "    {{\"id\": {}, \"width\": {}, \"height\": {}, \"k\": {}, \"dist\": {}, \"size\": [{}, {}], \"new_k\": {}}}",
                source.id,
                source.width,
                source.height,
                numbers(&k),
                numbers(&dist),
                flat.width,
                flat.height,
                numbers(&flat.params)
            )
        })
        .collect();
    o.push_str(&rows.join(",\n"));
    o.push_str("\n  ],\n  \"views\": [\n");
    let views: Vec<String> = scene
        .model
        .images
        .iter()
        .zip(&scene.files)
        .filter(|(_, file)| file.is_some())
        .map(|(im, _)| format!("    {{\"name\": {}, \"camera\": {}}}", string(&im.name), im.camera_id))
        .collect();
    o.push_str(&views.join(",\n"));
    o.push_str("\n  ]\n}\n");
    std::fs::write(job, o).map_err(|e| format!("cannot write {}: {e}", job.display()))
}
