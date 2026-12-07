//! The staged scene: the one layout and model form the trainer reads without
//! surprises. `<stage>/images/` holds hard links to the registered images and
//! `<stage>/sparse/0/` a binary model whose cameras are all PINHOLE.

use crate::colmap::{self, Camera, Format};
use crate::intake::Scene;
use crate::lens;
use crate::ply::Cloud;
use std::collections::HashSet;
use std::path::Path;

fn mkdir(p: &Path) -> Result<(), String> {
    std::fs::create_dir_all(p).map_err(|e| format!("cannot create {}: {e}", p.display()))
}

fn copy(from: &Path, to: &Path) -> Result<(), String> {
    std::fs::copy(from, to).map(drop).map_err(|e| format!("cannot copy {} to {}: {e}", from.display(), to.display()))
}

/// Links every registered image into `<stage>/images/`, copying where a link
/// cannot be made (another volume, a file system without them). Returns how
/// many were linked and how many copied.
pub fn link_images(scene: &Scene, stage: &Path) -> Result<(usize, usize), String> {
    let root = stage.join("images");
    let (mut linked, mut copied) = (0, 0);
    for (im, file) in scene.model.images.iter().zip(&scene.files) {
        let Some(src) = file else { continue };
        let dst = root.join(&im.name);
        mkdir(dst.parent().unwrap_or(&root))?;
        if std::fs::hard_link(src, &dst).is_ok() {
            linked += 1;
        } else {
            copy(src, &dst)?;
            copied += 1;
        }
    }
    Ok((linked, copied))
}

/// Writes `<stage>/sparse/0/` from the scene's model. Binary is the form
/// chosen because it leaves nothing to a text parser's reading of blank lines.
/// `flat` is each camera with the pinhole its images were remapped to, when
/// they were; the model's 2D points are moved the same way. `seed` is a cloud
/// to start from in place of the model's own points, and how many of its
/// points to take; it returns how many were written.
pub fn write_model(scene: &Scene, stage: &Path, flat: Option<&[(Camera, Camera)]>, seed: Option<(&Cloud, u64)>) -> Result<Option<u64>, String> {
    let dir = stage.join("sparse").join("0");
    mkdir(&dir)?;
    let m = &scene.model;
    let used: HashSet<u32> = m.images.iter().map(|i| i.camera_id).collect();
    // Where a 2D point of a camera's image is in the remapped image.
    let moved = |camera: u32, x: f64, y: f64| match flat.and_then(|f| f.iter().find(|(source, _)| source.id == camera)) {
        Some((source, pinhole)) => lens::flatten_point(source, pinhole, x, y),
        None => (x, y),
    };
    let cameras = match flat {
        Some(flat) => flat.iter().map(|(_, pinhole)| pinhole.clone()).collect(),
        None => m
            .cameras
            .iter()
            .filter(|c| used.contains(&c.id))
            .map(|c| {
                lens::as_pinhole(c)
                    .ok_or_else(|| format!("camera {} is {} with real distortion and was not undistorted", c.id, colmap::model_name(c.model)))
            })
            .collect::<Result<Vec<_>, _>>()?,
    };
    colmap::write_cameras_bin(&dir.join("cameras.bin"), &cameras)?;

    let points = dir.join("points3D.bin");
    // The trainer reads the 2D points in images.bin only to find landmarks two
    // views share, never to look a 3D point up, so another cloud can stand in
    // for points3D without touching them.
    let images = dir.join("images.bin");
    match (m.format, flat.is_some()) {
        (Format::Binary, false) => copy(&scene.model_dir.join("images.bin"), &images)?,
        (Format::Binary, true) => colmap::rewrite_images_bin(&scene.model_dir.join("images.bin"), &images, moved)?,
        (Format::Text, false) => colmap::write_images_bin(&images, &m.images)?,
        (Format::Text, true) => {
            let mut flattened = m.images.clone();
            for im in &mut flattened {
                for p in &mut im.points2d {
                    (p.0, p.1) = moved(im.camera_id, p.0, p.1);
                }
            }
            colmap::write_images_bin(&images, &flattened)?;
        }
    }
    match (seed, m.points, m.format) {
        (Some(_), ..) => {}
        (None, None, _) => colmap::write_empty_points_bin(&points)?,
        (None, Some(_), Format::Binary) => copy(&scene.model_dir.join("points3D.bin"), &points)?,
        (None, Some(_), Format::Text) => colmap::points_txt_to_bin(&scene.model_dir.join("points3D.txt"), &points).map(drop)?,
    }
    match seed {
        Some((cloud, keep)) => cloud.write_points_bin(&points, keep).map(Some),
        None => Ok(None),
    }
}
