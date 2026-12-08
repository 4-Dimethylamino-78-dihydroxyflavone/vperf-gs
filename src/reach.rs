//! How far a scene's cameras range, next to how far they stand from what
//! they see. The trainer sizes its position step from the first alone;
//! `plan::step_scale` corrects it with the second. Both are read from the
//! staged model, whose cameras are all pinholes and whose points are the ones
//! the splats start from.

use crate::colmap::{self, Camera, Image};
use std::path::Path;

/// Views and points the viewing distance is taken over. It is a median of
/// medians, which settles long before either runs out.
const VIEWS: usize = 64;
const POINTS: u64 = 20_000;

/// A view that sees fewer points than this says nothing about its distance.
const SEEN: usize = 20;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reach {
    /// The trainer's own scene extent: 1.1 times the farthest any camera is
    /// from the cameras' centroid.
    pub extent: f64,
    /// The median, over the views, of the median depth of the points each sees.
    pub distance: f64,
}

/// World-to-camera rotation of a COLMAP quaternion (qw, qx, qy, qz), by rows.
fn rotation(q: [f64; 4]) -> [[f64; 3]; 3] {
    let n = q.iter().map(|v| v * v).sum::<f64>().sqrt().max(f64::MIN_POSITIVE);
    let [w, x, y, z] = q.map(|v| v / n);
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

/// Where the camera is: the point the pose sends to its origin.
fn centre(im: &Image) -> [f64; 3] {
    let r = rotation(im.q);
    [0, 1, 2].map(|c| -(r[0][c] * im.t[0] + r[1][c] * im.t[1] + r[2][c] * im.t[2]))
}

fn extent(images: &[Image]) -> f64 {
    let centres: Vec<[f64; 3]> = images.iter().map(centre).collect();
    let mean = [0, 1, 2].map(|a| centres.iter().map(|c| c[a]).sum::<f64>() / centres.len().max(1) as f64);
    let far = centres.iter().map(|c| (0..3).map(|a| (c[a] - mean[a]).powi(2)).sum::<f64>().sqrt()).fold(0.0, f64::max);
    1.1 * far
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied()
}

/// fx, fy, cx, cy of a pinhole camera; None for a lens with distortion.
fn pinhole(c: &Camera) -> Option<[f64; 4]> {
    match (c.model, c.params.as_slice()) {
        (0, [f, cx, cy]) => Some([*f, *f, *cx, *cy]),
        (colmap::PINHOLE, [fx, fy, cx, cy]) => Some([*fx, *fy, *cx, *cy]),
        _ => None,
    }
}

fn distance(cameras: &[Camera], images: &[Image], points: &[[f64; 3]]) -> Option<f64> {
    let mut medians = Vec::new();
    for im in images.iter().step_by((images.len() / VIEWS).max(1)) {
        let Some(cam) = cameras.iter().find(|c| c.id == im.camera_id) else { continue };
        let Some([fx, fy, cx, cy]) = pinhole(cam) else { continue };
        let r = rotation(im.q);
        let depths: Vec<f64> = points
            .iter()
            .filter_map(|p| {
                let [x, y, z] = [0, 1, 2].map(|a| r[a][0] * p[0] + r[a][1] * p[1] + r[a][2] * p[2] + im.t[a]);
                let (u, v) = (fx * x / z + cx, fy * y / z + cy);
                (z > 0.0 && u >= 0.0 && u < cam.width as f64 && v >= 0.0 && v < cam.height as f64).then_some(z)
            })
            .collect();
        if depths.len() >= SEEN {
            medians.extend(median(depths));
        }
    }
    median(medians)
}

/// Both lengths of the binary model in `dir`. None when it has too little to
/// measure them by: one camera, no points, or no view that sees enough of them.
pub fn measure(dir: &Path) -> Result<Option<Reach>, String> {
    let model = colmap::read(dir)?;
    let points = colmap::sample_points_bin(&dir.join("points3D.bin"), POINTS)?;
    let extent = extent(&model.images);
    Ok(distance(&model.cameras, &model.images, &points).filter(|d| *d > 0.0 && extent > 0.0).map(|distance| Reach { extent, distance }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera() -> Camera {
        Camera { id: 1, model: colmap::PINHOLE, width: 100, height: 100, params: vec![50.0, 50.0, 50.0, 50.0] }
    }

    /// A camera at `c` looking down +z: the pose sends c to the origin.
    fn at(c: [f64; 3]) -> Image {
        Image { id: 0, q: [1.0, 0.0, 0.0, 0.0], t: c.map(|v| -v), camera_id: 1, name: String::new(), points2d: Vec::new() }
    }

    #[test]
    fn a_walk_along_a_wall_is_long_next_to_its_distance() {
        // Eleven cameras a unit apart, a wall two units in front of them.
        let images: Vec<Image> = (-5..=5).map(|x| at([f64::from(x), 0.0, 0.0])).collect();
        let wall: Vec<[f64; 3]> = (-80..=80).flat_map(|x| (-3..=3).map(move |y| [f64::from(x) / 10.0, f64::from(y) / 10.0, 2.0])).collect();
        assert!((extent(&images) - 5.5).abs() < 1e-9);
        assert_eq!(distance(&[camera()], &images, &wall), Some(2.0));
    }

    #[test]
    fn a_turned_camera_sees_what_is_in_front_of_it() {
        // Half a turn about y: the camera now looks down -z, and its centre is unmoved by the turn.
        let turned = Image { q: [0.0, 0.0, 1.0, 0.0], t: [1.0, 0.0, 0.0], ..at([0.0; 3]) };
        assert_eq!(centre(&turned), [1.0, 0.0, 0.0]);
        assert_eq!(distance(&[camera()], &[turned.clone()], &[[1.0, 0.0, -3.0]; 30]), Some(3.0));
        assert_eq!(distance(&[camera()], &[turned], &[[1.0, 0.0, 3.0]; 30]), None);
    }

    #[test]
    fn too_little_to_go_by_is_none() {
        let images = [at([0.0; 3])];
        assert_eq!(distance(&[camera()], &images, &[[0.0, 0.0, 1.0]; 5]), None, "five points");
        let lens = Camera { model: 4, params: vec![1.0; 8], ..camera() };
        assert_eq!(distance(&[lens], &images, &[[0.0, 0.0, 1.0]; 50]), None, "not a pinhole");
    }
}
