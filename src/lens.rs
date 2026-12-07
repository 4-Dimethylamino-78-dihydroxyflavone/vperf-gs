//! What a camera's lens model means for a trainer that renders pinholes only.

use crate::colmap::{Camera, PINHOLE};

/// A distortion that moves no pixel further than this is dropped: it is below
/// what resampling the images could resolve.
pub const NEGLIGIBLE_PX: f64 = 0.5;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lens {
    Pinhole,
    /// A distortion model whose coefficients move pixels by at most this much.
    Negligible(f64),
    /// A perspective lens with real distortion, and the largest shift in
    /// pixels where the model is one we can evaluate.
    Distorted(Option<f64>),
    /// Fisheye family: can be undistorted, at the cost of field of view.
    Fisheye,
    /// Equirectangular: no single pinhole image holds it.
    Spherical,
}

impl Lens {
    /// Higher is further from a pinhole.
    fn rank(self) -> u8 {
        match self {
            Lens::Pinhole => 0,
            Lens::Negligible(_) => 1,
            Lens::Distorted(_) => 2,
            Lens::Fisheye => 3,
            Lens::Spherical => 4,
        }
    }

    pub fn worst(self, other: Lens) -> Lens {
        match (self, other) {
            (Lens::Negligible(a), Lens::Negligible(b)) => Lens::Negligible(a.max(b)),
            (Lens::Distorted(a), Lens::Distorted(b)) => Lens::Distorted(match (a, b) {
                (Some(a), Some(b)) => Some(a.max(b)),
                _ => None,
            }),
            _ if other.rank() > self.rank() => other,
            _ => self,
        }
    }

    pub fn needs_undistort(self) -> bool {
        matches!(self, Lens::Distorted(_) | Lens::Fisheye)
    }

    pub fn name(self) -> &'static str {
        match self {
            Lens::Pinhole => "pinhole",
            Lens::Negligible(_) => "negligible",
            Lens::Distorted(_) => "distorted",
            Lens::Fisheye => "fisheye",
            Lens::Spherical => "spherical",
        }
    }
}

/// fx, fy, cx, cy of a perspective model, or None for the others.
pub fn as_pinhole_parameters(c: &Camera) -> Option<[f64; 4]> {
    intrinsics(c)
}

fn intrinsics(c: &Camera) -> Option<[f64; 4]> {
    let p = &c.params;
    match c.model {
        0 | 2 | 3 => Some([p[0], p[0], p[1], p[2]]),
        1 | 4 | 6 => Some([p[0], p[1], p[2], p[3]]),
        _ => None,
    }
}

/// Where the model moves the normalized point (x, y), as an offset.
fn shift(c: &Camera, x: f64, y: f64) -> (f64, f64) {
    let p = &c.params;
    let r2 = x * x + y * y;
    let tangential = |p1: f64, p2: f64| (2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x), p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y);
    let (radial, (tx, ty)) = match c.model {
        2 => (p[3] * r2, (0.0, 0.0)),
        3 => (p[3] * r2 + p[4] * r2 * r2, (0.0, 0.0)),
        4 => (p[4] * r2 + p[5] * r2 * r2, tangential(p[6], p[7])),
        6 => {
            let top = 1.0 + r2 * (p[4] + r2 * (p[5] + r2 * p[8]));
            let bottom = 1.0 + r2 * (p[9] + r2 * (p[10] + r2 * p[11]));
            (top / bottom - 1.0, tangential(p[6], p[7]))
        }
        _ => (0.0, (0.0, 0.0)),
    };
    (x * radial + tx, y * radial + ty)
}

pub fn assess(c: &Camera) -> Lens {
    match c.model {
        0 | 1 => Lens::Pinhole,
        2 | 3 | 4 | 6 => {
            let [fx, fy, cx, cy] = intrinsics(c).unwrap();
            // The largest shift over a 9 x 9 grid of the image, corners included.
            let mut worst = 0.0f64;
            for i in 0..9 {
                for j in 0..9 {
                    let x = (c.width as f64 * i as f64 / 8.0 - cx) / fx;
                    let y = (c.height as f64 * j as f64 / 8.0 - cy) / fy;
                    let (dx, dy) = shift(c, x, y);
                    worst = worst.max((dx * fx).hypot(dy * fy));
                }
            }
            if !worst.is_finite() {
                Lens::Distorted(None)
            } else if worst <= NEGLIGIBLE_PX {
                Lens::Negligible(worst)
            } else {
                Lens::Distorted(Some(worst))
            }
        }
        7 | 12 | 13 => Lens::Distorted(None),
        17 => Lens::Spherical,
        _ => Lens::Fisheye,
    }
}

/// The same camera as a PINHOLE, for a lens that is one to within NEGLIGIBLE_PX.
pub fn as_pinhole(c: &Camera) -> Option<Camera> {
    match assess(c) {
        Lens::Pinhole | Lens::Negligible(_) => {
            Some(Camera { id: c.id, model: PINHOLE, width: c.width, height: c.height, params: intrinsics(c)?.to_vec() })
        }
        _ => None,
    }
}

/// A perspective lens in OpenCV's coefficient order (k1 k2 p1 p2 k3 k4 k5 k6),
/// for the models COLMAP and OpenCV share. None for the rest.
pub fn opencv_coefficients(c: &Camera) -> Option<[f64; 8]> {
    let p = &c.params;
    Some(match c.model {
        0 | 1 => [0.0; 8],
        2 => [p[3], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        3 => [p[3], p[4], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        4 => [p[4], p[5], p[6], p[7], 0.0, 0.0, 0.0, 0.0],
        6 => [p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11]],
        _ => return None,
    })
}

/// The PINHOLE camera this one's images are remapped to, `out` pixels in size:
/// the widest view through the same optical centre that needs no pixel from
/// outside the source image. None for a lens that is not a perspective model
/// or whose model folds before the image's edge.
pub fn flattened(c: &Camera, out: (u64, u64)) -> Option<Camera> {
    let [fx, fy, cx, cy] = intrinsics(c)?;
    let (w, h) = (c.width as f64, c.height as f64);
    let (sx, sy) = (out.0 as f64 / w, out.1 as f64 / h);
    // Whether a pinhole `zoom` times longer in focal length sees only the source.
    // Its border is walked in source pixels; a border ray must also meet the
    // lens model while that still grows outward.
    let inside = |zoom: f64| {
        (0..=32).all(|i| {
            let t = f64::from(i) / 32.0;
            [(t * w, 0.0), (t * w, h), (0.0, t * h), (w, t * h)].into_iter().all(|(u, v)| {
                let (x, y) = ((u - cx) / (fx * zoom), (v - cy) / (fy * zoom));
                let mut reach = 0.0;
                for step in 1..=4 {
                    let k = f64::from(step) / 4.0;
                    let (dx, dy) = shift(c, x * k, y * k);
                    let r = (x * k + dx).hypot(y * k + dy);
                    if r.is_nan() || r <= reach {
                        return false;
                    }
                    reach = r;
                }
                let (dx, dy) = shift(c, x, y);
                let (su, sv) = (fx * (x + dx) + cx, fy * (y + dy) + cy);
                (0.0..=w).contains(&su) && (0.0..=h).contains(&sv)
            })
        })
    };
    let zoom = if matches!(c.model, 0 | 1) {
        1.0
    } else {
        let (mut wide, mut tight) = (0.7, 2.0);
        if !inside(tight) {
            return None;
        }
        if inside(wide) {
            tight = wide;
        } else {
            for _ in 0..40 {
                let mid = (wide + tight) / 2.0;
                if inside(mid) {
                    tight = mid;
                } else {
                    wide = mid;
                }
            }
        }
        // A hair inside, so no edge pixel is interpolated against the border.
        tight * 1.001
    };
    Some(Camera { id: c.id, model: PINHOLE, width: out.0, height: out.1, params: vec![fx * sx * zoom, fy * sy * zoom, cx * sx, cy * sy] })
}

/// Where the pixel (u, v) of `source`'s image lands in the image remapped to
/// `flat` (see `flattened`): the lens model is undone and the ray sent through
/// the pinhole. The model's 2D points go through this, so they still sit on
/// the features they were measured at.
pub fn flatten_point(source: &Camera, flat: &Camera, u: f64, v: f64) -> (f64, f64) {
    let Some([fx, fy, cx, cy]) = intrinsics(source) else { return (u, v) };
    let (xd, yd) = ((u - cx) / fx, (v - cy) / fy);
    // x + shift(x) = xd, solved by stepping: it settles wherever the model
    // still grows outward, which is everywhere `flattened` keeps.
    let (mut x, mut y) = (xd, yd);
    for _ in 0..40 {
        let (dx, dy) = shift(source, x, y);
        (x, y) = (xd - dx, yd - dy);
    }
    (flat.params[0] * x + flat.params[2], flat.params[1] * y + flat.params[3])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cam(model: u32, params: &[f64]) -> Camera {
        Camera { id: 1, model, width: 4032, height: 3024, params: params.to_vec() }
    }

    #[test]
    fn pinholes() {
        assert_eq!(assess(&cam(1, &[3000.0, 3000.0, 2016.0, 1512.0])), Lens::Pinhole);
        let p = as_pinhole(&cam(0, &[3000.0, 2016.0, 1512.0])).unwrap();
        assert_eq!((p.model, p.params), (PINHOLE, vec![3000.0, 3000.0, 2016.0, 1512.0]));
    }

    #[test]
    fn zero_coefficients_are_a_pinhole() {
        let c = cam(4, &[3000.0, 3010.0, 2016.0, 1512.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(assess(&c), Lens::Negligible(0.0));
        assert_eq!(as_pinhole(&c).unwrap().params, vec![3000.0, 3010.0, 2016.0, 1512.0]);
    }

    #[test]
    fn a_phone_lens_is_distorted() {
        // The camera Spirula's SfM solved for a 12 MP phone capture.
        let c = cam(4, &[3107.08, 3065.44, 2037.37, 1532.37, 0.2107, -0.5425, 0.0042, -0.00097]);
        match assess(&c) {
            Lens::Distorted(Some(px)) => assert!(px > 20.0, "{px}"),
            other => panic!("{other:?}"),
        }
        assert!(as_pinhole(&c).is_none());
    }

    #[test]
    fn a_distorted_lens_flattens_to_a_pinhole_that_stays_inside_it() {
        let c = cam(4, &[3107.08, 3065.44, 2037.37, 1532.37, 0.2107, -0.5425, 0.0042, -0.00097]);
        let f = flattened(&c, (1008, 756)).unwrap();
        assert_eq!((f.model, f.width, f.height), (PINHOLE, 1008, 756));
        // The optical centre scales with the image; the focal length also carries the zoom.
        assert!((f.params[2] - 2037.37 / 4.0).abs() < 1e-9 && (f.params[3] - 1532.37 / 4.0).abs() < 1e-9);
        let zoom = f.params[0] / (3107.08 / 4.0);
        assert!((0.7..1.5).contains(&zoom), "{zoom}");
        assert!((f.params[1] / (3065.44 / 4.0) - zoom).abs() < 1e-9, "one zoom for both axes");
        // Every corner of the pinhole lands inside the source image.
        for (u, v) in [(0.0, 0.0), (1008.0, 0.0), (0.0, 756.0), (1008.0, 756.0)] {
            let (x, y) = ((u - f.params[2]) / f.params[0], (v - f.params[3]) / f.params[1]);
            let (dx, dy) = shift(&c, x, y);
            let (su, sv) = (3107.08 * (x + dx) + 2037.37, 3065.44 * (y + dy) + 1532.37);
            assert!((0.0..=4032.0).contains(&su) && (0.0..=3024.0).contains(&sv), "{su} {sv}");
        }
        assert_eq!(opencv_coefficients(&c).unwrap()[..4], [0.2107, -0.5425, 0.0042, -0.00097]);
    }

    #[test]
    fn a_point_follows_its_pixel_into_the_flattened_image() {
        let c = cam(4, &[3107.08, 3065.44, 2037.37, 1532.37, 0.2107, -0.5425, 0.0042, -0.00097]);
        let f = flattened(&c, (1008, 756)).unwrap();
        // A ray, where the lens puts it in the source, and where the pinhole puts it.
        for (x, y) in [(0.0, 0.0), (0.3, 0.2), (-0.5, 0.35), (0.55, -0.4)] {
            let (dx, dy) = shift(&c, x, y);
            let (u, v) = (3107.08 * (x + dx) + 2037.37, 3065.44 * (y + dy) + 1532.37);
            let (fu, fv) = flatten_point(&c, &f, u, v);
            let (wu, wv) = (f.params[0] * x + f.params[2], f.params[1] * y + f.params[3]);
            assert!((fu - wu).abs() < 1e-3 && (fv - wv).abs() < 1e-3, "({fu}, {fv}) for ({wu}, {wv})");
        }
        // A pinhole only scales.
        let p = cam(1, &[3000.0, 3010.0, 2016.0, 1512.0]);
        assert_eq!(flatten_point(&p, &flattened(&p, (2016, 1512)).unwrap(), 1000.0, 500.0), (500.0, 250.0));
    }

    #[test]
    fn a_pinhole_flattens_to_itself_scaled() {
        let f = flattened(&cam(1, &[3000.0, 3010.0, 2016.0, 1512.0]), (2016, 1512)).unwrap();
        assert_eq!(f.params, vec![1500.0, 1505.0, 1008.0, 756.0]);
        assert!(flattened(&cam(5, &[1.0; 8]), (100, 100)).is_none(), "a fisheye is not remapped here");
    }

    #[test]
    fn families() {
        assert_eq!(assess(&cam(5, &[1.0; 8])), Lens::Fisheye);
        assert_eq!(assess(&cam(17, &[4032.0, 2016.0])), Lens::Spherical);
        assert_eq!(Lens::Pinhole.worst(Lens::Fisheye), Lens::Fisheye);
        assert_eq!(Lens::Distorted(Some(3.0)).worst(Lens::Negligible(0.1)), Lens::Distorted(Some(3.0)));
    }
}
