//! COLMAP sparse models, text and binary: cameras, image poses, and the point
//! cloud carried through. Text is read by COLMAP's own rule (an image is a
//! pose line followed by a POINTS2D line, which may be blank), never by
//! counting non-blank lines: an exporter with no 2D points writes blank ones.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

/// COLMAP's camera models by id: name and parameter count
/// (colmap/src/colmap/sensor/models.h).
pub const MODELS: [(&str, usize); 18] = [
    ("SIMPLE_PINHOLE", 3),
    ("PINHOLE", 4),
    ("SIMPLE_RADIAL", 4),
    ("RADIAL", 5),
    ("OPENCV", 8),
    ("OPENCV_FISHEYE", 8),
    ("FULL_OPENCV", 12),
    ("FOV", 5),
    ("SIMPLE_RADIAL_FISHEYE", 4),
    ("RADIAL_FISHEYE", 5),
    ("THIN_PRISM_FISHEYE", 12),
    ("RAD_TAN_THIN_PRISM_FISHEYE", 16),
    ("SIMPLE_DIVISION", 4),
    ("DIVISION", 5),
    ("SIMPLE_FISHEYE", 3),
    ("FISHEYE", 4),
    ("EUCM", 6),
    ("EQUIRECTANGULAR", 2),
];

pub const PINHOLE: u32 = 1;

pub fn model_name(id: u32) -> &'static str {
    MODELS.get(id as usize).map(|m| m.0).unwrap_or("UNKNOWN")
}

#[derive(Clone, Debug, PartialEq)]
pub struct Camera {
    pub id: u32,
    pub model: u32,
    pub width: u64,
    pub height: u64,
    pub params: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub id: u32,
    /// Rotation world-to-camera as COLMAP stores it: qw, qx, qy, qz.
    pub q: [f64; 4],
    pub t: [f64; 3],
    pub camera_id: u32,
    pub name: String,
    /// Kept for text models only. A binary images.bin is copied as a file.
    pub points2d: Vec<(f64, f64, i64)>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Format {
    Text,
    Binary,
}

impl Format {
    pub fn name(self) -> &'static str {
        match self {
            Format::Text => "text",
            Format::Binary => "binary",
        }
    }
    fn ext(self) -> &'static str {
        match self {
            Format::Text => "txt",
            Format::Binary => "bin",
        }
    }
}

pub struct Model {
    pub format: Format,
    pub cameras: Vec<Camera>,
    pub images: Vec<Image>,
    /// None when the model has no points3D file at all.
    pub points: Option<u64>,
}

/// Binary wins when a folder holds both, as it does for COLMAP itself.
pub fn format_of(dir: &Path) -> Option<Format> {
    [Format::Binary, Format::Text]
        .into_iter()
        .find(|f| dir.join(format!("cameras.{}", f.ext())).is_file() && dir.join(format!("images.{}", f.ext())).is_file())
}

pub fn read(dir: &Path) -> Result<Model, String> {
    let format = format_of(dir).ok_or_else(|| format!("no COLMAP model in {}", dir.display()))?;
    let file = |stem: &str| dir.join(format!("{stem}.{}", format.ext()));
    let points_path = file("points3D");
    let (cameras, images, points) = match format {
        Format::Text => (
            read_cameras_txt(&file("cameras"))?,
            read_images_txt(&file("images"))?,
            if points_path.is_file() { Some(count_points_txt(&points_path)?) } else { None },
        ),
        Format::Binary => (
            read_cameras_bin(&file("cameras"))?,
            read_images_bin(&file("images"))?,
            if points_path.is_file() { Some(count_points_bin(&points_path)?) } else { None },
        ),
    };
    Ok(Model { format, cameras, images, points })
}

fn open(path: &Path) -> Result<BufReader<File>, String> {
    File::open(path).map(BufReader::new).map_err(|e| format!("cannot read {}: {e}", path.display()))
}

fn create(path: &Path) -> Result<BufWriter<File>, String> {
    File::create(path).map(BufWriter::new).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

// ─── text ────────────────────────────────────────────────────────────────────

fn num<T: std::str::FromStr>(s: &str, what: &str, path: &Path, line: usize) -> Result<T, String> {
    s.parse().map_err(|_| format!("{} line {line}: {what} is not a number: {s}", path.display()))
}

pub fn read_cameras_txt(path: &Path) -> Result<Vec<Camera>, String> {
    let mut out = Vec::new();
    for (i, line) in open(path)?.lines().enumerate() {
        let line = line.map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let p: Vec<&str> = t.split_whitespace().collect();
        if p.len() < 4 {
            return Err(format!("{} line {}: expected CAMERA_ID MODEL WIDTH HEIGHT PARAMS", path.display(), i + 1));
        }
        let model = MODELS
            .iter()
            .position(|m| m.0 == p[1])
            .ok_or_else(|| format!("{} line {}: unknown camera model {}", path.display(), i + 1, p[1]))?;
        let params = p[4..].iter().map(|s| num(s, "a parameter", path, i + 1)).collect::<Result<Vec<f64>, _>>()?;
        if params.len() != MODELS[model].1 {
            return Err(format!(
                "{} line {}: {} takes {} parameters, found {}",
                path.display(),
                i + 1,
                p[1],
                MODELS[model].1,
                params.len()
            ));
        }
        out.push(Camera {
            id: num(p[0], "CAMERA_ID", path, i + 1)?,
            model: model as u32,
            width: num(p[2], "WIDTH", path, i + 1)?,
            height: num(p[3], "HEIGHT", path, i + 1)?,
            params,
        });
    }
    Ok(out)
}

/// A POINTS2D line: blank, or X Y POINT3D_ID triples. None means the line is
/// something else, which can only be the next image's pose line.
fn points2d(t: &str) -> Option<Vec<(f64, f64, i64)>> {
    let tok: Vec<&str> = t.split_whitespace().collect();
    if tok.len() % 3 != 0 {
        return None;
    }
    tok.chunks(3).map(|c| Some((c[0].parse().ok()?, c[1].parse().ok()?, c[2].parse().ok()?))).collect()
}

fn pose_line(t: &str, path: &Path, line: usize) -> Result<Image, String> {
    // Nine fields, then the name, which may hold spaces.
    let mut rest = t;
    let mut f = [""; 9];
    for slot in &mut f {
        rest = rest.trim_start();
        let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        *slot = &rest[..end];
        rest = &rest[end..];
    }
    let name = rest.trim();
    if name.is_empty() {
        return Err(format!(
            "{} line {line}: expected IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME",
            path.display()
        ));
    }
    let v = |i: usize, what: &str| num::<f64>(f[i], what, path, line);
    Ok(Image {
        id: num(f[0], "IMAGE_ID", path, line)?,
        q: [v(1, "QW")?, v(2, "QX")?, v(3, "QY")?, v(4, "QZ")?],
        t: [v(5, "TX")?, v(6, "TY")?, v(7, "TZ")?],
        camera_id: num(f[8], "CAMERA_ID", path, line)?,
        name: name.to_string(),
        points2d: Vec::new(),
    })
}

pub fn read_images_txt(path: &Path) -> Result<Vec<Image>, String> {
    let mut out = Vec::new();
    // An image whose POINTS2D line has not been seen yet.
    let mut pending: Option<Image> = None;
    for (i, line) in open(path)?.lines().enumerate() {
        let line = line.map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let t = line.trim();
        if t.starts_with('#') {
            continue;
        }
        if let Some(mut img) = pending.take() {
            match points2d(t) {
                Some(p) => {
                    img.points2d = p;
                    out.push(img);
                    continue;
                }
                // No POINTS2D line at all: some exporters write poses back to back.
                None => out.push(img),
            }
        }
        if !t.is_empty() {
            pending = Some(pose_line(t, path, i + 1)?);
        }
    }
    out.extend(pending);
    Ok(out)
}

fn count_points_txt(path: &Path) -> Result<u64, String> {
    let mut n = 0;
    for line in open(path)?.lines() {
        let line = line.map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let t = line.trim_start();
        n += u64::from(!t.is_empty() && !t.starts_with('#'));
    }
    Ok(n)
}

// ─── binary ──────────────────────────────────────────────────────────────────

struct Bin<'a> {
    r: BufReader<File>,
    path: &'a Path,
}

impl Bin<'_> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let mut b = [0u8; N];
        self.r.read_exact(&mut b).map_err(|_| format!("{} ends early: the file is cut short", self.path.display()))?;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.bytes()?))
    }
    fn skip(&mut self, n: u64) -> Result<(), String> {
        self.r.seek_relative(n as i64).map_err(|e| format!("cannot read {}: {e}", self.path.display()))
    }
}

pub fn read_cameras_bin(path: &Path) -> Result<Vec<Camera>, String> {
    let mut b = Bin { r: open(path)?, path };
    let n = b.u64()?;
    let mut out = Vec::new();
    for _ in 0..n {
        let id = b.u32()?;
        let model = b.u32()?;
        let (width, height) = (b.u64()?, b.u64()?);
        // The parameter count comes from the model, so an unknown id leaves
        // no way to find the next camera.
        let count = MODELS
            .get(model as usize)
            .ok_or_else(|| format!("{}: camera {id} has model id {model}, which COLMAP does not define", path.display()))?
            .1;
        let params = (0..count).map(|_| b.f64()).collect::<Result<Vec<_>, _>>()?;
        out.push(Camera { id, model, width, height, params });
    }
    Ok(out)
}

pub fn read_images_bin(path: &Path) -> Result<Vec<Image>, String> {
    let mut b = Bin { r: open(path)?, path };
    let n = b.u64()?;
    let mut out = Vec::new();
    for _ in 0..n {
        let id = b.u32()?;
        let q = [b.f64()?, b.f64()?, b.f64()?, b.f64()?];
        let t = [b.f64()?, b.f64()?, b.f64()?];
        let camera_id = b.u32()?;
        let mut name = Vec::new();
        b.r.read_until(0, &mut name).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        if name.pop() != Some(0) {
            return Err(format!("{} ends early: the file is cut short", path.display()));
        }
        let name = String::from_utf8(name).map_err(|_| format!("{}: image {id} has a name that is not UTF-8", path.display()))?;
        let n2d = b.u64()?;
        b.skip(n2d.saturating_mul(24))?;
        out.push(Image { id, q, t, camera_id, name, points2d: Vec::new() });
    }
    Ok(out)
}

fn count_points_bin(path: &Path) -> Result<u64, String> {
    Bin { r: open(path)?, path }.u64()
}

fn werr(path: &Path) -> impl Fn(std::io::Error) -> String + '_ {
    move |e| format!("cannot write {}: {e}", path.display())
}

pub fn write_cameras_bin(path: &Path, cameras: &[Camera]) -> Result<(), String> {
    let mut w = create(path)?;
    let e = werr(path);
    w.write_all(&(cameras.len() as u64).to_le_bytes()).map_err(&e)?;
    for c in cameras {
        w.write_all(&c.id.to_le_bytes()).map_err(&e)?;
        w.write_all(&c.model.to_le_bytes()).map_err(&e)?;
        w.write_all(&c.width.to_le_bytes()).map_err(&e)?;
        w.write_all(&c.height.to_le_bytes()).map_err(&e)?;
        for p in &c.params {
            w.write_all(&p.to_le_bytes()).map_err(&e)?;
        }
    }
    w.flush().map_err(&e)
}

pub fn write_images_bin(path: &Path, images: &[Image]) -> Result<(), String> {
    let mut w = create(path)?;
    let e = werr(path);
    w.write_all(&(images.len() as u64).to_le_bytes()).map_err(&e)?;
    for im in images {
        w.write_all(&im.id.to_le_bytes()).map_err(&e)?;
        for v in im.q.iter().chain(&im.t) {
            w.write_all(&v.to_le_bytes()).map_err(&e)?;
        }
        w.write_all(&im.camera_id.to_le_bytes()).map_err(&e)?;
        w.write_all(im.name.as_bytes()).map_err(&e)?;
        w.write_all(&[0]).map_err(&e)?;
        w.write_all(&(im.points2d.len() as u64).to_le_bytes()).map_err(&e)?;
        for (x, y, id) in &im.points2d {
            w.write_all(&x.to_le_bytes()).map_err(&e)?;
            w.write_all(&y.to_le_bytes()).map_err(&e)?;
            w.write_all(&id.to_le_bytes()).map_err(&e)?;
        }
    }
    w.flush().map_err(&e)
}

/// Copies images.bin with every 2D point moved by `moved`, which is given the
/// image's camera id and the point. The file is streamed: a large model has
/// millions of points and nothing else needs them in memory.
pub fn rewrite_images_bin(src: &Path, dst: &Path, mut moved: impl FnMut(u32, f64, f64) -> (f64, f64)) -> Result<(), String> {
    let mut b = Bin { r: open(src)?, path: src };
    let mut w = create(dst)?;
    let e = werr(dst);
    let n = b.u64()?;
    w.write_all(&n.to_le_bytes()).map_err(&e)?;
    for _ in 0..n {
        // id, rotation and translation go across untouched.
        w.write_all(&b.bytes::<60>()?).map_err(&e)?;
        let camera_id = b.u32()?;
        w.write_all(&camera_id.to_le_bytes()).map_err(&e)?;
        let mut name = Vec::new();
        b.r.read_until(0, &mut name).map_err(|e| format!("cannot read {}: {e}", src.display()))?;
        if name.last() != Some(&0) {
            return Err(format!("{} ends early: the file is cut short", src.display()));
        }
        w.write_all(&name).map_err(&e)?;
        let points = b.u64()?;
        w.write_all(&points.to_le_bytes()).map_err(&e)?;
        for _ in 0..points {
            let (x, y) = moved(camera_id, b.f64()?, b.f64()?);
            w.write_all(&x.to_le_bytes()).map_err(&e)?;
            w.write_all(&y.to_le_bytes()).map_err(&e)?;
            w.write_all(&b.bytes::<8>()?).map_err(&e)?;
        }
    }
    w.flush().map_err(&e)
}

/// points3D.txt to points3D.bin, one line at a time. Returns the point count.
pub fn points_txt_to_bin(src: &Path, dst: &Path) -> Result<u64, String> {
    let mut w = create(dst)?;
    let e = werr(dst);
    w.write_all(&0u64.to_le_bytes()).map_err(&e)?; // the count, filled in at the end
    let mut n = 0u64;
    for (i, line) in open(src)?.lines().enumerate() {
        let line = line.map_err(|e| format!("cannot read {}: {e}", src.display()))?;
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let p: Vec<&str> = t.split_whitespace().collect();
        if p.len() < 8 || (p.len() - 8) % 2 != 0 {
            return Err(format!("{} line {}: expected POINT3D_ID X Y Z R G B ERROR TRACK[]", src.display(), i + 1));
        }
        w.write_all(&num::<u64>(p[0], "POINT3D_ID", src, i + 1)?.to_le_bytes()).map_err(&e)?;
        for s in &p[1..4] {
            w.write_all(&num::<f64>(s, "a coordinate", src, i + 1)?.to_le_bytes()).map_err(&e)?;
        }
        for s in &p[4..7] {
            w.write_all(&[num::<u8>(s, "a colour", src, i + 1)?]).map_err(&e)?;
        }
        w.write_all(&num::<f64>(p[7], "ERROR", src, i + 1)?.to_le_bytes()).map_err(&e)?;
        w.write_all(&(((p.len() - 8) / 2) as u64).to_le_bytes()).map_err(&e)?;
        for s in &p[8..] {
            w.write_all(&num::<u32>(s, "a track entry", src, i + 1)?.to_le_bytes()).map_err(&e)?;
        }
        n += 1;
    }
    let mut f = w.into_inner().map_err(|e| format!("cannot write {}: {}", dst.display(), e.error()))?;
    f.seek(SeekFrom::Start(0)).map_err(&e)?;
    f.write_all(&n.to_le_bytes()).map_err(&e)?;
    Ok(n)
}

/// About `keep` of the points in a points3D.bin, taken evenly through the file.
pub fn sample_points_bin(path: &Path, keep: u64) -> Result<Vec<[f64; 3]>, String> {
    let mut b = Bin { r: open(path)?, path };
    let n = b.u64()?;
    let stride = (n / keep.max(1)).max(1);
    let mut out = Vec::new();
    for i in 0..n {
        b.skip(8)?; // id
        let p = [b.f64()?, b.f64()?, b.f64()?];
        b.skip(11)?; // colour and error
        let track = b.u64()?;
        b.skip(track.saturating_mul(8))?;
        if i % stride == 0 && p.iter().all(|v| v.is_finite()) {
            out.push(p);
        }
    }
    Ok(out)
}

pub fn write_empty_points_bin(dst: &Path) -> Result<(), String> {
    std::fs::write(dst, 0u64.to_le_bytes()).map_err(werr(dst))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str, text: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("vperf-gs-test-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(name);
        std::fs::write(&p, text).unwrap();
        p
    }

    const A: &str = "1 1 0 0 0 0.5 0 0 1 a.jpg";
    const B: &str = "2 1 0 0 0 1.5 0 0 2 b b.jpg";
    const C: &str = "3 1 0 0 0 2.5 0 0 3 c.jpg";

    fn names(text: &str, file: &str) -> Vec<String> {
        read_images_txt(&tmp(file, text)).unwrap().into_iter().map(|i| i.name).collect()
    }

    #[test]
    fn blank_points2d_lines_keep_every_image() {
        // What dvlt writes: a pose line, then an empty POINTS2D line.
        let text = format!("# header\n{A}\n\n{B}\n\n{C}\n\n");
        assert_eq!(names(&text, "blank.txt"), ["a.jpg", "b b.jpg", "c.jpg"]);
    }

    #[test]
    fn colmap_style_with_points() {
        let text = format!("{A}\n10.5 20.5 7 30 40 -1\n{B}\n\n{C}\n1 2 3\n");
        let im = read_images_txt(&tmp("points.txt", &text)).unwrap();
        assert_eq!(im.len(), 3);
        assert_eq!(im[0].points2d, vec![(10.5, 20.5, 7), (30.0, 40.0, -1)]);
        assert!(im[1].points2d.is_empty());
        assert_eq!(im[2].camera_id, 3);
    }

    #[test]
    fn poses_back_to_back() {
        assert_eq!(names(&format!("{A}\n{B}\n{C}\n"), "tight.txt"), ["a.jpg", "b b.jpg", "c.jpg"]);
    }

    #[test]
    fn binary_round_trip() {
        let dir = tmp("rt.txt", "").parent().unwrap().to_path_buf();
        let cams = vec![
            Camera { id: 1, model: 1, width: 640, height: 480, params: vec![500.0, 501.0, 320.0, 240.0] },
            Camera { id: 7, model: 4, width: 64, height: 48, params: vec![1.0; 8] },
        ];
        let ims = vec![Image {
            id: 5,
            q: [1.0, 0.0, 0.0, 0.0],
            t: [0.1, 0.2, 0.3],
            camera_id: 7,
            name: "sub/x y.png".into(),
            points2d: vec![(1.0, 2.0, 3)],
        }];
        write_cameras_bin(&dir.join("cameras.bin"), &cams).unwrap();
        write_images_bin(&dir.join("images.bin"), &ims).unwrap();
        let pts = tmp("points3D.txt", "# c\n1 0.5 1.5 2.5 255 128 0 0.25 5 0 6 1\n2 1 1 1 1 2 3 0.0\n");
        assert_eq!(points_txt_to_bin(&pts, &dir.join("points3D.bin")).unwrap(), 2);
        // 8 count + (8 id + 24 xyz + 3 rgb + 8 err + 8 len) * 2 + 16 track
        assert_eq!(std::fs::metadata(dir.join("points3D.bin")).unwrap().len(), 8 + 51 * 2 + 16);

        let m = read(&dir).unwrap();
        assert_eq!(m.format, Format::Binary);
        assert_eq!(m.cameras, cams);
        assert_eq!(m.images[0].name, "sub/x y.png");
        assert_eq!(m.images[0].t, [0.1, 0.2, 0.3]);
        assert_eq!(m.points, Some(2));
        // The second point sits past the first one's track.
        assert_eq!(sample_points_bin(&dir.join("points3D.bin"), 10).unwrap(), [[0.5, 1.5, 2.5], [1.0, 1.0, 1.0]]);
        assert_eq!(sample_points_bin(&dir.join("points3D.bin"), 1).unwrap(), [[0.5, 1.5, 2.5]]);
    }

    #[test]
    fn camera_parameter_count_is_checked() {
        let p = tmp("cameras.txt", "1 OPENCV 10 10 1 1 5 5 0 0 0\n");
        assert!(read_cameras_txt(&p).unwrap_err().contains("takes 8 parameters"));
    }
}
