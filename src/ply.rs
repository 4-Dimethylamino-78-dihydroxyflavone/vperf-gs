//! An ordinary point-cloud PLY as a seed: Spirula Studio's dense cloud
//! (`dense/roma.ply`), a registered LiDAR scan, anything with x, y, z and
//! usually red, green, blue per vertex. ASCII or binary little-endian. It is
//! read a vertex at a time and written straight out as COLMAP's points3D.bin,
//! thinned evenly when it holds more points than the trainer is given room for.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl Kind {
    fn parse(s: &str) -> Option<Kind> {
        Some(match s {
            "char" | "int8" => Kind::I8,
            "uchar" | "uint8" => Kind::U8,
            "short" | "int16" => Kind::I16,
            "ushort" | "uint16" => Kind::U16,
            "int" | "int32" => Kind::I32,
            "uint" | "uint32" => Kind::U32,
            "float" | "float32" => Kind::F32,
            "double" | "float64" => Kind::F64,
            _ => return None,
        })
    }

    fn size(self) -> usize {
        match self {
            Kind::I8 | Kind::U8 => 1,
            Kind::I16 | Kind::U16 => 2,
            Kind::I32 | Kind::U32 | Kind::F32 => 4,
            Kind::F64 => 8,
        }
    }

    fn is_float(self) -> bool {
        matches!(self, Kind::F32 | Kind::F64)
    }

    /// The value at the start of `b`, which holds at least size() bytes.
    fn read(self, b: &[u8]) -> f64 {
        match self {
            Kind::I8 => f64::from(b[0] as i8),
            Kind::U8 => f64::from(b[0]),
            Kind::I16 => f64::from(i16::from_le_bytes([b[0], b[1]])),
            Kind::U16 => f64::from(u16::from_le_bytes([b[0], b[1]])),
            Kind::I32 => f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            Kind::U32 => f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            Kind::F32 => f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            Kind::F64 => f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        }
    }
}

/// A PLY's header: enough to say how many points it holds and to read them.
#[derive(Debug)]
pub struct Cloud {
    pub path: PathBuf,
    pub count: u64,
    binary: bool,
    props: Vec<(String, Kind)>,
    /// Where the vertex data starts in the file.
    data_at: u64,
}

pub fn open(path: &Path) -> Result<Cloud, String> {
    let bad = |why: &str| format!("{} is not a point cloud this reads: {why}", path.display());
    let mut r = BufReader::new(File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?);
    let (mut binary, mut count, mut props) = (None, None, Vec::new());
    let (mut in_vertex, mut data_at, mut first, mut done) = (false, 0u64, true, false);
    let mut line = Vec::new();
    // A header is a few hundred bytes; one that runs on is not a PLY.
    while data_at < 1 << 16 {
        line.clear();
        let n = r.read_until(b'\n', &mut line).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        data_at += n as u64;
        let text = String::from_utf8_lossy(&line);
        let w: Vec<&str> = text.split_whitespace().collect();
        if first {
            if w != ["ply"] {
                return Err(bad("it does not start with \"ply\""));
            }
            first = false;
            continue;
        }
        match w.as_slice() {
            ["format", "ascii", ..] => binary = Some(false),
            ["format", "binary_little_endian", ..] => binary = Some(true),
            ["format", other, ..] => return Err(bad(&format!("format {other} (ascii and binary_little_endian are read)"))),
            ["element", "vertex", n] => {
                count = Some(n.parse::<u64>().map_err(|_| bad("the vertex count is not a number"))?);
                in_vertex = true;
            }
            ["element", _, n] => {
                // Whatever follows the vertices is never reached; what precedes them would be in the way.
                if count.is_none() && n.parse::<u64>().map_or(true, |n| n > 0) {
                    return Err(bad("another element comes before the vertices"));
                }
                in_vertex = false;
            }
            ["property", "list", ..] if in_vertex => return Err(bad("a vertex carries a list property")),
            ["property", kind, name] if in_vertex => {
                let kind = Kind::parse(kind).ok_or_else(|| bad(&format!("property type {kind}")))?;
                props.push((name.to_string(), kind));
            }
            ["end_header"] => {
                done = true;
                break;
            }
            _ => {} // comment, obj_info, another element's properties
        }
    }
    if !done {
        return Err(bad("the header does not end"));
    }
    let binary = binary.ok_or_else(|| bad("the header names no format"))?;
    let count = count.ok_or_else(|| bad("it has no vertex element"))?;
    for axis in ["x", "y", "z"] {
        if !props.iter().any(|(n, _)| n == axis) {
            return Err(bad(&format!("the vertices have no {axis}")));
        }
    }
    Ok(Cloud { path: path.to_path_buf(), count, binary, props, data_at })
}

impl Cloud {
    fn index(&self, name: &str) -> Option<usize> {
        self.props.iter().position(|(n, _)| n == name)
    }

    pub fn has_colour(&self) -> bool {
        ["red", "green", "blue"].iter().all(|c| self.index(c).is_some())
    }

    /// Writes at most `keep` of the points to `dst` as COLMAP's points3D.bin,
    /// taken evenly through the file, and returns how many were written. Points
    /// with a coordinate that is not a number are left out. A cloud without
    /// colour is written mid-grey.
    pub fn write_points_bin(&self, dst: &Path, keep: u64) -> Result<u64, String> {
        let rerr = |e: std::io::Error| format!("cannot read {}: {e}", self.path.display());
        let werr = |e: std::io::Error| format!("cannot write {}: {e}", dst.display());
        let xyz = ["x", "y", "z"].map(|a| self.index(a).expect("checked by open()"));
        let rgb = self.has_colour().then(|| ["red", "green", "blue"].map(|c| self.index(c).expect("checked just now")));
        let colour = |kind: Kind, v: f64| -> u8 {
            // Integer colours are 0-255, floating ones 0-1.
            let v = if kind.is_float() { v * 255.0 } else { v };
            v.round().clamp(0.0, 255.0) as u8
        };

        let mut file = File::open(&self.path).map_err(rerr)?;
        file.seek(SeekFrom::Start(self.data_at)).map_err(rerr)?;
        let mut r = BufReader::with_capacity(1 << 20, file);
        let mut w = BufWriter::with_capacity(1 << 20, File::create(dst).map_err(werr)?);
        w.write_all(&0u64.to_le_bytes()).map_err(werr)?; // the count, filled in at the end

        let keep = keep.min(self.count);
        // Vertex i is taken when the running share of `keep` steps past a whole number.
        let taken = |i: u64| (u128::from(i + 1) * u128::from(keep)) / u128::from(self.count.max(1)) > (u128::from(i) * u128::from(keep)) / u128::from(self.count.max(1));
        let mut n = 0u64;
        let mut put = |w: &mut BufWriter<File>, p: [f64; 3], c: [u8; 3]| -> Result<(), String> {
            if !p.iter().all(|v| v.is_finite()) {
                return Ok(());
            }
            n += 1;
            w.write_all(&n.to_le_bytes()).map_err(werr)?;
            for v in p {
                w.write_all(&v.to_le_bytes()).map_err(werr)?;
            }
            w.write_all(&c).map_err(werr)?;
            w.write_all(&0f64.to_le_bytes()).map_err(werr)?; // reprojection error
            w.write_all(&0u64.to_le_bytes()).map_err(werr) // an empty track
        };

        if self.binary {
            let mut offsets = Vec::with_capacity(self.props.len());
            let mut stride = 0usize;
            for (_, kind) in &self.props {
                offsets.push(stride);
                stride += kind.size();
            }
            let at = |rec: &[u8], i: usize| self.props[i].1.read(&rec[offsets[i]..]);
            let mut rec = vec![0u8; stride];
            for i in 0..self.count {
                if !taken(i) {
                    r.seek_relative(stride as i64).map_err(rerr)?;
                    continue;
                }
                r.read_exact(&mut rec).map_err(|e| format!("{} ends after {i} of {} vertices: {e}", self.path.display(), self.count))?;
                let c = rgb.map_or([128; 3], |ix| ix.map(|i| colour(self.props[i].1, at(&rec, i))));
                put(&mut w, xyz.map(|i| at(&rec, i)), c)?;
            }
        } else {
            let mut line = String::new();
            let mut i = 0u64;
            while i < self.count {
                line.clear();
                if r.read_line(&mut line).map_err(rerr)? == 0 {
                    return Err(format!("{} ends after {i} of {} vertices", self.path.display(), self.count));
                }
                let v: Vec<&str> = line.split_whitespace().collect();
                if v.is_empty() {
                    continue;
                }
                if taken(i) {
                    let at = |k: usize| v.get(k).and_then(|s| s.parse::<f64>().ok()).ok_or_else(|| format!("{} vertex {}: expected {} numbers", self.path.display(), i + 1, self.props.len()));
                    let p = [at(xyz[0])?, at(xyz[1])?, at(xyz[2])?];
                    let c = match rgb {
                        Some(ix) => [colour(self.props[ix[0]].1, at(ix[0])?), colour(self.props[ix[1]].1, at(ix[1])?), colour(self.props[ix[2]].1, at(ix[2])?)],
                        None => [128; 3],
                    };
                    put(&mut w, p, c)?;
                }
                i += 1;
            }
        }
        let mut f = w.into_inner().map_err(|e| format!("cannot write {}: {}", dst.display(), e.error()))?;
        f.seek(SeekFrom::Start(0)).map_err(werr)?;
        f.write_all(&n.to_le_bytes()).map_err(werr)?;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("vperf-gs-ply-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// (x, y, z, r, g, b) of each point in a points3D.bin.
    fn points(path: &Path) -> Vec<(f64, f64, f64, u8, u8, u8)> {
        let b = std::fs::read(path).unwrap();
        let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
        assert_eq!(b.len(), 8 + n * 51, "every point is 51 bytes with an empty track");
        (0..n)
            .map(|i| {
                let p = &b[8 + i * 51..];
                let f = |o: usize| f64::from_le_bytes(p[o..o + 8].try_into().unwrap());
                (f(8), f(16), f(24), p[32], p[33], p[34])
            })
            .collect()
    }

    #[test]
    fn the_dense_cloud_layout_is_read_and_thinned_evenly() {
        // Spirula's: double coordinates, 8-bit colours, a zero-padded count.
        let d = temp("binary");
        let mut bytes = b"ply\nformat binary_little_endian 1.0\nelement vertex 00000000000000000010\nproperty double x\nproperty double y\nproperty double z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n".to_vec();
        for i in 0..10u8 {
            for v in [f64::from(i), 0.5, -1.0] {
                bytes.extend(v.to_le_bytes());
            }
            bytes.extend([i, 200, 255]);
        }
        std::fs::write(d.join("c.ply"), bytes).unwrap();
        let cloud = open(&d.join("c.ply")).unwrap();
        assert_eq!(cloud.count, 10);

        assert_eq!(cloud.write_points_bin(&d.join("all.bin"), 99).unwrap(), 10);
        let all = points(&d.join("all.bin"));
        assert_eq!(all[7], (7.0, 0.5, -1.0, 7, 200, 255));

        assert_eq!(cloud.write_points_bin(&d.join("some.bin"), 4).unwrap(), 4);
        let xs: Vec<f64> = points(&d.join("some.bin")).iter().map(|p| p.0).collect();
        assert_eq!(xs, [2.0, 4.0, 7.0, 9.0], "spread through the file, not its first four");
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn ascii_float_colours_and_extra_properties() {
        let d = temp("ascii");
        let text = "ply\nformat ascii 1.0\ncomment made by hand\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float red\nproperty float green\nproperty float blue\nelement face 0\nproperty list uchar int vertex_indices\nend_header\n1 2 3 0 1.0 0.5 0\n4 5 nan 0 1 1 1\n7 8 9 0 0 0 2.0\n";
        std::fs::write(d.join("c.ply"), text).unwrap();
        let cloud = open(&d.join("c.ply")).unwrap();
        assert_eq!(cloud.write_points_bin(&d.join("p.bin"), 3).unwrap(), 2, "the point with no z is left out");
        assert_eq!(points(&d.join("p.bin")), [(1.0, 2.0, 3.0, 255, 128, 0), (7.0, 8.0, 9.0, 0, 0, 255)]);
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn what_is_not_a_point_cloud_says_why() {
        let d = temp("bad");
        let check = |text: &str, why: &str| {
            std::fs::write(d.join("c.ply"), text).unwrap();
            let e = open(&d.join("c.ply")).unwrap_err();
            assert!(e.contains(why), "{e}");
        };
        check("plyish\n", "does not start");
        check("ply\nformat binary_big_endian 1.0\nelement vertex 1\nend_header\n", "binary_big_endian");
        check("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nend_header\n", "no z");
        check("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\n", "does not end");
        let _ = std::fs::remove_dir_all(d);
    }
}
