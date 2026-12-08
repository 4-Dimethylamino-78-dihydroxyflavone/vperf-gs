//! The report as JSON, for a caller that reads a brick's verdict instead of
//! its log. Written by hand: the shape is fixed and small.

use crate::intake::Scene;
use crate::lens::Lens;
use crate::ply::Cloud;
use std::path::Path;

pub struct Outcome<'a> {
    pub splat: &'a Path,
    pub splats: Option<u64>,
    pub seconds: f32,
    /// The trainer's held-out PSNR file, verbatim, when --holdout asked for one.
    pub psnr: Option<String>,
}

pub fn string(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn path(p: &Path) -> String {
    string(&p.to_string_lossy())
}

fn list(items: &[String]) -> String {
    format!("[{}]", items.iter().map(|s| string(s)).collect::<Vec<_>>().join(", "))
}

pub fn report(s: &Scene, divisor: u32, train: (u64, u64), budget: u64, seed: Option<(&Cloud, u64)>, outcome: Option<&Outcome>) -> String {
    let models = s.models.iter().map(|(n, c)| format!("{}: {c}", string(n))).collect::<Vec<_>>().join(", ");
    let shift = match s.lens {
        Lens::Negligible(px) | Lens::Distorted(Some(px)) => format!("{px:.3}"),
        _ => "null".into(),
    };
    let mut o = String::from("{\n");
    let mut field = |k: &str, v: String| o.push_str(&format!("  {}: {v},\n", string(k)));
    field("tool", string("vperf-gs"));
    field("version", string(env!("CARGO_PKG_VERSION")));
    field("dataset", path(&s.input));
    field("kind", string(s.kind.name()));
    field("model_dir", path(&s.model_dir));
    field("format", string(s.model.format.name()));
    field("image_dir", path(&s.image_dir));
    field("views", s.model.images.len().to_string());
    field("images_found", s.files.iter().flatten().count().to_string());
    field("cameras", s.cameras_used.to_string());
    field("camera_models", format!("{{{models}}}"));
    field("points", s.model.points.map(|n| n.to_string()).unwrap_or_else(|| "null".into()));
    field("dense_points", s.dense.as_ref().map(|c| c.count.to_string()).unwrap_or_else(|| "null".into()));
    field("depth_maps", s.depths.as_ref().map(|(_, n)| n.to_string()).unwrap_or_else(|| "null".into()));
    // The cloud the splats start from, when it is not the model's own points, and how many of it.
    field("seed_cloud", seed.map(|(c, _)| path(&c.path)).unwrap_or_else(|| "null".into()));
    field("seed_points", seed.map(|(_, n)| n).or(s.model.points).map(|n| n.to_string()).unwrap_or_else(|| "null".into()));
    field("size", format!("[{}, {}]", s.size.0, s.size.1));
    field("lens", string(s.lens.name()));
    field("lens_shift_px", shift);
    field("downsample", divisor.to_string());
    field("train_size", format!("[{}, {}]", train.0, train.1));
    field("max_splats", budget.to_string());
    field("notes", list(&s.notes));
    field("warnings", list(&s.warnings));
    field("errors", list(&s.errors));
    if let Some(r) = outcome {
        let splats = r.splats.map(|n| n.to_string()).unwrap_or_else(|| "null".into());
        let psnr = r.psnr.as_deref().map(str::trim).filter(|t| !t.is_empty()).unwrap_or("null");
        field("result", format!("{{\"splat\": {}, \"splats\": {splats}, \"seconds\": {:.1}, \"holdout\": {psnr}}}", path(r.splat), r.seconds));
    }
    o.push_str(&format!("  \"ok\": {}\n}}\n", s.errors.is_empty()));
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strings_are_escaped() {
        assert_eq!(string("C:\\a \"b\"\n"), "\"C:\\\\a \\\"b\\\"\\n\"");
    }
}
