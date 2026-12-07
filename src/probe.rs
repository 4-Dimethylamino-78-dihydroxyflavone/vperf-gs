//! Pixel size of a JPEG or PNG from its header, without decoding it.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

/// None for a format we do not read here, or a file that is not what its
/// first bytes say.
pub fn image_size(path: &Path) -> Option<(u64, u64)> {
    let mut r = BufReader::new(File::open(path).ok()?);
    let mut head = [0u8; 2];
    r.read_exact(&mut head).ok()?;
    match head {
        [0xFF, 0xD8] => jpeg(&mut r),
        [0x89, b'P'] => {
            // Signature (8), IHDR length and tag (8), then width and height.
            let mut b = [0u8; 22];
            r.read_exact(&mut b).ok()?;
            let be = |i: usize| u32::from_be_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) as u64;
            (&b[10..14] == b"IHDR").then(|| (be(14), be(18)))
        }
        _ => None,
    }
}

fn jpeg(r: &mut BufReader<File>) -> Option<(u64, u64)> {
    loop {
        let mut b = [0u8; 1];
        r.read_exact(&mut b).ok()?;
        if b[0] != 0xFF {
            return None;
        }
        // Any number of 0xFF fill bytes may precede a marker.
        while b[0] == 0xFF {
            r.read_exact(&mut b).ok()?;
        }
        let marker = b[0];
        if matches!(marker, 0x01 | 0xD0..=0xD8) {
            continue; // markers that carry no length
        }
        if matches!(marker, 0xD9 | 0xDA) {
            return None; // end of image, or pixel data with no frame header before it
        }
        let mut len = [0u8; 2];
        r.read_exact(&mut len).ok()?;
        let len = u16::from_be_bytes(len) as i64;
        // Every SOFn except the three C4/C8/CC that are not frame headers.
        if matches!(marker, 0xC0..=0xCF) && !matches!(marker, 0xC4 | 0xC8 | 0xCC) {
            let mut f = [0u8; 5];
            r.read_exact(&mut f).ok()?;
            let (h, w) = (u16::from_be_bytes([f[1], f[2]]), u16::from_be_bytes([f[3], f[4]]));
            return Some((w as u64, h as u64));
        }
        r.seek_relative(len - 2).ok()?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("vperf-gs-probe-{}-{name}", std::process::id()));
        std::fs::write(&p, bytes).unwrap();
        p
    }

    #[test]
    fn png() {
        let mut b = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 13, b'I', b'H', b'D', b'R'];
        b.extend([0, 0, 0x0F, 0xC0, 0, 0, 0x0B, 0xD0]);
        assert_eq!(image_size(&file("a.png", &b)), Some((4032, 3024)));
    }

    #[test]
    fn jpeg_with_an_app_segment_first() {
        let mut b = vec![0xFF, 0xD8, 0xFF, 0xE1, 0x00, 0x06, 1, 2, 3, 4];
        b.extend([0xFF, 0xFF, 0xC2, 0x00, 0x11, 8, 0x0B, 0xD0, 0x0F, 0xC0, 3]);
        assert_eq!(image_size(&file("a.jpg", &b)), Some((4032, 3024)));
    }

    #[test]
    fn other_bytes() {
        assert_eq!(image_size(&file("a.bin", b"II*\0rest")), None);
    }
}
