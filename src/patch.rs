//! Applies a unified diff the way `git apply` does, for the one that comes with
//! vperf-gs: a machine that only has the executable has no git. Strict: every
//! line of context must be where the diff says it is, to the byte, and nothing
//! is written before all of it has been worked out. Changes and new files
//! only, which is all that diff holds.

use std::path::{Component, Path, PathBuf};

/// One file of a diff, and what it becomes.
struct Change<'a> {
    path: &'a str,
    /// None for a new file.
    old: Option<Vec<u8>>,
    new: Vec<u8>,
}

/// Lines with their line ends, so one that has none stays that way.
fn lines(b: &[u8]) -> Vec<&[u8]> {
    b.split_inclusive(|c| *c == b'\n').collect()
}

/// "-12,3" or "+12" as (12, 3) or (12, 1).
fn range(s: &str, sign: char) -> Option<(usize, usize)> {
    let s = s.strip_prefix(sign)?;
    match s.split_once(',') {
        Some((a, n)) => Some((a.parse().ok()?, n.parse().ok()?)),
        None => Some((s.parse().ok()?, 1)),
    }
}

/// A path the diff may name: inside the folder it is applied to.
fn inside(root: &Path, rel: &str) -> Result<PathBuf, String> {
    let p = Path::new(rel);
    if rel.is_empty() || !p.components().all(|c| matches!(c, Component::Normal(_))) {
        return Err(format!("the patch names {rel}, which is not a file of the source"));
    }
    Ok(root.join(p))
}

fn work_out<'a>(diff: &'a str, read: &dyn Fn(&str) -> Result<Option<Vec<u8>>, String>) -> Result<Vec<Change<'a>>, String> {
    let all: Vec<&str> = diff.split_inclusive('\n').collect();
    let mut changes: Vec<Change> = Vec::new();
    let mut i = 0;
    while i < all.len() {
        // What git writes above a file's own two lines, and nothing else.
        let l = all[i].trim_end();
        if l.starts_with("diff --git ") || l.starts_with("index ") || l.starts_with("new file mode ") {
            i += 1;
            continue;
        }
        let bad = |i: usize, why: &str| format!("the patch cannot be read at line {}: {why}", i + 1);
        let from = l.strip_prefix("--- ").ok_or_else(|| bad(i, "no file starts there"))?;
        let to = all.get(i + 1).and_then(|l| l.trim_end().strip_prefix("+++ b/")).ok_or_else(|| bad(i + 1, "no new name"))?;
        i += 2;
        let old = match (from, read(to)?) {
            ("/dev/null", None) => None,
            ("/dev/null", Some(_)) => return Err(format!("the patch adds {to}, which is already there")),
            (f, Some(b)) if f.strip_prefix("a/") == Some(to) => Some(b),
            (f, None) if f.strip_prefix("a/") == Some(to) => return Err(format!("the patch changes {to}, which is not there")),
            _ => return Err(bad(i - 2, "the file changes its name")),
        };
        if changes.iter().any(|c| c.path == to) {
            return Err(format!("the patch has {to} twice"));
        }
        let have = lines(old.as_deref().unwrap_or_default());
        let (mut new, mut written, mut at): (Vec<u8>, usize, usize) = (Vec::new(), 0, 0);
        let mut hunks = 0;
        while let Some(h) = all.get(i).and_then(|l| l.strip_prefix("@@ ")) {
            let mut w = h.split(' ');
            let ((a, an), (b, bn)) = w
                .next()
                .and_then(|s| range(s, '-'))
                .zip(w.next().and_then(|s| range(s, '+')))
                .filter(|_| w.next().is_some_and(|s| s.trim_end() == "@@"))
                .ok_or_else(|| bad(i, "not a hunk"))?;
            let here = i + 1;
            let misfit = || format!("{to} is not the file the patch was made for (hunk at line {here} of the patch)");
            i += 1;
            // Up to the hunk, as it was. An empty side counts from the line before.
            let start = if an == 0 { a } else { a.wrapping_sub(1) };
            new.extend_from_slice(&have.get(at..start).ok_or_else(misfit)?.concat());
            written += start - at;
            at = start;
            if written != if bn == 0 { b } else { b.wrapping_sub(1) } {
                return Err(misfit());
            }
            let (mut gone, mut come) = (0, 0);
            while gone < an || come < bn {
                let l = all.get(i).ok_or_else(|| bad(i, "it ends in a hunk"))?;
                i += 1;
                // A line that ends its file without a line end is said to on the line after it.
                let bare = all.get(i).is_some_and(|n| n.starts_with("\\ "));
                i += usize::from(bare);
                let (sign, text) = l.split_at_checked(1).ok_or_else(|| bad(i, "not a line of a hunk"))?;
                let text = if bare { text.strip_suffix('\n').unwrap_or(text) } else { text }.as_bytes();
                if matches!(sign, " " | "-") {
                    if have.get(at) != Some(&text) {
                        return Err(misfit());
                    }
                    (at, gone) = (at + 1, gone + 1);
                }
                match sign {
                    " " | "+" => {
                        new.extend_from_slice(text);
                        (written, come) = (written + 1, come + 1);
                    }
                    "-" => {}
                    _ => return Err(bad(i - 1, "not a line of a hunk")),
                }
            }
            if (gone, come) != (an, bn) {
                return Err(bad(i, "a hunk is longer than it says"));
            }
            hunks += 1;
        }
        if hunks == 0 {
            return Err(bad(i, "a file with nothing to change"));
        }
        new.extend_from_slice(&have[at..].concat());
        changes.push(Change { path: to, old, new });
    }
    if changes.is_empty() {
        return Err("the patch is empty".into());
    }
    Ok(changes)
}

/// Apply `diff` to the files under `root`, all of it or none. Returns how many files it touched.
pub fn apply(diff: &str, root: &Path) -> Result<usize, String> {
    let read = |rel: &str| {
        let p = inside(root, rel)?;
        match std::fs::read(&p) {
            Ok(b) => Ok(Some(b)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(format!("cannot read {}: {e}", p.display())),
        }
    };
    let changes = work_out(diff, &read)?;
    for (n, c) in changes.iter().enumerate() {
        let p = inside(root, c.path)?;
        let made = p.parent().map_or(Ok(()), std::fs::create_dir_all).and_then(|()| std::fs::write(&p, &c.new));
        if let Err(e) = made {
            // Back to how it was, this one included.
            for c in &changes[..=n] {
                let p = root.join(c.path);
                let _ = match &c.old {
                    Some(b) => std::fs::write(&p, b),
                    None => std::fs::remove_file(&p),
                };
            }
            return Err(format!("cannot write {}: {e}", p.display()));
        }
    }
    Ok(changes.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIFF: &str = "diff --git a/a.txt b/a.txt\nindex 1..2 100644\n--- a/a.txt\n+++ b/a.txt\n@@ -2,3 +2,4 @@ one\n two\n-three\n+THREE\n+and more\n four\n@@ -7 +8 @@\n-seven\n\\ No newline at end of file\n+seven\ndiff --git a/new/n.txt b/new/n.txt\nnew file mode 100644\n--- /dev/null\n+++ b/new/n.txt\n@@ -0,0 +1,2 @@\n+x\n+\n";
    const OLD: &str = "one\ntwo\nthree\nfour\nfive\nsix\nseven";

    fn room(name: &str, a: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("vperf-gs-patch-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("a.txt"), a).unwrap();
        d
    }

    #[test]
    fn changes_files_and_adds_them() {
        let d = room("good", OLD);
        assert_eq!(apply(DIFF, &d).unwrap(), 2);
        assert_eq!(std::fs::read_to_string(d.join("a.txt")).unwrap(), "one\ntwo\nTHREE\nand more\nfour\nfive\nsix\nseven\n");
        assert_eq!(std::fs::read_to_string(d.join("new/n.txt")).unwrap(), "x\n\n");
        // A second time nothing fits any more, and nothing is touched.
        assert!(apply(DIFF, &d).is_err());
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn all_of_it_or_none() {
        // The second hunk does not fit, by one letter or by one line: the first is not written either.
        for other in [OLD.replace("seven", "Seven"), OLD.replace("five\n", "five\nfive\n"), OLD.replace('\n', "\r\n")] {
            let d = room("none", &other);
            assert!(apply(DIFF, &d).unwrap_err().contains("not the file"), "{other}");
            assert_eq!(std::fs::read_to_string(d.join("a.txt")).unwrap(), other);
            assert!(!d.join("new").exists());
            let _ = std::fs::remove_dir_all(d);
        }
    }

    #[test]
    fn stays_inside_and_takes_no_surprises() {
        let d = room("odd", OLD);
        for bad in ["../x", "/x", "C:/x", "a/../../x"] {
            assert!(apply(&DIFF.replace("new/n.txt", bad), &d).is_err(), "{bad}");
        }
        assert!(apply(&DIFF.replace("new file mode 100644", "deleted file mode 100644"), &d).is_err());
        assert!(apply(&DIFF[..DIFF.len() - 2], &d).is_err());
        assert!(apply("", &d).is_err());
        assert_eq!(std::fs::read_to_string(d.join("a.txt")).unwrap(), OLD);
        let _ = std::fs::remove_dir_all(d);
    }
}
