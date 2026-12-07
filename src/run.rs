//! Running stages. Every command is printed before it runs and written to
//! run.txt with its exit code and time, so a run can be repeated by hand.

use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub struct Runner {
    log: File,
}

fn quote(a: &OsStr) -> String {
    let s = a.to_string_lossy();
    if s.is_empty() || s.contains(' ') {
        format!("\"{s}\"")
    } else {
        s.into_owned()
    }
}

/// A child's stdout goes to our stderr: our own stdout carries only the answer.
fn to_stderr() -> Stdio {
    #[cfg(windows)]
    {
        use std::os::windows::io::AsHandle;
        std::io::stderr().as_handle().try_clone_to_owned().map(Stdio::from).unwrap_or_else(|_| Stdio::inherit())
    }
    #[cfg(unix)]
    {
        use std::os::fd::AsFd;
        std::io::stderr().as_fd().try_clone_to_owned().map(Stdio::from).unwrap_or_else(|_| Stdio::inherit())
    }
}

impl Runner {
    pub fn new(out_dir: &Path, header: &str) -> Result<Runner, String> {
        let path = out_dir.join("run.txt");
        let mut log = File::create(&path).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        let _ = writeln!(log, "vperf-gs {}  {}\n{header}", env!("CARGO_PKG_VERSION"), utc_now());
        Ok(Runner { log })
    }

    pub fn note(&mut self, line: &str) {
        let _ = writeln!(self.log, "{line}");
    }

    pub fn stage(
        &mut self,
        label: &str,
        program: &Path,
        args: &[OsString],
        cwd: &Path,
        env: &[(&'static str, OsString)],
    ) -> Result<f32, String> {
        let line = std::iter::once(program.as_os_str()).chain(args.iter().map(OsString::as_os_str)).map(quote).collect::<Vec<_>>().join(" ");
        say!("{label}");
        say!("$ {line}");
        let mut cmd = Command::new(program);
        cmd.args(args).current_dir(cwd).stdin(Stdio::null()).stdout(to_stderr());
        cmd.envs(env.iter().map(|(k, v)| (k, v)));
        let t0 = Instant::now();
        let status = cmd.status().map_err(|e| format!("{label}: could not start {}: {e}", program.display()))?;
        let secs = t0.elapsed().as_secs_f32();
        // A crash or a loader failure prints nothing of its own: always record how it ended.
        let code = status.code().map(|c| c.to_string()).unwrap_or_else(|| "killed".into());
        let set = env.iter().map(|(k, v)| format!("{k}={}", quote(v))).collect::<Vec<_>>().join(" ");
        let _ = writeln!(self.log, "\n[{label}]\ncd {}\nenv {set}\n$ {line}\nexit {code}  {secs:.1} s", quote(cwd.as_os_str()));
        if status.success() {
            Ok(secs)
        } else {
            Err(format!("{label} failed with exit code {code}"))
        }
    }
}

pub fn utc_now() -> String {
    let s = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let (y, m, d) = civil((s / 86_400) as i64);
    let r = s % 86_400;
    format!("{y:04}-{m:02}-{d:02} {:02}:{:02}:{:02} UTC", r / 3600, r % 3600 / 60, r % 60)
}

/// Days since 1970-01-01 to a calendar date (proleptic Gregorian).
fn civil(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calendar_dates() {
        assert_eq!(civil(0), (1970, 1, 1));
        assert_eq!(civil(19_782), (2024, 2, 29));
        assert_eq!(civil(20_794), (2026, 12, 7));
    }
}
