//! How much memory the system can still hand out, and roughly how much a run
//! will ask for. On Windows video memory is charged against the same commit
//! limit as ordinary memory, so a machine with a free GPU and a full page
//! file fails inside the trainer with nothing more than "Vulkan returned a
//! failure". This is here to say so before the run instead.

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// What the system can still commit to a new process, in bytes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Free {
    /// Free under the commit limit as it stands.
    pub now: u64,
    /// What the limit can still rise by: a page file below its configured
    /// maximum grows when commit runs out, so a run can be given more than
    /// `now`. Zero where the system sets the size itself, which tells nothing.
    pub growth: u64,
}

impl Free {
    pub fn total(self) -> u64 {
        self.now + self.growth
    }
}

/// The largest the page files may grow to, in bytes, from the registry's
/// PagingFiles value: a path, an initial size and a maximum size in MB for each.
#[cfg(windows)]
fn page_file_maximum() -> Option<u64> {
    #[link(name = "advapi32")]
    extern "system" {
        fn RegGetValueW(key: isize, subkey: *const u16, value: *const u16, flags: u32, kind: *mut u32, data: *mut u16, bytes: *mut u32) -> i32;
    }
    const HKEY_LOCAL_MACHINE: isize = 0x8000_0002u32 as i32 as isize;
    const RRF_RT_REG_MULTI_SZ: u32 = 0x20;
    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let (subkey, value) = (wide("SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Memory Management"), wide("PagingFiles"));
    let mut data = vec![0u16; 2048];
    let mut bytes = (data.len() * 2) as u32;
    let status = unsafe { RegGetValueW(HKEY_LOCAL_MACHINE, subkey.as_ptr(), value.as_ptr(), RRF_RT_REG_MULTI_SZ, std::ptr::null_mut(), data.as_mut_ptr(), &mut bytes) };
    (status == 0).then(|| paging_files_maximum(&String::from_utf16_lossy(&data[..bytes as usize / 2]))).flatten()
}

/// The sum of the maximum sizes in a PagingFiles value, or None when any of
/// its files is left to the system to size (no figures, or zeros).
#[cfg(any(windows, test))]
fn paging_files_maximum(value: &str) -> Option<u64> {
    let mut sum = 0u64;
    for entry in value.split('\0').map(str::trim).filter(|e| !e.is_empty()) {
        let megabytes: u64 = entry.rsplit(' ').next()?.parse().ok().filter(|mb| *mb > 0)?;
        sum += megabytes * 1024 * 1024;
    }
    (sum > 0).then_some(sum)
}

/// None where there is no cheap way to ask.
#[cfg(windows)]
pub fn available() -> Option<Free> {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut m: MemoryStatusEx = unsafe { std::mem::zeroed() };
    m.length = std::mem::size_of::<MemoryStatusEx>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return None;
    }
    // total_page_file is the commit limit: memory plus the page files as they are now.
    let page_files = m.total_page_file.saturating_sub(m.total_phys);
    let growth = page_file_maximum().map_or(0, |most| most.saturating_sub(page_files));
    // avail_page_file is the commit this process could still be given.
    Some(Free { now: m.avail_page_file, growth })
}

#[cfg(target_os = "linux")]
pub fn available() -> Option<Free> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb: u64 = text.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?.trim().trim_end_matches("kB").trim().parse().ok()?;
    Some(Free { now: kb * 1024, growth: 0 })
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn available() -> Option<Free> {
    None
}

/// A rough figure for the trainer's peak commit, in GiB: its own process, the
/// GPU buffers it plans (charged to commit on Windows), and the training
/// images, which it keeps on the host twice over (float RGB for every view,
/// packed RGBA for the views it trains on) with more in flight while loading.
/// Holding views out of training changes it by under 0.1 GiB.
///
/// Fitted to one machine (RTX 4060 Ti, Windows). Peak process commit measured
/// by bench/sweep.py, and what this returns:
///
/// | views | splats | size      | sort pairs | measured | here |
/// |-------|--------|-----------|------------|----------|------|
/// | 56    | 0.5 M  | 1008x756  | default    | 3.5      | 3.9  |
/// | 56    | 2.6 M  | 1008x756  | default    | 5.1      | 5.6  |
/// | 55    | 2.6 M  | 1355x982  | 48 M       | 6.9      | 7.3  |
/// | 55    | 2.6 M  | 2033x1473 | default    | 7.8      | 8.3  |
/// | 55    | 2.6 M  | 2033x1473 | 48 M       | 8.8      | 9.4  |
/// | 55    | 4 M, quality | 2033x1473 | 48 M | 11.0     | 12.3 |
/// | 55    | 2.6 M  | 2711x1965 | 80 M       | 13.2     | 13.3 |
/// | 55    | 2.6 M  | 4067x2947 | default    | 19.0     | 19.2 |
/// | 463   | 2.6 M  | 756x504   | default    | 7.0      | 7.5  |
pub fn estimate_gib(budget: u64, preset: &str, size: (u64, u64), views: usize, sort_pairs: Option<u64>) -> f64 {
    let per_million = match preset {
        "ultrafast" | "balanced" => 0.78,
        // SH degree 3 carries 45 floats a splat where degree 2 carries 24.
        _ => 1.2,
    };
    let splats = budget as f64 / 1e6;
    let pixels = (size.0 * size.1) as f64;
    // A sort pair costs 36 bytes; the trainer's own capacity is in the base figure.
    let sort = sort_pairs.map_or(0.0, |p| p.saturating_sub(16_776_960) as f64 * 36.0 / GIB);
    let gpu = 0.63 + splats * per_million + pixels * 90.0 / GIB + sort;
    // 16 bytes a pixel a view at rest (float RGB and packed RGBA), and while
    // they load the decode threads hold about 17 views' worth more in flight.
    let host = 1.75 + pixels * 16.0 * (views as f64 + 17.0) / GIB;
    (gpu + host) * 1.05
}

pub fn gib(bytes: u64) -> f64 {
    bytes as f64 / GIB
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_measured_cases_come_out_near_what_was_measured() {
        let near = |got: f64, measured: f64| assert!((measured * 0.97..measured * 1.15).contains(&got), "{got} for {measured}");
        near(estimate_gib(500_000, "balanced", (1008, 756), 56, None), 3.47);
        near(estimate_gib(2_600_000, "balanced", (1008, 756), 56, None), 5.10);
        near(estimate_gib(2_600_000, "balanced", (2033, 1473), 55, None), 7.76);
        near(estimate_gib(2_600_000, "balanced", (2033, 1473), 55, Some(48_000_000)), 8.79);
        near(estimate_gib(4_000_000, "quality", (2033, 1473), 55, Some(48_000_000)), 11.02);
        near(estimate_gib(2_600_000, "balanced", (2711, 1965), 55, Some(80_000_000)), 13.15);
        near(estimate_gib(2_600_000, "balanced", (4067, 2947), 55, None), 19.04);
        // Many views of small images: the views held at rest are what counts.
        near(estimate_gib(2_600_000, "balanced", (756, 504), 463, None), 7.00);
    }

    #[test]
    fn the_system_answers_where_it_can() {
        if cfg!(any(windows, target_os = "linux")) {
            assert!(available().is_some_and(|f| f.now > 0));
        }
    }

    #[test]
    fn the_page_file_maximum_is_read_only_where_one_is_set() {
        let mb = 1024 * 1024;
        assert_eq!(paging_files_maximum("c:\\pagefile.sys 2024 50168\0\0"), Some(50168 * mb));
        assert_eq!(paging_files_maximum("c:\\pagefile.sys 1024 4096\0d:\\pagefile.sys 1024 8192\0\0"), Some(12288 * mb));
        // Sized by the system: nothing to go by.
        assert_eq!(paging_files_maximum("?:\\pagefile.sys\0\0"), None);
        assert_eq!(paging_files_maximum("c:\\pagefile.sys 0 0\0\0"), None);
        assert_eq!(paging_files_maximum(""), None);
    }
}
