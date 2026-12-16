//! A stall watch for the long GPU runs of the real export.
//!
//! A run that stops making progress (two runs of the routed decode mode sat
//! for 45 and 63 minutes inside one step, the Provider's own watchdog silent)
//! leaves a log that ends mid-run and says nothing about where the process
//! was. This watch is armed around one generation when
//! `MAGNETAR_QWEN4EXP_STALL_SECONDS` names a positive number of seconds: the
//! generation beats it at every step's logits, and when no beat arrives for
//! that long it prints what the process was doing, writes the same text next
//! to the report (`<report>.stall.txt`) and exits, so the job ends in minutes
//! with the evidence instead of hanging.
//!
//! What it reads is what Linux says about the process from outside the code
//! that is stuck: each thread's state, kernel wait channel and system call,
//! how many CPU ticks it spent over a short gap (a thread that spins in the
//! driver burns CPU, one blocked on a lock does not), the container's memory
//! events and pressure, the GPUs' utilization and, from the CUDA Provider, where each routed
//! decode server and the executor's node are, then the stack of every thread that is not an idle
//! reader of a pool (see `stacks`: the frames are captured without allocating, and are named
//! by the dynamic symbol they fall in or, for Rust code, by their offset in the module).

use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

/// How often the watch looks at the beats.
const POLL: Duration = Duration::from_secs(5);
/// The gap between the two samples of every thread's CPU ticks.
const SAMPLE_GAP: Duration = Duration::from_secs(3);
/// How long `nvidia-smi` is given before the dump goes on without it.
const GPU_QUERY: Duration = Duration::from_secs(15);
/// The exit code of a run the watch ended.
const EXIT_CODE: i32 = 86;

/// What the watch does when no beat arrived for `silent`: the label of the
/// generation, how long it was silent, how many beats it had received.
type OnStall = dyn Fn(&str, Duration, u64) + Send + Sync;

/// Armed for one generation; disarmed when dropped.
pub(crate) struct StallWatch {
    started: Instant,
    last_beat_millis: Arc<AtomicU64>,
    beats: Arc<AtomicU64>,
    finished: Arc<AtomicBool>,
}

impl StallWatch {
    /// A watch on the generation `label`, if the environment asks for one.
    pub(crate) fn arm(label: String) -> Option<Self> {
        let seconds = std::env::var("MAGNETAR_QWEN4EXP_STALL_SECONDS")
            .ok()?
            .trim()
            .parse::<u64>()
            .ok()
            .filter(|seconds| *seconds > 0)?;
        Some(Self::arm_with(
            label,
            Duration::from_secs(seconds),
            POLL,
            Arc::new(report_and_exit),
        ))
    }

    fn arm_with(label: String, limit: Duration, poll: Duration, on_stall: Arc<OnStall>) -> Self {
        let watch = Self {
            started: Instant::now(),
            last_beat_millis: Arc::new(AtomicU64::new(0)),
            beats: Arc::new(AtomicU64::new(0)),
            finished: Arc::new(AtomicBool::new(false)),
        };
        let started = watch.started;
        let last = Arc::clone(&watch.last_beat_millis);
        let beats = Arc::clone(&watch.beats);
        let finished = Arc::clone(&watch.finished);
        std::thread::Builder::new()
            .name("stall-watch".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(poll);
                    if finished.load(Ordering::Acquire) {
                        return;
                    }
                    let now = started.elapsed();
                    let silent =
                        now.saturating_sub(Duration::from_millis(last.load(Ordering::Acquire)));
                    if silent >= limit {
                        on_stall(&label, silent, beats.load(Ordering::Acquire));
                        return;
                    }
                }
            })
            .expect("the stall watch's thread starts");
        watch
    }

    /// The generation made progress.
    pub(crate) fn beat(&self) {
        self.last_beat_millis.store(
            u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX),
            Ordering::Release,
        );
        self.beats.fetch_add(1, Ordering::AcqRel);
    }
}

impl Drop for StallWatch {
    fn drop(&mut self) {
        self.finished.store(true, Ordering::Release);
    }
}

/// One thread of this process as Linux describes it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ThreadRow {
    tid: String,
    name: String,
    state: char,
    /// User plus system CPU ticks since the thread started.
    ticks: u64,
}

/// Parses a `/proc/<pid>/task/<tid>/stat` line: the name sits between the
/// first `(` and the last `)` and may itself contain spaces and brackets.
fn parse_stat(tid: &str, line: &str) -> Option<ThreadRow> {
    let open = line.find('(')?;
    let close = line.rfind(')')?;
    if close <= open {
        return None;
    }
    let after: Vec<&str> = line.get(close + 1..)?.split_whitespace().collect();
    // After the name: state is the first field, utime and stime the 12th and
    // 13th (fields 14 and 15 of the whole line).
    let state = after.first()?.chars().next()?;
    let utime = after.get(11)?.parse::<u64>().ok()?;
    let stime = after.get(12)?.parse::<u64>().ok()?;
    Some(ThreadRow {
        tid: tid.to_string(),
        name: line.get(open + 1..close)?.to_string(),
        state,
        ticks: utime + stime,
    })
}

fn thread_rows() -> Vec<ThreadRow> {
    let Ok(entries) = std::fs::read_dir("/proc/self/task") else {
        return Vec::new();
    };
    let mut rows: Vec<ThreadRow> = entries
        .flatten()
        .filter_map(|entry| {
            let tid = entry.file_name().to_string_lossy().into_owned();
            let line = std::fs::read_to_string(entry.path().join("stat")).ok()?;
            parse_stat(&tid, &line)
        })
        .collect();
    rows.sort_by(|a, b| a.tid.len().cmp(&b.tid.len()).then(a.tid.cmp(&b.tid)));
    rows
}

fn thread_file(tid: &str, file: &str) -> String {
    std::fs::read_to_string(format!("/proc/self/task/{tid}/{file}"))
        .map(|text| text.trim().to_string())
        .unwrap_or_else(|error| format!("({error})"))
}

fn read_or_note(path: &str) -> String {
    match std::fs::read_to_string(path) {
        Ok(text) => text.trim().to_string(),
        Err(error) => format!("({path}: {error})"),
    }
}

/// `nvidia-smi`'s view of every GPU, or why there is none; never waits
/// longer than [`GPU_QUERY`], since a stuck driver can stall the tool too.
fn gpu_utilization() -> String {
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        let output = std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=index,utilization.gpu,utilization.memory,memory.used,clocks.sm",
                "--format=csv,noheader",
            ])
            .output();
        let _ = sender.send(output);
    });
    match receiver.recv_timeout(GPU_QUERY) {
        Ok(Ok(output)) => String::from_utf8_lossy(&output.stdout).trim().to_string(),
        Ok(Err(error)) => format!("(nvidia-smi: {error})"),
        Err(_) => format!("(nvidia-smi did not answer in {} s)", GPU_QUERY.as_secs()),
    }
}

/// Whether this build can capture thread stacks; the dump says so when it cannot.
const HAS_STACKS: bool = cfg!(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
));

/// What a thread-stack capture needs from the C library (the harness is a test crate that links
/// it already): a handler for `SIGUSR2` that records the stack of the thread it interrupts, and
/// `tgkill` to ask each thread for it. Linux on x86-64 with glibc only; elsewhere the dump has no
/// stacks.
///
/// The handler runs on a thread that may be anywhere, inside the allocator included, so it takes
/// no lock and allocates nothing: it claims a slot of a table made beforehand and has glibc's
/// `backtrace` write the return addresses there. That call is not strictly async-signal-safe (the
/// unwinder reads the loader's list of modules under a lock), so it is warmed up first, outside
/// any handler, and a thread that never answers costs only its own stack: the collector waits a
/// bounded time and the dump's abort timer ends the process. The names are made afterwards, by the
/// thread that formats the dump.
#[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
mod stacks {
    use std::ffi::{CStr, c_char, c_int, c_void};
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    /// Frames kept per thread, and threads that can answer at once.
    const FRAMES: usize = 64;
    const SLOTS: usize = 256;
    /// The handler's own frame and the signal return stub come first in what `backtrace` gives.
    const HANDLER_FRAMES: usize = 2;

    /// One thread's answer. `done` is the number of frames plus one, written last: 0 means the
    /// handler has not finished.
    struct Slot {
        tid: AtomicI64,
        done: AtomicUsize,
        frames: [AtomicUsize; FRAMES],
    }

    struct Table {
        next: AtomicUsize,
        slots: Box<[Slot]>,
    }

    impl Table {
        fn new() -> Self {
            Self {
                next: AtomicUsize::new(0),
                slots: std::iter::repeat_with(|| Slot {
                    tid: AtomicI64::new(0),
                    done: AtomicUsize::new(0),
                    frames: std::array::from_fn(|_| AtomicUsize::new(0)),
                })
                .take(SLOTS)
                .collect(),
            }
        }

        fn clear(&self) {
            self.next.store(0, Ordering::SeqCst);
            for slot in &self.slots {
                slot.done.store(0, Ordering::SeqCst);
            }
        }

        fn answered(&self) -> usize {
            let claimed = self.next.load(Ordering::Acquire).min(SLOTS);
            self.slots[..claimed]
                .iter()
                .filter(|slot| slot.done.load(Ordering::Acquire) != 0)
                .count()
        }
    }

    /// Made before the handler is installed: the handler only reads it.
    static TABLE: OnceLock<Table> = OnceLock::new();

    #[repr(C)]
    struct DlInfo {
        file: *const c_char,
        base: *mut c_void,
        symbol: *const c_char,
        address: *mut c_void,
    }

    unsafe extern "C" {
        fn signal(signal: i32, handler: usize) -> usize;
        fn syscall(number: i64, ...) -> i64;
        fn getpid() -> i32;
        fn backtrace(buffer: *mut *mut c_void, size: c_int) -> c_int;
        fn dladdr(address: *const c_void, info: *mut DlInfo) -> c_int;
    }
    const SIGUSR2: i64 = 12;
    const SYS_GETTID: i64 = 186;
    const SYS_TGKILL: i64 = 234;

    extern "C" fn capture(_signal: i32) {
        let Some(table) = TABLE.get() else { return };
        let index = table.next.fetch_add(1, Ordering::AcqRel);
        let Some(slot) = table.slots.get(index) else {
            return;
        };
        let mut buffer = [std::ptr::null_mut::<c_void>(); FRAMES];
        // SAFETY: `buffer` has room for `FRAMES` pointers, which is the size given.
        let found = unsafe { backtrace(buffer.as_mut_ptr(), FRAMES as c_int) };
        let found = usize::try_from(found).unwrap_or(0).min(FRAMES);
        for (cell, frame) in slot.frames.iter().zip(&buffer[..found]) {
            cell.store(*frame as usize, Ordering::Relaxed);
        }
        // SAFETY: `gettid` takes no argument and cannot fail.
        slot.tid
            .store(unsafe { syscall(SYS_GETTID) }, Ordering::Relaxed);
        slot.done.store(found + 1, Ordering::Release);
    }

    /// `symbol+0xoffset (module)` for a frame inside a module that exports the symbol (the C
    /// library, the driver), `module+0xoffset` otherwise (the Rust code of this binary, which
    /// exports none): the second form resolves with `addr2line -f -C -e <module> 0xoffset`.
    fn describe(frame: usize) -> String {
        let mut info = DlInfo {
            file: std::ptr::null(),
            base: std::ptr::null_mut(),
            symbol: std::ptr::null(),
            address: std::ptr::null_mut(),
        };
        // A return address points after the call: look the call up.
        let call = frame.saturating_sub(1);
        // SAFETY: `dladdr` fills `info` and gives back 0 when it finds no module; the strings it
        // points to belong to the loaded module and are read at once.
        if unsafe { dladdr(call as *const c_void, &mut info) } == 0 {
            return format!("{frame:#x}");
        }
        let text = |pointer: *const c_char| {
            // SAFETY: not null, and a C string of the module's, which stays loaded.
            (!pointer.is_null()).then(|| unsafe { CStr::from_ptr(pointer) }.to_string_lossy())
        };
        let module = text(info.file).map_or_else(
            || "?".to_string(),
            |path| path.rsplit('/').next().unwrap_or("?").to_string(),
        );
        match text(info.symbol) {
            Some(symbol) => format!(
                "{symbol}+{:#x} ({module})",
                frame.saturating_sub(info.address as usize)
            ),
            None => format!("{module}+{:#x}", frame.saturating_sub(info.base as usize)),
        }
    }

    /// Asks each of `tids` for its stack and gives what came back within `wait`, formatted.
    pub(super) fn of_threads(tids: &[i64], wait: Duration) -> Vec<(i64, String)> {
        let table = TABLE.get_or_init(Table::new);
        table.clear();
        // The first call may load the unwinder's library: do it here, not in a handler.
        let mut warm = [std::ptr::null_mut::<c_void>(); 4];
        // SAFETY: `warm` has room for the four pointers asked for.
        unsafe { backtrace(warm.as_mut_ptr(), 4) };
        // SAFETY: installs a handler with the C signature `signal` expects. It stays installed: a
        // thread that answers late must not meet the default action of the signal, which ends the
        // process.
        unsafe { signal(SIGUSR2 as i32, capture as extern "C" fn(i32) as usize) };
        // SAFETY: `getpid` takes no argument and cannot fail.
        let pid = i64::from(unsafe { getpid() });
        for &tid in tids {
            // SAFETY: a signal to a thread of this process; a thread that has ended is an error
            // the call reports and nothing else.
            unsafe { syscall(SYS_TGKILL, pid, tid, SIGUSR2) };
        }
        let deadline = Instant::now() + wait;
        while table.answered() < tids.len() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
        }
        let claimed = table.next.load(Ordering::Acquire).min(SLOTS);
        table.slots[..claimed]
            .iter()
            .filter_map(|slot| {
                let done = slot.done.load(Ordering::Acquire);
                (done != 0).then(|| {
                    let frames = (0..done - 1)
                        .map(|index| slot.frames[index].load(Ordering::Relaxed))
                        .skip(HANDLER_FRAMES)
                        .enumerate()
                        .map(|(position, frame)| format!("{position:>4}: {}", describe(frame)))
                        .collect::<Vec<_>>()
                        .join("\n");
                    (slot.tid.load(Ordering::Relaxed), frames)
                })
            })
            .collect()
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu")))]
mod stacks {
    use std::time::Duration;

    pub(super) fn of_threads(_tids: &[i64], _wait: Duration) -> Vec<(i64, String)> {
        Vec::new()
    }
}

/// Runs `ask` on a thread of its own and gives its answer, or `unanswered` if it has not come
/// within `wait`: a driver call can wait for ever on a lock a stuck call holds, and the dump
/// must go on without it.
fn within<T: Send + 'static>(
    wait: Duration,
    unanswered: String,
    ask: impl FnOnce() -> T + Send + 'static,
) -> Result<T, String> {
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = sender.send(ask());
    });
    receiver.recv_timeout(wait).map_err(|_| unanswered)
}

/// A frame line worth keeping out of a stack that is mostly the runtime's own start-up.
fn is_noise(line: &str) -> bool {
    line.contains("std::sys::backtrace")
        || line.contains("std::rt::")
        || line.contains("core::ops::function")
        || line.contains("std::thread::Builder")
        || line.contains("__rust_begin_short_backtrace")
        || line.contains("stall_watch::stacks")
}

/// The dump, section by section: each is printed as soon as it is read, since a later one can be
/// the one that never answers. Every thread's state, wait channel and system call with the CPU
/// ticks it spent over [`SAMPLE_GAP`], the routed servers' state, the container's memory events,
/// the GPUs, and the stack of every thread that is not an idle reader of a pool.
fn stall_report(label: &str, silent: Duration, beats: u64) -> String {
    stall_report_of(label, silent, beats, None)
}

/// [`stall_report`], with the stacks asked of the threads whose name starts with `only` when it
/// is given: a test signals threads it parked itself, not the ones other tests are running.
fn stall_report_of(label: &str, silent: Duration, beats: u64, only: Option<&str>) -> String {
    let mut text = String::new();
    let mut section = |part: String| {
        eprintln!("{part}");
        text.push_str(&part);
        text.push('\n');
    };
    let before = thread_rows();
    std::thread::sleep(SAMPLE_GAP);
    let after = thread_rows();
    let mut table = String::new();
    let _ = writeln!(
        table,
        "STALL: no progress for {} s while {label} ({beats} steps seen); pid {}",
        silent.as_secs(),
        std::process::id()
    );
    let _ = writeln!(
        table,
        "threads ({} s apart); ticks are 10 ms of CPU, state R running, S sleeping, D waiting on I/O:",
        SAMPLE_GAP.as_secs()
    );
    let _ = writeln!(
        table,
        "| tid | name | state | ticks in the gap | wait channel | system call |"
    );
    let _ = writeln!(table, "| --- | --- | --- | ---: | --- | --- |");
    for row in &after {
        let gap = before
            .iter()
            .find(|earlier| earlier.tid == row.tid)
            .map_or(row.ticks, |earlier| row.ticks.saturating_sub(earlier.ticks));
        let syscall = thread_file(&row.tid, "syscall");
        let _ = writeln!(
            table,
            "| {} | {} | {} | {} | {} | {} |",
            row.tid,
            row.name,
            row.state,
            gap,
            thread_file(&row.tid, "wchan"),
            syscall.chars().take(48).collect::<String>()
        );
    }
    section(table.trim_end().to_string());

    let routed = within(
        Duration::from_secs(10),
        "(the Provider did not answer in 10 s)".to_string(),
        magnetar_provider_cuda::routed_debug_states,
    );
    let mut servers = String::new();
    match routed {
        Ok(states) if states.is_empty() => servers.push_str("routed servers: none alive"),
        Ok(states) => {
            for (index, state) in states.iter().enumerate() {
                let _ = writeln!(servers, "routed server {index}: {state}");
            }
        }
        Err(note) => servers.push_str(&format!("routed servers: {note}")),
    }
    section(servers.trim_end().to_string());

    let mut container = String::new();
    let _ = writeln!(
        container,
        "memory.events: {}",
        read_or_note("/sys/fs/cgroup/memory.events").replace('\n', ", ")
    );
    let _ = writeln!(
        container,
        "memory.pressure: {}",
        read_or_note("/sys/fs/cgroup/memory.pressure").replace('\n', " | ")
    );
    let _ = writeln!(
        container,
        "io.pressure: {}",
        read_or_note("/sys/fs/cgroup/io.pressure").replace('\n', " | ")
    );
    let _ = writeln!(
        container,
        "cgroup.events: {}",
        read_or_note("/sys/fs/cgroup/cgroup.events").replace('\n', ", ")
    );
    let _ = write!(
        container,
        "GPUs (index, GPU %, memory %, MiB used, SM MHz): {}",
        gpu_utilization().replace('\n', " | ")
    );
    section(container);

    // One thread of each pool of idle readers is enough: they are all in the same place.
    let mut seen_pools: Vec<String> = Vec::new();
    let wanted: Vec<&ThreadRow> = after
        .iter()
        .filter(|row| {
            if let Some(prefix) = only {
                return row.name.starts_with(prefix);
            }
            let pool = ["magnetar-expert", "magnetar-gguf-r", "cuda0000"]
                .iter()
                .find(|prefix| row.name.starts_with(**prefix));
            match pool {
                Some(prefix) if seen_pools.iter().any(|seen| seen == prefix) => false,
                Some(prefix) => {
                    seen_pools.push((*prefix).to_string());
                    true
                }
                None => row.name != "stall-watch",
            }
        })
        .collect();
    let tids: Vec<i64> = wanted
        .iter()
        .filter_map(|row| row.tid.parse::<i64>().ok())
        .collect();
    let names: std::collections::HashMap<i64, String> = wanted
        .iter()
        .filter_map(|row| Some((row.tid.parse::<i64>().ok()?, row.name.clone())))
        .collect();
    match within(
        Duration::from_secs(60),
        "(the stacks were not formatted in 60 s)".to_string(),
        move || stacks::of_threads(&tids, Duration::from_secs(15)),
    ) {
        Ok(found) if found.is_empty() => {
            section(if HAS_STACKS {
                "stacks: no thread answered the signal".to_string()
            } else {
                "stacks: not captured on this platform (Linux, x86-64, glibc only)".to_string()
            });
        }
        Ok(mut found) => {
            section(
                "stacks, innermost frame first: `symbol+offset (module)`, or `module+0xoffset` where \
                 the module exports no symbol (resolve with `addr2line -f -C -e <module> 0xoffset`)"
                    .to_string(),
            );
            found.sort_by_key(|(tid, _)| *tid);
            for (tid, stack) in found {
                let name = names.get(&tid).map_or("?", String::as_str);
                let frames: Vec<&str> = stack
                    .lines()
                    .filter(|line| !is_noise(line))
                    .take(60)
                    .collect();
                section(format!("stack of {tid} ({name}):\n{}", frames.join("\n")));
            }
        }
        Err(note) => section(format!("stacks: {note}")),
    }
    text
}

/// Prints the dump, keeps a copy beside the report, and ends the process.
fn report_and_exit(label: &str, silent: Duration, beats: u64) {
    // Whatever in the dump waits for ever, the process ends: this timer is the first thing started.
    std::thread::spawn(|| {
        std::thread::sleep(Duration::from_secs(180));
        eprintln!("STALL: the dump did not end in 180 s; the process is aborted");
        std::process::abort();
    });
    let text = stall_report(label, silent, beats);
    if let Some(path) = std::env::var_os("MAGNETAR_QWEN4EXP_REPORT") {
        let mut copy = std::path::PathBuf::from(path).into_os_string();
        copy.push(".stall.txt");
        let _ = std::fs::write(copy, &text);
    }
    // `exit` runs the CUDA driver's teardown, which can itself wait on the stuck work: the timer
    // above ends the process if it does.
    std::process::exit(EXIT_CODE);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thread_name_with_spaces_and_brackets_is_read_whole() {
        let line = "4242 (my (odd) name) S 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17";
        let row = parse_stat("4242", line).expect("the line parses");
        assert_eq!(row.name, "my (odd) name");
        assert_eq!(row.state, 'S');
        // utime is the 12th field after the name (11), stime the 13th (12).
        assert_eq!(row.ticks, 11 + 12);
    }

    #[test]
    fn a_short_or_broken_line_is_refused() {
        assert_eq!(parse_stat("1", "1 (x) S 1 2"), None);
        assert_eq!(parse_stat("1", "no name here"), None);
        assert_eq!(parse_stat("1", "1 )x( S"), None);
    }

    #[test]
    fn a_watch_without_the_environment_is_not_armed() {
        // The variable is not set by the test environment.
        if std::env::var_os("MAGNETAR_QWEN4EXP_STALL_SECONDS").is_none() {
            assert!(StallWatch::arm("a test".into()).is_none());
        }
    }

    #[test]
    fn a_silent_generation_is_reported_once_with_its_label() {
        let fired = Arc::new(AtomicU64::new(0));
        let seen = Arc::new(std::sync::Mutex::new(String::new()));
        let (counter, label) = (Arc::clone(&fired), Arc::clone(&seen));
        let _watch = StallWatch::arm_with(
            "question 2".into(),
            Duration::from_millis(150),
            Duration::from_millis(20),
            Arc::new(move |name, silent, beats| {
                counter.fetch_add(1, Ordering::SeqCst);
                *label.lock().expect("the label lock") =
                    format!("{name}/{beats}/{}", silent.as_millis() >= 150);
            }),
        );
        std::thread::sleep(Duration::from_millis(700));
        assert_eq!(fired.load(Ordering::SeqCst), 1, "it fires once, then stops");
        assert_eq!(*seen.lock().expect("the label lock"), "question 2/0/true");
    }

    #[test]
    fn a_generation_that_keeps_beating_or_has_ended_is_never_reported() {
        let fired = Arc::new(AtomicU64::new(0));
        let counter = Arc::clone(&fired);
        let watch = StallWatch::arm_with(
            "question 3".into(),
            Duration::from_millis(250),
            Duration::from_millis(20),
            Arc::new(move |_, _, _| {
                counter.fetch_add(1, Ordering::SeqCst);
            }),
        );
        for _ in 0..12 {
            std::thread::sleep(Duration::from_millis(50));
            watch.beat();
        }
        assert_eq!(watch.beats.load(Ordering::SeqCst), 12);
        drop(watch);
        std::thread::sleep(Duration::from_millis(500));
        assert_eq!(fired.load(Ordering::SeqCst), 0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_dump_names_the_generation_every_thread_and_the_container() {
        // No stack is asked of the threads other tests run: the stacks have their own test.
        let text = stall_report_of(
            "question 2",
            Duration::from_secs(7),
            3,
            Some("no-such-thread"),
        );
        println!("{text}");
        assert!(text.contains("STALL: no progress for 7 s while question 2 (3 steps seen)"));
        assert!(
            text.contains("| tid | name | state | ticks in the gap | wait channel | system call |")
        );
        assert!(text.contains("memory.events:"));
        assert!(text.contains("GPUs (index, GPU %, memory %, MiB used, SM MHz):"));
        assert!(text.contains("routed servers: none alive"), "{text}");
        // The test thread running this very function is one of the rows.
        let own = std::thread::current();
        let name = own.name().unwrap_or_default();
        assert!(name.is_empty() || text.contains(&name.chars().take(15).collect::<String>()));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn this_process_threads_are_listed_with_a_state() {
        let rows = thread_rows();
        assert!(!rows.is_empty());
        assert!(
            rows.iter().all(|row| "RSDTtZXIPW".contains(row.state)),
            "{rows:?}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_stack_of_a_parked_thread_is_captured_or_the_platform_says_it_cannot() {
        // Threads of this test's own, parked where a signal cannot land in the allocator.
        let (release, parked) = mpsc::channel::<()>();
        let parked = Arc::new(std::sync::Mutex::new(parked));
        let threads: Vec<_> = (0..2)
            .map(|index| {
                let parked = Arc::clone(&parked);
                std::thread::Builder::new()
                    .name(format!("stall-parked-{index}"))
                    .spawn(move || {
                        let _ = parked.lock().expect("the parked lock").recv();
                    })
                    .expect("a parked thread")
            })
            .collect();
        std::thread::sleep(Duration::from_millis(300));
        let text = stall_report_of(
            "question 2",
            Duration::from_secs(7),
            3,
            Some("stall-parked"),
        );
        println!("{text}");
        drop(release);
        for thread in threads {
            thread.join().expect("the parked thread ends");
        }
        if HAS_STACKS {
            assert!(text.contains("stacks, innermost frame first"), "{text}");
            assert!(
                text.contains("(stall-parked-0):") || text.contains("(stall-parked-1):"),
                "{text}"
            );
            // A thread asleep in a lock is in the C library's futex call, which has a name.
            assert!(
                text.contains("(libc.so.6)") || text.contains("futex"),
                "{text}"
            );
        } else {
            assert!(
                text.contains("stacks: not captured on this platform"),
                "{text}"
            );
            assert!(!text.contains("stack of "), "{text}");
        }
    }
}
