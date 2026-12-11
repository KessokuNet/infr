//! Per-span timeline recording for `INFR_PROF_TRACE` (Chrome Trace Event Format, `"ph":"X"`
//! slices). The exit report aggregates; this keeps the SEQUENCE, which is what makes gaps and
//! per-token shapes visible (open the file in ui.perfetto.dev or `chrome://tracing`).
//!
//! Hot path: [`crate::Guard`]'s drop pushes a 24-byte [`Event`] into the calling thread's buffer.
//! A thread hands its buffer to the shared vector when it reaches [`FLUSH_EVENTS`] or when its
//! outermost span closes, so memory stays bounded by one span's worth of events per thread and
//! the tail is written even though other threads' TLS cannot be reached at exit.
//!
//! Cost when `INFR_PROF_TRACE` is unset: one relaxed load per span drop. Nothing is allocated.

use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard};

/// One completed span. `ts_ns` is relative to the process-wide profiling epoch, so the file is
/// small and no subtraction is needed at write time.
pub(crate) struct Event {
    pub tid: u32,
    pub site: u32,
    pub ts_ns: u64,
    pub dur_ns: u64,
}

/// Worst-case retained events (24 B each + vector slack). Past it the OLDEST half is dropped: a
/// long run keeps what you were looking at, not the warmup.
const MAX_EVENTS: usize = 1_500_000;

/// Per-thread buffer size that hands off to the shared vector mid-span.
pub(crate) const FLUSH_EVENTS: usize = 8192;

/// Spans shorter than this are not recorded. Instrumentation covers every function, so the
/// sub-microsecond majority would be most of the events (and most of the file) while telling
/// nothing the aggregate report does not. 5 µs is above dispatch bookkeeping and below a real
/// kernel.
pub(crate) const MIN_NS: u64 = 5_000;

static ENABLED: AtomicBool = AtomicBool::new(false);
static EVENTS: Mutex<Vec<Event>> = Mutex::new(Vec::new());
static TRACE_OUT: Mutex<Option<String>> = Mutex::new(None);
/// Events discarded by the [`MAX_EVENTS`] ring (oldest first).
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// A poisoned lock still holds valid data here: nothing mutates it in more than one step.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Install the destination path. Empty means "no trace", matching the `INFR_PROF_OUT=` grammar.
pub(crate) fn set_out(path: Option<&str>) {
    *lock(&TRACE_OUT) = path.map(str::to_owned);
    ENABLED.store(matches!(path, Some(p) if !p.is_empty()), Relaxed);
}

#[inline]
pub(crate) fn enabled() -> bool {
    ENABLED.load(Relaxed)
}

/// Append one thread's completed events, trimming the ring if it overflowed.
pub(crate) fn flush(buf: Vec<Event>) {
    if buf.is_empty() {
        return;
    }
    let mut g = lock(&EVENTS);
    g.extend(buf);
    let dropped = trim(&mut g);
    if dropped > 0 {
        DROPPED.fetch_add(dropped as u64, Relaxed);
    }
}

/// Drop the oldest half once the buffer is over [`MAX_EVENTS`]; returns how many went.
fn trim(g: &mut Vec<Event>) -> usize {
    if g.len() <= MAX_EVENTS {
        return 0;
    }
    let drop = g.len() - MAX_EVENTS / 2;
    g.drain(..drop);
    drop
}

/// Write the collected timeline, if `INFR_PROF_TRACE` named a path. `names` is the site
/// registry's `(module, fn name)` table, indexed by [`Event::site`].
pub(crate) fn write(names: &[(&'static str, &'static str)]) {
    let Some(path) = lock(&TRACE_OUT).clone().filter(|p| !p.is_empty()) else {
        return;
    };
    let mut events = std::mem::take(&mut *lock(&EVENTS));
    let dropped = DROPPED.swap(0, Relaxed);
    let mut stderr = std::io::stderr();
    if events.is_empty() {
        // print-ok: the user asked for a trace with INFR_PROF_TRACE; silence would look like a bug.
        let _ = writeln!(
            stderr,
            "INFR_PROF_TRACE={path}: no span events recorded (host spans need a `--features profile` build)"
        );
        return;
    }
    // Group by thread, then by time: Perfetto sorts tracks itself, but a deterministic file is
    // reviewable in a diff and the write is cache-friendly.
    events.sort_unstable_by_key(|e| (e.tid, e.ts_ns));
    match write_file(&path, &events, names) {
        // print-ok: profiling report requested by the user via INFR_PROF_TRACE.
        Ok(n) => {
            let _ = writeln!(
                stderr,
                "trace JSON written to {path} ({n} events, {dropped} oldest dropped); open it in ui.perfetto.dev"
            );
        }
        // print-ok: the requested trace failed; the user must see why.
        Err(e) => {
            let _ = writeln!(stderr, "failed to write INFR_PROF_TRACE={path}: {e}");
        }
    }
}

fn write_file(
    path: &str,
    events: &[Event],
    names: &[(&'static str, &'static str)],
) -> std::io::Result<usize> {
    let mut f = BufWriter::new(std::fs::File::create(path)?);
    write_events(&mut f, events, names)?;
    f.flush()?;
    Ok(events.len())
}

fn write_events(
    f: &mut impl Write,
    events: &[Event],
    names: &[(&'static str, &'static str)],
) -> std::io::Result<()> {
    // The same site repeats for every call; format and escape each name once.
    let full: Vec<String> = names
        .iter()
        .map(|(m, n)| super::json_escape(&format!("{m}::{n}")))
        .collect();
    // `name` carries the module, so no `cat` and no `args`: repeating them on every slice would
    // be a quarter of the file.
    writeln!(f, "{{\"displayTimeUnit\":\"ms\",\"traceEvents\":[")?;
    writeln!(
        f,
        "{{\"name\":\"process_name\",\"ph\":\"M\",\"pid\":1,\"tid\":0,\"args\":{{\"name\":\"infr\"}}}},"
    )?;
    let mut last_tid = u32::MAX;
    for (i, e) in events.iter().enumerate() {
        if e.tid != last_tid {
            last_tid = e.tid;
            writeln!(
                f,
                "{{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":{last_tid},\"args\":{{\"name\":\"thr-{last_tid}\"}}}},"
            )?;
        }
        let name = full.get(e.site as usize).map_or("?", String::as_str);
        let comma = if i + 1 < events.len() { "," } else { "" };
        writeln!(
            f,
            "{{\"name\":\"{name}\",\"ph\":\"X\",\"ts\":{:.3},\"dur\":{:.3},\"pid\":1,\"tid\":{}}}{comma}",
            e.ts_ns as f64 / 1000.0,
            e.dur_ns as f64 / 1000.0,
            e.tid,
        )?;
    }
    writeln!(f, "]}}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trim_keeps_the_tail() {
        let mut v: Vec<Event> = (0..MAX_EVENTS + 10)
            .map(|i| Event {
                tid: 0,
                site: 0,
                ts_ns: i as u64,
                dur_ns: 1,
            })
            .collect();
        let dropped = trim(&mut v);
        assert_eq!(dropped, MAX_EVENTS / 2 + 10, "trims back to half the cap");
        assert_eq!(v.len(), MAX_EVENTS / 2);
        assert_eq!(v.last().unwrap().ts_ns, (MAX_EVENTS + 9) as u64);
        assert_eq!(trim(&mut v), 0, "already under the cap");
    }

    #[test]
    fn the_timeline_is_chrome_trace_json_with_one_slice_per_span() {
        let events = [
            Event {
                tid: 3,
                site: 0,
                ts_ns: 1_500,
                dur_ns: 2_000,
            },
            Event {
                tid: 3,
                site: 1,
                ts_ns: 9_000,
                dur_ns: 250,
            },
            Event {
                tid: 4,
                site: 7,
                ts_ns: 10_000,
                dur_ns: 1_000,
            },
        ];
        let names = [("infr_x::m", "outer"), ("infr_x::m", "in\"ner")];
        let mut out = Vec::new();
        write_events(&mut out, &events, &names).unwrap();
        let s = String::from_utf8(out).unwrap();
        assert!(s.starts_with("{\"displayTimeUnit\":\"ms\",\"traceEvents\":["));
        assert!(s.trim_end().ends_with("]}"));
        assert!(s.contains(
            "{\"name\":\"infr_x::m::outer\",\"ph\":\"X\",\"ts\":1.500,\"dur\":2.000,\"pid\":1,\"tid\":3},"
        ));
        assert!(
            s.contains("\"name\":\"infr_x::m::in\\\"ner\""),
            "names are escaped: {s}"
        );
        assert!(
            s.contains(
                "{\"name\":\"?\",\"ph\":\"X\",\"ts\":10.000,\"dur\":1.000,\"pid\":1,\"tid\":4}\n]}"
            ),
            "an unregistered site still writes a slice, and the last one has no comma: {s}"
        );
        assert_eq!(
            s.matches("\"thread_name\"").count(),
            2,
            "one track header per thread"
        );
    }
}
