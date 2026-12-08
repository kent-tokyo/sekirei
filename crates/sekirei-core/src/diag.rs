//! Best-effort diagnostic output on standard error.
//!
//! `eprintln!` panics when standard error cannot be written, for example when
//! it is redirected to a file on a full disk. A diagnostic line must never end
//! a tournament game, so the engine front ends use [`elog!`](crate::elog)
//! instead: a failed write is dropped and counted, and the next successful
//! write first reports how many lines were lost, once per failure episode.

use std::fmt;
use std::io::{self, Write};
use std::sync::atomic::{AtomicU64, Ordering};

static DROPPED_STDERR_LINES: AtomicU64 = AtomicU64::new(0);

/// Write one line to standard error, ignoring write failures.
///
/// Returns `true` when the line was written.
pub fn write_stderr_line(args: fmt::Arguments<'_>) -> bool {
    let stderr = io::stderr();
    let mut lock = stderr.lock();
    write_line_to(&mut lock, args, &DROPPED_STDERR_LINES)
}

/// Write `text` to standard error as-is (no newline added), ignoring failures.
pub fn write_stderr_text(text: &str) -> bool {
    let stderr = io::stderr();
    let mut lock = stderr.lock();
    write_text_to(&mut lock, text, &DROPPED_STDERR_LINES)
}

/// Number of standard-error lines dropped since the last successful write.
pub fn dropped_stderr_lines() -> u64 {
    DROPPED_STDERR_LINES.load(Ordering::Relaxed)
}

fn write_line_to<W: Write>(writer: &mut W, args: fmt::Arguments<'_>, dropped: &AtomicU64) -> bool {
    write_with(writer, dropped, |writer| writeln!(writer, "{args}"))
}

fn write_text_to<W: Write>(writer: &mut W, text: &str, dropped: &AtomicU64) -> bool {
    write_with(writer, dropped, |writer| writer.write_all(text.as_bytes()))
}

fn write_with<W: Write>(
    writer: &mut W,
    dropped: &AtomicU64,
    body: impl FnOnce(&mut W) -> io::Result<()>,
) -> bool {
    let pending = dropped.load(Ordering::Relaxed);
    if pending > 0 {
        let notice = writeln!(
            writer,
            "[diag] {pending} diagnostic line(s) dropped: standard error was not writable"
        );
        if notice.is_err() {
            dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        dropped.fetch_sub(pending, Ordering::Relaxed);
    }
    match body(writer).and_then(|()| writer.flush()) {
        Ok(()) => true,
        Err(_) => {
            dropped.fetch_add(1, Ordering::Relaxed);
            false
        }
    }
}

/// Like `eprintln!`, but never panics when standard error is not writable.
#[macro_export]
macro_rules! elog {
    () => {{
        let _ = $crate::diag::write_stderr_line(::core::format_args!(""));
    }};
    ($($arg:tt)*) => {{
        let _ = $crate::diag::write_stderr_line(::core::format_args!($($arg)*));
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A writer that fails like a full disk until it is allowed to succeed.
    struct DiskFull {
        full: bool,
        written: Vec<u8>,
    }

    impl Write for DiskFull {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.full {
                return Err(io::Error::from_raw_os_error(28)); // ENOSPC
            }
            self.written.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            if self.full {
                return Err(io::Error::from_raw_os_error(28));
            }
            Ok(())
        }
    }

    #[test]
    fn full_disk_drops_lines_without_panicking_and_reports_once_on_recovery() {
        let dropped = AtomicU64::new(0);
        let mut writer = DiskFull {
            full: true,
            written: Vec::new(),
        };
        assert!(!write_line_to(
            &mut writer,
            format_args!("a {}", 1),
            &dropped
        ));
        assert!(!write_text_to(&mut writer, "b\n", &dropped));
        assert!(!write_line_to(&mut writer, format_args!("c"), &dropped));
        assert_eq!(dropped.load(Ordering::Relaxed), 3);
        assert!(writer.written.is_empty());

        writer.full = false;
        assert!(write_line_to(&mut writer, format_args!("d"), &dropped));
        assert!(write_line_to(&mut writer, format_args!("e"), &dropped));
        assert_eq!(dropped.load(Ordering::Relaxed), 0);
        let text = String::from_utf8(writer.written).unwrap();
        assert_eq!(
            text,
            "[diag] 3 diagnostic line(s) dropped: standard error was not writable\nd\ne\n"
        );
    }

    #[test]
    fn macro_accepts_eprintln_forms() {
        // Smoke test: these write to the real stderr and must not panic.
        crate::elog!();
        crate::elog!("plain");
        let value = 3;
        crate::elog!("value {value} {}", value + 1);
    }
}
