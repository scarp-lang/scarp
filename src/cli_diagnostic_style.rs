//! Policy and byte-preserving styling for the human diagnostic stderr path.
//!
//! Do not route JSON diagnostics, Scarp program I/O, or CLI stdout through this
//! helper. It does not change console modes or try to color diagnostic bodies.

use std::env;
use std::io::{self, IsTerminal, Write};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ColorPolicy {
    #[default]
    Auto,
    Always,
    Never,
}

#[derive(Clone, Copy)]
struct TerminalFacts {
    is_terminal: bool,
    no_color: bool,
    dumb: bool,
    windows: bool,
    windows_vt: bool,
}

impl ColorPolicy {
    fn enabled(self, facts: TerminalFacts) -> bool {
        match self {
            Self::Always => true,
            Self::Never => false,
            Self::Auto => {
                facts.is_terminal
                    && !facts.no_color
                    && !facts.dumb
                    && (!facts.windows || facts.windows_vt)
            }
        }
    }

    /// Evaluate against stderr, not stdout. In auto mode a nonempty NO_COLOR
    /// disables color. An explicit CLI always/never choice overrides auto.
    pub(crate) fn stderr_enabled(self) -> bool {
        if self != Self::Auto {
            return self == Self::Always;
        }

        self.enabled(TerminalFacts {
            is_terminal: io::stderr().is_terminal(),
            no_color: nonempty("NO_COLOR"),
            dumb: value_is("TERM", "dumb"),
            windows: cfg!(windows),
            windows_vt: nonempty("WT_SESSION")
                || nonempty("ANSICON")
                || value_is("ConEmuANSI", "ON")
                || value_is("TERM_PROGRAM", "vscode")
                || value_is("TERM_PROGRAM", "WezTerm"),
        })
    }
}

fn nonempty(name: &str) -> bool {
    env::var_os(name).is_some_and(|value| !value.is_empty())
}

fn value_is(name: &str, expected: &str) -> bool {
    env::var(name).is_ok_and(|value| value.eq_ignore_ascii_case(expected))
}

const RESET: &[u8] = b"\x1b[0m";
const SEVERITIES: [(&str, &[u8]); 4] = [
    ("error", b"\x1b[1;31m"),
    ("warning", b"\x1b[1;33m"),
    ("note", b"\x1b[1;36m"),
    ("help", b"\x1b[1;32m"),
];

fn severity_prefix(text: &str) -> Option<(usize, &'static [u8])> {
    for (severity, color) in SEVERITIES {
        let Some(tail) = text.strip_prefix(severity) else {
            continue;
        };
        if tail.starts_with(':') {
            return Some((severity.len() + 1, color));
        }
        // Stable Scarp code spelling, e.g. E0004, without coloring user text
        // after the prefix. Warning/note/help can gain letter-coded IDs later.
        let Some(code) = tail.as_bytes().get(..8) else {
            return None;
        };
        if code[0] == b'['
            && code[1].is_ascii_uppercase()
            && code[2..6].iter().all(u8::is_ascii_digit)
            && code[6..8] == *b"]:"
        {
            return Some((severity.len() + 8, color));
        }
        return None;
    }
    None
}

/// Write a rendered human diagnostic, optionally styling its leading severity.
/// Does not add a newline or modify other content, including related locations.
pub(crate) fn write_human_diagnostic(
    output: &mut impl Write,
    rendered: &str,
    enabled: bool,
) -> io::Result<()> {
    let text = rendered.as_bytes();
    if enabled {
        if let Some((prefix, color)) = severity_prefix(rendered) {
            output.write_all(color)?;
            output.write_all(&text[..prefix])?;
            output.write_all(RESET)?;
            return output.write_all(&text[prefix..]);
        }
    }
    output.write_all(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts() -> TerminalFacts {
        TerminalFacts {
            is_terminal: true,
            no_color: false,
            dumb: false,
            windows: false,
            windows_vt: false,
        }
    }

    fn output(text: &str, enabled: bool) -> Vec<u8> {
        let mut out = Vec::new();
        write_human_diagnostic(&mut out, text, enabled).unwrap();
        out
    }

    #[test]
    fn auto_requires_stderr_tty_and_honors_suppressors() {
        assert!(ColorPolicy::Auto.enabled(facts()));
        assert!(!ColorPolicy::Auto.enabled(TerminalFacts {
            is_terminal: false,
            ..facts()
        }));
        assert!(!ColorPolicy::Auto.enabled(TerminalFacts {
            no_color: true,
            ..facts()
        }));
        assert!(!ColorPolicy::Auto.enabled(TerminalFacts {
            dumb: true,
            ..facts()
        }));
    }

    #[test]
    fn windows_auto_falls_back_unless_vt_host_is_known() {
        assert!(!ColorPolicy::Auto.enabled(TerminalFacts {
            windows: true,
            ..facts()
        }));
        assert!(ColorPolicy::Auto.enabled(TerminalFacts {
            windows: true,
            windows_vt: true,
            ..facts()
        }));
        assert!(!ColorPolicy::Auto.enabled(TerminalFacts {
            windows: true,
            windows_vt: true,
            is_terminal: false,
            ..facts()
        }));
    }

    #[test]
    fn explicit_options_take_precedence_over_automatic_facts() {
        let blocked = TerminalFacts {
            is_terminal: false,
            no_color: true,
            dumb: true,
            windows: true,
            windows_vt: false,
        };
        assert!(ColorPolicy::Always.enabled(blocked));
        assert!(!ColorPolicy::Never.enabled(facts()));
    }

    #[test]
    fn colors_only_the_leading_compiler_prefix_and_adds_no_newline() {
        let text = "error[E0004]: a\n --> \u{754c}:1:2\n = help: original bytes";
        assert_eq!(
            output(text, true),
            "\x1b[1;31merror[E0004]:\x1b[0m a\n --> \u{754c}:1:2\n = help: original bytes"
                .as_bytes()
        );
        assert_eq!(output(text, false), text.as_bytes());
        assert_eq!(output("warning:", true), b"\x1b[1;33mwarning:\x1b[0m");
    }

    #[test]
    fn unrecognized_prefixes_and_json_stay_unchanged() {
        for text in [
            "not an error",
            "error[E17]: message",
            "errorish: text",
            "error[\u{754c}0004]: text",
            "{\"severity\":\"error\"}\n",
            "",
        ] {
            assert_eq!(output(text, true), text.as_bytes());
        }
    }

    #[test]
    fn writer_failure_is_returned() {
        struct Closed;
        impl Write for Closed {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                Err(io::ErrorKind::BrokenPipe.into())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        assert_eq!(
            write_human_diagnostic(&mut Closed, "error: a", true)
                .unwrap_err()
                .kind(),
            io::ErrorKind::BrokenPipe
        );
    }

    #[test]
    fn actual_explicit_stderr_policy_does_not_require_a_console() {
        assert!(ColorPolicy::Always.stderr_enabled());
        assert!(!ColorPolicy::Never.stderr_enabled());
    }
}
