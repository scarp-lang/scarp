//! Bounded terminal excerpts. Machine coordinates remain byte/scalar based.

use super::{boundary, location, Location, LocationIndex, Span};
use std::{borrow::Cow, fmt::Write as _};

const VIEW: usize = 88;

pub(crate) fn excerpt(span: Span, filename: &str, source: &str) -> String {
    excerpt_at(span, filename, source, |start| location(source, start))
}

pub(crate) fn indexed_excerpt(
    span: Span,
    filename: &str,
    source: &str,
    index: &LocationIndex,
) -> String {
    excerpt_at(span, filename, source, |start| index.at(source, start))
}

fn excerpt_at(
    span: Span,
    filename: &str,
    source: &str,
    position_of: impl FnOnce(usize) -> Location,
) -> String {
    let start = boundary(source, span.start);
    let end = boundary(source, span.end).max(start);
    let position = position_of(start);
    let first = line_start(source, start);
    // Spans are half-open: an end at the next line start must not
    // manufacture an additional highlighted row, even after CRLF.
    let last = line_start(source, end.saturating_sub(1).max(start));
    let last_number = position.line
        + source.as_bytes()[first..last]
            .iter()
            .filter(|&&b| b == b'\n')
            .count();
    let gutter = last_number.to_string().len();
    let name = terminal_field(filename);
    let mut out = format!(
        " --> {name}:{}:{}\n{:gutter$} |",
        position.line, position.column, ""
    );
    let mut line = first;
    let mut number = position.line;

    loop {
        let limit = source[line..].find('\n').map_or(source.len(), |n| line + n);
        let visible = &source[line..limit];
        let visible = if limit < source.len() {
            visible.strip_suffix('\r').unwrap_or(visible)
        } else {
            visible
        };
        let from = start.saturating_sub(line).min(visible.len());
        let to = end.saturating_sub(line).min(visible.len()).max(from);
        let (text, indent, width) = viewport(visible, from, to);
        let _ = write!(
            out,
            "\n{number:>gutter$} | {text}\n{:gutter$} | {}{}",
            "",
            " ".repeat(indent),
            "^".repeat(width)
        );
        if line == last {
            break;
        }
        if number > position.line && limit + 1 < last {
            let _ = write!(out, "\n{:gutter$} | ...", "");
            line = last;
            number = last_number;
        } else {
            line = limit + 1;
            number += 1;
        }
    }
    out
}

fn line_start(source: &str, byte: usize) -> usize {
    source.as_bytes()[..byte]
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(0, |i| i + 1)
}

fn viewport(line: &str, mark0: usize, mark1: usize) -> (String, usize, usize) {
    let mut cells = 0;
    let mut from = 0;
    let mut to = 0;
    let mut first_width = 0;
    for (byte, ch) in line.char_indices() {
        let width = glyph_width(ch, cells);
        if byte == mark0 {
            from = cells;
            first_width = width;
        }
        if byte == mark1 {
            to = cells;
        }
        cells += width;
    }
    if mark0 == line.len() {
        from = cells;
    }
    if mark1 == line.len() {
        to = cells;
    }

    // Recenter when the first glyph would otherwise straddle the right edge.
    // The drawing pass skips partial glyphs, so an in-bounds start alone
    // does not ensure the highlighted character will be visible.
    let left = if from >= VIEW || from + first_width > VIEW {
        from.saturating_sub(24).min(cells.saturating_sub(VIEW))
    } else {
        0
    };
    let right = left + VIEW;
    let mut shown = String::new();
    let prefix = if left > 0 {
        shown.push_str("...");
        3
    } else {
        0
    };
    let mut column = 0;
    let mut marks = 0;
    let mut has_base = false;
    for ch in line.chars() {
        let width = glyph_width(ch, column);
        if column >= right && width > 0 {
            break;
        }
        if column >= left && column + width <= right {
            // Bound long runs of zero-width marks as well as display cells.
            if width > 0 {
                marks = 0;
            }
            if width > 0 || (has_base && marks < 8) {
                if ch == '\t' {
                    shown.extend(std::iter::repeat(' ').take(width));
                } else if escaped(ch) {
                    shown.extend(ch.escape_default());
                } else {
                    shown.push(ch);
                    if width == 0 {
                        marks += 1;
                    }
                }
            }
            has_base |= width > 0;
        } else if column < left && column + width > left {
            // Never display half a wide glyph. Preserve its occupied cells.
            shown.extend(std::iter::repeat(' ').take(column + width - left));
        }
        column += width;
    }
    if right < cells {
        shown.push_str("...");
    }
    (
        shown,
        from - left + prefix,
        to.min(right).saturating_sub(from).max(1),
    )
}

/// Escape caller-supplied fields, not the renderer's own line breaks and gutters.
pub(crate) fn terminal_field(text: &str) -> Cow<'_, str> {
    if !text.chars().any(escaped) {
        return Cow::Borrowed(text);
    }
    let mut safe = String::with_capacity(text.len());
    for ch in text.chars() {
        if escaped(ch) {
            safe.extend(ch.escape_default());
        } else {
            safe.push(ch);
        }
    }
    Cow::Owned(safe)
}

fn escaped(ch: char) -> bool {
    ch.is_control()
        || matches!(ch, '\u{061c}' | '\u{200b}'..='\u{200f}' | '\u{2028}'..='\u{202e}'
            | '\u{2060}'..='\u{206f}' | '\u{feff}')
}

fn glyph_width(ch: char, column: usize) -> usize {
    if ch == '\t' {
        4 - column % 4
    } else if escaped(ch) {
        ch.escape_default().count()
    } else if matches!(ch,
        '\u{0300}'..='\u{036f}' | '\u{0900}'..='\u{0903}' | '\u{093a}'..='\u{093c}'
        | '\u{093e}'..='\u{094f}' | '\u{0951}'..='\u{0957}' | '\u{0962}'..='\u{0963}'
        | '\u{1ab0}'..='\u{1aff}' | '\u{1dc0}'..='\u{1dff}' | '\u{20d0}'..='\u{20ff}'
        | '\u{fe00}'..='\u{fe0f}' | '\u{fe20}'..='\u{fe2f}' | '\u{e0100}'..='\u{e01ef}')
    {
        0
    } else if matches!(ch,
        '\u{1100}'..='\u{115f}' | '\u{2329}'..='\u{232a}' | '\u{2e80}'..='\u{a4cf}'
        | '\u{ac00}'..='\u{d7a3}' | '\u{f900}'..='\u{faff}' | '\u{fe10}'..='\u{fe19}'
        | '\u{fe30}'..='\u{fe6f}' | '\u{ff01}'..='\u{ff60}' | '\u{ffe0}'..='\u{ffe6}'
        | '\u{1f300}'..='\u{1faff}' | '\u{20000}'..='\u{3fffd}')
    {
        2
    } else {
        // The platform-dependent width of joined glyphs is not a source-coordinate rule.
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tab_stops_and_wide_combining_cells_do_not_change_scalar_columns() {
        let text = "a\t\u{754c}e\u{301}!";
        let start = text.find('!').unwrap();
        let shown = excerpt(Span::new(start, text.len()), "wide.srp", text);
        assert_eq!(
            shown,
            " --> wide.srp:1:6\n  |\n1 | a   \u{754c}e\u{301}!\n  |        ^"
        );
    }

    #[test]
    fn half_open_multiline_ranges_handle_crlf_and_omit_middle_rows() {
        let text = "start\r\nmiddle\nthird\nfourth\nfifth\nlast";
        let end = text.find("last").unwrap();
        let shown = excerpt(Span::new(2, end), "lines.srp", text);
        assert_eq!(
            shown,
            " --> lines.srp:1:3\n  |\n1 | start\n  |   ^^^\n2 | middle\n  | ^^^^^^\n  | ...\n5 | fifth\n  | ^^^^^"
        );
    }

    #[test]
    fn long_lines_bound_the_view_and_keep_the_start_of_a_distant_mark() {
        let text = format!("{}MARK{}", "a".repeat(10_000), "z".repeat(10_000));
        let output = excerpt(Span::new(10_000, 10_004), "wide.srp", &text);
        assert!(output.contains("wide.srp:1:10001"));
        assert!(output.contains("MARK"));
        assert!(output.contains("^^^^"));
        assert!(output.lines().all(|row| row.chars().count() < 110));
    }

    #[test]
    fn viewport_keeps_entire_highlighted_wide_or_escaped_glyph() {
        for (glyph, rendered, width) in [('界', "界", 2), ('\u{1b}', "\\u{1b}", 6)] {
            let start = VIEW - 1;
            let line = format!("{}{glyph}suffix", "a".repeat(start));
            let (shown, indent, caret_width) = viewport(&line, start, start + glyph.len_utf8());
            assert!(shown.starts_with("..."), "{shown}");
            assert_eq!(&shown[indent..indent + rendered.len()], rendered);
            assert_eq!(caret_width, width);
        }
    }

    #[test]
    fn zero_width_runs_cannot_make_unbounded_output() {
        let text = format!("e{}!", "\u{301}".repeat(5_000));
        let start = text.find('!').unwrap();
        let output = excerpt(Span::new(start, text.len()), "marks.srp", &text);
        assert!(output.contains("marks.srp:1:5002"));
        assert!(output.contains('!'));
        assert!(output.len() < 100);
    }

    #[test]
    fn escapes_a_bare_final_carriage_return_but_not_the_crlf_separator() {
        let shown = excerpt(Span::new(0, 4), "lines.srp", "a\r\n\r");
        assert_eq!(
            shown,
            " --> lines.srp:1:1\n  |\n1 | a\n  | ^\n2 | \\r\n  | ^^"
        );
    }

    #[test]
    fn preserves_eof_caret_and_escapes_terminal_controls() {
        let text = "x\u{1b}\u{202e}";
        let shown = excerpt(Span::new(text.len(), usize::MAX), "bad\u{1b}.srp", text);
        assert!(!shown.contains('\u{1b}'));
        assert!(!shown.contains('\u{202e}'));
        assert!(shown.contains("bad\\u{1b}.srp:1:4"));
        assert!(shown.contains("x\\u{1b}\\u{202e}"));
        assert!(shown.ends_with('^'));
    }
}
