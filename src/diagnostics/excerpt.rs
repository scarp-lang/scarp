//! Keep plain-text diagnostics useful even when their source has huge lines.

const CONTEXT: usize = 120;
const ELLIPSIS: &str = "...";

/// The omitted ends are on the same physical line as the displayed source.
/// Delimiters are never printed, including the CR immediately before a span
/// at the interior position of a CRLF pair.
pub(super) struct ExcerptWindow {
    pub(super) start: usize,
    pub(super) anchor: usize,
    pub(super) end: usize,
    omitted_before: bool,
    omitted_after: bool,
}

impl ExcerptWindow {
    pub(super) fn new(source: &str, offset: usize) -> Self {
        let anchor = excerpt_anchor(source, offset);
        let mut before = source[..anchor]
            .char_indices()
            .rev()
            .take_while(|&(_, ch)| !line_ending(ch));
        let mut after = source[anchor..]
            .char_indices()
            .take_while(|&(_, ch)| !line_ending(ch));
        let start = before
            .by_ref()
            .take(CONTEXT)
            .last()
            .map_or(anchor, |(index, _)| index);
        let end = after
            .by_ref()
            .take(CONTEXT)
            .last()
            .map_or(anchor, |(index, ch)| anchor + index + ch.len_utf8());
        Self {
            start,
            anchor,
            end,
            omitted_before: before.next().is_some(),
            omitted_after: after.next().is_some(),
        }
    }

    pub(super) fn full(source: &str, offset: usize) -> Self {
        let anchor = excerpt_anchor(source, offset);
        let start = source[..anchor]
            .rfind(['\r', '\n'])
            .map_or(0, |index| index + 1);
        let end = source[anchor..]
            .find(['\r', '\n'])
            .map_or(source.len(), |index| anchor + index);
        Self {
            start,
            anchor,
            end,
            omitted_before: false,
            omitted_after: false,
        }
    }

    pub(super) fn markers(&self) -> (&'static str, &'static str) {
        let marker = |omitted| if omitted { ELLIPSIS } else { "" };
        (marker(self.omitted_before), marker(self.omitted_after))
    }
}

fn line_ending(ch: char) -> bool {
    matches!(ch, '\r' | '\n')
}

fn excerpt_anchor(source: &str, offset: usize) -> usize {
    let bytes = source.as_bytes();
    if offset > 0 && bytes.get(offset) == Some(&b'\n') && bytes[offset - 1] == b'\r' {
        offset - 1
    } else {
        offset
    }
}
