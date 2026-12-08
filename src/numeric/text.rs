use super::{text_matcher::TextMatcher, *};
use crate::limits::text_construction;

pub(super) fn reserve(bytes: usize, budget: &mut Budget, span: Span) -> Result<String, Diagnostic> {
    budget.charge_text_allocation(bytes, span)?;
    budget.charge(u64::try_from(bytes).unwrap_or(u64::MAX).max(1), span)?;
    let mut result = String::new();
    result
        .try_reserve_exact(bytes)
        .map_err(|_| text_construction(span, "could not reserve string result storage"))?;
    Ok(result)
}
// For many copies of a short ASCII fragment, fill the already reserved payload
// by doubling its initialized prefix, then append the remaining prefix once.
// Every copied range starts on a whole fragment and ends on a boundary.
fn repeat_small_fragment(text: &str, requested: usize, reserved: String) -> String {
    debug_assert!(!text.is_empty() && requested % text.len() == 0);
    let mut bytes = reserved.into_bytes();
    debug_assert!(bytes.is_empty() && bytes.capacity() >= requested);
    bytes.extend_from_slice(text.as_bytes());
    while bytes.len() < requested {
        let copy = bytes.len().min(requested - bytes.len());
        bytes.extend_from_within(..copy);
    }
    String::from_utf8(bytes).expect("copies of complete UTF-8 fragments are valid UTF-8")
}

// Long ASCII payloads can use a contiguous byte reversal. A short or
// non-ASCII payload retains the scalar path to keep each UTF-8 unit intact.
fn reverse_scalars(text: &str, mut reserved: String) -> String {
    if text.len() >= 64 && text.is_ascii() {
        let mut bytes = reserved.into_bytes();
        bytes.extend_from_slice(text.as_bytes());
        bytes.reverse();
        return String::from_utf8(bytes).expect("reversing ASCII is valid UTF-8");
    }
    for scalar in text.chars().rev() {
        reserved.push(scalar);
    }
    reserved
}

/// Byte offset of the selected Unicode scalar boundary (including EOF).
/// UTF-8 is already validated by the string type. A scalar starts at every
/// byte except continuations, whose high two bits are exactly 10.
fn scalar_boundary(text: &str, mut ordinal: usize) -> Option<usize> {
    if ordinal > text.len() {
        return None;
    }
    if ordinal < 64 {
        return text
            .char_indices()
            .map(|(offset, _)| offset)
            .chain(std::iter::once(text.len()))
            .nth(ordinal);
    }

    const LOW: u64 = 0x0101_0101_0101_0101;
    const HIGH: u64 = 0x8080_8080_8080_8080;

    let mut words = text.as_bytes().chunks_exact(8);
    for (index, word) in words.by_ref().enumerate() {
        let bits = u64::from_ne_bytes(word.try_into().expect("eight UTF-8 bytes"));
        let continuations = (bits & !(bits << 1) & HIGH) >> 7;
        // Each byte lane contains 0 or 1. Multiplying by repeated ones sums
        // all lanes into the high byte without requiring a hardware popcount.
        let starts = 8 - (continuations.wrapping_mul(LOW) >> 56) as usize;
        if ordinal < starts {
            return select_scalar_start(word, ordinal).map(|offset| index * 8 + offset);
        }
        ordinal -= starts;
    }

    let remainder = words.remainder();
    let offset = text.len() - remainder.len();
    select_scalar_start(remainder, ordinal)
        .map(|within| offset + within)
        .or_else(|| {
            // EOF cannot be chosen until all scalar starts are exhausted.
            (ordinal
                == remainder
                    .iter()
                    .filter(|&&byte| byte & 0xc0 != 0x80)
                    .count())
            .then_some(text.len())
        })
}

fn select_scalar_start(bytes: &[u8], ordinal: usize) -> Option<usize> {
    bytes
        .iter()
        .enumerate()
        .filter_map(|(offset, &byte)| (byte & 0xc0 != 0x80).then_some(offset))
        .nth(ordinal)
}

// Return the argument with the first invalid bound, retaining the original
// start-before-count diagnostic rule. The caller has checked start <= end.
fn scalar_slice_offsets(
    text: &str,
    start: usize,
    end: usize,
) -> Result<std::ops::Range<usize>, usize> {
    if start > text.len() {
        return Err(1);
    }
    // The optimized byte scan only needs to inspect the requested prefix.
    // An ASCII prefix has identical scalar and byte indices even when the
    // remaining text contains multi-byte scalars.
    if end >= 64 && end <= text.len() && text.as_bytes()[..end].is_ascii() {
        return Ok(start..end);
    }

    let begin = scalar_boundary(text, start).ok_or(1usize)?;
    let extent = scalar_boundary(&text[begin..], end - start).ok_or(2usize)?;
    Ok(begin..begin + extent)
}

// Edits that remove nothing preserve the existing immutable value and do
// not consume the cumulative text allocation budget. Actual edits always
// reserve exactly the retained UTF-8 bytes, including an empty result.
fn retained_text(
    source: &Value,
    original: &str,
    retained: &str,
    budget: &mut Budget,
    span: Span,
) -> Result<Value, Diagnostic> {
    if original.len() == retained.len() {
        return Ok(source.clone());
    }
    let mut result = reserve(retained.len(), budget, span)?;
    result.push_str(retained);
    Ok(Value::from(result))
}

fn size_error(span: Span) -> Diagnostic {
    text_construction(span, "string result size is too large")
}
fn slice_error(span: Span) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::TextIndex, span, "text slice is outside the string")
        .with_help("use nonnegative scalar start/count with start + count <= text_len(text); an empty slice at the end is valid")
}

pub(super) fn evaluate(
    function: Builtin,
    args: &[Value],
    budget: &mut Budget,
    span: Span,
    argument_span: impl Fn(usize) -> Span,
) -> Result<Value, Diagnostic> {
    if function == Builtin::TextFromCodepoint {
        let codepoint = args[0].require_integer(argument_span(0))?;
        // Unicode scalar values exclude surrogates and values beyond U+10FFFF.
        // Reject before allocating or publishing a partial result.
        let scalar = u32::try_from(codepoint)
            .ok()
            .and_then(char::from_u32)
            .ok_or_else(|| {
                Diagnostic::new(
                    DiagnosticKind::NumericDomain,
                    argument_span(0),
                    "text_from_codepoint requires a valid Unicode scalar value",
                )
                .with_help("use an integer in 0..=0x10FFFF, excluding 0xD800..=0xDFFF (surrogates)")
            })?;
        budget.charge(1, span)?;
        let mut result = reserve(scalar.len_utf8(), budget, span)?;
        result.push(scalar);
        return Ok(Value::from(result));
    }

    let text = args[0].as_str().expect("checked string argument");
    let result = match function {
        Builtin::TextTrim | Builtin::TextTrimStart | Builtin::TextTrimEnd => {
            budget.charge(u64::try_from(text.len()).unwrap_or(u64::MAX).max(1), span)?;
            let trimmed = match function {
                Builtin::TextTrim => text.trim(),
                Builtin::TextTrimStart => text.trim_start(),
                Builtin::TextTrimEnd => text.trim_end(),
                _ => unreachable!("checked trim operation"),
            };
            return retained_text(&args[0], text, trimmed, budget, span);
        }
        Builtin::TextStripPrefix | Builtin::TextStripSuffix => {
            let affix = args[1].as_str().expect("typed text affix");
            if affix.len() > text.len() {
                budget.charge(1, span)?;
                return Ok(args[0].clone());
            }
            budget.charge(u64::try_from(affix.len()).unwrap_or(u64::MAX).max(1), span)?;
            let retained = if function == Builtin::TextStripPrefix {
                text.strip_prefix(affix)
            } else {
                text.strip_suffix(affix)
            };
            return retained_text(&args[0], text, retained.unwrap_or(text), budget, span);
        }
        Builtin::TextReplace => {
            let pattern = args[1].as_str().expect("typed pattern");
            let replacement = args[2].as_str().expect("typed replacement");
            if pattern.is_empty() {
                return Err(Diagnostic::new(
                    DiagnosticKind::NumericDomain,
                    argument_span(1),
                    "text_replace requires a nonempty search pattern",
                )
                .with_help("supply a nonempty exact UTF-8 substring; replacement may be empty"));
            }
            if pattern.len() > text.len() {
                budget.charge(1, span)?;
                return Ok(args[0].clone());
            }
            budget.charge(pattern.len() as u64, span)?;
            if pattern == replacement {
                return Ok(args[0].clone());
            }
            let matcher = TextMatcher::new(pattern, false, budget, span)?;
            let mut count = 0_usize;
            matcher.each_match(text, budget, span, |_| count += 1)?;
            if count == 0 {
                return Ok(args[0].clone());
            }
            let removed = count
                .checked_mul(pattern.len())
                .ok_or_else(|| size_error(span))?;
            let inserted = count
                .checked_mul(replacement.len())
                .ok_or_else(|| size_error(span))?;
            let bytes = text
                .len()
                .checked_sub(removed)
                .and_then(|n| n.checked_add(inserted))
                .ok_or_else(|| size_error(span))?;
            let mut result = reserve(bytes, budget, span)?;
            let mut start = 0;
            matcher.each_match(text, budget, span, |offset| {
                result.push_str(&text[start..offset]);
                result.push_str(replacement);
                start = offset + pattern.len();
            })?;
            result.push_str(&text[start..]);
            result
        }
        Builtin::TextLower | Builtin::TextUpper => {
            // Charge both abstract traversals independently of output bytes.
            budget.charge(
                u64::try_from(text.len())
                    .unwrap_or(u64::MAX)
                    .saturating_mul(2)
                    .max(1),
                span,
            )?;
            if text.len() >= 64 && text.is_ascii() {
                // ASCII mappings cannot expand. Copy once into the exact
                // charged result, then map its bytes without UTF-8 decoding.
                let mut result = reserve(text.len(), budget, span)?;
                result.push_str(text);
                if function == Builtin::TextLower {
                    result.make_ascii_lowercase();
                } else {
                    result.make_ascii_uppercase();
                }
                return Ok(Value::from(result));
            }
            // Unicode scalar case mappings may expand (e.g. U+0130 lowercases
            // to two scalars). Count exact UTF-8 bytes before reserving storage.
            let mut bytes = 0usize;
            for scalar in text.chars() {
                let mapped_bytes: usize = if function == Builtin::TextLower {
                    scalar.to_lowercase().map(char::len_utf8).sum()
                } else {
                    scalar.to_uppercase().map(char::len_utf8).sum()
                };
                bytes = bytes
                    .checked_add(mapped_bytes)
                    .ok_or_else(|| size_error(span))?;
            }
            let mut result = reserve(bytes, budget, span)?;
            for scalar in text.chars() {
                if function == Builtin::TextLower {
                    result.extend(scalar.to_lowercase());
                } else {
                    result.extend(scalar.to_uppercase());
                }
            }
            result
        }
        Builtin::TextReverse => {
            // Reverse Unicode scalar values, not raw UTF-8 bytes or grapheme
            // clusters. The operation preserves each scalar's UTF-8 encoding.
            budget.charge(u64::try_from(text.len()).unwrap_or(u64::MAX).max(1), span)?;
            reverse_scalars(text, reserve(text.len(), budget, span)?)
        }
        Builtin::TextConcat => {
            let right = args[1].as_str().expect("checked string argument");
            let bytes = text
                .len()
                .checked_add(right.len())
                .ok_or_else(|| size_error(span))?;
            let mut result = reserve(bytes, budget, span)?;
            result.push_str(text);
            result.push_str(right);
            result
        }
        Builtin::TextRepeat => {
            let count = args[1].require_integer(argument_span(1))?;
            if count < 0 {
                return Err(text_construction(
                    argument_span(1),
                    "text repetition count must be nonnegative",
                ));
            }
            if text.is_empty() || count == 0 {
                reserve(0, budget, span)?
            } else {
                let count = usize::try_from(count).map_err(|_| size_error(argument_span(1)))?;
                let bytes = text
                    .len()
                    .checked_mul(count)
                    .ok_or_else(|| size_error(span))?;
                let mut result = reserve(bytes, budget, span)?;
                if count >= 32 && text.len() <= 32 && text.is_ascii() {
                    repeat_small_fragment(text, bytes, result)
                } else {
                    for _ in 0..count {
                        result.push_str(text);
                    }
                    result
                }
            }
        }
        Builtin::TextSlice => {
            let start = args[1].require_integer(argument_span(1))?;
            let count = args[2].require_integer(argument_span(2))?;
            let start = usize::try_from(start).map_err(|_| slice_error(argument_span(1)))?;
            let count = usize::try_from(count).map_err(|_| slice_error(argument_span(2)))?;
            let end = start
                .checked_add(count)
                .ok_or_else(|| slice_error(argument_span(2)))?;
            budget.charge(u64::try_from(text.len()).unwrap_or(u64::MAX).max(1), span)?;
            let offsets = scalar_slice_offsets(text, start, end)
                .map_err(|argument| slice_error(argument_span(argument)))?;
            let slice = &text[offsets];
            let mut result = reserve(slice.len(), budget, span)?;
            result.push_str(slice);
            result
        }
        _ => unreachable!("checked text construction dispatch"),
    };
    Ok(Value::from(result.as_str()))
}

#[cfg(test)]
mod scalar_boundary_tests {
    use super::{scalar_boundary, scalar_slice_offsets};

    #[test]
    fn byte_lane_selector_agrees_with_independent_unicode_scalar_offsets() {
        // Exercise every alignment of 1-, 2-, 3- and 4-byte scalars,
        // including continuation-only suffixes of full words.
        let alphabet = [
            '\0',
            '\u{7f}',
            '\u{80}',
            '\u{7ff}',
            '\u{800}',
            '\u{d7ff}',
            '\u{e000}',
            '\u{ffff}',
            '\u{10000}',
            '\u{10ffff}',
            'ß',
            'न',
            '🌏',
            '\u{301}',
        ];
        let mut state = 0x4f57_2c89_u32;
        for prefix in 0..8 {
            for width in [0, 1, 7, 8, 31, 62, 63, 64, 65, 66, 128, 257] {
                let mut source = "x".repeat(prefix);
                for _ in 0..width {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    source.push(alphabet[state as usize % alphabet.len()]);
                }
                let mut boundaries = Vec::new();
                let mut offset = 0;
                for scalar in source.chars() {
                    boundaries.push(offset);
                    offset += scalar.len_utf8();
                }
                boundaries.push(offset);

                for ordinal in 0..boundaries.len() + 5 {
                    assert_eq!(
                        scalar_boundary(&source, ordinal),
                        boundaries.get(ordinal).copied(),
                        "prefix {prefix}, width {width}, ordinal {ordinal}"
                    );
                }
                for start in [0, 1, 62, 63, 64, boundaries.len() - 1, boundaries.len()] {
                    for count in [0, 1, 7, 63, 64, boundaries.len()] {
                        let end = start + count;
                        let expected = boundaries.get(start).ok_or(1).and_then(|&left| {
                            boundaries.get(end).map(|&right| left..right).ok_or(2)
                        });
                        assert_eq!(scalar_slice_offsets(&source, start, end), expected);
                    }
                }
            }
        }
    }
}
