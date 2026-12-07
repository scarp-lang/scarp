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

    let mut begin = None;
    // Include EOF so start == length and count == 0 are well-defined.
    for (index, offset) in text
        .char_indices()
        .map(|(byte, _)| byte)
        .chain(std::iter::once(text.len()))
        .enumerate()
    {
        if index == start {
            begin = Some(offset);
        }
        if index == end {
            return Ok(begin.expect("start precedes end")..offset);
        }
    }
    Err(if begin.is_some() { 2 } else { 1 })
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
                _ => unreachable!(),
            };
            if trimmed.len() == text.len() {
                return Ok(args[0].clone());
            }
            let mut result = reserve(trimmed.len(), budget, span)?;
            result.push_str(trimmed);
            result
        }
        Builtin::TextRemovePrefix | Builtin::TextRemoveSuffix => {
            let affix = args[1].as_str().expect("checked string argument");
            // Exact UTF-8 affix comparison; no normalization or repeated removal.
            budget.charge(u64::try_from(affix.len()).unwrap_or(u64::MAX).max(1), span)?;
            let remainder = if function == Builtin::TextRemovePrefix {
                text.strip_prefix(affix)
            } else {
                text.strip_suffix(affix)
            };
            let Some(remainder) = remainder else {
                return Ok(args[0].clone());
            };
            if remainder.len() == text.len() {
                // Empty affixes are valid identity operations.
                return Ok(args[0].clone());
            }
            let mut result = reserve(remainder.len(), budget, span)?;
            result.push_str(remainder);
            result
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
            let mut result = reserve(text.len(), budget, span)?;
            if text.len() >= 64 && text.is_ascii() {
                // ASCII bytes are complete scalars. Reverse the already charged
                // buffer in place without decoding and re-encoding each byte.
                result.push_str(text);
                let mut bytes = result.into_bytes();
                bytes.reverse();
                let reversed = String::from_utf8(bytes).expect("reversed ASCII is valid UTF-8");
                return Ok(Value::from(reversed));
            }
            for scalar in text.chars().rev() {
                result.push(scalar);
            }
            result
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
