//! Final layout for relocatable relative branches in native host bodies.
//!
//! Targets are offsets in the original all-near layout. Keep calls rel32 and
//! retain near branches when the shorter encoding would not reach.

use super::{failure, Diagnostic};

#[derive(Clone, Copy)]
pub(super) enum Kind {
    Call,
    Jump,
    Conditional(u8),
}

impl Kind {
    fn near_len(self) -> usize {
        match self {
            Self::Call | Self::Jump => 5,
            Self::Conditional(_) => 6,
        }
    }

    fn short_opcode(self) -> Option<u8> {
        match self {
            Self::Call => None,
            Self::Jump => Some(0xeb),
            Self::Conditional(opcode) => Some(opcode - 0x10),
        }
    }
}

pub(super) struct Site {
    pub(super) start: usize,
    pub(super) kind: Kind,
}

struct Fixup {
    // Number of complete sites preceding the target. A target at the
    // instruction start has not crossed that instruction's removed bytes.
    target_prefix: usize,
    old_target: usize,
    short: bool,
}

fn prefix_at(sites: &[Site], offset: usize) -> Result<usize, Diagnostic> {
    let prefix = sites.partition_point(|site| site.start < offset);
    if prefix != 0 {
        let previous = &sites[prefix - 1];
        if offset < previous.start + previous.kind.near_len() {
            return Err(failure());
        }
    }
    Ok(prefix)
}

fn removed_before(sites: &[Site], fixups: &[Fixup], prefix: &mut [usize]) {
    for (index, (site, fixup)) in sites.iter().zip(fixups).enumerate() {
        let removed = if fixup.short {
            site.kind.near_len() - 2
        } else {
            0
        };
        prefix[index + 1] = prefix[index] + removed;
    }
}

fn displacement(target: usize, end: usize) -> i64 {
    // Both offsets have already been bounded by the native text size.
    target as i64 - end as i64
}

/// Rewrite a resolved body and translate its end-of-entry marker. The two
/// bounded sweeps catch newly reachable edges without unbounded re-layout.
/// Missing a shortening opportunity leaves a correct near branch.
pub(super) fn compact(
    bytes: &mut Vec<u8>,
    sites: &[Site],
    entry_end: &mut usize,
) -> Result<(), Diagnostic> {
    if sites.is_empty() {
        return Ok(());
    }
    let mut fixups = Vec::new();
    fixups
        .try_reserve_exact(sites.len())
        .map_err(|_| failure())?;
    let mut previous_end = 0;
    for site in sites {
        let end = site.start + site.kind.near_len();
        if site.start < previous_end || end > bytes.len() {
            return Err(failure());
        }
        // The body emitter has already resolved every site in the near
        // layout. Decode only its explicit four-byte displacement, never
        // scan the text for opcodes (it may contain inline data).
        let delta = i32::from_le_bytes(bytes[end - 4..end].try_into().map_err(|_| failure())?);
        let old_target = usize::try_from(end as i64 + i64::from(delta))
            .ok()
            .filter(|&offset| offset <= bytes.len())
            .ok_or_else(failure)?;
        fixups.push(Fixup {
            target_prefix: prefix_at(sites, old_target)?,
            old_target,
            short: false,
        });
        previous_end = end;
    }

    let entry_prefix = prefix_at(sites, *entry_end)?;
    let mut prefix = Vec::new();
    prefix
        .try_reserve_exact(sites.len() + 1)
        .map_err(|_| failure())?;
    prefix.resize(sites.len() + 1, 0);
    for _ in 0..2 {
        let mut changed = false;
        for (index, (site, fixup)) in sites.iter().zip(&mut fixups).enumerate() {
            if fixup.short || site.kind.short_opcode().is_none() {
                continue;
            }
            let start = site.start - prefix[index];
            let target = fixup.old_target - prefix[fixup.target_prefix];
            // A forward target moves with the shortening of this site;
            // a backward (or self) target does not.
            let own_removed = if fixup.target_prefix > index {
                site.kind.near_len() - 2
            } else {
                0
            };
            if i8::try_from(displacement(target - own_removed, start + 2)).is_ok() {
                fixup.short = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
        // Shortening other intervening branches only brings the target
        // closer, so previously selected encodings always stay in range.
        removed_before(sites, &fixups, &mut prefix);
    }

    let removed = prefix[sites.len()];
    if removed == 0 {
        return Ok(());
    }
    let mut compact = Vec::new();
    compact
        .try_reserve_exact(bytes.len() - removed)
        .map_err(|_| failure())?;
    let mut copied = 0;
    for (site, fixup) in sites.iter().zip(fixups) {
        compact.extend_from_slice(&bytes[copied..site.start]);
        let original_end = site.start + site.kind.near_len();
        let target = fixup.old_target - prefix[fixup.target_prefix];
        if fixup.short {
            let delta =
                i8::try_from(displacement(target, compact.len() + 2)).map_err(|_| failure())?;
            compact
                .extend_from_slice(&[site.kind.short_opcode().ok_or_else(failure)?, delta as u8]);
        } else {
            let delta = i32::try_from(displacement(target, compact.len() + site.kind.near_len()))
                .map_err(|_| failure())?;
            compact.extend_from_slice(&bytes[site.start..original_end - 4]);
            compact.extend_from_slice(&delta.to_le_bytes());
        }
        copied = original_end;
    }
    compact.extend_from_slice(&bytes[copied..]);
    *entry_end -= prefix[entry_prefix];
    *bytes = compact;
    Ok(())
}

#[cfg(test)]
mod tests;
