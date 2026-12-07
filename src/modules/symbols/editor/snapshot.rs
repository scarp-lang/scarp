//! An opt-in immutable, revision-checked editor view of a symbol snapshot.
//!
//! The caller owns document revisions and must pass the *current revisions for
//! every file in the loaded graph* on each independent query or checked
//! navigation view. Any mismatch invalidates the complete graph, not just
//! the source containing the cursor.

use super::{Utf16Position, Utf16Range};
use crate::modules::{
    symbols::{SymbolDefinition, SymbolId, SymbolIndex, SymbolReference},
    SourceId, SourceLocation,
};
use std::{error::Error, fmt, sync::Arc};

/// Maximum retained line records across the graph. Independent of IndexLimits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EditorLimits {
    pub max_lines: usize,
}
impl Default for EditorLimits {
    fn default() -> Self {
        Self { max_lines: 262_144 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditorBuildError {
    VersionCount { expected: usize, actual: usize },
    LineLimit,
    LineNumberLimit,
    Allocation,
}
impl fmt::Display for EditorBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VersionCount { expected, actual } => {
                write!(
                    f,
                    "expected {expected} document revisions; received {actual}"
                )
            }
            Self::LineLimit => f.write_str("editor line index limit exceeded"),
            Self::LineNumberLimit => {
                f.write_str("editor line number exceeds UTF-16 protocol range")
            }
            Self::Allocation => f.write_str("could not reserve editor line index"),
        }
    }
}
impl Error for EditorBuildError {}

/// A stale graph is distinct from invalid coordinates and a valid non-symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditorQueryError {
    VersionCount {
        expected: usize,
        actual: usize,
    },
    StaleVersion {
        source: SourceId,
        indexed: u64,
        current: u64,
    },
    UnknownSource,
    InvalidCoordinate,
    UnknownSymbol,
}
impl fmt::Display for EditorQueryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VersionCount { expected, actual } => {
                write!(
                    f,
                    "expected {expected} document revisions; received {actual}"
                )
            }
            Self::StaleVersion {
                source,
                indexed,
                current,
            } => write!(
                f,
                "stale source {source}: indexed revision {indexed}, current revision {current}"
            ),
            Self::UnknownSource => f.write_str("unknown source file"),
            Self::InvalidCoordinate => f.write_str("invalid UTF-16 or UTF-8 source coordinate"),
            Self::UnknownSymbol => f.write_str("unknown symbol ID for this editor snapshot"),
        }
    }
}
impl Error for EditorQueryError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Line {
    start: usize,
    end: usize, // Content end; CR/LF bytes are excluded.
}
#[derive(Debug)]
struct EditorData {
    files: Vec<FileCoordinates>,
    total_lines: usize,
}

/// Read-only editor coordinates bound to one successful compilation and its
/// caller-supplied revisions. Clones share both original sources and line tables.
#[derive(Debug, Clone)]
pub struct EditorSnapshot {
    index: SymbolIndex,
    versions: Arc<Vec<u64>>,
    data: Arc<EditorData>,
}

/// A borrowed navigation view for one stable host revision set.
///
/// Create a new view whenever any document, workspace generation, or
/// import resolution changes. The host must keep that workspace view current
/// throughout a navigation operation and still gate asynchronous publication
/// on its workspace generation. A successful view does not track edits.
#[derive(Debug, Clone, Copy)]
pub struct EditorNavigation<'snapshot, 'revisions> {
    snapshot: &'snapshot EditorSnapshot,
    _revisions: &'revisions [u64],
}

/// One original reference paired with its half-open UTF-16 editor range.
/// The reference still carries the owning SourceId, kind, and target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EditorReferenceRange<'snapshot> {
    pub reference: &'snapshot SymbolReference,
    pub range: Utf16Range,
}

impl<'snapshot, 'revisions> EditorNavigation<'snapshot, 'revisions> {
    /// Return the original file-local byte boundary, or a typed error.
    pub fn utf16_to_byte(
        &self,
        source: SourceId,
        position: Utf16Position,
    ) -> Result<usize, EditorQueryError> {
        let (text, coordinates) = self.snapshot.file_coordinates(source)?;
        coordinates
            .byte_at(text, position)
            .ok_or(EditorQueryError::InvalidCoordinate)
    }

    /// Convert a file-local UTF-8 byte boundary using the retained line index.
    pub fn byte_to_utf16(
        &self,
        source: SourceId,
        byte: usize,
    ) -> Result<Utf16Position, EditorQueryError> {
        let (text, coordinates) = self.snapshot.file_coordinates(source)?;
        coordinates
            .position_at(text, byte)
            .ok_or(EditorQueryError::InvalidCoordinate)
    }

    /// A valid offset without a link returns None, not an error.
    pub fn goto_definition(
        &self,
        source: SourceId,
        position: Utf16Position,
    ) -> Result<Option<&'snapshot SymbolDefinition>, EditorQueryError> {
        let byte = self.utf16_to_byte(source, position)?;
        Ok(self.snapshot.index.goto_definition(source, byte))
    }

    pub fn utf16_range(&self, location: SourceLocation) -> Result<Utf16Range, EditorQueryError> {
        self.snapshot.range_current(location)
    }

    /// Borrow all occurrences of one snapshot-local symbol, in source order.
    pub fn find_references(
        &self,
        id: SymbolId,
    ) -> Result<impl Iterator<Item = &'snapshot SymbolReference> + 'snapshot, EditorQueryError>
    {
        self.snapshot.references_current(id)
    }

    /// Convert references lazily, without allocating a result list or
    /// rechecking every document revision for each occurrence.
    pub fn find_reference_ranges(
        &self,
        id: SymbolId,
    ) -> Result<
        impl Iterator<Item = Result<EditorReferenceRange<'snapshot>, EditorQueryError>> + 'snapshot,
        EditorQueryError,
    > {
        self.snapshot.reference_ranges_current(id)
    }
}

fn append_line(
    lines: &mut Vec<Line>,
    total: &mut usize,
    limits: EditorLimits,
    line: Line,
) -> Result<(), EditorBuildError> {
    if *total >= limits.max_lines {
        return Err(EditorBuildError::LineLimit);
    }
    if u32::try_from(lines.len()).is_err() {
        return Err(EditorBuildError::LineNumberLimit);
    }
    lines
        .try_reserve(1)
        .map_err(|_| EditorBuildError::Allocation)?;
    lines.push(line);
    *total += 1;
    Ok(())
}

// At most one entry per 256 source bytes; no per-line checkpoint
// allocation or additional per-line metadata. UTF-8 scalars may move a
// checkpoint up to three bytes past the intended boundary.
const CHECKPOINT_STRIDE: usize = 256;

#[derive(Debug, Clone, Copy)]
struct Checkpoint {
    byte: usize,
    units: u32,
}
#[derive(Debug)]
struct FileCoordinates {
    lines: Vec<Line>,
    checkpoints: Vec<Checkpoint>,
}

impl FileCoordinates {
    fn index(
        source: &str,
        total: &mut usize,
        limits: EditorLimits,
    ) -> Result<Self, EditorBuildError> {
        let bytes = source.as_bytes();
        let mut index = Self {
            lines: Vec::new(),
            checkpoints: Vec::new(),
        };
        let mut start = 0;
        let mut offset = 0;
        while offset < bytes.len() {
            let byte = bytes[offset];
            if byte == b'\n' || byte == b'\r' {
                index.push_line(source, total, limits, Line { start, end: offset })?;
                if byte == b'\r' && bytes.get(offset + 1) == Some(&b'\n') {
                    offset += 1;
                }
                start = offset + 1;
            }
            offset += 1;
        }
        index.push_line(
            source,
            total,
            limits,
            Line {
                start,
                end: bytes.len(),
            },
        )?;
        Ok(index)
    }

    fn push_line(
        &mut self,
        source: &str,
        total: &mut usize,
        limits: EditorLimits,
        line: Line,
    ) -> Result<(), EditorBuildError> {
        append_line(&mut self.lines, total, limits, line)?;
        if line.end - line.start <= CHECKPOINT_STRIDE {
            return Ok(());
        }
        let mut last = 0;
        let mut units = 0u32;
        for (relative, scalar) in source[line.start..line.end].char_indices() {
            if relative - last >= CHECKPOINT_STRIDE {
                self.checkpoints
                    .try_reserve(1)
                    .map_err(|_| EditorBuildError::Allocation)?;
                self.checkpoints.push(Checkpoint {
                    byte: line.start + relative,
                    units,
                });
                last = relative;
            }
            // Keep the same query-time rejection if a caller admits files
            // larger than the representable UTF-16 coordinate range.
            let Some(next) = units.checked_add(scalar.len_utf16() as u32) else {
                break;
            };
            units = next;
        }
        Ok(())
    }

    fn line_checkpoints(&self, line: Line) -> &[Checkpoint] {
        let start = self
            .checkpoints
            .partition_point(|point| point.byte < line.start);
        let end = self.checkpoints[start..].partition_point(|point| point.byte < line.end);
        &self.checkpoints[start..start + end]
    }

    fn byte_at(&self, source: &str, at: Utf16Position) -> Option<usize> {
        let line = *self.lines.get(at.line as usize)?;
        let anchor = if line.end - line.start <= CHECKPOINT_STRIDE {
            Checkpoint {
                byte: line.start,
                units: 0,
            }
        } else {
            nearest(
                self.line_checkpoints(line),
                |point| point.units <= at.character,
                line.start,
            )
        };
        let contents = source.get(anchor.byte..line.end)?;
        let mut units = anchor.units;
        for (offset, scalar) in contents.char_indices() {
            if units == at.character {
                return Some(anchor.byte + offset);
            }
            units = units.checked_add(scalar.len_utf16() as u32)?;
            if units > at.character {
                return None;
            }
        }
        (units == at.character).then_some(line.end)
    }

    fn position_at(&self, source: &str, byte: usize) -> Option<Utf16Position> {
        if !source.is_char_boundary(byte) {
            return None;
        }
        let id = self
            .lines
            .partition_point(|line| line.start <= byte)
            .checked_sub(1)?;
        let line = self.lines[id];
        if byte > line.end {
            return None; // Inside CRLF, outside the line contents.
        }
        // Absolute bytes are already ordered across the entire file. The
        // preceding point belongs to this line only if it follows its start.
        let anchor = if byte - line.start >= CHECKPOINT_STRIDE {
            let candidate = nearest(&self.checkpoints, |point| point.byte <= byte, line.start);
            if candidate.byte >= line.start {
                candidate
            } else {
                Checkpoint {
                    byte: line.start,
                    units: 0,
                }
            }
        } else {
            Checkpoint {
                byte: line.start,
                units: 0,
            }
        };
        let contents = source.get(anchor.byte..byte)?;
        let units = contents.chars().try_fold(anchor.units, |units, scalar| {
            units.checked_add(scalar.len_utf16() as u32)
        })?;
        Some(Utf16Position::new(u32::try_from(id).ok()?, units))
    }
}

fn nearest(
    checkpoints: &[Checkpoint],
    predicate: impl FnMut(&Checkpoint) -> bool,
    start: usize,
) -> Checkpoint {
    checkpoints
        .partition_point(predicate)
        .checked_sub(1)
        .map_or(
            Checkpoint {
                byte: start,
                units: 0,
            },
            |i| checkpoints[i],
        )
}

impl EditorSnapshot {
    /// Build a reusable line index. The version list is in SourceId order,
    /// exactly one entry per file returned by the compiled SourceMap.
    ///
    /// It is not safe to reuse this snapshot after an edit even when a cursor
    /// offset or SymbolId still happens to be valid. Callers must increment
    /// the changed file's revision and rebuild before querying again.
    pub fn new(
        index: &SymbolIndex,
        versions: &[u64],
        limits: EditorLimits,
    ) -> Result<Self, EditorBuildError> {
        let files = index.sources().files();
        if versions.len() != files.len() {
            return Err(EditorBuildError::VersionCount {
                expected: files.len(),
                actual: versions.len(),
            });
        }
        let mut coordinates = Vec::new();
        coordinates
            .try_reserve(files.len())
            .map_err(|_| EditorBuildError::Allocation)?;
        let mut total_lines = 0;
        for source in 0..files.len() {
            let text = index
                .sources()
                .source(source)
                .expect("source map file count is authoritative");
            coordinates.push(FileCoordinates::index(text, &mut total_lines, limits)?);
        }
        let mut retained_versions = Vec::new();
        retained_versions
            .try_reserve_exact(versions.len())
            .map_err(|_| EditorBuildError::Allocation)?;
        retained_versions.extend_from_slice(versions);
        Ok(Self {
            index: index.clone(),
            versions: Arc::new(retained_versions),
            data: Arc::new(EditorData {
                files: coordinates,
                total_lines,
            }),
        })
    }

    // The compilation cache calls this only after validating the exact source
    // graph and collecting one current revision for each of its sources.
    pub(in crate::modules) fn set_revisions(&mut self, versions: Vec<u64>) {
        debug_assert_eq!(versions.len(), self.versions.len());
        if self.versions.as_slice() != versions.as_slice() {
            self.versions = Arc::new(versions);
        }
    }

    pub fn symbols(&self) -> &SymbolIndex {
        &self.index
    }
    pub fn total_lines(&self) -> usize {
        self.data.total_lines
    }
    pub fn line_count(&self, source: SourceId) -> Option<usize> {
        self.data.files.get(source).map(|index| index.lines.len())
    }

    /// Check *all* loaded documents before any symbol/range lookup. A changed
    /// import invalidates entry-file navigation, even at an unchanged offset.
    pub fn ensure_current(&self, versions: &[u64]) -> Result<(), EditorQueryError> {
        if self.versions.len() != versions.len() {
            return Err(EditorQueryError::VersionCount {
                expected: self.versions.len(),
                actual: versions.len(),
            });
        }
        for (source, (&indexed, &current)) in self.versions.iter().zip(versions).enumerate() {
            if indexed != current {
                return Err(EditorQueryError::StaleVersion {
                    source,
                    indexed,
                    current,
                });
            }
        }
        Ok(())
    }

    /// Validate every loaded source revision once for multiple navigation calls.
    /// The host supplies a stable workspace snapshot for the lifetime of the
    /// view; it must not reuse the view against changed document state.
    pub fn checked_navigation<'snapshot, 'revisions>(
        &'snapshot self,
        versions: &'revisions [u64],
    ) -> Result<EditorNavigation<'snapshot, 'revisions>, EditorQueryError> {
        self.ensure_current(versions)?;
        Ok(EditorNavigation {
            snapshot: self,
            _revisions: versions,
        })
    }

    /// Return the original file-local byte boundary, or a typed error.
    pub fn utf16_to_byte(
        &self,
        versions: &[u64],
        source: SourceId,
        position: Utf16Position,
    ) -> Result<usize, EditorQueryError> {
        self.checked_navigation(versions)?
            .utf16_to_byte(source, position)
    }

    /// Binary-search the line and start from its nearest scalar checkpoint.
    pub fn byte_to_utf16(
        &self,
        versions: &[u64],
        source: SourceId,
        byte: usize,
    ) -> Result<Utf16Position, EditorQueryError> {
        self.checked_navigation(versions)?
            .byte_to_utf16(source, byte)
    }

    fn file_coordinates(
        &self,
        source: SourceId,
    ) -> Result<(&str, &FileCoordinates), EditorQueryError> {
        let text = self
            .index
            .sources()
            .source(source)
            .ok_or(EditorQueryError::UnknownSource)?;
        let coordinates = self
            .data
            .files
            .get(source)
            .ok_or(EditorQueryError::UnknownSource)?;
        Ok((text, coordinates))
    }

    /// Ok(None) means a valid coordinate without a symbol; errors mean the
    /// request is stale, the file is unknown, or the coordinate is malformed.
    pub fn goto_definition(
        &self,
        versions: &[u64],
        source: SourceId,
        position: Utf16Position,
    ) -> Result<Option<&SymbolDefinition>, EditorQueryError> {
        self.checked_navigation(versions)?
            .goto_definition(source, position)
    }

    pub fn utf16_range(
        &self,
        versions: &[u64],
        location: SourceLocation,
    ) -> Result<Utf16Range, EditorQueryError> {
        self.checked_navigation(versions)?.utf16_range(location)
    }

    fn range_current(&self, location: SourceLocation) -> Result<Utf16Range, EditorQueryError> {
        if location.span.start > location.span.end {
            return Err(EditorQueryError::InvalidCoordinate);
        }
        let (text, coordinates) = self.file_coordinates(location.source)?;
        let start = coordinates
            .position_at(text, location.span.start)
            .ok_or(EditorQueryError::InvalidCoordinate)?;
        let end = coordinates
            .position_at(text, location.span.end)
            .ok_or(EditorQueryError::InvalidCoordinate)?;
        Ok(Utf16Range { start, end })
    }

    /// Find references selected by an editor position in this exact snapshot.
    ///
    /// Resolve the coordinate and enumerate references together, without
    /// requiring the host to carry a numeric SymbolId between requests.
    /// Definition sites are excluded. Valid whitespace returns Ok(None);
    /// a selected symbol with no references returns Ok(Some(empty)).
    pub fn find_references_at<'a>(
        &'a self,
        versions: &[u64],
        source: SourceId,
        position: Utf16Position,
    ) -> Result<Option<impl Iterator<Item = &'a SymbolReference> + 'a>, EditorQueryError> {
        let definition = self.goto_definition(versions, source, position)?;
        Ok(definition.map(|symbol| self.index.find_references(symbol.id)))
    }

    /// Definition sites are excluded. All imported-file versions are checked
    /// before exposing any reference. Symbol IDs are snapshot-local dense
    /// offsets: this method rejects out-of-range IDs but cannot distinguish
    /// an in-range ID copied from another index. Use find_references_at for
    /// a fresh editor-position request.
    pub fn find_references<'a>(
        &'a self,
        versions: &[u64],
        id: SymbolId,
    ) -> Result<impl Iterator<Item = &'a SymbolReference> + 'a, EditorQueryError> {
        self.checked_navigation(versions)?.find_references(id)
    }

    /// Check the whole graph once, then return original references and UTF-16
    /// ranges lazily in stable source order. Definition sites are excluded.
    ///
    /// A stale graph or unknown symbol fails before any item is exposed.
    /// Individual invalid spans report an error instead of being clamped.
    pub fn find_reference_ranges<'a>(
        &'a self,
        versions: &[u64],
        id: SymbolId,
    ) -> Result<
        impl Iterator<Item = Result<EditorReferenceRange<'a>, EditorQueryError>> + 'a,
        EditorQueryError,
    > {
        self.checked_navigation(versions)?.find_reference_ranges(id)
    }

    fn references_current(
        &self,
        id: SymbolId,
    ) -> Result<impl Iterator<Item = &SymbolReference>, EditorQueryError> {
        if self.index.symbol(id).is_none() {
            return Err(EditorQueryError::UnknownSymbol);
        }
        Ok(self.index.find_references(id))
    }

    fn reference_ranges_current(
        &self,
        id: SymbolId,
    ) -> Result<
        impl Iterator<Item = Result<EditorReferenceRange<'_>, EditorQueryError>>,
        EditorQueryError,
    > {
        Ok(self.references_current(id)?.map(move |reference| {
            Ok(EditorReferenceRange {
                reference,
                range: self.range_current(reference.location)?,
            })
        }))
    }
}
