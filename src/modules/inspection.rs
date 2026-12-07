//! Immutable tooling views, reusing resolved signatures rather than cloning them.
use super::*;
use crate::{
    diagnostics::{Location, LocationTracker},
    resolver::FunctionInfo,
};
use std::{
    collections::{HashSet, VecDeque},
    ops::Range,
};

/// A multi-source rebuild plan bound to the checked program it describes.
///
/// Source IDs are local to this compilation. Recompute the plan after reloading
/// a graph; this query does not discover added imports, read files or run code.
pub struct ModuleImpactPlan<'a> {
    pub(super) program: &'a ModuleProgram,
    pub(super) files: Vec<(SourceId, usize)>,
    pub(super) changed_count: usize,
    pub(super) report: ImpactReport,
}

impl ModuleImpactPlan<'_> {
    /// Unique changed source IDs, in discovery order.
    pub fn changed(&self) -> impl ExactSizeIterator<Item = SourceId> + '_ {
        self.files[..self.changed_count].iter().map(|&(id, _)| id)
    }

    /// Affected modules ordered by shortest distance to any edit, then ID.
    pub fn affected(&self) -> &[(SourceId, usize)] {
        &self.files
    }

    /// A deterministic shortest-route witness per affected file. Follow the
    /// direct dependency at each step until a changed module (None) is reached.
    pub fn witnesses(
        &self,
    ) -> impl ExactSizeIterator<Item = (SourceId, usize, Option<SourceId>)> + '_ {
        self.files
            .iter()
            .zip(&self.report.next_hops)
            .map(|(&(id, distance), &hop)| (id, distance, hop))
    }

    /// Dependency-first waves over the union, not a union of individual waves.
    /// Even an edited module may have to wait for another edited dependency.
    pub fn rebuild_waves(&self) -> &[Vec<SourceId>] {
        &self.report.waves
    }

    /// Display one plan without re-traversing the graph.
    pub fn write_text(&self, out: &mut impl io::Write) -> io::Result<()> {
        write!(out, "module impact for")?;
        for id in self.changed() {
            write!(out, " [{id}]")?;
        }
        writeln!(out, ": {} affected", self.files.len())?;
        self.program
            .write_impact_body(&self.files, &self.report, out)
    }
}

pub(super) struct ImpactReport {
    pub waves: Vec<Vec<SourceId>>,
    pub next_hops: Vec<Option<SourceId>>,
}

/// A validated import declaration. All spans use the program's source map.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportInfo {
    pub source: SourceId,
    pub target: SourceId,
    pub path: String,
    pub alias: String,
    pub span: Span,
    pub path_span: Span,
    pub alias_span: Span,
}

/// Backward-compatible spelling for the same validated shortest import route.
pub type ImportPath<'a> = ImportRoute<'a>;

/// Validated file-local span and one-based Unicode-scalar locations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceLocation {
    pub source: SourceId,
    pub span: Span,
    pub start: Location,
    pub end: Location,
}

#[derive(Debug, Clone)]
pub(super) struct Inspection {
    imports: Vec<ImportInfo>,
    import_ranges: Vec<Range<usize>>,
    function_ranges: Vec<Range<usize>>,
    forward: Vec<Vec<SourceId>>,
    reverse: Vec<Vec<SourceId>>,
}
impl Inspection {
    pub(super) fn new(parsed: &[ParsedModule], modules: &[ModuleInfo]) -> Self {
        let mut result = Self {
            imports: Vec::new(),
            import_ranges: Vec::new(),
            function_ranges: Vec::new(),
            forward: vec![Vec::new(); modules.len()],
            reverse: vec![Vec::new(); modules.len()],
        };
        let mut function = 0;
        for (id, module) in parsed.iter().enumerate() {
            let start = result.imports.len();
            let mut seen = HashSet::new();
            for (import, target) in &module.dependencies {
                result.imports.push(ImportInfo {
                    source: id,
                    target: *target,
                    path: import.path.clone(),
                    alias: import.alias.clone(),
                    span: import.statement_span,
                    path_span: import.span,
                    alias_span: import.alias_span,
                });
                if seen.insert(*target) {
                    result.forward[id].push(*target);
                    result.reverse[*target].push(id);
                }
            }
            result.import_ranges.push(start..result.imports.len());
            let count = modules[id]
                .symbols
                .iter()
                .filter(|s| matches!(&s.kind, SymbolKind::Function { .. }))
                .count();
            result.function_ranges.push(function..function + count);
            function += count;
        }
        result
    }
    /// Linked function indices, excluding non-function module symbols.
    pub(super) fn function_range(&self, source: SourceId) -> Option<Range<usize>> {
        self.function_ranges.get(source).cloned()
    }

    pub(super) fn function_count(&self) -> usize {
        self.function_ranges.last().map_or(0, |range| range.end)
    }
}

/// A shortest route through a statically checked source graph.
#[derive(Debug)]
pub struct ImportRoute<'a> {
    pub(super) program: &'a ModuleProgram,
    pub(super) source: SourceId,
    pub(super) target: SourceId,
    pub(super) imports: Vec<&'a ImportInfo>,
}

impl ImportRoute<'_> {
    pub fn source(&self) -> SourceId {
        self.source
    }

    pub fn target(&self) -> SourceId {
        self.target
    }

    /// Import declarations in traversal order, retaining parallel edge aliases.
    pub fn imports(&self) -> &[&ImportInfo] {
        &self.imports
    }

    /// Write a route without emitting source contents or evaluating statements.
    pub fn write_text(&self, out: &mut impl io::Write) -> io::Result<()> {
        let files = &self.program.sources.files;
        writeln!(
            out,
            "import route [{}] {:?} -> [{}] {:?}: {} hops",
            self.source,
            files[self.source].name,
            self.target,
            files[self.target].name,
            self.imports.len()
        )?;
        for import in &self.imports {
            let location = self
                .program
                .sources
                .locate_span(import.path_span)
                .expect("validated import has a source span");
            writeln!(
                out,
                "  [{}] {:?} imports {:?} as {:?} -> [{}] {:?} @ {}:{}",
                import.source,
                files[import.source].name,
                import.path,
                import.alias,
                import.target,
                files[import.target].name,
                location.start.line,
                location.start.column
            )?;
        }
        Ok(())
    }
}

impl ModuleProgram {
    /// Shortest directed route; equal lengths favor earlier declarations.
    /// Unknown/unreachable IDs return None. A valid identity route has no hops.
    pub fn import_path(&self, source: SourceId, target: SourceId) -> Option<ImportRoute<'_>> {
        self.modules.get(source)?;
        self.modules.get(target)?;
        let mut route = ImportRoute {
            program: self,
            source,
            target,
            imports: Vec::new(),
        };
        let mut previous = vec![None; self.modules.len()];
        let mut work = VecDeque::from([source]);
        while let Some(id) = work.pop_front() {
            if id == target {
                let mut id = id;
                while id != source {
                    let hop: &ImportInfo = previous[id]?;
                    route.imports.push(hop);
                    id = hop.source;
                }
                route.imports.reverse();
                return Some(route);
            }
            for import in self.imports_in(id)? {
                if import.target != source && previous[import.target].is_none() {
                    previous[import.target] = Some(import);
                    work.push_back(import.target);
                }
            }
        }
        None
    }

    /// All import declarations, in module discovery then declaration order.
    pub fn imports(&self) -> &[ImportInfo] {
        &self.inspection.imports
    }
    pub fn imports_in(&self, source: SourceId) -> Option<&[ImportInfo]> {
        let range = self.inspection.import_ranges.get(source)?.clone();
        Some(&self.inspection.imports[range])
    }
    /// Unique direct targets in first-import order. Invalid IDs return None.
    pub fn dependencies(&self, source: SourceId) -> Option<&[SourceId]> {
        self.inspection.forward.get(source).map(Vec::as_slice)
    }
    /// Unique direct importers in source discovery order.
    pub fn dependents(&self, source: SourceId) -> Option<&[SourceId]> {
        self.inspection.reverse.get(source).map(Vec::as_slice)
    }
    /// Reachable targets in source discovery order, excluding the queried file.
    pub fn transitive_dependencies(&self, source: SourceId) -> Option<Vec<SourceId>> {
        closure(&self.inspection.forward, source)
    }
    /// Reachable importers in source discovery order, excluding the queried file.
    pub fn transitive_dependents(&self, source: SourceId) -> Option<Vec<SourceId>> {
        closure(&self.inspection.reverse, source)
    }
    /// Files that may be affected by a change, including the changed file.
    ///
    /// Pairs contain the source ID and the minimum number of import edges
    /// to that file from an affected importer. Equal distances are ordered by
    /// source ID. The analysis is conservative: source changes that do not
    /// alter exported behavior can still appear in this list.
    pub fn module_impact(&self, source: SourceId) -> Option<Vec<(SourceId, usize)>> {
        self.impact_distances(&[source])
    }

    /// Plan a batch of edits in a single reverse traversal. The input may
    /// contain repeated IDs in any order. Empty or unknown IDs yield None;
    /// no partial plan is returned. Changed modules have distance zero even
    /// when another changed module is among their dependencies.
    pub fn plan_module_impact(&self, changed: &[SourceId]) -> Option<ModuleImpactPlan<'_>> {
        let files = self.impact_distances(changed)?;
        let changed_count = files.partition_point(|&(_, distance)| distance == 0);
        let report = self.impact_report(&files).ok()?;
        Some(ModuleImpactPlan {
            program: self,
            files,
            changed_count,
            report,
        })
    }

    fn impact_distances(&self, changed: &[SourceId]) -> Option<Vec<(SourceId, usize)>> {
        if changed.is_empty() {
            return None;
        }
        let mut distances = vec![None; self.modules.len()];
        let mut work = VecDeque::new();
        for &source in changed {
            let slot = distances.get_mut(source)?;
            if slot.is_none() {
                *slot = Some(0);
                work.push_back(source);
            }
        }
        while let Some(id) = work.pop_front() {
            let next_distance = distances[id].unwrap() + 1;
            for &importer in &self.inspection.reverse[id] {
                if distances[importer].is_none() {
                    distances[importer] = Some(next_distance);
                    work.push_back(importer);
                }
            }
        }
        let mut result: Vec<_> = distances
            .into_iter()
            .enumerate()
            .filter_map(|(id, distance)| distance.map(|distance| (id, distance)))
            .collect();
        result.sort_unstable_by_key(|&(id, distance)| (distance, id));
        Some(result)
    }

    /// Dependency-first waves of affected modules, with stable source-ID order.
    ///
    /// Only dependencies among affected modules constrain the waves: any
    /// unaffected dependencies are assumed to have been built already.
    /// Each module appears once. Modules in the same wave have no import edge
    /// between them, so a build orchestrator may process those in parallel.
    pub fn module_rebuild_waves(&self, source: SourceId) -> Option<Vec<Vec<SourceId>>> {
        self.waves_for_impact(&self.module_impact(source)?)
    }

    fn waves_for_impact(&self, impact: &[(SourceId, usize)]) -> Option<Vec<Vec<SourceId>>> {
        let mut affected = vec![false; self.modules.len()];
        for &(id, _) in impact {
            affected[id] = true;
        }
        let mut unfinished = vec![0; self.modules.len()];
        let mut wave = Vec::new();
        for &(id, _) in impact {
            unfinished[id] = self.inspection.forward[id]
                .iter()
                .filter(|&&dependency| affected[dependency])
                .count();
            if unfinished[id] == 0 {
                wave.push(id);
            }
        }
        let mut waves = Vec::new();
        let mut processed = 0;
        while !wave.is_empty() {
            wave.sort_unstable();
            let mut next_wave = Vec::new();
            for &id in &wave {
                for &importer in &self.inspection.reverse[id] {
                    if affected[importer] {
                        unfinished[importer] -= 1;
                        if unfinished[importer] == 0 {
                            next_wave.push(importer);
                        }
                    }
                }
            }
            processed += wave.len();
            waves.push(wave);
            wave = next_wave;
        }
        // Validated module programs are acyclic. Do not return an incomplete
        // plan if that invariant is broken by a future graph producer.
        (processed == impact.len()).then_some(waves)
    }

    pub(super) fn validated_impact_report(
        &self,
        source: SourceId,
        files: &[(SourceId, usize)],
    ) -> io::Result<ImpactReport> {
        if self.module_impact(source).as_deref() != Some(files) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "module impact does not match this source",
            ));
        }
        self.impact_report(files)
    }

    fn impact_report(&self, files: &[(SourceId, usize)]) -> io::Result<ImpactReport> {
        let waves = self
            .waves_for_impact(files)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "cyclic impact graph"))?;
        let mut distances = vec![None; self.modules.len()];
        for &(id, distance) in files {
            distances[id] = Some(distance);
        }
        let mut next_hops = Vec::with_capacity(files.len());
        for &(id, distance) in files {
            let next_hop = if let Some(shorter) = distance.checked_sub(1) {
                // A shortest route always starts with an import one hop closer.
                // Break ties by source ID, independently of declaration order.
                let hop = self.inspection.forward[id]
                    .iter()
                    .copied()
                    .filter(|&dependency| distances[dependency] == Some(shorter))
                    .min()
                    .ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidInput, "missing impact witness")
                    })?;
                Some(hop)
            } else {
                None
            };
            next_hops.push(next_hop);
        }
        Ok(ImpactReport { waves, next_hops })
    }

    /// Write an impact report. The input pairs are returned by `module_impact`.
    pub fn write_module_impact_text(
        &self,
        source: SourceId,
        files: &[(SourceId, usize)],
        out: &mut impl io::Write,
    ) -> io::Result<()> {
        let report = self.validated_impact_report(source, files)?;
        writeln!(
            out,
            "module impact for [{source}]: {} affected",
            files.len()
        )?;
        self.write_impact_body(files, &report, out)
    }

    fn write_impact_body(
        &self,
        files: &[(SourceId, usize)],
        report: &ImpactReport,
        out: &mut impl io::Write,
    ) -> io::Result<()> {
        for (&(id, distance), &next_hop) in files.iter().zip(&report.next_hops) {
            let file = self.sources.files.get(id).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "invalid impact source ID")
            })?;
            write!(out, "  [{id}] {:?}: {distance} hops", file.name)?;
            if let Some(hop) = next_hop {
                write!(out, " via [{hop}]")?;
            }
            writeln!(out)?;
        }
        writeln!(out, "rebuild waves (dependency first):")?;
        for (index, wave) in report.waves.iter().enumerate() {
            write!(out, "  wave {index}:")?;
            for id in wave {
                write!(out, " [{id}]")?;
            }
            writeln!(out)?;
        }
        Ok(())
    }

    /// Pair original module symbols with borrowed resolved function metadata.
    /// FunctionInfo.name is an internal execution identity; use SymbolInfo.name
    /// for the original declaration name. No defaults/contracts are evaluated.
    pub fn functions_in(
        &self,
        source: SourceId,
    ) -> Option<impl Iterator<Item = (&SymbolInfo, &FunctionInfo)>> {
        let module = self.modules.get(source)?;
        let range = self.inspection.function_ranges.get(source)?.clone();
        Some(
            module
                .symbols
                .iter()
                .filter(|s| matches!(&s.kind, SymbolKind::Function { .. }))
                .zip(self.program.functions()[range].iter()),
        )
    }

    /// Write a deterministic static inventory without evaluating Scarp code.
    /// Loader-provided filenames are escaped. I/O errors preserve their kind;
    /// earlier inventory bytes may remain after a writer failure.
    ///
    /// ```
    /// use scarp::modules::{self, MemorySourceLoader, ModuleLimits};
    /// let mut loader = MemorySourceLoader::new();
    /// loader.insert("main.srp", "import \"lib.srp\" as lib; print(1/0);")?;
    /// loader.insert("lib.srp", "pub bind value=3;")?;
    /// let program = modules::compile_with_loader("main.srp", &loader, ModuleLimits::default())?;
    /// assert_eq!(program.dependencies(0), Some([1].as_slice()));
    /// let mut inventory = Vec::new();
    /// program.write_inspection(&mut inventory)?;
    /// assert!(String::from_utf8(inventory)?.contains("pub bind value: integer"));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn write_inspection(&self, out: &mut impl io::Write) -> io::Result<()> {
        writeln!(
            out,
            "modules: {}, imports: {}",
            self.modules.len(),
            self.imports().len()
        )?;
        for module in &self.modules {
            let id = module.source;
            let file = &self.sources.files[id];
            let source = self.sources.source(id).unwrap();
            writeln!(out, "module [{id}] {:?}", file.name)?;
            let imports = self.imports_in(id).unwrap();
            if imports.is_empty() {
                writeln!(out, "  imports: none")?;
            }
            let mut positions = LocationTracker::new(source);
            for import in imports {
                let at = positions.at(import.path_span.start - file.start);
                writeln!(
                    out,
                    "  import {} = {:?} -> [{}] @ {}:{}",
                    import.alias, import.path, import.target, at.line, at.column
                )?;
            }
            write_ids(out, "dependencies", self.dependencies(id).unwrap())?;
            write_ids(out, "dependents", self.dependents(id).unwrap())?;
            if module.symbols.is_empty() {
                writeln!(out, "  symbols: none")?;
            }
            let mut functions = self.functions_in(id).unwrap();
            let mut positions = LocationTracker::new(source);
            for symbol in &module.symbols {
                let visibility = if symbol.public { "pub" } else { "private" };
                let at = positions.at(symbol.span.start - file.start);
                match &symbol.kind {
                    SymbolKind::Record { fields } => {
                        write!(out, "  {visibility} record {} {{", symbol.name)?;
                        for (index, (name, kind)) in fields.iter().enumerate() {
                            if index != 0 {
                                out.write_all(b", ")?;
                            }
                            write!(out, "{name}: {kind}")?;
                        }
                        out.write_all(b"}")?;
                    }
                    SymbolKind::Variant { cases } => {
                        write!(out, "  {visibility} variant {} {{", symbol.name)?;
                        for (index, (tag, payload)) in cases.iter().enumerate() {
                            if index != 0 {
                                out.write_all(b", ")?;
                            }
                            write!(out, "{tag}")?;
                            if let Some(kind) = payload {
                                write!(out, "({kind})")?;
                            }
                        }
                        out.write_all(b"}")?;
                    }
                    SymbolKind::Constant(kind) => {
                        write!(out, "  {visibility} bind {}: {kind}", symbol.name)?
                    }
                    SymbolKind::Function { result, pure, .. } => {
                        let (_, function) = functions.next().unwrap();
                        write!(
                            out,
                            "  {visibility} {}funcra {}",
                            if *pure { "pure " } else { "" },
                            symbol.name
                        )?;
                        crate::resolver::write_type_parameters(out, &function.type_parameters)?;
                        write!(out, "(")?;
                        for (index, parameter) in function.parameters.iter().enumerate() {
                            if index != 0 {
                                write!(out, ", ")?;
                            }
                            write!(
                                out,
                                "{}: {}{}",
                                parameter.name,
                                parameter.kind,
                                if parameter.default.is_some() {
                                    " = <default>"
                                } else {
                                    ""
                                }
                            )?;
                        }
                        write!(out, ") -> {result}")?;
                    }
                }
                writeln!(out, " @ {}:{}", at.line, at.column)?;
            }
        }
        Ok(())
    }
}

fn closure(links: &[Vec<SourceId>], source: SourceId) -> Option<Vec<SourceId>> {
    links.get(source)?;
    let mut seen = vec![false; links.len()];
    let mut stack = vec![source];
    seen[source] = true;
    while let Some(id) = stack.pop() {
        // Mark on discovery, not removal. Dense overlapping branches can
        // otherwise queue the same target repeatedly before visiting it.
        for &next in &links[id] {
            if !seen[next] {
                seen[next] = true;
                stack.push(next);
            }
        }
    }
    Some(
        seen.into_iter()
            .enumerate()
            .filter_map(|(id, yes)| (yes && id != source).then_some(id))
            .collect(),
    )
}
fn write_ids(out: &mut impl io::Write, label: &str, ids: &[SourceId]) -> io::Result<()> {
    write!(out, "  {label}: ")?;
    if ids.is_empty() {
        write!(out, "none")?;
    }
    for (index, id) in ids.iter().enumerate() {
        if index != 0 {
            write!(out, ", ")?;
        }
        write!(out, "[{id}]")?;
    }
    writeln!(out)
}
