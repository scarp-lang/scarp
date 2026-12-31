//! Streaming versioned metadata. Local byte spans avoid rescanning source text.
use super::*;

use crate::json::string;

fn ids(out: &mut impl io::Write, values: &[SourceId]) -> io::Result<()> {
    out.write_all(b"[")?;
    for (index, value) in values.iter().enumerate() {
        if index != 0 {
            out.write_all(b",")?;
        }
        write!(out, "{value}")?;
    }
    out.write_all(b"]")
}
fn span(out: &mut impl io::Write, file: &SourceFile, value: Span) -> io::Result<()> {
    write!(
        out,
        "[{},{}]",
        value.start - file.start,
        value.end - file.start
    )
}

impl super::inspection::ImportRoute<'_> {
    /// Stream schema v1, preserving each hop's file-local UTF-8 byte spans.
    pub fn write_json(&self, out: &mut impl io::Write) -> io::Result<()> {
        write!(out, "{{\"schema_version\":1,\"kind\":\"scarp.import-route\",\"source\":{},\"target\":{},\"imports\":[",
            self.source, self.target)?;
        for (index, import) in self.imports.iter().enumerate() {
            if index != 0 {
                out.write_all(b",")?;
            }
            let file = &self.program.sources.files[import.source];
            write!(
                out,
                "{{\"source\":{},\"target\":{},\"path\":",
                import.source, import.target
            )?;
            string(out, &import.path)?;
            out.write_all(b",\"alias\":")?;
            string(out, &import.alias)?;
            out.write_all(b",\"span\":")?;
            span(out, file, import.span)?;
            out.write_all(b",\"path_span\":")?;
            span(out, file, import.path_span)?;
            out.write_all(b",\"alias_span\":")?;
            span(out, file, import.alias_span)?;
            out.write_all(b"}")?;
        }
        out.write_all(b"]}\n")
    }
}

impl ModuleImpactPlan<'_> {
    /// Stream the multi-edit schema. A single unique change uses the original
    /// v1 schema byte for byte; v2 replaces source with a sorted sources list.
    pub fn write_json(&self, out: &mut impl io::Write) -> io::Result<()> {
        if self.changed_count == 1 {
            self.program.write_impact_header(self.files[0].0, out)?;
        } else {
            out.write_all(b"{\"schema_version\":2,\"kind\":\"scarp.module-impact\",\"sources\":[")?;
            for (i, id) in self.changed().enumerate() {
                if i != 0 {
                    out.write_all(b",")?;
                }
                write!(out, "{id}")?;
            }
            out.write_all(b"],\"affected\":[")?;
        }
        self.program
            .write_impact_json_body(&self.files, &self.report, out)
    }
}

impl ModuleProgram {
    /// Write schema v1 impact data without reading or exposing source text.
    pub fn write_module_impact_json(
        &self,
        source: SourceId,
        files: &[(SourceId, usize)],
        out: &mut impl io::Write,
    ) -> io::Result<()> {
        let report = self.validated_impact_report(source, files)?;
        self.write_impact_header(source, out)?;
        self.write_impact_json_body(files, &report, out)
    }

    fn write_impact_header(&self, source: SourceId, out: &mut impl io::Write) -> io::Result<()> {
        write!(out, "{{\"schema_version\":1,\"kind\":\"scarp.module-impact\",\"source\":{source},\"affected\":[")
    }

    fn write_impact_json_body(
        &self,
        files: &[(SourceId, usize)],
        report: &inspection::ImpactReport,
        out: &mut impl io::Write,
    ) -> io::Result<()> {
        for (index, (&(id, distance), &next_hop)) in files.iter().zip(&report.next_hops).enumerate()
        {
            if index != 0 {
                out.write_all(b",")?;
            }
            let file = self.sources.files.get(id).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "invalid impact source ID")
            })?;
            write!(out, "{{\"source\":{id},\"distance\":{distance},\"name\":")?;
            string(out, &file.name)?;
            match next_hop {
                Some(hop) => write!(out, ",\"next_hop\":{hop}}}")?,
                None => out.write_all(b",\"next_hop\":null}")?,
            }
        }
        out.write_all(b"],\"rebuild_waves\":[")?;
        for (index, wave) in report.waves.iter().enumerate() {
            if index != 0 {
                out.write_all(b",")?;
            }
            ids(out, wave)?;
        }
        out.write_all(b"]}\n")
    }

    /// Variants use schema 5 and records use schema 4.
    pub fn inspection_schema_version(&self) -> u32 {
        if self
            .modules
            .iter()
            .flat_map(|module| &module.symbols)
            .any(|symbol| matches!(symbol.kind, SymbolKind::Variant { .. }))
        {
            return 5;
        }
        if self
            .modules
            .iter()
            .flat_map(|module| &module.symbols)
            .any(|symbol| matches!(symbol.kind, SymbolKind::Record { .. }))
        {
            return 4;
        }
        let types = self
            .modules
            .iter()
            .flat_map(|m| &m.symbols)
            .flat_map(|s| match &s.kind {
                SymbolKind::Constant(kind) => Some(kind).into_iter().chain([].iter()),
                SymbolKind::Record { .. } | SymbolKind::Variant { .. } => {
                    None.into_iter().chain([].iter())
                }
                SymbolKind::Function {
                    parameters, result, ..
                } => Some(result).into_iter().chain(parameters.iter()),
            });
        let mut version = 1;
        for kind in types {
            if kind.contains_array() {
                return 3;
            }
            if kind.as_primitive().is_none() {
                version = 2;
            }
        }
        version
    }
    /// Write versioned JSON with deterministic order and file-local byte spans.
    /// No source contents, constant values or default expressions are emitted.
    /// Writer errors preserve their kind and may leave a partial byte stream.
    ///
    /// ```
    /// use scarp::modules::{self, MemorySourceLoader, ModuleLimits};
    /// let mut loader = MemorySourceLoader::new();
    /// loader.insert("main.srp", "pub bind answer: integer=6*7; print(1/0);")?;
    /// let program = modules::compile_with_loader("main.srp", &loader, ModuleLimits::default())?;
    /// let mut json = Vec::new();
    /// program.write_inspection_json(&mut json)?;
    /// assert!(String::from_utf8(json)?.starts_with("{\"schema_version\":1,"));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn write_inspection_json(&self, out: &mut impl io::Write) -> io::Result<()> {
        write!(
            out,
            "{{\"schema_version\":{},\"entry\":0,\"modules\":[",
            self.inspection_schema_version()
        )?;
        for (index, module) in self.modules.iter().enumerate() {
            if index != 0 {
                out.write_all(b",")?;
            }
            let id = module.source;
            let file = &self.sources.files[id];
            write!(out, "{{\"id\":{id},\"path\":")?;
            string(out, &file.name)?;
            out.write_all(b",\"imports\":[")?;
            for (index, import) in self.imports_in(id).unwrap().iter().enumerate() {
                if index != 0 {
                    out.write_all(b",")?;
                }
                out.write_all(b"{\"path\":")?;
                string(out, &import.path)?;
                out.write_all(b",\"alias\":")?;
                string(out, &import.alias)?;
                write!(out, ",\"target\":{},\"span\":", import.target)?;
                span(out, file, import.span)?;
                out.write_all(b",\"path_span\":")?;
                span(out, file, import.path_span)?;
                out.write_all(b",\"alias_span\":")?;
                span(out, file, import.alias_span)?;
                out.write_all(b"}")?;
            }
            out.write_all(b"],\"dependencies\":")?;
            ids(out, self.dependencies(id).unwrap())?;
            out.write_all(b",\"dependents\":")?;
            ids(out, self.dependents(id).unwrap())?;
            out.write_all(b",\"symbols\":[")?;
            let mut functions = self.functions_in(id).unwrap();
            for (index, symbol) in module.symbols.iter().enumerate() {
                if index != 0 {
                    out.write_all(b",")?;
                }
                out.write_all(b"{\"name\":")?;
                string(out, &symbol.name)?;
                write!(out, ",\"public\":{},\"span\":", symbol.public)?;
                span(out, file, symbol.span)?;
                match &symbol.kind {
                    SymbolKind::Record { fields } => {
                        out.write_all(b",\"kind\":\"record\",\"fields\":[")?;
                        for (index, (name, kind)) in fields.iter().enumerate() {
                            if index != 0 {
                                out.write_all(b",")?;
                            }
                            out.write_all(b"{\"name\":")?;
                            string(out, name)?;
                            out.write_all(b",\"type\":")?;
                            string(out, &kind.to_string())?;
                            out.write_all(b"}")?;
                        }
                        out.write_all(b"]")?;
                    }
                    SymbolKind::Variant { cases } => {
                        out.write_all(b",\"kind\":\"variant\",\"cases\":[")?;
                        for (index, (tag, payload)) in cases.iter().enumerate() {
                            if index != 0 {
                                out.write_all(b",")?;
                            }
                            out.write_all(b"{\"name\":")?;
                            string(out, tag)?;
                            out.write_all(b",\"payload\":")?;
                            if let Some(kind) = payload {
                                string(out, &kind.to_string())?;
                            } else {
                                out.write_all(b"null")?;
                            }
                            out.write_all(b"}")?;
                        }
                        out.write_all(b"]")?;
                    }
                    SymbolKind::Constant(kind) => {
                        write!(out, ",\"kind\":\"constant\",\"type\":\"{kind}\"")?
                    }
                    SymbolKind::Function { pure, result, .. } => {
                        let (_, function) = functions.next().unwrap();
                        write!(out,",\"kind\":\"function\",\"pure\":{pure},\"result\":\"{result}\",\"parameters\":[")?;

                        for (index, parameter) in function.parameters.iter().enumerate() {
                            if index != 0 {
                                out.write_all(b",")?;
                            }
                            out.write_all(b"{\"name\":")?;
                            string(out, &parameter.name)?;
                            write!(
                                out,
                                ",\"type\":\"{}\",\"has_default\":{},\"span\":",
                                parameter.kind,
                                parameter.default.is_some()
                            )?;
                            span(out, file, parameter.span)?;
                            out.write_all(b"}")?;
                        }
                        out.write_all(b"]")?;
                        if !function.type_parameters.is_empty() {
                            out.write_all(b",\"type_parameters\":[")?;
                            for (index, parameter) in function.type_parameters.iter().enumerate() {
                                if index != 0 {
                                    out.write_all(b",")?;
                                }
                                out.write_all(b"{\"name\":")?;
                                string(out, &parameter.name)?;
                                out.write_all(b",\"constraint\":")?;
                                if let Some(constraint) = parameter.constraint {
                                    string(out, &constraint.to_string())?;
                                } else {
                                    out.write_all(b"null")?;
                                }
                                out.write_all(b",\"span\":")?;
                                span(out, file, parameter.span)?;
                                out.write_all(b"}")?;
                            }
                            out.write_all(b"]")?;
                        }
                    }
                }
                out.write_all(b"}")?;
            }
            out.write_all(b"]}")?;
        }
        out.write_all(b"],\"constant_dependencies\":[")?;
        for (index, edge) in self.constant_dependencies().iter().enumerate() {
            if index != 0 {
                out.write_all(b",")?;
            }
            let file = &self.sources.files[edge.source];
            let target = &self.sources.files[edge.target];
            write!(out, "{{\"source\":{},\"declaration\":", edge.source)?;
            span(out, file, edge.declaration)?;
            write!(out, ",\"target\":{},\"target_declaration\":", edge.target)?;
            span(out, target, edge.target_declaration)?;
            out.write_all(b",\"span\":")?;
            span(out, file, edge.span)?;
            out.write_all(b"}")?;
        }
        out.write_all(b"]}\n")
    }
}
