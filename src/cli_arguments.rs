use std::ffi::{OsStr, OsString};

use scarp::{ExecutionOptions, InputLimits};

use crate::cli_diagnostic_style::ColorPolicy;

const EXECUTION_LIMITS: &[&str] = &[
    "--max-steps",
    "--max-prints",
    "--max-call-depth",
    "--max-calls",
    "--max-live-slots",
    "--max-capture-bytes",
    "--max-vector-bytes",
    "--max-text-bytes",
    "--max-tuple-bytes",
    "--max-bigint-digits",
    "--max-bigint-bytes",
    "--max-array-bytes",
    "--max-input-line-bytes",
    "--max-input-bytes",
    "--max-input-reads",
];

fn execution_limit(arg: &str) -> Option<(&'static str, Option<&str>)> {
    let (name, value) = arg
        .split_once('=')
        .map_or((arg, None), |(name, value)| (name, Some(value)));
    EXECUTION_LIMITS
        .iter()
        .copied()
        .find(|&flag| flag == name)
        .map(|flag| (flag, value))
}

pub(crate) fn is_help(arg: &OsStr) -> bool {
    arg == "--help" || arg == "-h"
}

pub(crate) fn file_command(command: &OsStr) -> bool {
    matches!(
        command.to_str(),
        Some("run" | "exec" | "launch" | "verify" | "tokens" | "check" | "modules")
    )
}

fn execution_command(command: &OsStr) -> bool {
    matches!(command.to_str(), Some("run" | "exec" | "launch"))
}

// A single nearby spelling gets a suggestion; evidence tied between choices does not.
fn suggestion(input: &str, candidates: &[&'static str]) -> Option<&'static str> {
    if !input.is_ascii() || input.len() < 3 || input.len() > 64 {
        return None;
    }
    let budget = if input.len() <= 6 { 1 } else { 2 };
    let mut best = budget + 1;
    let mut winner = None;
    for &other in candidates {
        if !other.is_ascii() || other.len().abs_diff(input.len()) > budget {
            continue;
        }
        let distance = edit_distance(input.as_bytes(), other.as_bytes());
        if distance < best {
            best = distance;
            winner = Some(other);
        } else if distance == best {
            winner = None;
        }
    }
    winner.filter(|_| best > 0 && best <= budget)
}

fn edit_distance(a: &[u8], b: &[u8]) -> usize {
    // Three small rows also handle a single adjacent transposition.
    let mut older = vec![0; b.len() + 1];
    let mut previous: Vec<_> = (0..=b.len()).collect();
    let mut row = older.clone();
    for (i, &left) in a.iter().enumerate() {
        row[0] = i + 1;
        for (j, &right) in b.iter().enumerate() {
            let mut cost = (previous[j + 1] + 1)
                .min(row[j] + 1)
                .min(previous[j] + usize::from(left != right));
            if i > 0 && j > 0 && left == b[j - 1] && a[i - 1] == right {
                cost = cost.min(older[j - 1] + 1);
            }
            row[j + 1] = cost;
        }
        std::mem::swap(&mut older, &mut previous);
        std::mem::swap(&mut previous, &mut row);
    }
    previous[b.len()]
}

pub(crate) fn unknown_name(kind: &str, arg: &OsStr, candidates: &[&'static str]) -> String {
    // Debug quoting avoids writing raw control characters to the user's terminal.
    let token = arg.to_string_lossy();
    let excerpt: String = token.chars().take(64).collect();
    let suffix = if excerpt.len() < token.len() {
        "..."
    } else {
        ""
    };
    let mut message = format!("unknown {kind} {excerpt:?}{suffix}");
    if let Some(name) = arg.to_str().and_then(|s| suggestion(s, candidates)) {
        message.push_str(&format!("; did you mean '{name}'?"));
    }
    message
}

fn unknown_option(command: &OsStr, argument: &OsStr, inspect_modules: bool) -> String {
    let mut candidates = vec!["--color", "--diagnostic-format", "--help", "--no-color"];
    if command == "modules" {
        candidates.push("--json");
        if inspect_modules {
            candidates.extend(["--why", "--affected"]);
        }
    }
    if execution_command(command) {
        candidates.extend(["--input-file", "--interactive"]);
    }
    if execution_command(command) || command == "check" {
        candidates.extend(EXECUTION_LIMITS.iter().copied());
    }

    unknown_flag(argument, &candidates)
}

pub(crate) fn unknown_flag(argument: &OsStr, candidates: &[&'static str]) -> String {
    // Attached unknown operands may include sensitive input. Quote only the flag name.
    let token = argument.to_string_lossy();
    let name = token
        .split_once('=')
        .map_or(token.as_ref(), |(name, _)| name);
    unknown_name("option", OsStr::new(name), candidates)
}

fn diagnostic_kind(value: &str) -> Result<bool, &'static str> {
    match value {
        "json" => Ok(true),
        "human" | "text" => Ok(false),
        _ => Err("diagnostic format must be json, human or text"),
    }
}

fn color_policy(value: &str) -> Result<ColorPolicy, &'static str> {
    match value {
        "auto" => Ok(ColorPolicy::Auto),
        "always" => Ok(ColorPolicy::Always),
        "never" => Ok(ColorPolicy::Never),
        _ => Err("color mode must be auto, always or never"),
    }
}

// An empty operand never names a file; do not let the input option consume
// a following long flag or the literal-path separator.
fn input_file_operand(path: &OsStr) -> bool {
    !path.is_empty() && !path.to_string_lossy().starts_with("--")
}

// Do not treat the target filename or the literal arguments after -- as options.
pub(crate) fn diagnostic_format_hint(args: &[OsString]) -> bool {
    let mut args = args.iter().peekable();
    let inspect_modules = args.next().is_some_and(|command| command == "inspect")
        && args.next().is_some_and(|topic| topic == "modules");
    let mut json = false;
    while let Some(arg) = args.next().and_then(|arg| arg.to_str()) {
        if let Some(value) = arg.strip_prefix("--diagnostic-format=") {
            json |= value == "json";
        } else if arg == "--diagnostic-format" {
            match args.next().and_then(|value| value.to_str()) {
                Some("json") => json = true,
                Some("human" | "text") => {}
                _ => break,
            }
        } else if arg == "--color" {
            // Skip a visible operand without swallowing a following option or --.
            if args
                .peek()
                .is_some_and(|value| !value.to_string_lossy().starts_with('-'))
            {
                args.next();
            }
        } else if arg.starts_with("--color=")
            || arg.starts_with("--input-file=")
            || (inspect_modules && (arg.starts_with("--why=") || arg.starts_with("--affected=")))
            || matches!(arg, "--no-color" | "--interactive" | "--json")
        {
            continue;
        } else if inspect_modules && matches!(arg, "--why" | "--affected") {
            if !args.next().is_some_and(|value| input_file_operand(value)) {
                break;
            }
        } else if arg == "--input-file" {
            if !args.next().is_some_and(|value| input_file_operand(value)) {
                break;
            }
        } else if let Some((_, value)) = execution_limit(arg) {
            if value.is_none()
                && args
                    .next()
                    .map_or(true, |value| value.to_string_lossy().starts_with("--"))
            {
                break;
            }
        } else if arg == "--" || !arg.starts_with('-') {
            break;
        }
        // An unknown flag has no recognized operand. The actual parser will
        // report it; continue looking for the requested diagnostic format.
    }
    json
}

pub(crate) struct Invocation<'a> {
    pub command: &'a OsStr,
    pub filename: Option<&'a OsStr>,
    pub options: ExecutionOptions,
    pub input_limits: InputLimits,
    pub input_file: Option<&'a OsStr>,
    pub interactive: bool,
    pub json: bool,
    pub why: Option<usize>,
    pub affected: Option<Vec<usize>>,
    pub json_diagnostics: bool,
    pub color: ColorPolicy,
}

fn affected_ids(value: &str) -> Result<Vec<usize>, String> {
    let limit = scarp::modules::ModuleLimits::default().max_files;
    let mut ids = Vec::new();
    for (i, field) in value.split(',').enumerate() {
        if i >= limit {
            return Err(format!("--affected accepts at most {limit} source IDs"));
        }
        if field.is_empty() || !field.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(if value.contains(',') {
                format!(
                    "--affected requires a decimal source ID at position {}",
                    i + 1
                )
            } else {
                "--affected requires a decimal source ID".into()
            });
        }
        let id = field.parse::<usize>().map_err(|_| {
            if value.contains(',') {
                format!(
                    "--affected source ID at position {} exceeds the supported range",
                    i + 1
                )
            } else {
                "--affected source ID exceeds the supported range".into()
            }
        })?;
        ids.push(id);
    }
    Ok(ids)
}

pub(crate) fn invocation(
    args: &[OsString],
    inspect_modules: bool,
) -> Result<Invocation<'_>, String> {
    let command = args.first().ok_or("expected a command and a file path")?;
    let mut options = ExecutionOptions::default();
    let mut input_limits = InputLimits::default();
    let mut input_file = None;
    let mut interactive = false;
    let mut cursor = 1;
    let mut seen = Vec::new();
    let mut literal = false;
    let mut json = false;
    let mut why = None;
    let mut affected = None;
    let mut format = None;
    let mut color = None;
    while let Some(argument) = args.get(cursor) {
        if argument == "--" {
            literal = true;
            cursor += 1;
            break;
        }
        let value_inline = argument
            .to_str()
            .and_then(|arg| arg.strip_prefix("--diagnostic-format="));
        if argument == "--diagnostic-format" || value_inline.is_some() {
            if !file_command(command) {
                return Err("diagnostic format is available only for source-file commands".into());
            }
            if format.is_some() {
                return Err("diagnostic format cannot be repeated".into());
            }
            let (value, advance) = match value_inline {
                Some(value) => (value, 1),
                None => (
                    args.get(cursor + 1)
                        .and_then(|value| value.to_str())
                        .filter(|value| !value.starts_with('-'))
                        .ok_or("--diagnostic-format requires a value: json, human or text")?,
                    2,
                ),
            };
            format = Some(diagnostic_kind(value)?);
            cursor += advance;
            continue;
        }
        let color_inline = argument
            .to_str()
            .and_then(|arg| arg.strip_prefix("--color="));
        if argument == "--no-color" || argument == "--color" || color_inline.is_some() {
            if !file_command(command) {
                return Err("color is available only for source-file commands".into());
            }
            if color.is_some() {
                return Err("color options cannot be repeated or combined".into());
            }
            let (policy, advance) = if argument == "--no-color" {
                (ColorPolicy::Never, 1)
            } else if let Some(value) = color_inline {
                (color_policy(value)?, 1)
            } else {
                let value = args
                    .get(cursor + 1)
                    .and_then(|arg| arg.to_str())
                    .filter(|value| !value.starts_with('-'))
                    .ok_or("--color requires a value: auto, always or never")?;
                (color_policy(value)?, 2)
            };
            color = Some(policy);
            cursor += advance;
            continue;
        }
        if argument
            .to_str()
            .is_some_and(|arg| arg.starts_with("--no-color="))
        {
            return Err("--no-color does not take a value".into());
        }
        let affected_inline = argument
            .to_str()
            .and_then(|arg| arg.strip_prefix("--affected="));
        if argument == "--affected" || affected_inline.is_some() {
            if !inspect_modules {
                return Err("--affected is only available for inspect modules".into());
            }
            if affected.is_some() {
                return Err("--affected cannot be repeated".into());
            }
            let (id, advance) = match affected_inline {
                Some(id) => (id, 1),
                None => (
                    args.get(cursor + 1)
                        .and_then(|id| id.to_str())
                        .ok_or("--affected requires a decimal source ID")?,
                    2,
                ),
            };
            affected = Some(affected_ids(id)?);
            cursor += advance;
            continue;
        }
        let why_inline = argument.to_str().and_then(|arg| arg.strip_prefix("--why="));
        if argument == "--why" || why_inline.is_some() {
            if !inspect_modules {
                return Err("--why is only available for inspect modules".into());
            }
            if why.is_some() {
                return Err("--why cannot be repeated".into());
            }
            let (id, advance) = match why_inline {
                Some(id) => (id, 1),
                None => (
                    args.get(cursor + 1)
                        .and_then(|id| id.to_str())
                        .ok_or("--why requires a decimal source ID")?,
                    2,
                ),
            };
            if id.is_empty() || !id.bytes().all(|byte| byte.is_ascii_digit()) {
                return Err("--why requires a decimal source ID".into());
            }
            why = Some(
                id.parse()
                    .map_err(|_| "--why source ID exceeds the supported range")?,
            );
            cursor += advance;
            continue;
        }
        if command == "modules" && argument == "--json" {
            if json {
                return Err("--json cannot be repeated".into());
            }
            json = true;
            cursor += 1;
            continue;
        }
        if argument == "--interactive" {
            if !execution_command(command) {
                return Err("--interactive is available only for executable programs".into());
            }
            if interactive {
                return Err("--interactive cannot be repeated".into());
            }
            interactive = true;
            cursor += 1;
            continue;
        }
        let input_inline = argument
            .to_str()
            .and_then(|arg| arg.strip_prefix("--input-file="));
        if argument == "--input-file" || input_inline.is_some() {
            if !execution_command(command) {
                return Err("--input-file is available only for executable programs".into());
            }
            if input_file.is_some() {
                return Err("--input-file cannot be repeated".into());
            }
            let (path, advance) = match input_inline {
                Some(path) if !path.is_empty() => (OsStr::new(path), 1),
                Some(_) => return Err("--input-file requires a path".into()),
                None => (
                    args.get(cursor + 1)
                        .filter(|path| input_file_operand(path))
                        .map(OsString::as_os_str)
                        .ok_or("--input-file requires a path")?,
                    2,
                ),
            };
            input_file = Some(path);
            cursor += advance;
            continue;
        }
        let (flag, value_inline) = match argument.to_str().and_then(execution_limit) {
            Some(limit) => limit,
            _ if argument.to_string_lossy().starts_with('-') => {
                return Err(unknown_option(command, argument, inspect_modules));
            }
            _ => break,
        };
        if !execution_command(command) && command != "check" {
            return Err("execution limits are available only for run and check".into());
        }
        if seen.contains(&flag) {
            return Err(format!(
                "execution limit options cannot be repeated: {flag}"
            ));
        }
        let (digits, advance) = match value_inline {
            Some(digits) => (digits, 1),
            None => (
                args.get(cursor + 1)
                    .and_then(|value| value.to_str())
                    .ok_or_else(|| format!("expected a decimal execution limit after {flag}"))?,
                2,
            ),
        };
        if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(format!(
                "execution limits must contain decimal digits only: {flag}"
            ));
        }
        let value = digits
            .parse::<u64>()
            .map_err(|_| "execution limit is too large")?;
        match flag {
            "--max-steps" => options.limits.max_steps = value,
            "--max-calls" => options.max_calls = value,
            _ => {
                let value = usize::try_from(value).map_err(|_| "resource limit is too large")?;
                match flag {
                    "--max-prints" => options.limits.max_prints = value,
                    "--max-call-depth" => options.max_call_depth = value,
                    "--max-live-slots" => options.max_live_slots = value,
                    "--max-capture-bytes" => options.max_capture_bytes = value,
                    "--max-vector-bytes" => options.max_vector_bytes = value,
                    "--max-text-bytes" => options.max_text_bytes = value,
                    "--max-tuple-bytes" => options.max_tuple_bytes = value,
                    "--max-bigint-digits" => {
                        if value > scarp::bigint::MAX_BIGINT_DIGITS {
                            return Err("bigint digit limit exceeds platform ceiling (1000000000 on 64-bit, 10000000 otherwise)".into());
                        }
                        options.max_bigint_digits = value;
                    }
                    "--max-bigint-bytes" => options.max_bigint_bytes = value,
                    "--max-array-bytes" => options.max_array_bytes = value,
                    "--max-input-line-bytes" => input_limits.max_line_bytes = value,
                    "--max-input-bytes" => input_limits.max_total_bytes = value,
                    "--max-input-reads" => input_limits.max_reads = value,
                    _ => unreachable!(),
                }
            }
        }
        seen.push(flag);
        cursor += advance;
    }
    if why.is_some() && affected.is_some() {
        return Err("--why and --affected cannot be combined".into());
    }
    let filename = args.get(cursor).map(OsString::as_os_str);
    if filename.is_some() && cursor + 1 != args.len() {
        let message = if !literal && args[cursor + 1].to_string_lossy().starts_with('-') {
            "expected a command and a file path; place Scarp options before the target path"
        } else {
            "expected a command and a file path; only one target path is accepted"
        };
        return Err(message.into());
    }
    Ok(Invocation {
        command: command.as_os_str(),
        filename,
        options,
        input_limits,
        input_file,
        interactive: interactive || command == "exec",
        json,
        why,
        affected,
        json_diagnostics: format.unwrap_or(false),
        color: color.unwrap_or(ColorPolicy::Auto),
    })
}
