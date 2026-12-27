//! Separate stderr diagnostic policy for project commands with report stdout.
use std::{ffi::OsString, io::Write, iter::Peekable};

#[derive(Default)]
pub(crate) struct Format {
    seen: bool,
}

impl Format {
    pub(crate) fn consume<'a>(
        &mut self,
        arg: &OsString,
        args: &mut Peekable<impl Iterator<Item = &'a OsString>>,
    ) -> Option<Result<bool, &'static str>> {
        let option = arg.to_str()?;
        let value = if option == "--diagnostic-format" {
            // On malformed input, do not consume the next flag or separator.
            args.next_if(|value| !value.to_string_lossy().starts_with('-'))
                .and_then(|value| value.to_str())
                .ok_or("--diagnostic-format requires a value: json, human or text")
        } else {
            Ok(option.strip_prefix("--diagnostic-format=")?)
        };
        if std::mem::replace(&mut self.seen, true) {
            return Some(Err("diagnostic format cannot be repeated"));
        }
        Some(value.and_then(parse))
    }
}

fn parse(value: &str) -> Result<bool, &'static str> {
    match value {
        "json" => Ok(true),
        "text" | "human" => Ok(false),
        _ => Err("diagnostic format must be json, human or text"),
    }
}

/// Detect a valid JSON request even when another option is invalid.
pub(crate) fn requested_json(args: &[OsString]) -> bool {
    let mut arguments = args.iter().peekable();
    while let Some(arg) = arguments.next() {
        if arg == "--" {
            break;
        }
        // Duplicate policy belongs to dispatch, so duplicate JSON requests
        // still receive a JSON usage error.
        if matches!(
            Format::default().consume(arg, &mut arguments),
            Some(Ok(true))
        ) {
            return true;
        }
    }
    false
}

pub(crate) fn report(message: &str, errors: &mut impl Write, json: bool) -> u8 {
    if json {
        let _ = scarp::diagnostics::write_json_message(message, None, errors);
    } else {
        let _ = writeln!(errors, "error: {message}");
    }
    1
}
