use scarp::{
    resolver::{CallableCatalog, HostArguments},
    value::Value,
    ExecutionOptions, InputLimits,
};
use std::{
    io::{self, BufRead, Cursor, Read},
    sync::{Arc, Weak},
};

struct Watch {
    reader: Cursor<&'static [u8]>,
    owned: Weak<str>,
    live: Option<bool>,
}

impl Read for Watch {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.reader.read(buf)
    }
}

impl BufRead for Watch {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        self.live = Some(self.owned.upgrade().is_some());
        self.reader.fill_buf()
    }
    fn consume(&mut self, count: usize) {
        self.reader.consume(count);
    }
}

#[test]
fn only_literal_short_circuits_release_before_host_input() {
    for (operand, expected_live, expected_output) in [
        ("false and text_len(payload)>0", false, "false"),
        ("(((true)) or text_len(payload)>0)", false, "true"),
        (
            "false and (text_len(payload)>0 and read_line()==\"unused\")",
            false,
            "false",
        ),
        ("selected and text_len(payload)>0", true, "false"),
        ("true and text_len(payload)>0", true, "true"),
        ("false or text_len(payload)>0", true, "true"),
        ("(not true) and text_len(payload)>0", true, "false"),
    ] {
        let source = format!(
            "funcra f(payload:string, selected:boolean)->string {{
                bind response=read_line();
                print({operand});
                return response;
            }}"
        );
        let program = scarp::compile(&source).unwrap();
        let signature = program.function_type_id(0).unwrap();
        let catalog = CallableCatalog::from_program(program);
        let slot = catalog.slot_bound(signature, 0).unwrap();
        let message: Arc<str> = Arc::from("after the host input");
        let mut watch = Watch {
            reader: Cursor::new(b"answer\n"),
            owned: Arc::downgrade(&message),
            live: None,
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let returned = slot
            .invoke_with_input_and_options(
                HostArguments::positional(vec![Value::String(message), Value::Boolean(false)]),
                &mut watch,
                &mut stdout,
                &mut stderr,
                ExecutionOptions::default(),
                InputLimits::default(),
            )
            .unwrap();
        assert_eq!(returned.as_str(), Some("answer"));
        assert!(stderr.is_empty() && watch.owned.upgrade().is_none());
        assert_eq!(watch.live, Some(expected_live), "{operand}");
        assert_eq!(
            String::from_utf8(stdout).unwrap().trim(),
            expected_output,
            "{operand}"
        );
    }
}

#[test]
fn the_ignored_operand_still_receives_static_validation() {
    let baseline = scarp::compile("print(false and text_len(17)>0);").unwrap_err();
    assert!(baseline.message.contains("string"), "{baseline}");
}
