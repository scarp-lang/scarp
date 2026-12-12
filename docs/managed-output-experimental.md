# Explicit managed program output

Scarp's default mode is unchanged: ordinary output uses the existing transactional
evaluation and previous interactive-prompt contract. Managed execution is an opt-in
runtime path for files, projects and command-line automation. It does not add syntax
or estimate a run by executing it in advance.

```text
scarp exec --output-mode limited --max-output-lines 5 --max-output-bytes 4096 example.srp
scarp exec --output-mode full example.srp
scarp exec --output-mode cancel --max-output-lines 1000 example.srp
scarp exec --output-mode save --output-file report.txt --max-output-file-bytes 500000000 example.srp
scarp exec --output-mode ask --input-file answers.txt example.srp
```

- **Limited** displays an exact prefix of whole UTF-8 output statements, then
  continues evaluating and dropping later output; stderr reports incompleteness
  alongside displayed and produced byte/line totals. A successfully completed but
  deliberately limited run exits zero. **Cancel** stops as soon as a statement
  would cross either threshold, leaving previously delivered output visible,
  exiting 130. **Full** writes all statements and ignores display thresholds.
- **Save** writes one complete transcript, combining stdout/stderr statements in
  evaluation order without inserting channel labels or rewriting LF. It runs
  the program only once and never overwrites an existing destination. A stage on
  the same volume is installed only after successful evaluation and buffered
  write/sync. Check free disk space separately; this build has no portable
  free-space reservation; the optional Linux preflight is described below.
  A hard byte cap applies (default 512 MiB);
  the platform's ordinary write and flush errors are reported. Unsupported
  hard-link filesystems fail preflight before the program runs. An abruptly killed
  process can leave an isolated partial stage, not an authoritative transcript.
- **Ask** keeps a bounded output prefix before the first threshold crossing.
  Use a terminal for the choice on stderr: save to a new filename, display limited,
  continue printing or cancel. Without managed `--interactive`, use an explicit
  input file for plain `read_line` in ask mode. Explicit terminal-only prompt
  support is described below.
- Combined defaults are 64 KiB and 1,000 lines across both program channels. A line is
  LF-terminated or the currently open nonempty line within its channel. Byte counts
  use UTF-8 including LF. Limits do not inspect loops, expressions or iteration counts;
  existing execution budgets (steps, selected print operations, calls, etc.) still
  apply. Scratch is bounded by the existing capture quota without storing the entire
  execution in memory, but values, classifier and host writers have their own budgets.
- Accepted terminal bytes cannot be rolled back on a later computation error or
  cancellation. The file mode is different: before commit it is an incomplete
  unpublished stage. No global signal handling, Windows TTY automation, disk space
  reservation, calendar or time promises, WASM ABI, or static size proof is implied.
  An unreviewed dynamic program has no claimed estimate.

The canonical LF transcript for printing each integer 1 through 1,000,000,000
contains 1,000,000,000 lines and 9,888,888,899 bytes, by summing decimal digit
widths and one LF per successful line. This is a derivation for that example,
not a universal compiler estimate or advice to run the example without checking
explicit work/print/file limits and storage. No billion-line run is required to
test admission or cancellation.

Publication uses same-filesystem hard links. FAT/exFAT or a network filesystem
without that support is **not a supported managed-save destination**. Use a
filesystem with working hard links, such as an appropriate NTFS/ReFS/Linux
volume after testing that exact destination. Existing output (including an
existing symlink) is never replaced and a failed capability probe is not
converted to a check-then-overwrite fallback.

### Static diagnostic (opt-in)

Use `scarp exec --estimate-output example.srp` without executing the source.
The schema-version 1 JSON status is `exact_if_completed` for straight-line
literal text, integer and boolean output (and empty programs), with exact UTF-8
bytes and combined-channel line count. Programs with control flow, assignments,
expressions not proved literal, calls, input or unknown formatters report
`unavailable`, except for one exact resolved loop shape:
`var i = positive_literal; while i <= positive_literal { print(i); i += 1; }`.
It requires the same verified binding in the condition, print and update;
no additional instructions, calls or mixed effects; and checked success of
the final update and public counter arithmetic. This proof covers the
billion-iteration example without running it. The
diagnostic never starts execution, predicts budget success, or decides how much
computation to allow.

### Optional Linux free-space preflight

For `save` or menu-driven `ask`, add
`--output-min-free-bytes N` to explicitly require an observed minimum of N
available bytes on the staging filesystem. For example:

```sh
scarp exec --output-mode save --output-file result.txt \
  --output-min-free-bytes 6888896 --max-output-file-bytes 6888896 count.srp
```

The check is distinct from the file quota. It does not estimate the result,
allocate disk space, or guarantee that enough space will still be available
for output and filesystem metadata. The opt-in Linux backend uses the
installed GNU `/usr/bin/df` directly (no shell or PATH lookup), with C locale,
byte units and bounded numeric response parsing. Missing or incompatible
utilities, unsupported platforms, insufficient availability, and probe
errors refuse that export instead of dropping the check. The query itself
can wait on a slow filesystem. Leave the option off to use the existing
hard-linked no-overwrite export without this optional utility. Permission,
write, sync, quota, cancellation and late destination errors still apply.
Windows and macOS do not get this Linux preflight backend.

### Cooperative cancellation from another process

Use `--output-cancel-file ./cancel.signal` with an explicit managed mode.
Choose a currently absent filename in a private directory that already
exists. To request a stop, create a regular file at that path from another
process or terminal. Scarp does not read the contents or remove the signal.
A pre-existing regular signal cancels immediately; a directory or symlink
at the signal path is rejected rather than followed. Remove the signal
before the next run.

This checks before the first interpreter dispatch, periodically even in
programs that do not print, and again directly before publishing a synced
export. A detected stop returns 130, drops staged output, and does not
replay or remove console text already written. Dispatch checks do not add
work charges. The protocol does not interrupt an in-progress built-in,
blocking host I/O, or a terminal question. A request racing with past or
already-started atomic publication may be too late. OS termination
(including Ctrl+C) is outside this cooperative protocol and still may
leave a hidden unfinished stage.

### Interactive prompts with managed output

Add `--interactive` to allow program prompts and line input when stdin
and stderr are terminals. Prompts go to stderr outside the program output
policy. They are never copied into an export, counted as program output,
or suppressed by limited output. Normal read, input-byte, and work budgets
still apply. Already delivered stdout is flushed before the prompt;
undecided ask-mode output stays deferred.

Scarp uses one terminal reader. Respond to the program at its prompt, or
choose a file/output action when Scarp displays the output menu. The menu
and save filename are not program input. This mode does not support
`--input-file`, redirected stdin or stderr, or JSON diagnostics.
Without this option, managed redirected plain input is unchanged.
Ordinary execution and its stdout prompts are unchanged.

The cooperative cancel file is not polled while blocked waiting for
terminal input. Ctrl+C remains outside that protocol and does not
guarantee stage cleanup.
