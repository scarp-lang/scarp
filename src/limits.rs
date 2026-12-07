//! Deterministic per-call execution budgets, independent of wall-clock timing.

use crate::diagnostics::{Diagnostic, DiagnosticKind, Span};

const DEFAULT_ARRAY_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecutionLimits {
    /// Program instructions and expression tasks, including backward jumps.
    pub max_steps: u64,
    /// Number of selected output statements (including empty writes), also enforced during validation.
    pub max_prints: usize,
}

impl Default for ExecutionLimits {
    fn default() -> Self {
        Self {
            max_steps: 1_000_000,
            max_prints: 100_000,
        }
    }
}

/// Additive interpreter options. Existing two-field ExecutionLimits literals
/// remain valid and old APIs use these defaults for the additional safeguards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecutionOptions {
    /// Existing work and selected-output limits, shared by all invocations.
    pub limits: ExecutionLimits,
    /// Active user frames, excluding the file frame.
    pub max_call_depth: usize,
    /// Cumulative selected calls, including defaults and contracts.
    pub max_calls: u64,
    /// Slots in all live file/function frames, including saved loop state.
    pub max_live_slots: usize,
    /// Conservative cumulative storage of output snapshots, including overhead.
    pub max_capture_bytes: usize,
    /// Cumulative newly reserved vector, tile and tensor payload, in bytes.
    /// Sharing immutable numerical storage does not charge it again.
    pub max_vector_bytes: usize,
    /// Cumulative newly materialized UTF-8 string payload; sharing does not recharge.
    pub max_text_bytes: usize,
    /// Cumulative immutable tuple, record and variant payload, independent of text/vectors.
    pub max_tuple_bytes: usize,
    /// Largest allowed input/result BigInt decimal magnitude.
    pub max_bigint_digits: usize,
    /// Cumulative charged limb storage including temporary arithmetic buffers.
    pub max_bigint_bytes: usize,
    /// Cumulative immutable fixed-array backing and type payload, independent of other values.
    pub max_array_bytes: usize,
}

impl Default for ExecutionOptions {
    fn default() -> Self {
        Self {
            limits: ExecutionLimits::default(),
            max_call_depth: 256,
            max_calls: 100_000,
            max_live_slots: 1_000_000,
            max_capture_bytes: 16 * 1024 * 1024,
            max_vector_bytes: 8 * 1024 * 1024,
            max_text_bytes: 8 * 1024 * 1024,
            max_tuple_bytes: 8 * 1024 * 1024,
            max_bigint_digits: crate::bigint::DEFAULT_BIGINT_DIGITS,
            max_bigint_bytes: crate::bigint::DEFAULT_BIGINT_BYTES,
            max_array_bytes: DEFAULT_ARRAY_BYTES,
        }
    }
}

impl From<ExecutionLimits> for ExecutionOptions {
    fn from(limits: ExecutionLimits) -> Self {
        Self {
            limits,
            ..Self::default()
        }
    }
}

/// Deterministic interpreter charges for one invocation, including failure.
/// This is not elapsed time, process RSS, or a count of retained heap bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExecutionUsage {
    pub steps: u64,
    pub calls: u64,
    pub prints: usize,
    pub capture_bytes: usize,
    pub vector_bytes: usize,
    pub text_bytes: usize,
    pub tuple_bytes: usize,
    pub bigint_bytes: usize,
    pub array_bytes: usize,
    /// Reader attempts reaching input, including an EOF attempt.
    pub input_reads: usize,
    /// Raw input bytes consumed, including CR/LF bytes.
    pub input_bytes: usize,
}

pub(crate) struct Budget {
    remaining: u64,
    limit: u64,
    vector_remaining: usize,
    vector_limit: usize,
    text_remaining: usize,
    text_limit: usize,
    tuple_remaining: usize,
    tuple_limit: usize,
    bigint_digits: usize,
    bigint_remaining: usize,
    bigint_limit: usize,
    array_remaining: usize,
    array_limit: usize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct BudgetAmounts {
    steps: u64,
    vector_bytes: usize,
    text_bytes: usize,
    tuple_bytes: usize,
}

impl BudgetAmounts {
    pub fn spent(self, after: Self) -> Self {
        Self {
            steps: self.steps - after.steps,
            vector_bytes: self.vector_bytes - after.vector_bytes,
            text_bytes: self.text_bytes - after.text_bytes,
            tuple_bytes: self.tuple_bytes - after.tuple_bytes,
        }
    }
}

impl Budget {
    pub fn new(steps: u64) -> Self {
        Self {
            remaining: steps,
            limit: steps,
            vector_remaining: usize::MAX,
            vector_limit: usize::MAX,
            text_remaining: usize::MAX,
            text_limit: usize::MAX,
            tuple_remaining: 8 * 1024 * 1024,
            tuple_limit: 8 * 1024 * 1024,
            bigint_digits: crate::bigint::DEFAULT_BIGINT_DIGITS,
            bigint_remaining: crate::bigint::DEFAULT_BIGINT_BYTES,
            bigint_limit: crate::bigint::DEFAULT_BIGINT_BYTES,
            array_remaining: DEFAULT_ARRAY_BYTES,
            array_limit: DEFAULT_ARRAY_BYTES,
        }
    }

    /// Configure a separate cumulative payload-allocation cap. This is not a
    /// physical process-memory cap or a live-heap byte count.
    pub fn with_vector_bytes(mut self, bytes: usize) -> Self {
        self.vector_remaining = bytes;
        self.vector_limit = bytes;
        self
    }

    pub fn with_bigint_limits(mut self, digits: usize, bytes: usize) -> Self {
        self.bigint_digits = digits.min(crate::bigint::MAX_BIGINT_DIGITS);
        self.bigint_remaining = bytes;
        self.bigint_limit = bytes;
        self
    }

    pub fn check_bigint_digits(&self, digits: usize, span: Span) -> Result<(), Diagnostic> {
        if digits > self.bigint_digits {
            return Err(Diagnostic::new(DiagnosticKind::BigIntLimit, span,
                format!("bigint decimal digit limit of {} exceeded", self.bigint_digits))
                .with_help("reduce input/result digits or raise --max-bigint-digits / ExecutionOptions.max_bigint_digits up to the platform ceiling (1000000000 on 64-bit, 10000000 otherwise)"));
        }
        Ok(())
    }

    pub fn charge_bigint_allocation(&mut self, bytes: usize, span: Span) -> Result<(), Diagnostic> {
        self.check_bigint_allocation(bytes, span)?;
        self.bigint_remaining -= bytes;
        Ok(())
    }

    pub fn check_bigint_allocation(&self, bytes: usize, span: Span) -> Result<(), Diagnostic> {
        if bytes > self.bigint_remaining {
            return Err(Diagnostic::new(DiagnosticKind::BigIntLimit, span,
                format!("cumulative bigint allocation limit of {} bytes exceeded", self.bigint_limit))
                .with_help("reduce bigint materialization or raise --max-bigint-bytes / ExecutionOptions.max_bigint_bytes; scratch buffers also count"));
        }
        Ok(())
    }

    pub fn charge_vector_allocation(&mut self, bytes: usize, span: Span) -> Result<(), Diagnostic> {
        if bytes > self.vector_remaining {
            return Err(Diagnostic::new(
                DiagnosticKind::VectorBudget,
                span,
                format!(
                    "cumulative vector allocation limit of {} bytes exceeded",
                    self.vector_limit
                ),
            )
            .with_help("reduce vector materialization or raise --max-vector-bytes / ExecutionOptions.max_vector_bytes"));
        }
        self.vector_remaining -= bytes;
        Ok(())
    }

    pub fn with_tuple_bytes(mut self, bytes: usize) -> Self {
        self.tuple_remaining = bytes;
        self.tuple_limit = bytes;
        self
    }
    pub fn charge_tuple_allocation(&mut self, bytes: usize, span: Span) -> Result<(), Diagnostic> {
        if bytes > self.tuple_remaining {
            return Err(Diagnostic::new(DiagnosticKind::TupleAllocation, span, format!("cumulative tuple allocation limit of {} bytes exceeded", self.tuple_limit)).with_help("reduce tuple construction or raise --max-tuple-bytes / ExecutionOptions.max_tuple_bytes"));
        }
        self.tuple_remaining -= bytes;
        Ok(())
    }

    pub(crate) fn charge_nominal_allocation(
        &mut self,
        bytes: usize,
        span: Span,
        error_kind: DiagnosticKind,
    ) -> Result<(), Diagnostic> {
        self.tuple_remaining = self.tuple_remaining.checked_sub(bytes).ok_or_else(|| {
            Diagnostic::new(
                error_kind,
                span,
                format!(
                    "cumulative tuple, record and variant allocation limit of {} bytes exceeded",
                    self.tuple_limit
                ),
            )
            .with_help("reuse immutable values or raise --max-tuple-bytes")
        })?;
        Ok(())
    }

    pub fn with_array_bytes(mut self, bytes: usize) -> Self {
        self.array_remaining = bytes;
        self.array_limit = bytes;
        self
    }

    pub fn charge_array_allocation(&mut self, bytes: usize, span: Span) -> Result<(), Diagnostic> {
        self.array_remaining = self.array_remaining.checked_sub(bytes).ok_or_else(|| {
            Diagnostic::new(
                DiagnosticKind::ArrayAllocation,
                span,
                format!(
                    "cumulative fixed array allocation limit of {} bytes exceeded",
                    self.array_limit
                ),
            )
            .with_help("reuse immutable arrays or raise --max-array-bytes / ExecutionOptions.max_array_bytes")
        })?;
        Ok(())
    }

    /// Lists and fixed arrays intentionally share one cumulative budget:
    /// switching collection spellings cannot bypass the caller's allocation cap.
    pub fn charge_list_allocation(&mut self, bytes: usize, span: Span) -> Result<(), Diagnostic> {
        self.array_remaining = self.array_remaining.checked_sub(bytes).ok_or_else(|| {
            Diagnostic::new(
                DiagnosticKind::ListAllocation,
                span,
                format!(
                    "cumulative array/list allocation limit of {} bytes exceeded",
                    self.array_limit
                ),
            )
            .with_help("reuse immutable lists, or raise --max-array-bytes / ExecutionOptions.max_array_bytes")
        })?;
        Ok(())
    }

    /// Maps share the fixed-array/list cumulative payload quota, so
    /// interchangeable immutable containers cannot bypass resource accounting.
    pub fn charge_map_allocation(&mut self, bytes: usize, span: Span) -> Result<(), Diagnostic> {
        self.array_remaining = self.array_remaining.checked_sub(bytes).ok_or_else(|| {
            Diagnostic::new(
                DiagnosticKind::MapAllocation,
                span,
                format!(
                    "cumulative array/list/map allocation limit of {} bytes exceeded",
                    self.array_limit
                ),
            )
            .with_help(
                "reuse map snapshots or raise --max-array-bytes / ExecutionOptions.max_array_bytes",
            )
        })?;
        Ok(())
    }

    pub fn with_text_bytes(mut self, bytes: usize) -> Self {
        self.text_remaining = bytes;
        self.text_limit = bytes;
        self
    }

    pub fn charge_text_allocation(&mut self, bytes: usize, span: Span) -> Result<(), Diagnostic> {
        if bytes > crate::value::MAX_TEXT_BYTES {
            return Err(text_construction(
                span,
                "string result exceeds the 1048576-byte per-value limit",
            ));
        }
        if bytes > self.text_remaining {
            return Err(text_construction(
                span,
                format!(
                    "cumulative text allocation limit of {} bytes exceeded",
                    self.text_limit
                ),
            ));
        }
        self.text_remaining -= bytes;
        Ok(())
    }

    /// Verify remaining work without spending it. Interactive prompts use
    /// this before exposing bytes when a selected read cannot even begin.
    pub(crate) fn preflight_steps(&self, amount: u64, span: Span) -> Result<(), Diagnostic> {
        if self.remaining < amount {
            return Err(Diagnostic::new(
                DiagnosticKind::ExecutionLimit,
                span,
                format!("execution step limit of {} exceeded", self.limit),
            )
            .with_help("check loop progress or raise --max-steps / ExecutionLimits.max_steps"));
        }
        Ok(())
    }

    pub(crate) fn remaining_steps(&self) -> u64 {
        self.remaining
    }

    pub fn charge(&mut self, amount: u64, span: Span) -> Result<(), Diagnostic> {
        self.preflight_steps(amount, span)?;
        self.remaining -= amount;
        Ok(())
    }

    /// Exact charges through this point, including failures. All subtraction
    /// is safe because the budgets decrease only after successful preflight.
    pub(crate) fn usage(&self) -> ExecutionUsage {
        ExecutionUsage {
            steps: self.limit - self.remaining,
            vector_bytes: self.vector_limit - self.vector_remaining,
            text_bytes: self.text_limit - self.text_remaining,
            tuple_bytes: self.tuple_limit - self.tuple_remaining,
            bigint_bytes: self.bigint_limit - self.bigint_remaining,
            array_bytes: self.array_limit - self.array_remaining,
            ..ExecutionUsage::default()
        }
    }

    pub fn remaining_amounts(&self) -> BudgetAmounts {
        BudgetAmounts {
            steps: self.remaining,
            vector_bytes: self.vector_remaining,
            text_bytes: self.text_remaining,
            tuple_bytes: self.tuple_remaining,
        }
    }

    /// Replay work and allocations from a successful evaluation of the same
    /// input. If any allowance is insufficient, leave all budgets untouched so
    /// the caller can run the evaluator and report its first failing span.
    pub fn try_replay(&mut self, spent: BudgetAmounts) -> bool {
        if spent.steps > self.remaining
            || spent.vector_bytes > self.vector_remaining
            || spent.text_bytes > self.text_remaining
            || spent.tuple_bytes > self.tuple_remaining
        {
            return false;
        }
        self.remaining -= spent.steps;
        self.vector_remaining -= spent.vector_bytes;
        self.text_remaining -= spent.text_bytes;
        self.tuple_remaining -= spent.tuple_bytes;
        true
    }
}

pub(crate) fn text_construction(span: Span, message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::TextConstruction, span, message)
        .with_help("use nonnegative repetition counts and smaller strings; raise --max-text-bytes / ExecutionOptions.max_text_bytes for the cumulative payload quota")
}
