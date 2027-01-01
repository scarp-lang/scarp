# Standalone Linux x86-64 executables

`scarp native-exe` generates an executable Linux ELF64 image for a source
file containing supported functions and a zero-argument
`funcra main() -> integer` (which may be `pure` when it has no effects). The compiler uses the verified bounded
native call graph and x86-64 emitter. The output has its own process entry
and uses the Linux exit syscall. It has no linker, libc, dynamic loader
or interpreter dependency.

```sh
scarp native-exe linux-x86_64 1000 4096 examples/native_linux_exit.srp -o scarp-exit
./scarp-exit
echo $?
# 45
```

The first limit sets the shared native work allowance. The second sets the
maximum native private call-chain stack size in bytes, including return
addresses. The process startup stack is outside that allowance. The writer
requires a new destination path and publishes it atomically. Unix hosts
set its executable permissions. A Linux x86-64 environment runs the image.

| Process status | Meaning |
| --- | --- |
| 0–125 | The exact integer returned by `main` |
| 126 | `main` returned an integer outside the process result range |
| 129–135 | Native runtime status 1–7, offset by 128 |
| 143 | A reached native `assert(condition);` evaluated to false (status 15) |
| 141 | Invalid operand to a checked CPU query (native status 13) |

The compiler parses and typechecks the complete program, but standalone Linux
and Windows executables lower only functions reachable from `main`. Reachable
code must fit the established nonrecursive integer/boolean subset with checked
operations, bounded loops and supported inline aggregate locals. Reachable
tensor execution, heap-backed values, standard I/O, and recursive calls still
give E0049. Unused well-typed functions do not make a standalone executable
ineligible merely because they need the interpreter. Object, flat, and firmware
outputs retain their existing compilation rules.

Standalone host images use short jumps when the final displacement fits;
calls keep their existing encoding. The output writer verifies that the entry
point belongs to file-backed executable bytes before publishing. This check
validates the emitted container layout; it does not run the program. Impure functions can
query CPUID on Linux ELF64 and Windows PE32+ x86-64 executable targets with
`x86_cpuid(leaf, subleaf, selector)`. The first two operands must be unsigned
32-bit values; selectors 0 through 3 return zero-extended EAX, EBX, ECX or EDX.
This does not expose privileged kernel operations. Runtime process
statuses omit source spans. The relocatable object API retains its checked
status-and-span result for hosts that need that information.


### Checked ordinary integer math helpers

Both standalone host formats use the same scalar lowering for the ordinary
signed-64-bit helpers `integer_abs`, `integer_sign`, `integer_gcd` (alias
`integer_hcf`) and `integer_lcm`. They also work in the bounded native
integer-function and entry-object subsets. The legacy unbounded scalar
object subset is unchanged.

* Absolute value rejects the unrepresentable result for the minimum signed
  integer. Sign succeeds even for that input.
* GCD uses nonpositive signed magnitudes internally, so an intermediate
  magnitude of 2^63 is not an overflow. Only the final positive GCD must fit.
* LCM divides by the GCD before multiplying, checks each nonzero prefix and
  rejects unrepresentable results. The result of a variadic LCM with any zero
  operand is zero, after normal source-order operand evaluation.
* Invocation and extra-operand work charges are preserved. Each Euclidean
  remainder costs one native work unit, even when a divisor of magnitude one
  permits skipping the CPU remainder instruction. Binary zero LCM retains its
  remainder charges; variadic zero LCM skips them.

Euclid's algorithm is bounded over the signed-integer magnitude range and is
lowered into a forward-only conditional IR chain so that the existing scalar
verifier still checks all control-flow edges and definite assignment. This
initial native implementation spends machine-code space on the finite chain;
large variadic or repeated reductions can reach the existing IR/text limits
and are rejected rather than silently truncated. This representation adds no
runtime dependency and does not alter the checked status ABI.
