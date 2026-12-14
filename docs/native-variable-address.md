# Experimental native variable addresses

The x86-64 UEFI kernel target accepts `address_of(binding)` for an initialized
named `integer` binding, including an integer parameter. The result is a
`usize` holding the effective address of the original native stack slot.
This operation is impure and is rejected in the interpreter, scalar targets,
firmware loader, and pure functions.

```scarp
funcra kernel() -> integer {
    var x = 42;
    bind first = address_of(x);
    x = 99;
    bind second = address_of(x);
    if first != second { return 1; }
    return 0;
}
```

## Contract

- Exactly one positional named integer binding; literals, computed values,
  projections, and explicit type arguments are not accepted.
- Equal values in distinct logical bindings do not imply equal addresses.
- Reassignment preserves the address in a single active frame. The address
  is only an observation; it does not extend the binding or frame lifetime.
  Repeated loop iterations or subsequent invocations may reuse addresses.
- Results are effective addresses, not physical RAM addresses. They are not
  portable, deterministic identifiers and must not be persisted.
- No general-purpose pointer type, dereference, arbitrary memory access,
  or host/interpreter address disclosure is introduced. The existing
  kernel scratch-region operations retain their checked offset contract.
- A function containing address-taking conservatively disables local stack
  lane packing. Existing native work and stack budgets remain enforced.

## Lowering

The resolver checks target capability, purity, arity, operand shape and
type. The scalar IR records the logical integer slot rather than loading
or copying its value. Definite-initialization verification treats the slot
as a read. The encoder maps the local through the existing frame layout
and emits x86-64 LEA (opcode 8D) using RSP as the base. The normal optimizer
does not fold the address into a constant.

## Qualification

Run `cargo fmt --check`, `cargo test --test uefi_application`,
`cargo test --all-targets`, and the existing bare-metal UEFI smoke test
with QEMU/OVMF. The address probe checks identity across reassignment,
distinct equal-valued bindings, nonzero and eight-byte alignment.
Until these checks pass, treat this branch as an experimental candidate.
