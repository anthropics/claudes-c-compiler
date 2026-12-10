# COOL Support in CCC

CCC includes a frontend for **COOL**, the Classroom Object-Oriented
Language from Stanford's CS143 compiler course (see the *COOL Reference
Manual*). The frontend lives in `src/frontend/cool/` and works by
transpiling COOL to C99, which is then compiled by CCC's normal C
pipeline — the same way multi-language compilers typically bootstrap a
new frontend.

## Usage

```bash
ccc -o prog prog.cl        # compile and link
ccc -c prog.cl             # compile to prog.o
ccc -S prog.cl             # emit assembly (via the generated C)
ccc -E prog.cl             # print the generated C source
ccc -x cool -o prog input  # treat `input` as COOL whatever its name
ccc --cool-gc -o prog prog.cl  # compile with garbage collection (below)
```

`--cool-gc` applies only to COOL inputs. If it is given with no COOL
input on the command line, the driver warns that it has no effect.

Any `.cl` file on the command line is recognized as COOL. `-x cool`
applies the COOL frontend to subsequent inputs regardless of extension
(until `-x none` or another `-x`). All four target binaries share the
driver, so COOL works with each of them.

## What is supported

The full core language:

- Classes with single inheritance; attributes and methods; method
  overriding (formal types invariant, return type may narrow).
- All expression forms: assignment, dynamic dispatch, static dispatch
  (`expr@Type.method(...)`), self-dispatch, `if`, `while`, blocks,
  `let` (including multiple bindings), `case`, `new`, `isvoid`, `~`,
  `not`, arithmetic, comparisons, literals, `self`.
- `SELF_TYPE` in the common forms: method return types, `new SELF_TYPE`,
  `let` variable types, with the manual's conformance rules
  (SELF_TYPE ≤ SELF_TYPE; SELF_TYPE_C ≤ T iff C ≤ T; no class conforms
  to SELF_TYPE).
- Semantic checks: inheritance graph and cycles, undefined classes,
  attribute redefinition, override signature mismatches, scoping of
  `let`/`case` variables and formals, conformance of initializers,
  arguments, assignments and return values, and the requirement of a
  `Main` class with a parameterless `main` method. Errors are reported
  as `file:line: error: message`.
- The basic classes:
  - `Object`: `abort()`, `type_name()`, `copy()`
  - `IO`: `out_string`, `out_int`, `in_string`, `in_int`
  - `String`: `length`, `concat`, `substr`
  - `Int`, `Bool`: value classes (may not be inherited from)
- Runtime errors abort with a message on stderr: dispatch on void,
  case on void, case with no matching branch, division by zero, and
  substring out of range.

One extension beyond the CS143 specification: `IO.out_bool(x : Bool)`
prints `true`/`false`. It is an extra method on `IO`, so it does not
affect conforming COOL programs.

## Object representation

- Every COOL value is a pointer to a heap object whose first member is
  a header: a vtable pointer and an integer class tag. COOL *void* is a
  null pointer, so `isvoid` is a null check. `Int`, `Bool` and `String`
  are boxed heap objects.
- A class's object struct contains all attributes — inherited first, in
  declaration order — so a subclass object can be cast to any ancestor's
  struct type. A class's vtable struct likewise extends its parent's
  vtable as a prefix; dynamic dispatch casts the receiver's vtable to
  the static type's vtable struct and calls through it. Static dispatch
  calls the named class's implementation function directly.
- `case` uses the runtime class tags: among branches whose type is an
  ancestor-or-self of the scrutinee's runtime class, the one with the
  greatest inheritance depth wins (the closest match).
- The generated C `main` constructs a `Main` object and calls `main()`.

## Garbage collection (`--cool-gc`)

By default COOL objects are allocated with `malloc` and never freed.
With `--cool-gc`, the generated C defines `COOL_GC`, which routes every
allocation of COOL data (objects and string buffers) through a
conservative mark-and-sweep collector implemented in the runtime
(`src/frontend/cool/runtime/gc.c`, no external dependencies). Each
managed block carries a header (list link, size, mark bit) just before
the object, so the object layout is unchanged. Marking scans the stack
from the base captured in `main` (after a `setjmp` flush of
callee-saved registers) plus the contents of marked blocks, word by
word; a word that points at or into a managed block marks it, and the
sweep frees the rest. Allocation triggers a collection when the bytes
allocated since the last one exceed a threshold (64 KiB initially, then
twice the live heap). `COOL_GC_STATS=1 ./prog` prints the collection
count and heap figures to stderr at exit; the runtime also exposes
`cool_gc_collect()` to force a collection.

Collector limitations: it is *conservative*, so a raw integer that
happens to equal a block address can retain an otherwise-dead object
(boxed `Int`/`Bool` values are pointers, so genuine references are
found reliably). The pointer lookup is a linear scan of the block list,
so marking is quadratic in the worst case — correct, but slow for very
large heaps. Stack scanning is tested on x86-64 Linux only; other
targets compile but the root scan assumes a downward-growing stack.

## Limitations

- **No garbage collection by default.** Without `--cool-gc`, objects
  are allocated with `malloc` and never freed. Fine for teaching
  programs; do not run a COOL web server.
- `SELF_TYPE` corner cases beyond the common forms above follow the
  manual's conformance rules as implemented in
  `src/frontend/cool/checker.rs`; exotic combinations (e.g. least upper
  bounds mixing SELF_TYPE with unrelated classes) resolve SELF_TYPE to
  the enclosing class.
- `in_int` parses a leading integer from the input line and yields 0 if
  there is none (the reference runtime is stricter).
- Integer literals and `Int` values are held in a C `long`; arithmetic
  overflow wraps silently, as in the reference implementation's machine
  integers.
- Mixing COOL and C files in one link is not specially supported: each
  `.cl` file generates its own runtime and its own C `main`.

## Tests

`tests/cool/` contains example programs (`hello.cl`, `factorial.cl`,
`inheritance.cl`, `list.cl`, and `gc.cl`, a garbage-allocation stress
test) with expected outputs, and a test script:

```bash
tests/cool/run_tests.sh
```

It builds `ccc` if needed, compiles each example, runs it, and diffs
the output against the `.out` files — first without `--cool-gc`, then
again with it (outputs must be identical), and finally checks via
`COOL_GC_STATS=1` that the stress test actually triggered collections.
