#!/bin/sh
# COOL frontend tests: compile each tests/cool/*.cl with ccc, run it, and
# diff stdout against the matching .out file.
#
# Usage: tests/cool/run_tests.sh [path-to-ccc]
# If ccc does not exist yet it is built with cargo --release.
set -u

cd "$(dirname "$0")/../.." || exit 1
CCC="${1:-./target/release/ccc}"

if [ ! -x "$CCC" ]; then
    echo "building ccc..."
    cargo build --release || exit 1
fi

fail=0
for src in tests/cool/*.cl; do
    name=$(basename "$src" .cl)
    expected="tests/cool/$name.out"
    prog="/tmp/ccc_cool_test_$name"
    if ! "$CCC" -o "$prog" "$src"; then
        echo "FAIL $name: compilation failed"
        fail=1
        continue
    fi
    actual=$("$prog")
    status=$?
    if [ $status -ne 0 ]; then
        echo "FAIL $name: program exited with status $status"
        fail=1
        continue
    fi
    if [ "$actual" = "$(cat "$expected")" ]; then
        echo "PASS $name"
    else
        echo "FAIL $name: output mismatch"
        echo "--- expected ---"
        cat "$expected"
        echo "--- actual ---"
        echo "$actual"
        fail=1
    fi
    rm -f "$prog"
done

# ---- GC mode: every test must produce identical output with --cool-gc ----
for src in tests/cool/*.cl; do
    name=$(basename "$src" .cl)
    expected="tests/cool/$name.out"
    prog="/tmp/ccc_cool_test_gc_$name"
    if ! "$CCC" --cool-gc -o "$prog" "$src"; then
        echo "FAIL $name (gc): compilation failed"
        fail=1
        continue
    fi
    actual=$("$prog")
    if [ "$actual" = "$(cat "$expected")" ]; then
        echo "PASS $name (gc)"
    else
        echo "FAIL $name (gc): output mismatch"
        fail=1
    fi
    rm -f "$prog"
done

# ---- GC stats: the stress test must actually collect ----
prog="/tmp/ccc_cool_test_gc_stats"
if "$CCC" --cool-gc -o "$prog" tests/cool/gc.cl; then
    stats=$(COOL_GC_STATS=1 "$prog" 2>&1 >/dev/null)
    echo "gc stats: $stats"
    case "$stats" in
        *" collections,"*)
            n=$(echo "$stats" | sed 's/.*COOL GC: \([0-9]*\) collections.*/\1/')
            if [ "$n" -gt 0 ]; then
                echo "PASS gc stats ($n collections)"
            else
                echo "FAIL gc stats: no collections occurred"
                fail=1
            fi
            ;;
        *)
            echo "FAIL gc stats: no stats line printed"
            fail=1
            ;;
    esac
    rm -f "$prog"
fi

if [ $fail -eq 0 ]; then
    echo "All COOL tests passed."
else
    echo "Some COOL tests FAILED."
fi
exit $fail
