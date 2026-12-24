#!/usr/bin/env bash
# run_tests.sh TEST...: run test programs side by side, each in a directory of its own, and print the log of any that fails.
# TEST_JOBS: how many at once (default: CPUs). TEST_SKIP: names to leave out. TEST_TIMEOUT: seconds for each.
set -u
export ROOT=$PWD TEST_TIMEOUT=${TEST_TIMEOUT:-900}
export LD_LIBRARY_PATH=$ROOT/build/lib:${LD_LIBRARY_PATH:-}
JOBS=${TEST_JOBS:-$(getconf _NPROCESSORS_ONLN)}
WORK=$(mktemp -d "${TMPDIR:-/tmp}/gvtests.XXXXXX")
export WORK
trap 'rm -rf "${WORK:?}"' EXIT

run_one() {
  local name=${1##*/} start=$SECONDS rc
  local dir=$WORK/$(echo "$1" | tr / _)
  mkdir -p "$dir/tmp"
  (cd "$dir" && TMPDIR=$dir/tmp perl -e 'alarm shift; exec @ARGV or die "exec: $!\n"' "$TEST_TIMEOUT" "$ROOT/$1") > "$dir.log" 2>&1
  rc=$?
  rm -rf "${dir:?}"
  if [ $rc -eq 0 ]; then echo "ok    $((SECONDS - start))s  $name"; return 0; fi
  { echo "FAIL  $((SECONDS - start))s  $name (exit $rc)"; cat "$dir.log"; } > "$dir.out"
  cat "$dir.out"
  echo "$1" >> "$WORK/failed"
}
export -f run_one

for test in "$@"; do
  case " ${TEST_SKIP:-} " in *" ${test##*/} "*) echo "skip  ${test##*/}" >&2 ;; *) echo "$test" ;; esac
done | xargs -P "$JOBS" -I{} bash -c 'run_one {}'

if [ -s "$WORK/failed" ]; then echo "failed: $(paste -sd' ' "$WORK/failed")"; exit 1; fi
echo "all passed"
