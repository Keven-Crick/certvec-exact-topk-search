#!/bin/bash
# Rebuild from scratch and run every small check, plain and with sanitizers. Old binaries are deleted first, so a failed
# build can never be mistaken for a passing run. Exit 0: everything passed.
cd "$(dirname "$0")" || exit 2
rm -f bounds bounds_san verify verify_san verify_base
BASE=
case $(uname -m) in
  x86_64) A=-march=x86-64-v3 ;;
  aarch64)
    A=-march=armv8.2-a+dotprod
    if grep -qw i8mm /proc/cpuinfo; then BASE=$A; A=$A+i8mm; fi ;;   # then both INT8 kernels are tested
  *) echo "unsupported architecture"; exit 2 ;;
esac
F="-std=c++20 -ffp-contract=off -Wall -Wextra -Werror -pthread"   # fused operations only where the code asks for them
S="-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all"
for p in bounds verify; do
  g++ $F $A -O3 $p.cpp -o $p && g++ $F $A $S $p.cpp -o ${p}_san || { echo "BUILD FAILED"; exit 1; }
done
runs=("bounds" "bounds_san" "verify small" "verify_san small")
if [ -n "$BASE" ]; then
  g++ $F $BASE -O3 verify.cpp -o verify_base || { echo "BUILD FAILED"; exit 1; }
  runs+=("verify_base small")
fi
bad=0
digest=
for p in "${runs[@]}"; do
  out=$(./$p 2>&1); rc=$?
  echo "== $p: exit $rc, $(echo "$out" | grep -c '^ok ') ok, $(echo "$out" | grep -c '^FAIL ') failed"
  echo "$out" | grep -E '^FAIL |^digest|control,|extremes|INT8 matrix|threshold test|index|ERROR|runtime error'
  [ $rc -eq 0 ] || { bad=1; echo "$out" | tail -20; }
  case $p in verify*)
    d=$(echo "$out" | awk '/^digest/ {print $2}'); digest=${digest:-$d}
    [ -n "$d" ] && [ "$d" = "$digest" ] || { echo "DIGEST DIFFERS"; bad=1; } ;;
  esac
done
[ $bad -eq 0 ] && echo "CHECK PASS $(uname -m) digest $digest" || echo "CHECK FAIL $(uname -m)"
exit $bad
