#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
target="$PWD/../.work/lean"
mkdir -p "$target"
if command -v lean >/dev/null 2>&1; then
  checker=(lean)
elif command -v stack+ >/dev/null 2>&1; then
  checker=(stack+ extra lean +4.36.0)
else
  echo 'Optional proof check requires Lean 4.36.0. See formal/README.md.' >&2
  exit 2
fi
version="$("${checker[@]}" --version)"
case "$version" in
  "Lean (version 4.36.0,"*) printf '%s\n' "$version" ;;
  *) echo "Expected Lean 4.36.0, found $version" >&2; exit 2 ;;
esac
for file in Wiring Variance; do
  "${checker[@]}" -DwarningAsError=true -o "$target/$file.olean" "$file.lean"
done
LEAN_PATH="$target" "${checker[@]}" -DwarningAsError=true Accept.lean >"$target/accept.log"
cat "$target/accept.log"
python3 -B - "$target/accept.log" <<'PY'
import re, sys
lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
wanted = set("Blackout.wiring Blackout.realization Blackout.local_failure Blackout.cutoff covered missing_hypothesis spin_bound scaled_bound timing_average".split())
for line in lines:
    m = re.fullmatch(r"'([^']+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]+)\])", line)
    if m is None or m[1] not in wanted:
        raise SystemExit(f"unexpected acceptance output: {line}")
    wanted.remove(m[1])
    if m[2] and set(m[2].split(", ")) - {"propext", "Quot.sound", "Classical.choice"}:
        raise SystemExit(f"unapproved axiom in {line}")
if wanted:
    raise SystemExit(f"missing check for {wanted}")
print("Checked nine declarations with only Lean's standard logical foundations.")
PY
