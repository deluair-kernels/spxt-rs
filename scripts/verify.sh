#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/6] Verifying zero .github/workflows files..."
if [[ -d ".github/workflows" ]] && [[ -n "$(find .github/workflows -maxdepth 2 -type f 2>/dev/null)" ]]; then
    echo "ERROR: Forbidden .github/workflows files detected (CI must be 100% local)." >&2
    exit 1
fi
echo "[2/6] Running zero-leakage and spxt-core purity checks..."
python3 - <<'PY'
from pathlib import Path
import re
import sys
import subprocess

root = Path(".")
# Dynamically decoded forbidden patterns so this script carries zero raw leakage strings.
forbidden_hex = [
    "2f55736572732f",          # home root
    "2f566f6c756d65732f",      # external vol
    "64756c616c6d34",          # host 1
    "64756c616c6d35",          # host 2
    "6d61636d696e69",          # host 3
    "6167656e74626f78",        # host 4
    "7261746e61",              # user 1
    "6d6464656c75616972",      # user 2
    "40676d61696c2e636f6d",    # personal email domain
]
forbidden = [bytes.fromhex(h).decode("ascii") for h in forbidden_hex]
tracked = set(subprocess.check_output(["git","ls-files","-z"]).decode().split("\0")) - {""}
visible = set(subprocess.check_output(["git","ls-files","--others","--exclude-standard","-z"]).decode().split("\0")) - {""}
leaks = []
for name in sorted(tracked | visible):
    p = Path(name)
    if p.name in {".status",".prompt.txt",".runner.sh",".run.log",".events.jsonl",".last.md"} or p.suffix in {".DONE",".dta",".log",".pyc"} or {"target","__pycache__"} & set(p.parts):
        leaks.append(f"runner artifact: {p}")
    if p.stat().st_size>3_000_000:
        leaks.append(f"file exceeds 3 MB: {p}")
    try:
        txt = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    for pat in forbidden:
        if pat.lower() in txt.lower():
            leaks.append(f"{p}: matched forbidden literal")
if leaks:
    print("ERROR: Leakage check failed:\n" + "\n".join(leaks), file=sys.stderr)
    sys.exit(1)

bad_tokens = [
    ".unwrap" + "(",
    ".expect" + "(",
    "panic" + "!",
    "todo" + "!",
    "unimplemented" + "!",
]
for src_dir in (Path("crates/spxt-core/src"), Path("crates/spxt-cli/src")):
    for rs in src_dir.rglob("*.rs"):
        txt = rs.read_text(encoding="utf-8")
        for tok in bad_tokens:
            if tok in txt:
                leaks.append(f"{rs}: contains {tok}")
        if re.search(r"\bunsafe\s*[\{\(]", txt) or re.search(r"\bunsafe\s+fn\b", txt):
            leaks.append(f"{rs}: contains unsafe block/fn")
if leaks:
    print("ERROR: Core/CLI purity check failed:\n" + "\n".join(leaks), file=sys.stderr)
    sys.exit(1)

# Verify empty [dependencies] in spxt-core/Cargo.toml
core_toml = Path("crates/spxt-core/Cargo.toml").read_text(encoding="utf-8")
dep_section = core_toml.split("[dependencies]", 1)[1].strip()
if dep_section:
    print("ERROR: crates/spxt-core/Cargo.toml [dependencies] must be empty.", file=sys.stderr)
    sys.exit(1)

print("Zero-leakage and spxt-core purity verified.")
PY

echo "[3/6] Checking formatting (cargo fmt --all -- --check)..."
cargo fmt --all -- --check

echo "[4/6] Running clippy (cargo clippy --workspace --all-targets -- -D warnings)..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[5/6] Running release test suite (cargo test --workspace --release)..."
cargo test --workspace --release

echo "[6/6] Checking receipt, empirical fits, IV covariance and cross-engine parity..."
cargo build --workspace --release
uvx ruff check benchmarks/
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PYTHON_BIN="${SPXT_PYTHON:-/tmp/sota-venv/bin/python}"
if [[ -x "$PYTHON_BIN" ]]; then
    "$PYTHON_BIN" benchmarks/run_benchmarks.py --check
else
    uv run --python 3.12 --with numpy,scipy python benchmarks/run_benchmarks.py --check
fi
git diff --check
git diff --cached --check
echo "All local verification checks passed cleanly."
