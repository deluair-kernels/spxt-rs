#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/6] Verifying zero .github/workflows files..."
if [[ -d ".github/workflows" ]] && [[ -n "$(find .github/workflows -maxdepth 2 -type f 2>/dev/null)" ]]; then
    echo "ERROR: Forbidden .github/workflows files detected (CI must be 100% local)." >&2
    exit 1
fi
if [[ -x "${HOME}/dotfiles/bin/gh-actions-cost-guard" ]]; then
    "${HOME}/dotfiles/bin/gh-actions-cost-guard" .
fi

echo "[2/6] Running zero-leakage and spxt-core purity checks..."
python3 - <<'PY'
from pathlib import Path
import re
import sys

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
skip_dirs = {".git", "target", "__pycache__", ".venv", ".pytest_cache", ".ruff_cache"}
leaks = []
for p in root.rglob("*"):
    if not p.is_file() or any(part in skip_dirs for part in p.parts):
        continue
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

echo "[6/6] Running ruff check and idempotent live parity/scale verification..."
uvx ruff check benchmarks/
TMP_RECEIPT="$(mktemp -t spxt_receipt.XXXXXX.json)"
trap 'rm -f "$TMP_RECEIPT"' EXIT
uv run --with numpy,scipy python3 benchmarks/run_benchmarks.py --out "$TMP_RECEIPT" >/dev/null
uv run --with numpy,scipy python3 benchmarks/run_benchmarks.py --check >/dev/null
python3 - "$TMP_RECEIPT" <<'PY'
import json
import math
from pathlib import Path
import sys

live_path = Path(sys.argv[1])
tracked_path = Path("benchmarks/results.json")

for label, p in (("live_receipt", live_path), ("tracked_receipt", tracked_path)):
    if not p.exists():
        print(f"ERROR: Missing {label} at {p}", file=sys.stderr)
        sys.exit(1)
    data = json.loads(p.read_text(encoding="utf-8"))
    rust_ms = data["engines"]["rust_m5"]["median_ms"]
    py_ms = data["engines"]["python_m5"]["median_ms"]
    max_abs = data["parity"]["max_abs_diff"]
    cheb_diff = data["parity"]["logdet_chebyshev_abs_diff"]
    if not (math.isfinite(rust_ms) and rust_ms > 0 and math.isfinite(py_ms) and py_ms > 0):
        print(f"ERROR: Invalid benchmark timings in {label}", file=sys.stderr)
        sys.exit(1)
    if not (math.isfinite(max_abs) and max_abs <= 1e-9):
        print(f"ERROR: Parity max_abs_diff={max_abs} exceeds 1e-9 in {label}", file=sys.stderr)
        sys.exit(1)
    if not (math.isfinite(cheb_diff) and cheb_diff <= 1e-10):
        print(f"ERROR: logdet_chebyshev_abs_diff={cheb_diff} exceeds 1e-10 in {label}", file=sys.stderr)
        sys.exit(1)

tracked = json.loads(tracked_path.read_text(encoding="utf-8"))
readme = Path("README.md").read_text(encoding="utf-8")
expected_tokens = [
    f"{tracked['engines']['rust_m5']['median_ms']} ms",
    f"{tracked['engines']['python_m5']['median_ms']} ms",
    f"{tracked['speedups']['rust_vs_python']}x",
    f"{tracked['threads']['rust_default']} threads",
]
for tok in expected_tokens:
    if tok not in readme:
        print(f"ERROR: README.md missing synced benchmark value '{tok}' from benchmarks/results.json", file=sys.stderr)
        sys.exit(1)

live = json.loads(live_path.read_text(encoding="utf-8"))
print(
    f"Live verification PASS: rust={live['engines']['rust_m5']['median_ms']}ms, "
    f"py={live['engines']['python_m5']['median_ms']}ms, "
    f"max_abs={live['parity']['max_abs_diff']:.3e}, "
    f"logdet_cheb={live['parity']['logdet_chebyshev_abs_diff']:.3e}"
)
PY

echo "All local verification checks passed cleanly."
