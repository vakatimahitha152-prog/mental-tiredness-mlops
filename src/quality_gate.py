"""CI quality gate: fails (exit 1) if the freshly trained champion is not good enough."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import ROOT, load_params


def main():
    p = load_params()
    m = json.loads((ROOT / p["paths"]["reports_dir"] / "metrics.json").read_text())
    ev = p["evaluation"]
    checks = {
        f"test R2 {m['test_r2']:.3f} >= {ev['min_test_r2']}": m["test_r2"] >= ev["min_test_r2"],
        f"generalisation gap {m['generalisation_gap']:.3f} < {ev['max_gap']}": m["generalisation_gap"] < ev["max_gap"],
        "no heuristic fallback in champion selection": not m["heuristic_fallback_used"],
    }
    for k, ok in checks.items():
        print(("✅ " if ok else "❌ ") + k)
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
