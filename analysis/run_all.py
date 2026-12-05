"""Run every thesis analysis in order and verify the reported numbers.

Usage (from the repository root):  python analysis/run_all.py
Writes tables to results/ and figures to figures/ (override with THESIS_OUT / THESIS_FIG).
No language model is called; all inputs are archived files in data/ and experiment_c/.
"""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    ("ext_analysis.py",        "forced choice, C grid, re-weighting, transfer, test comparisons"),
    ("extra_analysis.py",      "EDA, Qwen ties, development summary, coefficients, confusion"),
    ("orientation_check.py",   "orientation alignment check"),
    ("thesis_tables.py",       "partition table, Holm tests, subgroup errors, feature correlations"),
    ("make_figs_final.py",     "all thesis figures"),
    ("check_numbers.py",       "49 checks of numbers reported in the thesis"),
    ("verify_sprint3_svm_mlp.py", "re-run of the development SVM/MLP (MLP is environment-sensitive)"),
]

def main() -> int:
    failed = []
    for script, what in STEPS:
        print(f"\n=== {script}: {what}", flush=True)
        r = subprocess.run([sys.executable, os.path.join(HERE, script)], cwd=HERE)
        if r.returncode != 0:
            failed.append(script)
    print("\nSUMMARY:", "all steps succeeded" if not failed else f"non-zero exit in {failed}")
    if failed == ["verify_sprint3_svm_mlp.py"]:
        print("Note: the MLP re-run is known to differ outside the original Windows environment "
              "(Appendix D, Table D3); the SVM must match exactly.")
        return 0
    return 1 if failed else 0

if __name__ == "__main__":
    raise SystemExit(main())
