"""Bucket-invariance table from tools/q7_t1.sh outputs -> results/final/bucket_invariance.csv."""
import csv, glob, json, os

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
SRC = os.path.join(R, "phase1", "q7_t1")
NA = [  # (a, b, why)
    ("C_768", "C_8192", "C 8192 hangs at runtime (no capture)"),
    ("C_2048", "C_8192", "C 8192 hangs at runtime (no capture)"),
    ("C_4096", "C_8192", "C 8192 hangs at runtime (no capture)"),
    ("C_8192", "V_8192", "C 8192 hangs at runtime (no capture)"),
] + [(f"{b}_768", f"{b}_{n}", f"{b} has teacher-forced outputs at 768 only ({b} {n} build never captured)")
     for b in ("E", "Eh") for n in (2048, 4096)]
COLS = ["kind", "a", "b", "n_positions", "pct_bit_identical", "positions_differ", "prompts_differ", "max_abs_logit_diff",
        "kl_mean", "kl_max", "top1_agree_pct", "top1_changes", "kl_golden_a", "kl_golden_b", "available", "source"]


def kind(a, b):
    ba, bb = a.split("_")[0], b.split("_")[0]
    if ba == bb:
        return "self_across_lengths"
    if {ba, bb} == {"XLA", "XLAcap"}:
        return "capture_vs_production"
    return "C_vs_V_same_length"


rows = []
for f in sorted(glob.glob(f"{SRC}/*_vs_*.json")):
    a, b = os.path.basename(f)[:-5].split("_vs_")
    j = json.load(open(f))
    n = j["n_positions"]
    pp = [k for k, v in j["per_prompt"].items() if v["positions_differ"]]
    rows.append({"kind": kind(a, b), "a": a, "b": b, "n_positions": n,
                 "pct_bit_identical": round(100 * (n - j["positions_differ"]) / n, 3),
                 "positions_differ": j["positions_differ"], "prompts_differ": f"{len(pp)}/{len(j['per_prompt'])}",
                 "max_abs_logit_diff": j["max_abs_logit_diff"], "kl_mean": f"{j['kl_run1_run2_mean']:.4e}",
                 "kl_max": f"{j['kl_run1_run2_max']:.4f}", "top1_agree_pct": round(100 * (n - j["top1_changes"]) / n, 3),
                 "top1_changes": j["top1_changes"], "kl_golden_a": f"{j['kl_vs_golden_mean']['a']:.4e}",
                 "kl_golden_b": f"{j['kl_vs_golden_mean']['b']:.4e}", "available": "yes",
                 "source": f"results/phase1/q7_t1/{os.path.basename(f)}"})
for a, b, why in NA:
    rows.append({"kind": kind(a, b), "a": a, "b": b, "available": f"not available: {why}"})
order = {"self_across_lengths": 0, "C_vs_V_same_length": 1, "capture_vs_production": 2}
border = {"XLA": 0, "B": 1, "C": 2, "V": 3, "E": 4, "Eh": 5}
rows.sort(key=lambda r: (order[r["kind"]], border[r["a"].split("_")[0]], r["available"] != "yes",
                         int(r["a"].split("_")[1]), int(r["b"].split("_")[1])))
with open(os.path.join(R, "final", "bucket_invariance.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, COLS)
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(" | ".join(str(r.get(c, "")) for c in COLS[:12]))
