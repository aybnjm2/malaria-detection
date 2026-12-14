import glob
import json
import os

rows = []
for path in sorted(glob.glob("outputs/metrics/*_eval.json")):
    r = json.load(open(path))
    t = r["test"]
    s = t["at_tuned_threshold"]
    c = r.get("complexity", {})
    rows.append([
        r["run"],
        f"{c['n_params'] / 1e6:.2f}" if c else "-",
        f"{c['gflops']:.2f}" if c else "-",
        f"{c['latency_ms_cpu']:.1f}" if c else "-",
        f"{t['auc_roc']:.4f}", f"{t['auc_pr']:.4f}",
        f"{s['sensitivity']:.3f}", f"{s['specificity']:.3f}",
        f"{s['f1']:.3f}", f"{s['mcc']:.3f}",
        f"{t['calibration']['ece']:.3f}",
    ])

header = ["run", "params (M)", "GFLOPs", "CPU ms", "AUC-ROC", "AUC-PR",
          "sensib.", "specif.", "F1", "MCC", "ECE"]
lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
lines += ["| " + " | ".join(r) + " |" for r in rows]
table = "\n".join(lines)
print(table)

os.makedirs("outputs", exist_ok=True)
with open("outputs/results_table.md", "w", encoding="utf-8") as f:
    f.write(table + "\n")
print("\nSauvegarde : outputs/results_table.md")