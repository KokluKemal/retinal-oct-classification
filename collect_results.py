"""
collect_results.py - rebuild the experiment log runs/results.csv from every runs/*/summary.json

train.py calls this automatically after each run. Run it by hand after copying a teammate's
run folders into runs/ (each person trains on their own account):
    python collect_results.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

from data import CLASS_NAMES

RESULT_FIELDS = ["name", "who", "model", "stage", "init", "weights", "size", "class_weight", "aug",
                 "dropout", "blocks", "trainable", "optimizer", "lr", "weight_decay", "batch_size",
                 "epochs_run", "max_epochs", "patience", "best_epoch", "val_macro_f1", "val_acc"] + \
                [f"val_recall_{c}" for c in CLASS_NAMES] + \
                ["params_total", "params_trainable", "seed", "minutes", "device", "date"]


def collect_results(runs_dir: str = "runs") -> str:
    rows = []
    for path in sorted(glob.glob(os.path.join(runs_dir, "*", "summary.json"))):
        with open(path, encoding="utf-8") as f:
            rows.append(json.load(f))
    rows.sort(key=lambda r: (r.get("date", ""), r["name"]))
    out = os.path.join(runs_dir, "results.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return out


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "runs"
    print("written:", collect_results(folder))
