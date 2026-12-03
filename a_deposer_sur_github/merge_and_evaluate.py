#!/usr/bin/env python3
"""Merge the prediction files of all team members and evaluate them.

    python merge_and_evaluate.py --outputs . --data data --out team_results

Finds every pred_<model>_seed<k>.csv below --outputs, e.g. random_forest_outputs/ (format: see uq_common.save_predictions).
Builds, in addition to each model, the TEAM ENSEMBLE (equal-weight mixture of the models):
    mu_team    = mean_m mu_m
    sigma_team = sqrt( mean_m sigma_m^2  +  var_m mu_m )
                     (within-model uncertainty + between-model disagreement)
Accuracy and uncertainty quality are reported separately; uncertainty both raw and
after sigma-scaling fitted on the validation subset.
"""
import argparse
import glob
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uq_common import (LEVELS, accuracy_metrics, check_prediction_frame, coverage_curve,  # noqa: E402
                       load_splits, sigma_scale, uncertainty_metrics)

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#ec4647"]


def read_model_files(outputs, splits):
    preds = {}
    # accepts <outputs>/<model>_outputs/ as well as <outputs>/outputs/<model>/ (any depth)
    for f in sorted(set(glob.glob(os.path.join(outputs, "**", "pred_*_seed*.csv"), recursive=True))):
        m = re.match(r"pred_(.+)_seed(\d+)\.csv$", os.path.basename(f))
        if not m:
            continue
        model, seed = m.group(1), int(m.group(2))
        df = pd.read_csv(f)
        try:
            check_prediction_frame(df, splits.get(seed))
        except ValueError as e:
            print(f"  REJECTED {f}: {e}")
            continue
        preds.setdefault(model, {})[seed] = df.sort_values(["subset", "row_index"]).reset_index(drop=True)
        print(f"  ok  {f}  ({len(df)} rows)")
    return preds


def team_ensemble(preds, seeds):
    team = {}
    for seed in seeds:
        frames = [preds[m][seed] for m in preds]
        mus = np.stack([f.mu.to_numpy() for f in frames])
        sig = np.stack([f.sigma.to_numpy() for f in frames])
        base = frames[0][["row_index", "subset", "y_true"]].copy()
        base["mu"] = mus.mean(0)
        base["sigma"] = np.sqrt((sig ** 2).mean(0) + mus.var(0))
        team[seed] = base
    return team


def evaluate(df):
    va, te = df[df.subset == "val"], df[df.subset == "test"]
    k = sigma_scale(va.y_true.to_numpy(), va.mu.to_numpy(), va.sigma.to_numpy())
    y, mu, sd = te.y_true.to_numpy(), te.mu.to_numpy(), te.sigma.to_numpy()
    row = {**accuracy_metrics(y, mu)}
    row.update({f"raw_{a}": b for a, b in uncertainty_metrics(y, mu, sd).items()})
    row.update({f"recal_{a}": b for a, b in uncertainty_metrics(y, mu, sd * k).items()})
    row["recal_scale"] = k
    return row, (y, mu, sd, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=".")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="team_results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    splits = load_splits(a.data)
    print("Reading prediction files:")
    preds = read_model_files(a.outputs, splits)
    if not preds:
        sys.exit("no valid prediction files found")
    common = sorted(set.intersection(*[set(v) for v in preds.values()]))
    print(f"models: {list(preds)}; seeds present for every model: {common}")
    for m, d in preds.items():
        if set(d) != set(common):
            print(f"  note: {m} has seeds {sorted(d)}, only {common} are used")

    rows, curves = [], {}
    sets = {m: {s: preds[m][s] for s in common} for m in preds}
    if len(preds) >= 2:
        sets["TEAM_ENSEMBLE"] = team_ensemble(preds, common)
    for m, d in sets.items():
        curves[m] = []
        for s, df in d.items():
            r, c = evaluate(df)
            rows.append({"model": m, "seed": s, **r})
            curves[m].append(c)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(os.path.join(a.out, "metrics_per_seed.csv"), index=False)
    g = per_seed.drop(columns="seed").groupby("model", sort=False)
    summ = g.mean().round(4).astype(str) + " ± " + g.std().round(4).astype(str)
    cols = ["MAE", "RMSE", "R2", "raw_NLL", "raw_miscal_area", "raw_coverage_68", "raw_coverage_95",
            "recal_scale", "recal_NLL", "recal_miscal_area", "recal_coverage_68", "recal_coverage_95",
            "raw_spearman_sigma_err", "raw_MAE_50pct_most_confident"]
    summ = summ[cols].reset_index()
    summ.to_csv(os.path.join(a.out, "summary_mean_sd.csv"), index=False)
    with open(os.path.join(a.out, "summary.md"), "w") as fh:
        fh.write("| " + " | ".join(summ.columns) + " |\n|" + "---|" * len(summ.columns) + "\n")
        for _, r in summ.iterrows():
            fh.write("| " + " | ".join(map(str, r.values)) + " |\n")
    print(open(os.path.join(a.out, "summary.md")).read())

    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for i, (m, cs) in enumerate(curves.items()):
        col = "#191919" if m == "TEAM_ENSEMBLE" else COLORS[i % len(COLORS)]
        ls = "--" if m == "TEAM_ENSEMBLE" else "-"
        ax[0].plot(LEVELS, np.mean([coverage_curve(y, mu, sd) for y, mu, sd, k in cs], 0), color=col, ls=ls, lw=2, label=m)
        ax[1].plot(LEVELS, np.mean([coverage_curve(y, mu, sd * k) for y, mu, sd, k in cs], 0), color=col, ls=ls, lw=2, label=m)
        q = np.linspace(0.05, 1, 40)
        ret = [[np.mean(np.abs(y - mu)[np.argsort(sd)[: max(1, int(f * len(y)))]]) for f in q] for y, mu, sd, k in cs]
        ax[2].plot(q * 100, np.mean(ret, 0), color=col, ls=ls, lw=2, label=m)
    for x, t in ((ax[0], "σ brut / raw"), (ax[1], "σ recalibré / recalibrated")):
        x.plot([0, 1], [0, 1], color="#999", lw=1, ls=":")
        x.set_title(t); x.set_xlabel("expected coverage"); x.set_ylabel("observed coverage (test)")
    ax[2].set_title("error retention"); ax[2].set_xlabel("% retained (lowest σ first)"); ax[2].set_ylabel("MAE [eV]")
    ax[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "calibration_team.png"), dpi=150)
    json.dump({"models": list(preds), "seeds": common}, open(os.path.join(a.out, "run.json"), "w"))
    print(f"written to {a.out}/")


if __name__ == "__main__":
    main()
