"""Shared helpers for the 4-person team (one UQ model per person).

Everybody uses:
  * the same data file      data/expt_gap_magpie.csv  (4,604 materials, 132 Magpie features, target gap_expt in eV)
  * the same splits         data/splits.json          (seeds 0-3, 70/10/20 train/val/test row indices)
  * the same output format  outputs/<model>/pred_<model>_seed<k>.csv  (see save_predictions)

so that the four models can be merged and compared fairly (merge_and_evaluate.py).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
from scipy import stats

TARGET = "gap_expt"
SEEDS = (0, 1, 2, 3)
REQUIRED_COLUMNS = ["row_index", "subset", "y_true", "mu", "sigma"]


# ----------------------------------------------------------------------------- data
def load_data(data_dir="data"):
    """Return X (n x 132 float array), y (n,), feature names, compositions."""
    df = pd.read_csv(os.path.join(data_dir, "expt_gap_magpie.csv"))
    y = df[TARGET].to_numpy(float)
    comps = df["composition"].tolist()
    X = df.drop(columns=[TARGET, "composition"])
    return X.to_numpy(float), y, list(X.columns), comps


def load_splits(data_dir="data"):
    with open(os.path.join(data_dir, "splits.json")) as fh:
        s = json.load(fh)
    return {int(k): {part: np.array(v) for part, v in d.items()} for k, d in s["seeds"].items()}


# ----------------------------------------------------------------------------- output format
def save_predictions(model_name, seed, split, y, mu_val, sigma_val, mu_test, sigma_test, out_dir="outputs"):
    """Write the common prediction file for one model and one seed.

    Columns: row_index (row of expt_gap_magpie.csv), subset ('val' or 'test'),
             y_true, mu (predicted mean, eV), sigma (predicted std, eV, > 0).
    """
    model_name = model_name.strip().lower().replace(" ", "_")
    rows = []
    for subset, idx, mu, sd in (("val", split["val"], mu_val, sigma_val), ("test", split["test"], mu_test, sigma_test)):
        rows.append(pd.DataFrame({"row_index": idx, "subset": subset, "y_true": y[idx],
                                  "mu": np.asarray(mu, float), "sigma": np.asarray(sd, float)}))
    df = pd.concat(rows, ignore_index=True)
    check_prediction_frame(df, split)
    d = os.path.join(out_dir, model_name)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"pred_{model_name}_seed{seed}.csv")
    df.to_csv(path, index=False)
    return path


def save_info(model_name, info: dict, out_dir="outputs"):
    """Free-form JSON next to the predictions: hyper-parameters, members, train time, hardware."""
    model_name = model_name.strip().lower().replace(" ", "_")
    d = os.path.join(out_dir, model_name)
    os.makedirs(d, exist_ok=True)
    info = dict(info, model=model_name, saved=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(d, f"info_{model_name}.json"), "w") as fh:
        json.dump(info, fh, indent=2)


def check_prediction_frame(df, split=None):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns {missing}")
    if not set(df.subset.unique()) <= {"val", "test"}:
        raise ValueError("subset must be 'val' or 'test'")
    if df[["mu", "sigma"]].isna().any().any():
        raise ValueError("NaN in mu or sigma")
    if (df.sigma <= 0).any():
        raise ValueError("sigma must be strictly positive (clip it, e.g. np.maximum(sigma, 1e-3))")
    if split is not None:
        for subset in ("val", "test"):
            got = np.sort(df.loc[df.subset == subset, "row_index"].to_numpy())
            if not np.array_equal(got, np.sort(split[subset])):
                raise ValueError(f"{subset} rows do not match splits.json - did you use the shared split?")
    return True


# ----------------------------------------------------------------------------- metrics
LEVELS = np.linspace(0.01, 0.99, 99)


def accuracy_metrics(y, mu):
    e = y - mu
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "R2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))}


def coverage_curve(y, mu, sigma, levels=LEVELS):
    z = np.abs(y - mu) / sigma
    return np.array([(z <= stats.norm.ppf(0.5 + p / 2)).mean() for p in levels])


def uncertainty_metrics(y, mu, sigma):
    err = np.abs(y - mu)
    order = np.argsort(sigma)
    half = order[: len(y) // 2]
    return {
        "NLL": float(np.mean(0.5 * np.log(2 * np.pi * sigma ** 2) + 0.5 * ((y - mu) / sigma) ** 2)),
        "miscal_area": float(np.mean(np.abs(coverage_curve(y, mu, sigma) - LEVELS))),
        "coverage_68": float(coverage_curve(y, mu, sigma, np.array([0.6827]))[0]),
        "coverage_95": float(coverage_curve(y, mu, sigma, np.array([0.95]))[0]),
        "mean_sigma": float(np.mean(sigma)),
        "spearman_sigma_err": float(stats.spearmanr(sigma, err).statistic),
        "MAE_50pct_most_confident": float(np.mean(err[half])),
    }


def sigma_scale(y_val, mu_val, sigma_val):
    """NLL-optimal scalar recalibration factor fitted on the validation set."""
    return float(np.sqrt(np.mean(((y_val - mu_val) / sigma_val) ** 2)))
