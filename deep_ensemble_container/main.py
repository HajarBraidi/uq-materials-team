
import argparse
import os
import platform
import time

import pandas as pd

from src.model import MODEL_NAME, PARAMS, fit_predict

from uq_common import (
    load_data,
    load_splits,
    save_predictions,
    save_info,
    accuracy_metrics,
    uncertainty_metrics,
    sigma_scale,
)


def main():

    # 1. Command-line arguments
    parser = argparse.ArgumentParser(
        description="Deep Ensemble MLP - G8 Project"
    )

    parser.add_argument(
        "--data-dir",
        default="../data"
    )

    parser.add_argument(
        "--output-dir",
        default="outputs"
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        choices=[0, 1, 2, 3],
        default=[0, 1, 2, 3]
    )

    args = parser.parse_args()

    # 2. Load shared dataset and splits
    X, y, feature_names, compositions = load_data(
        args.data_dir
    )

    splits = load_splits(args.data_dir)

    print(f"Model: {MODEL_NAME}")
    print(f"Dataset: {X.shape[0]} materials")
    print(f"Features: {X.shape[1]}")
    print(f"Seeds: {args.seeds}")

    results = []
    times = []

    total_start = time.perf_counter()

    # 3. Execute experiments
    for seed in args.seeds:

        print(f"\n===== SEED {seed} =====", flush=True)

        s = splits[seed]

        start = time.perf_counter()

        ((mu_va, sd_va), (mu_te, sd_te)), _ = fit_predict(
            X[s["train"]],
            y[s["train"]],
            [X[s["val"]], X[s["test"]]],
            seed
        )

        elapsed = time.perf_counter() - start
        times.append(elapsed)

        # 4. Recalibrate uncertainty on validation data
        k = sigma_scale(
            y[s["val"]],
            mu_va,
            sd_va
        )

        # 5. Evaluate predictive performance
        accuracy = accuracy_metrics(
            y[s["test"]],
            mu_te
        )

        # 6. Evaluate recalibrated uncertainty
        uncertainty = uncertainty_metrics(
            y[s["test"]],
            mu_te,
            sd_te * k
        )

        results.append({
            "seed": seed,
            **accuracy,
            **{
                f"{m} (recal.)": v
                for m, v in uncertainty.items()
            }
        })

        # 7. Save predictions in the team's format
        path = save_predictions(
            MODEL_NAME,
            seed,
            s,
            y,
            mu_va,
            sd_va,
            mu_te,
            sd_te,
            out_dir=args.output_dir
        )

        print(f"Training and prediction: {elapsed:.3f} s")
        print(f"Calibration factor: {k:.3f}")
        print("Accuracy:", accuracy)
        print("Uncertainty:", uncertainty)
        print(f"Saved: {path}")

    # 8. Save model metadata
    save_info(
        MODEL_NAME,
        {
            "author": "Fatima Zahra Salmi",
            "method": MODEL_NAME,
            "params": PARAMS,
            "seeds": args.seeds,
            "train_predict_seconds": times,
            "cpu_count": os.cpu_count(),
            "platform": platform.platform()
        },
        out_dir=args.output_dir
    )

    # 9. Display final results
    res = pd.DataFrame(results).set_index("seed")

    print("\n===== FINAL RESULTS =====")
    print(res.round(3).to_string())

    if len(args.seeds) > 1:

        summary = pd.DataFrame({
            "mean": res.mean(),
            "std": res.std()
        })

        print("\n===== MEAN AND STD =====")
        print(summary.round(3).to_string())

    total_time = time.perf_counter() - total_start

    print(f"\nTotal experiment time: {total_time:.3f} s")

    print(
        f"Throughput: "
        f"{len(args.seeds) / total_time:.3f} experiments/s"
    )

    print("\nExecution completed successfully.")


if __name__ == "__main__":
    main()
