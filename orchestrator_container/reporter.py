import os
import numpy as np
import pandas as pd

from config import AGGREGATED_DIR, SEEDS


class AggregationReporter:

    def generate_report(self):
        reports = []

        for seed in SEEDS:
            path = os.path.join(
                AGGREGATED_DIR,
                f"pred_aggregated_seed{seed}.csv"
            )

            if not os.path.exists(path):
                raise FileNotFoundError(path)

            df = pd.read_csv(path)

            for subset in ["val", "test"]:
                part = df[df["subset"] == subset]

                if part.empty:
                    continue

                y_true = part["y_true"].to_numpy()
                y_pred = part["mu"].to_numpy()
                sigma = part["sigma"].to_numpy()

                errors = y_true - y_pred

                mae = np.mean(np.abs(errors))
                rmse = np.sqrt(np.mean(errors ** 2))
                ss_res = np.sum(errors ** 2)
                ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

                r2 = (
                    1 - ss_res / ss_tot
                    if ss_tot > 0 else float("nan")
                )

                reports.append({
                    "seed": seed,
                    "subset": subset,
                    "n_materials": len(part),
                    "MAE": mae,
                    "RMSE": rmse,
                    "R2": r2,
                    "mean_sigma": np.mean(sigma),
                    "coverage_95": np.mean(
                        np.abs(errors) <= 1.96 * sigma
                    )
                })

        report = pd.DataFrame(reports)

        output_path = os.path.join(
            AGGREGATED_DIR,
            "aggregation_report.csv"
        )

        report.to_csv(output_path, index=False)

        print("\n===== AGGREGATION REPORT =====")
        print(report.to_string(index=False))
        print(f"\n[SAVED] {output_path}")

        return output_path
