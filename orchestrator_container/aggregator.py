import os
import json
import numpy as np
import pandas as pd

from config import MODEL_OUTPUTS, AGGREGATED_DIR, SEEDS


class UncertaintyAggregator:

    MODELS = [
        "bootstrap_gbm",
        "random_forest",
        "deep_ensemble"
    ]

    REQUIRED_COLUMNS = [
        "row_index",
        "subset",
        "y_true",
        "mu",
        "sigma"
    ]

    def __init__(self):
        os.makedirs(AGGREGATED_DIR, exist_ok=True)

    @staticmethod
    def calibration_scale(y_true, mu, sigma):
        """Estimate an uncertainty scale using validation data only."""
        sigma = np.maximum(np.asarray(sigma, dtype=float), 1e-12)
        residuals = np.asarray(y_true, dtype=float) - np.asarray(mu, dtype=float)

        # Gaussian NLL-optimal multiplicative scale.
        scale_squared = np.mean((residuals / sigma) ** 2)
        return float(np.sqrt(max(scale_squared, 1e-12)))

    def load_predictions(self, model_name, seed):
        disk_name = "deep_ensemble_mlp" if model_name == "deep_ensemble" else model_name

        path = os.path.join(
            MODEL_OUTPUTS[model_name],
            disk_name,
            f"pred_{disk_name}_seed{seed}.csv"
        )

        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing prediction file: {path}")

        df = pd.read_csv(path)

        missing = set(self.REQUIRED_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")

        if df.duplicated(["row_index", "subset"]).any():
            raise ValueError(f"{path}: duplicate material/subset rows")

        if df[self.REQUIRED_COLUMNS].isna().any().any():
            raise ValueError(f"{path}: missing values")

        if (df["sigma"] <= 0).any():
            raise ValueError(f"{path}: sigma must be positive")

        return df.sort_values(["subset", "row_index"]).reset_index(drop=True)

    def load_model_info(self, model_name):
        disk_name = "deep_ensemble_mlp" if model_name == "deep_ensemble" else model_name

        path = os.path.join(
            MODEL_OUTPUTS[model_name],
            disk_name,
            f"info_{disk_name}.json"
        )

        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing model metadata: {path}")

        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    def get_calibration_scale(self, model_name, info, seed, val_df):
        # Bootstrap GBM CSV files already contain calibrated sigma.
        if model_name == "bootstrap_gbm":
            return 1.0

        # Use a saved calibration factor when available.
        saved_scales = info.get("sigma_scale_val")

        if saved_scales is not None:
            seeds = info.get("seeds", SEEDS)

            if seed not in seeds:
                raise ValueError(f"Seed {seed} missing from metadata")

            return float(saved_scales[seeds.index(seed)])

        # Otherwise, estimate calibration using validation rows only.
        val = val_df[val_df["subset"] == "val"]

        if val.empty:
            raise ValueError(
                f"No validation rows available for {model_name}, seed {seed}"
            )

        return self.calibration_scale(
            val["y_true"].to_numpy(),
            val["mu"].to_numpy(),
            val["sigma"].to_numpy()
        )

    def aggregate_seed(self, seed):
        frames = {}
        infos = {}

        for model in self.MODELS:
            frames[model] = self.load_predictions(model, seed)
            infos[model] = self.load_model_info(model)

        reference = frames[self.MODELS[0]]

        for model in self.MODELS[1:]:
            current = frames[model]

            if not reference[["row_index", "subset"]].equals(
                current[["row_index", "subset"]]
            ):
                raise ValueError(
                    f"Row indices or subsets differ for seed {seed}: {model}"
                )

            if not np.allclose(
                reference["y_true"],
                current["y_true"],
                rtol=0,
                atol=1e-12
            ):
                raise ValueError(
                    f"y_true differs for seed {seed}: {model}"
                )

        result = reference[["row_index", "subset", "y_true"]].copy()

        means = []
        variances = []

        for model in self.MODELS:
            df = frames[model]
            scale = self.get_calibration_scale(
                model, infos[model], seed, df
            )

            means.append(df["mu"].to_numpy(dtype=float))
            variances.append(
                (df["sigma"].to_numpy(dtype=float) * scale) ** 2
            )

        means = np.stack(means, axis=0)
        variances = np.stack(variances, axis=0)

        precisions = 1.0 / np.maximum(variances, 1e-12)
        weights = precisions / precisions.sum(axis=0)

        final_mu = np.sum(weights * means, axis=0)

        final_variance = np.sum(
            weights * (
                variances + (means - final_mu[np.newaxis, :]) ** 2
            ),
            axis=0
        )

        result["mu"] = final_mu
        result["sigma"] = np.sqrt(np.maximum(final_variance, 1e-12))

        return result

    def aggregate_all(self):
        outputs = []

        for seed in SEEDS:
            print(f"[AGGREGATION] Seed {seed}")
            result = self.aggregate_seed(seed)

            path = os.path.join(
                AGGREGATED_DIR,
                f"pred_aggregated_seed{seed}.csv"
            )

            result.to_csv(path, index=False)
            outputs.append(path)

            print(f"[SAVED] {path}")

        return outputs

