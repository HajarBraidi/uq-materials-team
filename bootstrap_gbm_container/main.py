
import argparse
import time
import numpy as np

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
    parser = argparse.ArgumentParser(
        description="Bootstrap GBM - Uncertainty Quantification"
    )

    parser.add_argument("--data-dir", default="../data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2, 3]
    )

    args = parser.parse_args()

    # 1. Chargement des données communes
    X, y, feature_names, compositions = load_data(args.data_dir)
    splits = load_splits(args.data_dir)

    print(f"Dataset : {X.shape[0]} matériaux")
    print(f"Features : {X.shape[1]}")
    print(f"Modèle : {MODEL_NAME}")

    all_metrics = {}
    training_times = {}

    # 2. Exécution des seeds
    for seed in args.seeds:

        if seed not in splits:
            raise ValueError(f"Seed {seed} absent de splits.json")

        split = splits[seed]

        print(f"\n--- Seed {seed} ---")

        t0 = time.time()

        # 3. Entraînement et prédictions validation/test
        ((mu_val, sigma_val), (mu_test, sigma_test)), models = fit_predict(
            X[split["train"]],
            y[split["train"]],
            [
                X[split["val"]],
                X[split["test"]]
            ],
            seed=seed
        )

        elapsed = time.time() - t0
        training_times[str(seed)] = elapsed

        print(f"Temps d'entraînement et prédiction : {elapsed:.2f} s")

        # 4. Recalibration sur le jeu de validation uniquement
        scale = sigma_scale(
            y[split["val"]],
            mu_val,
            sigma_val
        )

        sigma_val_cal = sigma_val * scale
        sigma_test_cal = sigma_test * scale

        print(f"Facteur de recalibration : {scale:.4f}")

        # 5. Évaluation sur le jeu de test
        metrics = {
            **accuracy_metrics(y[split["test"]], mu_test),
            **uncertainty_metrics(
                y[split["test"]],
                mu_test,
                sigma_test_cal
            )
        }

        all_metrics[str(seed)] = metrics

        print("Métriques test recalibrées :")
        for name, value in metrics.items():
            print(f"  {name}: {value:.4f}")

        # 6. Sauvegarde au format commun de l'équipe
        output_path = save_predictions(
            model_name=MODEL_NAME,
            seed=seed,
            split=split,
            y=y,
            mu_val=mu_val,
            sigma_val=sigma_val_cal,
            mu_test=mu_test,
            sigma_test=sigma_test_cal,
            out_dir=args.output_dir
        )

        print(f"Prédictions enregistrées : {output_path}")

    # 7. Calcul des statistiques entre les seeds
    metric_names = list(next(iter(all_metrics.values())).keys())

    summary = {}

    for name in metric_names:
        values = [m[name] for m in all_metrics.values()]
        summary[name] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values))
        }

    # 8. Informations globales du modèle
    info = {
        "model": MODEL_NAME,
        "parameters": PARAMS,
        "n_features": len(feature_names),
        "n_materials": len(y),
        "seeds": args.seeds,
        "training_times_seconds": training_times,
        "metrics_by_seed": all_metrics,
        "metrics_mean_std": summary
    }

    save_info(
        model_name=MODEL_NAME,
        info=info,
        out_dir=args.output_dir
    )

    print("\n--- Résumé final ---")
    for name, values in summary.items():
        print(
            f"{name}: "
            f"{values['mean']:.4f} ± {values['std']:.4f}"
        )

    print("\nExécution terminée.")


if __name__ == "__main__":
    main()
