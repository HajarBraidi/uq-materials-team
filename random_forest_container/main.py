"""Point d'entrée : charge les données, entraîne le modèle pour chaque seed,
sauvegarde les prédictions au format commun (uq_common.py) et affiche les métriques.

Exemple :
    python main.py --data-dir ..\\data --output-dir outputs --seeds 0 1 2 3
"""
import argparse
import os
import platform
import time

import pandas as pd

from uq_common import (accuracy_metrics, load_data, load_splits, save_info,
                       save_predictions, sigma_scale, uncertainty_metrics)
from src.model import METHOD, MODEL_NAME, PARAMS, fit_predict


def main():
    p = argparse.ArgumentParser(description=f"Entraîne et évalue le modèle {MODEL_NAME}")
    p.add_argument("--data-dir", default="data", help="dossier contenant expt_gap_magpie.csv et splits.json")
    p.add_argument("--output-dir", default="outputs", help="dossier où écrire les résultats")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3], help="seeds à exécuter")
    p.add_argument("--author", default=os.environ.get("AUTHOR", "Hajar"), help="nom de l'auteur")
    args = p.parse_args()

    # 1-2. données communes + mêmes partitions train/val/test
    X, y, _, _ = load_data(args.data_dir)
    splits = load_splits(args.data_dir)
    print(f"Données : {X.shape[0]} matériaux, {X.shape[1]} descripteurs")

    results, times, scales = [], [], []
    for seed in args.seeds:
        s = splits[seed]
        t0 = time.time()
        # 3-5. entraînement sur train, prédictions (mu, sigma) sur val et test
        (mu_va, sd_va), (mu_te, sd_te) = fit_predict(X[s["train"]], y[s["train"]],
                                                     [X[s["val"]], X[s["test"]]], seed)
        times.append(round(time.time() - t0, 2))
        # 8. sauvegarde au format commun (sigma brut ; la recalibration est refaite à la fusion)
        path = save_predictions(MODEL_NAME, seed, s, y, mu_va, sd_va, mu_te, sd_te, out_dir=args.output_dir)
        # 6. recalibration de sigma sur la validation
        k = sigma_scale(y[s["val"]], mu_va, sd_va)
        scales.append(k)
        # 7. métriques sur le test
        results.append({"seed": seed, **accuracy_metrics(y[s["test"]], mu_te),
                        **{f"{m}_recal": v for m, v in uncertainty_metrics(y[s["test"]], mu_te, sd_te * k).items()}})
        print(f"seed {seed} : {times[-1]:.1f} s -> {path}")

    save_info(MODEL_NAME, {"author": args.author, "method": METHOD, "params": PARAMS,
                           "seeds": args.seeds, "train_predict_seconds": times, "sigma_scale_val": scales,
                           "cpu_count": os.cpu_count(), "platform": platform.platform()},
              out_dir=args.output_dir)

    res = pd.DataFrame(results).set_index("seed")
    res.to_csv(os.path.join(args.output_dir, MODEL_NAME, f"metrics_{MODEL_NAME}.csv"))
    pd.set_option("display.width", 200)
    print("\nMétriques sur le test (par seed) :")
    print(res[["MAE", "RMSE", "R2", "NLL_recal", "coverage_95_recal", "miscal_area_recal"]].round(3))
    print("\nMoyenne sur les seeds :")
    print(res.mean().round(3).to_string())
    print(f"\nTerminé. Résultats dans {os.path.join(args.output_dir, MODEL_NAME)}")


if __name__ == "__main__":
    main()
