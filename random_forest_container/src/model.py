"""Modèle Random Forest avec incertitude (mu, sigma).

mu    = moyenne des prédictions des 200 arbres
sigma = écart-type des prédictions des 200 arbres (incertitude)

>>> Pour un autre modèle : c'est CE fichier que chaque membre remplace.
    Il suffit de garder la même fonction fit_predict(...) avec les mêmes
    entrées et la même sortie.
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor

MODEL_NAME = "random_forest"          # nom utilisé pour le dossier outputs/<MODEL_NAME>/
METHOD = "RandomForestRegressor, sigma = std of trees"
PARAMS = dict(n_estimators=200, max_features=0.33, min_samples_leaf=1, n_jobs=-1)


def fit_predict(X_train, y_train, X_eval_list, seed):
    """Entraîne sur (X_train, y_train) et renvoie [(mu, sigma), ...] pour chaque X_eval."""
    rf = RandomForestRegressor(random_state=seed, **PARAMS).fit(X_train, y_train)
    floor = 0.01 * np.std(y_train)                     # sigma toujours > 0
    out = []
    for Xe in X_eval_list:
        trees = np.stack([t.predict(Xe) for t in rf.estimators_])   # (200, n)
        out.append((trees.mean(axis=0), np.maximum(trees.std(axis=0, ddof=1), floor)))
    return out
