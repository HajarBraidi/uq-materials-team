import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

MODEL_NAME = "bootstrap_gbm"
PARAMS = dict(members=10)


def fit_predict(X_train, y_train, X_eval_list, seed):
    rng = np.random.default_rng(seed)
    models = []

    for m in range(PARAMS["members"]):
        idx = rng.integers(0, len(y_train), len(y_train))

        models.append(
            HistGradientBoostingRegressor(
                max_iter=300,
                learning_rate=0.05,
                random_state=seed * 1000 + m
            ).fit(X_train[idx], y_train[idx])
        )

    floor = 0.01 * np.std(y_train)
    out = []

    for Xe in X_eval_list:
        P = np.stack([mdl.predict(Xe) for mdl in models])

        out.append((
            P.mean(0),
            np.maximum(P.std(0, ddof=1), floor)
        ))

    return out, models