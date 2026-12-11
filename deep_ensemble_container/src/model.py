
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


MODEL_NAME = "deep_ensemble_mlp"

PARAMS = dict(members=5)


def fit_predict(X_train, y_train, X_eval_list, seed):

    # 1. Data standardization
    sc = StandardScaler().fit(X_train)
    ym, ys = y_train.mean(), y_train.std()

    # 2. Feature clipping
    def Z(A):
        return np.clip(sc.transform(A), -5, 5)

    X_scaled = Z(X_train)
    y_scaled = (y_train - ym) / ys

    # 3. Train five independent neural networks
    nets = []

    for m in range(PARAMS["members"]):

        model = MLPRegressor(
            hidden_layer_sizes=(128, 64),
            early_stopping=True,
            max_iter=200,
            random_state=seed * 1000 + m,
        )

        model.fit(X_scaled, y_scaled)
        nets.append(model)

    # 4. Minimum uncertainty
    floor = 0.01 * ys

    # 5. Prediction and uncertainty estimation
    out = []

    for Xe in X_eval_list:

        Xe_scaled = Z(Xe)

        P = np.stack([
            n.predict(Xe_scaled) * ys + ym
            for n in nets
        ])

        mu = P.mean(axis=0)

        sigma = np.maximum(
            P.std(axis=0, ddof=1),
            floor
        )

        out.append((mu, sigma))

    return out, nets
