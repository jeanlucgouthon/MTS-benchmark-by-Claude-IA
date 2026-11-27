"""
demo.py
=======

Démonstration : pour chacun des 20 jeux, prétraite les données avec
``prepare_for_deep_learning`` et compare deux baselines (dernière valeur vs
saisonnière naïve) sur le test.  Le MSE est calculé sur les données normalisées, donc
comparable d'un jeu à l'autre.  Un bon modèle de deep learning doit battre ces baselines.

    python demo.py
"""
from __future__ import annotations

import numpy as np

from generators import generate_all
from preprocessing import last_value_forecast, prepare_for_deep_learning, seasonal_naive_forecast

HORIZON = 24


def main() -> None:
    print(f"{'jeu':<26s}{'N':>3s} {'période':>8s} {'hist':>5s}  {'x_train':<18s}"
          f"{'MSE dernier':>12s}{'MSE saison.':>12s}")
    for name, ds in generate_all().items():
        period = ds.main_period
        history = max(96, 2 * int(round(period))) if period else 96
        prep = prepare_for_deep_learning(ds.data, period=period, history=history, horizon=HORIZON)
        x, y = prep.test.x, prep.test.y
        mse_last = np.mean((last_value_forecast(x, HORIZON) - y) ** 2)
        mse_seas = np.mean((seasonal_naive_forecast(x, HORIZON, period) - y) ** 2) if period else float("nan")
        print(f"{name:<26s}{ds.n_series:>3d} {str(period):>8s} {history:>5d}  {str(prep.train.x.shape):<18s}"
              f"{mse_last:>12.3f}{mse_seas:>12.3f}")

    # Exemple avec profil saisonnier retiré, puis restauré à l'échelle d'origine :
    ds = generate_all(names=["common_multi_period"])["common_multi_period"]
    prep = prepare_for_deep_learning(ds.data, period=[24, 168], history=168, horizon=HORIZON,
                                     remove_seasonal_profile=True)
    restored = prep.inverse_transform_targets(prep.test.y, prep.test.y_index)
    truth = np.stack([ds.data[idx] for idx in prep.test.y_index[:5]])
    print("\nRestauration exacte de l'échelle d'origine :", np.allclose(restored[:5], truth, atol=1e-3))


if __name__ == "__main__":
    main()
