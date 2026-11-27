"""
preprocessing.py
================

Prétraitement des séries temporelles multivariées pour un modèle de deep learning
(prévision : historique de ``history`` pas  ->  futur de ``horizon`` pas).

Fonction principale
-------------------
>>> prep = prepare_for_deep_learning(values, period=24, history=96, horizon=24)
>>> prep.train.x.shape   # (n_fenêtres, history, n_series)
>>> prep.train.y.shape   # (n_fenêtres, horizon, n_series)

Ce que fait la fonction, dans l'ordre
-------------------------------------
1. Découpage CHRONOLOGIQUE train / val / test (jamais aléatoire : pas de fuite du futur).
2. (optionnel) Retrait du profil saisonnier moyen de période ``period`` (appris sur le train).
3. Normalisation par série (moyenne / écart-type appris sur le train uniquement).
4. Fenêtrage glissant ; les fenêtres de val/test utilisent la fin du segment précédent
   comme contexte d'historique, de sorte que TOUS les pas de val/test sont prédits.
5. (optionnel) Variables calendaires cycliques sin/cos(2π t / période), connues à
   l'avance, fournies pour l'historique (``x_mark``) et pour le futur (``y_mark``).

Rôle de l'argument ``period``
-----------------------------
* ``None``            : aucune information de période n'est utilisée ;
* un nombre           : période fondamentale (ex. 24) ;
* une liste de nombres: plusieurs périodes (ex. [24, 168]) -> une paire sin/cos par période.
  Le profil saisonnier (étape 2) n'utilise que la première période, qui doit être entière.
Pour des séries aux périodes hétérogènes, passer ``period=None`` ou la liste des périodes
pertinentes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Union

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

try:                                            # torch est optionnel
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:                             # pragma: no cover
    _TorchDataset = object

PeriodArg = Union[None, float, int, Sequence[float]]


# =============================================================================
# Outils élémentaires
# =============================================================================
def as_period_list(period: PeriodArg) -> List[float]:
    """Normalise l'argument ``period`` en liste de flottants (liste vide si ``None``)."""
    if period is None:
        return []
    if np.isscalar(period):
        return [float(period)]
    return [float(p) for p in period]


def periods_to_steps(n_periods: float, period: float) -> int:
    """Convertit un nombre de périodes en nombre de pas (ex. 3 périodes de 24 -> 72)."""
    return int(round(n_periods * period))


def cyclical_time_features(n_steps: int, periods: Sequence[float], offset: int = 0) -> np.ndarray:
    """Variables cycliques ``[sin(2π t/P), cos(2π t/P)]`` pour chaque période P.

    Retourne un tableau ``(n_steps, 2 * len(periods))``.  ``offset`` est l'indice
    absolu du premier pas, pour que la phase reste cohérente entre train/val/test.
    """
    t = (np.arange(n_steps) + offset)[:, None]
    p = np.asarray(periods, dtype=float)[None, :]
    angle = 2.0 * np.pi * t / p
    return np.concatenate([np.sin(angle), np.cos(angle)], axis=1)


class StandardScaler:
    """Normalisation par série : (x - moyenne) / écart-type, appris sur le train."""

    def fit(self, values: np.ndarray) -> "StandardScaler":
        self.mean_ = values.mean(axis=0)
        self.std_ = np.maximum(values.std(axis=0), 1e-8)       # évite la division par 0
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean_) / self.std_

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return values * self.std_ + self.mean_


class SeasonalProfile:
    """Profil saisonnier moyen par série pour une période ENTIÈRE ``P`` : la valeur
    moyenne du train à chaque phase ``t mod P``.  Transformation exactement inversible."""

    def __init__(self, period: int):
        self.period = int(period)

    def fit(self, values: np.ndarray, t0: int = 0) -> "SeasonalProfile":
        if len(values) < self.period:
            raise ValueError("Le segment d'apprentissage est plus court qu'une période.")
        phase = (np.arange(len(values)) + t0) % self.period
        self.profile_ = np.stack([values[phase == p].mean(axis=0) for p in range(self.period)])
        return self

    def at(self, index: np.ndarray) -> np.ndarray:
        """Profil aux indices absolus ``index`` (forme quelconque) -> ``index.shape + (N,)``."""
        return self.profile_[np.asarray(index) % self.period]

    def transform(self, values: np.ndarray, t0: int = 0) -> np.ndarray:
        return values - self.at(np.arange(len(values)) + t0)


# =============================================================================
# Fenêtrage
# =============================================================================
def sliding_windows(values: np.ndarray, history: int, horizon: int, stride: int = 1):
    """Fenêtres glissantes ``(entrée, cible)`` d'un tableau ``(L, D)``.

    Retourne ``x`` de forme ``(n, history, D)`` et ``y`` de forme ``(n, horizon, D)``.
    Ce sont des VUES sans copie (lecture seule) : la mémoire reste ``O(L)`` et non
    ``O(L * history)``.  Indexer un lot (``x[i]``) produit une vraie copie.
    """
    width = history + horizon
    if values.shape[0] < width:
        raise ValueError(f"Série trop courte ({values.shape[0]}) pour history+horizon={width}.")
    windows = sliding_window_view(values, width, axis=0)[::stride]     # (n, D, width)
    windows = windows.transpose(0, 2, 1)                                # (n, width, D)
    return windows[:, :history], windows[:, history:]


@dataclass
class WindowedSplit:
    """Fenêtres d'un des trois segments (train, val ou test).

    x, y        : historique ``(n, history, N)`` et cible ``(n, horizon, N)``
    x_mark, y_mark : variables calendaires de l'historique / du futur (ou ``None``)
    y_index     : indices temporels ABSOLUS des pas cibles ``(n, horizon)``
    """
    x: np.ndarray
    y: np.ndarray
    x_mark: Optional[np.ndarray]
    y_mark: Optional[np.ndarray]
    y_index: np.ndarray

    def __len__(self) -> int:
        return self.x.shape[0]

    @classmethod
    def build(cls, series: np.ndarray, marks: Optional[np.ndarray], history: int,
              horizon: int, stride: int, t0: int, dtype) -> "WindowedSplit":
        x, y = sliding_windows(series.astype(dtype, copy=False), history, horizon, stride)
        x_mark = y_mark = None
        if marks is not None:
            x_mark, y_mark = sliding_windows(marks.astype(dtype, copy=False), history, horizon, stride)
        index = np.arange(len(series), dtype=np.int64)[:, None] + t0
        _, y_index = sliding_windows(index, history, horizon, stride)
        return cls(x, y, x_mark, y_mark, y_index[:, :, 0])


@dataclass
class PreparedData:
    """Résultat de :func:`prepare_for_deep_learning`."""
    train: WindowedSplit
    val: WindowedSplit
    test: WindowedSplit
    scaler: Optional[StandardScaler]
    profile: Optional[SeasonalProfile]
    periods: List[float]
    history: int
    horizon: int
    n_series: int

    def inverse_transform_targets(self, y_scaled: np.ndarray, y_index: Optional[np.ndarray] = None) -> np.ndarray:
        """Remet des prédictions ``(n, horizon, N)`` à l'échelle d'origine.

        ``y_index`` (``split.y_index``) est requis si un profil saisonnier a été retiré."""
        y = np.asarray(y_scaled, dtype=float)
        if self.scaler is not None:
            y = self.scaler.inverse_transform(y)
        if self.profile is not None:
            if y_index is None:
                raise ValueError("y_index est requis pour restaurer le profil saisonnier.")
            y = y + self.profile.at(y_index)
        return y


# =============================================================================
# Fonction principale
# =============================================================================
def prepare_for_deep_learning(
    values: np.ndarray,
    period: PeriodArg = None,
    history: int = 96,
    horizon: int = 24,
    *,
    train_frac: float = 0.7,
    val_frac: float = 0.1,
    stride: int = 1,
    scale: bool = True,
    add_time_features: bool = True,
    remove_seasonal_profile: bool = False,
    dtype=np.float32,
) -> PreparedData:
    """Prépare une série multivariée ``(T, N)`` pour un modèle de prévision.

    Parameters
    ----------
    values : tableau ``(T, N)`` (T pas de temps, N séries).
    period : période(s) en pas de temps (voir docstring du module).
    history : nombre de pas passés donnés au modèle.
    horizon : nombre de pas futurs à prédire.
    train_frac, val_frac : proportions chronologiques (le reste = test).
    stride : pas entre deux fenêtres consécutives (1 = toutes les fenêtres).
    scale : normalisation par série (statistiques du train).
    add_time_features : ajoute sin/cos de chaque période (``x_mark`` / ``y_mark``).
    remove_seasonal_profile : retire le profil saisonnier moyen (1re période, entière).
    dtype : type des tableaux de sortie (float32 pour PyTorch).
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2:
        raise ValueError("`values` doit avoir la forme (T, N).")
    n_steps, n_series = values.shape
    if history < 1 or horizon < 1 or stride < 1:
        raise ValueError("history, horizon et stride doivent être >= 1.")
    if not (0 < train_frac and 0 <= val_frac and train_frac + val_frac < 1):
        raise ValueError("Proportions invalides : il faut train_frac + val_frac < 1.")

    t1 = int(n_steps * train_frac)                    # fin du train
    t2 = t1 + int(n_steps * val_frac)                 # fin de la validation
    if t1 < history + horizon or t2 - t1 < horizon or n_steps - t2 < horizon:
        raise ValueError("Segments trop courts pour cet history/horizon : réduire les "
                         "paramètres ou allonger la série.")

    periods = as_period_list(period)
    work = values.copy()

    # --- (2) profil saisonnier (appris sur le train seulement) -------------------
    profile = None
    if remove_seasonal_profile:
        if not periods or abs(periods[0] - round(periods[0])) > 1e-6:
            raise ValueError("remove_seasonal_profile exige une première période entière.")
        profile = SeasonalProfile(int(round(periods[0]))).fit(work[:t1])
        work = profile.transform(work)

    # --- (3) normalisation (apprise sur le train) ---------------------------------
    scaler = None
    if scale:
        scaler = StandardScaler().fit(work[:t1])
        work = scaler.transform(work)

    # --- (5) variables calendaires, calculées sur les indices ABSOLUS --------------
    marks = cyclical_time_features(n_steps, periods) if (add_time_features and periods) else None

    # --- (4) fenêtrage avec contexte d'historique ----------------------------------
    bounds = {"train": (0, t1), "val": (t1 - history, t2), "test": (t2 - history, n_steps)}
    splits = {}
    for name, (a, b) in bounds.items():
        splits[name] = WindowedSplit.build(work[a:b], None if marks is None else marks[a:b],
                                           history, horizon, stride, a, dtype)
    return PreparedData(splits["train"], splits["val"], splits["test"], scaler, profile,
                        periods, history, horizon, n_series)


# =============================================================================
# Baselines de référence (utiles pour vérifier qu'un modèle apprend quelque chose)
# =============================================================================
def last_value_forecast(x: np.ndarray, horizon: int) -> np.ndarray:
    """Répète la dernière valeur observée.  ``x`` : ``(n, history, N)``."""
    return np.repeat(x[:, -1:, :], horizon, axis=1)


def seasonal_naive_forecast(x: np.ndarray, horizon: int, period: float) -> np.ndarray:
    """Répète la dernière période observée (exige ``history >= period``)."""
    p = int(round(period))
    if x.shape[1] < p:
        raise ValueError("history doit être >= période pour la baseline saisonnière.")
    reps = -(-horizon // p)                                    # division entière par excès
    return np.tile(x[:, -p:, :], (1, reps, 1))[:, :horizon, :]


# =============================================================================
# Intégration PyTorch (optionnelle)
# =============================================================================
class WindowDataset(_TorchDataset):
    """``torch.utils.data.Dataset`` sur un :class:`WindowedSplit` ; chaque élément est un
    dictionnaire de tenseurs ``x, y`` (+ ``x_mark, y_mark`` s'ils existent)."""

    def __init__(self, split: WindowedSplit):
        self.split = split

    def __len__(self) -> int:
        return len(self.split)

    def __getitem__(self, i: int):
        import torch
        s = self.split
        item = {"x": torch.from_numpy(np.ascontiguousarray(s.x[i])),
                "y": torch.from_numpy(np.ascontiguousarray(s.y[i]))}
        if s.x_mark is not None:
            item["x_mark"] = torch.from_numpy(np.ascontiguousarray(s.x_mark[i]))
            item["y_mark"] = torch.from_numpy(np.ascontiguousarray(s.y_mark[i]))
        return item


def make_dataloaders(prepared: PreparedData, batch_size: int = 64, num_workers: int = 0):
    """Retourne ``(train_loader, val_loader, test_loader)`` ; le train est mélangé."""
    from torch.utils.data import DataLoader
    return (DataLoader(WindowDataset(prepared.train), batch_size, shuffle=True, num_workers=num_workers),
            DataLoader(WindowDataset(prepared.val), batch_size, shuffle=False, num_workers=num_workers),
            DataLoader(WindowDataset(prepared.test), batch_size, shuffle=False, num_workers=num_workers))
