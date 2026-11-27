"""
generators.py
=============

Générateurs de **20 jeux de données synthétiques de séries temporelles
multivariées**, conçus pour servir de benchmark à des modèles de deep learning.

Chaque générateur renvoie un objet :class:`TSDataset` contenant :

* ``data``            : tableau NumPy de forme ``(n_steps, n_series)`` ;
* ``periods``         : pour chaque série, le tuple de ses périodicités
                        (en nombre de pas de temps, la plus importante en premier) ;
* ``cluster_labels``  : étiquette de cluster de chaque série (ou ``None``) ;
* ``meta``            : informations de vérité terrain (régimes, retards, anomalies...).

Principes de conception
-----------------------
* **Longueur** : 10 000 pas de temps par défaut (paramètre ``n_steps``).
* **Périodicités** : communes à toutes les séries (jeux 01, 02, 07, 17), propres à
  chaque série (jeu 03), partagées au sein d'un cluster (jeux 04, 05, 06, ...),
  variables dans le temps (jeux 08, 15), ou absentes (jeux 09, 13).
* **Dépendance** : indépendance (01-03), clusters via bruit corrélé, facteurs latents,
  VAR par blocs, retards (lead-lag), oscillateurs couplés, cointégration, etc.
* **Reproductibilité** : tout est piloté par ``seed`` (``numpy.random.default_rng``).

Les 20 jeux
-----------
==  ========================  ==============================================================
 #  nom                       idée
==  ========================  ==============================================================
01  common_single_period      une seule période (24) commune, phases/amplitudes variées
02  common_multi_period       deux périodes communes (24 et 168), type "jour + semaine"
03  heterogeneous_periods     chaque série a sa(es) propre(s) période(s)
04  clustered_periods         périodes propres à chaque cluster + bruit corrélé par cluster
05  latent_factor_clusters    un facteur latent (cycle + AR) par cluster + facteur global
06  trend_plus_seasonal       tendances par morceaux par cluster + saisonnalité commune
07  amplitude_modulated       saisonnalité commune dont l'amplitude est modulée lentement
08  drifting_period           période qui dérive dans le temps (chirp), dérive par cluster
09  var_block_stable          VAR(1) à blocs (clusters), sans périodicité déterministe
10  var_with_seasonality      VAR(1) par blocs + saisonnalité propre à chaque cluster
11  lead_lag_clusters         dans un cluster, copies retardées d'un signal meneur
12  kuramoto_oscillators      oscillateurs de Kuramoto couplés (synchronisation par cluster)
13  lorenz96_chaos            système chaotique de Lorenz-96 (dépendance spatiale locale)
14  coupled_van_der_pol       oscillateurs de Van der Pol non linéaires couplés par cluster
15  regime_switching          la période change selon une chaîne de Markov (par cluster)
16  garch_sectors             rendements GARCH, volatilité intra-journalière, secteurs
17  heavy_tail_anomalies      saisonnalité + bruit à queues lourdes + pics / sauts de niveau
18  intermittent_counts       comptages de Poisson intermittents, intensité saisonnière
19  calendar_load_temperature consommation (jour/semaine/saison) pilotée par la température
20  cointegrated_clusters     tendances stochastiques communes par cluster (cointégration)
==  ========================  ==============================================================
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

TWO_PI = 2.0 * np.pi


# =============================================================================
# 1. Structure de données commune
# =============================================================================
@dataclass
class TSDataset:
    """Un jeu de données de séries temporelles multivariées avec sa vérité terrain."""

    name: str
    data: np.ndarray                                   # (n_steps, n_series)
    description: str
    periods: List[Tuple[float, ...]]                   # périodes de chaque série
    cluster_labels: Optional[np.ndarray] = None        # (n_series,) ou None
    meta: dict = field(default_factory=dict)

    # ---- propriétés pratiques -------------------------------------------------
    @property
    def n_steps(self) -> int:
        return self.data.shape[0]

    @property
    def n_series(self) -> int:
        return self.data.shape[1]

    @property
    def common_periods(self) -> Tuple[float, ...]:
        """Périodes présentes dans *toutes* les séries (tuple vide s'il n'y en a pas)."""
        sets = [set(p) for p in self.periods]
        return tuple(sorted(set.intersection(*sets))) if sets else ()

    @property
    def main_period(self) -> Optional[float]:
        """Période fondamentale partagée par au moins la moitié des séries, sinon ``None``.

        C'est la valeur à passer à ``prepare_for_deep_learning(..., period=...)``.
        """
        firsts = [float(p[0]) for p in self.periods if len(p) > 0]
        if not firsts:
            return None
        value, count = Counter(firsts).most_common(1)[0]
        return value if count >= 0.5 * self.n_series else None

    def summary(self) -> str:
        k = None if self.cluster_labels is None else len(np.unique(self.cluster_labels))
        return (f"{self.name:<26s} T={self.n_steps:<6d} N={self.n_series:<3d} "
                f"clusters={k if k else '-':<2} main_period={self.main_period}")


# =============================================================================
# 2. Briques élémentaires (réutilisées par tous les générateurs)
# =============================================================================
def _balanced_labels(n_series: int, n_clusters: int, rng: np.random.Generator) -> np.ndarray:
    """Étiquettes de clusters équilibrées, mélangées (les séries d'un même cluster
    ne sont donc pas contiguës : un modèle ne peut pas tricher avec l'ordre)."""
    return rng.permutation(np.arange(n_series) % n_clusters)


def _block_corr(labels: np.ndarray, rho_in: float, rho_out: float) -> np.ndarray:
    """Matrice de corrélation par blocs : ``rho_in`` dans un cluster, ``rho_out`` entre
    clusters (définie positive si ``rho_in >= rho_out >= 0``)."""
    same = labels[:, None] == labels[None, :]
    corr = np.where(same, rho_in, rho_out).astype(float)
    np.fill_diagonal(corr, 1.0)
    return corr


def _correlated_normal(n_steps: int, corr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Bruit gaussien i.i.d. dans le temps, de matrice de corrélation ``corr``."""
    chol = np.linalg.cholesky(corr)
    return rng.standard_normal((n_steps, corr.shape[0])) @ chol.T


def _ar1_unit(innov: np.ndarray, phi) -> np.ndarray:
    """Processus AR(1) à variance marginale ≈ 1 construit sur les innovations ``innov``
    (forme ``(T, N)``).  ``phi`` peut être un scalaire ou un vecteur de taille N."""
    phi = np.asarray(phi, dtype=float)
    out = np.empty(innov.shape, dtype=float)
    out[0] = innov[0]
    scale = np.sqrt(1.0 - phi ** 2)
    for t in range(1, innov.shape[0]):
        out[t] = phi * out[t - 1] + scale * innov[t]
    return out


def _cluster_phases(labels: np.ndarray, n_clusters: int, rng: np.random.Generator,
                    jitter: float = 0.3, n_components: int = 1) -> np.ndarray:
    """Phases de forme (n_series, n_components) : proches au sein d'un cluster (écart-type
    ``jitter`` radians), indépendantes d'un cluster à l'autre.  Des phases proches
    rendent les blocs de corrélation visibles."""
    base = rng.uniform(0, TWO_PI, (n_clusters, n_components))
    return base[labels] + rng.normal(0.0, jitter, (len(labels), n_components))


def _simulate_var(n_steps: int, A: np.ndarray, innov_corr: np.ndarray,
                  rng: np.random.Generator, burn_in: int = 500) -> np.ndarray:
    """Simule x_t = A x_{t-1} + e_t, avec e_t ~ N(0, innov_corr)."""
    n = A.shape[0]
    e = _correlated_normal(n_steps + burn_in, innov_corr, rng)
    x = np.zeros((n_steps + burn_in, n))
    for t in range(1, n_steps + burn_in):
        x[t] = A @ x[t - 1] + e[t]
    return x[burn_in:]


def _block_var_matrix(labels: np.ndarray, rng: np.random.Generator, spectral_radius: float,
                      intra_scale: float = 0.3, inter_scale: float = 0.03,
                      intra_density: float = 0.6) -> np.ndarray:
    """Matrice VAR(1) : couplage fort et dense dans un cluster, faible entre clusters,
    renormalisée pour avoir le rayon spectral voulu (< 1 => processus stationnaire)."""
    same = labels[:, None] == labels[None, :]
    intra = rng.normal(0.5 * intra_scale, intra_scale, same.shape)
    inter = rng.normal(0.0, inter_scale, same.shape)
    keep = np.where(same, rng.random(same.shape) < intra_density, True)
    A = np.where(same, intra, inter) * keep
    radius = np.max(np.abs(np.linalg.eigvals(A)))
    return A * (spectral_radius / radius)


def _rk4_step(f: Callable[[np.ndarray], np.ndarray], x: np.ndarray, dt: float) -> np.ndarray:
    """Un pas de Runge-Kutta d'ordre 4 pour dx/dt = f(x)."""
    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def dominant_period(x: np.ndarray) -> float:
    """Période dominante (en pas) d'une série 1D, estimée par périodogramme."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x))
    k = 1 + int(np.argmax(spectrum[1:]))
    return float(round(1.0 / freqs[k], 1))


# =============================================================================
# 3. Les 20 générateurs
# =============================================================================
# --- 01 -----------------------------------------------------------------------
def gen_common_single_period(n_steps=10_000, n_series=10, period=24, seed=0) -> TSDataset:
    """Toutes les séries partagent la même période ; seuls niveau, amplitude, phase et
    bruit AR(1) changent.  C'est le cas "facile" de référence."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps)[:, None]
    amp = rng.uniform(0.5, 2.0, n_series)
    phase = rng.uniform(0, TWO_PI, n_series)
    level = rng.normal(0, 1, n_series)
    noise = _ar1_unit(rng.standard_normal((n_steps, n_series)), 0.5)
    data = level + amp * np.sin(TWO_PI * t / period + phase) + 0.4 * noise
    return TSDataset("common_single_period", data,
                     "Période unique commune, séries indépendantes.",
                     [(float(period),)] * n_series, None, {})


# --- 02 -----------------------------------------------------------------------
def gen_common_multi_period(n_steps=10_000, n_series=12, periods=(24, 168), seed=1) -> TSDataset:
    """Deux périodes communes (ex. cycle journalier et hebdomadaire d'un pas horaire)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps)[:, None]
    data = rng.normal(0, 1, n_series) + 0.0 * t
    for i, p in enumerate(periods):
        amp = rng.uniform(0.5, 2.0, n_series) / (1 + i)
        phase = rng.uniform(0, TWO_PI, n_series)
        data = data + amp * np.sin(TWO_PI * t / p + phase)
    data = data + 0.4 * _ar1_unit(rng.standard_normal((n_steps, n_series)), 0.5)
    return TSDataset("common_multi_period", data,
                     "Deux périodes communes (24 et 168), séries indépendantes.",
                     [tuple(float(p) for p in periods)] * n_series, None, {})


# --- 03 -----------------------------------------------------------------------
def gen_heterogeneous_periods(n_steps=10_000, n_series=15, seed=2) -> TSDataset:
    """Chaque série a sa propre période (log-uniforme entre 8 et 400) ; la moitié a
    en plus une seconde période plus longue.  Aucune période commune."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps)[:, None]
    p1 = np.round(np.exp(rng.uniform(np.log(8), np.log(400), n_series)))
    has_two = rng.random(n_series) < 0.5
    p2 = np.round(p1 * rng.uniform(2.5, 6.0, n_series))
    data = (rng.uniform(0.7, 2.0, n_series) * np.sin(TWO_PI * t / p1 + rng.uniform(0, TWO_PI, n_series)))
    data = data + has_two * rng.uniform(0.3, 1.0, n_series) * np.sin(
        TWO_PI * t / p2 + rng.uniform(0, TWO_PI, n_series))
    data = data + 0.4 * _ar1_unit(rng.standard_normal((n_steps, n_series)), 0.5)
    periods = [(float(p1[i]), float(p2[i])) if has_two[i] else (float(p1[i]),) for i in range(n_series)]
    return TSDataset("heterogeneous_periods", data,
                     "Périodes différentes pour chaque série.", periods, None, {})


# --- 04 -----------------------------------------------------------------------
def gen_clustered_periods(n_steps=10_000, n_series=18, n_clusters=3, seed=3) -> TSDataset:
    """Chaque cluster a ses deux périodes (fondamentale p et p*4) ; au sein d'un cluster
    les phases sont proches et le bruit est corrélé (rho=0.6) : les clusters sont
    reconnaissables à la fois par leur spectre et par leur corrélation."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps)[:, None]
    labels = _balanced_labels(n_series, n_clusters, rng)
    bases = rng.choice([12, 24, 48, 96, 168], size=n_clusters, replace=False).astype(float)
    p1, p2 = bases[labels], 4.0 * bases[labels]
    ph = _cluster_phases(labels, n_clusters, rng, 0.3, 2)
    a1, a2 = rng.uniform(1.0, 2.0, n_series), rng.uniform(0.3, 0.8, n_series)
    signal = a1 * np.sin(TWO_PI * t / p1 + ph[:, 0]) + a2 * np.sin(TWO_PI * t / p2 + ph[:, 1])
    noise = _ar1_unit(_correlated_normal(n_steps, _block_corr(labels, 0.6, 0.0), rng), 0.5)
    return TSDataset("clustered_periods", signal + 0.5 * noise,
                     "Périodes propres à chaque cluster, bruit corrélé intra-cluster.",
                     [(float(p1[i]), float(p2[i])) for i in range(n_series)], labels,
                     {"cluster_periods": {int(k): [float(b), float(4 * b)] for k, b in enumerate(bases)}})


# --- 05 -----------------------------------------------------------------------
def gen_latent_factor_clusters(n_steps=10_000, n_series=24, n_clusters=4, seed=4) -> TSDataset:
    """Modèle à facteurs : chaque cluster possède un facteur latent (sinusoïde + AR(1)
    persistant), auquel s'ajoutent un facteur global faible et un bruit idiosyncratique.
    x_i(t) = l_i f_k(t) + 0.3 g(t) + 0.5 e_i(t)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps)[:, None]
    labels = _balanced_labels(n_series, n_clusters, rng)
    cl_periods = rng.choice([16, 24, 40, 72, 120], size=n_clusters, replace=False).astype(float)
    factors = (np.sin(TWO_PI * t / cl_periods + rng.uniform(0, TWO_PI, n_clusters))
               + _ar1_unit(rng.standard_normal((n_steps, n_clusters)), 0.97))
    global_factor = _ar1_unit(rng.standard_normal((n_steps, 1)), 0.995)
    loadings = rng.uniform(0.6, 1.4, n_series)
    idio = _ar1_unit(rng.standard_normal((n_steps, n_series)), 0.3)
    data = loadings * factors[:, labels] + 0.3 * global_factor + 0.5 * idio
    return TSDataset("latent_factor_clusters", data,
                     "Facteurs latents par cluster + facteur global.",
                     [(float(cl_periods[k]),) for k in labels], labels,
                     {"latent_factors": factors.astype(np.float32)})


# --- 06 -----------------------------------------------------------------------
def gen_trend_plus_seasonal(n_steps=10_000, n_series=12, n_clusters=3, period=24, seed=5) -> TSDataset:
    """Saisonnalité commune + tendance linéaire par morceaux propre à chaque cluster
    (4 points de rupture aléatoires) : non-stationnarité en moyenne."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps)
    labels = _balanced_labels(n_series, n_clusters, rng)
    trends = np.empty((n_steps, n_clusters))
    for k in range(n_clusters):
        breaks = np.sort(rng.integers(int(0.1 * n_steps), int(0.9 * n_steps), 4))
        slopes = rng.normal(0, 1, 5)
        slope_t = slopes[np.searchsorted(breaks, t, side="right")]
        trend = np.cumsum(slope_t)
        trends[:, k] = 2.0 * (trend - trend.mean()) / trend.std()
    coef = rng.uniform(0.7, 1.3, n_series)
    amp = rng.uniform(0.5, 1.5, n_series)
    phase = rng.uniform(0, TWO_PI, n_series)
    noise = _ar1_unit(rng.standard_normal((n_steps, n_series)), 0.5)
    data = coef * trends[:, labels] + amp * np.sin(TWO_PI * t[:, None] / period + phase) + 0.4 * noise
    return TSDataset("trend_plus_seasonal", data,
                     "Saisonnalité commune + tendances par morceaux par cluster.",
                     [(float(period),)] * n_series, labels, {})


# --- 07 -----------------------------------------------------------------------
def gen_amplitude_modulated(n_steps=10_000, n_series=10, n_clusters=2, period=24, seed=6) -> TSDataset:
    """Période commune, mais amplitude(t) = 1 + 0.7 sin(2π t / P_mod) avec P_mod propre
    à chaque cluster (modulation lente => bandes latérales dans le spectre)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps)[:, None]
    labels = _balanced_labels(n_series, n_clusters, rng)
    p_mod = rng.choice([480, 1200, 3000], size=n_clusters, replace=False).astype(float)
    psi = _cluster_phases(labels, n_clusters, rng, 0.2)[:, 0]
    envelope = 1.0 + 0.7 * np.sin(TWO_PI * t / p_mod[labels] + psi)
    carrier = np.sin(TWO_PI * t / period + _cluster_phases(labels, n_clusters, rng, 0.3)[:, 0])
    data = rng.uniform(1.0, 2.0, n_series) * envelope * carrier
    data = data + 0.3 * _ar1_unit(rng.standard_normal((n_steps, n_series)), 0.5)
    return TSDataset("amplitude_modulated", data,
                     "Saisonnalité commune, amplitude modulée par cluster.",
                     [(float(period),)] * n_series, labels,
                     {"modulation_periods": [float(p_mod[k]) for k in labels]})


# --- 08 -----------------------------------------------------------------------
def gen_drifting_period(n_steps=10_000, n_series=10, n_clusters=2, seed=7) -> TSDataset:
    """Période instantanée P(t) = P0 (1 + 0.35 sin(2π t / T_drift)) : la période dérive
    de façon synchrone dans un cluster.  Teste la robustesse à une saisonnalité non fixe."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps)[:, None]
    labels = _balanced_labels(n_series, n_clusters, rng)
    p0 = rng.choice([24, 40, 60], size=n_clusters, replace=False).astype(float)
    drift_phase = rng.uniform(0, TWO_PI, n_clusters)
    drift = 1.0 + 0.35 * np.sin(TWO_PI * t / (n_steps / 3.0) + drift_phase)       # (T, K)
    inst_period = p0 * drift
    phase_k = np.cumsum(TWO_PI / inst_period, axis=0)                              # (T, K)
    offset = rng.normal(0, 0.3, n_series)
    amp = rng.uniform(1.0, 2.0, n_series)
    data = amp * np.sin(phase_k[:, labels] + offset)
    data = data + 0.3 * _ar1_unit(rng.standard_normal((n_steps, n_series)), 0.5)
    return TSDataset("drifting_period", data,
                     "Période qui dérive lentement (±35 %), synchrone par cluster.",
                     [(float(p0[k]),) for k in labels], labels,
                     {"instantaneous_period": inst_period.astype(np.float32)})


# --- 09 -----------------------------------------------------------------------
def gen_var_block_stable(n_steps=10_000, n_series=20, n_clusters=4, seed=8) -> TSDataset:
    """VAR(1) à blocs : dépendance dynamique forte intra-cluster, faible inter-clusters,
    innovations corrélées par bloc.  Pas de périodicité déterministe."""
    rng = np.random.default_rng(seed)
    labels = _balanced_labels(n_series, n_clusters, rng)
    A = _block_var_matrix(labels, rng, spectral_radius=0.9)
    data = _simulate_var(n_steps, A, _block_corr(labels, 0.5, 0.05), rng)
    return TSDataset("var_block_stable", data, "VAR(1) par blocs, sans saisonnalité.",
                     [()] * n_series, labels, {"var_matrix": A.astype(np.float32)})


# --- 10 -----------------------------------------------------------------------
def gen_var_with_seasonality(n_steps=10_000, n_series=16, n_clusters=2, seed=9) -> TSDataset:
    """VAR(1) par blocs (rayon spectral 0.8) + saisonnalité déterministe propre à chaque
    cluster : mélange de dynamique stochastique et de périodicité."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps)[:, None]
    labels = _balanced_labels(n_series, n_clusters, rng)
    A = _block_var_matrix(labels, rng, spectral_radius=0.8)
    stoch = _simulate_var(n_steps, A, _block_corr(labels, 0.4, 0.0), rng)
    cl_periods = rng.choice([24, 60, 100], size=n_clusters, replace=False).astype(float)
    seas = 1.5 * np.sin(TWO_PI * t / cl_periods[labels] + _cluster_phases(labels, n_clusters, rng, 0.3)[:, 0])
    return TSDataset("var_with_seasonality", stoch + seas,
                     "VAR par blocs + saisonnalité par cluster.",
                     [(float(cl_periods[k]),) for k in labels], labels,
                     {"var_matrix": A.astype(np.float32)})


# --- 11 -----------------------------------------------------------------------
def gen_lead_lag_clusters(n_steps=10_000, n_series=18, n_clusters=3, max_lag=12, seed=10) -> TSDataset:
    """Chaque cluster a un signal "meneur" (sinusoïde + AR(1)) ; chaque série en est une
    copie retardée de ``lag_i`` pas (0..max_lag) plus un bruit.  La dépendance est
    donc ASYMÉTRIQUE et décalée dans le temps (utile pour tester l'attention)."""
    rng = np.random.default_rng(seed)
    labels = _balanced_labels(n_series, n_clusters, rng)
    tt = np.arange(n_steps + max_lag)[:, None]
    cl_periods = rng.choice([20, 36, 64, 120], size=n_clusters, replace=False).astype(float)
    leaders = (np.sin(TWO_PI * tt / cl_periods + rng.uniform(0, TWO_PI, n_clusters))
               + 0.8 * _ar1_unit(rng.standard_normal((n_steps + max_lag, n_clusters)), 0.9))
    lags = rng.integers(0, max_lag + 1, n_series)
    idx = np.arange(n_steps)[:, None] + max_lag - lags[None, :]                    # (T, N)
    amp = rng.uniform(0.8, 1.5, n_series)
    data = amp * leaders[idx, labels[None, :]]
    data = data + 0.3 * _ar1_unit(rng.standard_normal((n_steps, n_series)), 0.3)
    return TSDataset("lead_lag_clusters", data,
                     "Copies retardées d'un meneur par cluster.",
                     [(float(cl_periods[k]),) for k in labels], labels,
                     {"lags": lags.tolist()})


# --- 12 -----------------------------------------------------------------------
def gen_kuramoto_oscillators(n_steps=10_000, n_series=20, n_clusters=4, seed=11) -> TSDataset:
    """Oscillateurs de Kuramoto : dθ_i = ω_i + Σ_j K_ij sin(θ_j - θ_i) + bruit de phase.
    Couplage fort intra-cluster (synchronisation) et très faible inter-clusters.
    Observation : x_i = sin(θ_i) + bruit.  Période ≈ 2π/ω du cluster."""
    rng = np.random.default_rng(seed)
    labels = _balanced_labels(n_series, n_clusters, rng)
    cl_periods = rng.choice([20, 35, 60, 110, 180], size=n_clusters, replace=False).astype(float)
    omega = TWO_PI / cl_periods[labels] * (1 + 0.03 * rng.standard_normal(n_series))
    same = labels[:, None] == labels[None, :]
    K = np.where(same, 0.08, 0.002)
    np.fill_diagonal(K, 0.0)
    burn = 500
    theta = rng.uniform(0, TWO_PI, n_series)
    out = np.empty((n_steps, n_series))
    for t in range(n_steps + burn):
        s, c = np.sin(theta), np.cos(theta)
        # Σ_j K_ij sin(θ_j-θ_i) = cos θ_i (K sinθ)_i - sin θ_i (K cosθ)_i
        theta = theta + omega + c * (K @ s) - s * (K @ c) + 0.02 * rng.standard_normal(n_series)
        if t >= burn:
            out[t - burn] = np.sin(theta)
    data = out + 0.1 * rng.standard_normal(out.shape)
    return TSDataset("kuramoto_oscillators", data,
                     "Oscillateurs de Kuramoto synchronisés par cluster.",
                     [(float(cl_periods[k]),) for k in labels], labels, {})


# --- 13 -----------------------------------------------------------------------
def gen_lorenz96_chaos(n_steps=10_000, n_series=20, forcing=8.0, dt=0.05, seed=12) -> TSDataset:
    """Lorenz-96 : dx_i/dt = (x_{i+1} - x_{i-2}) x_{i-1} - x_i + F (voisinage circulaire).
    Régime chaotique (F=8), apériodique, dépendance locale entre variables voisines."""
    rng = np.random.default_rng(seed)

    def f(x):
        return (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + forcing

    x = forcing + 0.01 * rng.standard_normal(n_series)
    for _ in range(2000):                      # transitoire
        x = _rk4_step(f, x, dt)
    out = np.empty((n_steps, n_series))
    for t in range(n_steps):
        x = _rk4_step(f, x, dt)
        out[t] = x
    data = out + 0.05 * rng.standard_normal(out.shape)
    return TSDataset("lorenz96_chaos", data, "Système chaotique de Lorenz-96.",
                     [()] * n_series, None, {"forcing": forcing, "dt": dt})


# --- 14 -----------------------------------------------------------------------
def gen_coupled_van_der_pol(n_steps=10_000, n_series=12, n_clusters=3, dt=0.1, seed=13) -> TSDataset:
    """Oscillateurs de Van der Pol : x'' = μ(1-x²)x' - ω²x + g(Σ_j W_ij x_j - x_i).
    Oscillations non sinusoïdales (relaxation), μ et ω propres à chaque cluster,
    couplage diffusif intra-cluster.  Périodes estimées par FFT."""
    rng = np.random.default_rng(seed)
    labels = _balanced_labels(n_series, n_clusters, rng)
    mu = rng.uniform(0.5, 3.0, n_clusters)[labels]
    omega = rng.choice([1.0, 0.6, 0.35], size=n_clusters, replace=False)[labels] \
        * (1 + 0.02 * rng.standard_normal(n_series))
    same = (labels[:, None] == labels[None, :]).astype(float)
    np.fill_diagonal(same, 0.0)
    W = same / same.sum(axis=1, keepdims=True)
    g = 0.3

    def f(state):
        x, v = state
        return np.stack([v, mu * (1 - x ** 2) * v - omega ** 2 * x + g * (W @ x - x)])

    state = np.stack([rng.uniform(-2, 2, n_series), np.zeros(n_series)])
    out = np.empty((n_steps, n_series))
    for t in range(n_steps + 1000):
        state = _rk4_step(f, state, dt)
        state[1] += 0.05 * np.sqrt(dt) * rng.standard_normal(n_series)      # bruit dynamique
        if t >= 1000:
            out[t - 1000] = state[0]
    periods = [(dominant_period(out[:, i]),) for i in range(n_series)]
    return TSDataset("coupled_van_der_pol", out, "Oscillateurs de Van der Pol couplés par cluster.",
                     periods, labels, {})


# --- 15 -----------------------------------------------------------------------
def gen_regime_switching(n_steps=10_000, n_series=12, n_clusters=2, seed=14) -> TSDataset:
    """Chaque cluster suit une chaîne de Markov à 3 régimes (durée moyenne ≈ 200 pas) ;
    chaque régime impose une période (16, 30 ou 64) et une amplitude.  La phase est
    accumulée pour que le signal reste continu au changement de régime."""
    rng = np.random.default_rng(seed)
    labels = _balanced_labels(n_series, n_clusters, rng)
    reg_periods = np.array([16.0, 30.0, 64.0])
    reg_amp = np.array([1.5, 1.0, 0.7])
    stay = 0.995
    regimes = np.empty((n_steps, n_clusters), dtype=int)
    for k in range(n_clusters):
        u, v = rng.random(n_steps), rng.random(n_steps)
        cur = int(rng.integers(3))
        for t in range(n_steps):
            if u[t] > stay:
                others = [r for r in range(3) if r != cur]
                cur = others[int(v[t] * 2)]
            regimes[t, k] = cur
    r_series = regimes[:, labels]                                                    # (T, N)
    theta = np.cumsum(TWO_PI / reg_periods[r_series], axis=0) + rng.normal(0, 0.3, n_series)
    data = rng.uniform(0.8, 1.2, n_series) * reg_amp[r_series] * np.sin(theta)
    data = data + 0.3 * _ar1_unit(rng.standard_normal((n_steps, n_series)), 0.5)
    return TSDataset("regime_switching", data, "Période commutant entre 3 régimes (Markov).",
                     [tuple(float(p) for p in reg_periods)] * n_series, labels,
                     {"regimes": regimes.astype(np.int8), "regime_periods": reg_periods.tolist()})


# --- 16 -----------------------------------------------------------------------
def gen_garch_sectors(n_steps=10_000, n_series=16, n_clusters=4, bars_per_day=78, seed=15) -> TSDataset:
    """Rendements financiers synthétiques : GARCH(1,1) (α=0.08, β=0.90) + profil de
    volatilité intra-journalière en U (période ``bars_per_day``, ex. barres de 5 min)
    + chocs corrélés par "secteur" (ρ=0.6) et entre secteurs (ρ=0.3).
    ATTENTION : la périodicité est dans la VOLATILITÉ (|r|), pas dans la moyenne."""
    rng = np.random.default_rng(seed)
    labels = _balanced_labels(n_series, n_clusters, rng)
    z = _correlated_normal(n_steps, _block_corr(labels, 0.6, 0.3), rng)
    alpha, beta = 0.08, 0.90
    omega = 1.0 - alpha - beta                       # variance inconditionnelle = 1
    h = np.ones(n_series)
    eps = np.empty((n_steps, n_series))
    for t in range(n_steps):
        eps[t] = np.sqrt(h) * z[t]
        h = omega + alpha * eps[t] ** 2 + beta * h
    u = (np.arange(n_steps) % bars_per_day) / bars_per_day
    seasonal_vol = 1.0 + 1.2 * (2.0 * np.abs(u - 0.5)) ** 2                          # fort à l'ouverture/clôture
    data = 0.01 * rng.uniform(0.5, 1.5, n_series) * seasonal_vol[:, None] * eps
    return TSDataset("garch_sectors", data, "Rendements GARCH, volatilité saisonnière, secteurs.",
                     [(float(bars_per_day),)] * n_series, labels, {"periodicity_in": "volatility"})


# --- 17 -----------------------------------------------------------------------
def gen_heavy_tail_anomalies(n_steps=10_000, n_series=10, periods=(24, 168), seed=16) -> TSDataset:
    """Saisonnalité (24 et 168) + bruit AR(1) de Student (ddl=3) + pics isolés
    (p=0.2 %) + 2 sauts de niveau temporaires par série.  ``meta['anomaly_mask']``
    donne la vérité terrain pour tester la robustesse / la détection d'anomalies."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps)[:, None]
    data = np.zeros((n_steps, n_series))
    for i, p in enumerate(periods):
        data += rng.uniform(0.8, 2.0, n_series) / (1 + i) * np.sin(TWO_PI * t / p + rng.uniform(0, TWO_PI, n_series))
    df = 3.0
    innov = rng.standard_t(df, (n_steps, n_series)) / np.sqrt(df / (df - 2))
    data = data + 0.5 * _ar1_unit(innov, 0.5)
    mask = np.zeros((n_steps, n_series), dtype=bool)
    spikes = rng.random((n_steps, n_series)) < 0.002
    data[spikes] += rng.choice([-1, 1], spikes.sum()) * rng.uniform(5, 10, spikes.sum())
    mask |= spikes
    for i in range(n_series):                                                        # sauts de niveau
        for _ in range(2):
            start, length = int(rng.integers(0, n_steps - 300)), int(rng.integers(50, 300))
            data[start:start + length, i] += rng.choice([-1, 1]) * rng.uniform(2, 4)
            mask[start:start + length, i] = True
    return TSDataset("heavy_tail_anomalies", data, "Saisonnalité + queues lourdes + anomalies.",
                     [tuple(float(p) for p in periods)] * n_series, None, {"anomaly_mask": mask})


# --- 18 -----------------------------------------------------------------------
def gen_intermittent_counts(n_steps=10_000, n_series=15, n_clusters=3, seed=17) -> TSDataset:
    """Comptages de Poisson (demande intermittente, beaucoup de zéros) : intensité
    λ_i(t) = base_i · exp(a sin(2πt/24+φ) + b sin(2πt/168+ψ)) · g_k(t), où g_k est un
    facteur multiplicatif lent partagé par le cluster (surdispersion + dépendance)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps)[:, None]
    labels = _balanced_labels(n_series, n_clusters, rng)
    a = rng.uniform(0.5, 1.2, n_clusters)
    b = rng.uniform(0.3, 0.8, n_clusters)
    phi, psi = rng.uniform(0, TWO_PI, (2, n_clusters))
    seasonal = np.exp(a * np.sin(TWO_PI * t / 24 + phi) + b * np.sin(TWO_PI * t / 168 + psi))   # (T, K)
    g = np.exp(0.4 * _ar1_unit(rng.standard_normal((n_steps, n_clusters)), 0.98) - 0.08)
    base = np.exp(rng.uniform(np.log(0.05), np.log(2.0), n_series))
    lam = base * (seasonal * g)[:, labels]
    return TSDataset("intermittent_counts", rng.poisson(lam).astype(float),
                     "Comptages de Poisson intermittents, facteur de cluster.",
                     [(24.0, 168.0)] * n_series, labels, {"intensity": lam.astype(np.float32)})


# --- 19 -----------------------------------------------------------------------
def gen_calendar_load_temperature(n_steps=10_000, n_series=20, n_clusters=4, seed=18) -> TSDataset:
    """Consommation électrique synthétique (pas horaire) de 4 types de clients
    (résidentiel, bureaux, industriel, commerce) :
    profil journalier (24) x effet week-end (168) + sensibilité chauffage/climatisation
    à une température commune dont la composante saisonnière a une période de 2160 pas.
    La température (exogène) est fournie dans ``meta['temperature']``."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps)
    hour, dow = t % 24, (t // 24) % 7
    labels = _balanced_labels(n_series, n_clusters, rng)

    temp = (14 + 10 * np.sin(TWO_PI * t / 2160 - np.pi / 2) + 3 * np.sin(TWO_PI * (hour - 9) / 24)
            + 1.5 * _ar1_unit(rng.standard_normal((n_steps, 1)), 0.98)[:, 0])
    heat, cool = np.maximum(0.0, 15 - temp) / 10, np.maximum(0.0, temp - 22) / 10

    def bump(h, mu, sigma):                                  # gaussienne circulaire sur 24 h
        d = np.minimum(np.abs(h - mu), 24 - np.abs(h - mu))
        return np.exp(-0.5 * (d / sigma) ** 2)

    profiles = [  # (profil horaire, facteur week-end, sensibilité chaud, sensibilité froid)
        (0.30 + 0.5 * bump(hour, 8, 1.8) + 1.0 * bump(hour, 19, 2.5), 1.15, 0.8, 0.3),   # résidentiel
        (0.15 + 1.0 * bump(hour, 13, 3.2), 0.35, 0.4, 0.6),                              # bureaux
        (0.80 + 0.1 * bump(hour, 12, 6.0), 0.70, 0.1, 0.05),                             # industriel
        (0.15 + 0.9 * bump(hour, 16, 3.5), 1.20, 0.3, 0.5),                              # commerce
    ]
    base = rng.uniform(0.5, 3.0, n_series)
    data = np.empty((n_steps, n_series))
    noise = _ar1_unit(rng.standard_normal((n_steps, n_series)), 0.7)
    for i in range(n_series):
        prof, weekend, b_heat, b_cool = profiles[labels[i] % len(profiles)]
        weekly = np.where(dow >= 5, weekend, 1.0)
        jit = 1 + 0.2 * rng.standard_normal()
        data[:, i] = base[i] * (prof * weekly + jit * (b_heat * heat + b_cool * cool)) \
            + 0.05 * base[i] * noise[:, i]
    return TSDataset("calendar_load_temperature", data, "Consommation jour/semaine/saison pilotée par la température.",
                     [(24.0, 168.0, 2160.0)] * n_series, labels,
                     {"temperature": temp.astype(np.float32),
                      "cluster_types": ["residentiel", "bureaux", "industriel", "commerce"][:n_clusters]})


# --- 20 -----------------------------------------------------------------------
def gen_cointegrated_clusters(n_steps=10_000, n_series=18, n_clusters=3, period=48, seed=19) -> TSDataset:
    """Chaque cluster partage une tendance stochastique (marche aléatoire) : les séries
    d'un cluster sont cointégrées (non stationnaires mais leurs combinaisons linéaires
    le sont), plus une petite saisonnalité commune.  Clusters indépendants entre eux."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps)[:, None]
    labels = _balanced_labels(n_series, n_clusters, rng)
    walks = np.cumsum(0.1 * rng.standard_normal((n_steps, n_clusters)), axis=0)
    beta = rng.uniform(0.7, 1.3, n_series)
    noise = _ar1_unit(rng.standard_normal((n_steps, n_series)), 0.8)
    seas = 0.5 * np.sin(TWO_PI * t / period + rng.uniform(0, TWO_PI, n_series))
    data = beta * walks[:, labels] + 0.5 * noise + seas
    return TSDataset("cointegrated_clusters", data, "Tendances stochastiques communes par cluster.",
                     [(float(period),)] * n_series, labels, {"stochastic_trends": walks.astype(np.float32)})


# =============================================================================
# 4. Registre et génération globale
# =============================================================================
GENERATORS: "OrderedDict[str, Callable[..., TSDataset]]" = OrderedDict([
    ("common_single_period", gen_common_single_period),
    ("common_multi_period", gen_common_multi_period),
    ("heterogeneous_periods", gen_heterogeneous_periods),
    ("clustered_periods", gen_clustered_periods),
    ("latent_factor_clusters", gen_latent_factor_clusters),
    ("trend_plus_seasonal", gen_trend_plus_seasonal),
    ("amplitude_modulated", gen_amplitude_modulated),
    ("drifting_period", gen_drifting_period),
    ("var_block_stable", gen_var_block_stable),
    ("var_with_seasonality", gen_var_with_seasonality),
    ("lead_lag_clusters", gen_lead_lag_clusters),
    ("kuramoto_oscillators", gen_kuramoto_oscillators),
    ("lorenz96_chaos", gen_lorenz96_chaos),
    ("coupled_van_der_pol", gen_coupled_van_der_pol),
    ("regime_switching", gen_regime_switching),
    ("garch_sectors", gen_garch_sectors),
    ("heavy_tail_anomalies", gen_heavy_tail_anomalies),
    ("intermittent_counts", gen_intermittent_counts),
    ("calendar_load_temperature", gen_calendar_load_temperature),
    ("cointegrated_clusters", gen_cointegrated_clusters),
])


def generate_all(n_steps: int = 10_000, seed: int = 0, names: Optional[Sequence[str]] = None,
                 n_series: Optional[int] = None) -> Dict[str, TSDataset]:
    """Génère tout (ou une partie) du benchmark.

    Parameters
    ----------
    n_steps : longueur de chaque série.
    seed    : graine globale ; le jeu numéro k utilise ``seed + k`` (jeux indépendants).
    names   : sous-ensemble de noms de ``GENERATORS`` (par défaut : les 20).
    n_series: si fourni, impose le nombre de séries à tous les jeux (sinon valeurs par défaut).
    """
    out: Dict[str, TSDataset] = {}
    for k, (name, fn) in enumerate(GENERATORS.items()):
        if names is not None and name not in names:
            continue
        kwargs = dict(n_steps=n_steps, seed=seed + k)
        if n_series is not None:
            kwargs["n_series"] = n_series
        out[name] = fn(**kwargs)
    return out


if __name__ == "__main__":
    for ds in generate_all().values():
        print(ds.summary())
