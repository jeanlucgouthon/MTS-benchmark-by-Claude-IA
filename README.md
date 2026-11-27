# Benchmark synthétique de séries temporelles multivariées (20 jeux)

## Installation
Dépendances : `numpy` (obligatoire), `matplotlib` (figures), `torch` (optionnel, DataLoaders).

## Utilisation rapide
```bash
python generate_benchmark.py --out-dir benchmark_data --n-steps 10000 --seed 0 --plot
python demo.py
```
```python
from generators import generate_all
from preprocessing import prepare_for_deep_learning

ds = generate_all()["clustered_periods"]            # TSDataset
prep = prepare_for_deep_learning(ds.data, period=[12, 48], history=96, horizon=24)
prep.train.x.shape, prep.train.y.shape               # (n, 96, N), (n, 24, N)
# PyTorch : train_loader, val_loader, test_loader = make_dataloaders(prep, batch_size=64)
```

## Fichiers
| fichier | rôle |
|---|---|
| `generators.py` | les 20 générateurs + classe `TSDataset` (données, périodes, clusters, méta) |
| `preprocessing.py` | découpage chrono, normalisation, fenêtrage, features de période, baselines, DataLoader |
| `io_utils.py` | sauvegarde / chargement (`.npz` + `.json`) |
| `generate_benchmark.py` | génération complète + figures de contrôle |
| `demo.py` | prétraitement des 20 jeux + baselines (dernière valeur vs saisonnière naïve) |

## Les 20 jeux
| # | nom | périodes | dépendance entre séries |
|---|---|---|---|
| 01 | common_single_period | 1 commune (24) | aucune |
| 02 | common_multi_period | 2 communes (24, 168) | aucune |
| 03 | heterogeneous_periods | propres à chaque série | aucune |
| 04 | clustered_periods | propres à chaque cluster | clusters (bruit corrélé) |
| 05 | latent_factor_clusters | par cluster (facteur latent) | clusters + facteur global |
| 06 | trend_plus_seasonal | commune (24) | tendances par cluster |
| 07 | amplitude_modulated | commune (24), amplitude modulée | clusters |
| 08 | drifting_period | dérive dans le temps | clusters (dérive synchrone) |
| 09 | var_block_stable | aucune | VAR(1) par blocs |
| 10 | var_with_seasonality | par cluster | VAR par blocs |
| 11 | lead_lag_clusters | par cluster | retards 0-12 pas, asymétrique |
| 12 | kuramoto_oscillators | par cluster | synchronisation |
| 13 | lorenz96_chaos | aucune (chaos) | voisinage circulaire |
| 14 | coupled_van_der_pol | par cluster (non sinusoïdal) | couplage diffusif |
| 15 | regime_switching | 3 régimes (16/30/64) | régime partagé par cluster |
| 16 | garch_sectors | dans la volatilité (78) | secteurs |
| 17 | heavy_tail_anomalies | communes (24, 168) | aucune ; anomalies étiquetées |
| 18 | intermittent_counts | communes (24, 168) | facteur par cluster |
| 19 | calendar_load_temperature | 24, 168, 2160 | température commune, 4 types de clients |
| 20 | cointegrated_clusters | commune (48) | cointégration par cluster |

La vérité terrain (clusters, périodes, régimes, retards, anomalies, facteurs latents) est
disponible dans `ds.cluster_labels`, `ds.periods` et `ds.meta`.
