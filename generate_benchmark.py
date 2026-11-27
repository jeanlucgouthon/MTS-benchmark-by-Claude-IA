"""
generate_benchmark.py
=====================

Génère les 20 jeux, les sauvegarde sur disque et (option) produit deux figures de contrôle.

Usage
-----
    python generate_benchmark.py --out-dir benchmark_data --n-steps 10000 --seed 0 --plot
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from generators import GENERATORS, generate_all
from io_utils import save_dataset


def plot_overview(datasets, out_dir: Path, window: int = 500) -> None:
    """Figure 1 : 3 séries sur ``window`` pas par jeu.  Figure 2 : matrices de corrélation
    triées par cluster (quand les clusters existent)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(datasets)
    fig, axes = plt.subplots(5, 4, figsize=(20, 14))
    for ax, name in zip(axes.ravel(), names):
        ds = datasets[name]
        for i in range(min(3, ds.n_series)):
            ax.plot(ds.data[:window, i], lw=0.8)
        ax.set_title(name, fontsize=10)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "overview_series.png", dpi=90)
    plt.close(fig)

    fig, axes = plt.subplots(5, 4, figsize=(16, 14))
    for ax, name in zip(axes.ravel(), names):
        ds = datasets[name]
        order = np.argsort(ds.cluster_labels, kind="stable") if ds.cluster_labels is not None \
            else np.arange(ds.n_series)
        corr = np.corrcoef(ds.data[:, order].T)
        ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_title(name + ("" if ds.cluster_labels is not None else " (sans clusters)"), fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_dir / "overview_correlation.png", dpi=90)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default="benchmark_data")
    parser.add_argument("--n-steps", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plot", action="store_true", help="produit des figures de contrôle")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = generate_all(n_steps=args.n_steps, seed=args.seed)

    manifest = []
    for k, name in enumerate(GENERATORS, start=1):
        ds = datasets[name]
        save_dataset(ds, out_dir)
        manifest.append({"index": k, "name": name, "n_steps": ds.n_steps, "n_series": ds.n_series,
                         "main_period": ds.main_period,
                         "n_clusters": None if ds.cluster_labels is None else int(len(np.unique(ds.cluster_labels)))})
        print(f"[{k:02d}/20] {ds.summary()}")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if args.plot:
        plot_overview(datasets, out_dir)
        print(f"Figures écrites dans {out_dir}/")


if __name__ == "__main__":
    main()
