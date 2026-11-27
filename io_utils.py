"""
io_utils.py
===========

Sauvegarde / chargement des jeux de données du benchmark.

Pour chaque jeu on écrit deux fichiers :
* ``<nom>.npz``  : ``data`` (float32), ``cluster_labels`` et les tableaux de la
                   vérité terrain (``meta_<clé>``) ;
* ``<nom>.json`` : description, périodes de chaque série et méta-données scalaires.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np

from generators import TSDataset


def _jsonable(obj):
    """Convertit récursivement les types NumPy en types Python pour json."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def save_dataset(ds: TSDataset, out_dir: str, prefix: str = "") -> Path:
    """Écrit ``<prefix><nom>.npz`` et ``<prefix><nom>.json`` dans ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    arrays = {"data": ds.data.astype(np.float32)}
    if ds.cluster_labels is not None:
        arrays["cluster_labels"] = ds.cluster_labels.astype(np.int16)
    scalar_meta = {}
    for key, value in ds.meta.items():
        if isinstance(value, np.ndarray):
            arrays[f"meta_{key}"] = value
        else:
            scalar_meta[key] = value
    stem = out / f"{prefix}{ds.name}"
    np.savez_compressed(stem.with_suffix(".npz"), **arrays)
    info = {"name": ds.name, "description": ds.description, "n_steps": ds.n_steps,
            "n_series": ds.n_series, "periods": ds.periods, "main_period": ds.main_period,
            "meta": scalar_meta}
    stem.with_suffix(".json").write_text(json.dumps(_jsonable(info), indent=2, ensure_ascii=False))
    return stem


def load_dataset(stem: str) -> TSDataset:
    """Recharge un jeu sauvegardé ; ``stem`` = chemin sans extension."""
    stem = Path(stem)
    info = json.loads(stem.with_suffix(".json").read_text())
    with np.load(stem.with_suffix(".npz")) as npz:
        data = npz["data"].astype(np.float64)
        labels = npz["cluster_labels"] if "cluster_labels" in npz.files else None
        meta = dict(info["meta"])
        meta.update({k[5:]: npz[k] for k in npz.files if k.startswith("meta_")})
    periods = [tuple(p) for p in info["periods"]]
    return TSDataset(info["name"], data, info["description"], periods, labels, meta)


def load_benchmark(directory: str) -> Dict[str, TSDataset]:
    """Charge tous les jeux d'un dossier produit par ``generate_benchmark.py``."""
    result = {}
    for js in sorted(Path(directory).glob("*.json")):
        if js.name == "manifest.json":
            continue
        ds = load_dataset(js.with_suffix(""))
        result[ds.name] = ds
    return result
