"""Dataset sintético de "prédios" (retângulos girados sobre fundo com textura).

Serve só para testar o pipeline inteiro em minutos, sem baixar nada:
treino, avaliação, exportação e interface. Não diz nada sobre a qualidade
de um modelo em imagens reais.

    python -m mapper42.data.synthetic --name synthetic --n-train 200 --n-val 50
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np

from ..settings import load_settings
from .dataset import DatasetWriter


def _background(rng: np.random.Generator, size: int) -> np.ndarray:
    base = rng.integers(70, 130, 3)
    noise = rng.normal(0, 18, (size // 8, size // 8, 3))
    noise = cv2.resize(noise, (size, size), interpolation=cv2.INTER_CUBIC)
    img = np.clip(base + noise + rng.normal(0, 6, (size, size, 3)), 0, 255).astype(np.uint8)
    # algumas "ruas"
    for _ in range(rng.integers(1, 3)):
        y = int(rng.integers(0, size))
        cv2.line(img, (0, y), (size, int(y + rng.integers(-40, 40))), (150, 150, 150), int(rng.integers(6, 14)))
    return img


def make_image(rng: np.random.Generator, size: int = 320, max_buildings: int = 14):
    img = _background(rng, size)
    occupied = np.zeros((size, size), np.uint8)
    polygons = []
    n = int(rng.integers(0, max_buildings + 1))
    for _ in range(n * 3):  # tentativas
        if len(polygons) >= n:
            break
        w, h = rng.uniform(10, 60, 2)
        cx, cy = rng.uniform(15, size - 15, 2)
        angle = rng.uniform(0, 90)
        box = cv2.boxPoints(((cx, cy), (w, h), angle))
        pts = box.round().astype(np.int32)
        mask = np.zeros_like(occupied)
        cv2.fillPoly(mask, [pts], 1)
        if (mask & occupied).any():
            continue
        occupied |= cv2.dilate(mask, np.ones((3, 3), np.uint8))  # prédios podem ficar colados (1 px)
        shadow = pts + np.array([3, 3])
        cv2.fillPoly(img, [shadow], (40, 40, 40))
        roof = tuple(int(c) for c in rng.integers(90, 230, 3))
        cv2.fillPoly(img, [pts], roof)
        cv2.polylines(img, [pts], True, tuple(max(0, c - 40) for c in roof), 1)
        polygons.append([box.reshape(-1).astype(float).tolist()])
    return img, polygons


def build(name: str, n_train: int, n_val: int, size: int, seed: int):
    rng = np.random.default_rng(seed)
    root = load_settings().data_dir / name
    writer = DatasetWriter(root, source="synthetic")
    for split, n in (("train", n_train), ("val", n_val)):
        for i in range(n):
            img, polys = make_image(rng, size)
            writer.add(split, f"{split}_{i:05d}.jpg", img, polys)
    return writer.close({"seed": seed, "image_size": size,
                         "warning": "Dataset sintético: só para testar o pipeline."})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="synthetic")
    ap.add_argument("--n-train", type=int, default=200)
    ap.add_argument("--n-val", type=int, default=50)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    ds = build(a.name, a.n_train, a.n_val, a.size, a.seed)
    print(f"Dataset sintético criado em {ds.root}")


if __name__ == "__main__":
    main()
