"""Prepara um subconjunto do AIcrowd (CrowdAI) Mapping Challenge no formato do projeto.

Uso só para testar o pipeline: dados externos são proibidos no modelo da competição.

Passos:
  1. lê o COCO original (ex.: train/annotation-small.json);
  2. remove imagens duplicadas: iguais byte a byte (MD5) e quase iguais (hash perceptual);
  3. sorteia N imagens de treino e M de validação com semente fixa;
  4. opcional: reduz a resolução (--scale 0.6 simula 0,5 m a partir de 0,3 m);
  5. grava imagens, COCO e rótulos YOLO + split.json (lista versionável).

    python -m mapper42.data.prepare_crowdai ^
        --images  "D:/datasets/crowdai/train/images" ^
        --annotations "D:/datasets/crowdai/train/annotation-small.json" ^
        --name crowdai_8k --n-train 8000 --n-val 1500 --scale 0.6

Duplicatas no CrowdAI: Adimoolam et al., https://arxiv.org/abs/2304.02296
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from ..settings import load_settings
from .dataset import DatasetWriter


def average_hash(img: np.ndarray, size: int = 16) -> bytes:
    """Hash perceptual simples: imagens quase iguais (recompressão, brilho leve) dão o mesmo hash."""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (size, size), interpolation=cv2.INTER_AREA)
    return np.packbits(g > g.mean()).tobytes()


def deduplicate(images: list[dict], image_dir: Path) -> tuple[list[dict], dict]:
    seen_md5: set[str] = set()
    seen_ahash: set[bytes] = set()
    kept, stats = [], {"total": len(images), "exact_dupes": 0, "near_dupes": 0, "unreadable": 0}
    for i, im in enumerate(images):
        path = image_dir / im["file_name"]
        try:
            data = path.read_bytes()
        except OSError:
            stats["unreadable"] += 1
            continue
        md5 = hashlib.md5(data).hexdigest()
        if md5 in seen_md5:
            stats["exact_dupes"] += 1
            continue
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            stats["unreadable"] += 1
            continue
        ah = average_hash(img)
        if ah in seen_ahash:
            stats["near_dupes"] += 1
            continue
        seen_md5.add(md5)
        seen_ahash.add(ah)
        kept.append(im)
        if (i + 1) % 5000 == 0:
            print(f"  deduplicação: {i + 1}/{len(images)} verificadas")
    stats["kept"] = len(kept)
    return kept, stats


def prepare(images_dir: Path, ann_path: Path, name: str, n_train: int, n_val: int,
            scale: float, seed: int, include_empty: bool) -> Path:
    print(f"Lendo {ann_path} ...")
    coco = json.loads(ann_path.read_text(encoding="utf-8"))
    anns_by_img = defaultdict(list)
    for a in coco["annotations"]:
        if a.get("iscrowd", 0) or not isinstance(a.get("segmentation"), list):
            continue  # RLE/crowd: o CrowdAI usa polígonos; ignoramos o resto
        anns_by_img[a["image_id"]].append(a)

    images = coco["images"]
    if not include_empty:
        images = [im for im in images if anns_by_img.get(im["id"])]
    # Embaralha ANTES de deduplicar, para não ler o dataset inteiro sem necessidade.
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(images))
    needed = n_train + n_val
    candidates = [images[i] for i in order[: min(len(images), int(needed * 1.6) + 100)]]
    print(f"Deduplicando {len(candidates)} imagens candidatas ...")
    kept, dstats = deduplicate(candidates, images_dir)
    if len(kept) < needed:
        raise SystemExit(f"Só restaram {len(kept)} imagens únicas; peça menos (--n-train/--n-val).")

    writer = DatasetWriter(load_settings().data_dir / name, source="crowdai")
    for split, subset in (("train", kept[:n_train]), ("val", kept[n_train:needed])):
        for k, im in enumerate(subset):
            img = cv2.imread(str(images_dir / im["file_name"]))
            if scale != 1.0:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            polys = [[[v * scale for v in p] for p in a["segmentation"]] for a in anns_by_img[im["id"]]]
            writer.add(split, f"{Path(im['file_name']).stem}.jpg", img, polys, source_id=im["file_name"])
            if (k + 1) % 1000 == 0:
                print(f"  {split}: {k + 1}/{len(subset)}")
    ds = writer.close({"seed": seed, "scale": scale, "dedup": dstats,
                       "source_annotations": str(ann_path),
                       "warning": "Dado externo: proibido no modelo final da competição."})
    print(f"Pronto: {ds.root}  (deduplicação: {dstats})")
    return ds.root


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, type=Path, help="Pasta com as imagens .jpg")
    ap.add_argument("--annotations", required=True, type=Path, help="Arquivo COCO (annotation.json ou annotation-small.json)")
    ap.add_argument("--name", default="crowdai_small", help="Nome do dataset gerado (pasta em data_dir)")
    ap.add_argument("--n-train", type=int, default=8000)
    ap.add_argument("--n-val", type=int, default=1500)
    ap.add_argument("--scale", type=float, default=1.0, help="Fator de redução. 0.6 ~ simula 0,5 m a partir de 0,3 m")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--include-empty", action="store_true", help="Manter imagens sem prédios")
    a = ap.parse_args(argv)
    prepare(a.images, a.annotations, a.name, a.n_train, a.n_val, a.scale, a.seed, a.include_empty)


if __name__ == "__main__":
    main()
