"""Formato de dataset comum a todos os modelos.

    <dataset>/
      images/train/*.jpg      images/val/*.jpg
      labels/train/*.txt      labels/val/*.txt       (formato YOLO de polígonos, para o Ultralytics)
      annotations/instances_train.json               (COCO, usado pelo avaliador e por outros modelos)
      annotations/instances_val.json
      split.json                                     (quais imagens de origem foram para cada lado)
      dataset_info.json                              (origem, contagens, data de criação)

O COCO é a fonte da verdade; os rótulos YOLO são gerados a partir dele.
Todo prédio usa category_id = 1 ("building").
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from ..settings import load_settings

CATEGORY = {"id": 1, "name": "building", "supercategory": "building"}
SPLITS = ("train", "val")


@dataclass(frozen=True)
class DatasetPaths:
    root: Path

    @property
    def name(self) -> str:
        return self.root.name

    def images(self, split: str) -> Path:
        return self.root / "images" / split

    def labels(self, split: str) -> Path:
        return self.root / "labels" / split

    def coco(self, split: str) -> Path:
        return self.root / "annotations" / f"instances_{split}.json"

    def exists(self) -> bool:
        return all(self.coco(s).exists() and self.images(s).exists() for s in SPLITS)


def resolve_dataset(name_or_path: str) -> DatasetPaths:
    p = Path(name_or_path)
    if not p.is_absolute():
        p = load_settings().data_dir / name_or_path
    ds = DatasetPaths(p)
    if not ds.exists():
        raise FileNotFoundError(
            f"Dataset não encontrado ou incompleto em {p}. "
            "Crie com: python -m mapper42.data.synthetic  ou  python -m mapper42.data.prepare_crowdai")
    return ds


def list_datasets() -> list[DatasetPaths]:
    root = load_settings().data_dir
    return sorted((DatasetPaths(d) for d in root.iterdir() if d.is_dir() and DatasetPaths(d).exists()),
                  key=lambda d: d.name)


# ---------------------------------------------------------------- geometria

def polygon_area(flat: list[float]) -> float:
    pts = np.asarray(flat, dtype=np.float64).reshape(-1, 2)
    x, y = pts[:, 0], pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def polygon_bbox(polys: list[list[float]]) -> list[float]:
    pts = np.concatenate([np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in polys])
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]


def clean_polygons(polys: list[list[float]], w: int, h: int) -> list[list[float]]:
    """Recorta na imagem e descarta polígonos com menos de 3 pontos ou área ~0."""
    out = []
    for p in polys:
        arr = np.asarray(p, dtype=np.float64).reshape(-1, 2)
        if len(arr) < 3:
            continue
        arr[:, 0] = arr[:, 0].clip(0, w)
        arr[:, 1] = arr[:, 1].clip(0, h)
        flat = arr.reshape(-1).tolist()
        if polygon_area(flat) >= 1.0:
            out.append([round(v, 2) for v in flat])
    return out


# ---------------------------------------------------------------- escrita

class DatasetWriter:
    """Escreve imagens + COCO + rótulos YOLO num dataset novo."""

    def __init__(self, root: Path, source: str):
        self.paths = DatasetPaths(Path(root))
        if self.paths.root.exists() and any(self.paths.root.iterdir()):
            raise FileExistsError(f"A pasta {root} já existe e não está vazia. Escolha outro nome.")
        for s in SPLITS:
            self.paths.images(s).mkdir(parents=True, exist_ok=True)
            self.paths.labels(s).mkdir(parents=True, exist_ok=True)
        (self.paths.root / "annotations").mkdir(parents=True, exist_ok=True)
        self.source = source
        self.coco = {s: {"images": [], "annotations": [], "categories": [CATEGORY]} for s in SPLITS}
        self.split_sources: dict[str, list] = {s: [] for s in SPLITS}
        self._ann_id = 1

    def add(self, split: str, file_name: str, image: np.ndarray, polygons: Iterable[list[list[float]]],
            source_id: object = None) -> None:
        h, w = image.shape[:2]
        if not cv2.imwrite(str(self.paths.images(split) / file_name), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"Falha ao gravar {file_name}")
        img_id = len(self.coco[split]["images"]) + 1
        self.coco[split]["images"].append({"id": img_id, "file_name": file_name, "width": w, "height": h})
        yolo_lines = []
        for polys in polygons:
            polys = clean_polygons(polys, w, h)
            if not polys:
                continue
            self.coco[split]["annotations"].append({
                "id": self._ann_id, "image_id": img_id, "category_id": CATEGORY["id"],
                "segmentation": polys, "area": sum(polygon_area(p) for p in polys),
                "bbox": polygon_bbox(polys), "iscrowd": 0,
            })
            self._ann_id += 1
            # YOLO aceita um polígono por instância: usamos o maior.
            main = max(polys, key=polygon_area)
            norm = np.asarray(main).reshape(-1, 2) / np.array([w, h])
            yolo_lines.append("0 " + " ".join(f"{v:.6f}" for v in norm.reshape(-1)))
        (self.paths.labels(split) / (Path(file_name).stem + ".txt")).write_text("\n".join(yolo_lines), encoding="utf-8")
        self.split_sources[split].append(source_id if source_id is not None else file_name)

    def close(self, extra_info: dict | None = None) -> DatasetPaths:
        for s in SPLITS:
            self.paths.coco(s).write_text(json.dumps(self.coco[s]), encoding="utf-8")
        (self.paths.root / "split.json").write_text(json.dumps(self.split_sources, indent=1), encoding="utf-8")
        info = {
            "name": self.paths.name, "source": self.source,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "counts": {s: {"images": len(self.coco[s]["images"]),
                           "instances": len(self.coco[s]["annotations"])} for s in SPLITS},
        }
        info.update(extra_info or {})
        (self.paths.root / "dataset_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        return self.paths


# ---------------------------------------------------------------- leitura / estatísticas

def load_coco(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dataset_stats(ds: DatasetPaths) -> dict:
    """Números que o guia pede na inspeção: imagens, prédios, prédios por imagem, tamanhos."""
    out = {}
    for s in SPLITS:
        coco = load_coco(ds.coco(s))
        per_img = np.zeros(len(coco["images"]), dtype=int)
        index = {im["id"]: i for i, im in enumerate(coco["images"])}
        areas = []
        for a in coco["annotations"]:
            per_img[index[a["image_id"]]] += 1
            areas.append(a["area"])
        areas = np.asarray(areas) if areas else np.zeros(0)
        out[s] = {
            "images": len(coco["images"]),
            "instances": int(per_img.sum()),
            "empty_images": int((per_img == 0).sum()),
            "per_image_mean": float(per_img.mean()) if len(per_img) else 0.0,
            "per_image_max": int(per_img.max()) if len(per_img) else 0,
            "area_px_median": float(np.median(areas)) if len(areas) else 0.0,
            "small_lt_32x32": int((areas < 32 ** 2).sum()),
            "medium": int(((areas >= 32 ** 2) & (areas < 96 ** 2)).sum()),
            "large_ge_96x96": int((areas >= 96 ** 2).sum()),
            "per_image": per_img.tolist(),
            "areas": areas.tolist(),
        }
    return out


def draw_annotations(ds: DatasetPaths, split: str, file_name: str) -> np.ndarray:
    """Imagem RGB com os polígonos desenhados (para a página Dataset)."""
    coco = load_coco(ds.coco(split))
    img_info = next(im for im in coco["images"] if im["file_name"] == file_name)
    img = cv2.imread(str(ds.images(split) / file_name))
    overlay = img.copy()
    rng = np.random.default_rng(0)
    for a in coco["annotations"]:
        if a["image_id"] != img_info["id"]:
            continue
        color = tuple(int(c) for c in rng.integers(60, 255, 3))
        for p in a["segmentation"]:
            pts = np.asarray(p).reshape(-1, 2).round().astype(np.int32)
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(img, [pts], True, color, 1)
    img = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
