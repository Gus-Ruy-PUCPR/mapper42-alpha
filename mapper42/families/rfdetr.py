"""RF-DETR-Seg (Roboflow, Apache 2.0): o que a família suporta. O treino fica em adapters/rfdetr_adapter.py."""

from __future__ import annotations

from pydantic import Field

from .base import FamilyOptions, FamilySpec

# Variantes RF-DETR-Seg: (resolução padrão, múltiplo exigido = patch_size × num_windows).
# Valores de rfdetr/config.py (RFDETRSeg*Config) na versão 1.11.2; um teste confere contra a biblioteca.
# XLarge e 2XLarge ficaram de fora: não cabem nos 8 GB da RTX 2060.
RFDETR_VARIANTS: dict[str, tuple[int, int]] = {
    "rfdetr-seg-nano": (312, 12),
    "rfdetr-seg-small": (384, 24),
    "rfdetr-seg-medium": (432, 24),
    "rfdetr-seg-large": (504, 24),
}


class RFDETROptions(FamilyOptions):
    """Pesos de cada parte da perda total (SegmentationTrainConfig do RF-DETR)."""

    cls: float = Field(1.0, ge=0, le=50, description="Peso da perda de classificação/confiança.")
    mask_ce: float = Field(5.0, ge=0, le=50, description="Peso da perda de máscara por entropia cruzada (pixel a pixel).")
    mask_dice: float = Field(5.0, ge=0, le=50, description="Peso da perda Dice da máscara (sobreposição da forma).")


def _validate(cfg) -> None:
    multiple = RFDETR_VARIANTS[cfg.model.variant][1]
    if cfg.data.imgsz % multiple:
        lo = cfg.data.imgsz // multiple * multiple
        raise ValueError(f"no {cfg.model.variant}, data.imgsz precisa ser múltiplo de {multiple}. "
                         f"Use {lo or multiple} ou {lo + multiple}")


SPEC = FamilySpec(
    name="rfdetr",
    label="RF-DETR-Seg",
    description="RF-DETR-Seg (Roboflow): transformer com encoder DINOv2, Apache 2.0",
    adapter="mapper42.adapters.rfdetr_adapter:RFDETRAdapter",
    variants=RFDETR_VARIANTS,
    default_variant="rfdetr-seg-small",
    # O RF-DETR só sabe congelar o encoder inteiro (freeze_encoder); não tem "lista de camadas".
    freeze=frozenset({"none", "backbone"}),
    unsupported={"model.freeze_layers": "o RF-DETR só congela o encoder inteiro (freeze = backbone)"},
    options=RFDETROptions,
    help={
        "options.cls": "**Peso do erro de classificação/confiança.** Influencia quão bem calibradas ficam as notas "
                       "de confiança, que o Mask AP usa para ordenar as previsões.",
        "options.mask_ce": "**Peso da entropia cruzada da máscara:** compara pixel a pixel a máscara prevista com a "
                           "real. Bom para acertar cada pixel, mas trata prédio pequeno e grande igual.",
        "options.mask_dice": "**Peso da perda Dice:** mede a sobreposição da forma inteira (parecido com o IoU). "
                             "Ajuda prédios pequenos, em que poucos pixels errados estragam a máscara. Os dois "
                             "juntos (BCE + Dice) são a combinação clássica.",
    },
    legacy_options={("loss", "cls"): "cls", ("loss", "mask_ce"): "mask_ce", ("loss", "mask_dice"): "mask_dice"},
    validate=_validate,
)
