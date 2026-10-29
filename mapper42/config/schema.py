"""Schema da configuração de um experimento.

Cada experimento é UM arquivo YAML com as seções abaixo. O schema:
  * valida os valores (tipo, mínimo, máximo) antes de gastar tempo de GPU;
  * documenta cada parâmetro (o texto de `description` aparece na interface);
  * é a única fonte da verdade: a interface gera os formulários a partir dele.

Para adicionar um parâmetro novo: crie o campo aqui e trate-o no adaptador.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field


class Section(BaseModel):
    # extra="forbid": um parâmetro digitado errado no YAML vira erro, não é ignorado em silêncio.
    model_config = ConfigDict(extra="forbid")


class ExperimentSection(Section):
    """Identificação da rodada."""

    name: str = Field("experimento", min_length=1, max_length=60,
                      description="Nome curto da rodada. Vira parte do nome da pasta em runs/.")
    seed: int = Field(42, ge=0, description="Semente aleatória. Mesma semente + mesma config = resultado reproduzível.")
    tags: list[str] = Field(default_factory=list, description="Etiquetas para filtrar na comparação (ex.: E1, otimizador).")
    notes: str = Field("", description="Anotações livres sobre a hipótese testada.")


class DataSection(Section):
    """Dados de treino e validação."""

    dataset: str = Field("synthetic", description="Nome da pasta do dataset dentro de data_dir, ou caminho absoluto.")
    imgsz: int = Field(640, ge=32, le=2048, multiple_of=32,
                       description="Tamanho (px) da imagem na entrada do modelo. Múltiplo de 32.")
    fraction: float = Field(1.0, gt=0, le=1,
                            description="Fração do treino usada. Use 0,2 a 0,5 para testes rápidos.")
    workers: int = Field(4, ge=0, le=16, description="Processos que carregam e aumentam as imagens (CPU).")
    cache: Literal["none", "ram", "disk"] = Field("none", description="Guardar imagens decodificadas em RAM ou disco para acelerar.")


class ModelSection(Section):
    """Qual modelo treinar."""

    family: Literal["ultralytics", "dummy"] = Field(
        "ultralytics",
        description="Biblioteca/família. 'dummy' não treina nada: só testa o pipeline e a interface.")
    variant: str = Field("yolo26n-seg.pt",
                         description="Pesos ou arquitetura. Ex.: yolov8n-seg.pt, yolo11n-seg.pt, yolo26n-seg.pt, yolo26s-seg.pt.")
    pretrained: bool = Field(True, description="Partir de pesos pré-treinados (COCO). Desligado = treino do zero.")
    freeze: int = Field(0, ge=0, le=50,
                        description="Congela as N primeiras camadas (backbone). 0 = fine-tuning completo.")


class TrainSection(Section):
    """Laço de treino."""

    epochs: int = Field(30, ge=1, le=1000, description="Número máximo de épocas.")
    batch: int = Field(8, ge=1, le=256, description="Imagens por lote. Com 8 GB de VRAM, comece com 8 (nano) ou 4 (small).")
    grad_accum: Optional[int] = Field(
        None, ge=1, le=64,
        description="Acumular gradientes de N lotes antes de ajustar os pesos. Vazio = padrão da biblioteca "
                    "(no Ultralytics, acumula até um lote nominal de 64).")
    amp: bool = Field(True, description="Precisão mista (fp16 na RTX 2060). Mais rápido e usa menos memória.")
    patience: int = Field(10, ge=0, description="Early stopping: para após N épocas sem melhora na validação. 0 = desligado.")
    clip_grad: Optional[float] = Field(None, gt=0, description="Limite da norma do gradiente (gradient clipping). Vazio = padrão.")
    device: str = Field("auto", description="'auto' (GPU se houver), 'cpu' ou o índice da GPU, ex.: '0'.")


OptimizerName = Literal["SGD", "MuSGD", "Adam", "Adamax", "AdamW", "NAdam", "RAdam", "RMSProp", "auto"]


class OptimizerSection(Section):
    """Otimizador: como os gradientes viram ajustes nos pesos."""

    name: OptimizerName = Field("AdamW",
                                description="Escolha sempre explícita para comparar. 'auto' deixa o Ultralytics decidir: "
                                            "ignora o lr abaixo e escolhe MuSGD (treinos longos) ou AdamW (curtos).")
    lr: float = Field(0.001, gt=0, le=1, description="Learning rate inicial. SGD costuma usar ~0,01; Adam/AdamW ~0,001.")
    lr_backbone_ratio: Optional[float] = Field(
        None, gt=0, le=1, description="LR do backbone = lr × este valor (LR discriminativo). Vazio = mesmo LR.")
    momentum: float = Field(0.937, ge=0, lt=1, description="Momentum do SGD ou beta1 do Adam/AdamW.")
    weight_decay: float = Field(0.0005, ge=0, le=1, description="Penalidade que mantém os pesos pequenos (regularização). No Ultralytics, sem grad_accum, ele "
                                            "é escalado pelo lote acumulado ÷ 64.")


class SchedulerSection(Section):
    """Como o learning rate muda ao longo do treino."""

    type: Literal["linear", "cosine"] = Field("linear", description="Decaimento do LR após o warmup.")
    final_lr_ratio: float = Field(0.01, gt=0, le=1, description="LR final = lr × este valor.")
    warmup_epochs: float = Field(3.0, ge=0, le=50, description="Épocas de warmup (LR sobe aos poucos). Frações valem.")
    warmup_momentum: float = Field(0.8, ge=0, lt=1, description="Momentum inicial durante o warmup.")
    warmup_bias_lr: float = Field(0.1, ge=0, le=1, description="LR inicial dos bias durante o warmup.")


class LossSection(Section):
    """Pesos de cada parte da perda total."""

    box: float = Field(7.5, ge=0, le=50, description="Peso da perda de localização (caixa).")
    cls: float = Field(0.5, ge=0, le=50, description="Peso da perda de classificação/confiança.")
    dfl: float = Field(1.5, ge=0, le=50, description="Peso da Distribution Focal Loss (YOLOv8/11; o YOLO26 não usa DFL).")
    overlap_mask: bool = Field(True, description="Máscaras sobrepostas num só tensor durante o treino (Ultralytics).")
    mask_ratio: int = Field(4, ge=1, le=8, description="Fator de redução da máscara no treino. Menor = mais detalhe e mais memória.")


class AugmentSection(Section):
    """Data augmentation (só no treino, nunca na validação)."""

    fliplr: float = Field(0.5, ge=0, le=1, description="Probabilidade de espelhar na horizontal.")
    flipud: float = Field(0.5, ge=0, le=1, description="Probabilidade de espelhar na vertical (faz sentido em vista de cima).")
    degrees: float = Field(0.0, ge=0, le=180, description="Rotação aleatória máxima, em graus.")
    translate: float = Field(0.1, ge=0, le=0.9, description="Deslocamento aleatório máximo (fração da imagem).")
    scale: float = Field(0.5, ge=0, le=0.9, description="Zoom aleatório: ±este valor.")
    hsv_h: float = Field(0.015, ge=0, le=1, description="Variação de matiz.")
    hsv_s: float = Field(0.7, ge=0, le=1, description="Variação de saturação.")
    hsv_v: float = Field(0.4, ge=0, le=1, description="Variação de brilho.")
    mosaic: float = Field(1.0, ge=0, le=1, description="Probabilidade de mosaico (4 imagens em uma).")
    close_mosaic: int = Field(10, ge=0, description="Desliga o mosaico nas N últimas épocas.")
    copy_paste: float = Field(0.0, ge=0, le=1, description="Probabilidade de copiar prédios de uma imagem para outra.")
    mixup: float = Field(0.0, ge=0, le=1, description="Probabilidade de misturar duas imagens.")


class EvalSection(Section):
    """Avaliação COCO (a mesma para todos os modelos)."""

    conf: float = Field(0.001, ge=0, lt=1, description="Nota mínima para uma previsão entrar no AP. Use baixa (0,001).")
    nms_iou: float = Field(0.7, gt=0, le=1, description="Limiar de IoU do NMS (ignorado por modelos sem NMS, como o YOLO26).")
    max_det: int = Field(300, ge=1, le=3000, description="Máximo de prédios por imagem (também usado no AP).")


class ExportSection(Section):
    """Exportação ONNX ao fim do treino."""

    enabled: bool = Field(True, description="Exportar o melhor checkpoint para ONNX.")
    eval_onnx: bool = Field(True, description="Recalcular o Mask AP usando o modelo ONNX (é ele que será entregue).")
    opset: Optional[int] = Field(None, ge=11, le=23, description="Versão do opset ONNX. Vazio = padrão da biblioteca.")
    dynamic: bool = Field(False, description="Tamanho de entrada dinâmico no ONNX.")
    simplify: bool = Field(True, description="Simplificar o grafo ONNX.")


class ExperimentConfig(Section):
    experiment: ExperimentSection = Field(default_factory=ExperimentSection)
    data: DataSection = Field(default_factory=DataSection)
    model: ModelSection = Field(default_factory=ModelSection)
    train: TrainSection = Field(default_factory=TrainSection)
    optimizer: OptimizerSection = Field(default_factory=OptimizerSection)
    scheduler: SchedulerSection = Field(default_factory=SchedulerSection)
    loss: LossSection = Field(default_factory=LossSection)
    augment: AugmentSection = Field(default_factory=AugmentSection)
    eval: EvalSection = Field(default_factory=EvalSection)
    export: ExportSection = Field(default_factory=ExportSection)
    sweep: dict[str, list[Any]] = Field(
        default_factory=dict,
        description="Varredura: {'secao.parametro': [valores]}. Gera uma rodada por valor.")


SECTION_ORDER = ["experiment", "data", "model", "train", "optimizer", "scheduler",
                 "loss", "augment", "eval", "export"]


def load_config(path: str | Path) -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return ExperimentConfig.model_validate(raw)


def dump_config(cfg: ExperimentConfig, path: str | Path | None = None, *, include_sweep: bool = True) -> str:
    data = cfg.model_dump(mode="json")
    if not include_sweep or not data.get("sweep"):
        data.pop("sweep", None)
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text


def flatten(cfg: ExperimentConfig | dict, prefix: str = "") -> dict[str, Any]:
    """{'optimizer': {'lr': 0.01}} -> {'optimizer.lr': 0.01}. Usado na comparação e na varredura."""
    data = cfg.model_dump(mode="json") if isinstance(cfg, BaseModel) else cfg
    out: dict[str, Any] = {}
    for k, v in data.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and k != "sweep":
            out.update(flatten(v, key + "."))
        elif k != "sweep":
            out[key] = v
    return out
