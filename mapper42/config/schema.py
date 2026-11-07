"""Schema da configuração de um experimento.

Cada experimento é UM arquivo YAML com as seções abaixo. O schema:
  * valida os valores (tipo, mínimo, máximo) antes de gastar tempo de GPU;
  * documenta cada parâmetro (o texto de `description` aparece na interface);
  * é a única fonte da verdade: a interface gera os formulários a partir dele.

Para adicionar um parâmetro novo: crie o campo aqui e trate-o no adaptador.
O que é próprio de uma família (variantes, freeze aceitos, opções da seção `options:`) fica em
`mapper42/families/<família>.py`, não aqui.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ..families import DEFAULT_FAMILY, FAMILIES, get_family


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
    imgsz: int = Field(384, ge=32, le=2048,
                       description="Tamanho (px) do lado da imagem na entrada do modelo. No RF-DETR, múltiplo de "
                                   "patch_size × num_windows da variante (24 no Seg Small).")
    fraction: float = Field(1.0, gt=0, le=1,
                            description="Fração do treino usada. Use 0,2 a 0,5 para testes rápidos.")
    workers: int = Field(2, ge=0, le=16, description="Processos que carregam e aumentam as imagens (CPU).")


FreezeSpec = Literal["none", "backbone", "backbone_neck", "layers"]

FamilyName = Literal[tuple(FAMILIES)]  # type: ignore[valid-type]  (lista vem do registro de famílias)


class ModelSection(Section):
    """Qual modelo treinar e de onde ele começa."""

    family: FamilyName = Field(
        DEFAULT_FAMILY,
        description="Biblioteca/família. 'dummy' não treina nada: só testa o pipeline e a interface.")
    variant: str = Field("rfdetr-seg-small",
                         description="Arquitetura e pesos pré-treinados. Ex.: rfdetr-seg-nano, rfdetr-seg-small.")
    pretrained: bool = Field(True, description="Partir de pesos pré-treinados (COCO). Desligado = pesos aleatórios.")
    init_from: str = Field("", description="Começar dos pesos de uma rodada anterior (id da rodada) ou de um arquivo "
                                           ".pth. Vazio = pesos pré-treinados da variante.")
    freeze: FreezeSpec = Field("none", description="Partes congeladas (não treinadas) nas estratégias de uma etapa.")
    freeze_layers: int = Field(0, ge=0, le=100, description="Nº de camadas congeladas quando freeze = layers.")

    @model_validator(mode="before")
    @classmethod
    def _compat(cls, data):
        if not isinstance(data, dict):
            return data
        if data.get("family") == "ultralytics":
            raise ValueError("a família 'ultralytics' (YOLO) foi removida do projeto em 06/11/2026. "
                             "Use family: rfdetr e uma variante como rfdetr-seg-small")
        # Sem variante no YAML: a padrão da família (o padrão do campo é a do RF-DETR).
        spec = FAMILIES.get(data.get("family", DEFAULT_FAMILY))
        if spec is not None and spec.variants and "variant" not in data:
            data = {**data, "variant": spec.first_variant}
        # Configs antigas usavam freeze: <número>. Convertemos para o formato novo.
        if isinstance(data.get("freeze"), int) and not isinstance(data.get("freeze"), bool):
            n = data["freeze"]
            data = dict(data)
            data["freeze"] = "layers" if n > 0 else "none"
            data.setdefault("freeze_layers", n)
        return data

    @model_validator(mode="after")
    def _check_variant(self):
        spec = get_family(self.family)
        if spec.variants is not None and self.variant not in spec.variants:
            raise ValueError(f"variante '{self.variant}' não existe no {spec.label}. "
                             f"Opções: {', '.join(spec.variants)}")
        return self


class StageSection(Section):
    """Uma etapa de treino (usada na estratégia custom)."""

    name: str = Field("etapa", min_length=1, max_length=30, description="Nome curto da etapa.")
    epochs: int = Field(10, ge=1, le=1000, description="Épocas desta etapa.")
    freeze: FreezeSpec = Field("none", description="Partes congeladas nesta etapa.")
    freeze_layers: int = Field(0, ge=0, le=100, description="Nº de camadas, quando freeze = layers.")
    lr: Optional[float] = Field(None, gt=0, le=1, description="LR desta etapa. Vazio = optimizer.lr.")
    warmup_epochs: Optional[float] = Field(None, ge=0, le=50, description="Warmup desta etapa. Vazio = scheduler.warmup_epochs.")


class TrainSection(Section):
    """Laço de treino."""

    strategy: Literal["finetune", "feature_extraction", "two_stage", "scratch", "custom"] = Field(
        "finetune", description="Como o modelo é treinado a partir dos pesos iniciais.")
    epochs: int = Field(30, ge=1, le=1000, description="Número máximo de épocas (somando todas as etapas).")
    head_epochs: int = Field(5, ge=1, le=500, description="two_stage: épocas da 1ª etapa, só com a cabeça treinando.")
    unfreeze_lr_ratio: float = Field(0.1, gt=0, le=1, description="two_stage: LR da 2ª etapa = optimizer.lr × este valor.")
    stages: list[StageSection] = Field(default_factory=list, description="custom: lista de etapas, executadas em ordem.")
    batch: int = Field(4, ge=1, le=256, description="Imagens por lote. Com 8 GB de VRAM, comece com 4 no Seg Small.")
    grad_accum: Optional[int] = Field(
        None, ge=1, le=64,
        description="Acumular gradientes de N lotes antes de ajustar os pesos. Vazio = padrão da biblioteca "
                    "(no RF-DETR, 1 = sem acúmulo).")
    amp: bool = Field(True, description="Precisão mista (fp16 na RTX 2060). Mais rápido e usa menos memória.")
    patience: int = Field(10, ge=0, description="Early stopping: para após N épocas sem melhora na validação. 0 = desligado.")
    clip_grad: Optional[float] = Field(None, gt=0, description="Limite da norma do gradiente (gradient clipping). "
                                                               "Vazio = padrão da biblioteca (0,1 no RF-DETR).")
    device: Literal["auto", "cpu", "0", "1", "2", "3"] = Field(
        "auto", description="'auto' (GPU se houver), 'cpu' ou o índice da GPU.")

    @model_validator(mode="after")
    def _check_strategy(self):
        if self.strategy == "custom" and not self.stages:
            raise ValueError("strategy custom precisa de ao menos uma etapa em train.stages")
        if self.strategy != "custom" and self.stages:
            raise ValueError("train.stages só vale com strategy: custom")
        if self.strategy == "two_stage" and self.epochs <= self.head_epochs:
            raise ValueError("two_stage: train.epochs precisa ser maior que train.head_epochs")
        return self


OptimizerName = Literal["AdamW", "Adam", "SGD", "NAdam", "RAdam", "Adamax", "RMSprop"]
MOMENTUM_OPTIMIZERS = ("SGD", "RMSprop")  # os demais usam betas (padrão do PyTorch)


class OptimizerSection(Section):
    """Otimizador: como os gradientes viram ajustes nos pesos."""

    name: OptimizerName = Field("AdamW", description="Otimizador do torch.optim. AdamW é o padrão do RF-DETR.")
    lr: float = Field(0.0001, gt=0, le=1, description="Learning rate inicial. RF-DETR com AdamW: ~1e-4.")
    lr_backbone_ratio: Optional[float] = Field(
        None, gt=0, le=10,
        description="LR do backbone (encoder) = lr × este valor. Vazio = mesma proporção dos padrões da biblioteca "
                    "(no RF-DETR, 1,5e-4 ÷ 1e-4 = 1,5).")
    momentum: float = Field(0.9, ge=0, lt=1, description="Momentum do SGD e do RMSprop.")
    weight_decay: float = Field(0.0001, ge=0, le=1, description="Penalidade que mantém os pesos pequenos (regularização).")


class SchedulerSection(Section):
    """Como o learning rate muda ao longo do treino."""

    type: Literal["step", "cosine"] = Field("step", description="step: LR cai 10× numa época. cosine: cai suave até o LR final.")
    final_lr_ratio: float = Field(0.0, ge=0, le=1, description="cosine: LR final = lr × este valor.")
    step_epoch: Optional[int] = Field(None, ge=1, le=1000,
                                      description="step: época em que o LR cai 10×. Vazio = padrão da biblioteca "
                                                  "(100 no RF-DETR, ou seja, nunca cai em treinos curtos).")
    warmup_epochs: float = Field(0.0, ge=0, le=50, description="Épocas de warmup (LR sobe aos poucos). Frações valem.")


class AugmentSection(Section):
    """Data augmentation (só no treino, nunca na validação). Padrão = preset aéreo do RF-DETR (AUG_AERIAL)."""

    fliplr: float = Field(0.5, ge=0, le=1, description="Probabilidade de espelhar na horizontal.")
    flipud: float = Field(0.5, ge=0, le=1, description="Probabilidade de espelhar na vertical (faz sentido em vista de cima).")
    rot90: float = Field(0.5, ge=0, le=1, description="Probabilidade de girar 90°, 180° ou 270°.")
    degrees: float = Field(0.0, ge=0, le=180, description="Rotação aleatória máxima, em graus (aplicada com chance 0,5).")
    brightness: float = Field(0.15, ge=0, le=1, description="Variação máxima de brilho (fração).")
    contrast: float = Field(0.15, ge=0, le=1, description="Variação máxima de contraste (fração).")
    color_p: float = Field(0.4, ge=0, le=1, description="Probabilidade de aplicar a variação de brilho/contraste.")
    multi_scale: bool = Field(True, description="Treinar com tamanhos de imagem sorteados a cada lote (RF-DETR).")


class EvalSection(Section):
    """Avaliação COCO (a mesma para todos os modelos)."""

    conf: float = Field(0.001, ge=0, lt=1, description="Nota mínima para uma previsão entrar no AP. Use baixa (0,001).")
    max_det: int = Field(300, ge=1, le=3000, description="Máximo de prédios por imagem (também usado no AP).")


class ExportSection(Section):
    """Exportação ONNX ao fim do treino."""

    enabled: bool = Field(True, description="Exportar o melhor checkpoint para ONNX.")
    eval_onnx: bool = Field(True, description="Recalcular o Mask AP usando o modelo ONNX (é ele que será entregue).")
    opset: Optional[int] = Field(None, ge=11, le=23, description="Versão do opset ONNX. Vazio = padrão da biblioteca.")
    dynamic: bool = Field(False, description="Tamanho de lote dinâmico no ONNX (o tamanho da imagem continua fixo).")


# Campos que só existiam para o YOLO (removido em 06/11/2026). Um YAML antigo que os traga recebe um erro
# claro dizendo o que apagar, em vez de um "extra inputs are not permitted" genérico.
REMOVED_FIELDS = {
    "data": {"cache"},
    "scheduler": {"warmup_momentum", "warmup_bias_lr"},
    "loss": {"box", "dfl", "overlap_mask", "mask_ratio"},
    "augment": {"translate", "scale", "hsv_h", "hsv_s", "hsv_v", "mosaic", "close_mosaic", "copy_paste", "mixup"},
    "eval": {"nms_iou"},
    "export": {"simplify"},
}


class ExperimentConfig(Section):
    experiment: ExperimentSection = Field(default_factory=ExperimentSection)
    data: DataSection = Field(default_factory=DataSection)
    model: ModelSection = Field(default_factory=ModelSection)
    train: TrainSection = Field(default_factory=TrainSection)
    optimizer: OptimizerSection = Field(default_factory=OptimizerSection)
    scheduler: SchedulerSection = Field(default_factory=SchedulerSection)
    options: dict[str, Any] = Field(
        default_factory=dict,
        description="Opções próprias da família (ex.: pesos das perdas no RF-DETR). Os campos aceitos vêm de "
                    "mapper42/families/<família>.py.")
    augment: AugmentSection = Field(default_factory=AugmentSection)
    eval: EvalSection = Field(default_factory=EvalSection)
    export: ExportSection = Field(default_factory=ExportSection)
    sweep: dict[str, list[Any]] = Field(
        default_factory=dict,
        description="Varredura: {'secao.parametro': [valores]}. Gera uma rodada por valor.")

    @model_validator(mode="before")
    @classmethod
    def _compat(cls, data):
        if not isinstance(data, dict):
            return data
        found = [f"{sec}.{name}" for sec, names in REMOVED_FIELDS.items()
                 if isinstance(data.get(sec), dict) for name in sorted(names) if name in data[sec]]
        if found:
            raise ValueError(f"estes campos eram só do YOLO e foram removidos em 06/11/2026: {', '.join(found)}. "
                             "Apague essas linhas do YAML")
        # Campos que viraram opções da família (ex.: loss.cls -> options.cls, em 06/11/2026).
        # A seção loss: saía em todo YAML salvo pela interface; famílias que não a usavam simplesmente a ignoram.
        model = data.get("model") if isinstance(data.get("model"), dict) else {}
        spec = FAMILIES.get(model.get("family", DEFAULT_FAMILY))
        if spec is not None and isinstance(data.get("loss"), dict):
            data = dict(data)
            old = data.pop("loss")
            options = dict(data.get("options") or {})
            for name, value in old.items():
                target = spec.legacy_options.get(("loss", name))
                if target is not None:
                    options.setdefault(target, value)
                elif spec.legacy_options:
                    raise ValueError(f"loss.{name} não existe no {spec.label}")
            if options:
                data["options"] = options
        return data

    @model_validator(mode="after")
    def _check_cross(self):
        if self.train.strategy == "scratch" and self.model.init_from:
            raise ValueError("strategy scratch começa de pesos aleatórios: deixe model.init_from vazio")
        spec = get_family(self.model.family)
        used = {self.model.freeze} | {st.freeze for st in self.train.stages}
        if bad := sorted(used - spec.freeze):
            raise ValueError(f"a família {spec.name} não suporta freeze = {', '.join(bad)}. "
                             f"Opções: {', '.join(sorted(spec.freeze))}")
        if spec.validate is not None:
            spec.validate(self)
        return self

    @model_validator(mode="after")
    def _check_options(self):
        # As opções são validadas pelo modelo da família e guardadas completas (com os padrões), para o YAML
        # salvo mostrar tudo. Os erros voltam com o local "options.<campo>".
        spec = get_family(self.model.family)
        try:
            self.options = spec.options.model_validate(self.options).model_dump(mode="json")
        except ValidationError as e:
            raise ValidationError.from_exception_data(type(self).__name__, [
                {"type": err["type"], "loc": ("options", *err["loc"]), "input": err["input"],
                 **({"ctx": err["ctx"]} if "ctx" in err else {})} for err in e.errors()]) from None
        return self


SECTION_ORDER = ["experiment", "data", "model", "train", "optimizer", "scheduler",
                 "options", "augment", "eval", "export"]


def section_model(section: str, family: str = DEFAULT_FAMILY) -> type[BaseModel]:
    """Modelo Pydantic de uma seção. `options` depende da família; as outras são fixas."""
    if section == "options":
        return get_family(family).options
    return ExperimentConfig.model_fields[section].annotation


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
