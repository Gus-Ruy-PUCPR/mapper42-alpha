"""Erros de validação do Pydantic em português, com o campo e o que fazer.

O Pydantic escreve "Input should be greater than 0" e, nos validadores da config inteira, um local vazio
("- : Value error, ..."). Aqui cada erro vira "Otimizador › lr: precisa ser maior que 0".
"""

from __future__ import annotations

from pydantic import ValidationError

SECTION_LABELS = {
    "experiment": "Experimento", "data": "Dados", "model": "Modelo", "train": "Treino",
    "optimizer": "Otimizador", "scheduler": "Scheduler", "options": "Opções da família", "augment": "Augmentation",
    "eval": "Avaliação", "export": "ONNX", "sweep": "Varredura",
}


def _num(v) -> str:
    return f"{v:g}".replace(".", ",") if isinstance(v, float) else str(v)


def _message(err: dict) -> str:
    kind, ctx = err["type"], err.get("ctx") or {}
    if kind == "greater_than":
        return f"precisa ser maior que {_num(ctx['gt'])}"
    if kind == "greater_than_equal":
        return f"precisa ser no mínimo {_num(ctx['ge'])}"
    if kind == "less_than":
        return f"precisa ser menor que {_num(ctx['lt'])}"
    if kind == "less_than_equal":
        return f"precisa ser no máximo {_num(ctx['le'])}"
    if kind == "string_too_short":
        return "não pode ficar vazio" if ctx.get("min_length") == 1 else \
            f"precisa de pelo menos {ctx['min_length']} caracteres"
    if kind == "string_too_long":
        return f"no máximo {ctx['max_length']} caracteres"
    if kind == "literal_error":
        return f"valor inválido. Opções: {ctx.get('expected', '')}"
    if kind in ("int_parsing", "int_type", "int_from_float"):
        return "precisa ser um número inteiro"
    if kind in ("float_parsing", "float_type"):
        return "precisa ser um número (use ponto ou vírgula como decimal)"
    if kind in ("bool_parsing", "bool_type"):
        return "precisa ser verdadeiro ou falso"
    if kind == "extra_forbidden":
        return "parâmetro desconhecido (nome digitado errado ou campo que não existe mais)"
    if kind == "missing":
        return "campo obrigatório"
    if kind == "value_error":
        return str(ctx.get("error", err["msg"].removeprefix("Value error, ")))
    return err["msg"]


def _where(loc: tuple) -> str:
    if not loc:
        return "Configuração"
    parts = [str(p) for p in loc]
    if parts[0] in SECTION_LABELS:
        parts[0] = SECTION_LABELS[parts[0]]
    if len(parts) >= 3 and parts[1] == "stages" and parts[2].isdigit():
        parts[1:3] = [f"etapa {int(parts[2]) + 1}"]
    return " › ".join(parts)


def friendly_errors(error: ValidationError) -> list[str]:
    """Uma linha por erro: 'Seção › campo: o que está errado'."""
    return [f"{_where(e['loc'])}: {_message(e)}" for e in error.errors()]
