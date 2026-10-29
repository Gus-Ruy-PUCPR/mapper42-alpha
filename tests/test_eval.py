"""Critério de saída da fase 0: o avaliador dá AP = 1,0 quando recebe o próprio gabarito."""

import random

from mapper42.eval.coco_eval import evaluate_segm, gt_as_predictions


def test_gabarito_da_ap_1(synthetic):
    gt = synthetic.coco("val")
    m = evaluate_segm(gt, gt_as_predictions(gt))
    assert m["mask_AP"] == 1.0
    assert m["mask_AP75"] == 1.0


def test_perder_predios_baixa_o_ap(synthetic):
    gt = synthetic.coco("val")
    preds = gt_as_predictions(gt)
    random.seed(0)
    partial = [dict(p, score=random.random()) for p in preds if random.random() < 0.6]
    assert 0.0 < evaluate_segm(gt, partial)["mask_AP"] < 1.0


def test_sem_previsoes(synthetic):
    assert evaluate_segm(synthetic.coco("val"), [])["mask_AP"] == 0.0


def test_avaliador_nao_altera_previsoes(synthetic):
    gt = synthetic.coco("val")
    preds = gt_as_predictions(gt)
    before = [set(p) for p in preds]
    evaluate_segm(gt, preds)
    assert [set(p) for p in preds] == before
    assert evaluate_segm(gt, preds)["mask_AP"] == 1.0  # segunda chamada com os mesmos dicts
