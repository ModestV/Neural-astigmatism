import pytest

from symbol_spotting.metrics import evaluate


def test_evaluate_per_class_and_macro():
    gts = [("1", (0, 0, 10, 10)), ("1", (50, 50, 60, 60)), ("2", (100, 100, 110, 110))]
    preds = [
        ("1", (0, 0, 10, 10), 0.9),  # tp
        ("1", (1, 0, 11, 10), 0.8),  # duplicate of the same gt: fp
        ("2", (50, 50, 60, 60), 0.7),  # wrong class: fp for 2, gt of 1 stays fn
    ]
    res = evaluate(preds, gts, legend_ids=["1", "2"], iou_thr=0.5)
    c1, c2 = res["per_class"]["1"], res["per_class"]["2"]
    assert (c1["tp"], c1["fp"], c1["fn"]) == (1, 1, 1)
    assert c1["precision"] == pytest.approx(0.5) and c1["recall"] == pytest.approx(0.5)
    assert (c2["tp"], c2["fp"], c2["fn"]) == (0, 1, 1)
    assert c2["recall"] == 0.0
    assert res["macro"]["recall"] == pytest.approx(0.25)


def test_evaluate_greedy_by_score():
    gts = [("1", (0, 0, 10, 10))]
    preds = [("1", (2, 0, 12, 10), 0.4), ("1", (0, 0, 10, 10), 0.9)]
    c = evaluate(preds, gts, legend_ids=["1"], iou_thr=0.5)["per_class"]["1"]
    assert (c["tp"], c["fp"], c["fn"]) == (1, 1, 0)


def test_evaluate_class_without_gt_or_preds():
    c = evaluate([], [], legend_ids=["3"], iou_thr=0.5)["per_class"]["3"]
    assert c["precision"] == 0.0 and c["recall"] == 0.0 and c["f1"] == 0.0
