import pytest

pytest.importorskip("pymupdf")

from symbol_spotting.prompts import GtObject, LegendItem, SheetPrompts  # noqa: E402
from symbol_spotting.spot_pdf import one_per_symbol, padded, scale_sheet  # noqa: E402


def test_scale_sheet_scales_every_box():
    sheet = SheetPrompts(
        "a.png",
        [LegendItem("1", (10, 20, 30, 40), cls=0)],
        [GtObject("1", (100, 100, 110, 120))],
        legend_region=(0, 0, 50, 50),
    )
    s = scale_sheet(sheet, 2.0)
    assert s.items[0].bbox == (20, 40, 60, 80) and s.items[0].cls == 0
    assert s.objects[0].bbox == (200, 200, 220, 240)
    assert s.legend_region == (0, 0, 100, 100)
    assert sheet.items[0].bbox == (10, 20, 30, 40)  # original untouched


def test_one_per_symbol_keeps_best_class():
    dets = [
        {"legend_id": "3", "bbox": [0, 0, 10, 10], "score": 0.6},
        {"legend_id": "4", "bbox": [1, 0, 11, 10], "score": 0.8},
        {"legend_id": "3", "bbox": [50, 50, 60, 60], "score": 0.3},
    ]
    kept = one_per_symbol(dets)
    assert sorted(d["score"] for d in kept) == [0.3, 0.8]
    assert one_per_symbol([]) == []


def test_padded():
    assert padded((10, 10, 20, 30), 0.1) == pytest.approx((9, 8, 21, 32))
