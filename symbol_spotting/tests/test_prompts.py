import json

import pytest

from symbol_spotting.prompts import default_legend_region, load_coco, load_json


def _coco(tmp_path, anns):
    data = {
        "images": [
            {"id": 1, "file_name": "plans/sheet1.jpg", "width": 3000, "height": 2000},
            {"id": 2, "file_name": "sheet2.jpg", "width": 3000, "height": 2000},
        ],
        "categories": [{"id": 1, "name": "legend_item"}, {"id": 2, "name": "object"}],
        "annotations": anns,
    }
    path = tmp_path / "ann.json"
    path.write_text(json.dumps(data))
    return path


def _ann(i, cat, bbox, legend_id, meaning="", image_id=1):
    return {
        "id": i,
        "image_id": image_id,
        "category_id": cat,
        "bbox": bbox,
        "attributes": {"legend_id": legend_id, "meaning": meaning},
    }


def test_load_coco_maps_ids_and_reads_objects(tmp_path):
    path = _coco(
        tmp_path,
        [
            _ann(1, 1, [10, 10, 20, 20], "10", "gfci"),
            _ann(2, 1, [10, 40, 20, 20], "2", "exhaust fan"),
            _ann(3, 2, [500, 500, 20, 20], "2"),
            _ann(4, 2, [800, 500, 20, 20], "10"),
            _ann(5, 1, [10, 10, 20, 20], "1", "other sheet", image_id=2),
        ],
    )
    sheet = load_coco(path, "sheet1.jpg")
    # sorted by int(legend_id): "2" before "10"
    assert [(it.legend_id, it.cls) for it in sheet.items] == [("2", 0), ("10", 1)]
    assert sheet.items[0].bbox == (10, 40, 30, 60)
    assert sheet.items[0].meaning == "exhaust fan"
    assert sorted(o.legend_id for o in sheet.objects) == ["10", "2"]
    assert sheet.legend_region is None


def test_load_coco_unknown_image(tmp_path):
    path = _coco(tmp_path, [_ann(1, 1, [10, 10, 20, 20], "1")])
    with pytest.raises(ValueError, match="nope.jpg"):
        load_coco(path, "nope.jpg")


def test_load_coco_object_without_reference(tmp_path):
    path = _coco(tmp_path, [_ann(1, 1, [10, 10, 20, 20], "1"), _ann(2, 2, [0, 0, 5, 5], "7")])
    with pytest.raises(ValueError, match="legend_id '7'"):
        load_coco(path, "sheet1.jpg")


def test_load_coco_duplicate_legend_id(tmp_path):
    path = _coco(tmp_path, [_ann(1, 1, [10, 10, 20, 20], "1"), _ann(2, 1, [0, 0, 5, 5], "1")])
    with pytest.raises(ValueError, match="duplicate"):
        load_coco(path, "sheet1.jpg")


def test_load_coco_missing_legend_id(tmp_path):
    path = _coco(tmp_path, [_ann(1, 1, [10, 10, 20, 20], "")])
    with pytest.raises(ValueError, match="legend_id"):
        load_coco(path, "sheet1.jpg")


def test_load_json(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(
        json.dumps(
            {
                "image": "sheet1.jpg",
                "legend_region": [0, 0, 100, 100],
                "legend_items": [
                    {"legend_id": "3", "bbox": [1, 2, 3, 4], "meaning": "fan"},
                    {"legend_id": 1, "bbox": [5, 6, 7, 8]},
                ],
            }
        )
    )
    sheet = load_json(path)
    assert sheet.image == "sheet1.jpg"
    assert [(it.legend_id, it.cls) for it in sheet.items] == [("1", 0), ("3", 1)]
    assert sheet.items[1].bbox == (1, 2, 3, 4)
    assert sheet.legend_region == (0, 0, 100, 100)


def test_load_json_bad_bbox(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"legend_items": [{"legend_id": "1", "bbox": [5, 5, 1, 1]}]}))
    with pytest.raises(ValueError, match="bbox"):
        load_json(path)


def test_default_legend_region(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(
        json.dumps(
            {
                "legend_items": [
                    {"legend_id": "1", "bbox": [100, 100, 120, 120]},
                    {"legend_id": "2", "bbox": [100, 200, 130, 220]},
                ]
            }
        )
    )
    sheet = load_json(path)
    assert default_legend_region(sheet.items, margin=40, width=1000, height=1000) == (
        60,
        60,
        170,
        260,
    )
    assert default_legend_region(sheet.items, margin=150, width=200, height=1000) == (
        0,
        0,
        200,
        370,
    )
