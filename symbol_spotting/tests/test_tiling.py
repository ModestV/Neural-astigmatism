import numpy as np

from symbol_spotting.tiling import (
    box_iou,
    centers_in_region,
    drop_edge_boxes,
    make_tiles,
    nms_per_class,
)


def test_make_tiles_covers_sheet_with_overlap():
    tiles = make_tiles(1500, 700, tile=640, overlap=0.25)
    xs = sorted({t[0] for t in tiles})
    ys = sorted({t[1] for t in tiles})
    assert xs[0] == 0 and ys[0] == 0
    assert max(t[2] for t in tiles) == 1500
    assert max(t[3] for t in tiles) == 700
    assert all(t[2] - t[0] == 640 and t[3] - t[1] == 640 for t in tiles)
    # step is tile * (1 - overlap) = 480, the last tile is snapped to the border
    assert xs == [0, 480, 860]
    assert ys == [0, 60]


def test_make_tiles_small_sheet_gives_one_clipped_tile():
    assert make_tiles(300, 200, tile=640, overlap=0.25) == [(0, 0, 300, 200)]


def test_box_iou():
    a = np.array([[0, 0, 10, 10]], dtype=float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], dtype=float)
    iou = box_iou(a, b)
    assert iou.shape == (1, 3)
    np.testing.assert_allclose(iou[0], [1.0, 50 / 150, 0.0])


def test_nms_per_class_keeps_overlaps_of_different_classes():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [0, 0, 10, 10]], dtype=float)
    scores = np.array([0.9, 0.8, 0.7])
    cls = np.array([0, 0, 1])
    keep = nms_per_class(boxes, scores, cls, iou=0.5)
    assert sorted(keep.tolist()) == [0, 2]


def test_nms_per_class_empty():
    keep = nms_per_class(np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int), iou=0.5)
    assert keep.size == 0


def test_drop_edge_boxes_only_on_inner_edges():
    tile = (480, 0, 1120, 640)  # left and bottom edges are inner, top edge is the sheet border
    boxes = np.array(
        [
            [480, 100, 520, 140],  # touches inner left edge: dropped
            [600, 0, 640, 30],  # touches sheet top border: kept
            [700, 300, 740, 340],  # inside: kept
            [700, 610, 740, 640],  # touches inner bottom edge: dropped
        ],
        dtype=float,
    )
    mask = drop_edge_boxes(boxes, tile, sheet_w=2000, sheet_h=1000, margin=2)
    assert mask.tolist() == [False, True, True, False]


def test_centers_in_region():
    boxes = np.array([[0, 0, 10, 10], [90, 90, 120, 120]], dtype=float)
    mask = centers_in_region(boxes, (0, 0, 100, 100))
    assert mask.tolist() == [True, False]
