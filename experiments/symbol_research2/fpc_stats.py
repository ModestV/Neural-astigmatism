"""Статистика и превью FloorPlanCAD (зеркало Voxel51, test split, PNG 1000x1000, рамки)."""

import json, collections, os
import numpy as np
from PIL import Image, ImageDraw

R = "data/external/floorplancad_hf"
OUT = "outputs/research2/datasets"
S = json.load(open(f"{R}/samples.json"))["samples"]
cnt = collections.Counter()
sz = collections.defaultdict(list)
nper = []
for s in S:
    dets = s["ground_truth"]["detections"]
    nper.append(len(dets))
    for d in dets:
        l = d["label"]
        cnt[l] += 1
        b = d["bounding_box"]
        sz[l].append(max(b[2], b[3]) * 1000)  # px при рендере 1000x1000
allsz = np.array([v for k, vs in sz.items() if k not in ("wall", "parking") for v in vs])
out = dict(
    n_images=len(S),
    n_boxes=int(sum(cnt.values())),
    per_class=dict(cnt.most_common()),
    boxes_per_img=[int(min(nper)), float(np.mean(nper)), int(max(nper))],
    thing_long_side_px_pct={str(p): float(np.percentile(allsz, p)) for p in (5, 25, 50, 75, 95)},
    median_long_side_by_class={k: float(np.median(v)) for k, v in sz.items()},
)
print(json.dumps(out, indent=1)[:3000])
json.dump(out, open(f"{OUT}/floorplancad_hf_stats.json", "w"), indent=1)
# превью
rng = np.random.default_rng(1)
for i in rng.choice(len(S), 2, replace=False):
    s = S[i]
    im = Image.open(f"{R}/{s['filepath']}").convert("RGBA")
    bg = Image.new("RGBA", im.size, "white")
    bg.alpha_composite(im)
    im = bg.convert("RGB")
    d = ImageDraw.Draw(im)
    for dd in s["ground_truth"]["detections"]:
        if dd["label"] in ("wall", "parking"):
            continue
        x, y, w, h = dd["bounding_box"]
        d.rectangle(
            [x * 1000, y * 1000, (x + w) * 1000, (y + h) * 1000], outline=(220, 0, 0), width=2
        )
    im.save(f"{OUT}/floorplancad_hf_example_{i}.png", optimize=True)
    print(i, s["filepath"], im.size)
