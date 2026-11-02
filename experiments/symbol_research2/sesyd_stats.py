"""Статистика и превью SESYD (diagrams, floorplans)."""

import glob, os, sys, collections, json
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None

ROOT = "data/external/sesyd/extracted"
OUT = "outputs/research2/datasets"
res = {}
for kind in ("diagrams", "floorplans"):
    sizes, labels, boxes = [], collections.Counter(), []
    xmls = sorted(glob.glob(f"{ROOT}/{kind}/*/file_*.xml"))
    tiffs = sorted(glob.glob(f"{ROOT}/{kind}/*/file_*.tiff"))
    for t in tiffs[::10]:
        sizes.append(Image.open(t).size)
    for x in xmls:
        for e in ET.parse(x).iter("{*}OSymbol" if False else "gom.std.OSymbol"):
            a = e.attrib
            w = float(a["x1"]) - float(a["x0"])
            h = float(a["y1"]) - float(a["y0"])
            labels[a["label"]] += 1
            boxes.append((a["label"], w, h))
    mx = [max(w, h) for l, w, h in boxes if l != "unspecified"]
    res[kind] = dict(
        n_tiff=len(tiffs),
        n_xml=len(xmls),
        n_symbols=len(boxes),
        n_classes=len(labels),
        labels=dict(labels.most_common()),
        img_size_min=min(sizes),
        img_size_max=max(sizes),
        long_side_pct=[float(np.percentile(mx, p)) for p in (5, 50, 95)],
    )
    print(kind, json.dumps(res[kind], ensure_ascii=False)[:1500])
json.dump(res, open(f"{OUT}/sesyd_stats.json", "w"), ensure_ascii=False, indent=1)


# превью: лист с рамками, уменьшен так, чтобы символ был примерно 60 px
def preview(kind, idx, name):
    d = sorted(glob.glob(f"{ROOT}/{kind}/*/file_*.tiff"))[idx]
    im = Image.open(d).convert("RGB")
    boxes = []
    for e in ET.parse(d[:-5] + ".xml").iter("gom.std.OSymbol"):
        a = e.attrib
        boxes.append((a["label"], *(float(a[k]) for k in ("x0", "y0", "x1", "y1"))))
    med = np.median([max(b[3] - b[1], b[4] - b[2]) for b in boxes])
    s = 60.0 / med
    im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    dr = ImageDraw.Draw(im)
    for l, x0, y0, x1, y1 in boxes:
        dr.rectangle(
            [x0 * s, y0 * s, x1 * s, y1 * s],
            outline=(220, 0, 0) if l != "unspecified" else (0, 120, 220),
            width=1,
        )
    im.save(f"{OUT}/{name}", optimize=True)
    print(name, im.size, "scale", round(s, 3), "med symbol", round(med))


preview("diagrams", 5, "sesyd_diagrams_example.png")
preview("floorplans", 7, "sesyd_floorplans_example.png")
