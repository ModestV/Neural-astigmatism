"""Перенос рамок CVAT на страницу PDF и статистика примитивов внутри рамок."""
import json, sys, collections, pathlib, statistics
import pymupdf

ANN = pathlib.Path(__file__).resolve().parents[4] / "datasets/labeled-dataset/annotations"
PDF = pathlib.Path(sys.argv[1]); OUT = pathlib.Path(sys.argv[2]); OUT.mkdir(exist_ok=True)
K = 200 / 72  # CVAT-растр 200 dpi

def item_rect(it):
    if it[0] == "re": return pymupdf.Rect(it[1])
    if it[0] == "qu": return it[1].rect
    pts = [p for p in it[1:] if isinstance(p, pymupdf.Point)]
    return pymupdf.Rect(min(p.x for p in pts), min(p.y for p in pts), max(p.x for p in pts), max(p.y for p in pts))

def load():
    for f in ["pdf_part1.json", "pdf_part2.json", "pdf_part3.json"]:
        d = json.load(open(ANN / f))
        cat = {c["id"]: c["name"] for c in d["categories"]}
        for im in d["images"]:
            stem = im["file_name"].split("000000000")[0].replace("[1]", "")
            boxes = [(cat[a["category_id"]], a["bbox"], a["attributes"].get("legend_id")) for a in d["annotations"] if a["image_id"] == im["id"]]
            if boxes: yield stem, boxes

for stem, boxes in load():
    page = pymupdf.open(PDF / f"{stem}.pdf")[0]
    items = []  # (rect_unrot, path_idx, layer, item)
    for pi, d in enumerate(page.get_drawings()):
        for it in d["items"]:
            items.append((item_rect(it), pi, d.get("layer") or "", it, d))
    words = page.get_text("words")
    stats = collections.defaultdict(list)
    for k, (cls, (x, y, w, h), lid) in enumerate(boxes):
        r = pymupdf.Rect(x / K, y / K, (x + w) / K, (y + h) / K) * page.derotation_matrix
        r.normalize()
        pad = r + (-1, -1, 1, 1)
        inside = [t for t in items if t[0] in pad]                     # целиком внутри рамки (+1pt)
        cross = [t for t in items if t[0].intersects(r) and t[0] not in pad]  # торчат наружу
        nwords = sum(1 for wd in words if pymupdf.Rect(wd[:4]).intersects(r))
        lays = collections.Counter(t[2] for t in inside)
        stats[cls].append((len(inside), len(cross), nwords, len({t[1] for t in inside}), lays.most_common(1)[0][0] if lays else "-"))
        # картинки: растр вокруг рамки и рендер только примитивов «внутри»
        if k < 400 and (cls == "legend_item" or k % 15 == 0):
            big = r + (-r.width, -r.height, r.width, r.height)
            pix = page.get_pixmap(dpi=400, clip=(big * page.rotation_matrix).normalize())
            pix.save(OUT / f"{stem}_{cls}_{lid}_{k}_raster.png")
            doc2 = pymupdf.open(); p2 = doc2.new_page(width=big.width, height=big.height)
            sh = p2.new_shape(); m = pymupdf.Matrix(1, 0, 0, 1, -big.x0, -big.y0)
            for rect, pi, lay, it, d in inside:
                if it[0] == "l": sh.draw_line(it[1] * m, it[2] * m)
                elif it[0] == "c": sh.draw_bezier(it[1] * m, it[2] * m, it[3] * m, it[4] * m)
                elif it[0] == "re": sh.draw_rect(it[1] * m)
                elif it[0] == "qu": sh.draw_quad(it[1] * m)
                sh.finish(color=(0, 0, 0), width=max(d.get("width") or 0.3, 0.3), fill=d.get("fill") if d["type"] != "s" else None)
            for rect, pi, lay, it, d in cross:
                if it[0] == "l": sh.draw_line(it[1] * m, it[2] * m)
                elif it[0] == "c": sh.draw_bezier(it[1] * m, it[2] * m, it[3] * m, it[4] * m)
                elif it[0] == "re": sh.draw_rect(it[1] * m)
                elif it[0] == "qu": sh.draw_quad(it[1] * m)
                sh.finish(color=(1, 0, 0), width=0.3)
            sh.draw_rect(r * m); sh.finish(color=(0, 0.5, 1), width=0.2, dashes="[1] 0")
            sh.commit(); p2.set_rotation(page.rotation)
            p2.get_pixmap(dpi=400).save(OUT / f"{stem}_{cls}_{lid}_{k}_prims.png")
    for cls, v in stats.items():
        ins = [a for a, *_ in v]; cr = [b for _, b, *_ in v]
        print(f"{stem:22} {cls:12} n={len(v):4} внутри: медиана {statistics.median(ins):5.0f}, пустых {sum(i == 0 for i in ins):3} | "
              f"торчащих наружу: медиана {statistics.median(cr):4.0f} | с текстом {sum(1 for *_, nw, _, _ in [(0, *t[1:]) for t in v] if nw):3} | "
              f"путей внутри медиана {statistics.median([t[3] for t in v]):3.0f} | слои: {collections.Counter(t[4] for t in v).most_common(3)}")
