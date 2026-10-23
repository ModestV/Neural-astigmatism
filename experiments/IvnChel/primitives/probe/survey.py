"""Обзор векторного содержимого PDF-листов."""
import sys, collections, pathlib
import pymupdf

for path in sorted(pathlib.Path(sys.argv[1]).glob("*.pdf")):
    doc = pymupdf.open(path)
    for page in doc:
        dr = page.get_drawings()
        items = collections.Counter(it[0] for d in dr for it in d["items"])
        types = collections.Counter(d["type"] for d in dr)
        n_items = sum(len(d["items"]) for d in dr)
        words = page.get_text("words")
        imgs = page.get_images()
        layers = {d.get("layer") for d in dr}
        widths = collections.Counter(round(d.get("width") or 0, 2) for d in dr).most_common(4)
        xobj = page.get_xobjects()
        print(f"{path.stem:24} p{page.number} rot={page.rotation:3} rect={tuple(round(v) for v in page.rect)} "
              f"paths={len(dr):6} items={n_items:6} {dict(items)} types={dict(types)} "
              f"words={len(words)} images={len(imgs)} xobj={len(xobj)} layers={len(layers)} widths={widths}")
