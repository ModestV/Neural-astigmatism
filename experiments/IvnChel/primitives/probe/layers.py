import sys, collections, pathlib
import pymupdf
for path in sorted(pathlib.Path(sys.argv[1]).glob("*.pdf")):
    doc = pymupdf.open(path); page = doc[0]
    dr = page.get_drawings()
    lay = collections.Counter(d.get("layer") for d in dr).most_common(12)
    imgs = []
    for info in page.get_image_info():
        b = pymupdf.Rect(info["bbox"]); imgs.append((info["width"], info["height"], round(b.get_area() / page.rect.get_area(), 3)))
    print(path.stem, "\n  layers:", lay, "\n  images (w,h,доля листа):", imgs[:6])
