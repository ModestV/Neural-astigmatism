"""Статистика и превью Digitize-PID (YOLO-разметка, 32 класса)."""

import glob, os, json, collections
import numpy as np
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None

R = "data/external/digitize_pid/DigitizePID_Dataset"
OUT = "outputs/research2/datasets"
sizes = collections.Counter()
cls = collections.Counter()
wh = []
per_img = []
stats = {}
for split in ("train", "val"):
    imgs = sorted(glob.glob(f"{R}/images/{split}/*.jpg"))
    stats[split] = len(imgs)
    for p in imgs:
        with Image.open(p) as im:
            W, H = im.size
        sizes[(W, H)] += 1
        lp = p.replace("images", "labels")[:-4] + ".txt"
        n = 0
        for ln in open(lp):
            c, x, y, w, h = ln.split()
            cls[int(c)] += 1
            wh.append((w_ := float(w) * W, float(h) * H))
            n += 1
        per_img.append(n)
wh = np.array(wh)
long = wh.max(1)
out = dict(
    images=stats,
    sizes={f"{k[0]}x{k[1]}": v for k, v in sizes.most_common(5)},
    n_boxes=int(len(wh)),
    n_classes=len(cls),
    per_class=dict(sorted(cls.items())),
    boxes_per_img=[int(np.min(per_img)), float(np.mean(per_img)), int(np.max(per_img))],
    long_side_px_pct={str(p): float(np.percentile(long, p)) for p in (1, 5, 25, 50, 75, 95, 99)},
)
print(json.dumps(out, indent=1))
json.dump(out, open(f"{OUT}/digitize_pid_stats.json", "w"), indent=1)

# превью: уменьшенный лист целиком и кроп 1500x1000 в натуральном масштабе с рамками
p = sorted(glob.glob(f"{R}/images/train/*.jpg"))[3]
im = Image.open(p).convert("RGB")
W, H = im.size
bx = [tuple(map(float, l.split()[1:])) for l in open(p.replace("images", "labels")[:-4] + ".txt")]
cl = [int(l.split()[0]) for l in open(p.replace("images", "labels")[:-4] + ".txt")]
d = ImageDraw.Draw(im)
for (x, y, w, h), c in zip(bx, cl):
    d.rectangle(
        [(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H],
        outline=(220, 0, 0),
        width=4,
    )
im.resize((W // 4, H // 4), Image.LANCZOS).save(f"{OUT}/digitize_pid_full_boxes.png", optimize=True)
cx, cy = int(bx[len(bx) // 2][0] * W) - 750, int(bx[len(bx) // 2][1] * H) - 500
cx = max(0, min(W - 1500, cx))
cy = max(0, min(H - 1000, cy))
im.crop((cx, cy, cx + 1500, cy + 1000)).save(f"{OUT}/digitize_pid_crop_native.png", optimize=True)
print(p, W, H)

# нормализация фона (серый ~204 -> белый) и масштаб 0.6: символы 30-80 px как на наших листах
a = np.asarray(Image.open(p).convert("L"), dtype=np.float32)
a = np.clip(a / 204.0 * 255.0, 0, 255).astype(np.uint8)
n = Image.fromarray(a).resize((int(W * 0.6), int(H * 0.6)), Image.LANCZOS)
cx6, cy6 = int(cx * 0.6), int(cy * 0.6)
n.crop((cx6, cy6, cx6 + 1500, cy6 + 1000)).save(
    f"{OUT}/digitize_pid_crop_scale06_normalized.png", optimize=True
)
