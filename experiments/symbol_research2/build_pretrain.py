"""Датасет предобучения модели P (YOLO11n на абстрактных технических чертежах).

Источники (только data/external, листы data/real/supertest не читаются: все чтения идут через
ext(), который отвергает пути вне data/external):
  A  Dataset-P&ID (500 листов, 32 класса pid_<k>): масштаб ~0.6, фон растянут к белому, тайлы 640
     с перекрытием 160. Обучение: 400 листов train, валидация: 100 листов val.
  B  SESYD (схемы diagrams и планы floorplans): масштаб ~0.22, классы sesyd_<имя>. Валидация:
     последний из десяти каталогов каждого набора.
  C  Процедурные символы proc_<k> (proc_symbols.py) на фонах A, B и FloorPlanCAD (бинаризованный,
     только как фон), вклейка через synth_aug.augment_symbol_v2, сетки, штриховка, помехи-текст.

Фоны C: Dataset-P&ID и SESYD с залитыми белым рамками символов (нет неразмеченных символов),
FloorPlanCAD как есть (рамки не заливаются, это фон-помеха). Фоны и валидации берутся из
непересекающихся частей (train и val листов P&ID, каталог 10 SESYD, хвост FloorPlanCAD).

Запуск:  .venv/bin/python build_pretrain.py [--scale 1.0] [--workers 6]
Результат: outputs/research2/pretrain_data/{images,labels}/{train,val}, data.yaml, val_A/B/C.txt,
stats.json, examples/.
"""

from __future__ import annotations

import argparse
import binascii
import json
import random
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
EXT = (ROOT / "data" / "external").resolve()
OUT = ROOT / "outputs" / "research2" / "pretrain_data"
WORK = ROOT / "outputs" / "research2" / "pretrain_work"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "symbol_research"))
import proc_symbols as ps  # noqa: E402
import synth_aug  # noqa: E402  (не импортирует common и не читает данные)

Image.MAX_IMAGE_PIXELS = None
Box5 = tuple[int, float, float, float, float]

# ------------------------------------------------------------------ параметры
TILE = 640
OVERLAP = 160
PNG_COMPRESSION = 1

PID_SCALE = 0.6
PID_SCALE_JITTER = (0.92, 1.1)  # множитель масштаба листа
PID_TRAIN_PER_SHEET = 12  # тайлов с рамками на лист
PID_TRAIN_EMPTY = 0.6  # вероятность добавить тайл без рамок (шрифт, таблицы, чистые линии)
PID_VAL_PER_SHEET = 3
PID_BG_PER_SHEET = (3, 2)  # фоны для C: train, val на лист
PID_LEVEL_LO = 0.15  # нижний уровень растяжения (доля яркости фона)
BOX_WHITEN_PAD = 2

SESYD_SCALE = (0.2, 0.26)
SESYD_VAL_FOLDER = "10"
SESYD_BIG = 800  # если масштабированная сторона больше, возможен второй тайл
SESYD_P_SECOND = 0.5
SESYD_WINDOW_TRIES = 12
SESYD_BG_EVERY = 5  # каждое n-е изображение дает фон для C
SESYD_MIN_BOX = 6.0
SESYD_VAL_STRIDE = 3  # в валидацию берется каждое третье изображение каталога val

FPC_SCALE = (0.64, 0.9)
FPC_BG_TRAIN, FPC_BG_VAL = 400, 60
FPC_ALPHA_THR = 30

BG_MAX_INK = 0.2
BG_MIN_INK = 0.003
BG_TRIES = 40

N_C_TRAIN, N_C_VAL = 8000, 270
C_CHUNK = 100
C_BANK_PER_CLASS = 6
N_SYM_RANGE = (4, 20)
P_EMPTY_BG = 0.12
P_GRID = 0.25
P_TEXT = 0.4
P_ADJACENT = 0.2
P_NO_SYMBOLS = 0.03
P_ERASE_UNDER = 0.5  # вклейка с очисткой фона под символом (разрыв линии) вместо np.minimum
TEXT_FRAG_W, TEXT_FRAG_H = (100, 260), (24, 60)
TEXT_INK = (0.04, 0.25)
PLACE_TRIES = 25
SEED = 20261022
CONTACT_LONG_SIDE = 72


def ext(p: Path | str) -> Path:
    """Путь внутри data/external (иначе ошибка): гарантия, что наши данные не читаются."""
    q = Path(p).resolve()
    assert str(q).startswith(str(EXT) + "/"), f"чтение вне data/external запрещено: {q}"
    return q


def seed_of(*parts) -> int:
    return binascii.crc32("|".join(map(str, parts)).encode()) ^ SEED


# ------------------------------------------------------------------ общие функции


def tile_origins(size: int, tile: int = TILE, overlap: int = OVERLAP) -> list[int]:
    if size <= tile:
        return [0]
    xs = list(range(0, size - tile, tile - overlap))
    xs.append(size - tile)
    return xs


def crop_tile(g: np.ndarray, x0: int, y0: int) -> np.ndarray:
    """Окно TILE x TILE с белым добиванием; x0, y0 могут быть отрицательными."""
    h, w = g.shape
    out = np.full((TILE, TILE), 255, np.uint8)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x0 + TILE), min(h, y0 + TILE)
    if xb > xa and yb > ya:
        out[ya - y0 : yb - y0, xa - x0 : xb - x0] = g[ya:yb, xa:xb]
    return out


def boxes_in_tile(boxes: list[Box5], x0: int, y0: int, eps: float = 1.0) -> tuple[list[Box5], int]:
    """Рамки целиком внутри окна (в координатах тайла) и число разрезанных границей."""
    inside: list[Box5] = []
    cut = 0
    for c, x, y, w, h in boxes:
        if (
            x >= x0 - eps
            and y >= y0 - eps
            and x + w <= x0 + TILE + eps
            and y + h <= y0 + TILE + eps
        ):
            inside.append((c, x - x0, y - y0, w, h))
        elif x < x0 + TILE and x + w > x0 and y < y0 + TILE and y + h > y0:
            cut += 1
    return inside, cut


def write_sample(root: Path, split: str, name: str, img: np.ndarray, boxes: list[Box5]) -> None:
    (root / "images" / split).mkdir(parents=True, exist_ok=True)
    (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(root / "images" / split / f"{name}.png"),
        img,
        [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION],
    )
    lines = []
    for c, x, y, w, h in boxes:
        x1, y1, x2, y2 = max(0.0, x), max(0.0, y), min(float(TILE), x + w), min(float(TILE), y + h)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        lines.append(
            f"{c} {(x1 + x2) / 2 / TILE:.6f} {(y1 + y2) / 2 / TILE:.6f} "
            f"{(x2 - x1) / TILE:.6f} {(y2 - y1) / TILE:.6f}"
        )
    (root / "labels" / split / f"{name}.txt").write_text("\n".join(lines))


def ink_frac(a: np.ndarray) -> float:
    return float((a < 128).mean())


def random_window(
    g: np.ndarray, rng: random.Random, lo: float = BG_MIN_INK, hi: float = BG_MAX_INK
) -> np.ndarray | None:
    h, w = g.shape
    for _ in range(BG_TRIES):
        x = rng.randint(min(0, w - TILE), max(0, w - TILE))
        y = rng.randint(min(0, h - TILE), max(0, h - TILE))
        t = crop_tile(g, x, y)
        if lo < ink_frac(t) < hi:
            return t
    return None


# ------------------------------------------------------------------ A: Dataset-P&ID


def pid_sheet(args: tuple) -> dict:
    """Один лист: тайлы A на диск, фоны для C возвращаются массивами."""
    root, split, name = args
    rng = random.Random(seed_of("pid", split, name))
    d = ext(EXT / "digitize_pid" / "DigitizePID_Dataset")
    g0 = cv2.imread(str(ext(d / "images" / split / f"{name}.jpg")), cv2.IMREAD_GRAYSCALE)
    H0, W0 = g0.shape
    sc = PID_SCALE * rng.uniform(*PID_SCALE_JITTER)
    g = cv2.resize(g0, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    del g0
    hist = np.bincount(g[::4, ::4].ravel(), minlength=256)
    bg = max(int(hist[100:].argmax()) + 100, 150)  # серый фон листа (около 204)
    lo = PID_LEVEL_LO * bg
    g = np.clip((g.astype(np.float32) - lo) * 255.0 / (bg - lo), 0, 255).astype(np.uint8)
    H, W = g.shape
    boxes: list[Box5] = []
    for ln in ext(d / "labels" / split / f"{name}.txt").read_text().split("\n"):
        if not ln.strip():
            continue
        c, cx, cy, w, h = ln.split()
        w, h = float(w) * W, float(h) * H
        boxes.append((int(c), float(cx) * W - w / 2, float(cy) * H - h / 2, w, h))
    cand_full, cand_empty = [], []
    for y0 in tile_origins(H):
        for x0 in tile_origins(W):
            inside, cut = boxes_in_tile(boxes, x0, y0)
            (cand_full if inside else cand_empty).append((x0, y0, inside))
    rng.shuffle(cand_full)
    rng.shuffle(cand_empty)
    n_full = PID_TRAIN_PER_SHEET if split == "train" else PID_VAL_PER_SHEET
    chosen = cand_full[:n_full]
    if split == "train" and cand_empty and rng.random() < PID_TRAIN_EMPTY:
        chosen.append(cand_empty[0])
    counts = np.zeros(32, int)
    nb = 0
    for x0, y0, inside in chosen:
        write_sample(
            root,
            "train" if split == "train" else "val",
            f"A_{name}_{x0}_{y0}",
            crop_tile(g, x0, y0),
            inside,
        )
        for b in inside:
            counts[b[0]] += 1
        nb += len(inside)
    # фоны для C: рамки символов залиты белым
    for _, x, y, w, h in boxes:
        p = BOX_WHITEN_PAD
        g[max(0, int(y) - p) : int(y + h) + p + 1, max(0, int(x) - p) : int(x + w) + p + 1] = 255
    n_bg = PID_BG_PER_SHEET[0 if split == "train" else 1]
    bgs = [t for _ in range(n_bg) if (t := random_window(g, rng)) is not None]
    return dict(split=split, tiles=len(chosen), boxes=nb, counts=counts, bgs=bgs)


# ------------------------------------------------------------------ B: SESYD


def sesyd_boxes(xml: Path) -> list[tuple[str, float, float, float, float]]:
    out = []
    for e in ET.parse(ext(xml)).iter("gom.std.OSymbol"):
        a = e.attrib
        out.append((a["label"], float(a["x0"]), float(a["y0"]), float(a["x1"]), float(a["y1"])))
    return out


def sesyd_files() -> list[tuple[str, str, Path]]:
    """(kind, split, путь к tiff): diagrams и floorplans, val = каталог SESYD_VAL_FOLDER."""
    out = []
    for kind in ("diagrams", "floorplans"):
        base = EXT / "sesyd" / "extracted" / kind
        for d in sorted(base.glob(f"{kind}21-*" if kind == "diagrams" else f"{kind}16-*")):
            split = "val" if d.name.endswith(SESYD_VAL_FOLDER) else "train"
            out += [(kind, split, p) for p in sorted(d.glob("file_*.tiff"))]
    return out


def sesyd_item(args: tuple) -> dict:
    root, kind, split, path, names, want_bg = args
    rng = random.Random(seed_of("sesyd", path))
    idx = {n: i for i, n in enumerate(names)}
    syms = sesyd_boxes(Path(path).with_suffix(".xml"))
    g0 = np.array(Image.open(ext(path)).convert("L"))
    sc = rng.uniform(*SESYD_SCALE)
    g = cv2.resize(g0, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    boxes = [
        (idx[f"sesyd_{lb}"], x0 * sc, y0 * sc, (x1 - x0) * sc, (y1 - y0) * sc)
        for lb, x0, y0, x1, y1 in syms
    ]
    boxes = [b for b in boxes if b[3] >= SESYD_MIN_BOX and b[4] >= SESYD_MIN_BOX]
    H, W = g.shape
    n_win = 1 + int(max(H, W) > SESYD_BIG and rng.random() < SESYD_P_SECOND)
    stem = Path(path).parent.name + "_" + Path(path).stem
    counts = np.zeros(len(names), int)
    nt = nb = 0
    for j in range(n_win):
        best = None
        for _ in range(SESYD_WINDOW_TRIES):
            x0 = rng.randint(min(0, W - TILE), max(0, W - TILE))
            y0 = rng.randint(min(0, H - TILE), max(0, H - TILE))
            inside, cut = boxes_in_tile(boxes, x0, y0)
            key = (cut, -len(inside))
            if best is None or key < best[0]:
                best = (key, x0, y0, inside)
        _, x0, y0, inside = best
        if not inside and rng.random() < 0.8:
            continue
        write_sample(root, split, f"B_{kind[:3]}_{stem}_{j}", crop_tile(g, x0, y0), inside)
        nt += 1
        nb += len(inside)
        for b in inside:
            counts[b[0]] += 1
    bgs = []
    if want_bg:
        for _, x, y, w, h in boxes:
            g[
                max(0, int(y) - BOX_WHITEN_PAD) : int(y + h) + BOX_WHITEN_PAD + 1,
                max(0, int(x) - BOX_WHITEN_PAD) : int(x + w) + BOX_WHITEN_PAD + 1,
            ] = 255
        if (t := random_window(g, rng, 0.003, BG_MAX_INK)) is not None:
            bgs.append(t)
    return dict(split=split, kind=kind, tiles=nt, boxes=nb, counts=counts, bgs=bgs)


# ------------------------------------------------------------------ фоны FloorPlanCAD


def fpc_bg(path: str) -> np.ndarray | None:
    rng = random.Random(seed_of("fpc", path))
    a = np.array(Image.open(ext(path)).convert("RGBA"))
    ink = (a[..., 3] > FPC_ALPHA_THR).astype(np.uint8)
    ink = cv2.dilate(ink, np.ones((2, 2), np.uint8))
    g = np.where(ink > 0, 0, 255).astype(np.uint8)
    sc = rng.uniform(*FPC_SCALE)
    g = cv2.resize(g, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    g = np.clip(g.astype(np.float32) * 1.15 - 20, 0, 255).astype(np.uint8)  # линии темнее
    return random_window(g, rng, 0.002, BG_MAX_INK)


# ------------------------------------------------------------------ C: процедурные символы

_CTX: dict = {}


def _c_init(bg_path: str, bank: dict, n_bg: dict) -> None:
    _CTX["bg"] = np.load(bg_path, mmap_mode="r")
    _CTX["n_bg"] = n_bg
    _CTX["bank"] = bank
    _CTX["pen"] = synth_aug.PenBank()


def random_lines_tile(rng: random.Random) -> np.ndarray:
    """Почти пустой белый тайл с несколькими линиями и прямоугольниками."""
    t = np.full((TILE, TILE), 255, np.uint8)
    for _ in range(rng.randrange(0, 7)):
        th = rng.choice([1, 2, 2, 3])
        kind = rng.random()
        if kind < 0.5:
            if rng.random() < 0.5:
                y = rng.randrange(0, TILE)
                cv2.line(t, (rng.randrange(0, 200), y), (rng.randrange(300, TILE), y), 0, th)
            else:
                x = rng.randrange(0, TILE)
                cv2.line(t, (x, rng.randrange(0, 200)), (x, rng.randrange(300, TILE)), 0, th)
        elif kind < 0.8:
            x, y = rng.randrange(0, 500), rng.randrange(0, 500)
            cv2.rectangle(
                t, (x, y), (x + rng.randrange(40, 300), y + rng.randrange(30, 250)), 0, th
            )
        else:
            cv2.line(
                t,
                (rng.randrange(0, TILE), rng.randrange(0, TILE)),
                (rng.randrange(0, TILE), rng.randrange(0, TILE)),
                0,
                th,
            )
    return t


def _bg_range(split: str) -> tuple[int, int]:
    n = _CTX["n_bg"]
    return (0, n["train"]) if split == "train" else (n["train"], n["train"] + n["val"])


def c_background(rng: random.Random, split: str) -> np.ndarray:
    if rng.random() < P_EMPTY_BG:
        return random_lines_tile(rng)
    a, b = _bg_range(split)
    t = np.array(_CTX["bg"][rng.randrange(a, b)])
    t = np.rot90(t, rng.randrange(4)).copy()
    return t


def c_text_fragment(rng: random.Random, split: str) -> np.ndarray | None:
    a, b = _bg_range(split)
    for _ in range(BG_TRIES):
        g = _CTX["bg"][rng.randrange(a, b)]
        fw, fh = rng.randrange(*TEXT_FRAG_W), rng.randrange(*TEXT_FRAG_H)
        x, y = rng.randrange(0, TILE - fw), rng.randrange(0, TILE - fh)
        t = np.array(g[y : y + fh, x : x + fw])
        if TEXT_INK[0] < ink_frac(t) < TEXT_INK[1]:
            return t
    return None


def _overlap(r, rects, gap: int) -> bool:
    return any(
        r[0] < q[2] + gap and r[2] + gap > q[0] and r[1] < q[3] + gap and r[3] + gap > q[1]
        for q in rects
    )


def c_tile(
    rng: random.Random, split: str, queue: list[int], off: int
) -> tuple[np.ndarray, list[Box5]]:
    bank, pen = _CTX["bank"], _CTX["pen"]
    bg = c_background(rng, split)
    if rng.random() < P_GRID:
        synth_aug.add_grid(bg, rng)
    if rng.random() < synth_aug.P_HATCH:
        synth_aug.add_hatch(bg, rng)
    if rng.random() < P_TEXT:
        for _ in range(rng.randint(1, 3)):
            fr = c_text_fragment(rng, split)
            if fr is None:
                continue
            fh, fw = fr.shape
            x, y = rng.randrange(0, TILE - fw), rng.randrange(0, TILE - fh)
            reg = bg[y : y + fh, x : x + fw]
            np.minimum(reg, fr, out=reg)
    rects: list[tuple[int, int, int, int]] = []
    boxes: list[Box5] = []

    def place(sym: np.ndarray, near: bool):
        h, w = sym.shape
        for _ in range(PLACE_TRIES):
            if near and rects:
                q = rng.choice(rects)
                gap = rng.randrange(2, 12)
                side = rng.randrange(4)
                if side == 0:
                    x, y = q[2] + gap, q[1] + rng.randrange(-h // 2, h // 2)
                elif side == 1:
                    x, y = q[0] - gap - w, q[1] + rng.randrange(-h // 2, h // 2)
                elif side == 2:
                    x, y = q[0] + rng.randrange(-w // 2, w // 2), q[3] + gap
                else:
                    x, y = q[0] + rng.randrange(-w // 2, w // 2), q[1] - gap - h
            else:
                if w > TILE - 4 or h > TILE - 4:
                    return None
                x, y = rng.randrange(2, TILE - w - 2), rng.randrange(2, TILE - h - 2)
            if x < 1 or y < 1 or x + w > TILE - 1 or y + h > TILE - 1:
                continue
            r = (x, y, x + w, y + h)
            if not _overlap(r, rects, 2):
                return r
        return None

    n = 0 if rng.random() < P_NO_SYMBOLS else rng.randint(*N_SYM_RANGE)
    for _ in range(n):
        if not queue:
            queue.extend(rng.sample(range(ps.N_CLASSES), ps.N_CLASSES))
        k = queue.pop()
        sym = synth_aug.augment_symbol_v2(rng.choice(bank[k]), rng, pen)
        if sym is None:
            continue
        r = place(sym, rng.random() < P_ADJACENT)
        if r is None:
            queue.append(k)
            continue
        reg = bg[r[1] : r[3], r[0] : r[2]]
        if rng.random() < P_ERASE_UNDER:
            reg[:] = 255
        np.minimum(reg, sym, out=reg)
        rects.append(r)
        boxes.append((off + k, float(r[0]), float(r[1]), float(r[2] - r[0]), float(r[3] - r[1])))
    return bg, boxes


def c_chunk(args: tuple) -> dict:
    root, split, cid, n, off = args
    rng = random.Random(seed_of("proc", split, cid))
    queue: list[int] = []
    nb = 0
    for i in range(n):
        img, boxes = c_tile(rng, split, queue, off)
        write_sample(root, split, f"C_{cid:04d}_{i:03d}", img, boxes)
        nb += len(boxes)
    return dict(split=split, tiles=n, boxes=nb)


# ------------------------------------------------------------------ сборка


def sesyd_names() -> list[str]:
    labels: set[str] = set()
    for _, _, p in sesyd_files():
        labels |= {b[0] for b in sesyd_boxes(p.with_suffix(".xml"))}
    return [f"sesyd_{n}" for n in sorted(labels)]


def write_yaml(root: Path, names: list[str]) -> None:
    lines = [f"path: {root}", "train: images/train", "val: images/val", "names:"]
    lines += [f"  {i}: '{n}'" for i, n in enumerate(names)]
    (root / "data.yaml").write_text("\n".join(lines) + "\n")


def draw_examples(root: Path, names: list[str], bank: dict) -> list[str]:
    ex = root / "examples"
    ex.mkdir(exist_ok=True)
    rng = random.Random(SEED)
    out = []
    for src in "ABC":
        files = sorted((root / "images" / "train").glob(f"{src}_*.png"))
        good = [
            f for f in files if (root / "labels" / "train" / f"{f.stem}.txt").read_text().strip()
        ]
        for f in rng.sample(good, 4):
            img = cv2.cvtColor(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR)
            for ln in (root / "labels" / "train" / f"{f.stem}.txt").read_text().split("\n"):
                c, cx, cy, w, h = ln.split()
                x1, y1 = (
                    int((float(cx) - float(w) / 2) * TILE),
                    int((float(cy) - float(h) / 2) * TILE),
                )
                x2, y2 = (
                    int((float(cx) + float(w) / 2) * TILE),
                    int((float(cy) + float(h) / 2) * TILE),
                )
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 1)
                cv2.putText(
                    img,
                    names[int(c)],
                    (x1, max(10, y1 - 2)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (200, 0, 0),
                    1,
                )
            p = ex / f"tile_{f.stem}.png"
            cv2.imwrite(str(p), img)
            out.append(str(p))
    cell = 150
    rows, cols = 6, 10
    sheet = np.full((rows * cell, cols * cell), 255, np.uint8)
    for k in range(rows * cols):
        im = ps.render(ps.spec_for(k), CONTACT_LONG_SIDE, rng)
        r, c = divmod(k, cols)
        h, w = im.shape
        sheet[r * cell + 8 : r * cell + 8 + h, c * cell + 8 : c * cell + 8 + w] = im
        cv2.putText(
            sheet,
            ps.class_name(k),
            (c * cell + 8, r * cell + cell - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            0,
            1,
        )
    p = ex / "proc_contact_sheet_0-59.png"
    cv2.imwrite(str(p), sheet)
    out.append(str(p))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0, help="доля объема (отладка)")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    if OUT.exists():
        shutil.rmtree(OUT)
    if WORK.exists():
        shutil.rmtree(WORK)
    OUT.mkdir(parents=True)
    WORK.mkdir(parents=True)

    pid_names = [f"pid_{k}" for k in range(32)]
    sy_names = sesyd_names()
    proc_names = ps.class_names()
    names = pid_names + sy_names + proc_names
    off_sy, off_pc = len(pid_names), len(pid_names) + len(sy_names)
    print(
        f"классов: {len(names)} (pid 32, sesyd {len(sy_names)}, proc {len(proc_names)})", flush=True
    )

    d = EXT / "digitize_pid" / "DigitizePID_Dataset" / "images"
    pid_jobs = [
        (OUT, sp, p.stem) for sp in ("train", "val") for p in sorted((d / sp).glob("*.jpg"))
    ]
    sy_all = [
        t for i, t in enumerate(sesyd_files()) if t[1] == "train" or i % SESYD_VAL_STRIDE == 0
    ]
    k_sy = max(1, int(len(sy_all) * a.scale))
    rs = random.Random(SEED)
    if a.scale < 1:
        pid_jobs = rs.sample(pid_jobs, max(4, int(len(pid_jobs) * a.scale)))
        sy_all = rs.sample(sy_all, k_sy)
    sy_names_local = names[off_sy:off_pc]
    sy_jobs = []
    for i, (kind, split, p) in enumerate(sy_all):
        sy_jobs.append((OUT, kind, split, str(p), names, i % SESYD_BG_EVERY == 0))
    fpc_files = sorted(str(p) for p in (EXT / "floorplancad_hf" / "data").glob("*.png"))
    rs.shuffle(fpc_files)
    n_fv, n_ft = max(2, int(FPC_BG_VAL * a.scale)), max(4, int(FPC_BG_TRAIN * a.scale))

    stats: dict = dict(
        classes=len(names),
        n_pid=32,
        n_sesyd=len(sy_names_local),
        n_proc=len(proc_names),
        data_roots=[str(EXT)],
        sources={},
    )
    bg_train: list[np.ndarray] = []
    bg_val: list[np.ndarray] = []
    with ProcessPoolExecutor(a.workers) as ex:
        res_a = list(ex.map(pid_sheet, pid_jobs, chunksize=4))
        print(f"A готово, {time.time() - t0:.0f} c", flush=True)
        res_b = list(ex.map(sesyd_item, sy_jobs, chunksize=8))
        print(f"B готово, {time.time() - t0:.0f} c", flush=True)
        fpc_tr = [r for r in ex.map(fpc_bg, fpc_files[:n_ft], chunksize=8) if r is not None]
        fpc_va = [
            r for r in ex.map(fpc_bg, fpc_files[n_ft : n_ft + n_fv], chunksize=8) if r is not None
        ]
    for r in res_a + res_b:
        (bg_train if r["split"] == "train" else bg_val).extend(r["bgs"])
    bg_train += fpc_tr
    bg_val += fpc_va
    rs.shuffle(bg_train)
    rs.shuffle(bg_val)
    bgs = np.stack(bg_train + bg_val)
    np.save(WORK / "bg.npy", bgs)
    stats["backgrounds"] = dict(
        train=len(bg_train), val=len(bg_val), fpc_train=len(fpc_tr), fpc_val=len(fpc_va)
    )
    print("фонов для C:", stats["backgrounds"], flush=True)

    bank = ps.make_bank(C_BANK_PER_CLASS, SEED)
    n_tr, n_va = int(N_C_TRAIN * a.scale), max(C_CHUNK // 4, int(N_C_VAL * a.scale))
    jobs_c = []
    for split, n in (("train", n_tr), ("val", n_va)):
        ck = C_CHUNK if split == "train" else min(C_CHUNK, n)
        for i in range(0, n, ck):
            jobs_c.append((OUT, split, i // ck, min(ck, n - i), off_pc))
    with ProcessPoolExecutor(
        a.workers,
        initializer=_c_init,
        initargs=(
            str(WORK / "bg.npy"),
            {k: v for k, v in bank.items()},
            dict(train=len(bg_train), val=len(bg_val)),
        ),
    ) as ex:
        list(ex.map(c_chunk, jobs_c))
    print(f"C готово, {time.time() - t0:.0f} c", flush=True)

    # статистика и yaml: по файлам разметки на диске
    spans = (("A_pid", 0, off_sy), ("B_sesyd", off_sy, off_pc), ("C_proc", off_pc, len(names)))
    for split in ("train", "val"):
        cls_cnt = np.zeros(len(names), int)
        n_tiles = dict.fromkeys("ABC", 0)
        for lf in (OUT / "labels" / split).glob("*.txt"):
            n_tiles[lf.name[0]] += 1
            for ln in lf.read_text().split("\n"):
                if ln:
                    cls_cnt[int(ln.split()[0])] += 1
        for (tag, lo, hi), src in zip(spans, "ABC", strict=True):
            c = cls_cnt[lo:hi]
            stats["sources"][f"{tag}_{split}"] = dict(
                tiles=n_tiles[src],
                boxes=int(c.sum()),
                classes_with_boxes=int((c > 0).sum()),
                per_class_min=int(c.min()),
                per_class_median=int(np.median(c)),
                per_class_max=int(c.max()),
            )
        if split == "train":
            train_boxes = int(cls_cnt.sum())
    stats["train_tiles"] = len(list((OUT / "images" / "train").glob("*.png")))
    stats["val_tiles"] = len(list((OUT / "images" / "val").glob("*.png")))
    stats["train_boxes"] = train_boxes
    stats["build_minutes"] = round((time.time() - t0) / 60, 1)
    stats["supertest_in_sys_modules"] = "common" in sys.modules
    write_yaml(OUT, names)
    for src in "ABC":
        files = sorted(str(p) for p in (OUT / "images" / "val").glob(f"{src}_*.png"))
        (OUT / f"val_{src}.txt").write_text("\n".join(files) + "\n")
    stats["examples"] = draw_examples(OUT, names, bank)
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    print(json.dumps(stats, indent=1, ensure_ascii=False), flush=True)
    shutil.rmtree(WORK)


if __name__ == "__main__":
    main()
