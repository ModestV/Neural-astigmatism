# ruff: noqa: E501
"""Аудит ошибок класса в разметке v1 листов 04, 06-10 и сборка v21.

Подкоманды:
  candidates   найти объекты, на месте которых методы предсказали другой класс
  sheets       контактные листы по парам с >=2 случаями (и по canada_30/canada_72)
  apply FIX    применить решения из JSON FIX и записать instances_default_v21.json
  metrics      метрики yolo_synth и final_cal2 на --set agent для v1 и v21
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "symbol_research"))
import common  # noqa: E402
from common import (  # noqa: E402
    OUT,
    ROOT,
    iou_xywh,
    labeled_plans,
    legend_crops,
    load_sheets,
)

AUDIT = ROOT / "outputs" / "research2" / "label_audit"
V21 = common.ANN.parent / "instances_default_v21.json"
METHODS = {
    "yolo_synth": OUT / "yolo_synth",
    "final_cal2": OUT / "final_cal2",
    "raw": OUT / "yolo_data" / "preds_raw" / "yolo_synth",
}
MIN_SCORE = 0.3
IOU = 0.5
PAD = 15
ZOOM = 3
ZOOM_MAX = 6
MAX_CROPS = 16


def candidates() -> dict:
    """(класс разметки, предсказанный класс) -> список (stem, индекс объекта, методы)."""
    pairs: dict[tuple[str, str], dict] = defaultdict(dict)
    for s in labeled_plans(subset="agent"):
        stem = Path(s.file_name).stem
        for m, d in METHODS.items():
            p = d / f"{stem}.json"
            if not p.exists():
                continue
            preds = [q for q in json.loads(p.read_text()) if q["score"] >= MIN_SCORE]
            for i, o in enumerate(s.objects):
                best: dict[str, float] = {}
                for q in preds:
                    if iou_xywh(q["bbox"], o.bbox) >= IOU:
                        best[q["legend_id"]] = max(best.get(q["legend_id"], 0), q["score"])
                if o.legend_id in best:
                    continue  # какой-то метод согласен с разметкой на этом месте: не кандидат по этому методу
                for c in best:
                    pairs[(o.legend_id, c)].setdefault((stem, i), []).append(m)
    return pairs


def cmd_candidates() -> None:
    pairs = candidates()
    rows = sorted(pairs.items(), key=lambda kv: -len(kv[1]))
    n_obj = len({k for v in pairs.values() for k in v})
    print(f"пар: {len(pairs)}, объектов-кандидатов: {n_obj}")
    for (g, p), v in rows:
        by_sheet = defaultdict(int)
        for stem, _ in v:
            by_sheet[stem[:2]] += 1
        print(f"{g:12s} -> {p:12s} n={len(v):3d} листы={dict(by_sheet)}")
    (AUDIT / "candidates.json").write_text(
        json.dumps({f"{g}|{p}": [[s, i, m] for (s, i), m in v.items()] for (g, p), v in rows})
    )


def _fit(img: Image.Image, w: int, h: int) -> Image.Image:
    k = min(w / img.width, h / img.height)
    return img.resize((max(1, int(img.width * k)), max(1, int(img.height * k))), Image.LANCZOS)


def _ref(crops: dict[str, np.ndarray], cid: str, title: str, w: int, h: int) -> Image.Image:
    box = Image.new("RGB", (w, h + 20), "white")
    d = ImageDraw.Draw(box)
    d.text((4, 4), title, fill="red")
    if cid in crops:
        g = np.pad(crops[cid], 6, constant_values=255)
        im = Image.fromarray(g).convert("RGB")
        k = min(w / im.width, h / im.height, 8.0)
        im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.LANCZOS)
        box.paste(im, ((w - im.width) // 2, 20 + (h - im.height) // 2))
    d.rectangle([0, 0, w - 1, h + 19], outline="gray")
    return box


def contact_sheet(
    family: str,
    refs: list[str],
    items: list[tuple[str, int]],
    out: Path,
    titles: list[str] | None = None,
) -> None:
    """Слева эталоны refs, справа вырезки объектов items=(stem, индекс) с полем PAD, x3."""
    sheets = {Path(s.file_name).stem: s for s in labeled_plans(subset="agent")}
    imgs: dict[str, np.ndarray] = {}
    crops = legend_crops(family)
    cols = 4
    # вырезки: поле PAD, увеличение ZOOM (больше, если вырезки мелкие; общее на лист)
    raw = []
    for stem, i in items:
        s = sheets[stem]
        if stem not in imgs:
            imgs[stem] = s.load_gray()
        g = imgs[stem]
        x, y, w, h = s.objects[i].bbox
        x0, y0 = max(0, int(x) - PAD), max(0, int(y) - PAD)
        x1, y1 = min(g.shape[1], int(x + w) + PAD), min(g.shape[0], int(y + h) + PAD)
        raw.append(Image.fromarray(g[y0:y1, x0:x1]).convert("RGB"))
    maxdim = max(max(im.size) for im in raw) if raw else 50
    zoom = max(ZOOM, min(ZOOM_MAX, 330 / maxdim))
    cell = int(min(maxdim * zoom, 330 if maxdim * ZOOM <= 330 else maxdim * ZOOM)) + 8
    rows = (max(len(items), 1) + cols - 1) // cols
    ref_w = 300
    H = max(rows * (cell + 16), len(refs) * 330)
    canvas = Image.new("RGB", (ref_w + cols * cell, H), "white")
    for k, r in enumerate(refs):
        t = titles[k] if titles else r
        canvas.paste(_ref(crops, r, t, ref_w - 6, 300), (3, k * 330))
    d = ImageDraw.Draw(canvas)
    for n, ((stem, i), im) in enumerate(zip(items, raw, strict=True)):
        im = im.resize((int(im.width * zoom), int(im.height * zoom)), Image.LANCZOS)
        cx, cy = ref_w + (n % cols) * cell, (n // cols) * (cell + 16)
        d.text(
            (cx + 3, cy), f"#{n} {stem[:2]}:{i} {sheets[stem].objects[i].legend_id}", fill="blue"
        )
        canvas.paste(im, (cx + 3, cy + 14))
        d.rectangle([cx, cy, cx + cell - 1, cy + cell + 15], outline="lightgray")
    canvas.save(out)


def fam_of(cid: str) -> str:
    return "usc" if cid.isdigit() else cid.split("_")[0]


def pair_name(g: str, p: str) -> str:
    return f"{g}__vs__{p}".replace("canada_", "c").replace("wisd_", "w").replace("va_", "v")


def cmd_sheets() -> None:
    pairs = candidates()
    for (g, p), v in pairs.items():
        if len(v) < 2:
            continue
        keys = sorted(v)
        for pg in range(0, len(keys), MAX_CROPS):
            suf = "" if pg == 0 else f"_p{pg // MAX_CROPS + 1}"
            out = AUDIT / f"pair_{pair_name(g, p)}{suf}.png"
            contact_sheet(
                fam_of(g),
                [g, p],
                keys[pg : pg + MAX_CROPS],
                out,
                [f"{g} (razmetka)", f"{p} (predskaz.)"],
            )
            print(out.name, len(v))
    # полосы canada_30 / canada_72 на 06-08
    allc = [
        (Path(s.file_name).stem, i)
        for s in labeled_plans(subset="agent")
        if s.family == "canada" and s.file_name[:2] in ("06", "07", "08")
        for i, o in enumerate(s.objects)
        if o.legend_id == "canada_30"
    ]
    print("canada_30 всего", len(allc))
    for pg in range(0, len(allc), MAX_CROPS):
        out = AUDIT / f"strip_canada_30_p{pg // MAX_CROPS + 1}.png"
        contact_sheet("canada", ["canada_30", "canada_72"], allc[pg : pg + MAX_CROPS], out)
        print(out.name)


def cmd_review(classes: list[str], refs: list[str]) -> None:
    """Все объекты классов `classes` (листы 04, 06-10) постранично, эталоны refs слева."""
    items = [
        (Path(s.file_name).stem, i)
        for s in labeled_plans(subset="agent")
        for i, o in enumerate(s.objects)
        if o.legend_id in classes
    ]
    tag = "_".join(c.replace("canada_", "c") for c in classes)
    for pg in range(0, len(items), MAX_CROPS):
        out = AUDIT / f"review_{tag}_p{pg // MAX_CROPS + 1}.png"
        contact_sheet(fam_of(refs[0]), refs, items[pg : pg + MAX_CROPS], out)
        print(out.name, len(items))


def cmd_singles() -> None:
    """Пары ровно с одним случаем: строка = эталон разметки | эталон предсказания | вырезка."""
    pairs = candidates()
    rows = [(g, p, next(iter(v))) for (g, p), v in pairs.items() if len(v) == 1]
    sheets = {Path(s.file_name).stem: s for s in labeled_plans(subset="agent")}
    crops = {f: legend_crops(f) for f in ("canada", "usc", "wisd", "va")}
    cell = 170
    per = 8
    for pg in range(0, len(rows), per):
        chunk = rows[pg : pg + per]
        cv = Image.new("RGB", (3 * cell + 20, len(chunk) * (cell + 4)), "white")
        d = ImageDraw.Draw(cv)
        for r, (g, p, (stem, i)) in enumerate(chunk):
            y = r * (cell + 4)
            for c, cid in enumerate((g, p)):
                cv.paste(_ref(crops[fam_of(cid)], cid, cid, cell - 4, cell - 24), (c * cell, y))
            s = sheets[stem]
            gray = s.load_gray()
            x, yy, w, h = s.objects[i].bbox
            x0, y0 = max(0, int(x) - PAD), max(0, int(yy) - PAD)
            x1, y1 = int(x + w) + PAD, int(yy + h) + PAD
            im = Image.fromarray(gray[y0:y1, x0:x1]).convert("RGB")
            k = min((cell - 20) / im.width, (cell - 20) / im.height, 6)
            im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.LANCZOS)
            cv.paste(im, (2 * cell + 10, y + 16))
            d.text((2 * cell + 12, y), f"{stem[:2]}:{i} razmetka={g}", fill="blue")
        out = AUDIT / f"singles_p{pg // per + 1}.png"
        cv.save(out)
        print(out.name, len(rows))


# Исправления по итогам визуального аудита: (префикс листа, индекс среди объектов листа) -> новый класс.
# Индекс считается так же, как в common.load_sheets (порядок аннотаций object на листе).
FIXES: dict[tuple[str, int], tuple[str, str]] = {
    # (лист, индекс): (было, стало)
    ("06", 218): ("canada_77", "canada_75"),
    ("06", 219): ("canada_77", "canada_75"),
    ("06", 220): ("canada_74", "canada_75"),
    ("07", 114): ("canada_38", "canada_37"),
    ("07", 117): ("canada_38", "canada_37"),
    ("07", 120): ("canada_37", "canada_38"),
}


def cmd_apply() -> None:
    d = json.loads(common.ANN.read_text())
    cats = {c["id"]: c["name"] for c in d["categories"]}
    imgs = {im["id"]: im["file_name"] for im in d["images"]}
    counters: dict[int, int] = defaultdict(int)
    done = 0
    for a in d["annotations"]:
        if cats[a["category_id"]] != "object":
            continue
        k = counters[a["image_id"]]
        counters[a["image_id"]] += 1
        key = (imgs[a["image_id"]][:2], k)
        if key in FIXES:
            old, new = FIXES[key]
            assert a["attributes"]["legend_id"] == old, (key, a["attributes"]["legend_id"])
            a["attributes"]["legend_id"] = new
            done += 1
    assert done == len(FIXES)
    V21.write_text(json.dumps(d, ensure_ascii=False))
    print("записано", V21, "исправлений", done)
    # контактный лист до/после по исправленным объектам
    sheets = {s.file_name[:2]: s for s in labeled_plans(subset="agent")}
    crops = legend_crops("canada")
    rows = list(FIXES.items())
    cell = 150
    cv = Image.new("RGB", (4 * cell + 220, len(rows) * (cell + 4)), "white")
    dr = ImageDraw.Draw(cv)
    for r, ((sh, i), (old, new)) in enumerate(rows):
        y = r * (cell + 4)
        s = sheets[sh]
        g = s.load_gray()
        x, yy, w, h = s.objects[i].bbox
        x0, y0 = max(0, int(x) - PAD), max(0, int(yy) - PAD)
        im = Image.fromarray(g[y0 : int(yy + h) + PAD, x0 : int(x + w) + PAD]).convert("RGB")
        k = min((cell - 20) / im.width, (cell - 20) / im.height, 6)
        im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.LANCZOS)
        cv.paste(im, (4, y + 16))
        dr.text((4, y), f"{sh}:{i}", fill="blue")
        cv.paste(_ref(crops, old, f"bylo {old}", cell - 4, cell - 24), (cell + 4, y))
        cv.paste(_ref(crops, new, f"stalo {new}", cell - 4, cell - 24), (2 * cell + 8, y))
    cv.save(AUDIT / "fixes_before_after.png")


def _eval_one(method: str) -> dict:
    from common import evaluate, known_classes, summarize

    sheets = load_sheets()
    res = {}
    for s in labeled_plans(sheets, "agent"):
        stem = Path(s.file_name).stem
        p = OUT / method / f"{stem}.json"
        if not p.exists():
            continue
        known = known_classes(s.family, sheets, "agent")
        res[s.file_name] = evaluate(json.loads(p.read_text()), s.objects, 0.5, known=known)
    summ = summarize(res)
    return {
        k: summ[k] for k in ("n_gt", "n_pred", "tp", "P", "R", "F1", "F1_agnostic", "mAP50")
    } | {"sheets": summ["sheets"]}


def cmd_metrics() -> None:
    import os
    import subprocess

    out = {}
    for ann in ("instances_default.json", "instances_default_v21.json"):
        env = dict(os.environ, SYMSPOT_ANN=ann)
        for m in ("yolo_synth", "final_cal2"):
            r = subprocess.run(
                [sys.executable, __file__, "metrics1", m],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            out[f"{ann}|{m}"] = json.loads(r.stdout)
    (AUDIT / "metrics_before_after.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(
            f"{k:48s} P={v['P']:.3f} R={v['R']:.3f} F1={v['F1']:.3f} "
            f"F1agn={v['F1_agnostic']:.3f} mAP50={v['mAP50']:.3f} tp {v['tp']}/{v['n_gt']} pred {v['n_pred']}"
        )
        for sh, sv in v["sheets"].items():
            print(
                f"    {sh[:44]:44s} F1={sv['F1']:.3f} mAP={sv['mAP50']:.3f} tp {sv['tp']}/{sv['n_gt']}"
            )


SPECIAL: dict[tuple[str, str], str] = {
    (
        "canada_17",
        "canada_20",
    ): "верно: на всех 20 знаках одна черта (повернутые на 90 градусов выглядят как две вертикальные дуги), исправлений нет",
    ("canada_38", "canada_37"): "исправлено 07:114 и 07:117 на canada_37 (одна стрелка, а не две)",
    (
        "canada_37",
        "canada_38",
    ): "исправлено 07:120 на canada_38 (две параллельные стрелки, повернут на 90 градусов)",
    (
        "canada_77",
        "canada_75",
    ): "исправлено 06:218 и 06:219 на canada_75 (половина у вершины залита, пустая часть треугольная); 06:211 остается canada_77",
    (
        "canada_74",
        "canada_75",
    ): "исправлено 06:220 на canada_75 (не сплошная заливка, пустая часть у основания)",
    (
        "canada_47",
        "canada_33",
    ): "неясно: у canada_47 по легенде полка вдоль длинной стороны, на плане рамка без отчетливой полки (06:231-237); оставлено",
    (
        "wisd_42",
        "wisd_22",
    ): "неясно: на плане буква F с треугольником, в легенде wisd_42 буква V; подходящего класса нет, оставлено",
    ("wisd_42", "wisd_17"): "неясно: тот же объект 09:114, см. wisd_42",
    ("wisd_42", "wisd_08"): "неясно: тот же объект 09:116, см. wisd_42",
    (
        "canada_37",
        "canada_100",
    ): "оставлено, см. неясные случаи (07:121, круг со штрихом без стрелки)",
    ("canada_37", "canada_99"): "верно (07:118, стрелка над кругом)",
}


def cmd_report() -> None:
    pairs = candidates()
    m = json.loads((AUDIT / "metrics_before_after.json").read_text())
    rows = sorted(pairs.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    L = []
    L.append("# Аудит ошибок класса в разметке v2 (листы 04, 06-10)")
    L.append("")
    L.append(
        "Скрипт: `experiments/symbol_research2/label_audit.py`. Контактные листы и вспомогательные картинки: `outputs/research2/label_audit/`. Новая разметка: `data/real/supertest/annotations/instances_default_v21.json` (копия instances_default.json с изменением legend_id у 6 объектов, рамки не менялись)."
    )
    L.append("")
    L.append(
        "Объект на листе обозначается как `лист:индекс`, индекс считается по порядку аннотаций object на листе так же, как в `common.load_sheets`."
    )
    L.append("")
    L.append("## Метод")
    L.append("")
    L.append(
        "Кандидат: объект разметки, на месте которого (IoU не менее 0,5) метод yolo_synth, final_cal2 или сырой YOLO (score не менее 0,3) предсказал другой класс, а класс разметки на этом месте не предсказал ни один. Найдено 63 пары (класс разметки, предсказанный класс), 211 объектов-кандидатов. Для 30 пар с числом случаев не менее 2 (181 объект) сделан контактный лист: слева эталоны двух классов, справа вырезки объектов в полном разрешении (поле 15 px, увеличение не менее 3, для мелких до 6). Остальные 33 пары по одному случаю собраны в листы `singles_p1..p5.png`. Решение принималось по рисунку (число черт, стрелок, заливка, буквы), предсказания модели доказательством не считались."
    )
    L.append("")
    L.append(
        "Дополнительно просмотрены целиком классы (все объекты листов 04, 06-10): canada_30, canada_72, canada_36, canada_17, canada_37, canada_38, canada_80-86, canada_47, canada_33, canada_73-77, wisd_42, wisd_22, wisd_32, wisd_34, wisd_37. Всего просмотрено 353 уникальных объекта."
    )
    L.append("")
    L.append("## Таблица пар (не менее 2 случаев)")
    L.append("")
    L.append("| было (разметка) | предсказано | объектов | решение | контактный лист |")
    L.append("|---|---|---|---|---|")
    for (g, p), v in rows:
        if len(v) < 2:
            continue
        dec = SPECIAL.get((g, p), "верно, разметка подтверждена")
        name = f"pair_{pair_name(g, p)}.png"
        extra = " (+ `_p2`)" if len(v) > MAX_CROPS else ""
        L.append(
            f"| {g} | {p} | {len(v)} | {dec} | `outputs/research2/label_audit/{name}`{extra} |"
        )
    L.append("")
    L.append("## Таблица пар с одним случаем")
    L.append("")
    L.append(
        "Листы `outputs/research2/label_audit/singles_p1.png` ... `singles_p5.png` (строка: эталон разметки, эталон предсказания, вырезка)."
    )
    L.append("")
    L.append("| было (разметка) | предсказано | объект | решение |")
    L.append("|---|---|---|---|")
    for (g, p), v in rows:
        if len(v) != 1:
            continue
        (stem, i), _ = next(iter(v.items()))
        dec = SPECIAL.get((g, p), "верно, разметка подтверждена")
        L.append(f"| {g} | {p} | {stem[:2]}:{i} | {dec} |")
    L.append("")
    L.append("## Проверка canada_30 и canada_72")
    L.append("")
    L.append(
        "Все 89 объектов canada_30 находятся на листе 07 (на 06 и 08 их нет), листы `strip_canada_30_p1..p6.png`. На всех виден широкий белый просвет внутри одиночного контура, то есть одинарная линия, как у canada_30. У canada_72 (5 объектов на листе 06, `review_c72_c36_p1.png`) полоса почти сплошная с тонкой внутренней линией, как в легенде. Путаницы между canada_30 и canada_72 в разметке нет. Семь объектов canada_36 (короткие, более толстые прямоугольники) соответствуют легенде."
    )
    L.append("")
    L.append("## Проверка canada_17 и canada_20")
    L.append("")
    L.append(
        "Все 20 объектов canada_17 лист 07 (`review_c17_p1.png`, `review_c17_p2.png`). Девять знаков расположены вертикально, 11 повернуты на 90 градусов (рамки 25 на 18 против 18 на 25). Первоначальное впечатление двух вертикальных черт у повернутых знаков обманчиво: поворот на 90 градусов превращает S с одной вертикальной чертой в рисунок с одной горизонтальной чертой и двумя вертикальными концами S. Сравнение с легендой, повернутой на 90 градусов, в файле `check_dollar_c17_c20.png`: у canada_20 после поворота две горизонтальные черты, на плане везде одна. Поэтому все 20 знаков оставлены как canada_17, а предсказания canada_20 у YOLO для них считаются ошибкой модели. Если у главной сессии есть иные данные (другой лист, другие экземпляры), контактные листы покажут их сразу."
    )
    L.append("")
    L.append("## Исправления")
    L.append("")
    L.append("| лист:объект | было | стало | основание |")
    L.append("|---|---|---|---|")
    why = {
        (
            "06",
            218,
        ): "половина у вершины залита, пустая часть треугольная, вертикальная риска, как у canada_75; не пустой контур canada_77",
        ("06", 219): "то же, треугольник направлен влево",
        ("06", 220): "пустая треугольная часть у основания, не сплошная заливка canada_74",
        (
            "07",
            114,
        ): "одна стрелка рядом с кругом (как повернутый canada_37), а не две как у canada_38; рамка уже, чем у двухстрелочных знаков",
        ("07", 117): "то же, стрелка справа",
        (
            "07",
            120,
        ): "две параллельные стрелки в одну сторону при повороте на 90 градусов, как у canada_38",
    }
    for (sh, i), (old, new) in FIXES.items():
        L.append(f"| {sh}:{i} | {old} | {new} | {why[(sh, i)]} |")
    L.append("")
    L.append(
        "Итого исправлений: 6 объектов. По листам: 06 три, 07 три, остальные листы ноль. По классам: canada_77 на canada_75 (2), canada_74 на canada_75 (1), canada_38 на canada_37 (2), canada_37 на canada_38 (1). Картинка до и после: `fixes_before_after.png`."
    )
    L.append("")
    L.append("## Неясные случаи (оставлены как есть)")
    L.append("")
    L.append(
        "- canada_47 против canada_33, 06:231-237 (7 объектов): у canada_47 в легенде полка вдоль длинной стороны, на плане видны прямоугольники с диагональю без явной полки (у 06:235, 06:236 рядом проходит линия стены, у 06:237 утолщенная правая сторона). Различие в одну линию, надежно решить нельзя."
    )
    L.append(
        "- wisd_42, 09:1, 09:2, 09:114, 09:115, 09:116 (5 объектов, 09:115 и 09:116 симметричные положения): на плане квадрат с буквой F и треугольником, в легенде wisd_42 буква V с треугольником и пометкой S, а wisd_22 (F) без треугольника. Подходящего класса в легенде нет; метка wisd_42 не подтверждается буквой, wisd_22 не подтверждается треугольником."
    )
    L.append(
        "- canada_37, 07:121-125 (5 объектов): круг с крестом и штрихом без стрелки или без штриха; в легенде canada_37 стрелка и штрих вместе, canada_100 и canada_99 не подходят (нет цифры и половинной заливки). Оставлено canada_37."
    )
    L.append(
        "- canada_80, 08:2-11 (10 объектов): знак JB тонким шрифтом в увеличенных рамках, на схеме другого вида (в том числе широкие прямоугольники); текст JB совпадает с canada_80, класс не менялся."
    )
    L.append("")
    L.append("## Метрики до и после (`--set agent`, протокол A, по известным классам, IoU 0,5)")
    L.append("")
    L.append(
        "Считалось отдельным процессом с SYMSPOT_ANN, без записи metrics_*.json (`label_audit.py metrics`, результат в `outputs/research2/label_audit/metrics_before_after.json`). Для старой разметки значения совпадают с `outputs/research/<метод>/metrics_A_agent.json`."
    )
    L.append("")
    L.append("| метод | разметка | P | R | F1 | F1 без класса | mAP50 | tp / n_gt | предсказаний |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for meth in ("yolo_synth", "final_cal2"):
        for ann, lab in (("instances_default.json", "v1"), ("instances_default_v21.json", "v21")):
            v = m[f"{ann}|{meth}"]
            L.append(
                f"| {meth} | {lab} | {v['P']:.3f} | {v['R']:.3f} | {v['F1']:.3f} | {v['F1_agnostic']:.3f} | {v['mAP50']:.3f} | {v['tp']} / {v['n_gt']} | {v['n_pred']} |"
            )
    L.append("")
    L.append(
        "Замечание: у final_cal2 число предсказаний выросло с 832 до 855 не из-за новых предсказаний. Класс canada_75 раньше не входил в множество известных классов комплекта canada (ни одного объекта на планах), а после исправления вошел, поэтому его предсказания перестали отбрасываться; класс canada_74 (единственный объект 06:220) из этого множества выбыл. Эффект на метрики частично связан с этим сдвигом множества известных классов."
    )
    L.append("")
    L.append("Изменение метрик небольшое (шесть объектов из 864), в пределах 0,01 по F1.")
    (ROOT / "docs" / "research2" / "label_audit.md").write_text("\n".join(L) + "\n")
    print("записано docs/research2/label_audit.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("rest", nargs="*")
    a = ap.parse_args()
    AUDIT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "candidates":
        cmd_candidates()
    elif a.cmd == "review":
        cl, rf = a.rest[0].split(","), a.rest[1].split(",")
        cmd_review(cl, rf)
    elif a.cmd == "report":
        cmd_report()
    elif a.cmd == "apply":
        cmd_apply()
    elif a.cmd == "metrics":
        cmd_metrics()
    elif a.cmd == "metrics1":
        print(json.dumps(_eval_one(a.rest[0]), default=float))
    elif a.cmd == "singles":
        cmd_singles()
    elif a.cmd == "sheets":
        cmd_sheets()
