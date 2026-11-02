"""Обучение модели P: YOLO11n со старта COCO на датасете предобучения (build_pretrain.py).

Запуск (из experiments/symbol_research2):
    ../symbol_research/.venv/bin/python m_pretrain.py --epochs 15
    ../symbol_research/.venv/bin/python m_pretrain.py --bench          # замер скорости (5% данных)
    ../symbol_research/.venv/bin/python m_pretrain.py --report-only    # кривая и оценка по A, B, C

Параметры и запреты как в основном проекте (yolo_common.train_yolo): без отражений и поворотов,
mosaic по умолчанию, close_mosaic = epochs // 5. Выход: outputs/research2/pretrain_runs/P/weights/
{best,last}.pt, кривая mAP валидации по эпохам и оценка best.pt по источникам A, B, C.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "outputs" / "research2" / "pretrain_data"
RUNS = ROOT / "outputs" / "research2" / "pretrain_runs"
LOGS = RUNS / "logs"
COCO_WEIGHTS = ROOT / "outputs" / "research" / "weights" / "yolo11n.pt"
TILE = 640
BATCH = 16
WORKERS = 4
SCALE_AUG = 0.3  # как в основном проекте
SAVE_PERIOD = 5
BENCH_FRACTION = 0.05


def train(epochs: int, batch: int, name: str, fraction: float = 1.0) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(COCO_WEIGHTS))
    model.train(
        data=str(DATA / "data.yaml"),
        imgsz=TILE,
        epochs=epochs,
        patience=epochs,  # ранняя остановка выключена: нужна полная кривая
        batch=batch,
        device="mps",
        workers=WORKERS,
        project=str(RUNS),
        name=name,
        exist_ok=True,
        fliplr=0.0,
        flipud=0.0,
        degrees=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        scale=SCALE_AUG,
        mosaic=1.0,
        plots=False,
        seed=0,
        verbose=False,
        amp=False,
        save_period=SAVE_PERIOD,
        close_mosaic=max(1, epochs // 5),
        fraction=fraction,
    )
    return RUNS / name / "weights" / "best.pt"


def map_curve(name: str) -> list[dict]:
    """mAP валидации по эпохам из results.csv ultralytics (+ сохранение JSON и PNG)."""
    rows = []
    with open(RUNS / name / "results.csv") as f:
        for r in csv.DictReader(f):
            r = {k.strip(): v for k, v in r.items()}
            rows.append(
                dict(
                    epoch=int(float(r["epoch"])),
                    train_box_loss=float(r["train/box_loss"]),
                    train_cls_loss=float(r["train/cls_loss"]),
                    mAP50=float(r["metrics/mAP50(B)"]),
                    mAP50_95=float(r["metrics/mAP50-95(B)"]),
                    precision=float(r["metrics/precision(B)"]),
                    recall=float(r["metrics/recall(B)"]),
                )
            )
    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / f"map_curve_{name}.json").write_text(json.dumps(rows, indent=1))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot([r["epoch"] for r in rows], [r["mAP50"] for r in rows], "o-", label="mAP50")
        ax.plot([r["epoch"] for r in rows], [r["mAP50_95"] for r in rows], "s-", label="mAP50-95")
        ax.set_xlabel("эпоха")
        ax.set_ylabel("mAP на валидации предобучения")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(LOGS / f"map_curve_{name}.png", dpi=120)
    except ImportError:
        pass
    return rows


def eval_sources(weights: Path, name: str) -> dict:
    """mAP best.pt отдельно на валидации источников A (P&ID), B (SESYD), C (процедурные)."""
    from ultralytics import YOLO

    names = [ln.split("'")[1] for ln in (DATA / "data.yaml").read_text().split("\n") if "'" in ln]
    model = YOLO(str(weights))
    out = {}
    for src in "ABC":
        y = DATA / f"val_{src}.yaml"
        lines = [
            f"path: {DATA}",
            "train: images/train",
            f"val: {DATA / f'val_{src}.txt'}",
            "names:",
        ]
        lines += [f"  {i}: '{n}'" for i, n in enumerate(names)]
        y.write_text("\n".join(lines) + "\n")
        m = model.val(
            data=str(y), imgsz=TILE, batch=BATCH, device="mps", plots=False, verbose=False
        )
        out[src] = dict(
            mAP50=float(m.box.map50),
            mAP50_95=float(m.box.map),
            precision=float(m.box.mp),
            recall=float(m.box.mr),
        )
    (LOGS / f"per_source_val_{name}.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--name", default="P")
    ap.add_argument("--bench", action="store_true", help="1 эпоха на 5% данных, замер скорости")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    if a.bench:
        t0 = time.time()
        train(1, a.batch, "bench", BENCH_FRACTION)
        print(f"BENCH seconds={time.time() - t0:.0f}", flush=True)
    else:
        if not a.report_only:
            t0 = time.time()
            best = train(a.epochs, a.batch, a.name)
            (LOGS / f"train_time_{a.name}.json").write_text(
                json.dumps(dict(seconds=time.time() - t0, epochs=a.epochs, batch=a.batch))
            )
        rows = map_curve(a.name)
        print("mAP50 by epoch:", [round(r["mAP50"], 4) for r in rows], flush=True)
        print(json.dumps(eval_sources(RUNS / a.name / "weights" / "best.pt", a.name)), flush=True)
