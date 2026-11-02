"""Дообучение YOLO11n под легенду комплекта (исследование 2) и оценка на планах семейства.

Запуск из experiments/symbol_research (там же лежит .venv):
    .venv/bin/python ../symbol_research2/ft_runner.py --family worcester --init coco \
        --gen v2 --n 2000 --epochs 14 --save-period 1 --tag coco_v2_n2000
    .venv/bin/python ../symbol_research2/ft_runner.py --family worcester --tag coco_v2_n2000 \
        --eval-epochs
    .venv/bin/python ../symbol_research2/ft_runner.py --collect --out results_s1

Синтетика строится m_yolo_synth.build_synth и кэшируется по (семейство, gen, N). Обучение идет
через yolo_common.train_yolo (гиперпараметры H3), каталог прогона outputs/research2/ft_runs.
conf выбирается по максимуму F1 на синтетической валидации (отдельно для каждого чекпоинта).
Предсказания пишутся как метод r2_<tag> (и r2_<tag>_ep<N> для чекпоинтов: N = число
завершенных эпох) в outputs/research/<метод>/<stem>.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SR = HERE.parent / "symbol_research"
sys.path.insert(0, str(SR))

import common  # noqa: E402
import m_yolo_synth as ms  # noqa: E402
import yolo_common as yc  # noqa: E402

OUT2 = common.ROOT / "outputs" / "research2"
FT_DATA = OUT2 / "ft_data"
FT_RUNS = OUT2 / "ft_runs"
LOGS = FT_RUNS / "logs"
COCO_WEIGHTS = "yolo11n.pt"  # относительно yc.WEIGHTS (outputs/research/weights)
ANN_V21 = "instances_default_v21.json"
HUMAN_FAMILIES = ("worcester", "usc")
AGENT_FAMILIES = ("canada", "wisd")
RAW_CONF = ms.RAW_CONF
PATIENCE_OFF = True  # patience = epochs: ранняя остановка выключена, бюджет эпох одинаков
S0_METHOD = "yolo_synth"
S0_COPY = "r2_s0_yolo_synth"


# ------------------------------------------------------------------ данные и обучение


def dataset(family: str, gen: str, n: int, seed: int = 0) -> tuple[Path, dict, bool]:
    """Датасет синтетики с кэшем по (family, gen, n, seed); seed 0 без суффикса (старые кэши).
    Возвращает (root, stats, из_кэша)."""
    root = FT_DATA / f"{family}_{gen}_n{n}{'' if seed == 0 else f'_s{seed}'}"
    sp = root / "stats.json"
    if sp.exists() and (root / "data.yaml").exists():
        return root, json.loads(sp.read_text()), True
    FT_DATA.mkdir(parents=True, exist_ok=True)
    root, stats = ms.build_synth(family, n, seed=seed, gen=gen, root=root)
    return root, stats, False


def weights_for(init: str) -> str:
    """'coco' -> yolo11n.pt (outputs/research/weights); иначе абсолютный путь к весам."""
    if init == "coco":
        return COCO_WEIGHTS
    p = Path(init).expanduser().resolve()
    if not p.exists():
        raise SystemExit(f"нет весов: {p}")
    return str(p)  # Path / абсолютный путь в train_yolo дает сам путь


def inject_save_period(period: int) -> None:
    """train_yolo не принимает save_period: добавляем его в kwargs Model.train."""
    if period < 1:
        return
    from ultralytics.engine.model import Model

    orig = Model.train

    def train(self, *args, **kw):
        kw.setdefault("save_period", period)
        return orig(self, *args, **kw)

    Model.train = train


def run_dir(tag: str, family: str) -> Path:
    return FT_RUNS / f"{tag}_{family}"


def pick_conf(model, vi, vb) -> tuple[float, dict]:
    curve = yc.val_f1_curve(model, vi, vb)
    conf = yc.best_conf(curve)
    p, r, f, tp, npred, ngt = curve[conf]
    return conf, dict(val_P=p, val_R=r, val_F1=f, curve={str(k): v for k, v in curve.items()})


def predict_family(
    model, family: str, method: str, conf: float, grays: dict, raw_dir: Path | None = None
) -> float:
    """Предсказания на всех размеченных планах семейства; пишет метод и (опц.) сырые."""
    names = yc.class_names(family)
    t0 = time.time()
    out = common.OUT / method
    out.mkdir(parents=True, exist_ok=True)
    for s in common.labeled_plans(subset="all"):
        if s.family != family:
            continue
        stem = Path(s.file_name).stem
        if s.file_name not in grays:
            grays[s.file_name] = s.load_gray()
        raw = yc.predict_sheet(model, grays[s.file_name], conf=RAW_CONF, names=names)
        if raw_dir is not None:
            raw_dir.mkdir(parents=True, exist_ok=True)
            (raw_dir / f"{stem}.json").write_text(json.dumps(raw))
        (out / f"{stem}.json").write_text(json.dumps([p for p in raw if p["score"] >= conf]))
    return time.time() - t0


def train_and_predict(a: argparse.Namespace) -> None:
    from ultralytics import YOLO

    rd = run_dir(a.tag, a.family)
    root, stats, cached = dataset(a.family, a.gen, a.n, a.seed)
    print(json.dumps(stats), "cached" if cached else "built", flush=True)
    yc.YOLO_RUNS = FT_RUNS  # train_yolo читает этот глобал: прогон попадает в ft_runs/<tag>_<F>
    name = f"{a.tag}_{a.family}"
    t0 = time.time()
    patience = a.epochs if PATIENCE_OFF else a.patience
    inject_save_period(a.save_period)
    yc.train_yolo(
        root / "data.yaml", name, a.epochs, patience, weights_for(a.init), a.batch, seed=a.seed
    )
    train_min = (time.time() - t0) / 60
    best = rd / "weights" / "best.pt"
    model = YOLO(str(best))
    vi, vb = yc.load_val(root)
    conf, vinfo = pick_conf(model, vi, vb)
    grays: dict = {}
    method = f"r2_{a.tag}"
    pred_s = predict_family(model, a.family, method, conf, grays, rd / "raw")
    info = dict(
        family=a.family,
        tag=a.tag,
        init=a.init,
        gen=a.gen,
        seed=a.seed,
        n_tiles=a.n,
        n_train=stats["n_train"],
        n_val=stats["n_val"],
        boxes_train=stats["boxes_train"],
        epochs=a.epochs,
        save_period=a.save_period,
        shown_images=stats["n_train"] * a.epochs,
        train_min=train_min,
        dataset_cached=cached,
        predict_s=pred_s,
        conf=conf,
        val_P=vinfo["val_P"],
        val_R=vinfo["val_R"],
        val_F1=vinfo["val_F1"],
        weights=str(best),
        method=method,
    )
    (rd / "info.json").write_text(json.dumps(info, indent=1))
    (rd / "val_curve.json").write_text(json.dumps(vinfo["curve"]))
    print(json.dumps(info), flush=True)


def eval_epochs(a: argparse.Namespace) -> None:
    """Каждый чекпоинт epoch<k>.pt: свой conf по синтетической валидации, метод r2_<tag>_ep<k+1>."""
    from ultralytics import YOLO

    rd = run_dir(a.tag, a.family)
    info = json.loads((rd / "info.json").read_text())
    root, _, _ = dataset(a.family, info["gen"], info["n_tiles"], info.get("seed", 0))
    vi, vb = yc.load_val(root)
    ckpts = sorted(
        (int(m.group(1)), p)
        for p in (rd / "weights").glob("epoch*.pt")
        if (m := re.fullmatch(r"epoch(\d+)\.pt", p.name))
    )
    ep_path = rd / "epochs.json"
    done = json.loads(ep_path.read_text()) if ep_path.exists() else {}
    grays: dict = {}
    for k, p in ckpts:
        n_ep = k + 1  # ultralytics нумерует epoch<k>.pt с нуля
        if str(n_ep) in done and not a.overwrite:
            continue
        model = YOLO(str(p))
        conf, vinfo = pick_conf(model, vi, vb)
        method = f"r2_{a.tag}_ep{n_ep}"
        pred_s = predict_family(model, a.family, method, conf, grays)
        done[str(n_ep)] = dict(
            epoch=n_ep,
            conf=conf,
            val_P=vinfo["val_P"],
            val_R=vinfo["val_R"],
            val_F1=vinfo["val_F1"],
            predict_s=pred_s,
            method=method,
        )
        ep_path.write_text(json.dumps(done, indent=1))
        print(a.family, n_ep, f"conf={conf} valF1={vinfo['val_F1']:.3f}", flush=True)


# ------------------------------------------------------------------ оценка


def run_eval(method: str) -> None:
    """evaluate.py для human/agent(v2.1) и их strict-вариантов. Нет предсказаний -> пропуск."""
    jobs = []
    for sset, ann in (("human", None), ("agent", ANN_V21)):
        for strict in (False, True):
            jobs.append((sset, ann, strict))
    for sset, ann, strict in jobs:
        cmd = [sys.executable, "evaluate.py", method, "--set", sset]
        if strict:
            cmd.append("--strict")
        env = dict(os.environ)
        if ann:
            env["SYMSPOT_ANN"] = ann
        r = subprocess.run(cmd, cwd=SR, env=env, capture_output=True, text=True)
        if r.returncode != 0 and "нет предсказаний" not in (r.stderr + r.stdout):
            print("evaluate failed:", cmd, r.stderr[-500:], flush=True)


def metrics_path(method: str, sset: str, strict: bool) -> Path:
    sub = "" if sset == "human" else "_agent_v21"
    return common.OUT / method / f"metrics_A{'_strict' if strict else ''}{sub}.json"


def family_stats(method: str, family: str, sset: str, strict: bool) -> dict | None:
    """Микро P/R/F1 по листам семейства и среднее mAP50 из metrics_*.json метода."""
    p = metrics_path(method, sset, strict)
    if not p.exists():
        return None
    m = json.loads(p.read_text())
    sh = {k: v for k, v in m["sheets"].items() if common.family_of(k) == family}
    if not sh:
        return None
    tp = sum(v["tp"] for v in sh.values())
    npred = sum(v["n_pred"] for v in sh.values())
    ngt = sum(v["n_gt"] for v in sh.values())
    pr, rc, f1 = common.prf(tp, npred, ngt)
    out = dict(
        P=pr,
        R=rc,
        F1=f1,
        mAP50=sum(v["mAP50"] for v in sh.values()) / len(sh),
        tp=tp,
        n_pred=npred,
        n_gt=ngt,
    )
    if not strict:
        cls: dict[str, dict] = {}
        for k, v in m["per_sheet_full"].items():
            if common.family_of(k) != family:
                continue
            for c, d in v["per_class"].items():
                e = cls.setdefault(c, dict(n_gt=0, tp=0, n_pred=0))
                e["n_gt"] += d["n_gt"]
                e["tp"] += d["tp"]
                e["n_pred"] += d["n_pred"]
        out["per_class"] = cls
    return out


def method_row(method: str, family: str) -> dict | None:
    sset = "human" if family in HUMAN_FAMILIES else "agent"
    a = family_stats(method, family, sset, False)
    if a is None:
        return None
    s = family_stats(method, family, sset, True)
    return dict(
        method=method,
        family=family,
        set=sset if sset == "human" else "agent_v21",
        P=a["P"],
        R=a["R"],
        F1=a["F1"],
        mAP50=a["mAP50"],
        tp=a["tp"],
        n_pred=a["n_pred"],
        n_gt=a["n_gt"],
        F1_strict=s["F1"] if s else None,
        P_strict=s["P"] if s else None,
        R_strict=s["R"] if s else None,
        per_class=a["per_class"],
    )


def ensure_s0() -> None:
    """Копия предсказаний S0 (yolo_synth) в r2_s0_yolo_synth: оценка не трогает старые метрики."""
    dst = common.OUT / S0_COPY
    dst.mkdir(parents=True, exist_ok=True)
    for f in (common.OUT / S0_METHOD).glob("*.json"):
        if not f.name.startswith("metrics"):
            shutil.copy2(f, dst / f.name)


SEED_METRICS = ("P", "R", "F1", "F1_strict", "mAP50")


def _ms(vals: list[float]) -> dict:
    """Среднее и выборочное стандартное отклонение (ddof=1), min/max."""
    n = len(vals)
    m = sum(vals) / n
    sd = (sum((v - m) ** 2 for v in vals) / (n - 1)) ** 0.5 if n > 1 else 0.0
    return dict(mean=m, std=sd, min=min(vals), max=max(vals), n=n, values=vals)


def seed_summary(rows: list[dict]) -> dict:
    """Конфигурации (семейство, init, gen, n, epochs), прогнанные с несколькими seed:
    среднее и разброс метрик, а также разность P минус COCO по парам seed."""
    groups: dict[tuple, dict[int, dict]] = {}
    for r in rows:
        m = re.fullmatch(r"r2_(coco|p)_(v\d)_n(\d+)(?:_s(\d+))?", r["method"])
        if not m:
            continue
        init, gen, n, sd = m.group(1), m.group(2), int(m.group(3)), int(m.group(4) or 0)
        groups.setdefault((r["family"], init, gen, n), {})[sd] = r
    out_rows: list[dict] = []
    for (fam, init, gen, n), by_seed in sorted(groups.items()):
        if len(by_seed) < 2:
            continue
        row = dict(
            kind="seed_summary",
            family=fam,
            init=init,
            gen=gen,
            n_tiles=n,
            seeds=sorted(by_seed),
        )
        for k in SEED_METRICS:
            vals = [by_seed[s][k] for s in sorted(by_seed) if by_seed[s].get(k) is not None]
            row[k] = _ms(vals)
        out_rows.append(row)
    diffs: list[dict] = []
    for r in out_rows:
        if r["init"] != "p":
            continue
        c = next(
            (
                q
                for q in out_rows
                if q["init"] == "coco"
                and (q["family"], q["gen"], q["n_tiles"]) == (r["family"], r["gen"], r["n_tiles"])
            ),
            None,
        )
        if c is None:
            continue
        common_seeds = sorted(set(r["seeds"]) & set(c["seeds"]))
        d = dict(
            kind="seed_diff_P_minus_COCO",
            family=r["family"],
            gen=r["gen"],
            n_tiles=r["n_tiles"],
            seeds=common_seeds,
        )
        for k in SEED_METRICS:
            pv = dict(zip(r["seeds"], r[k]["values"], strict=True))
            cv = dict(zip(c["seeds"], c[k]["values"], strict=True))
            d[k] = _ms([pv[s] - cv[s] for s in common_seeds])
        diffs.append(d)
    return dict(rows=out_rows + diffs)


def collect(out_name: str, reeval: bool) -> None:
    OUT2.mkdir(parents=True, exist_ok=True)
    ensure_s0()
    methods = sorted(d.name for d in common.OUT.glob("r2_*") if d.is_dir())
    for m in methods:
        need = reeval or not metrics_path(m, "human", False).exists()
        if need or not metrics_path(m, "agent", False).exists():
            run_eval(m)
    s0_conf = json.loads((yc.YOLO_DATA / "curves" / "yolo_synth" / "chosen_conf.json").read_text())
    rows: list[dict] = []
    epoch_rows: list[dict] = []
    for m in methods:
        for fam in yc.ALL_FAMILIES:
            if fam not in HUMAN_FAMILIES + AGENT_FAMILIES:
                continue
            r = method_row(m, fam)
            if r is None:
                continue
            rd_info = None
            mm = re.fullmatch(r"r2_(.+?)(?:_ep(\d+))?", m)
            tag = mm.group(1) if mm else m
            ep = int(mm.group(2)) if mm and mm.group(2) else None
            if m == S0_COPY:
                ip = yc.YOLO_DATA / "curves" / "yolo_synth" / f"{fam}_info.json"
                inf = json.loads(ip.read_text()) if ip.exists() else {}
                r.update(
                    run="S0",
                    epochs=14,
                    n_tiles=2000,
                    gen="v1",
                    train_min=inf.get("train_min"),
                    conf=s0_conf.get(fam),
                    val_F1=None,
                )
                rows.append(r)
                continue
            base = run_dir(tag.split("_ep")[0] if ep else tag, fam)
            ip = base / "info.json"
            if not ip.exists():
                continue
            rd_info = json.loads(ip.read_text())
            r.update(
                run=tag,
                epochs=rd_info["epochs"] if ep is None else ep,
                n_tiles=rd_info["n_tiles"],
                gen=rd_info["gen"],
                seed=rd_info.get("seed", 0),
                train_min=rd_info["train_min"],
                shown_images=rd_info["n_train"] * (rd_info["epochs"] if ep is None else ep),
                n_train=rd_info["n_train"],
                conf=rd_info["conf"],
                val_F1=rd_info["val_F1"],
            )
            if ep is not None:
                epj = json.loads((base / "epochs.json").read_text())[str(ep)]
                r.update(conf=epj["conf"], val_F1=epj["val_F1"], train_min=None)
                r["train_min_total"] = rd_info["train_min"]
                epoch_rows.append(r)
            rows.append(r)
    summ = seed_summary(rows)
    (OUT2 / "results_seeds.json").write_text(json.dumps(summ, indent=1, default=float))
    rows += summ["rows"]
    (OUT2 / f"{out_name}.json").write_text(json.dumps(rows, indent=1, default=float))
    cols = [
        "run",
        "family",
        "epoch",
        "conf",
        "val_F1",
        "P",
        "R",
        "F1",
        "F1_strict",
        "mAP50",
        "shown_images",
    ]
    with open(OUT2 / f"{out_name}_epochs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in sorted(epoch_rows, key=lambda r: (r["run"], r["family"], r["epochs"])):
            w.writerow(
                [
                    r["run"],
                    r["family"],
                    r["epochs"],
                    r["conf"],
                    f"{r['val_F1']:.4f}",
                    f"{r['P']:.4f}",
                    f"{r['R']:.4f}",
                    f"{r['F1']:.4f}",
                    f"{r['F1_strict']:.4f}" if r["F1_strict"] is not None else "",
                    f"{r['mAP50']:.4f}",
                    r["shown_images"],
                ]
            )
    print(f"{len(rows)} строк -> {OUT2 / (out_name + '.json')}", flush=True)


# ------------------------------------------------------------------ CLI


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=list(yc.ALL_FAMILIES))
    ap.add_argument("--init", default="coco", help="coco или путь к весам")
    ap.add_argument("--gen", choices=list(ms.GEN_VERSIONS), default="v2")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0, help="seed синтетики и обучения")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--save-period", type=int, default=-1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--tag")
    ap.add_argument("--eval-epochs", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--evaluate", action="store_true", help="после прогона оценить метод r2_<tag>")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--reeval", action="store_true")
    ap.add_argument("--out", default="results_s1")
    a = ap.parse_args()
    if a.collect:
        collect(a.out, a.reeval)
        return
    if not (a.family and a.tag):
        raise SystemExit("нужны --family и --tag")
    if a.eval_epochs:
        eval_epochs(a)
    else:
        train_and_predict(a)
        if a.evaluate:
            run_eval(f"r2_{a.tag}")


if __name__ == "__main__":
    main()
