"""دوال مشتركة. لا تستورد من السكربتات الرقمية؛ كل المنطق المشترك هنا."""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None):
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_logger(name, log_file="run.log"):
    (ROOT / "logs").mkdir(exist_ok=True)
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s | %(name)s | %(message)s")
        for h in (logging.FileHandler(ROOT / "logs" / log_file, encoding="utf-8"),
                  logging.StreamHandler()):
            h.setFormatter(fmt)
            logger.addHandler(h)
    return logger


def load_data(cfg):
    df = pd.read_csv(ROOT / cfg["data_path"], parse_dates=[cfg["time_col"]])
    df["month"] = df[cfg["time_col"]].dt.to_period("M")
    return df.sort_values(cfg["time_col"]).reset_index(drop=True)


def split_dev_test(df, cfg):
    """Dev = قبل test_start. Test = من test_start. الاختبار لا يُستخدم إلا في النهاية."""
    cut = pd.Timestamp(cfg["split"]["test_start"])
    t = cfg["time_col"]
    return df[df[t] < cut].copy(), df[df[t] >= cut].copy()


def temporal_folds(dev, n_folds):
    """Expanding window: نقسم أشهر Dev إلى n_folds+1 كتل متتالية.
    fold k يتدرب على الكتل 0..k ويتحقق على الكتلة k+1. لا يتقاطع الزمن أبدًا."""
    months = np.array(sorted(dev["month"].unique()))
    chunks = np.array_split(months, n_folds + 1)
    folds = []
    for k in range(n_folds):
        tr_m = np.concatenate(chunks[: k + 1])
        va_m = chunks[k + 1]
        tr = np.where(dev["month"].isin(tr_m))[0]
        va = np.where(dev["month"].isin(va_m))[0]
        folds.append((tr, va))
    return folds


def feature_cols(df, cfg, extra_drop=()):
    exclude = set(cfg["drop_cols"]) | set(cfg["leakage_cols"]) | set(extra_drop) | {
        cfg["target"], cfg["time_col"], "month"}
    return [c for c in df.columns if c not in exclude]


# ---------- التكلفة ----------
def select_top_capacity(scores, groups, capacity):
    """يختار أعلى capacity من كل شهر (القيد التشغيلي: 20% من العضويات المنتهية)."""
    s = pd.Series(np.asarray(scores), index=range(len(scores)))
    g = pd.Series(np.asarray(groups), index=s.index)
    sel = np.zeros(len(s), dtype=bool)
    for _, idx in g.groupby(g).groups.items():
        k = int(np.floor(capacity * len(idx)))
        if k > 0:
            top = s.loc[idx].sort_values(ascending=False, kind="mergesort").index[:k]
            sel[list(top)] = True
    return sel


def net_saving(y, selected, costs):
    """الصافي بالريال: كل مكالمة تكلّف call. تنقذ success_rate من اللي كانوا سيلغون (قيمة lapse لكل واحد)."""
    y = np.asarray(y)
    sel = np.asarray(selected, dtype=bool)
    calls = int(sel.sum())
    tp = int(y[sel].sum())
    gain = tp * costs["success_rate"] * costs["lapse"]
    return gain - calls * costs["call"], calls, tp


def decision_metrics(y, selected, costs):
    y = np.asarray(y)
    saving, calls, tp = net_saving(y, selected, costs)
    n = len(y)
    return {
        "n": n,
        "calls": calls,
        "coverage": calls / n,
        "precision": tp / calls if calls else float("nan"),
        "recall": tp / y.sum() if y.sum() else float("nan"),
        "net_saving_sar": saving,
        "saving_per_1000": saving / n * 1000,
    }
