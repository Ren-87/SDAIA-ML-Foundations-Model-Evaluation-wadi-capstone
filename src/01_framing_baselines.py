"""المرحلة 1 و2: صياغة المهمة + خطوط الأساس (على صفوف التحقق فقط، بدون لمس الاختبار)."""
import json

import numpy as np
import pandas as pd

import utils

cfg = utils.load_config()
log = utils.get_logger("01_framing")
np.random.seed(cfg["seed"])

df = utils.load_data(cfg)
dev, test = utils.split_dev_test(df, cfg)
folds = utils.temporal_folds(dev, cfg["split"]["n_folds"], cfg["split"]["gap_months"])
costs = cfg["costs"]

# ----------س الصياغة ----------
log.info("=== FRAMING ===")
log.info("Decision: أي أعضاء تنتهي عضويتهم الشهر القادم نتصل بهم (محدود بـ %.0f%% منهم).", costs["capacity"] * 100)
log.info("Target: %s | Unit: عضوية واحدة (member_id + period_end) | Moment: بداية الشهر السابق لـ period_end",
         cfg["target"])
log.info("Excluded: ids=%s, leakage=%s", cfg["drop_cols"], cfg["leakage_cols"])
log.info("Rows total=%d dev=%d test=%d (test لم يُفتح)", len(df), len(dev), len(test))
log.info("Break-even prob = call/(success*lapse) = %.3f", costs["call"] / (costs["success_rate"] * costs["lapse"]))

# ---------- خطوط الأساس على صفوف التحقق ----------
def run_baseline(name, score_fn):
    rows = []
    for k, (tr, va) in enumerate(folds):
        v = dev.iloc[va]
        scores = score_fn(dev.iloc[tr], v)
        sel = utils.select_top_capacity(scores, v["month"].values, costs["capacity"]) if scores is not None \
            else np.zeros(len(v), dtype=bool)
        m = utils.decision_metrics(v[cfg["target"]].values, sel, costs)
        m.update(fold=k, baseline=name, base_rate=v[cfg["target"]].mean(),
                 val_months=f"{v['month'].min()}..{v['month'].max()}")
        rows.append(m)
    return rows

baselines = {
    "no_action": lambda tr, v: None,
    # قاعدة بسيطة مسبقة التحديد: أقل زيارات آخر 30 يوم = أعلى خطورة
    "rule_low_visits": lambda tr, v: -v["visits_last_30d"].values,
    # قاعدة ثانية: أكبر انخفاض في الزيارات
    "rule_visit_drop": lambda tr, v: (v["visits_prev_30d"] - v["visits_last_30d"]).values,
}
res = pd.DataFrame([r for n, f in baselines.items() for r in run_baseline(n, f)])

summary = (res.groupby("baseline")
           .agg(saving_per_1000_mean=("saving_per_1000", "mean"),
                saving_per_1000_std=("saving_per_1000", "std"),
                precision_mean=("precision", "mean"),
                recall_mean=("recall", "mean"),
                coverage_mean=("coverage", "mean"))
           .round(3))
log.info("\n%s", res[["baseline", "fold", "val_months", "n", "base_rate", "calls", "precision",
                      "net_saving_sar", "saving_per_1000"]].round(3).to_string(index=False))
log.info("\nSUMMARY (mean/std across %d folds)\n%s", cfg["split"]["n_folds"], summary.to_string())

out = utils.ROOT / "artifacts" / "results"
out.mkdir(parents=True, exist_ok=True)
res.to_csv(out / "01_baselines_by_fold.csv", index=False)
summary.to_csv(out / "01_baselines_summary.csv")
json.dump({"n_dev": len(dev), "n_test": len(test),
           "dev_base_rate": float(dev[cfg["target"]].mean())}, open(out / "01_framing.json", "w"))
