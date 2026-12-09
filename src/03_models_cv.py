"""المرحلة 5: مقارنة خط الأساس + انحدار لوجستي منتظَم + Gradient Boosting على نفس الـ folds (Dev فقط)."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import utils

cfg = utils.load_config()
log = utils.get_logger("03_models")
np.random.seed(cfg["seed"])
T, costs = cfg["target"], cfg["costs"]
BREAK_EVEN = costs["call"] / (costs["success_rate"] * costs["lapse"])

df = utils.load_data(cfg)
dev, test = utils.split_dev_test(df, cfg)          # test لا يُستخدم هنا أبدًا
folds = utils.temporal_folds(dev, cfg["split"]["n_folds"], cfg["split"]["gap_months"])
feats = utils.feature_cols(df, cfg)                # بدون ids / age / التسرّب / التاريخ
log.info("Features (%d): %s", len(feats), feats)
log.info("Policy: top %.0f%% per month AND p >= break-even %.3f", costs["capacity"] * 100, BREAK_EVEN)

rows, oof = [], []
for k, (tr, va) in enumerate(folds):
    train, val = dev.iloc[tr], dev.iloc[va]
    y = val[T].values
    scores = {
        "no_action": np.full(len(val), train[T].mean()),
        "rule_low_visits": -val["visits_last_30d"].values.astype(float),
    }
    for name, kind in [("logistic_regression", "linear"), ("gradient_boosting", "tree")]:
        m = utils.build_pipeline(kind, dev[feats], cfg)
        m.fit(train[feats], train[T])                 # التعلّم من التدريب فقط
        scores[name] = m.predict_proba(val[feats])[:, 1]

    for name, p in scores.items():
        if name == "no_action":
            sel = np.zeros(len(val), dtype=bool)
        elif name == "rule_low_visits":
            sel = utils.select_top_capacity(p, val["month"].values, costs["capacity"])
        else:
            sel = utils.select_top_capacity(p, val["month"].values, costs["capacity"], min_score=BREAK_EVEN)
        r = utils.decision_metrics(y, sel, costs)
        r.update(model=name, fold=k,
                 AP=average_precision_score(y, p),
                 AUC=roc_auc_score(y, p) if name != "no_action" else 0.5,
                 Brier=brier_score_loss(y, np.clip(p, 0, 1)) if name in ("logistic_regression", "gradient_boosting") else np.nan)
        rows.append(r)
        oof.append(pd.DataFrame({"row_id": val["row_id"].values, "fold": k, "model": name, "p": p, "y": y}))

res = pd.DataFrame(rows)
log.info("\nPER FOLD\n%s", res[["model", "fold", "n", "AP", "AUC", "precision", "recall", "coverage",
                                "saving_per_1000"]].round(3).to_string(index=False))
summ = res.groupby("model").agg(
    AP_mean=("AP", "mean"), AP_std=("AP", "std"),
    AUC_mean=("AUC", "mean"), AUC_std=("AUC", "std"),
    Brier_mean=("Brier", "mean"),
    saving_per_1000_mean=("saving_per_1000", "mean"), saving_per_1000_std=("saving_per_1000", "std"),
).round(4).sort_values("AP_mean", ascending=False)
log.info("\nSUMMARY: mean / std across %d folds\n%s", len(folds), summ.to_string())

out = utils.ROOT / "artifacts" / "results"
out.mkdir(parents=True, exist_ok=True)
res.to_csv(out / "03_models_by_fold.csv", index=False)
summ.to_csv(out / "03_models_summary.csv")
pd.concat(oof).to_csv(out / "03_oof_predictions.csv", index=False)   # صفوف مطابقة لخطوة المقارنة
log.info("Saved 03_* files in artifacts/results (OOF predictions for matched-row comparison).")
