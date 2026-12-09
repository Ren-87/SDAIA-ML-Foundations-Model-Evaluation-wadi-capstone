"""المرحلة النهائية: تقييم واحد على كتلة الاختبار (Test).
النموذج والسياسة (سقف 20% شهريًا + عتبة نقطة التعادل) مجمّدة من التحقق قبل هذا السكربت."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import utils

cfg = utils.load_config()
log = utils.get_logger("06_final_test")
SEED = cfg["seed"]
T, costs = cfg["target"], cfg["costs"]
BREAK_EVEN = costs["call"] / (costs["success_rate"] * costs["lapse"])
gap = cfg["split"]["gap_months"]

df = utils.load_data(cfg)
dev, test = utils.split_dev_test(df, cfg)
feats = utils.feature_cols(df, cfg)

# التدريب النهائي: كل Dev ما عدا آخر gap شهر (نتائجه لم تكن معروفة وقت التنبؤ لأول شهر اختبار)
months = sorted(dev["month"].unique())
train = dev[dev["month"].isin(months[:-gap] if gap else months)]
log.info("Final train rows=%d (%s..%s) | TEST rows=%d (%s..%s)", len(train), train.month.min(), train.month.max(),
         len(test), test.month.min(), test.month.max())
log.info("Frozen policy: logistic regression (C=%s), top %.0f%% per month, p >= %.4f", cfg["models"]["logreg_C"],
         costs["capacity"] * 100, BREAK_EVEN)

model = utils.build_pipeline("linear", dev[feats], cfg)
model.fit(train[feats], train[T])
p = model.predict_proba(test[feats])[:, 1]          # أول وآخر مرة نستخدم الاختبار للتقييم
y = test[T].values

def evaluate(name, scores, min_score):
    sel = utils.select_top_capacity(scores, test["month"].values, costs["capacity"], min_score=min_score)
    m = utils.decision_metrics(y, sel, costs)
    row = np.where(sel, y * costs["success_rate"] * costs["lapse"] - costs["call"], 0.0)
    return dict(model=name, **m), row

res, rows = {}, {}
res["logistic_regression"], rows["logistic_regression"] = evaluate("logistic_regression", p, BREAK_EVEN)
res["rule_low_visits"], rows["rule_low_visits"] = evaluate("rule_low_visits", -test["visits_last_30d"].values.astype(float), None)
res["no_action"] = dict(model="no_action", n=len(y), calls=0, coverage=0.0, precision=np.nan, recall=0.0,
                        net_saving_sar=0.0, saving_per_1000=0.0)
out = pd.DataFrame(res.values())
out["AP"] = [average_precision_score(y, p), np.nan, np.nan]
out["AUC"] = [roc_auc_score(y, p), roc_auc_score(y, -test["visits_last_30d"]), 0.5]
log.info("\nTEST RESULTS\n%s", out.round(3).to_string(index=False))
log.info("Test base rate=%.3f | Brier=%.4f | mean predicted=%.3f", y.mean(), brier_score_loss(y, p), p.mean())

# فرق النموذج عن القاعدة على الاختبار (bootstrap على مستوى العضو)
d = rows["logistic_regression"] - rows["rule_low_visits"]
codes, uniq = pd.factorize(test["member_id"].values)
cnt = np.bincount(codes).astype(float); sums = np.bincount(codes, weights=d)
draws = np.random.default_rng(SEED).integers(0, len(uniq), size=(5000, len(uniq)))
boot = sums[draws].sum(1) / cnt[draws].sum(1)
lo, hi = np.percentile(boot, [2.5, 97.5])
log.info("Test: logistic minus rule = %.3f SAR/row (95%% CI %.3f to %.3f); predefined min effect = %.2f",
         d.mean(), lo, hi, cfg["min_worthwhile_effect_sar_per_1000"] / 1000)

# الشرائح على الاختبار (وصفية)
sel = utils.select_top_capacity(p, test["month"].values, costs["capacity"], min_score=BREAK_EVEN)
t = test.assign(sel=sel, p=p)
sl = []
for c in ["plan", "joined_channel"]:
    for v, z in t.groupby(c):
        m = utils.decision_metrics(z[T].values, z.sel.values, costs)
        sl.append(dict(slice=c, value=v, n=len(z), positives=int(z[T].sum()), rate=z[T].mean(), mean_p=z.p.mean(),
                       recall=m["recall"], precision=m["precision"], saving_per_row=m["net_saving_sar"] / len(z)))
sl = pd.DataFrame(sl)
log.info("\nTEST SLICES\n%s", sl.round(3).to_string(index=False))

R = utils.ROOT / "artifacts" / "results"
out.to_csv(R / "06_test_results.csv", index=False); sl.to_csv(R / "06_test_slices.csv", index=False)
json.dump({"diff_per_row": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi)}, open(R / "06_test_vs_rule.json", "w"))
log.info("Test block opened once. Do not tune anything after this point.")
