"""المرحلة 8: مقارنة النماذج على صفوف مطابقة مع فاصل ثقة 95% وحد أثر أدنى محدد مسبقًا.
Dev فقط (صفوف التحقق المجمّعة). الاختبار لا يُفتح."""
import numpy as np
import pandas as pd

import utils

cfg = utils.load_config()
log = utils.get_logger("05_comparison")
SEED = cfg["seed"]
T, costs = cfg["target"], cfg["costs"]
BREAK_EVEN = costs["call"] / (costs["success_rate"] * costs["lapse"])
MIN_EFFECT = cfg["min_worthwhile_effect_sar_per_1000"] / 1000      # ريال لكل عضوية، محدد في config قبل التجربة
N_BOOT = 5000

df = utils.load_data(cfg)
dev, _ = utils.split_dev_test(df, cfg)
folds = utils.temporal_folds(dev, cfg["split"]["n_folds"], cfg["split"]["gap_months"])
feats = utils.feature_cols(df, cfg)

# ---------- التنبؤات المطابقة (نفس الصفوف لكل النماذج) ----------
oof = pd.read_csv(utils.ROOT / "artifacts" / "results" / "03_oof_predictions.csv")
base = dev[["row_id", "member_id", "month", "visits_last_30d"]]
wide = oof.pivot(index="row_id", columns="model", values="p").reset_index()
M = base.merge(wide, on="row_id").merge(oof[oof.model == "no_action"][["row_id", "y"]], on="row_id")
M = M.sort_values("row_id").reset_index(drop=True)

# التعديل المُجرَّب في 04 (تفاعل plan × visits) يُعاد حسابه هنا ليدخل في المقارنة
plans = sorted(dev["plan"].unique())
dev2 = dev.copy()
for p in plans:
    dev2[f"visits_x_{p}"] = dev2["visits_last_30d"] * (dev2["plan"] == p)
feats2 = feats + [f"visits_x_{p}" for p in plans]
parts = []
for tr, va in folds:
    m = utils.build_pipeline("linear", dev2[feats2], cfg)
    m.fit(dev2.iloc[tr][feats2], dev2.iloc[tr][T])
    v = dev2.iloc[va]
    parts.append(pd.DataFrame({"row_id": v.row_id.values, "logistic_interaction": m.predict_proba(v[feats2])[:, 1]}))
M = M.merge(pd.concat(parts), on="row_id").sort_values("row_id").reset_index(drop=True)
M["rule_low_visits"] = -M["visits_last_30d"].astype(float)
log.info("Matched validation rows: %d | members: %d", len(M), M.member_id.nunique())

# ---------- المنفعة لكل صف تحت السياسة المجمّدة ----------
def per_row_saving(score, min_score):
    sel = utils.select_top_capacity(score, M["month"].values, costs["capacity"], min_score=min_score)
    return sel * (M["y"].values * costs["success_rate"] * costs["lapse"] - costs["call"])

S = {
    "rule_low_visits": per_row_saving(M["rule_low_visits"].values, None),
    "logistic_regression": per_row_saving(M["logistic_regression"].values, BREAK_EVEN),
    "gradient_boosting": per_row_saving(M["gradient_boosting"].values, BREAK_EVEN),
    "logistic_interaction": per_row_saving(M["logistic_interaction"].values, BREAK_EVEN),
}
for k, v in S.items():
    log.info("%-22s mean saving per row = %.3f SAR (= %.0f per 1000)", k, v.mean(), v.mean() * 1000)

# ---------- bootstrap مقترن على مستوى العضو ----------
# نعيد سحب الأعضاء (مو الصفوف) لأن العضو الواحد له عدة صفوف غير مستقلة.
codes, uniq = pd.factorize(M["member_id"])
n_m = len(uniq)
cnt = np.bincount(codes, minlength=n_m).astype(float)
rng = np.random.default_rng(SEED)
draws = rng.integers(0, n_m, size=(N_BOOT, n_m))

def paired(challenger, champion):
    d = S[challenger] - S[champion]
    sums = np.bincount(codes, weights=d, minlength=n_m)
    est = d.mean()
    boot = sums[draws].sum(1) / cnt[draws].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return est, lo, hi

log.info("=== قاعدة القرار (محددة مسبقًا): نتبنّى المنافس فقط إذا الحد الأدنى لفاصل الثقة 95%% > %.2f ريال لكل عضوية ===", MIN_EFFECT)
rows = []
for chal, champ in [("gradient_boosting", "logistic_regression"),
                    ("logistic_interaction", "logistic_regression"),
                    ("logistic_regression", "rule_low_visits")]:
    est, lo, hi = paired(chal, champ)
    verdict = "نتبنّى" if lo > MIN_EFFECT else ("لا فرق مؤكد" if lo <= 0 <= hi else "فرق حقيقي لكن أقل من الحد الأدنى" if lo > 0 else "لا نتبنّى")
    rows.append(dict(challenger=chal, champion=champ, diff_per_row=est, ci_low=lo, ci_high=hi,
                     diff_per_1000=est * 1000, min_effect=MIN_EFFECT, decision=verdict))
res = pd.DataFrame(rows)
log.info("\n%s", res.round(3).to_string(index=False))
res.to_csv(utils.ROOT / "artifacts" / "results" / "05_comparison.csv", index=False)
