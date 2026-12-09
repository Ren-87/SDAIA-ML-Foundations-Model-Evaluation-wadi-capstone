"""المرحلة 4: تدقيق التسرّب. نستخدم بيانات Dev فقط (الاختبار لا يُفتح)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

import utils

cfg = utils.load_config()
log = utils.get_logger("02_leakage")
np.random.seed(cfg["seed"])
T = cfg["target"]

df = utils.load_data(cfg)
dev, test = utils.split_dev_test(df, cfg)
folds = utils.temporal_folds(dev, cfg["split"]["n_folds"], cfg["split"]["gap_months"])
out = utils.ROOT / "artifacts" / "results"
out.mkdir(parents=True, exist_ok=True)

# ---------- 1) كشف: AUC لكل عمود لوحده ----------
log.info("=== 1) Single-column AUC (dev only) ===")
rows = []
for c in dev.select_dtypes(include="number").columns:
    if c in (T, "row_id"):
        continue
    d = dev[[c, T]].dropna()
    a = roc_auc_score(d[T], d[c])
    rows.append({"column": c, "auc": a, "strength": abs(a - 0.5) + 0.5})
single = pd.DataFrame(rows).sort_values("strength", ascending=False)
log.info("\n%s", single.round(3).to_string(index=False))
single.to_csv(out / "02_single_column_auc.csv", index=False)

# ---------- 2) exit_survey_score ----------
log.info("=== 2) exit_survey_score vs lapsed ===")
log.info("\n%s", pd.crosstab(dev[T], dev["exit_survey_score"]).to_string())
log.info("الاستنتاج: 0 يظهر فقط عند من جدّد، و1..5 فقط عند من ألغى => يُملأ بعد الإلغاء (غير متاح وقت التنبؤ).")

# ---------- 3) member_lapse_rate ----------
log.info("=== 3) member_lapse_rate ===")
n_dev = dev["member_id"].map(dev["member_id"].value_counts())
one = dev[n_dev == 1]
log.info("أعضاء لهم صف واحد في Dev: %d | النسبة = تسمية الصف نفسه في %.1f%% منهم",
         len(one), 100 * (one["member_lapse_rate"] == one[T]).mean())
dev_mean = dev.groupby("member_id")[T].transform("mean")
log.info("تطابق مع متوسط إلغاء العضو داخل Dev (يشمل الصف الحالي): %.1f%%",
         100 * np.isclose(dev["member_lapse_rate"], dev_mean, atol=0.00051).mean())
# تشخيص واحد على كل الصفوف لتفسير التطابق الجزئي أعلاه؛ لا يدخل في أي اختيار نموذج
full_mean = df.groupby("member_id")[T].transform("mean")
log.info("تشخيص: التطابق مع متوسط إلغاء العضو عبر كل الصفوف (حاضر + مستقبل): %.1f%%",
         100 * np.isclose(df["member_lapse_rate"], full_mean, atol=0.00051).mean())
# النسخة المشروعة: معدل الإلغاء في صفوف العضو السابقة فقط
d = dev.sort_values(["period_end", "row_id"]).copy()
g = d.groupby("member_id")[T]
d["past_rate"] = (g.cumsum() - d[T]) / g.cumcount()
has = d["past_rate"].notna()
log.info("AUC للعمود كما هو: %.3f | AUC للنسخة المشروعة (الماضي فقط، لمن له تاريخ=%.0f%% من الصفوف): %.3f",
         roc_auc_score(d[T], d["member_lapse_rate"]), 100 * has.mean(),
         roc_auc_score(d.loc[has, T], d.loc[has, "past_rate"]))

# ---------- 4) الأداء قبل وبعد الإزالة ----------
log.info("=== 4) AUC قبل وبعد الإزالة (انحدار لوجستي، نفس folds) ===")
base_feats = utils.feature_cols(df, cfg)           # بدون التسرّب
leaks = cfg["leakage_cols"]
stages = [("both leaks kept", base_feats + leaks),
          ("remove exit_survey_score", base_feats + ["member_lapse_rate"]),
          ("remove both (clean)", base_feats)]
res = []
for name, feats in stages:
    aucs = []
    for tr, va in folds:
        m = utils.build_pipeline("linear", dev[feats], cfg)
        m.fit(dev.iloc[tr][feats], dev.iloc[tr][T])
        aucs.append(roc_auc_score(dev.iloc[va][T], m.predict_proba(dev.iloc[va][feats])[:, 1]))
    res.append({"stage": name, "mean_auc": np.mean(aucs), "std_auc": np.std(aucs, ddof=1),
                **{f"fold{i}": a for i, a in enumerate(aucs)}})
audit = pd.DataFrame(res)
audit["change_vs_prev"] = audit["mean_auc"].diff()
log.info("\n%s", audit[["stage", "mean_auc", "std_auc", "change_vs_prev"]].round(4).to_string(index=False))
audit.to_csv(out / "02_leakage_before_after.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(audit["stage"], audit["mean_auc"], yerr=audit["std_auc"], capsize=4)
ax.set_ylim(0.5, 1.02); ax.set_ylabel("Mean validation ROC AUC")
ax.set_title("Leakage audit: AUC before / after removal")
plt.xticks(rotation=12); plt.tight_layout()
(utils.ROOT / "figures").mkdir(exist_ok=True)
plt.savefig(utils.ROOT / "figures" / "leakage_audit.png", dpi=120)
log.info("Saved figures/leakage_audit.png. القرار: نستبعد %s من كل ما بعد هذه المرحلة.", leaks)
