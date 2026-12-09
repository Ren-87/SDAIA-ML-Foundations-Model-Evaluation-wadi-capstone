"""المراحل 6 و7: PR + المعايرة + اختيار العتبة بالتكاليف + تحليل الأخطاء بالشرائح + تجربة تعديل واحد.
كله على بيانات التحقق (Dev) فقط؛ الاختبار لا يُفتح."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

import utils

cfg = utils.load_config()
log = utils.get_logger("04_threshold")
np.random.seed(cfg["seed"])
T, costs = cfg["target"], cfg["costs"]
BREAK_EVEN = costs["call"] / (costs["success_rate"] * costs["lapse"])
FIG = utils.ROOT / "figures"; FIG.mkdir(exist_ok=True)
OUT = utils.ROOT / "artifacts" / "results"

df = utils.load_data(cfg)
dev, _ = utils.split_dev_test(df, cfg)
folds = utils.temporal_folds(dev, cfg["split"]["n_folds"], cfg["split"]["gap_months"])
feats = utils.feature_cols(df, cfg)

# تنبؤات التحقق من الخطوة 3 (نفس الـ folds)
oof = pd.read_csv(OUT / "03_oof_predictions.csv")
attrs = dev[["row_id", "month", "plan", "club", "joined_channel", "visits_last_30d"]]
P = {m: oof[oof.model == m].merge(attrs, on="row_id").sort_values("row_id").reset_index(drop=True)
     for m in ["logistic_regression", "gradient_boosting"]}
assert P["logistic_regression"].row_id.equals(P["gradient_boosting"].row_id)   # صفوف مطابقة
y = P["logistic_regression"].y.values
log.info("Validation rows (pooled folds): %d | lapse rate %.3f", len(y), y.mean())

# ---------- 1) منحنى Precision-Recall ----------
plt.figure(figsize=(6, 5))
for m, d in P.items():
    pr, rc, _ = precision_recall_curve(d.y, d.p)
    plt.plot(rc, pr, label=f"{m} (AP={average_precision_score(d.y, d.p):.3f})")
plt.axhline(y.mean(), ls="--", c="gray", label=f"prevalence {y.mean():.3f}")
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall (validation, pooled folds)")
plt.legend(); plt.tight_layout(); plt.savefig(FIG / "precision_recall.png", dpi=120); plt.close()

# ---------- 2) منحنى المعايرة ----------
plt.figure(figsize=(6, 5)); plt.plot([0, 1], [0, 1], "--", c="gray", label="perfect")
for m, d in P.items():
    f, mp = calibration_curve(d.y, d.p, n_bins=10, strategy="quantile")
    plt.plot(mp, f, "o-", label=m)
    log.info("Calibration %-20s mean predicted %.3f vs observed %.3f", m, d.p.mean(), d.y.mean())
plt.xlabel("Predicted probability"); plt.ylabel("Observed frequency"); plt.title("Calibration (validation)")
plt.legend(); plt.tight_layout(); plt.savefig(FIG / "calibration.png", dpi=120); plt.close()

# ---------- 3) اختيار العتبة بالتكاليف ----------
log.info("=== Threshold selection (validation) | break-even p = %.4f ===", BREAK_EVEN)
d = P["logistic_regression"]
rows = []
for t in np.r_[0, BREAK_EVEN, np.arange(0.20, 0.61, 0.05)]:
    sel = utils.select_top_capacity(d.p.values, d.month.values, costs["capacity"], min_score=t)
    r = utils.decision_metrics(y, sel, costs); r["threshold"] = round(float(t), 4); rows.append(r)
sweep = pd.DataFrame(rows)
log.info("\n%s", sweep[["threshold", "calls", "coverage", "precision", "recall", "saving_per_1000",
                        "net_saving_sar"]].round(3).to_string(index=False))
best = sweep.saving_per_1000.max()
flat = sweep[np.isclose(sweep.saving_per_1000, best)]
log.info("أعلى توفير %.1f لكل 1000 عضو، ويتكرر لكل العتبات من %.4f إلى %.2f (قيد السعة 20%% هو اللي يحدد القرار).",
         best, flat.threshold.min(), flat.threshold.max())
THRESHOLD = BREAK_EVEN      # الأدنى اقتصاديًا ضمن المنطقة المسطّحة؛ يُجمَّد قبل فتح الاختبار
log.info("العتبة المجمّدة = %.4f (نقطة التعادل) + سقف 20%% شهريًا.", THRESHOLD)
sweep.to_csv(OUT / "04_threshold_sweep.csv", index=False)
plt.figure(figsize=(6, 4)); plt.plot(sweep.threshold, sweep.saving_per_1000, "o-")
plt.axvline(BREAK_EVEN, ls="--", c="gray", label="break-even 0.167")
plt.xlabel("Threshold (with 20% monthly cap)"); plt.ylabel("SAR saved per 1000 members"); plt.legend()
plt.tight_layout(); plt.savefig(FIG / "threshold_saving.png", dpi=120); plt.close()

# ---------- 4) تحليل الأخطاء بالشرائح ----------
def policy(d, thr):
    return utils.select_top_capacity(d.p.values, d.month.values, costs["capacity"], min_score=thr)

def slice_table(d, sel, cols=("plan", "joined_channel", "club")):
    out = []
    for c in cols:
        for v, z in d.assign(sel=sel).groupby(c):
            m = utils.decision_metrics(z.y.values, z.sel.values, costs)
            neg = (z.y == 0).sum(); fp = int(((z.sel == 1) & (z.y == 0)).sum())
            out.append(dict(slice=c, value=v, n=len(z), positives=int(z.y.sum()), rate=z.y.mean(),
                            mean_p=z.p.mean(), recall=m["recall"], precision=m["precision"],
                            FPR=fp / neg, coverage=m["coverage"], saving_per_row=m["net_saving_sar"] / len(z)))
    return pd.DataFrame(out)

sel0 = policy(d, THRESHOLD)
s0 = slice_table(d, sel0)
log.info("\n=== Slices (logistic regression, frozen policy) ===\n%s", s0.round(3).to_string(index=False))
s0.to_csv(OUT / "04_slices_before.csv", index=False)

elig = s0[s0.positives >= 100]
weak = elig.loc[elig.recall.idxmin()]
log.info("أضعف شريحة (أقل recall بين الشرائح ذات ≥100 حالة): %s=%s | recall=%.3f | coverage=%.3f | rate=%.3f | mean_p=%.3f",
         weak["slice"], weak.value, weak.recall, weak.coverage, weak.rate, weak.mean_p)
w = d[d[weak["slice"]] == weak.value]
rest = d[d[weak["slice"]] != weak.value]
log.info("التشخيص (وصفي لا سببي): الشريحة الضعيفة: mean_p=%.3f مقابل rate=%.3f (فرق معايرة %.3f)؛ بقية الصفوف: mean_p=%.3f مقابل rate=%.3f",
         w.p.mean(), w.y.mean(), w.y.mean() - w.p.mean(), rest.p.mean(), rest.y.mean())
log.info("متوسط الزيارات في الشريحة %.2f مقابل %.2f لبقية الصفوف", w.visits_last_30d.mean(), rest.visits_last_30d.mean())

# ---------- 5) تجربة تعديل واحد: تفاعل الخطة مع الزيارات ----------
# فرضية مسبقة: ميل علاقة الزيارات بالإلغاء يختلف بين الخطط، والنموذج الخطي لا يلتقطه.
plans = sorted(dev["plan"].unique())
dev2 = dev.copy()
for p in plans:
    dev2[f"visits_x_{p}"] = dev2["visits_last_30d"] * (dev2["plan"] == p)
feats2 = feats + [f"visits_x_{p}" for p in plans]
parts = []
for k, (tr, va) in enumerate(folds):
    m = utils.build_pipeline("linear", dev2[feats2], cfg)
    m.fit(dev2.iloc[tr][feats2], dev2.iloc[tr][T])
    v = dev2.iloc[va]
    parts.append(pd.DataFrame({"row_id": v.row_id.values, "p": m.predict_proba(v[feats2])[:, 1]}))
new = pd.concat(parts)
d2 = d.drop(columns="p").merge(new, on="row_id").sort_values("row_id").reset_index(drop=True)
assert d2.row_id.equals(d.row_id)
sel2 = policy(d2, THRESHOLD)
s1 = slice_table(d2, sel2)
cmp = s0[["slice", "value", "n", "positives", "recall", "saving_per_row"]].merge(
    s1[["slice", "value", "recall", "saving_per_row"]], on=["slice", "value"], suffixes=("", "_new"))
cmp["recall_change"] = cmp.recall_new - cmp.recall
cmp["saving_change"] = cmp.saving_per_row_new - cmp.saving_per_row
log.info("\n=== أثر التعديل (تفاعل plan×visits) على كل الشرائح ===\n%s", cmp.round(3).to_string(index=False))
ov0, ov1 = utils.decision_metrics(y, sel0, costs), utils.decision_metrics(y, sel2, costs)
log.info("إجمالي: قبل AP=%.4f AUC=%.4f saving/1000=%.1f | بعد AP=%.4f AUC=%.4f saving/1000=%.1f",
         average_precision_score(y, d.p), roc_auc_score(y, d.p), ov0["saving_per_1000"],
         average_precision_score(y, d2.p), roc_auc_score(y, d2.p), ov1["saving_per_1000"])
log.info("أكبر انخفاض recall في أي شريحة: %.3f | أكبر ارتفاع: %.3f | شرائح تحسّنت %d من %d",
         cmp.recall_change.min(), cmp.recall_change.max(), int((cmp.recall_change > 0).sum()), len(cmp))
cmp.to_csv(OUT / "04_slices_change.csv", index=False)
log.info("Saved figures: precision_recall.png, calibration.png, threshold_saving.png")
