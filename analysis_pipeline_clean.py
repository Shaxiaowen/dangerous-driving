"""
网约车司机危险驾驶行为心理预测研究 — 核心分析流程
Transportation Research Part F 投稿版
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.metrics import (f1_score, roc_auc_score, accuracy_score,
                              classification_report)
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample
from xgboost import XGBClassifier
import shap
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# Step 1  数据读取与构念均值计算
# ============================================================

df = pd.read_csv("data.csv", encoding='utf-8-sig')

# 六个预测构念（3题精简量表，skipna=True 自动处理局部缺失）
pred_constructs = {
    "IMP": [...],   # 冲动性
    "SS":  [...],   # 感觉寻求
    "OS":  [...],   # 职业压力感知
    "ED":  [...],   # 精力耗竭
    "FU":  [...],   # 疲劳风险低估
    "PT":  [...],   # 强撑驾驶倾向
}

# 三个DBQ子维度
dbq_constructs = {
    "AV": [...],   # 攻击性违规（4题）
    "GV": [...],   # 一般性违规（4题）
    "CE": [...],   # 认知失误（4题）
}

for name, cols in {**pred_constructs, **dbq_constructs}.items():
    df[name] = df[cols].mean(axis=1)

pred_vars = list(pred_constructs.keys())
dbq_vars  = list(dbq_constructs.keys())

# ============================================================
# Step 2  DBQ三等分风险等级划分
# ============================================================

df["DBQ_total"] = df[dbq_vars].mean(axis=1)
t33 = df["DBQ_total"].quantile(1/3)
t67 = df["DBQ_total"].quantile(2/3)

df["risk_group"] = pd.cut(df["DBQ_total"],
                           bins=[-np.inf, t33, t67, np.inf],
                           labels=["低风险", "中风险", "高风险"])

label_map    = {"低风险": 0, "中风险": 1, "高风险": 2}
df["label"]  = df["risk_group"].map(label_map)

print(f"t33={t33:.4f}, t67={t67:.4f}")
print(df["risk_group"].value_counts().sort_index())

# ============================================================
# Step 3  描述统计与相关分析
# ============================================================

print("\n=== 描述统计 ===")
print(f"{'构念':<6} {'M':>6} {'SD':>6} {'Skew':>7} {'Kurt':>7}")
for v in pred_vars + dbq_vars:
    s = df[v]
    print(f"{v:<6} {s.mean():>6.3f} {s.std():>6.3f} "
          f"{s.skew():>7.3f} {s.kurtosis():>7.3f}")

print("\n=== 预测变量 × DBQ子维度相关 ===")
for pv in pred_vars:
    for dv in dbq_vars:
        r, p = pearsonr(df[pv], df[dv])
        sig  = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else ""
        print(f"  {pv} × {dv}: r={r:.3f}{sig}")

print("\n=== 预测变量间相关 ===")
for i, vi in enumerate(pred_vars):
    for j, vj in enumerate(pred_vars):
        if i < j:
            r, p = pearsonr(df[vi], df[vj])
            sig  = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else ""
            print(f"  {vi} × {vj}: r={r:.3f}{sig}")

# ============================================================
# Step 4  信效度检验（Cronbach α / CR / AVE / Fornell-Larcker）
# ============================================================

def cronbach_alpha(data):
    k         = data.shape[1]
    item_vars = data.var(ddof=1)
    total_var = data.sum(axis=1).var(ddof=1)
    return (k / (k - 1)) * (1 - item_vars.sum() / total_var)

print("\n=== Cronbach α ===")
for name, cols in {**pred_constructs, **dbq_constructs}.items():
    alpha = cronbach_alpha(df[cols].dropna())
    print(f"  {name}: α={alpha:.3f}")

print("\n=== CR 和 AVE（标准化载荷近似法）===")
print(f"{'构念':<6} {'CR':>6} {'AVE':>6} {'√AVE':>6}")
ave_dict = {}
for name, cols in pred_constructs.items():
    data      = df[cols].dropna()
    composite = data.mean(axis=1)
    lambdas   = np.array([data[c].corr(composite) for c in cols])
    CR        = lambdas.sum()**2 / (lambdas.sum()**2 + np.sum(1 - lambdas**2))
    AVE       = np.mean(lambdas**2)
    ave_dict[name] = AVE
    print(f"  {name:<6} {CR:>6.3f} {AVE:>6.3f} {np.sqrt(AVE):>6.3f}")

print("\n=== Fornell-Larcker 判别效度矩阵 ===")
print(f"{'':6}", end="")
for v in pred_vars:
    print(f"  {v:>6}", end="")
print()
for i, vi in enumerate(pred_vars):
    print(f"{vi:<6}", end="")
    for j, vj in enumerate(pred_vars):
        if i == j:
            print(f"  {np.sqrt(ave_dict[vi]):>6.3f}", end="")
        elif i > j:
            r, _ = pearsonr(df[vi], df[vj])
            print(f"  {r:>6.3f}", end="")
        else:
            print(f"  {'':>6}", end="")
    print()

# ============================================================
# Step 5  共同方法偏差检验（Harman 单因子 + CFA模型比较）
# ============================================================

all_items = []
for cols in pred_constructs.values():
    all_items.extend(cols)

pca  = PCA()
pca.fit(df[all_items].dropna())
var1 = pca.explained_variance_ratio_[0] * 100
print(f"\n=== Harman 单因子检验 ===")
print(f"第一主成分方差解释比例: {var1:.2f}% (判断标准: <40%)")

# CFA模型比较法（单因子 vs 六因子）需在R/lavaan中执行：
# fit_6f <- cfa(model_6f, data=df, estimator="MLR", std.lv=TRUE)
# fit_1f <- cfa(model_1f, data=df, estimator="MLR", std.lv=TRUE)
# ΔCFI=0.500, ΔRMSEA=0.097, ΔAIC=1240.8 → CMB影响有限

# ============================================================
# Step 6  机器学习建模（模型1-3 + XGBoost对照）
# ============================================================

demo_vars = [...]   # 人口统计变量列名列表

# 人口统计变量编码
df_enc = df.copy()
for col in demo_vars:
    if df_enc[col].dtype == object:
        df_enc[col] = LabelEncoder().fit_transform(df_enc[col].astype(str))

# DBQ子维度风险标签（三等分）
for sub_col, sub_var in zip(["label_av","label_gv","label_ce"], dbq_vars):
    t33_ = df[sub_var].quantile(0.333)
    t67_ = df[sub_var].quantile(0.667)
    df_enc[sub_col] = pd.cut(df[sub_var],
                              bins=[-np.inf, t33_, t67_, np.inf],
                              labels=[0,1,2]).astype(int)

RF_PARAMS = dict(
    n_estimators=500, max_depth=4,
    min_samples_split=10, min_samples_leaf=5,
    class_weight="balanced", random_state=42
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def evaluate(clf, X_tr, X_te, y_tr, y_te, n_boot=1000):
    """训练 → 训练集5折CV（防数据泄露）→ 测试集 → Bootstrap CI"""
    clf.fit(X_tr, y_tr)
    train_f1 = f1_score(y_tr, clf.predict(X_tr), average="macro")
    cv_f1s   = cross_val_score(clf, X_tr, y_tr, cv=cv, scoring="f1_macro")
    y_pred   = clf.predict(X_te)
    y_prob   = clf.predict_proba(X_te)
    test_f1  = f1_score(y_te, y_pred, average="macro")
    test_auc = roc_auc_score(y_te, y_prob, multi_class="ovr", average="macro")
    test_acc = accuracy_score(y_te, y_pred)
    boot_f1s = []
    for _ in range(n_boot):
        idx = resample(range(len(y_te)), random_state=None)
        if len(set(np.array(y_te)[idx])) < 2:
            continue
        boot_f1s.append(f1_score(np.array(y_te)[idx],
                                  np.array(y_pred)[idx], average="macro"))
    ci_lo, ci_hi = np.percentile(boot_f1s, [2.5, 97.5])
    return {"train_f1": train_f1,
            "cv_mean":  cv_f1s.mean(), "cv_std": cv_f1s.std(),
            "test_f1":  test_f1,
            "ci_lo": ci_lo, "ci_hi": ci_hi,
            "test_auc": test_auc, "test_acc": test_acc,
            "diff": train_f1 - cv_f1s.mean(),
            "y_pred": y_pred, "y_te": y_te}

# 8:2分层划分
X1 = df_enc[pred_vars]; y1 = df_enc["label"]
X1_tr, X1_te, y1_tr, y1_te = train_test_split(
    X1, y1, test_size=0.2, stratify=y1, random_state=42)

# 模型1：主模型
print("\n=== 模型1：主模型 ===")
r1 = evaluate(RandomForestClassifier(**RF_PARAMS), X1_tr, X1_te, y1_tr, y1_te)
print(f"  训练F1={r1['train_f1']:.3f}  CV F1={r1['cv_mean']:.3f}±{r1['cv_std']:.3f}  "
      f"差值={r1['diff']:.3f}")
print(f"  测试Acc={r1['test_acc']:.3f}  F1={r1['test_f1']:.3f} "
      f"[{r1['ci_lo']:.3f},{r1['ci_hi']:.3f}]  AUC={r1['test_auc']:.3f}")
print(classification_report(r1['y_te'], r1['y_pred'],
      target_names=["Low Risk","Medium Risk","High Risk"]))

# 模型2a-2c：DBQ子维度
for tag, label_col, name in [("2a","label_av","Aggressive Violations"),
                               ("2b","label_gv","Ordinary Violations"),
                               ("2c","label_ce","Cognitive Errors")]:
    y_  = df_enc[label_col]
    Xtr_, Xte_, ytr_, yte_ = train_test_split(
        X1, y_, test_size=0.2, stratify=y_, random_state=42)
    r_  = evaluate(RandomForestClassifier(**RF_PARAMS), Xtr_, Xte_, ytr_, yte_)
    print(f"\n=== 模型{tag}：{name} ===")
    print(f"  CV F1={r_['cv_mean']:.3f}±{r_['cv_std']:.3f}  "
          f"AUC={r_['test_auc']:.3f}  Acc={r_['test_acc']:.3f}  "
          f"F1={r_['test_f1']:.3f}  差值={r_['diff']:.3f}")

# 模型3：稳健性模型（+人口统计）
X3 = df_enc[pred_vars + demo_vars]; y3 = df_enc["label"]
X3_tr, X3_te, y3_tr, y3_te = train_test_split(
    X3, y3, test_size=0.2, stratify=y3, random_state=42)
r3 = evaluate(RandomForestClassifier(**RF_PARAMS), X3_tr, X3_te, y3_tr, y3_te)
print(f"\n=== 模型3：稳健性模型 ===")
print(f"  CV F1={r3['cv_mean']:.3f}±{r3['cv_std']:.3f}  "
      f"AUC={r3['test_auc']:.3f}  F1={r3['test_f1']:.3f}  差值={r3['diff']:.3f}")

# XGBoost对照
xgb     = XGBClassifier(n_estimators=500, max_depth=3,
                          use_label_encoder=False, eval_metric="mlogloss",
                          random_state=42)
xgb.fit(X1_tr, y1_tr)
xgb_cv  = cross_val_score(xgb, X1_tr, y1_tr, cv=cv, scoring="f1_macro")
xgb_auc = roc_auc_score(y1_te, xgb.predict_proba(X1_te),
                          multi_class="ovr", average="macro")
print(f"\n=== XGBoost 对照 ===")
print(f"  CV F1={xgb_cv.mean():.3f}±{xgb_cv.std():.3f}  AUC={xgb_auc:.3f}")

# ============================================================
# Step 7  SHAP 可解释性分析
# ============================================================

rf_main = RandomForestClassifier(**RF_PARAMS)
rf_main.fit(X1_tr, y1_tr)

explainer   = shap.TreeExplainer(rf_main)
shap_values = explainer.shap_values(X1)   # shape: (n, p, 3)
shap_high   = shap_values[:, :, 2]         # 高风险类

# 7a. 全局特征重要性
mean_abs = np.abs(shap_high).mean(axis=0)
print("\n=== 全局SHAP重要性（高风险类）===")
for name, val in sorted(zip(pred_vars, mean_abs), key=lambda x: -x[1]):
    print(f"  {name}: mean|φ|={val:.4f}")

# 各类别SHAP重要性
for cls_idx, cls_name in enumerate(["Low Risk","Medium Risk","High Risk"]):
    sv_cls = shap_values[:, :, cls_idx]
    rank   = pd.Series(np.abs(sv_cls).mean(axis=0),
                       index=pred_vars).sort_values(ascending=False)
    print(f"\n  {cls_name}:")
    for feat, val in rank.items():
        print(f"    {feat}: {val:.4f}")

# 7b. 跨DBQ子维度SHAP重要性
print("\n=== 跨DBQ子维度SHAP重要性（高风险类）===")
print(f"{'特征':<6}", end="")
for sub in ["AV","GV","CE"]:
    print(f"  {sub:>8}", end="")
print()

shap_subdim = {}
for sub_col, label_col in zip(["AV","GV","CE"],
                                ["label_av","label_gv","label_ce"]):
    y_sub = df_enc[label_col]
    Xtr_s, _, ytr_s, _ = train_test_split(
        X1, y_sub, test_size=0.2, stratify=y_sub, random_state=42)
    rf_s = RandomForestClassifier(**RF_PARAMS)
    rf_s.fit(Xtr_s, ytr_s)
    sv   = shap.TreeExplainer(rf_s).shap_values(X1)
    shap_subdim[sub_col] = np.abs(sv[:, :, 2]).mean(axis=0)

for i, feat in enumerate(pred_vars):
    print(f"{feat:<6}", end="")
    for sub in ["AV","GV","CE"]:
        print(f"  {shap_subdim[sub][i]:>8.4f}", end="")
    print()

# 7c. SHAP依赖图分段均值（非线性形态）
print("\n=== SHAP依赖图分段均值（高风险类）===")
for feat, idx in zip(pred_vars, range(len(pred_vars))):
    fv   = X1[feat].values
    sv   = shap_high[:, idx]
    q33  = np.percentile(fv, 33)
    q67  = np.percentile(fv, 67)
    lo   = sv[fv <= q33].mean()
    mi   = sv[(fv > q33) & (fv <= q67)].mean()
    hi   = sv[fv > q67].mean()
    print(f"  {feat}: Low={lo:.4f}  Mid={mi:.4f}  High={hi:.4f}  "
          f"Lo→Mi={mi-lo:+.4f}  Mi→Hi={hi-mi:+.4f}")

# 7d. SHAP值组间差异（Kruskal-Wallis + 事后检验）
shap_df        = pd.DataFrame(shap_high, columns=pred_vars)
shap_df["label"] = df["label"].values

print("\n=== SHAP值组间差异（Kruskal-Wallis）===")
print(f"{'特征':<6} {'Low Risk':>14} {'Mid Risk':>14} "
      f"{'High Risk':>14}  {'H':>7}  {'p':>8}  {'sig':>5}")
for feat in pred_vars:
    g0 = shap_df[shap_df["label"]==0][feat].values
    g1 = shap_df[shap_df["label"]==1][feat].values
    g2 = shap_df[shap_df["label"]==2][feat].values
    H, p = stats.kruskal(g0, g1, g2)
    sig  = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else "ns"
    print(f"  {feat:<6} {g0.mean():>6.3f}±{g0.std():.3f}  "
          f"{g1.mean():>6.3f}±{g1.std():.3f}  "
          f"{g2.mean():>6.3f}±{g2.std():.3f}  "
          f"{H:>7.2f}  {p:>8.4f}  {sig:>5}")

# 事后两两比较（Bonferroni校正）
print("\n=== 事后两两比较 ===")
pairs = [("Low","Mid",0,1),("Low","High",0,2),("Mid","High",1,2)]
for feat in pred_vars:
    print(f"  {feat}:")
    for g1n, g2n, l1, l2 in pairs:
        a    = shap_df[shap_df["label"]==l1][feat].values
        b    = shap_df[shap_df["label"]==l2][feat].values
        _, p = stats.mannwhitneyu(a, b, alternative='two-sided')
        p_adj = min(p*3, 1.0)
        sig   = "***" if p_adj<.001 else "**" if p_adj<.01 else "*" if p_adj<.05 else "ns"
        print(f"    {g1n} vs {g2n}: p_adj={p_adj:.4f} {sig}")

# ============================================================
# Step 8  三类风险群体心理特征比较（z-score）
# ============================================================

for feat in pred_vars:
    df[feat+"_z"] = (df[feat] - df[feat].mean()) / df[feat].std()

print("\n=== z-score标准化后各组均值±SE ===")
print(f"{'特征':<6}", end="")
for g in ["低风险","中风险","高风险"]:
    print(f"  {g:>14}", end="")
print()
for feat in pred_vars:
    print(f"  {feat:<6}", end="")
    for g in ["低风险","中风险","高风险"]:
        vals = df[df["risk_group"]==g][feat+"_z"].values
        print(f"  {vals.mean():>+.3f}±{stats.sem(vals):.3f}", end="")
    print()

print("\n=== 组间差异检验（Kruskal-Wallis）===")
for feat in pred_vars:
    groups = [df[df["risk_group"]==g][feat].values
              for g in ["低风险","中风险","高风险"]]
    H, p = stats.kruskal(*groups)
    sig  = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else "ns"
    print(f"  {feat}: H={H:.2f}, p={p:.4f} {sig}")
