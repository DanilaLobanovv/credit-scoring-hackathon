"""Скоринговая модель для решения об одобрении кредита.

Данные: Default of Credit Card Clients (UCI / OpenML 42477), 30 000 клиентов, таргет — дефолт
в следующем месяце. Модель оценивает PD (вероятность дефолта), по ней строится политика одобрения:
одобряем клиентов с PD ниже порога и выбираем порог по ожидаемой прибыли.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

PAY = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]          # статус просрочки, мес. 1..6 назад
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT = [f"PAY_AMT{i}" for i in range(1, 7)]
COLUMNS = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", *PAY, *BILL, *PAYAMT]
CAT = ["SEX", "EDUCATION", "MARRIAGE"]

# условная экономика продукта (для выбора порога): маржа с хорошего клиента и потеря на дефолте
MARGIN_GOOD, LOSS_BAD = 1.0, 5.0


def load():
    d = fetch_openml(data_id=42477, as_frame=True, parser="liac-arff")
    X = d.data.copy()
    X.columns = COLUMNS
    X = X.astype(float)
    y = d.target.astype(int)
    return X, y


def make_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["EDUCATION"] = X["EDUCATION"].replace({0: 4, 5: 4, 6: 4})   # недокументированные коды -> «другое»
    X["MARRIAGE"] = X["MARRIAGE"].replace({0: 3})
    for c in CAT:
        X[c] = X[c].astype(int).astype(str)
    pay = X[PAY].clip(lower=0)
    X["pay_max_delay"] = pay.max(axis=1)
    X["pay_n_delays"] = (pay > 0).sum(axis=1)
    X["pay_delay_trend"] = pay[PAY[:3]].mean(axis=1) - pay[PAY[3:]].mean(axis=1)  # ухудшается ли
    bill = X[BILL].clip(lower=0)
    X["util_last"] = bill["BILL_AMT1"] / X["LIMIT_BAL"]
    X["util_mean"] = bill.mean(axis=1) / X["LIMIT_BAL"]
    X["util_max"] = bill.max(axis=1) / X["LIMIT_BAL"]
    ratios = [X[PAYAMT[i]] / (X[BILL[i + 1]].clip(lower=0) + 1) for i in range(5)]  # платёж / прошлый счёт
    X["pay_ratio_mean"] = np.clip(np.mean(ratios, axis=0), 0, 5)
    X["pay_ratio_last"] = np.clip(ratios[0], 0, 5)
    X["bill_growth"] = (X["BILL_AMT1"] - X["BILL_AMT6"]) / X["LIMIT_BAL"]
    X["zero_payments"] = (X[PAYAMT] == 0).sum(axis=1)
    return X


def gini(y, p):
    return 2 * roc_auc_score(y, p) - 1


def main():
    REPORTS.mkdir(exist_ok=True)
    X, y = load()
    X = make_features(X)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    print(f"train={len(X_tr)} test={len(X_te)} default rate={y.mean():.3f}")

    num = [c for c in X.columns if c not in CAT]
    logreg = make_pipeline(
        ColumnTransformer([("num", StandardScaler(), num), ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)]),
        LogisticRegression(max_iter=3000, C=0.3),
    )
    raw_cols = COLUMNS  # бейзлайн на исходных признаках, чтобы оценить вклад feature engineering
    logreg_raw = make_pipeline(
        ColumnTransformer([("num", StandardScaler(), [c for c in raw_cols if c not in CAT]),
                           ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)]),
        LogisticRegression(max_iter=3000, C=0.3),
    )
    logreg_raw.fit(X_tr[raw_cols], y_tr)
    logreg.fit(X_tr, y_tr)

    # CatBoost: 5-fold CV -> OOF-оценка, число деревьев, усреднение фолдов на тесте
    oof = np.zeros(len(X_tr))
    test_pred = np.zeros(len(X_te))
    for tr_idx, va_idx in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_tr, y_tr):
        m = CatBoostClassifier(iterations=3000, learning_rate=0.03, depth=5, l2_leaf_reg=10,
                               eval_metric="AUC", random_seed=SEED, verbose=0, od_type="Iter", od_wait=200)
        m.fit(X_tr.iloc[tr_idx], y_tr.iloc[tr_idx], cat_features=CAT,
              eval_set=(X_tr.iloc[va_idx], y_tr.iloc[va_idx]))
        oof[va_idx] = m.predict_proba(X_tr.iloc[va_idx])[:, 1]
        test_pred += m.predict_proba(X_te)[:, 1] / 5
    imp = pd.Series(m.get_feature_importance(), index=X_tr.columns).sort_values(ascending=False)

    preds = {
        "LogReg (сырые признаки)": logreg_raw.predict_proba(X_te[raw_cols])[:, 1],
        "LogReg (+ feature engineering)": logreg.predict_proba(X_te)[:, 1],
        "CatBoost (5-fold ансамбль)": test_pred,
    }
    res = {k: {"roc_auc": round(roc_auc_score(y_te, p), 4), "gini": round(gini(y_te, p), 4)} for k, p in preds.items()}
    res["_catboost_oof"] = {"roc_auc": round(roc_auc_score(y_tr, oof), 4), "gini": round(gini(y_tr, oof), 4)}
    print(pd.DataFrame(res).T.to_string())

    # --- политика одобрения: одобряем тех, у кого PD < порога
    p = test_pred
    yt = y_te.to_numpy()
    grid = np.quantile(p, np.linspace(0.05, 1.0, 96))
    rows = []
    for thr in grid:
        appr = p <= thr
        bad = yt[appr].mean() if appr.any() else 0
        profit = (MARGIN_GOOD * ((yt == 0) & appr).sum() - LOSS_BAD * ((yt == 1) & appr).sum()) / len(yt)
        rows.append({"threshold": thr, "approval_rate": appr.mean(), "default_rate_approved": bad, "profit": profit})
    pol = pd.DataFrame(rows)
    best = pol.loc[pol["profit"].idxmax()]
    approve_all = pol.iloc[-1]
    res["_policy"] = {
        "assumption": f"маржа с хорошего = {MARGIN_GOOD}, потеря на дефолте = {LOSS_BAD}",
        "best_threshold_pd": round(float(best.threshold), 3),
        "approval_rate": round(float(best.approval_rate), 3),
        "default_rate_approved": round(float(best.default_rate_approved), 3),
        "default_rate_if_approve_all": round(float(approve_all.default_rate_approved), 3),
        "profit_per_applicant": round(float(best.profit), 3),
        "profit_if_approve_all": round(float(approve_all.profit), 3),
    }
    print(json.dumps(res["_policy"], indent=2, ensure_ascii=False))
    (REPORTS / "metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    imp.round(2).to_csv(REPORTS / "feature_importance.csv", header=["importance"])

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(pol.approval_rate, pol.default_rate_approved)
    ax[0].set(xlabel="Доля одобренных", ylabel="Доля дефолтов среди одобренных", title="Approval vs bad rate")
    ax[1].plot(pol.approval_rate, pol.profit)
    ax[1].axvline(best.approval_rate, ls="--", c="gray")
    ax[1].set(xlabel="Доля одобренных", ylabel="Прибыль на заявку (усл. ед.)", title="Выбор порога")
    fig.tight_layout()
    fig.savefig(REPORTS / "approval_policy.png", dpi=120)


if __name__ == "__main__":
    main()
