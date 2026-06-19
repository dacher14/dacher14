"""
Метрики качества скоринга и расчёт политики одобрения.

В кредитном скоринге смотрят не на accuracy (она обманчива при редком классе),
а на способность модели РАНЖИРОВАТЬ заёмщиков по риску:
  * AUC  — вероятность, что случайный «плохой» получит более высокий риск,
           чем случайный «хороший». 0.5 = случайно, 1.0 = идеально.
  * Gini = 2*AUC - 1. То же самое в шкале 0..1, любимая метрика риск-команд.
  * KS   — максимальный разрыв между накопленными распределениями плохих и
           хороших. Показывает, насколько хорошо модель их разделяет.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def gini(y_true, y_score) -> float:
    """Gini = 2 * AUC - 1."""
    return float(2.0 * roc_auc_score(y_true, y_score) - 1.0)


def ks_statistic(y_true, y_score) -> float:
    """KS — максимальный разрыв между TPR и FPR по всем порогам."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def evaluate(y_true, y_score) -> dict[str, float]:
    """Посчитать основные метрики одним вызовом."""
    auc = float(roc_auc_score(y_true, y_score))
    return {
        "auc": round(auc, 4),
        "gini": round(2.0 * auc - 1.0, 4),
        "ks": round(ks_statistic(y_true, y_score), 4),
    }


def cumulative_bad_good(y_true, pd_hat):
    """Накопленные доли плохих и хороших для построения KS-кривой.

    Сортируем заёмщиков от самых рискованных к самым надёжным и считаем,
    какая доля всех плохих и всех хороших «набирается» по мере движения.
    """
    order = np.argsort(-np.asarray(pd_hat))  # по убыванию риска
    y = np.asarray(y_true)[order]
    cum_bad = np.cumsum(y) / max(int(y.sum()), 1)
    cum_good = np.cumsum(1 - y) / max(int((1 - y).sum()), 1)
    pct = np.arange(1, len(y) + 1) / len(y)
    return pct, cum_bad, cum_good


def approval_policy_table(
    y_true,
    pd_hat,
    revenue_per_good: float = 2000.0,
    loss_per_bad: float = 10000.0,
    steps: int = 10,
) -> pd.DataFrame:
    """Смоделировать политику одобрения: «одобряем лучших N% по риску».

    Для каждого уровня одобрения считаем:
      * approval_rate — какую долю заявок одобрили;
      * bad_rate      — доля плохих среди одобренных (растёт по мере смягчения);
      * expected_pnl  — ожидаемая прибыль: каждый хороший приносит
                        revenue_per_good, каждый плохой стоит loss_per_bad.

    Это и есть мостик между МОДЕЛЬЮ и БИЗНЕС-РЕШЕНИЕМ: где провести черту,
    чтобы заработать максимум. Цифры дохода/убытка — условные (усл. ед.),
    смысл в форме кривой и наличии оптимума.
    """
    df = (
        pd.DataFrame({"y": np.asarray(y_true), "pd": np.asarray(pd_hat)})
        .sort_values("pd")
        .reset_index(drop=True)
    )
    n = len(df)
    rows = []
    for q in np.linspace(0.1, 1.0, steps):
        k = max(int(round(q * n)), 1)
        approved = df.iloc[:k]
        bad = int(approved["y"].sum())
        good = k - bad
        rows.append(
            {
                "approval_rate": round(float(q), 2),
                "approved": k,
                "bad_rate": round(bad / k, 4),
                "expected_pnl": round(good * revenue_per_good - bad * loss_per_bad, 0),
            }
        )
    return pd.DataFrame(rows)
