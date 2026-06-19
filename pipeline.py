"""
Сквозной пайплайн скоринговой модели.

Запуск из корня проекта:
    python3 pipeline.py

Что делает:
  1. Загружает данные (реальные cs-training.csv или синтетику).
  2. Готовит признаки, делит на train/test.
  3. Обучает логрег и градиентный бустинг, считает AUC/Gini/KS.
  4. Считает политику одобрения и ищет оптимальный по P&L порог.
  5. Сохраняет графики и метрики в папку reports/.
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")  # без графического окна — просто сохраняем картинки в файлы
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split

from src.data import TARGET, load_data
from src.features import prepare_features
from src.metrics import (
    approval_policy_table,
    cumulative_bad_good,
    evaluate,
    ks_statistic,
)
from src.model import build_models, prob_to_score

REPORTS = "reports"


def main() -> dict:
    os.makedirs(REPORTS, exist_ok=True)

    # 1. Данные
    df, source = load_data()
    print(f"Источник данных: {source} | строк: {len(df)} | доля плохих: {df[TARGET].mean():.3f}")

    # 2. Признаки и разбиение (stratify сохраняет долю плохих в train и test)
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )

    # 3. Обучение и оценка моделей
    results: dict[str, dict] = {}
    proba: dict[str, np.ndarray] = {}
    for name, model in build_models().items():
        model.fit(X_train, y_train)
        p = model.predict_proba(X_test)[:, 1]  # вероятность дефолта
        proba[name] = p
        results[name] = evaluate(y_test, p)
        print(f"{name}: {results[name]}")

    best_name = max(results, key=lambda k: results[k]["auc"])
    best_p = proba[best_name]
    print(f"Лучшая модель по AUC: {best_name}")

    # 4. Графики
    _plot_roc(y_test, proba, results)
    _plot_ks(y_test, best_p, best_name)
    _plot_score_distribution(y_test, best_p, best_name)
    policy, best_row = _plot_policy(y_test, best_p)
    policy.to_csv(f"{REPORTS}/approval_policy.csv", index=False)

    # 5. Сводка метрик
    summary = {
        "data_source": source,
        "n_rows": int(len(df)),
        "bad_rate": round(float(df[TARGET].mean()), 4),
        "models": results,
        "best_model": best_name,
        "optimal_policy": {
            "approval_rate": float(best_row["approval_rate"]),
            "bad_rate": float(best_row["bad_rate"]),
            "expected_pnl": float(best_row["expected_pnl"]),
        },
    }
    with open(f"{REPORTS}/metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nОтчёты сохранены в папку reports/:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def _plot_roc(y_test, proba, results) -> None:
    plt.figure(figsize=(6, 6))
    for name, p in proba.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        plt.plot(fpr, tpr, label=f"{name} (AUC={results[name]['auc']})")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Случайная модель")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC-кривые")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{REPORTS}/roc_curves.png", dpi=120)
    plt.close()


def _plot_ks(y_test, best_p, best_name) -> None:
    pct, cum_bad, cum_good = cumulative_bad_good(y_test, best_p)
    ks = ks_statistic(y_test, best_p)
    plt.figure(figsize=(6, 5))
    plt.plot(pct, cum_bad, label="Накопл. доля плохих")
    plt.plot(pct, cum_good, label="Накопл. доля хороших")
    plt.xlabel("Доля популяции (от самых рискованных)")
    plt.ylabel("Накопленная доля")
    plt.title(f"KS-кривая (KS={ks:.3f}) — {best_name}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{REPORTS}/ks_curve.png", dpi=120)
    plt.close()


def _plot_score_distribution(y_test, best_p, best_name) -> None:
    scores = prob_to_score(best_p)
    y_arr = np.asarray(y_test)
    plt.figure(figsize=(7, 5))
    plt.hist(scores[y_arr == 0], bins=40, alpha=0.6, density=True, label="Хорошие (0)")
    plt.hist(scores[y_arr == 1], bins=40, alpha=0.6, density=True, label="Плохие (1)")
    plt.xlabel("Скоринговый балл (выше = надёжнее)")
    plt.ylabel("Плотность")
    plt.title(f"Распределение балла по классам — {best_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{REPORTS}/score_distribution.png", dpi=120)
    plt.close()


def _plot_policy(y_test, best_p):
    policy = approval_policy_table(y_test, best_p)
    best_row = policy.loc[policy["expected_pnl"].idxmax()]
    fig, ax1 = plt.subplots(figsize=(7, 5))
    ax1.plot(policy["approval_rate"], policy["bad_rate"], "o-", color="tab:red")
    ax1.set_xlabel("Уровень одобрения")
    ax1.set_ylabel("Bad rate среди одобренных", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:red")
    ax2 = ax1.twinx()
    ax2.plot(policy["approval_rate"], policy["expected_pnl"], "s-", color="tab:blue")
    ax2.set_ylabel("Ожидаемый P&L (усл. ед.)", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    ax1.axvline(best_row["approval_rate"], ls="--", color="gray")
    plt.title("Политика одобрения: компромисс bad rate и прибыли")
    fig.tight_layout()
    plt.savefig(f"{REPORTS}/approval_policy.png", dpi=120)
    plt.close()
    return policy, best_row


if __name__ == "__main__":
    main()
