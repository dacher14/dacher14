"""
Генерация и загрузка данных для скоринговой модели.

Задача (Kaggle "Give Me Some Credit"): по анкете заёмщика предсказать
вероятность серьёзной просрочки (90+ дней) в ближайшие 2 года.
Целевая переменная `SeriousDlqin2yrs`: 1 = ушёл в просрочку («плохой»),
0 = обслуживал кредит нормально («хороший»).

Чтобы проект запускался без скачивания данных, мы умеем генерировать
СИНТЕТИЧЕСКИЙ датасет той же структуры с реалистичными зависимостями.
Если в папке data/ лежит реальный cs-training.csv — будет использован он.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

# Названия колонок 1-в-1 как в датасете Give Me Some Credit —
# чтобы проект без изменений работал и на реальных данных.
TARGET = "SeriousDlqin2yrs"
FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",   # утилизация необеспеченных кредитных линий (0..1+)
    "age",                                     # возраст
    "NumberOfTime30-59DaysPastDueNotWorse",    # число просрочек 30-59 дней
    "DebtRatio",                               # отношение платежей по долгам к доходу
    "MonthlyIncome",                           # месячный доход
    "NumberOfOpenCreditLinesAndLoans",         # число открытых кредитов/линий
    "NumberOfTimes90DaysLate",                 # число просрочек 90+ дней
    "NumberRealEstateLoansOrLines",            # число ипотек/кредитов под недвижимость
    "NumberOfTime60-89DaysPastDueNotWorse",    # число просрочек 60-89 дней
    "NumberOfDependents",                      # число иждивенцев
]


def make_synthetic(n: int = 30_000, seed: int = 42) -> pd.DataFrame:
    """Сгенерировать синтетический датасет, похожий на Give Me Some Credit.

    Идея генерации (важно понимать на собеседовании):
    1. Сначала разыгрываем «анкетные» признаки заёмщика из правдоподобных
       распределений (возраст, доход, утилизация лимита и т.д.).
    2. Из них собираем скрытую «рискованность» заёмщика `risk`.
    3. Число просрочек зависит от этой рискованности (рискованные люди чаще
       допускали просрочки) — так в данных появляются сильные предикторы.
    4. Итоговая вероятность дефолта = сигмоида от линейной комбинации, после
       чего таргет разыгрывается по Бернулли.

    Параметры подобраны так, чтобы доля «плохих» была ~7% (как в реальности),
    а модель достигала AUC ~0.8 — то есть данные обучаемые, но не тривиальные.
    """
    rng = np.random.default_rng(seed)

    # --- 1. Базовые анкетные признаки ---
    age = np.clip(rng.normal(50, 14, n), 18, 95).astype(int)
    monthly_income = np.exp(rng.normal(8.6, 0.6, n))                      # лог-нормальный доход (медиана ~5400)
    util = np.clip(rng.beta(2, 5, n) + rng.normal(0, 0.05, n), 0, 1.5)    # утилизация лимита
    debt_ratio = np.clip(np.exp(rng.normal(-1.0, 0.7, n)), 0, 5)          # долговая нагрузка
    open_lines = rng.poisson(8, n)
    real_estate = rng.poisson(1.0, n)
    dependents = rng.poisson(0.7, n).astype(float)

    # --- 2. Скрытая «рискованность» (стандартизуем признаки и взвешиваем) ---
    def z(x: np.ndarray) -> np.ndarray:
        """Стандартизация: (x - среднее) / стандартное отклонение."""
        return (x - np.mean(x)) / np.std(x)

    risk = (
        1.3 * z(util)                    # выше утилизация лимита -> рискованнее
        - 0.5 * z(age)                   # старше -> чуть надёжнее
        - 0.6 * z(np.log(monthly_income))  # выше доход -> надёжнее
        + 0.4 * z(debt_ratio)            # выше долговая нагрузка -> рискованнее
        + 0.2 * z(open_lines)
        + 0.15 * z(dependents)
        + rng.normal(0, 1.0, n)          # необъяснённый шум (реальность не идеальна)
    )

    # --- 3. Просрочки зависят от скрытого риска (Пуассон с растущим средним) ---
    late_30_59 = rng.poisson(np.clip(np.exp(-2.5 + 0.7 * risk), 0, 8))
    late_60_89 = rng.poisson(np.clip(np.exp(-3.2 + 0.7 * risk), 0, 6))
    late_90 = rng.poisson(np.clip(np.exp(-3.5 + 0.8 * risk), 0, 6))

    # --- 4. Итоговая вероятность дефолта и таргет ---
    logit = (
        -4.1                       # свободный член -> задаёт базовую долю плохих ~7%
        + 0.9 * risk
        + 0.5 * late_30_59
        + 0.7 * late_60_89
        + 0.9 * late_90
    )
    prob_default = 1.0 / (1.0 + np.exp(-logit))
    target = rng.binomial(1, prob_default)

    df = pd.DataFrame(
        {
            TARGET: target,
            "RevolvingUtilizationOfUnsecuredLines": util,
            "age": age,
            "NumberOfTime30-59DaysPastDueNotWorse": late_30_59,
            "DebtRatio": debt_ratio,
            "MonthlyIncome": monthly_income,
            "NumberOfOpenCreditLinesAndLoans": open_lines,
            "NumberOfTimes90DaysLate": late_90,
            "NumberRealEstateLoansOrLines": real_estate,
            "NumberOfTime60-89DaysPastDueNotWorse": late_60_89,
            "NumberOfDependents": dependents,
        }
    )

    # --- 5. Реалистичные пропуски (в реальном датасете их тоже много) ---
    df.loc[rng.random(n) < 0.20, "MonthlyIncome"] = np.nan      # ~20% не указали доход
    df.loc[rng.random(n) < 0.03, "NumberOfDependents"] = np.nan  # ~3% не указали иждивенцев

    return df


def load_data(data_dir: str = "data", n_synthetic: int = 30_000) -> tuple[pd.DataFrame, str]:
    """Загрузить данные: реальные, если есть, иначе синтетические.

    Возвращает (DataFrame, источник), где источник — "real" или "synthetic",
    чтобы остальной код мог честно подписать, на чём считались метрики.
    """
    real_path = os.path.join(data_dir, "cs-training.csv")
    if os.path.exists(real_path):
        df = pd.read_csv(real_path, index_col=0)  # первая колонка — это id строки
        return df, "real"
    return make_synthetic(n=n_synthetic), "synthetic"
