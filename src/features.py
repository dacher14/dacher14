"""
Подготовка признаков перед обучением модели.

Здесь делаем минимальную, но честную предобработку:
  * заполняем пропуски (модели sklearn не умеют работать с NaN);
  * ограничиваем экстремальные выбросы (winsorize), чтобы одиночные
    аномалии не «перетягивали» модель.

Намеренно держим обработку простой и прозрачной — её легко объяснить
на собеседовании. Более продвинутые приёмы (WOE-кодирование, биннинг,
отбор признаков) перечислены как «дальнейшие шаги» в README.
"""

from __future__ import annotations

import pandas as pd

from .data import FEATURES, TARGET


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Вернуть (X, y): матрицу признаков и целевую переменную.

    Пропуски:
      * MonthlyIncome    -> медиана (устойчива к выбросам);
      * NumberOfDependents -> 0 (отсутствие данных трактуем как «нет иждивенцев»).
    Выбросы:
      * числовые признаки обрезаем по 1-му и 99-му перцентилям.
    """
    df = df.copy()

    # 1. Пропуски
    df["MonthlyIncome"] = df["MonthlyIncome"].fillna(df["MonthlyIncome"].median())
    df["NumberOfDependents"] = df["NumberOfDependents"].fillna(0)

    # 2. Выбросы — обрезаем «хвосты» (winsorize по 1% и 99%)
    for col in FEATURES:
        low, high = df[col].quantile([0.01, 0.99])
        df[col] = df[col].clip(low, high)

    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    return X, y
