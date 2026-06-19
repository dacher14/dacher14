"""
Модели кредитного скоринга.

Берём две модели и сравниваем их — это типичный подход в риск-команде:
  1. Логистическая регрессия — «скоркарта». Простая, интерпретируемая,
     регуляторы и бизнес её любят: видно вклад каждого фактора.
  2. Градиентный бустинг — сложнее и обычно точнее, но менее прозрачен.

Также здесь — перевод вероятности дефолта в привычный «балл» (как FICO),
потому что бизнесу удобнее говорить «балл 720», а не «вероятность 0.043».
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_models() -> dict[str, object]:
    """Вернуть словарь {название: модель}.

    Логрег оборачиваем в Pipeline со StandardScaler: логистической регрессии
    важно, чтобы признаки были в сопоставимом масштабе. Бустингу масштаб
    не важен (он работает на порогах по признакам), поэтому он без scaler.
    """
    logreg = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    gbm = GradientBoostingClassifier(random_state=42)
    return {
        "Логистическая регрессия (скоркарта)": logreg,
        "Градиентный бустинг": gbm,
    }


def prob_to_score(
    prob: np.ndarray,
    base_score: float = 600.0,
    pdo: float = 50.0,
    base_odds: float = 50.0,
) -> np.ndarray:
    """Перевести вероятность дефолта в скоринговый балл.

    Используется стандартная в индустрии формула «points to double the odds» (PDO):
      score = offset + factor * ln(odds),  где odds = P(хороший) / P(плохой).

    Параметры по умолчанию: при шансах 50:1 балл = 600, и каждые +50 баллов
    удваивают шансы быть «хорошим». Чем выше балл — тем надёжнее заёмщик.
    """
    prob = np.clip(np.asarray(prob, dtype=float), 1e-6, 1 - 1e-6)
    odds = (1.0 - prob) / prob  # шансы «хороший : плохой»
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    return offset + factor * np.log(odds)
