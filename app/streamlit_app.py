"""
Интерактивный риск-дашборд (Streamlit).

Запуск из корня проекта:
    streamlit run app/streamlit_app.py

Что показывает:
  * метрики модели (AUC / Gini / KS);
  * политику одобрения с интерактивным ползунком порога;
  * калькулятор риска для одной заявки.
"""

from __future__ import annotations

import os
import sys

# Чтобы Streamlit нашёл пакет src/ при запуске из любой папки.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from src.data import FEATURES, TARGET, load_data
from src.features import prepare_features
from src.metrics import approval_policy_table, evaluate
from src.model import build_models, prob_to_score

st.set_page_config(page_title="Кредитный скоринг — риск-дашборд", layout="wide")


@st.cache_data
def get_trained():
    """Обучаем модель один раз и кэшируем (Streamlit не переобучает при каждом клике)."""
    df, source = load_data()
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    model = build_models()["Градиентный бустинг"]
    model.fit(X_train, y_train)
    pd_hat = model.predict_proba(X_test)[:, 1]
    return df, source, y_test.reset_index(drop=True), pd_hat, model


df, source, y_test, pd_hat, model = get_trained()

st.title("💳 Кредитный скоринг — риск-дашборд")
label = "реальный Kaggle" if source == "real" else "синтетический"
st.caption(f"Источник данных: {label} · строк: {len(df):,} · доля плохих: {df[TARGET].mean():.1%}")

# --- Метрики модели ---
m = evaluate(y_test, pd_hat)
c1, c2, c3 = st.columns(3)
c1.metric("AUC", m["auc"])
c2.metric("Gini", m["gini"])
c3.metric("KS", m["ks"])

# --- Политика одобрения ---
st.subheader("Политика одобрения")
approval = st.slider("Одобряем лучших N% заявок по риску", 0.1, 1.0, 0.7, 0.05)
order = np.argsort(pd_hat)  # от самых надёжных к рискованным
k = max(int(approval * len(pd_hat)), 1)
approved_idx = order[:k]
bad_rate = float(y_test.iloc[approved_idx].mean())
col_a, col_b = st.columns(2)
col_a.metric("Одобрено заявок", f"{k:,}")
col_b.metric("Bad rate среди одобренных", f"{bad_rate:.2%}")

policy = approval_policy_table(y_test, pd_hat)
st.line_chart(policy.set_index("approval_rate")[["bad_rate"]])
st.bar_chart(policy.set_index("approval_rate")[["expected_pnl"]])

# --- Калькулятор для одной заявки ---
st.subheader("Оценить отдельную заявку")
inputs: dict[str, float] = {}
cols = st.columns(2)
for i, feat in enumerate(FEATURES):
    default = float(np.median(df[feat].dropna()))
    inputs[feat] = cols[i % 2].number_input(feat, value=round(default, 2))

if st.button("Рассчитать риск"):
    x = pd.DataFrame([inputs])[FEATURES]
    p = float(model.predict_proba(x)[0, 1])
    r1, r2 = st.columns(2)
    r1.metric("Вероятность дефолта", f"{p:.1%}")
    r2.metric("Скоринговый балл", f"{prob_to_score(np.array([p]))[0]:.0f}")
