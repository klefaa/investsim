"""Streamlit dashboard for InvestSim - Portfolio optimizer with game theory"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.portfolio_math import build_payoff_matrix
from core.game_solver import solve_game
from core.optimizer import optimize_max_sharpe, optimize_min_variance
from core.models import ScenarioName
from ui.cli import load_configs

# --- Настройка страницы ---
st.set_page_config(page_title="InvestSim", layout="wide", page_icon="📊")

# --- Загрузка данных ---
assets, scenarios, bayes_probs, constraints, cov_matrix, risk_free_rate = load_configs()
scenario_list = [s.name for s in scenarios]
payoff_matrix = build_payoff_matrix(assets, scenario_list)

# --- Заголовок ---
st.markdown("<h1 style='text-align: center;'>InvestSim</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align: center;'>Аналитик портфельных стратегий в условиях риска</h4>", unsafe_allow_html=True)

col_left, col_right = st.columns(2)

with col_left:
    # Выбор критерия
    criterion = st.selectbox(
        " Выберите критерий",
        ["wald", "hurwicz", "bayes", "savage"],
        format_func=lambda x: {
            "wald": "Вальд (пессимист)",
            "hurwicz": "Гурвиц (взвешенный)",
            "bayes": "Байес (вероятности)",
            "savage": "Сэвидж (минимакс)"
        }[x]
    )

    # Коэффициент оптимизма для Гурвица
    alpha = None
    if criterion == "hurwicz":
        alpha = st.slider("Коэффициент оптимизма α", 0.0, 1.0, 0.6)

with col_right:
    # Выбор типа оптимизации
    opt_type = st.radio(
        "️ Тип оптимизации",
        ["Max Sharpe", "Min Variance"],
        horizontal=True
    )

# --- Решение игры ---
probs = bayes_probs if criterion == "bayes" else None
opt_idx, opt_value, used_criterion = solve_game(payoff_matrix, criterion, alpha=alpha, probabilities=probs)

# --- Ожидаемые доходности (базовый сценарий для портфеля) ---
expected_returns_dict = {
    "optimistic": [a.expected_returns[ScenarioName.OPTIMISTIC] for a in assets],
    "baseline": [a.expected_returns[ScenarioName.BASELINE] for a in assets],
    "pessimistic": [a.expected_returns[ScenarioName.PESSIMISTIC] for a in assets]
}
expected_returns = np.array(expected_returns_dict["baseline"])

# --- Ограничения по стратегии ---
min_weights = [constraints.min_weight] * len(assets)
if opt_idx == 0:
    min_weights[0] = 0.30  # минимум 30% акций
elif opt_idx == 1:
    min_weights[1] = 0.50  # минимум 50% облигаций
elif opt_idx == 2:
    min_weights[2] = 0.30  # минимум 30% золота

# --- Оптимизация ---
if opt_type == "Max Sharpe":
    result = optimize_max_sharpe(
        expected_returns, cov_matrix, risk_free_rate,
        constraints_min_weight=min(min_weights),
        constraints_max_weight=constraints.max_weight
    )
else:
    result = optimize_min_variance(
        expected_returns, cov_matrix,
        target_return=constraints.target_return,
        constraints_min_weight=min(min_weights),
        constraints_max_weight=constraints.max_weight
    )

# --- Результаты: лучшая стратегия, безрисковая ставка, критерий ---
st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(" Лучшая стратегия", assets[opt_idx].name)

with col2:
    st.metric(" Безрисковая ставка", f"{risk_free_rate:.2%}")

with col3:
    st.metric(" Выбранный критерий", used_criterion.upper())

# --- Дополнительная информация о доходности, риске и STONKS ---
st.divider()
col4, col5, col6 = st.columns(3)

with col4:
    st.metric(" Ожидаемая доходность портфеля", f"{result.expected_return:.2%}")

with col5:
    st.metric(" Риск портфеля (σ)", f"{result.risk:.2%}")

with col6:
    # Добавляем картинку stonk.jpg - используем параметр width вместо use_container_width
    try:
        st.image("stonk.jpg", width=200)
    except FileNotFoundError:
        st.info("📊 STONKS! (изображение не найдено)")

# --- Место для графиков ---
st.divider()
st.markdown("<h4 style='text-align: center;'>Графики</h4>", unsafe_allow_html=True)

# Создаем два графика в одной строке с уменьшенным размером
graph_left, graph_right = st.columns(2)

with graph_left:
    # Круговая диаграмма состава портфеля - уменьшенный размер
    fig1, ax1 = plt.subplots(figsize=(4, 3))
    colors = ['#ff6b6b', '#4ecdc4', '#ffe66d']
    ax1.pie(result.weights, labels=[a.name for a in assets], autopct="%1.1f%%", colors=colors, textprops={'fontsize': 9})
    ax1.set_title("Распределение активов", fontsize=10)
    plt.tight_layout()
    st.pyplot(fig1)

with graph_right:
    # Столбчатая диаграмма доходности по сценариям - уменьшенный размер
    scenario_returns = []
    for i, s in enumerate(scenario_list):
        ret = np.dot(result.weights, payoff_matrix[:, i])
        scenario_returns.append(ret)

    fig2, ax2 = plt.subplots(figsize=(4, 3))
    bars = ax2.bar(["Оптимист", "Базовый", "Пессимист"], scenario_returns,
                   color=['#2ecc71', '#3498db', '#e74c3c'])
    ax2.set_ylabel("Доходность", fontsize=9)
    ax2.set_title("Доходность портфеля по сценариям", fontsize=10)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax2.tick_params(axis='both', labelsize=8)

    # Добавляем значения на столбцы
    for bar, ret in zip(bars, scenario_returns):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                 f'{ret:.1%}', ha='center', va='bottom' if ret > 0 else 'top', fontsize=8)

    plt.tight_layout()
    st.pyplot(fig2)

# --- Дополнительный график: эффективная граница - умеренный размер ---
st.divider()
st.subheader(" Эффективная граница Марковица")

returns_range = np.linspace(0.03, 0.20, 20)
risks = []
for target_ret in returns_range:
    res = optimize_min_variance(
        expected_returns, cov_matrix, target_return=target_ret,
        constraints_min_weight=min(min_weights),
        constraints_max_weight=constraints.max_weight
    )
    if res.success and res.risk < 1.0:
        risks.append(res.risk)

fig3, ax3 = plt.subplots(figsize=(8, 4))
if risks:
    ax3.plot(risks, returns_range[:len(risks)], 'b-', linewidth=2, label="Эффективная граница")
    ax3.scatter(result.risk, result.expected_return, c='red', s=150, marker='*',
                label="Ваш портфель", zorder=5)
ax3.set_xlabel("Риск (σ)", fontsize=10)
ax3.set_ylabel("Ожидаемая доходность", fontsize=10)
ax3.set_title("Эффективная граница", fontsize=11)
ax3.legend(fontsize=9)
ax3.grid(True, alpha=0.3)
ax3.tick_params(axis='both', labelsize=9)
plt.tight_layout()
st.pyplot(fig3)

# --- Footer ---
st.divider()
st.caption("Проект Кокоулиной Марины и Аликиной Анны ИТ-1-2023 НБ")