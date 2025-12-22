import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# CONFIGURAÇÕES VISUAIS
# ============================================================
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["figure.dpi"] = 120

# ============================================================
# CONFIGURAÇÕES DA ESTRATÉGIA
# ============================================================
SIGNALS_DIR = "models_output"   # diretório com os sinais dos modelos
DATE_COL = "date"               # coluna de datas
RET_COL = "retorno"             # retorno realizado do ativo
PROB_COL = "prob_cal"           # probabilidade calibrada (Platt)
TOP_K = 3                       # número de ativos selecionados por dia

IBOV_FILE = "dataibov.xlsx"     # arquivo do índice de mercado (benchmark)

# ============================================================
# FUNÇÕES AUXILIARES
# ============================================================
def max_drawdown(cum):
    """
    Calcula o drawdown máximo a partir de uma série de retorno acumulado.
    """
    peak = cum.cummax()
    dd = (cum / peak) - 1
    return dd.min()

# ============================================================
# LEITURA DOS SINAIS DOS MODELOS
# ============================================================
files = glob.glob(os.path.join(SIGNALS_DIR, "*_signals.csv"))
dfs = []

for f in files:
    df = pd.read_csv(f, parse_dates=[DATE_COL])
    dfs.append(df)

# consolidação dos sinais de todos os ativos
data = pd.concat(dfs)
data = data.sort_values(DATE_COL).reset_index(drop=True)

# ============================================================
# ESTRATÉGIA TOP-K (TOP-3)
# ============================================================
# ranqueamento diário dos ativos pela probabilidade prevista
data["rank"] = data.groupby(DATE_COL)[PROB_COL].rank(
    ascending=False, method="first"
)

# seleção dos TOP-K ativos
topk = data[data["rank"] <= TOP_K].copy()

# pesos iguais para os ativos selecionados
topk["weight"] = 1 / TOP_K

# retorno diário da estratégia
strategy_daily = (
    topk.groupby(DATE_COL)
        .apply(lambda x: np.sum(x["weight"] * x[RET_COL]))
        .rename("ret")
        .to_frame()
)

# retorno acumulado da estratégia
strategy_daily["cum"] = (1 + strategy_daily["ret"]).cumprod()

# período efetivo do backtest
start_date = strategy_daily.index.min()
end_date = strategy_daily.index.max()

# métricas da estratégia
str_ret = strategy_daily["cum"].iloc[-1] - 1
str_dd = max_drawdown(strategy_daily["cum"])

# ============================================================
# CURVAS DOS ATIVOS INDIVIDUAIS (MESMO PERÍODO)
# ============================================================
curves = {}

for name, g in data.groupby("ativo"):
    r = g.groupby(DATE_COL)[RET_COL].mean()
    r = r[(r.index >= start_date) & (r.index <= end_date)]
    cum = (1 + r).cumprod()

    curves[name] = {
        "cum": cum,
        "ret": cum.iloc[-1] - 1,
        "dd": max_drawdown(cum)
    }

# ============================================================
# IBOVESPA (MESMO PERÍODO DA ESTRATÉGIA)
# ============================================================
if not os.path.exists(IBOV_FILE):
    raise FileNotFoundError(f"Arquivo {IBOV_FILE} não encontrado.")

ibov = pd.read_excel(IBOV_FILE)
ibov = ibov.rename(columns={c: c.lower() for c in ibov.columns})

ibov["date"] = pd.to_datetime(ibov["date"], errors="coerce")
ibov = ibov.sort_values("date")

# restringe ao período do backtest
ibov = ibov[
    (ibov["date"] >= start_date) &
    (ibov["date"] <= end_date)
]

ibov["ret"] = ibov["close"].pct_change()
ibov = ibov.dropna()

ibov["cum"] = (1 + ibov["ret"]).cumprod()

ibov_ret = ibov["cum"].iloc[-1] - 1
ibov_dd = max_drawdown(ibov["cum"])

# ============================================================
# PLOT — RETORNO ACUMULADO
# ============================================================
plt.figure(figsize=(14,7))

# estratégia
plt.plot(
    strategy_daily.index,
    strategy_daily["cum"],
    color="black",
    linewidth=2.8,
    label=f"Estratégia | Ret: {str_ret:.1%} | DD: {str_dd:.1%}"
)

# ativos individuais
for name, obj in curves.items():
    plt.plot(
        obj["cum"].index,
        obj["cum"].values,
        linewidth=1.5,
        alpha=0.9,
        label=f"{name} | Ret: {obj['ret']:.1%} | DD: {obj['dd']:.1%}"
    )

# IBOV
plt.plot(
    ibov["date"],
    ibov["cum"],
    linestyle="--",
    linewidth=2.0,
    color="red",
    label=f"IBOV | Ret: {ibov_ret:.1%} | DD: {ibov_dd:.1%}"
)

plt.title("Retorno Acumulado — Estratégia TOP-3 vs Ativos e IBOV", fontsize=13)
plt.xlabel("Ano")
plt.ylabel("Retorno Acumulado")
plt.legend(loc="upper left", frameon=True, fontsize=9)
plt.grid(True, alpha=0.4)
plt.tight_layout()
plt.show()

# ============================================================
# GRÁFICO — FREQUÊNCIA DE SELEÇÃO DOS ATIVOS NO TOP-K
# ============================================================
selection_freq = (
    topk["ativo"]
    .value_counts()
    .sort_values(ascending=False)
)

plt.figure(figsize=(10,5))
selection_freq.plot(kind="bar")

plt.title("Frequência de Seleção dos Ativos na Estratégia TOP-3")
plt.xlabel("Ativo")
plt.ylabel("Número de Seleções")
plt.grid(axis="y", alpha=0.4)
plt.tight_layout()
plt.show()
