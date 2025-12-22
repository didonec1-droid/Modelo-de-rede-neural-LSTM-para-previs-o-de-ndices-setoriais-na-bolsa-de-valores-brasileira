# model_training_final.py
"""
Treina LSTM por ativo (arquivo .xlsx), gera previsões calibradas (Platt),
salva por ativo CSV com colunas:
  date, retorno, prob_raw, prob_cal, ativo
Gera também métricas por ativo (JSON) e gráficos summary por ativo.
Notas:
 - Espera arquivos data*.xlsx na mesma pasta (ex: dataieex.xlsx ...)
 - Usa Platt scaling (LogisticRegression) para calibrar prob.
 - Não faz threshold optimization — a estratégia TOP-3 usará prob_cal.
 - Reprodutibilidade: seeds definidas (ver observações no cabeçalho).
"""

import os
import json
import warnings
warnings.filterwarnings("ignore")

import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, classification_report
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ----------------------------
# CONFIG / REPRODUTIBILIDADE
# ----------------------------
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Note: for strict determinism with Keras LSTM you may need CPU-only execution
# depending on TF/CUDA/cuDNN versions.

FILES_GLOB = ["dataieex.xlsx","dataicon.xlsx","dataifnc.xlsx","dataimat.xlsx","dataimob.xlsx","dataindx.xlsx","datautil.xlsx"]

OUT_DIR = "models_output"
os.makedirs(OUT_DIR, exist_ok=True)

WINDOW = 120
TRAIN_RATIO = 0.6
VAL_RATIO_WITHIN_TRAIN = 0.1
EPOCHS = 80
BATCH = 32
PATIENCE = 10

PLOT_PER_ASSET = True

# ----------------------------
# Feature functions
# ----------------------------
def calculate_tr(df):
    prev_close = df['close'].shift(1)
    high_low = df['high'] - df['low']
    high_close = (df['high'] - prev_close).abs()
    low_close = (df['low'] - prev_close).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def add_features(df):
    df = df.rename(columns={c: c.lower() for c in df.columns})
    required = {'date', 'open', 'high', 'low', 'close'}
    if not required.issubset(set(df.columns)):
        raise RuntimeError(f"Arquivo precisa conter colunas: {required}. Encontrado: {set(df.columns)}")
    df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')
    df = df.sort_values('date').reset_index(drop=True)

    df['return'] = df['close'].pct_change()
    df['ret_1d'] = df['return']
    df['ret_5d'] = df['close'].pct_change(5)

    df['tr'] = calculate_tr(df)
    df['atr_1'] = df['tr']
    df['atr_14'] = df['tr'].rolling(14).mean()
    df['atr_120'] = df['tr'].rolling(120).mean()

    df['sma9'] = df['close'].rolling(20).mean()
    df['sma21'] = df['close'].rolling(50).mean()

    df['rsi_14'] = calculate_rsi(df['close'], 14)
    df['rsi_2'] = calculate_rsi(df['close'], 2)
    df['rsi_5'] = calculate_rsi(df['close'], 5)

    window = 120
    df['pos_returns_pct'] = df['return'].rolling(window).apply(lambda x: (x > 0).sum() / len(x), raw=True).fillna(0) * 100
    df['neg_returns_pct'] = df['return'].rolling(window).apply(lambda x: (x < 0).sum() / len(x), raw=True).fillna(0) * 100
    df['max120'] = df['close'].rolling(window).max().fillna(method='ffill').fillna(0)
    df['min120'] = df['close'].rolling(window).min().fillna(method='ffill').fillna(0)
    df['atr120'] = df['tr'].rolling(window).mean().fillna(0)

    df['range_pos120'] = (df['close'] - df['min120']) / (df['max120'] - df['min120'])
    df['range_pos120'] = df['range_pos120'].replace([np.inf, -np.inf], np.nan).fillna(0)

    df = df.dropna().reset_index(drop=True)
    return df

# ----------------------------
# Training pipeline for one file
# ----------------------------
def run_for_file(file_path):
    name = os.path.basename(file_path).replace('.xlsx','')
    print(f"\n--- Processing {name} ---")
    df = pd.read_excel(file_path)
    df = add_features(df)

    # target: next-day positive return
    df['target'] = (df['ret_1d'].shift(-1) > 0).astype(int)
    df = df.dropna().reset_index(drop=True)

    features = [
        "ret_1d", "ret_5d",
        "tr", "atr_1", "atr_14", "atr_120",
        "sma9", "sma21",
        "rsi_14", "rsi_2", "rsi_5",
        "pos_returns_pct", "neg_returns_pct",
        "max120", "min120", "range_pos120"
    ]
    for f in features:
        if f not in df.columns:
            raise RuntimeError(f"Feature missing: {f}")

    # windows
    X_list, y_list, dates_list, rets_list = [], [], [], []
    n = len(df)
    for i in range(WINDOW, n):
        X_list.append(df[features].iloc[i-WINDOW:i].values)
        y_list.append(df['target'].iloc[i])
        dates_list.append(df['date'].iloc[i])
        rets_list.append(df['ret_1d'].iloc[i])

    X = np.array(X_list)
    y = np.array(y_list)
    dates = np.array(dates_list)
    rets = np.array(rets_list)

    n_samples = len(X)
    split_point = int(TRAIN_RATIO * n_samples)
    X_train_full, X_test = X[:split_point], X[split_point:]
    y_train_full, y_test = y[:split_point], y[split_point:]
    dates_test = dates[split_point:]
    rets_test = rets[split_point:]

    val_count = max(1, int(VAL_RATIO_WITHIN_TRAIN * len(X_train_full)))
    X_train, X_val = X_train_full[:-val_count], X_train_full[-val_count:]
    y_train, y_val = y_train_full[:-val_count], y_train_full[-val_count:]

    # scaling
    n_feats = X.shape[2]
    scaler = StandardScaler()
    X_train_flat = X_train.reshape(-1, n_feats)
    scaler.fit(X_train_flat)
    def scale_X(xx):
        s = xx.reshape(-1, n_feats)
        s = scaler.transform(s)
        return s.reshape(xx.shape)
    X_train_s = scale_X(X_train)
    X_val_s = scale_X(X_val)
    X_test_s = scale_X(X_test)

    # class weights
    classes = np.unique(y_train)
    try:
        cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
        class_weights = dict(zip(classes, cw))
    except Exception:
        class_weights = None

    # model
    tf.keras.backend.clear_session()
    tf.random.set_seed(SEED)
    model = Sequential([
        LSTM(128, input_shape=(WINDOW, n_feats), return_sequences=True),
        Dropout(0.35),
        LSTM(64, return_sequences=False),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    es = EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True, verbose=1)

    history = model.fit(X_train_s, y_train, validation_data=(X_val_s, y_val),
                        epochs=EPOCHS, batch_size=BATCH, callbacks=[es], verbose=0)

    # predictions
    prob_val_raw = model.predict(X_val_s, verbose=0).flatten()
    prob_test_raw = model.predict(X_test_s, verbose=0).flatten()

    # Platt scaling
    platt = LogisticRegression(solver='lbfgs', max_iter=500, random_state=SEED)
    platt.fit(prob_val_raw.reshape(-1,1), y_val)
    prob_test_cal = platt.predict_proba(prob_test_raw.reshape(-1,1))[:,1]

    # metrics
    try:
        roc_raw = roc_auc_score(y_test, prob_test_raw)
    except Exception:
        roc_raw = np.nan
    try:
        roc_cal = roc_auc_score(y_test, prob_test_cal)
    except Exception:
        roc_cal = np.nan

    # build test dataframe (no threshold used here)
    df_test = pd.DataFrame({
        "date": pd.to_datetime(dates_test),
        "retorno": rets_test,
        "prob_raw": prob_test_raw,
        "prob_cal": prob_test_cal
    })
    df_test["ativo"] = name
    out_csv = os.path.join(OUT_DIR, f"{name}_signals.csv")
    df_test.to_csv(out_csv, index=False)

    # save asset metrics
    metrics = {
        "ativo": name,
        "n_test_days": len(df_test),
        "roc_raw": float(roc_raw) if not np.isnan(roc_raw) else None,
        "roc_cal": float(roc_cal) if not np.isnan(roc_cal) else None,
        "n_signals_prob_gt05": int((df_test["prob_cal"] > 0.5).sum())
    }
    with open(os.path.join(OUT_DIR, f"{name}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    # plots (optional)
    if PLOT_PER_ASSET:
        try:
            fig, axs = plt.subplots(2,2, figsize=(12,8))
            axs = axs.flatten()
            axs[0].plot(history.history.get('loss', []), label='loss')
            axs[0].plot(history.history.get('val_loss', []), label='val_loss')
            axs[0].legend(); axs[0].set_title('Loss / Val Loss'); axs[0].grid()

            try:
                fpr, tpr, _ = roc_curve(y_test, prob_test_cal)
                axs[1].plot(fpr, tpr, label=f"AUC={roc_cal:.3f}")
                axs[1].plot([0,1],[0,1], 'k--'); axs[1].legend(); axs[1].set_title('ROC (cal)')
            except Exception:
                pass

            axs[2].hist(df_test['prob_cal'], bins=30, alpha=0.7); axs[2].set_title('Prob (cal) distribution')
            axs[2].axvline(0.5, color='red', linestyle='--')

            # strategy-free stats: distribution of returns when prob_cal>0.5
            try:
                axs[3].hist(df_test.loc[df_test['prob_cal']>0.5, 'retorno'].dropna(), bins=30)
                axs[3].set_title('Retornos where prob>0.5')
            except Exception:
                pass

            plt.suptitle(f"{name} | ROC cal: {roc_cal:.3f}")
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"{name}_summary.png"))
            plt.close()
        except Exception:
            pass

    print(f"✔ {name}: ROC cal {roc_cal:.4f} | saved {out_csv}")
    return out_csv, metrics

# ----------------------------
# Run all files
# ----------------------------
all_outputs = []
all_metrics = []
for fname in FILES_GLOB:
    if not os.path.exists(fname):
        print(f"Warning: file {fname} not found — skipping.")
        continue
    out_csv, metrics = run_for_file(fname)
    all_outputs.append(out_csv)
    all_metrics.append(metrics)

with open(os.path.join(OUT_DIR, "all_metrics_summary.json"), "w") as f:
    json.dump(all_metrics, f, indent=2, default=str)

print("\nFinished. Outputs saved in:", OUT_DIR)
