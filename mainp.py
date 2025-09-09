import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_curve, roc_auc_score

# ---------------------------
# Streamlit App
# ---------------------------
st.title("📈 SPY Weekly Predictor")
st.write("Logistic Regression models on SPY data (3 years, resampled weekly).")

# Step 1: Data Collection
@st.cache_data
def load_data(ticker, period):
    data = yf.download(ticker, period=period)
    return data

data = load_data("SPY", "3y")
dataset = data[['Open', 'High', 'Low', 'Close', 'Volume']]

# Step 2: Weekly Resample
weekly = dataset.resample("W-FRI").last().copy()

# Feature Engineering
weekly['O-C'] = weekly['Close'] - weekly['Open']
weekly['H-L'] = weekly['High'] - weekly['Low']
weekly['Log_Return'] = np.log(weekly['Close'] / weekly['Close'].shift(1))
weekly['Momentum'] = weekly['Close'].diff(1)
weekly['SMA_5'] = weekly['Close'].rolling(window=5).mean()
weekly['SMA_10'] = weekly['Close'].rolling(window=10).mean()
weekly['SMA_20'] = weekly['Close'].rolling(window=20).mean()
weekly['SMA_50'] = weekly['Close'].rolling(window=50).mean()
weekly['SMA_100'] = weekly['Close'].rolling(window=100).mean()
weekly['EMA_5'] = weekly['Close'].ewm(span=5, adjust=False).mean()
weekly['EMA_10'] = weekly['Close'].ewm(span=10, adjust=False).mean()
weekly['EMA_20'] = weekly['Close'].ewm(span=20, adjust=False).mean()
weekly['EMA_50'] = weekly['Close'].ewm(span=50, adjust=False).mean()
weekly['EMA_100'] = weekly['Close'].ewm(span=100, adjust=False).mean()

# RSI
delta = weekly['Close'].diff(1)
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
rs = gain / loss
weekly['RSI'] = 100 - (100 / (1 + rs))

weekly.dropna(inplace=True)

# Step 3: Targets (for next week)
weekly['Sign_1'] = np.where(weekly['SMA_10'] > weekly['SMA_50'], 1.0, 0.0).shift(-1)
weekly['Sign_2'] = (np.sign(weekly['Log_Return']) > 0).astype(int).shift(-1)

weekly.dropna(inplace=True)

# Step 4: Train / Validation Split
validation_size = 0.2
split_index = int(len(weekly) * (1 - validation_size))
train_w = weekly.iloc[:split_index]
val_w = weekly.iloc[split_index:]

features = [
    'O-C', 'H-L', 'Log_Return', 'Momentum',
    'SMA_5', 'SMA_10', 'SMA_20', 'SMA_50', 'SMA_100',
    'EMA_5', 'EMA_10', 'EMA_20', 'EMA_50', 'EMA_100',
    'RSI'
]

X_train_w = train_w[features]
Y_train_w1 = train_w['Sign_1']
Y_train_w2 = train_w['Sign_2']
X_val_w = val_w[features]
Y_val_w1 = val_w['Sign_1']
Y_val_w2 = val_w['Sign_2']

# Scale
scaler = StandardScaler()
X_train_w_scaled = scaler.fit_transform(X_train_w)
X_val_w_scaled = scaler.transform(X_val_w)

# Step 5: Train Models
model1 = LogisticRegression(solver='liblinear')
model1.fit(X_train_w_scaled, Y_train_w1)

model2 = LogisticRegression(solver='liblinear')
model2.fit(X_train_w_scaled, Y_train_w2)

# Step 6: Validation Predictions
pred_w1 = model1.predict(X_val_w_scaled)
pred_w2 = model2.predict(X_val_w_scaled)

acc1 = accuracy_score(Y_val_w1, pred_w1)
acc2 = accuracy_score(Y_val_w2, pred_w2)

st.subheader("📊 Model Accuracy (Weekly)")
st.write(f"Model 1 (MA crossover): **{acc1:.2%}**")
st.write(f"Model 2 (Weekly returns): **{acc2:.2%}**")

# Step 7: Consensus
consensus_w = []
for p1, p2 in zip(pred_w1, pred_w2):
    if p1 + p2 == 2:
        consensus_w.append(1)
    elif p1 + p2 == 0:
        consensus_w.append(0)
    else:
        consensus_w.append(np.nan)

val_w_copy = val_w.copy()
val_w_copy['Signal_M1'] = pred_w1
val_w_copy['Signal_M2'] = pred_w2
val_w_copy['Consensus'] = consensus_w
val_w_copy['Weekly_Returns'] = val_w_copy['Close'].pct_change()

val_w_copy['StratRet_M1'] = val_w_copy['Weekly_Returns'] * val_w_copy['Signal_M1'].shift(1)
val_w_copy['StratRet_M2'] = val_w_copy['Weekly_Returns'] * val_w_copy['Signal_M2'].shift(1)
val_w_copy['StratRet_Consensus'] = val_w_copy['Weekly_Returns'] * val_w_copy['Consensus'].shift(1)

# Step 8: Show Buy Weeks
st.subheader("🗓 Fechas de Compra Semanales (Consensus)")
buy_weeks = val_w_copy[val_w_copy['Consensus'] == 1].index.strftime("%Y-%m-%d").tolist()
st.write(buy_weeks[-10:])  # últimas 10 fechas

# Step 9: Comparison last 3 weeks
st.subheader("📅 Comparación últimas 3 semanas (Modelos vs Realidad)")
last3 = val_w_copy.tail(3)[[
    'Close', 'Weekly_Returns',
    'Signal_M1', 'StratRet_M1',
    'Signal_M2', 'StratRet_M2',
    'Consensus', 'StratRet_Consensus'
]]

st.write("La columna `Weekly_Returns` es el rendimiento real de la semana, y las demás muestran la señal (0=fuera, 1=compra) y el rendimiento según cada modelo.")
st.dataframe(last3.style.format({
    'Close': "{:.2f}",
    'Weekly_Returns': "{:.2%}",
    'StratRet_M1': "{:.2%}",
    'StratRet_M2': "{:.2%}",
    'StratRet_Consensus': "{:.2%}"
}))

# Step 10: Backtest Cumulative Performance
st.subheader("📈 Backtest Performance (Weekly)")
val_w_copy['Cumulative_BuyHold'] = (1 + val_w_copy['Weekly_Returns']).cumprod()
val_w_copy['Cumulative_M1'] = (1 + val_w_copy['StratRet_M1'].fillna(0)).cumprod()
val_w_copy['Cumulative_M2'] = (1 + val_w_copy['StratRet_M2'].fillna(0)).cumprod()
val_w_copy['Cumulative_Consensus'] = (1 + val_w_copy['StratRet_Consensus'].fillna(0)).cumprod()

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(val_w_copy.index, val_w_copy['Cumulative_BuyHold'], label="Buy & Hold", color='black')
ax.plot(val_w_copy.index, val_w_copy['Cumulative_M1'], label="Model 1", color='blue')
ax.plot(val_w_copy.index, val_w_copy['Cumulative_M2'], label="Model 2", color='green')
ax.plot(val_w_copy.index, val_w_copy['Cumulative_Consensus'], label="Consensus", color='orange')
ax.set_title("Cumulative Returns (Weekly Models)")
ax.set_xlabel("Date")
ax.set_ylabel("Cumulative Growth")
ax.legend()
st.pyplot(fig)
