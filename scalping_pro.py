# scalping_pro.py
# -*- coding: utf-8 -*-
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import ta
from scipy.signal import find_peaks
import warnings
from datetime import datetime, time

warnings.simplefilter('ignore')

# =====================================
# CONFIG STREAMLIT
# =====================================
st.set_page_config(page_title="📈 Scalping Pro", layout="wide")
st.title("📈 Scalping Pro – Smart Money & Confluencias")

# Sidebar
st.sidebar.header("⚙️ Configuración")
ticker = st.sidebar.selectbox("Activo", ["BTC-USD", "ETH-USD", "SOL-USD", "ADA-USD"])
interval = st.sidebar.selectbox("Intervalo", ["1m", "5m", "15m", "1h"])
period = "7d" if interval in ["1m", "5m"] else "60d"

# =====================================
# FUNCIONES
# =====================================
@st.cache_data(ttl=60)
def descargar_datos(ticker: str, interval: str, period: str):
    try:
        data = yf.download(ticker, period=period, interval=interval, progress=False)
        if data is None or data.empty:
            st.error(f"❌ No se descargaron datos para {ticker} ({interval})")
            return None
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            if col in data.columns:
                data[col] = pd.to_numeric(data[col], errors="coerce")
        data.dropna(inplace=True)
        if len(data) < 50:
            st.warning(f"⚠️ Pocos datos disponibles ({len(data)} filas).")
            return None
        return data
    except Exception as e:
        st.error(f"❌ Error al descargar datos: {e}")
        return None

def calcular_indicadores(data: pd.DataFrame) -> pd.DataFrame:  # ✅ Corregido aquí
    try:
        data = data.copy()
        close = data['Close']

        # EMA
        data['EMA9'] = ta.trend.EMAIndicator(close=close, window=9).ema_indicator()
        data['EMA20'] = ta.trend.EMAIndicator(close=close, window=20).ema_indicator()
        # RSI
        data['RSI'] = ta.momentum.RSIIndicator(close=close, window=14).rsi()
        # MACD
        macd = ta.trend.MACD(close=close)
        data['MACD'] = macd.macd()
        data['MACD_Signal'] = macd.macd_signal()
        # Volumen medio
        data['Vol_Mean'] = data['Volume'].rolling(20).mean()
        # 🟣 Bandas de Bollinger
        bb = ta.volatility.BollingerBands(close=close, window=20, window_dev=2)
        data['BB_High'] = bb.bollinger_hband()
        data['BB_Low'] = bb.bollinger_lband()
        data['BB_Mid'] = bb.bollinger_mavg()

        # Señales
        data["Signal"] = ""
        data["Buy_Zone"] = np.nan
        data["Sell_Zone"] = np.nan
        data["Stop_Loss"] = np.nan
        data["Take_Profit"] = np.nan

        ema_bullish_prev = False
        ema_bearish_prev = False

        for i in range(1, len(data)):
            ema_bullish = data["EMA9"].iloc[i] > data["EMA20"].iloc[i]
            ema_bearish = data["EMA9"].iloc[i] < data["EMA20"].iloc[i]
            rsi_buy = data["RSI"].iloc[i] < 65
            rsi_sell = data["RSI"].iloc[i] > 35

            if ema_bullish and not ema_bullish_prev and rsi_buy:
                data.at[data.index[i], "Signal"] = "BUY"
                data.at[data.index[i], "Buy_Zone"] = data["Close"].iloc[i]
                sl = data["Low"].iloc[max(0, i-3):i+1].min() * 0.999
                tp = data["Close"].iloc[i] + 2 * (data["Close"].iloc[i] - sl)
                data.at[data.index[i], "Stop_Loss"] = sl
                data.at[data.index[i], "Take_Profit"] = tp

            elif ema_bearish and not ema_bearish_prev and rsi_sell:
                data.at[data.index[i], "Signal"] = "SELL"
                data.at[data.index[i], "Sell_Zone"] = data["Close"].iloc[i]
                sl = data["High"].iloc[max(0, i-3):i+1].max() * 1.001
                tp = data["Close"].iloc[i] - 2 * (sl - data["Close"].iloc[i])
                data.at[data.index[i], "Stop_Loss"] = sl
                data.at[data.index[i], "Take_Profit"] = tp

            ema_bullish_prev = ema_bullish
            ema_bearish_prev = ema_bearish

        data.dropna(subset=["EMA9", "EMA20", "RSI", "MACD", "BB_High"], inplace=True)
        return data if len(data) > 0 else None

    except Exception as e:
        st.error(f"❌ Error al calcular indicadores: {e}")
        return None

def detectar_peaks_troughs(data: pd.DataFrame, distance=8):  # ✅ Corregido
    try:
        close = data['Close'].values
        peaks, _ = find_peaks(close, distance=distance)
        troughs, _ = find_peaks(-close, distance=distance)
        return peaks, troughs
    except:
        return np.array([]), np.array([])

def clusterizar_niveles(series: pd.Series, tol_ratio=0.002):
    if series is None or series.empty or len(series) == 0:
        return []
    try:
        niveles = sorted(series.astype(float).tolist())
        clusters = [[niveles[0]]]
        for v in niveles[1:]:
            if abs(v - np.mean(clusters[-1])) / v <= tol_ratio:
                clusters[-1].append(v)
            else:
                clusters.append([v])
        return [float(np.mean(c)) for c in clusters]
    except:
        return []

# =====================================
# CARGA Y VALIDACIÓN DE DATOS
# =====================================
data = descargar_datos(ticker, interval, period)

if data is None:
    st.info("🔍 No se dispone de datos para mostrar. Intenta cambiar el activo o intervalo.")
    st.stop()

data = calcular_indicadores(data)

if data is None or data.empty:
    st.error("❌ No se pudieron calcular indicadores. Datos insuficientes.")
    st.stop()

if len(data) == 0:
    st.error("❌ El DataFrame está vacío después del procesamiento.")
    st.stop()

ult = data.iloc[-1]
precio = ult['Close']
data.index = pd.to_datetime(data.index)

# =====================================
# MERCADO ACTUAL (Nueva York, Tokio, etc)
# =====================================
def mercado_actual():
    utc_now = datetime.utcnow().time()
    if time(0, 0) <= utc_now < time(9, 0):
        return "🌙 Tokio (Asia)"
    elif time(9, 0) <= utc_now < time(16, 0):
        return "🌆 Londres (Europa)"
    elif time(14, 0) <= utc_now < time(21, 0):
        return "🗽 Nueva York (EE.UU.)"
    else:
        return "🌊 Sídney (Pacífico)"

mercado = mercado_actual()

# =====================================
# DASHBOARD
# =====================================
col1, col2, col3, col4 = st.columns(4)
col1.metric("Precio", f"${precio:.2f}")
col2.metric("RSI", f"{ult['RSI']:.1f}")
col3.metric("Volumen", f"{ult['Volume']:.0f}")
col4.metric("Tendencia", "🟢 Alcista" if ult['EMA9'] > ult['EMA20'] else "🔴 Bajista")

st.markdown(f"### 🌐 Mercado actual: **{mercado}**")

# =====================================
# PROBABILIDAD DE SUBIDA O BAJADA (%)
# =====================================
st.subheader("📊 Probabilidad de Movimiento")

# Ponderación de señales
puntos_alcista = 0
puntos_bajista = 0

# 1. Tendencia EMA
if ult['EMA9'] > ult['EMA20']:
    puntos_alcista += 3
else:
    puntos_bajista += 3

# 2. RSI
if 30 < ult['RSI'] < 70:
    puntos_alcista += 2 if ult['RSI'] > 50 else 0
    puntos_bajista += 2 if ult['RSI'] < 50 else 0
elif ult['RSI'] < 30:
    puntos_alcista += 4
elif ult['RSI'] > 70:
    puntos_bajista += 4

# 3. MACD
if ult['MACD'] > ult['MACD_Signal']:
    puntos_alcista += 2
else:
    puntos_bajista += 2

# 4. Bandas de Bollinger
if precio < ult['BB_Low']:
    puntos_alcista += 3  # Sobrevendido → subida
elif precio > ult['BB_High']:
    puntos_bajista += 3  # Sobrecomprado → bajada

# 5. Señal actual
if ult["Signal"] == "BUY":
    puntos_alcista += 2
elif ult["Signal"] == "SELL":
    puntos_bajista += 2

# Calcular porcentajes
total = puntos_alcista + puntos_bajista
if total == 0:
    prob_suba = 50.0
    prob_baje = 50.0
else:
    prob_suba = (puntos_alcista / total) * 100
    prob_baje = (puntos_bajista / total) * 100

# Mostrar métricas
col_prob1, col_prob2 = st.columns(2)
col_prob1.metric(
    "📈 Probabilidad de Subida",
    f"{prob_suba:.1f}%",
    delta=f"+{prob_suba - 50:.1f}%" if prob_suba > 50 else f"{prob_suba - 50:.1f}%",
    delta_color="normal"
)
col_prob2.metric(
    "📉 Probabilidad de Bajada",
    f"{prob_baje:.1f}%",
    delta=f"+{prob_baje - 50:.1f}%" if prob_baje > 50 else f"{prob_baje - 50:.1f}%",
    delta_color="inverse"
)

# Mensaje de tendencia
if prob_suba > 60:
    st.success(f"🟢 Alta probabilidad de subida ({prob_suba:.1f}%) → Ideal para estrategias alcistas.")
elif prob_baje > 60:
    st.error(f"🔴 Alta probabilidad de bajada ({prob_baje:.1f}%) → Ideal para estrategias bajistas.")
else:
    st.info(f"🟡 Mercado neutral: subida {prob_suba:.1f}%, bajada {prob_baje:.1f}% → Espera confirmación.")

# =====================================
# ESTRATEGIA RECOMENDADA
# =====================================
st.subheader("📌 Estrategia recomendada")
try:
    estrategia = []
    if ult['EMA9'] > ult['EMA20']:
        estrategia.append("📈 Tendencia Alcista (EMA9 > EMA20)")
    else:
        estrategia.append("📉 Tendencia Bajista (EMA9 < EMA20)")

    if ult['MACD'] > ult['MACD_Signal']:
        estrategia.append("✅ Confirmación MACD alcista")
    else:
        estrategia.append("⚠️ MACD bajista")

    if ult['RSI'] > 70:
        estrategia.append("🔴 RSI sobrecomprado → cuidado con venta")
    elif ult['RSI'] < 30:
        estrategia.append("🟢 RSI sobrevendido → posible rebote")

    if precio > ult['BB_High']:
        estrategia.append("🟣 Precio sobre Banda Superior → posible corrección")
    elif precio < ult['BB_Low']:
        estrategia.append("🟣 Precio bajo Banda Inferior → posible rebote")

    if ult["Signal"] == "BUY":
        estrategia.append("🟢 <b>SEÑAL DE COMPRA DETECTADA</b>")
    elif ult["Signal"] == "SELL":
        estrategia.append("🔴 <b>SEÑAL DE VENTA DETECTADA</b>")

    for e in estrategia:
        st.markdown(f"- {e}", unsafe_allow_html=True)
except Exception as e:
    st.warning("No se pudo generar la estrategia.")

# ================================
# 🔥 DONDE COMPRAR Y VENDER
# ================================
st.subheader("📍 Dónde Comprar y Vender")

señales = data[data["Signal"].isin(["BUY", "SELL"])]

if not señales.empty:
    ultima = señales.iloc[-1]
    if ultima["Signal"] == "BUY":
        st.markdown(f"""
        ### 🟢 Zona de Compra
        - **Entrada:** `$ {ultima['Buy_Zone']:.2f}`
        - **Stop-Loss:** `$ {ultima['Stop_Loss']:.2f}`
        - **Take-Profit:** `$ {ultima['Take_Profit']:.2f}`
        - **Relación Riesgo/Beneficio:** 1:2
        """, unsafe_allow_html=True)
        st.success(f"✅ Comprar cerca de {ultima['Buy_Zone']:.2f}, SL: {ultima['Stop_Loss']:.2f}, TP: {ultima['Take_Profit']:.2f}")

    elif ultima["Signal"] == "SELL":
        st.markdown(f"""
        ### 🔴 Zona de Venta
        - **Entrada:** `$ {ultima['Sell_Zone']:.2f}`
        - **Stop-Loss:** `$ {ultima['Stop_Loss']:.2f}`
        - **Take-Profit:** `$ {ultima['Take_Profit']:.2f}`
        - **Relación Riesgo/Beneficio:** 1:2
        """, unsafe_allow_html=True)
        st.error(f"❌ Vender cerca de {ultima['Sell_Zone']:.2f}, SL: {ultima['Stop_Loss']:.2f}, TP: {ultima['Take_Profit']:.2f}")
else:
    st.info("🔍 No hay señales recientes. Esperando confirmación de tendencia...")

# =====================================
# BOTÓN DE REFRESCAR MANUAL
# =====================================
st.sidebar.markdown("### 🔁 Control")
if st.sidebar.button("🔄 Refrescar Datos"):
    st.cache_data.clear()
    st.rerun()

# =====================================
# ALERTA: TOQUE A BANDAS DE BOLLINGER
# =====================================
st.subheader("🔔 Alertas de Bandas de Bollinger")

bb_high = ult['BB_High']
bb_low = ult['BB_Low']

touch_upper = precio >= bb_high * 0.995
touch_lower = precio <= bb_low * 1.005

if touch_upper:
    st.warning(f"🚨 **¡Precio tocó la Banda Superior!** (${bb_high:.2f}) → Posible reversión a la baja")
elif touch_lower:
    st.success(f"🟢 **¡Precio tocó la Banda Inferior!** (${bb_low:.2f}) → Posible rebote alcista")
else:
    st.info(f"🔵 Precio (${precio:.2f}) dentro de las bandas. Sin toque reciente.")

# Historial de alertas
if 'historial_alertas' not in st.session_state:
    st.session_state.historial_alertas = []

alerta_text = ""
if touch_upper:
    alerta_text = f"🚨 Tocó BB Superior (${bb_high:.2f})"
elif touch_lower:
    alerta_text = f"🟢 Tocó BB Inferior (${bb_low:.2f})"

if alerta_text:
    full_alert = f"[{datetime.now().strftime('%H:%M')}] {alerta_text}"
    if len(st.session_state.historial_alertas) == 0 or st.session_state.historial_alertas[-1] != full_alert:
        st.session_state.historial_alertas.append(full_alert)

with st.expander("📋 Historial de alertas (últimas 5)"):
    for msg in st.session_state.historial_alertas[-5:]:
        st.write("• " + msg)

# =====================================
# GRÁFICO PRINCIPAL
# =====================================
st.subheader("📊 Gráfico estilo TradingView")
plot_data = data.tail(150).reset_index()

fig = make_subplots(
    rows=3, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    row_heights=[0.6, 0.2, 0.2],
    subplot_titles=(f"{ticker} – Velas", "Volumen", "RSI")
)

# Velas
fig.add_trace(go.Candlestick(
    x=plot_data['Datetime'],
    open=plot_data['Open'],
    high=plot_data['High'],
    low=plot_data['Low'],
    close=plot_data['Close'],
    name="Precio",
    increasing_line_color="lime",
    decreasing_line_color="red",
    showlegend=False
), row=1, col=1)

# EMA
fig.add_trace(go.Scatter(
    x=plot_data['Datetime'], y=plot_data['EMA9'],
    line=dict(color="orange", width=1.5), name="EMA9"
), row=1, col=1)
fig.add_trace(go.Scatter(
    x=plot_data['Datetime'], y=plot_data['EMA20'],
    line=dict(color="blue", width=1.5), name="EMA20"
), row=1, col=1)

# Bandas de Bollinger
fig.add_trace(go.Scatter(
    x=plot_data['Datetime'], y=plot_data['BB_High'],
    line=dict(color="purple", width=1, dash="dot"), name="BB Superior"
), row=1, col=1)
fig.add_trace(go.Scatter(
    x=plot_data['Datetime'], y=plot_data['BB_Low'],
    line=dict(color="purple", width=1, dash="dot"), name="BB Inferior"
), row=1, col=1)
fig.add_trace(go.Scatter(
    x=plot_data['Datetime'], y=plot_data['BB_Mid'],
    line=dict(color="gray", width=1, dash="dash"), name="BB Media"
), row=1, col=1)

# Soportes y resistencias
peaks, troughs = detectar_peaks_troughs(data)
soportes_resistencias = pd.Series(dtype=float)
if len(peaks) > 0:
    soportes_resistencias = pd.concat([soportes_resistencias, pd.Series(data['High'].iloc[peaks])])
if len(troughs) > 0:
    soportes_resistencias = pd.concat([soportes_resistencias, pd.Series(data['Low'].iloc[troughs])])
niveles = clusterizar_niveles(soportes_resistencias)
soportes = [n for n in niveles if n < precio]
resistencias = [n for n in niveles if n > precio]
soportes_vis = sorted(soportes)[-2:] if len(soportes) >= 1 else []
resistencias_vis = sorted(resistencias)[:2] if len(resistencias) >= 1 else []

for nivel in soportes_vis:
    fig.add_hline(y=nivel, line_color="lime", opacity=0.6, line_dash="dot", row=1, col=1)
for nivel in resistencias_vis:
    fig.add_hline(y=nivel, line_color="red", opacity=0.6, line_dash="dot", row=1, col=1)

# Señales
buy_zone = plot_data.dropna(subset=["Buy_Zone"])
sell_zone = plot_data.dropna(subset=["Sell_Zone"])
if not buy_zone.empty:
    fig.add_trace(go.Scatter(
        x=buy_zone["Datetime"], y=buy_zone["Buy_Zone"],
        mode="markers+text", marker_symbol="circle", marker_size=10,
        marker_color="green", text=["🟢"] * len(buy_zone), textposition="middle right",
        name="Compra"
    ), row=1, col=1)
if not sell_zone.empty:
    fig.add_trace(go.Scatter(
        x=sell_zone["Datetime"], y=sell_zone["Sell_Zone"],
        mode="markers+text", marker_symbol="circle", marker_size=10,
        marker_color="red", text=["🔴"] * len(sell_zone), textposition="middle right",
        name="Venta"
    ), row=1, col=1)

# Volumen
fig.add_trace(go.Bar(
    x=plot_data['Datetime'], y=plot_data['Volume'],
    name="Volumen", marker_color="gray"
), row=2, col=1)
fig.add_trace(go.Scatter(
    x=plot_data['Datetime'], y=plot_data['Vol_Mean'],
    line=dict(color="yellow", width=1), name="Vol. Medio"
), row=2, col=1)

# RSI
fig.add_trace(go.Scatter(
    x=plot_data['Datetime'], y=plot_data['RSI'], name="RSI", line=dict(color="white", width=1.5)
), row=3, col=1)
fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
fig.add_hline(y=30, line_dash="dash", line_color="lime", row=3, col=1)

# Layout
fig.update_layout(
    template="plotly_dark",
    height=800,
    xaxis_rangeslider_visible=False,
    hovermode="x unified",
    margin=dict(l=10, r=10, t=30, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)

st.plotly_chart(fig, use_container_width=True)