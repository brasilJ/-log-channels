"""Log channel: ln(price) = a + b*t fitted over a window, with ±1/2/3σ bands of the residuals.

Run:  .venv/bin/streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

ASSETS = {"QQQ": "QQQ", "SPY": "SPY", "Gold": "GLD", "Bitcoin": "BTC-USD", "Eli Lilly": "LLY"}
WINDOWS = ["3y", "5y", "10y", "20y", "Max"]

BG, PANEL, GRID, TEXT, MUTED = "#0b0f17", "#121826", "#1e2635", "#e6e9ef", "#8b93a7"
PRICE, TREND = "#f5f7fb", "#6b7488"
BUY = ["rgba(34,197,94,0.10)", "rgba(34,197,94,0.18)", "rgba(34,197,94,0.28)"]   # -1, -2, -3
SELL = ["rgba(239,68,68,0.08)", "rgba(239,68,68,0.15)", "rgba(239,68,68,0.24)"]  # +1, +2, +3

st.set_page_config(page_title="Log Channel", layout="wide", initial_sidebar_state="collapsed")
st.markdown(f"""
<style>
  #MainMenu, header, footer, [data-testid="stToolbar"], [data-testid="stSidebar"] {{display:none !important;}}
  .stApp {{background:{BG};}}
  .block-container {{padding-top:2rem; max-width:1300px;}}
  html, body, [class*="css"] {{font-family:'Inter',-apple-system,system-ui,sans-serif; color:{TEXT};}}
  .title {{font-size:1.6rem; font-weight:650; letter-spacing:-0.02em; margin:0;}}
  .sub {{color:{MUTED}; font-size:.9rem; margin-bottom:1.2rem;}}
  .cards {{display:flex; gap:12px; flex-wrap:wrap; margin:.6rem 0 1rem;}}
  .card {{background:{PANEL}; border:1px solid {GRID}; border-radius:12px; padding:12px 16px; min-width:150px; flex:1;}}
  .card .k {{color:{MUTED}; font-size:.75rem; text-transform:uppercase; letter-spacing:.06em;}}
  .card .v {{font-size:1.35rem; font-weight:600; margin-top:2px; font-variant-numeric:tabular-nums;}}
  .card .d {{color:{MUTED}; font-size:.8rem; font-variant-numeric:tabular-nums;}}
  .pill {{display:inline-block; padding:2px 10px; border-radius:999px; font-size:.8rem; font-weight:600;}}
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=3600)
def load(ticker: str) -> pd.Series:
    df = yf.download(ticker, period="max", interval="1d", auto_adjust=True, progress=False)
    s = df["Close"].squeeze().dropna()
    s.index = pd.to_datetime(s.index).tz_localize(None)
    return s[s > 0]


def fit_channel(price: pd.Series) -> pd.DataFrame:
    y = np.log(price.values)
    x = (price.index - price.index[0]).days.values.astype(float)
    b, a = np.polyfit(x, y, 1)
    trend = a + b * x
    sd = (y - trend).std(ddof=2)
    out = pd.DataFrame({"price": price.values, "trend": np.exp(trend), "z": (y - trend) / sd}, index=price.index)
    for k in (1, 2, 3):
        out[f"+{k}"] = np.exp(trend + k * sd)
        out[f"-{k}"] = np.exp(trend - k * sd)
    out.attrs["cagr"] = np.exp(b * 365.25) - 1
    return out


def zone(z):
    if z <= -2: return "Deep oversold", "#22c55e"
    if z <= -1: return "Oversold", "#4ade80"
    if z < 1:   return "In channel", MUTED
    if z < 2:   return "Overbought", "#f87171"
    return "Extreme", "#ef4444"


# ---------- controls ----------
st.markdown('<p class="title">Log Channel</p><p class="sub">Log-linear trend with ±1, 2, 3σ bands</p>',
            unsafe_allow_html=True)
c1, c2 = st.columns([3, 2])
name = c1.segmented_control("Asset", list(ASSETS), default="QQQ", label_visibility="collapsed") or "QQQ"
window = c2.segmented_control("Window", WINDOWS, default="10y", label_visibility="collapsed") or "10y"

s = load(ASSETS[name])
if window != "Max":
    s = s[s.index >= s.index[-1] - pd.DateOffset(years=int(window[:-1]))]
ch = fit_channel(s)
last = ch.iloc[-1]
label, color = zone(last["z"])

# ---------- stat cards ----------
def card(k, v, d=""):
    return f'<div class="card"><div class="k">{k}</div><div class="v">{v}</div><div class="d">{d}</div></div>'

fmt = lambda v: f"{v:,.0f}" if v >= 1000 else f"{v:,.2f}"
pct = lambda lvl: f"{lvl / last['price'] - 1:+.1%} from price"
st.markdown('<div class="cards">' +
    card("Price", fmt(last["price"]), f"trend {fmt(last['trend'])}") +
    card("Position", f"{last['z']:+.2f}σ",
         f'<span class="pill" style="background:{color}22;color:{color}">{label}</span>') +
    card("−1σ", fmt(last["-1"]), pct(last["-1"])) +
    card("−2σ", fmt(last["-2"]), pct(last["-2"])) +
    card("−3σ", fmt(last["-3"]), pct(last["-3"])) +
    card("Trend growth", f"{ch.attrs['cagr']:.1%}", "per year") +
    '</div>', unsafe_allow_html=True)

# ---------- chart ----------
fig = go.Figure()
# bands drawn bottom-up so each fill goes down to the previous trace
layers = [("-3", None), ("-2", BUY[2]), ("-1", BUY[1]), ("trend", BUY[0]),
          ("+1", SELL[0]), ("+2", SELL[1]), ("+3", SELL[2])]
for col, fill in layers:
    fig.add_trace(go.Scatter(x=ch.index, y=ch[col], mode="lines", hoverinfo="skip", showlegend=False,
                             line=dict(width=0.6, color="rgba(139,147,167,0.35)"),
                             fill="tonexty" if fill else None, fillcolor=fill))
fig.add_trace(go.Scatter(x=ch.index, y=ch["trend"], mode="lines", line=dict(color=TREND, width=1.2, dash="dash"),
                         hoverinfo="skip", showlegend=False))
fig.add_trace(go.Scatter(x=ch.index, y=ch["price"], mode="lines", line=dict(color=PRICE, width=1.6),
                         customdata=ch["z"], showlegend=False,
                         hovertemplate="%{x|%d %b %Y}<br><b>%{y:,.2f}</b><br>%{customdata:+.2f}σ<extra></extra>"))
fig.add_trace(go.Scatter(x=[ch.index[-1]], y=[last["price"]], mode="markers", hoverinfo="skip", showlegend=False,
                         marker=dict(size=9, color=color, line=dict(width=2, color=BG))))
for k in ("+3", "+2", "+1", "-1", "-2", "-3"):
    fig.add_annotation(x=ch.index[-1], y=np.log10(ch[k].iloc[-1]), text=f"{k}σ", showarrow=False,
                       xanchor="left", xshift=6, font=dict(size=11, color=MUTED))
fig.update_layout(
    height=620, paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=MUTED, size=12),
    margin=dict(l=10, r=40, t=10, b=10), hovermode="x",
    hoverlabel=dict(bgcolor=PANEL, bordercolor=GRID, font=dict(color=TEXT)),
    xaxis=dict(showgrid=False, linecolor=GRID, showspikes=True, spikecolor=MUTED, spikethickness=1),
    yaxis=dict(type="log", gridcolor=GRID, zeroline=False, side="left", tickformat=",.0f"),
)
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ---------- all assets × all windows ----------
def window_slice(s, w):
    return s if w == "Max" else s[s.index >= s.index[-1] - pd.DateOffset(years=int(w[:-1]))]


def reading(zs):
    """Votes across every window: how many say oversold / overbought."""
    z = list(zs.values()); n = len(z)
    d2, d1, u1 = sum(v <= -2 for v in z), sum(v <= -1 for v in z), sum(v >= 1 for v in z)
    if d2 >= 3:     return f"Deep oversold · add heavily ({d2}/{n} ≤ −2σ)", "#22c55e"
    if d1 >= 4:     return f"Oversold · accumulate ({d1}/{n} ≤ −1σ)", "#4ade80"
    if d1 >= 2:     return f"Partly oversold · small ({d1}/{n} ≤ −1σ)", "#facc15"
    if u1 >= 3:     return f"Stretched · wait ({u1}/{n} ≥ +1σ)", "#f87171"
    return f"Neutral · wait ({d1}/{n} ≤ −1σ)", MUTED


def zcell(z):
    a = min(abs(z) / 3, 1) * 0.45
    bg = f"rgba(34,197,94,{a:.2f})" if z < 0 else f"rgba(239,68,68,{a:.2f})"
    return f'<td class="num" style="background:{bg}">{z:+.2f}</td>'


rows = []
for n, t in ASSETS.items():
    full = load(t)
    zs = {w: fit_channel(window_slice(full, w))["z"].iloc[-1] for w in WINDOWS}
    rows.append((n, full.iloc[-1], full.iloc[-1] / full.max() - 1, zs, *reading(zs)))
rows.sort(key=lambda r: sum(r[3].values()))

head = "".join(f"<th>{w}</th>" for w in WINDOWS)
body = "".join(
    f'<tr{" class=sel" if n == name else ""}><td class="asset">{n}</td><td class="num">{fmt(p)}</td>'
    f'<td class="num">{dd:+.0%}</td>' + "".join(zcell(zs[w]) for w in WINDOWS) +
    f'<td><span class="pill" style="background:{c}22;color:{c}">{lab}</span></td></tr>'
    for n, p, dd, zs, lab, c in rows)
st.markdown(f"""
<style>
  .tbl {{width:100%; border-collapse:separate; border-spacing:0; background:{PANEL}; border:1px solid {GRID};
         border-radius:12px; overflow:hidden; margin-top:1.5rem; font-size:.9rem;}}
  .tbl th {{color:{MUTED}; font-weight:500; font-size:.75rem; text-transform:uppercase; letter-spacing:.06em;
            text-align:right; padding:10px 14px; border-bottom:1px solid {GRID};}}
  .tbl th:first-child, .tbl th:last-child {{text-align:left;}}
  .tbl td {{padding:10px 14px; border-bottom:1px solid {GRID};}}
  .tbl tr:last-child td {{border-bottom:none;}}
  .tbl .num {{text-align:right; font-variant-numeric:tabular-nums;}}
  .tbl .asset {{font-weight:600;}}
  .tbl tr.sel td.asset {{box-shadow:inset 3px 0 0 {PRICE};}}
</style>
<p class="title" style="font-size:1.1rem;margin-top:1.5rem">All assets · σ from trend by fit window</p>
<table class="tbl"><tr><th>Asset</th><th>Price</th><th>From peak</th>{head}<th>Reading (all windows)</th></tr>{body}</table>
<p class="sub" style="margin-top:.5rem">Sorted most oversold first. Reading counts how many of the five windows put the price at or beyond each band.</p>
""", unsafe_allow_html=True)
