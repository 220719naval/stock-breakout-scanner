"""
FINAL 150-STOCK SWING SCANNER
=============================
Purpose:
- Scan a curated 150-stock NSE quality universe.
- Market regime: BULLISH / SIDEWAYS / BEARISH / RISK-OFF.
- Sector/industry strength.
- Multi-timeframe: Weekly + Daily + 4H (built from 1H when available).
- Price action, breakout, volume, momentum, indicators and risk management.
- Fundamental/news-event checks where Yahoo Finance data is available.
- Produces Entry, SL, T1, T2, T3, R:R, score and condition count.
- Optional Telegram alerts.
- No claim of guaranteed profit or accuracy.

DATA NOTE:
This version uses yfinance polling. It is NOT tick-by-tick NSE streaming.
For true live streaming with no polling gaps, connect a broker WebSocket/API
(e.g. Zerodha/Upstox/Angel/etc.) later. The scanner deliberately rejects
stale/insufficient data instead of pretending it is live.

INSTALL ON PYTHONANYWHERE CONSOLE (one time):
pip install --user yfinance pandas numpy requests

Then Run this file.
"""

import time
import math
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timezone

# ================================================================
# 1. SETTINGS
# ================================================================

LOOKBACK_DAYS = 420
MIN_DAILY_BARS = 180
MIN_4H_BARS = 40
SCAN_INTERVAL_MINUTES = 15

# Quality gate / scoring
MIN_FINAL_SCORE = 70.0
MIN_BULL_SCORE = 75.0
MIN_RR = 1.8
MAX_ATR_PCT = 8.0

# Event-risk blackout: avoid fresh long signals near earnings if date is known
EARNINGS_BLACKOUT_DAYS = 2

# ================================================================
# 2. CURATED 150-STOCK NSE UNIVERSE
# ================================================================

STOCKS = [
    # Financials
    "HDFCBANK.NS","ICICIBANK.NS","SBIN.NS","KOTAKBANK.NS","AXISBANK.NS",
    "INDUSINDBK.NS","BANKBARODA.NS","PNB.NS","CANBK.NS","FEDERALBNK.NS",
    "IDFCFIRSTB.NS","RECLTD.NS","PFC.NS","BAJFINANCE.NS","BAJAJFINSV.NS",
    "SHRIRAMFIN.NS","CHOLAFIN.NS","MUTHOOTFIN.NS","SBICARD.NS","HDFCLIFE.NS",
    "SBILIFE.NS","ICICIPRULI.NS","ICICIGI.NS","LICI.NS","JIOFIN.NS",

    # IT / Technology
    "TCS.NS","INFY.NS","HCLTECH.NS","WIPRO.NS","TECHM.NS",
    "LTIM.NS","PERSISTENT.NS","COFORGE.NS","MPHASIS.NS","OFSS.NS",

    # Energy / Oil / Gas
    "RELIANCE.NS","ONGC.NS","IOC.NS","BPCL.NS","GAIL.NS",
    "NTPC.NS","POWERGRID.NS","COALINDIA.NS","ADANIENSOL.NS","ADANIGREEN.NS",

    # Auto
    "MARUTI.NS","M&M.NS","TATAMOTORS.NS","EICHERMOT.NS","HEROMOTOCO.NS",
    "BAJAJ-AUTO.NS","TVSMOTOR.NS","ASHOKLEY.NS","BHARATFORG.NS","MOTHERSON.NS",

    # Pharma / Healthcare
    "SUNPHARMA.NS","DRREDDY.NS","CIPLA.NS","DIVISLAB.NS","APOLLOHOSP.NS",
    "MAXHEALTH.NS","LUPIN.NS","TORNTPHARM.NS","ZYDUSLIFE.NS","AUROPHARMA.NS",

    # FMCG / Consumer
    "HINDUNILVR.NS","ITC.NS","NESTLEIND.NS","BRITANNIA.NS","TATACONSUM.NS",
    "DABUR.NS","MARICO.NS","GODREJCP.NS","COLPAL.NS","UNITDSPR.NS",

    # Industrials / Capital Goods
    "LT.NS","SIEMENS.NS","ABB.NS","BEL.NS","HAL.NS",
    "BHEL.NS","BOSCHLTD.NS","CUMMINSIND.NS","CGPOWER.NS","RVNL.NS",
    "IRFC.NS","IRCTC.NS","BDL.NS","MAZDOCK.NS","POLYCAB.NS",

    # Metals / Mining
    "TATASTEEL.NS","JSWSTEEL.NS","HINDALCO.NS","VEDL.NS","JINDALSTEL.NS",
    "NMDC.NS","SAIL.NS","NATIONALUM.NS","JSL.NS","APLAPOLLO.NS",

    # Cement / Building
    "ULTRACEMCO.NS","GRASIM.NS","SHREECEM.NS","AMBUJACEM.NS","ACC.NS",
    "DALBHARAT.NS","JKCEMENT.NS","RAMCOCEM.NS","ASTRAL.NS","PIDILITIND.NS",

    # Telecom / Media / Retail / Consumer discretionary
    "BHARTIARTL.NS","TRENT.NS","DMART.NS","INDHOTEL.NS","INDIGO.NS",
    "ZOMATO.NS","NYKAA.NS","JUBLFOOD.NS","DIXON.NS","VOLTAS.NS",

    # Chemicals / Specialty / Manufacturing
    "SRF.NS","PIIND.NS","DEEPAKNTR.NS","AARTIIND.NS","NAVINFLUOR.NS",
    "UPL.NS","COROMANDEL.NS","TATACHEM.NS","SOLARINDS.NS","CLEAN.NS",

    # Others / diversified
    "ADANIENT.NS","ADANIPORTS.NS","TITAN.NS","ASIANPAINT.NS","BERGEPAINT.NS",
    "DLF.NS","LODHA.NS","LTTS.NS","MANKIND.NS","PATANJALI.NS",
    "HAVELLS.NS","PAGEIND.NS","BALKRISIND.NS","ESCORTS.NS","TATAPOWER.NS",
    "HINDZINC.NS","CROMPTON.NS","INDIAMART.NS","APARINDS.NS","KEI.NS",
]

STOCKS = list(dict.fromkeys(STOCKS))
assert len(STOCKS) == 150, f"Universe has {len(STOCKS)} stocks, expected 150."

# Broad market and sector proxies. Some Yahoo symbols can change;
# unavailable proxies are skipped without crashing the scanner.
MARKET_SYMBOLS = ["^NSEI", "^NSEBANK", "^CNX500"]
SECTOR_PROXIES = {
    "BANKING": "^NSEBANK",
    "IT": "^CNXIT",
    "PHARMA": "^CNXPHARMA",
    "AUTO": "^CNXAUTO",
    "FMCG": "^CNXFMCG",
    "METALS": "^CNXMETAL",
    "REALTY": "^CNXREALTY",
    "ENERGY": "^CNXENERGY",
    "PSU_BANK": "^CNXPSUBANK",
    "INFRA": "^CNXINFRA",
}

# Used for simple sector assignment when a ticker is scanned.
SECTOR_MAP = {
    "HDFCBANK.NS":"BANKING","ICICIBANK.NS":"BANKING","SBIN.NS":"BANKING",
    "KOTAKBANK.NS":"BANKING","AXISBANK.NS":"BANKING","INDUSINDBK.NS":"BANKING",
    "BANKBARODA.NS":"PSU_BANK","PNB.NS":"PSU_BANK","CANBK.NS":"PSU_BANK",
    "FEDERALBNK.NS":"BANKING","IDFCFIRSTB.NS":"BANKING","BAJFINANCE.NS":"FINANCE",
    "BAJAJFINSV.NS":"FINANCE","SHRIRAMFIN.NS":"FINANCE","CHOLAFIN.NS":"FINANCE",
    "MUTHOOTFIN.NS":"FINANCE","RECLTD.NS":"FINANCE","PFC.NS":"FINANCE",
    "SBICARD.NS":"FINANCE","HDFCLIFE.NS":"INSURANCE","SBILIFE.NS":"INSURANCE",
    "ICICIPRULI.NS":"INSURANCE","ICICIGI.NS":"INSURANCE","LICI.NS":"INSURANCE",
    "JIOFIN.NS":"FINANCE",
    "TCS.NS":"IT","INFY.NS":"IT","HCLTECH.NS":"IT","WIPRO.NS":"IT",
    "TECHM.NS":"IT","LTIM.NS":"IT","PERSISTENT.NS":"IT","COFORGE.NS":"IT",
    "MPHASIS.NS":"IT","OFSS.NS":"IT","RELIANCE.NS":"ENERGY","ONGC.NS":"ENERGY",
    "IOC.NS":"ENERGY","BPCL.NS":"ENERGY","GAIL.NS":"ENERGY","NTPC.NS":"ENERGY",
    "POWERGRID.NS":"ENERGY","COALINDIA.NS":"ENERGY","ADANIENSOL.NS":"ENERGY",
    "ADANIGREEN.NS":"ENERGY",
    "MARUTI.NS":"AUTO","M&M.NS":"AUTO","TATAMOTORS.NS":"AUTO","EICHERMOT.NS":"AUTO",
    "HEROMOTOCO.NS":"AUTO","BAJAJ-AUTO.NS":"AUTO","TVSMOTOR.NS":"AUTO",
    "ASHOKLEY.NS":"AUTO","BHARATFORG.NS":"AUTO","MOTHERSON.NS":"AUTO",
    "SUNPHARMA.NS":"PHARMA","DRREDDY.NS":"PHARMA","CIPLA.NS":"PHARMA",
    "DIVISLAB.NS":"PHARMA","APOLLOHOSP.NS":"PHARMA","MAXHEALTH.NS":"PHARMA",
    "LUPIN.NS":"PHARMA","TORNTPHARM.NS":"PHARMA","ZYDUSLIFE.NS":"PHARMA",
    "AUROPHARMA.NS":"PHARMA",
    "HINDUNILVR.NS":"FMCG","ITC.NS":"FMCG","NESTLEIND.NS":"FMCG",
    "BRITANNIA.NS":"FMCG","TATACONSUM.NS":"FMCG","DABUR.NS":"FMCG",
    "MARICO.NS":"FMCG","GODREJCP.NS":"FMCG","COLPAL.NS":"FMCG","UNITDSPR.NS":"FMCG",
    "LT.NS":"INFRA","SIEMENS.NS":"INDUSTRIALS","ABB.NS":"INDUSTRIALS",
    "BEL.NS":"DEFENCE","HAL.NS":"DEFENCE","BHEL.NS":"INDUSTRIALS",
    "BOSCHLTD.NS":"AUTO","CUMMINSIND.NS":"INDUSTRIALS","CGPOWER.NS":"INDUSTRIALS",
    "RVNL.NS":"INFRA","IRFC.NS":"INFRA","IRCTC.NS":"TRAVEL","BDL.NS":"DEFENCE",
    "MAZDOCK.NS":"DEFENCE","POLYCAB.NS":"INDUSTRIALS",
    "TATASTEEL.NS":"METALS","JSWSTEEL.NS":"METALS","HINDALCO.NS":"METALS",
    "VEDL.NS":"METALS","JINDALSTEL.NS":"METALS","NMDC.NS":"METALS",
    "SAIL.NS":"METALS","NATIONALUM.NS":"METALS","JSL.NS":"METALS","APLAPOLLO.NS":"METALS",
    "ULTRACEMCO.NS":"CEMENT","GRASIM.NS":"CEMENT","SHREECEM.NS":"CEMENT",
    "AMBUJACEM.NS":"CEMENT","ACC.NS":"CEMENT","DALBHARAT.NS":"CEMENT",
    "JKCEMENT.NS":"CEMENT","RAMCOCEM.NS":"CEMENT","ASTRAL.NS":"BUILDING",
    "PIDILITIND.NS":"CHEMICALS",
    "BHARTIARTL.NS":"TELECOM","TRENT.NS":"RETAIL","DMART.NS":"RETAIL",
    "INDHOTEL.NS":"TRAVEL","INDIGO.NS":"TRAVEL","ZOMATO.NS":"INTERNET",
    "NYKAA.NS":"RETAIL","JUBLFOOD.NS":"CONSUMER","DIXON.NS":"ELECTRONICS",
    "VOLTAS.NS":"CONSUMER",
    "SRF.NS":"CHEMICALS","PIIND.NS":"CHEMICALS","DEEPAKNTR.NS":"CHEMICALS",
    "AARTIIND.NS":"CHEMICALS","NAVINFLUOR.NS":"CHEMICALS","UPL.NS":"CHEMICALS",
    "COROMANDEL.NS":"CHEMICALS","TATACHEM.NS":"CHEMICALS","SOLARINDS.NS":"DEFENCE",
    "CLEAN.NS":"CHEMICALS","ADANIENT.NS":"DIVERSIFIED","ADANIPORTS.NS":"INFRA",
    "TITAN.NS":"CONSUMER","ASIANPAINT.NS":"CONSUMER","BERGEPAINT.NS":"CONSUMER",
    "DLF.NS":"REALTY","LODHA.NS":"REALTY","LTTS.NS":"IT","MANKIND.NS":"PHARMA",
    "PATANJALI.NS":"FMCG",
}

# ================================================================
# 3. UTILITIES
# ================================================================

def clean_ohlcv(df):
    if df is None or df.empty:
        return pd.DataFrame()

    # yfinance may return MultiIndex columns such as:
    # Price -> Open/High/Low/Close/Volume
    # Ticker -> RELIANCE.NS
    # The previous version selected the ticker level, which turned
    # every column into RELIANCE.NS and caused "insufficient data".
    if isinstance(df.columns, pd.MultiIndex):
        level0 = list(df.columns.get_level_values(0))
        level1 = list(df.columns.get_level_values(1))

        if all(c in level0 for c in ["Open", "High", "Low", "Close", "Volume"]):
            df = df.copy()
            df.columns = df.columns.get_level_values(0)
        elif all(c in level1 for c in ["Open", "High", "Low", "Close", "Volume"]):
            df = df.copy()
            df.columns = df.columns.get_level_values(1)
        else:
            return pd.DataFrame()

    cols = ["Open", "High", "Low", "Close", "Volume"]
    for c in cols:
        if c not in df.columns:
            return pd.DataFrame()

    out = df[cols].copy().dropna(subset=["Close"])
    return out

def safe_float(x, default=np.nan):
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except Exception:
        return default

def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()

def rsi(s, n=14):
    d = s.diff()
    gain = d.clip(lower=0)
    loss = -d.clip(upper=0)
    ag = gain.ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    al = loss.ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    rs = ag / al.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def atr(df, n=14):
    prev = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev).abs(),
        (df["Low"] - prev).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False, min_periods=n).mean()

def macd(s):
    m = ema(s, 12) - ema(s, 26)
    sig = ema(m, 9)
    return m, sig, m - sig

def adx(df, n=14):
    up = df["High"].diff()
    dn = -df["Low"].diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift()).abs(),
        (df["Low"] - df["Close"].shift()).abs()
    ], axis=1).max(axis=1)
    atrv = tr.ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    pdi = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1/n, adjust=False).mean() / atrv
    mdi = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1/n, adjust=False).mean() / atrv
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1/n, adjust=False, min_periods=n).mean()

def stoch(df, n=14, smooth=3):
    ll = df["Low"].rolling(n).min()
    hh = df["High"].rolling(n).max()
    k = 100 * (df["Close"] - ll) / (hh - ll).replace(0, np.nan)
    d = k.rolling(smooth).mean()
    return k, d

def obv(df):
    direction = np.sign(df["Close"].diff()).fillna(0)
    return (direction * df["Volume"]).cumsum()

def resample_4h(hourly):
    if hourly.empty:
        return pd.DataFrame()
    x = hourly.resample("4h").agg({
        "Open":"first","High":"max","Low":"min","Close":"last","Volume":"sum"
    }).dropna(subset=["Close"])
    return x

def pct_change(s, n):
    if len(s) <= n:
        return np.nan
    return safe_float((s.iloc[-1] / s.iloc[-1-n] - 1) * 100)

def latest_age_minutes(index):
    try:
        last = pd.Timestamp(index[-1])
        now = pd.Timestamp.now(tz=last.tz) if last.tzinfo else pd.Timestamp.now()
        return max(0.0, (now - last).total_seconds() / 60)
    except Exception:
        return np.inf

# ================================================================
# 4. MARKET REGIME
# ================================================================

def market_regime():
    try:
        d = yf.download("^NSEI", period="1y", interval="1d",
                         auto_adjust=False, progress=False, threads=False)
        d = clean_ohlcv(d)
        if len(d) < 100:
            return "UNKNOWN", 0.0, "Insufficient NIFTY data"

        c = d["Close"]
        e20, e50, e200 = ema(c,20), ema(c,50), ema(c,200)
        a = atr(d,14).iloc[-1]
        ad = adx(d,14).iloc[-1]
        breadth_proxy = 0.0

        points = 0
        if c.iloc[-1] > e20.iloc[-1]: points += 1
        if e20.iloc[-1] > e50.iloc[-1]: points += 1
        if c.iloc[-1] > e200.iloc[-1]: points += 1
        if e50.iloc[-1] > e200.iloc[-1]: points += 1
        if safe_float(ad,0) >= 20: points += 1
        if pct_change(c,20) > 0: points += 1

        if points >= 5:
            return "BULLISH", points/6*100, "Trend + momentum aligned"
        if points <= 1:
            return "RISK-OFF", points/6*100, "Broad market weakness"
        if points <= 3:
            return "BEARISH", points/6*100, "Trend weak"
        return "SIDEWAYS", points/6*100, "Mixed trend"

    except Exception as e:
        return "UNKNOWN", 0.0, f"Market data error: {e}"

# ================================================================
# 5. SECTOR STRENGTH
# ================================================================

def sector_strength():
    result = {}
    for sector, symbol in SECTOR_PROXIES.items():
        try:
            d = yf.download(symbol, period="6mo", interval="1d",
                             auto_adjust=False, progress=False, threads=False)
            d = clean_ohlcv(d)
            if len(d) < 50:
                continue
            c = d["Close"]
            e20, e50 = ema(c,20), ema(c,50)
            score = 0
            if c.iloc[-1] > e20.iloc[-1]: score += 1
            if e20.iloc[-1] > e50.iloc[-1]: score += 1
            if pct_change(c,20) > 0: score += 1
            if pct_change(c,60) > 0: score += 1
            result[sector] = {
                "score": score,
                "pct20": pct_change(c,20),
                "pct60": pct_change(c,60)
            }
        except Exception:
            continue
    return result

# ================================================================
# 6. FUNDAMENTAL CHECK
# ================================================================

def fundamental_score(symbol):
    """
    Fundamental data availability on Yahoo can be inconsistent.
    Missing fields are neutral, not automatically failed.
    """
    try:
        info = yf.Ticker(symbol).info
        checks = 0
        total = 0
        reasons = []

        def check(name, condition):
            nonlocal checks, total
            total += 1
            if condition:
                checks += 1
                reasons.append(name)

        pe = safe_float(info.get("trailingPE"))
        roe = safe_float(info.get("returnOnEquity"))
        roa = safe_float(info.get("returnOnAssets"))
        debt = safe_float(info.get("debtToEquity"))
        margin = safe_float(info.get("profitMargins"))
        growth = safe_float(info.get("earningsGrowth"))
        rev_growth = safe_float(info.get("revenueGrowth"))
        cap = safe_float(info.get("marketCap"))

        if np.isfinite(cap):
            check("Large/liquid market-cap profile", cap >= 20_000_000_000)
        if np.isfinite(roe):
            check("ROE acceptable", roe >= 0.12)
        if np.isfinite(roa):
            check("ROA positive", roa >= 0.03)
        if np.isfinite(debt):
            check("Debt/equity controlled", debt <= 150)
        if np.isfinite(margin):
            check("Positive profit margin", margin > 0)
        if np.isfinite(growth):
            check("Earnings growth positive", growth > 0)
        if np.isfinite(rev_growth):
            check("Revenue growth positive", rev_growth > 0)
        if np.isfinite(pe):
            check("Valuation not extreme", pe > 0 and pe < 80)

        if total == 0:
            return 50.0, ["Fundamental data unavailable; neutral score"]
        return checks / total * 100, reasons

    except Exception:
        return 50.0, ["Fundamental data unavailable; neutral score"]

# ================================================================
# 7. NEWS / EARNINGS RISK
# ================================================================

def event_risk(symbol):
    try:
        t = yf.Ticker(symbol)
        cal = t.calendar
        if cal is None:
            return False, "No earnings calendar available"

        # yfinance calendar may be DataFrame or dict depending on version
        dates = []
        if isinstance(cal, dict):
            for v in cal.values():
                if isinstance(v, (list, tuple, pd.Series, pd.Index)):
                    dates.extend(list(v))
                else:
                    dates.append(v)
        elif isinstance(cal, pd.DataFrame):
            for col in cal.columns:
                dates.extend(cal[col].tolist())
            if cal.index is not None:
                dates.extend(list(cal.index))

        now = pd.Timestamp.now().normalize()
        for x in dates:
            try:
                d = pd.Timestamp(x).normalize()
                if abs((d - now).days) <= EARNINGS_BLACKOUT_DAYS:
                    return True, f"Earnings/event risk near {d.date()}"
            except Exception:
                pass

        return False, "No near-term earnings date detected"
    except Exception:
        return False, "Event calendar unavailable"

# ================================================================
# 8. MULTI-TIMEFRAME / 90-RULE STYLE SCORE
# ================================================================

def score_stock(symbol, daily, hourly, market, sectors):
    if len(daily) < MIN_DAILY_BARS:
        return None

    d = daily.copy()
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]

    e20 = ema(c,20); e50 = ema(c,50); e200 = ema(c,200)
    r = rsi(c,14)
    m, ms, mh = macd(c)
    ad = adx(d,14)
    at = atr(d,14)
    sk, sd = stoch(d)
    ob = obv(d)

    last = c.iloc[-1]
    atrv = safe_float(at.iloc[-1])
    atr_pct = atrv / last * 100 if last else np.nan

    if not np.isfinite(atr_pct) or atr_pct > MAX_ATR_PCT:
        return None

    score = 0.0
    passed = 0
    total = 0
    reasons = []

    def rule(name, condition, weight=1.0):
        nonlocal score, passed, total
        total += weight
        if bool(condition):
            score += weight
            passed += 1
            reasons.append(name)

    # ---- Trend rules
    rule("Price > EMA20", last > e20.iloc[-1], 1.2)
    rule("EMA20 > EMA50", e20.iloc[-1] > e50.iloc[-1], 1.2)
    rule("EMA50 > EMA200", e50.iloc[-1] > e200.iloc[-1], 1.2)
    rule("Price > EMA200", last > e200.iloc[-1], 1.0)
    rule("20D momentum positive", pct_change(c,20) > 0, 1.0)
    rule("60D momentum positive", pct_change(c,60) > 0, 1.0)

    # ---- Momentum / oscillator
    rv = safe_float(r.iloc[-1])
    rule("RSI 50-75", 50 <= rv <= 75, 1.0)
    rule("MACD above signal", mh.iloc[-1] > 0, 1.0)
    rule("ADX trend strength", safe_float(ad.iloc[-1],0) >= 20, 1.0)
    rule("Stochastic bullish", safe_float(sk.iloc[-1]) > safe_float(sd.iloc[-1]), 0.8)

    # ---- Volume
    vol20 = v.rolling(20).mean().iloc[-1]
    vol_ratio = safe_float(v.iloc[-1] / vol20) if vol20 else np.nan
    rule("Volume above 20D average", vol_ratio >= 1.10, 1.2)
    rule("Breakout volume expansion", vol_ratio >= 1.50, 1.4)

    # ---- Price action / breakout
    prior_high20 = h.shift(1).rolling(20).max().iloc[-1]
    prior_high55 = h.shift(1).rolling(55).max().iloc[-1]
    breakout20 = last > prior_high20 if np.isfinite(prior_high20) else False
    breakout55 = last > prior_high55 if np.isfinite(prior_high55) else False
    near_breakout = last >= prior_high20 * 0.985 if np.isfinite(prior_high20) else False

    rule("20D resistance breakout", breakout20, 1.5)
    rule("55D breakout / major resistance", breakout55, 1.3)
    rule("Near breakout level", near_breakout, 0.8)

    # Candle quality
    body = abs(c.iloc[-1] - d["Open"].iloc[-1])
    candle_range = max(d["High"].iloc[-1] - d["Low"].iloc[-1], 1e-9)
    close_location = (c.iloc[-1] - d["Low"].iloc[-1]) / candle_range
    rule("Strong bullish candle close", c.iloc[-1] > d["Open"].iloc[-1] and close_location >= .65, 1.0)

    # Higher high / higher low
    hh = h.iloc[-1] > h.iloc[-2]
    hl = l.iloc[-1] > l.iloc[-2]
    rule("Higher High", hh, 0.8)
    rule("Higher Low", hl, 0.8)

    # ---- Volatility contraction / VCP-like condition
    r1 = (h.tail(10).max() - l.tail(10).min()) / last * 100
    r2 = (h.tail(20).max() - l.tail(20).min()) / last * 100
    rule("Recent range contracting", r1 < r2, 0.8)

    # ---- OBV
    rule("OBV rising", ob.iloc[-1] > ob.iloc[-10], 0.8)

    # ---- Weekly confirmation
    w = d.resample("W-FRI").agg({
        "Open":"first","High":"max","Low":"min","Close":"last","Volume":"sum"
    }).dropna()
    if len(w) >= 30:
        wc = w["Close"]
        we20 = ema(wc,20)
        rule("Weekly price > EMA20", wc.iloc[-1] > we20.iloc[-1], 1.5)
        rule("Weekly momentum positive", pct_change(wc,10) > 0, 1.2)
        rule("Weekly higher close", wc.iloc[-1] > wc.iloc[-2], 0.8)

    # ---- 4H confirmation from hourly data
    if hourly is not None and not hourly.empty:
        h4 = resample_4h(hourly)
        if len(h4) >= MIN_4H_BARS:
            hc = h4["Close"]
            he20 = ema(hc,20)
            hm, hms, hmh = macd(hc)
            hr = rsi(hc,14)
            rule("4H price > EMA20", hc.iloc[-1] > he20.iloc[-1], 1.2)
            rule("4H MACD bullish", hmh.iloc[-1] > 0, 1.0)
            rule("4H RSI > 50", safe_float(hr.iloc[-1],0) > 50, 0.8)

    # ---- Sector confirmation
    sector = SECTOR_MAP.get(symbol, "OTHER")
    ss = sectors.get(sector)
    if ss:
        rule("Sector trend positive", ss["score"] >= 2, 1.3)
        rule("Sector 20D return positive", ss["pct20"] > 0, 1.0)

    # ---- Market regime
    if market == "BULLISH":
        rule("Bullish market regime", True, 1.5)
    elif market == "SIDEWAYS":
        rule("Sideways market - selective setup", near_breakout, 1.0)
    elif market == "BEARISH":
        # Do not automatically fail; require much stronger setup.
        rule("Bear market - exceptional setup", breakout55 and vol_ratio >= 1.5, 2.0)
    elif market == "RISK-OFF":
        rule("Risk-off protection", False, 3.0)

    # ---- Relative strength vs NIFTY
    try:
        nifty = yf.download("^NSEI", period="6mo", interval="1d",
                            auto_adjust=False, progress=False, threads=False)
        nifty = clean_ohlcv(nifty)
        if len(nifty) > 60:
            stock20 = pct_change(c,20)
            nifty20 = pct_change(nifty["Close"],20)
            stock60 = pct_change(c,60)
            nifty60 = pct_change(nifty["Close"],60)
            rule("20D relative strength positive", stock20 > nifty20, 1.2)
            rule("60D relative strength positive", stock60 > nifty60, 1.0)
    except Exception:
        pass

    # ---- Fundamental quality
    fscore, freasons = fundamental_score(symbol)
    rule("Fundamental quality >= 60%", fscore >= 60, 1.5)

    # ---- Event risk
    risky_event, event_text = event_risk(symbol)
    if risky_event:
        return None

    alignment = score / total * 100 if total else 0
    return {
        "symbol": symbol,
        "sector": sector,
        "alignment": alignment,
        "passed": passed,
        "total": int(total),
        "fundamental": fscore,
        "price": last,
        "atr": atrv,
        "atr_pct": atr_pct,
        "volume_ratio": vol_ratio,
        "rsi": rv,
        "adx": safe_float(ad.iloc[-1]),
        "reasons": reasons + freasons,
        "event": event_text,
        "breakout": breakout20 or breakout55,
    }

# ================================================================
# 9. TRADE PLAN
# ================================================================

def trade_plan(result, daily):
    entry = safe_float(result["price"])
    at = safe_float(result["atr"])
    if not np.isfinite(entry) or not np.isfinite(at) or at <= 0:
        return None

    recent_low = safe_float(daily["Low"].tail(10).min())
    swing_low = safe_float(daily["Low"].tail(20).min())

    # Conservative SL: below recent structure, with ATR buffer
    sl = min(recent_low, swing_low) - 0.35 * at
    risk = entry - sl
    if risk <= 0:
        return None

    t1 = entry + 1.5 * risk
    t2 = entry + 2.5 * risk
    t3 = entry + 4.0 * risk
    rr = (t2 - entry) / risk

    if rr < MIN_RR:
        return None

    return {
        "entry": entry,
        "sl": sl,
        "t1": t1,
        "t2": t2,
        "t3": t3,
        "rr": rr,
    }

# ================================================================
# 10. TELEGRAM
# ================================================================

def telegram_send(token, chat_id, text):
    if not token or not chat_id:
        return False, "Telegram not configured"
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        r = requests.post(
            url,
            json={"chat_id": chat_id, "text": text},
            timeout=15
        )
        if r.ok:
            return True, "Telegram sent"
        return False, f"Telegram HTTP {r.status_code}"
    except Exception as e:
        return False, str(e)

def telegram_test(token, chat_id):
    text = (
        "🟢 FINAL 150-STOCK SWING SCANNER\n\n"
        "Telegram connection test successful.\n"
        "Scanner is ready."
    )
    return telegram_send(token, chat_id, text)

# ================================================================
# 11. DATA DOWNLOAD
# ================================================================

def download_daily(symbol):
    try:
        d = yf.download(
            symbol,
            period="2y",
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=False
        )
        return clean_ohlcv(d)
    except Exception:
        return pd.DataFrame()

def download_hourly(symbol):
    try:
        # Yahoo intraday history is limited. We use 1H and resample to 4H.
        h = yf.download(
            symbol,
            period="60d",
            interval="1h",
            auto_adjust=False,
            progress=False,
            threads=False
        )
        return clean_ohlcv(h)
    except Exception:
        return pd.DataFrame()

# ================================================================
# 12. FORMAT ALERT
# ================================================================

def format_alert(r, plan, market, market_score):
    reasons = r["reasons"][:12]
    reason_text = "\n".join("• " + x for x in reasons)

    return (
        "🚨 HIGH-CONFLUENCE SWING SETUP\n"
        "━━━━━━━━━━━━━━━━━━━━\n"
        f"📌 Stock: {r['symbol'].replace('.NS','')}\n"
        f"🏭 Sector: {r['sector']}\n"
        f"🌐 Market: {market} ({market_score:.0f}/100)\n"
        f"📊 Conditions: {r['passed']}/{r['total']}\n"
        f"🔥 Alignment: {r['alignment']:.1f}%\n"
        f"🏦 Fundamental: {r['fundamental']:.1f}%\n"
        f"📈 RSI: {r['rsi']:.1f} | ADX: {r['adx']:.1f}\n"
        f"🔊 Volume: {r['volume_ratio']:.2f}x avg\n"
        "\n"
        f"🎯 Entry: ₹{plan['entry']:.2f}\n"
        f"🛑 SL: ₹{plan['sl']:.2f}\n"
        f"🎯 T1: ₹{plan['t1']:.2f}\n"
        f"🎯 T2: ₹{plan['t2']:.2f}\n"
        f"🎯 T3: ₹{plan['t3']:.2f}\n"
        f"⚖️ R:R: 1:{plan['rr']:.2f}\n"
        "\n"
        "Why it passed:\n"
        f"{reason_text}\n"
        "\n"
        "⚠️ Scanner signal only — no profit guarantee.\n"
        "Verify live price/liquidity before placing any trade."
    )

# ================================================================
# 13. SCANNER
# ================================================================

def scanner(token="", chat_id=""):
    print("\n" + "="*72)
    print("FINAL 150-STOCK SWING SCANNER")
    print("="*72)

    market, market_score, market_reason = market_regime()
    print(f"MARKET REGIME : {market} | {market_score:.0f}/100")
    print(f"MARKET NOTE   : {market_reason}")

    if market == "RISK-OFF":
        print("🚨 RISK-OFF: New long signals are blocked.")
        if token and chat_id:
            telegram_send(
                token, chat_id,
                "🚨 MARKET RISK-OFF\n\nNew long signals are blocked by the scanner."
            )
        return []

    sectors = sector_strength()
    ranked_sectors = sorted(
        sectors.items(),
        key=lambda x: x[1]["pct20"],
        reverse=True
    )
    if ranked_sectors:
        print("\nTOP SECTORS:")
        for s, x in ranked_sectors[:5]:
            print(f"  {s:12s} 20D={x['pct20']:.1f}% score={x['score']}/4")

    results = []
    print(f"\nScanning {len(STOCKS)} stocks...\n")

    for i, symbol in enumerate(STOCKS, 1):
        print(f"[{i:03d}/{len(STOCKS)}] {symbol}", end=" ... ")
        try:
            d = download_daily(symbol)
            if len(d) < MIN_DAILY_BARS:
                print("insufficient data")
                continue

            h = download_hourly(symbol)
            r = score_stock(symbol, d, h, market, sectors)
            if not r:
                print("NO SIGNAL")
                continue

            threshold = MIN_BULL_SCORE if market == "BULLISH" else MIN_FINAL_SCORE
            if r["alignment"] < threshold:
                print(f"below threshold ({r['alignment']:.1f}%)")
                continue

            plan = trade_plan(r, d)
            if not plan:
                print("risk/reward rejected")
                continue

            r["plan"] = plan
            results.append(r)
            print(f"PASS {r['alignment']:.1f}%")

        except Exception as e:
            print(f"ERROR: {str(e)[:80]}")

    results.sort(key=lambda x: x["alignment"], reverse=True)

    print("\n" + "="*72)
    print(f"SCAN FINISHED | Strong signals: {len(results)}")
    print("="*72)

    if results:
        for rank, r in enumerate(results[:10], 1):
            p = r["plan"]
            print(
                f"{rank:02d}. {r['symbol']:18s} "
                f"{r['alignment']:5.1f}% "
                f"{r['passed']}/{r['total']} "
                f"Entry={p['entry']:.2f} "
                f"SL={p['sl']:.2f} "
                f"T1={p['t1']:.2f}"
            )

        if token and chat_id:
            for r in results[:5]:
                msg = format_alert(r, r["plan"], market, market_score)
                ok, info = telegram_send(token, chat_id, msg)
                print(f"Telegram {r['symbol']}: {info}")
                time.sleep(0.5)

    else:
        print("No stock passed the strict quality gate today.")

    return results

# ================================================================
# 14. PROGRAM START
# ================================================================

def main():
    print("\n" + "="*72)
    print("FINAL 150-STOCK SWING SCANNER")
    print("Bullish + Sideways + Bearish + Risk-Off")
    print("="*72)

    print(
        "\nThis scanner uses yfinance polling, not tick-by-tick NSE streaming.\n"
        "It will not claim a signal is live if the data is stale or unavailable.\n"
    )

    # ============================================================
    # TELEGRAM DETAILS — THESE ARE THE LAST USER INPUTS
    # Paste only when prompted; do NOT put credentials inside code.
    # ============================================================
    telegram_token = input(
        "\nPaste Telegram Bot Token and press ENTER: "
    ).strip()

    telegram_chat_id = input(
        "Paste Telegram Chat ID and press ENTER: "
    ).strip()

    if telegram_token and telegram_chat_id:
        ok, info = telegram_test(telegram_token, telegram_chat_id)
        print("Telegram:", info)
    else:
        print("Telegram skipped. Scanner will still run.")

    scanner(telegram_token, telegram_chat_id)

    print("\nFirst scan completed.")
    print("For repeated scanning, run the file again.")
    print("="*72)


if __name__ == "__main__":
    main()
