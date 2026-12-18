import os
import re
import html
import threading
import requests
from flask import Flask
import telebot
import yfinance as yf
import pandas as pd
import numpy as np
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# ================= এনভায়রনমেন্ট কনফিগারেশন =================
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
TWELVE_DATA_KEY = os.environ.get("TWELVE_DATA_API_KEY")

bot = telebot.TeleBot(TELEGRAM_TOKEN)
client = genai.Client(api_key=GEMINI_API_KEY)

app = Flask(__name__)

@app.route('/')
def home():
    return "Leo Sir's Active Intraday Forex & Crypto Bot with Pips is Alive!"

def run_web():
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)

# ================= টেকনিক্যাল ইন্ডিকেটর ক্যালকুলেশন =================
def calculate_indicators(df):
    df = df.copy()
    df['EMA20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA50'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['EMA200'] = df['Close'].ewm(span=200, adjust=False).mean()
    
    delta = df['Close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df['RSI'] = 100 - (100 / (1 + rs))
    
    high_low = df['High'] - df['Low']
    high_close = (df['High'] - df['Close'].shift()).abs()
    low_close = (df['Low'] - df['Close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['ATR'] = tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    
    up_move = df['High'].diff()
    down_move = -df['Low'].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    
    tr_smooth = tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    plus_di = 100 * (pd.Series(plus_dm, index=df.index).ewm(alpha=1/14, min_periods=14, adjust=False).mean() / tr_smooth)
    minus_di = 100 * (pd.Series(minus_dm, index=df.index).ewm(alpha=1/14, min_periods=14, adjust=False).mean() / tr_smooth)
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)) * 100
    df['ADX'] = dx.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    
    return df

# ================= Exness পিপস ক্যালকুলেটর =================
def calculate_pips(display_name: str, entry: float, sl: float, tp: float):
    sl_diff = abs(entry - sl)
    tp_diff = abs(tp - entry)
    name_up = display_name.upper()
    
    if "XAU" in name_up or "GOLD" in name_up:
        # Exness Gold: 0.10 = 1 Pip (1.00 = 10 Pips)
        return round(sl_diff * 10, 1), round(tp_diff * 10, 1)
    elif "XAG" in name_up or "SILVER" in name_up or "WTI" in name_up or "OIL" in name_up:
        return round(sl_diff * 100, 1), round(tp_diff * 100, 1)
    elif "BTC" in name_up or "ETH" in name_up:
        return round(sl_diff, 1), round(tp_diff, 1)
    elif "JPY" in name_up:
        return round(sl_diff * 100, 1), round(tp_diff * 100, 1)
    else:
        # Standard Forex pairs (EUR/USD, GBP/USD etc.)
        return round(sl_diff * 10000, 1), round(tp_diff * 10000, 1)

# ================= আউটপুট স্কিমা =================
class SniperSignal(BaseModel):
    decision: str = Field(description="Strictly 'UP', 'DOWN', or 'NO_TRADE'. Favor 'UP' or 'DOWN' whenever there is a reasonable intraday setup.")
    accuracy_score: int = Field(description="Realistic probability score between 74 and 94 if valid, or 0 if NO_TRADE.")
    entry_price: float = Field(description="Exact current live entry price.")
    stop_loss: float = Field(description="Exact structural Stop Loss price.")
    take_profit: float = Field(description="Exact Take Profit price (minimum 1:1.8 to 1:2 RR).")
    trend_reason: str = Field(description="1 sharp sentence in Bengali about 1H & 30M EMA & ADX direction.")
    price_action_reason: str = Field(description="1 sharp sentence in Bengali about candlestick pattern, wick rejection, or breakout-retest across 50 candles.")
    smc_rsi_reason: str = Field(description="1 sharp sentence in Bengali about Liquidity Sweep, Order Block/FVG, and RSI.")
    no_trade_reason: str = Field(description="If NO_TRADE, explain briefly in Bengali why.")

# ================= সিম্বল পার্সার =================
def parse_market_input(text: str):
    clean = text.upper().strip()
    pair_part = re.sub(r'\b(M30|30M|H1|1H|H4|4H|CHART|SIGNAL|PLEASE)\b', '', clean).strip()
    pair_clean = re.sub(r'[^A-Z0-9]', '', pair_part)

    if len(pair_clean) < 3:
        return None, None, None

    if pair_clean in ["GOLD", "XAUUSD", "XAU"]:
        return "XAU/USD", "GC=F", "XAU/USD (Gold)"
    elif pair_clean in ["SILVER", "XAGUSD", "XAG"]:
        return "XAG/USD", "SI=F", "XAG/USD (Silver)"
    elif pair_clean in ["USOIL", "WTI", "CRUDEOIL", "OIL"]:
        return "WTI/USD", "CL=F", "WTI/USD (US Oil)"
    elif pair_clean in ["BTC", "BTCUSD", "BTCUSDT"]:
        return "BTC/USD", "BTC-USD", "BTC/USD"
    elif pair_clean in ["ETH", "ETHUSD", "ETHUSDT"]:
        return "ETH/USD", "ETH-USD", "ETH/USD"
    elif len(pair_clean) == 6 and pair_clean.isalpha():
        td_sym = f"{pair_clean[:3]}/{pair_clean[3:]}"
        yf_sym = f"{pair_clean}=X"
        return td_sym, yf_sym, td_sym
    else:
        return None, None, None

# ================= লাইভ ডেটা ফেচার =================
def fetch_live_candles(td_sym: str, yf_sym: str, interval: str, outputsize: int = 230):
    if TWELVE_DATA_KEY:
        try:
            base_url = "https://twelvedata.com"
            params = {
                "symbol": td_sym,
                "interval": interval,
                "outputsize": outputsize,
                "apikey": TWELVE_DATA_KEY
            }
            r = requests.get(base_url, params=params, timeout=10).json()
            if "values" in r:
                df = pd.DataFrame(r["values"])
                df["datetime"] = pd.to_datetime(df["datetime"])
                df = df.sort_values("datetime").set_index("datetime")
                for col in ["open", "high", "low", "close"]:
                    df[col.capitalize()] = df[col].astype(float)
                return df[["Open", "High", "Low", "Close"]], "TwelveData (100% Real-Time)"
        except Exception:
            pass

    period = "15d" if interval == "30min" else "30d"
    yf_int = "30m" if interval == "30min" else "1h"
    df = yf.download(yf_sym, period=period, interval=yf_int, progress=False)
    if df is not None and not df.empty:
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df[["Open", "High", "Low", "Close"]].dropna(), "Yahoo Finance (Backup)"
    return None, None

# ================= একটিভ ইন্ট্রাডে অ্যানালাইসিস ইঞ্জিন =================
def run_active_sniper_analysis(td_sym: str, yf_sym: str, display_name: str):
    df_30m, source = fetch_live_candles(td_sym, yf_sym, "30min", 230)
    df_1h, _ = fetch_live_candles(td_sym, yf_sym, "1h", 230)

    if df_30m is None or df_1h is None or len(df_30m) < 100:
        return "❌ <b>এরর:</b> লাইভ মার্কেট ডেটা পাওয়া যায়নি (মার্কেট বন্ধ থাকতে পারে অথবা পেয়ারের নাম ভুল)।"

    df_30m = calculate_indicators(df_30m)
    df_1h = calculate_indicators(df_1h)

    last = df_30m.iloc[-1]
    live_price = float(last['Close'])
    adx_val = float(last['ADX'])

    if pd.isna(adx_val) or adx_val < 12:
        return f"⚠️ <b>NO TRADE (একদম স্থির মার্কেট)</b> — <code>{display_name}</code>\nLeo sir, মার্কেটে এখন একদমই ভলিউম নেই (ADX: <code>{adx_val:.1f}</code>)।"

    trend_1h = "BULLISH" if float(df_1h['Close'].iloc[-1]) > float(df_1h['EMA50'].iloc[-1]) else "BEARISH"
    trend_30m = "BULLISH" if live_price > float(last['EMA20']) else "BEARISH"

    atr = float(last['ATR'])
    swing_high_50 = float(df_30m['High'].tail(50).max())
    swing_low_50 = float(df_30m['Low'].tail(50).min())

    bull_sl = min(float(df_30m['Low'].tail(10).min()), live_price - (1.6 * atr))
    bull_tp = live_price + ((live_price - bull_sl) * 2.0)

    bear_sl = max(float(df_30m['High'].tail(10).max()), live_price + (1.6 * atr))
    bear_tp = live_price - ((bear_sl - live_price) * 2.0)

    candles_50 = df_30m[['Open', 'High', 'Low', 'Close', 'RSI']].tail(50).round(5).to_string()

    prompt = f"""
    You are an active, high-precision intraday Forex & Crypto trader aiming for 6-7 quality setups per day on the 30M timeframe.
    Analyze {display_name} using the live data and last 50 candles below.

    LIVE DATA ({source}):
    - Current Live Price: {live_price:.5f}
    - 1H Bias (vs 50 EMA): {trend_1h} | 30M Momentum (vs 20 EMA): {trend_30m}
    - ADX Strength: {adx_val:.1f} | 30M RSI(14): {float(last['RSI']):.2f}
    - 30M EMAs: EMA20={float(last['EMA20']):.5f}, EMA50={float(last['EMA50']):.5f}, EMA200={float(last['EMA200']):.5f}
    - 50-Candle Swing High: {swing_high_50:.5f} | Swing Low: {swing_low_50:.5f}
    - Reference Bullish SL: {bull_sl:.5f} | TP: {bull_tp:.5f}
    - Reference Bearish SL: {bear_sl:.5f} | TP: {bear_tp:.5f}

    LAST 50 CANDLES (30M OHLC & RSI):
    {candles_50}

    ACTIVE TRADING RULES:
    1. Look actively for valid intraday setups: Trend continuation, EMA20/50 pullback bounce, Support/Resistance rejection, Liquidity Sweep reversal, or Breakout-Retest.
    2. Even if 1H and 30M differ slightly, take a valid 30M reversal/pullback trade if RSI and Candlestick Price Action confirm it clearly!
    3. Only choose 'NO_TRADE' if the market is completely choppy/directionless with zero clear structure.
    4. Use the Reference SL and TP matching your chosen direction ('UP' or 'DOWN').
    5. Write sharp, practical Bengali explanations.
    """

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=SniperSignal,
                temperature=0.2
            )
        )
        res = SniperSignal.model_validate_json(response.text)

        if res.decision == "NO_TRADE" or res.accuracy_score < 74:
            reason_safe = html.escape(res.no_trade_reason)
            return f"⚠️ <b>NO TRADE (অপেক্ষা করুন)</b> — <code>{display_name}</code> (30M)\n\n💡 <b>কারণ:</b> {reason_safe}"

        dec = 2 if live_price > 50 else 5
        sl_pips, tp_pips = calculate_pips(display_name, res.entry_price, res.stop_loss, res.take_profit)
        signal_label = "UP 🟢 (BUY)" if res.decision == "UP" else "DOWN 🔴 (SELL)"

        return (
            f"📊 <b>মার্কেট:</b> {display_name} (30M)\n"
            f"📡 <b>ডেটা সোর্স:</b> {source}\n"
            f"📈 <b>সিগন্যাল:</b> {signal_label}\n"
            f"🎯 <b>অ্যাকুরেসি:</b> {res.accuracy_score}%\n\n"
            f"📍 <b>Entry:</b> <code>{res.entry_price:.{dec}f}</code>\n"
            f"🛑 <b>Stop Loss (SL):</b> <code>{res.stop_loss:.{dec}f}</code> (<b>{sl_pips} Pips</b>)\n"
            f"💰 <b>Take Profit (TP):</b> <code>{res.take_profit:.{dec}f}</code> (<b>{tp_pips} Pips</b>)\n\n"
            f"🧠 <b>ডিপ অ্যানালাইসিস (৫০ ক্যান্ডেল ও MTF):</b>\n"
            f"• <b>ট্রেন্ড:</b> {html.escape(res.trend_reason)}\n"
            f"• <b>প্রাইস অ্যাকশন:</b> {html.escape(res.price_action_reason)}\n"
            f"• <b>SMC ও RSI:</b> {html.escape(res.smc_rsi_reason)}"
        )
    except Exception as e:
        return f"❌ AI অ্যানালাইসিস এরর: {html.escape(str(e))}"

# ================= টেলিগ্রাম কমান্ড ও মেসেজ হ্যান্ডলার =================
@bot.message_handler(commands=['start', 'help'])
@bot.message_handler(func=lambda m: m.text and m.text.lower().strip() in ['hi', 'hey', 'hello', 'hlw', 'hii', 'assalamualaikum'])
def welcome_user(message):
    bot.reply_to(
        message,
        "Hello Leo sir! 👋\n\n<b>Market name please</b> (যেমন: <code>EURJPY</code>, <code>USDJPY</code>, <code>GOLD</code>, <code>USOIL</code>, <code>BTC</code>)।\n\nআমি রিয়েল-টাইম ডেটা ও ৫০টি ক্যান্ডেল বিশ্লেষণ করে এক্সনেস পিপসসহ একটিভ সিগন্যাল দেব।",
        parse_mode="HTML"
    )

@bot.message_handler(func=lambda m: True, content_types=['text'])
def handle_analysis(message):
    td_sym, yf_sym, disp = parse_market_input(message.text)
    if not td_sym:
        bot.reply_to(message, "⚠️ Leo sir, সঠিক মার্কেটের নাম দিন (যেমন: <code>EURJPY</code>, <code>GOLD</code>, <code>USOIL</code>, <code>BTC</code>)।", parse_mode="HTML")
        return

    wait_msg = bot.reply_to(message, f"🔍 <b>{disp}</b>-এর লাইভ মার্কেট ডেটা এবং ৫০টি ক্যান্ডেল গভীরভাবে যাচাই করা হচ্ছে...", parse_mode="HTML")
    report = run_active_sniper_analysis(td_sym, yf_sym, disp)
    bot.edit_message_text(report, message.chat.id, wait_msg.message_id, parse_mode="HTML")

if __name__ == "__main__":
    threading.Thread(target=run_web, daemon=True).start()
    print("Leo Sir's Active Intraday Sniper Bot with Pips is running...")
    bot.infinity_polling()

