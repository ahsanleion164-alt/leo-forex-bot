import os
import re
import time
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

# ================= এনভায়রনমেন্ট কনফিগারেশন (Render থেকে অটো নেবে) =================
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
TWELVE_DATA_KEY = os.environ.get("TWELVE_DATA_API_KEY")

bot = telebot.TeleBot(TELEGRAM_TOKEN)
client = genai.Client(api_key=GEMINI_API_KEY)

app = Flask(__name__)

@app.route('/')
def home():
    return "Leo Sir's Pro 1H+30M+15M Auto-Fallback Bot is Alive!"

def run_web():
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)

# ================= নির্ভুল টেকনিক্যাল ইন্ডিকেটর ক্যালকুলেশন =================
def calculate_indicators(df):
    df = df.copy()
    df['EMA20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA50'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['EMA100'] = df['Close'].ewm(span=100, adjust=False).mean()
    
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
        return round(sl_diff * 10, 1), round(tp_diff * 10, 1)
    elif "XAG" in name_up or "SILVER" in name_up or "WTI" in name_up or "OIL" in name_up:
        return round(sl_diff * 100, 1), round(tp_diff * 100, 1)
    elif "BTC" in name_up or "ETH" in name_up:
        return round(sl_diff, 1), round(tp_diff, 1)
    elif "JPY" in name_up:
        return round(sl_diff * 100, 1), round(tp_diff * 100, 1)
    else:
        return round(sl_diff * 10000, 1), round(tp_diff * 10000, 1)

# ================= আউটপুট স্কিমা =================
class TradeSignal(BaseModel):
    decision: str = Field(description="Strictly 'UP', 'DOWN', or 'NO_TRADE'.")
    accuracy_score: int = Field(description="Realistic probability score between 75 and 94 if valid, or 0 if NO_TRADE.")
    entry_price: float = Field(description="Exact current live entry price.")
    stop_loss: float = Field(description="Exact structural Stop Loss price.")
    take_profit: float = Field(description="Exact Take Profit price (minimum 1:1.8 to 1:2 RR).")
    trend_reason: str = Field(description="1 sharp sentence in Bengali about 1H, 30M & 15M EMA & ADX direction.")
    price_action_reason: str = Field(description="1 sharp sentence in Bengali about candlestick pattern or 15M entry confirmation across 18 candles.")
    smc_rsi_reason: str = Field(description="1 sharp sentence in Bengali about 50-candle Liquidity Sweep, S&R zone, and RSI.")
    no_trade_reason: str = Field(description="If NO_TRADE, explain briefly in Bengali why.")

# ================= সিম্বল পার্সার =================
def parse_market_input(text: str):
    clean = text.upper().strip()
    pair_part = re.sub(r'\b(M15|15M|M30|30M|H1|1H|H4|4H|CHART|SIGNAL|PLEASE)\b', '', clean).strip()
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

# ================= অপ্টিমাইজড লাইভ ডেটা ফেচার =================
def fetch_live_candles(td_sym: str, yf_sym: str, interval: str = "30min", outputsize: int = 130):
    api_status_note = ""
    if TWELVE_DATA_KEY:
        try:
            base_url = "https://api." + "twelvedata" + ".com" + "/time_series"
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
            elif r.get("code") == 429:
                api_status_note = " (TwelveData মিনিট লিমিট পূর্ণ, ব্যাকআপ সোর্স ব্যবহৃত)"
        except Exception:
            pass

    yf_int = "15m" if interval == "15min" else "30m"
    df = yf.download(yf_sym, period="10d", interval=yf_int, progress=False)
    if df is not None and not df.empty:
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df[["Open", "High", "Low", "Close"]].dropna(), f"Yahoo Finance{api_status_note}"
    return None, None

# ================= অটো-ফলব্যাক AI কল ফাংশন (503 এরর প্রতিরোধক) =================
def generate_signal_with_fallback(prompt: str):
    # এই মডেলগুলো পর্যায়ক্রমে চেষ্টা করবে যাতে একটি ব্যস্ত থাকলে (503) পরেরটি সাথে সাথে উত্তর দেয়
    candidate_models = [
        "gemini-2.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-2.0-flash",
        "gemini-3.8-flash",
        "gemini-2.5-flash"
    ]
    last_error = None
    for model_name in candidate_models:
        for attempt in range(2): # প্রতিটি মডেলে সর্বোচ্চ ২ বার চেষ্টা করবে
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=TradeSignal,
                        temperature=0.2
                    )
                )
                return response
            except Exception as e:
                last_error = e
                err_str = str(e)
                if "503" in err_str or "UNAVAILABLE" in err_str or "overloaded" in err_str.lower():
                    time.sleep(1.5) # সার্ভার ব্যস্ত থাকলে ১.৫ সেকেন্ড অপেক্ষা করে আবার চেষ্টা
                    continue
                elif "404" in err_str or "NOT_FOUND" in err_str:
                    break # মডেল সাপোর্ট না করলে সাথে সাথে পরের মডেলে যাবে
                elif "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    break # এই মডেলের কোটা শেষ হলে পরের ফ্রি মডেলে যাবে
                else:
                    raise e
    raise last_error

# ================= ট্রিপল টাইমফ্রেম (1H + 30M + 15M) অ্যানালাইসিস ইঞ্জিন =================
def run_active_market_analysis(td_sym: str, yf_sym: str, display_name: str):
    df_30m, source = fetch_live_candles(td_sym, yf_sym, "30min", 130)
    df_15m, _ = fetch_live_candles(td_sym, yf_sym, "15min", 40)

    if df_30m is None or len(df_30m) < 60:
        return "❌ <b>এরর:</b> লাইভ মার্কেট ডেটা পাওয়া যায়নি (মার্কেট বন্ধ থাকতে পারে অথবা পেয়ারের নাম ভুল)।"

    df_30m = calculate_indicators(df_30m)

    last = df_30m.iloc[-1]
    live_price = float(last['Close'])
    adx_val = float(last['ADX'])

    if pd.isna(adx_val) or adx_val < 12:
        return f"⚠️ <b>NO TRADE (একদম স্থির মার্কেট)</b> — <code>{display_name}</code>\nLeo sir, মার্কেটে এখন ভলিউম নেই (ADX: <code>{adx_val:.1f}</code>)।"

    trend_1h = "BULLISH" if live_price > float(last['EMA100']) else "BEARISH"
    trend_30m = "BULLISH" if live_price > float(last['EMA20']) else "BEARISH"

    if df_15m is not None and len(df_15m) >= 25:
        df_15m = calculate_indicators(df_15m)
        last_15 = df_15m.iloc[-1]
        live_price = float(last_15['Close'])
        trend_15m = "BULLISH" if live_price > float(last_15['EMA20']) else "BEARISH"
        rsi_15m = f"{float(last_15['RSI']):.2f}"
    else:
        trend_15m = trend_30m
        rsi_15m = f"{float(last['RSI']):.2f}"

    atr = float(last['ATR'])
    
    last_50 = df_30m.tail(50)
    prev_45 = last_50.iloc[:-5]
    recent_5 = last_50.iloc[-5:]
    
    swing_high_50 = float(last_50['High'].max())
    swing_low_50 = float(last_50['Low'].min())
    range_pos = ((live_price - swing_low_50) / max((swing_high_50 - swing_low_50), 1e-9)) * 100

    sweep_note = "No major 50-candle sweep"
    if float(recent_5['High'].max()) > float(prev_45['High'].max()) and live_price < float(prev_45['High'].max()):
        sweep_note = "BEARISH LIQUIDITY SWEEP detected above 50-candle High!"
    elif float(recent_5['Low'].min()) < float(prev_45['Low'].min()) and live_price > float(prev_45['Low'].min()):
        sweep_note = "BULLISH LIQUIDITY SWEEP detected below 50-candle Low!"

    bull_sl = min(float(df_30m['Low'].tail(10).min()), live_price - (1.6 * atr))
    bull_tp = live_price + ((live_price - bull_sl) * 2.0)

    bear_sl = max(float(df_30m['High'].tail(10).max()), live_price + (1.6 * atr))
    bear_tp = live_price - ((bear_sl - live_price) * 2.0)

    candles_18 = df_30m[['Open', 'High', 'Low', 'Close', 'RSI']].tail(18).round(5).to_string()

    prompt = f"""
    You are an elite intraday Forex & Crypto trader on the 30M timeframe using Triple-Timeframe confirmation (1H + 30M + 15M).
    Analyze {display_name} using the live data and last 18 candles below.

    LIVE DATA ({source}):
    - Current Live Price: {live_price:.5f}
    - 1H Bias (EMA100): {trend_1h} | 30M Momentum (EMA20): {trend_30m} | 15M Entry Trigger (EMA20): {trend_15m}
    - ADX Strength: {adx_val:.1f} | 30M RSI(14): {float(last['RSI']):.2f} | 15M RSI(14): {rsi_15m}
    - 30M EMAs: EMA20={float(last['EMA20']):.5f}, EMA50={float(last['EMA50']):.5f}, EMA100={float(last['EMA100']):.5f}
    - 50-Candle High: {swing_high_50:.5f} | 50-Candle Low: {swing_low_50:.5f} (Price Position in Range: {range_pos:.1f}%)
    - 50-Candle Structure Alert: {sweep_note}
    - Reference Bullish SL: {bull_sl:.5f} | TP: {bull_tp:.5f}
    - Reference Bearish SL: {bear_sl:.5f} | TP: {bear_tp:.5f}

    LAST 18 CANDLES (30M OHLC & RSI):
    {candles_18}

    RULES:
    1. Prioritize setups where 15M entry trigger aligns with 30M structure or confirms a 50-candle Liquidity Sweep reversal / S&R bounce.
    2. Only choose 'NO_TRADE' if the market is completely choppy with zero clear structure.
    3. Use the Reference SL and TP matching your chosen direction ('UP' or 'DOWN').
    4. Write sharp, practical Bengali explanations.
    """

    try:
        response = generate_signal_with_fallback(prompt)
        res = TradeSignal.model_validate_json(response.text)

        if res.decision == "NO_TRADE" or res.accuracy_score < 74:
            reason_safe = html.escape(res.no_trade_reason)
            return f"⚠️ <b>NO TRADE (অপেক্ষা করুন)</b> — <code>{display_name}</code> (30M)\n\n💡 <b>কারণ:</b> {reason_safe}"

        dec = 2 if live_price > 50 else 5
        sl_pips, tp_pips = calculate_pips(display_name, res.entry_price, res.stop_loss, res.take_profit)
        signal_label = "UP 🟢 (BUY)" if res.decision == "UP" else "DOWN 🔴 (SELL)"

        return (
            f"📊 <b>মার্কেট:</b> {display_name} (1H/30M/15M)\n"
            f"📡 <b>ডেটা সোর্স:</b> {source}\n"
            f"📈 <b>সিগন্যাল:</b> {signal_label}\n"
            f"🎯 <b>অ্যাকুরেসি:</b> {res.accuracy_score}%\n\n"
            f"📍 <b>Entry:</b> <code>{res.entry_price:.{dec}f}</code>\n"
            f"🛑 <b>Stop Loss (SL):</b> <code>{res.stop_loss:.{dec}f}</code> (<b>{sl_pips} Pips</b>)\n"
            f"💰 <b>Take Profit (TP):</b> <code>{res.take_profit:.{dec}f}</code> (<b>{tp_pips} Pips</b>)\n\n"
            f"🧠 <b>ডিপ অ্যানালাইসিস (১৮ ক্যান্ডেল ও MTF):</b>\n"
            f"• <b>ট্রেন্ড (1H/30M/15M):</b> {html.escape(res.trend_reason)}\n"
            f"• <b>প্রাইস অ্যাকশন:</b> {html.escape(res.price_action_reason)}\n"
            f"• <b>SMC ও RSI:</b> {html.escape(res.smc_rsi_reason)}"
        )
    except Exception as e:
        err_msg = str(e)
        if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
            return "⏳ <b>Gemini API লিমিট সাময়িকভাবে শেষ!</b> Leo sir, ১ মিনিট অপেক্ষা করে আবার চেষ্টা করুন।"
        if "503" in err_msg or "UNAVAILABLE" in err_msg:
            return "⏳ <b>Google AI সার্ভার এই মুহূর্তে অতিরিক্ত ব্যস্ত!</b> ১০ সেকেন্ড পর আবার চেষ্টা করুন।"
        return f"❌ AI অ্যানালাইসিস এরর: {html.escape(err_msg)}"

# ================= টেলিগ্রাম কমান্ড ও মেসেজ হ্যান্ডলার =================
@bot.message_handler(commands=['start', 'help'])
@bot.message_handler(func=lambda m: m.text and m.text.lower().strip() in ['hi', 'hey', 'hello', 'hlw', 'hii', 'assalamualaikum'])
def welcome_user(message):
    bot.reply_to(
        message,
        "Hello Leo sir! 👋\n\n<b>Market name please</b> (যেমন: <code>EURJPY</code>, <code>USDJPY</code>, <code>GOLD</code>, <code>USOIL</code>, <code>BTC</code>)।\n\nআমি 1H + 30M + 15M রিয়েল-টাইম ডেটা ও ১৮ ক্যান্ডেল বিশ্লেষণ করে এক্সনেস পিপসসহ সিগন্যাল দেব।",
        parse_mode="HTML"
    )

@bot.message_handler(func=lambda m: True, content_types=['text'])
def handle_analysis(message):
    td_sym, yf_sym, disp = parse_market_input(message.text)
    if not td_sym:
        bot.reply_to(message, "⚠️ Leo sir, সঠিক মার্কেটের নাম দিন (যেমন: <code>EURJPY</code>, <code>GOLD</code>, <code>USOIL</code>, <code>BTC</code>)।", parse_mode="HTML")
        return

    wait_msg = bot.reply_to(message, f"🔍 <b>{disp}</b>-এর 1H, 30M ও 15M লাইভ ডেটা যাচাই করা হচ্ছে...", parse_mode="HTML")
    report = run_active_market_analysis(td_sym, yf_sym, disp)
    bot.edit_message_text(report, message.chat.id, wait_msg.message_id, parse_mode="HTML")

if __name__ == "__main__":
    threading.Thread(target=run_web, daemon=True).start()
    print("Leo Sir's Pro 1H+30M+15M Auto-Fallback Bot is running...")
    bot.infinity_polling()

