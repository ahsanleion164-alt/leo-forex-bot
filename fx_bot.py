import os
import re
import threading
from datetime import datetime
import pytz
from flask import Flask
import telebot
import yfinance as yf
import pandas as pd
import pandas_ta as ta
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# ================= এনভায়রনমেন্ট কনফিগারেশন =================
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

bot = telebot.TeleBot(TELEGRAM_TOKEN)
client = genai.Client(api_key=GEMINI_API_KEY)

app = Flask(__name__)

@app.route('/')
def home():
    return "Leo Sir's 10/10 Multi-Timeframe Sniper Bot is Running!"

def run_web():
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)

# ================= স্ট্রাকচার্ড আউটপুট স্কিমা =================
class SniperSignal(BaseModel):
    decision: str = Field(description="Must be strictly 'UP', 'DOWN', or 'NO_TRADE'. Choose 'NO_TRADE' if setup is weak, mid-range, or risky.")
    accuracy_score: int = Field(description="Realistic confluence probability score between 84 and 95 if trade is valid, or 0 if NO_TRADE.")
    entry_price: float = Field(description="Exact current live entry price.")
    stop_loss: float = Field(description="Exact safe Stop Loss placed beyond structural swing + ATR buffer.")
    take_profit: float = Field(description="Exact Take Profit targeting minimum 1:2.2 Risk-Reward.")
    trend_reason: str = Field(description="1 sharp sentence in Bengali about 4H, 1H, 30M EMA & ADX alignment.")
    price_action_reason: str = Field(description="1 sharp sentence in Bengali about Candlestick patterns (Hammer, Shooting Star, Engulfing, Morning/Evening Star, Doji), wick rejection, or breakout-retest across 50 candles.")
    smc_rsi_reason: str = Field(description="1 sharp sentence in Bengali about Liquidity Sweep (Fakeout), Order Block / FVG, and RSI momentum.")
    no_trade_reason: str = Field(description="If decision is NO_TRADE, explain clearly in Bengali why waiting is safer right now.")

# ================= মার্কেট সিম্বল পার্সার =================
def parse_market_input(text: str):
    clean = text.upper().strip()
    pair_part = re.sub(r'\b(M5|5M|M15|15M|M30|30M|H1|1H|H4|4H|D1|1D|DAILY|CHART|SIGNAL|PLEASE)\b', '', clean).strip()
    pair_clean = re.sub(r'[^A-Z0-9]', '', pair_part)

    if len(pair_clean) < 3:
        return None, None

    crypto_bases = ["BTC", "ETH", "SOL", "XRP", "BNB", "ADA", "DOGE", "LTC", "DOT", "AVAX", "MATIC", "LINK"]
    if pair_clean in ["GOLD", "XAUUSD", "XAU"]:
        return "GC=F", "XAU/USD (Gold)"
    elif pair_clean in ["SILVER", "XAGUSD", "XAG"]:
        return "SI=F", "XAG/USD (Silver)"
    elif pair_clean in ["US30", "DJ30"]:
        return "^DJI", "US30"
    elif pair_clean in ["NAS100", "USTEC", "NASDAQ"]:
        return "^IXIC", "NAS100"
    elif any(pair_clean.startswith(c) for c in crypto_bases):
        base = next(c for c in crypto_bases if pair_clean.startswith(c))
        quote = pair_clean[len(base):] or "USD"
        if quote == "USDT":
            quote = "USD"
        return f"{base}-{quote}", f"{base}/{quote}"
    elif len(pair_clean) == 6 and pair_clean.isalpha():
        return f"{pair_clean}=X", f"{pair_clean[:3]}/{pair_clean[3:]}"
    else:
        return f"{pair_clean}=X", pair_clean

# ================= সেশন চেকার (বাংলাদেশ সময়) =================
def get_market_session():
    bd_tz = pytz.timezone('Asia/Dhaka')
    hour = datetime.now(bd_tz).hour
    if 13 <= hour < 18:
        return "London Session (ভালো ভলিউম)"
    elif 18 <= hour <= 23:
        return "London + NY Overlap (সর্বোচ্চ মুভমেন্ট)"
    elif 0 <= hour < 4:
        return "Late New York Session"
    else:
        return "Asian Session (ধীরগতির মার্কেট)"

# ================= মাল্টি-টাইমফ্রেম ও ৫০ ক্যান্ডেল ডেটা ইঞ্জিন =================
def analyze_multi_timeframe(yf_ticker: str):
    try:
        df_30m = yf.download(yf_ticker, period="15d", interval="30m", progress=False)
        df_1h = yf.download(yf_ticker, period="30d", interval="1h", progress=False)

        if df_30m is None or df_1h is None or df_30m.empty or df_1h.empty or len(df_30m) < 100:
            return None, "❌ এরর: লাইভ মার্কেট ডেটা পাওয়া যায়নি (সম্ভবত মার্কেট বন্ধ আছে অথবা পেয়ারের নামটি সঠিক নয়)।"

        if isinstance(df_30m.columns, pd.MultiIndex):
            df_30m.columns = df_30m.columns.get_level_values(0)
        if isinstance(df_1h.columns, pd.MultiIndex):
            df_1h.columns = df_1h.columns.get_level_values(0)

        df_30m = df_30m[['Open', 'High', 'Low', 'Close']].dropna()
        df_1h = df_1h[['Open', 'High', 'Low', 'Close']].dropna()

        # 1H থেকে 4H রিস্যাম্পলিং
        df_4h = df_1h.resample('4h').agg({
            'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'
        }).dropna()

        # 30M ইন্ডিকেটর ক্যালকুলেশন
        df_30m['EMA20'] = ta.ema(df_30m['Close'], length=20)
        df_30m['EMA50'] = ta.ema(df_30m['Close'], length=50)
        df_30m['EMA200'] = ta.ema(df_30m['Close'], length=200)
        df_30m['RSI'] = ta.rsi(df_30m['Close'], length=14)
        df_30m['ATR'] = ta.atr(df_30m['High'], df_30m['Low'], df_30m['Close'], length=14)
        adx_df = ta.adx(df_30m['High'], df_30m['Low'], df_30m['Close'], length=14)
        df_30m['ADX'] = adx_df['ADX_14']

        # 1H ও 4H ট্রেন্ড ইন্ডিকেটর
        df_1h['EMA50'] = ta.ema(df_1h['Close'], length=50)
        df_1h['EMA200'] = ta.ema(df_1h['Close'], length=200)
        df_4h['EMA50'] = ta.ema(df_4h['Close'], length=50)

        last = df_30m.iloc[-1]
        prev2 = df_30m.iloc[-3]

        # ফিল্টার ১: সাইডওয়েজ মার্কেট ব্লক (ADX < 20)
        adx_val = float(last['ADX'])
        if pd.isna(adx_val) or adx_val < 20:
            return None, f"⚠️ **NO TRADE (সাইডওয়েজ মার্কেট):**\nLeo sir, মার্কেটে এখন কোনো শক্তিশালী ট্রেন্ড নেই (ADX: `{adx_val:.1f}`)। এই অবস্থায় এন্ট্রি নিলে SL হিট হওয়ার ঝুঁকি বেশি, তাই অপেক্ষা করুন।"

        # ফিল্টার ২: মাল্টি-টাইমফ্রেম ট্রেন্ড অ্যালাইনমেন্ট
        trend_4h = "BULLISH" if df_4h['Close'].iloc[-1] > df_4h['EMA50'].iloc[-1] else "BEARISH"
        
        if df_1h['Close'].iloc[-1] > df_1h['EMA50'].iloc[-1] and df_1h['EMA50'].iloc[-1] > df_1h['EMA200'].iloc[-1]:
            trend_1h = "BULLISH"
        elif df_1h['Close'].iloc[-1] < df_1h['EMA50'].iloc[-1] and df_1h['EMA50'].iloc[-1] < df_1h['EMA200'].iloc[-1]:
            trend_1h = "BEARISH"
        else:
            trend_1h = "MIXED"

        trend_30m = "BULLISH" if last['Close'] > last['EMA200'] else "BEARISH"

        if trend_1h == "MIXED" or trend_4h != trend_1h:
            return None, f"⚠️ **NO TRADE (ট্রেন্ড কনফ্লিক্ট):**\nLeo sir, বড় টাইমফ্রেমে ট্রেন্ড একমুখী নয় (4H: `{trend_4h}`, 1H: `{trend_1h}`)। অন্ধভাবে সিগন্যাল না দিয়ে মার্কেট ক্লিয়ার হওয়া পর্যন্ত অপেক্ষা করা নিরাপদ।"

        # ৫০ ক্যান্ডেলের সুইং হাই/লো ও লিকুইডিটি লেভেল
        swing_high_50 = float(df_30m['High'].tail(50).max())
        swing_low_50 = float(df_30m['Low'].tail(50).min())
        atr = float(last['ATR'])
        price = float(last['Close'])

        # FVG ডিটেকশন
        fvg_info = "No immediate FVG"
        if prev2['High'] < last['Low']:
            fvg_info = f"Bullish FVG ({prev2['High']:.5f} to {last['Low']:.5f})"
        elif prev2['Low'] > last['High']:
            fvg_info = f"Bearish FVG ({last['High']:.5f} to {prev2['Low']:.5f})"

        # গাণিতিক নিরাপদ SL এবং TP (1:2.2 Risk Reward)
        if trend_4h == "BULLISH":
            safe_sl = min(float(df_30m['Low'].tail(12).min()), price - (1.8 * atr))
            risk = price - safe_sl
            safe_tp = price + (risk * 2.2)
        else:
            safe_sl = max(float(df_30m['High'].tail(12).max()), price + (1.8 * atr))
            risk = safe_sl - price
            safe_tp = price - (risk * 2.2)

        # শেষ ৫০টি ক্যান্ডেলের OHLC ও RSI টেবিল
        candles_50 = df_30m[['Open', 'High', 'Low', 'Close', 'RSI']].tail(50).round(5).to_string()

        return {
            "price": price,
            "trend_4h": trend_4h,
            "trend_1h": trend_1h,
            "trend_30m": trend_30m,
            "adx": adx_val,
            "rsi": float(last['RSI']),
            "ema20": float(last['EMA20']),
            "ema50": float(last['EMA50']),
            "ema200": float(last['EMA200']),
            "atr": atr,
            "swing_high_50": swing_high_50,
            "swing_low_50": swing_low_50,
            "fvg": fvg_info,
            "math_sl": safe_sl,
            "math_tp": safe_tp,
            "session": get_market_session(),
            "candles_50": candles_50
        }, None

    except Exception as e:
        return None, f"❌ ডেটা প্রসেসিং এরর: {str(e)}"

# ================= টেলিগ্রাম কমান্ড ও মেসেজ হ্যান্ডলার =================
@bot.message_handler(commands=['start', 'help'])
@bot.message_handler(func=lambda m: m.text and m.text.lower().strip() in ['hi', 'hey', 'hello', 'hlw', 'hii', 'assalamualaikum'])
def welcome_user(message):
    bot.reply_to(
        message,
        "Hello Leo sir! 👋\n\n**Market name please** (যেমন: `USDJPY`, `EURUSD`, `GBPUSD`, `XAUUSD`)।\n\nআমি 4H, 1H এবং 30M-এর শেষ ৫০টি ক্যান্ডেল গভীরভাবে বিশ্লেষণ করে শুধুমাত্র হাই-প্রবাবিলিটি সিগন্যাল দেব।",
        parse_mode="Markdown"
    )

@bot.message_handler(func=lambda m: True, content_types=['text'])
def handle_analysis(message):
    yf_ticker, display_name = parse_market_input(message.text)
    if not yf_ticker:
        bot.reply_to(message, "⚠️ Leo sir, সঠিক মার্কেটের নাম দিন (যেমন: `USDJPY`, `EURUSD`, `XAUUSD`)।", parse_mode="Markdown")
        return

    wait_msg = bot.reply_to(
        message,
        f"🔍 Leo sir, **{display_name}** এর 4H, 1H এবং 30M-এর শেষ ৫০টি ক্যান্ডেলের প্রাইস অ্যাকশন, লিকুইডিটি ও স্ট্রাকচার গভীরভাবে চেক করা হচ্ছে...\n*(নিখুঁত সিগন্যালের জন্য ১০-১৫ সেকেন্ড সময় লাগতে পারে)*",
        parse_mode="Markdown"
    )

    data, error_msg = analyze_multi_timeframe(yf_ticker)
    if error_msg:
        bot.edit_message_text(error_msg, message.chat.id, wait_msg.message_id, parse_mode="Markdown")
        return

    prompt = f"""
    You are an elite institutional Forex & Smart Money Concepts (SMC) quantitative risk manager.
    Analyze {display_name} on the 30M entry timeframe using the verified multi-timeframe data and the last 50 candles below.

    VERIFIED QUANTITATIVE DATA:
    - Current Live Price: {data['price']:.5f}
    - Current Session: {data['session']}
    - 4H Trend: {data['trend_4h']} | 1H Trend: {data['trend_1h']} | 30M Trend: {data['trend_30m']}
    - Trend Strength (ADX): {data['adx']:.1f}
    - 30M RSI(14): {data['rsi']:.2f}
    - 30M EMAs: EMA20={data['ema20']:.5f}, EMA50={data['ema50']:.5f}, EMA200={data['ema200']:.5f}
    - 50-Candle Swing High (Liquidity/Resistance): {data['swing_high_50']:.5f}
    - 50-Candle Swing Low (Liquidity/Support): {data['swing_low_50']:.5f}
    - Fair Value Gap (FVG): {data['fvg']}
    - Volatility (ATR): {data['atr']:.5f}
    - Pre-Calculated Safe Stop Loss (Swing + 1.8x ATR): {data['math_sl']:.5f}
    - Pre-Calculated Take Profit (1:2.2 RR): {data['math_tp']:.5f}

    LAST 50 CANDLES (30M OHLC & RSI):
    {data['candles_50']}

    STRICT INSTITUTIONAL RULES:
    1. NEVER force a trade. Check equally for Bearish ('DOWN') and Bullish ('UP') setups.
    2. REJECT ('NO_TRADE') immediately if:
       - Price is exhausted right at major resistance (RSI > 70) when trend is BULLISH, or right at major support (RSI < 30) when trend is BEARISH.
       - Price is stuck in mid-range with no clear candlestick confirmation, pullback, or liquidity sweep.
    3. Deeply analyze all 50 candles for: Order Blocks, FVG, Break of Structure (BOS), Change of Character (CHoCH), Liquidity Sweeps (Fakeouts), Break & Retest, and Candlestick patterns (Hammer, Shooting Star, Engulfing, Morning/Evening Star, Doji, Wick Rejections).
    4. Use the Pre-Calculated Safe Stop Loss ({data['math_sl']:.5f}) and Take Profit ({data['math_tp']:.5f}) unless minor structural adjustment improves safety.
    5. All explanations must be sharp, accurate, and written in natural Bengali.
    """

    try:
        response = client.models.generate_content(
            model="gemini-2.5-pro",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=SniperSignal,
                temperature=0.1
            )
        )

        res = SniperSignal.model_validate_json(response.text)

        if res.decision == "NO_TRADE" or res.accuracy_score < 84:
            bot.edit_message_text(
                f"⚠️ **NO TRADE (অপেক্ষা করুন)** — `{display_name}` (30M)\n\n"
                f"💡 **কারণ:** {res.no_trade_reason}",
                message.chat.id,
                wait_msg.message_id,
                parse_mode="Markdown"
            )
            return

        dec = 2 if data["price"] > 50 else 5
        signal_label = "UP 🟢 (BUY)" if res.decision == "UP" else "DOWN 🔴 (SELL)"

        final_msg = (
            f"📊 **মার্কেট:** {display_name} (30M)\n"
            f"📈 **সিগন্যাল:** {signal_label}\n"
            f"🎯 **অ্যাকুরেসি:** {res.accuracy_score}%\n"
            f"🕒 **সেশন:** {data['session']}\n\n"
            f"📍 **Entry:** `{res.entry_price:.{dec}f}`\n"
            f"🛑 **Stop Loss (SL):** `{res.stop_loss:.{dec}f}`\n"
            f"💰 **Take Profit (TP):** `{res.take_profit:.{dec}f}`\n\n"
            f"🧠 **ডিপ অ্যানালাইসিস (৫০ ক্যান্ডেল ও MTF):**\n"
            f"• **ট্রেন্ড:** {res.trend_reason}\n"
            f"• **প্রাইস অ্যাকশন:** {res.price_action_reason}\n"
            f"• **SMC ও RSI:** {res.smc_rsi_reason}"
        )

        bot.edit_message_text(final_msg, message.chat.id, wait_msg.message_id, parse_mode="Markdown")

    except Exception as e:
        bot.edit_message_text(
            f"❌ দুঃখিত Leo sir, অ্যানালাইসিস করতে টেকনিক্যাল এরর হয়েছে।\nError: {str(e)}",
            message.chat.id,
            wait_msg.message_id
        )

if __name__ == "__main__":
    threading.Thread(target=run_web).start()
    print("Leo Sir's 10/10 Sniper Bot is polling...")
    bot.infinity_polling()

