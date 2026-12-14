import os
import io
import re
import threading
from flask import Flask
import telebot
import yfinance as yf
import pandas as pd
import mplfinance as mpf
from PIL import Image, ImageDraw
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

bot = telebot.TeleBot(TELEGRAM_TOKEN)
client = genai.Client(api_key=GEMINI_API_KEY)

app = Flask(__name__)

@app.route('/')
def home():
    return "Leo Sir's Precision Price-Anchored Forex AI Bot is Running!"

def run_web():
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)

class ChartAnalysis(BaseModel):
    next_movement: str = Field(description="Must be either 'UP (Buy)' or 'DOWN (Sell)'")
    entry_price: float = Field(description="Exact current or structural pullback entry price")
    stop_loss: float = Field(description="Exact Stop Loss price placed safely beyond the structural Swing Low (for Buy) or Swing High (for Sell)")
    take_profit: float = Field(description="Exact Take Profit price targeting the next real liquidity/S&R level (minimum 1:1.5 Risk-Reward)")
    key_zone_price: float = Field(description="Exact price of the most critical Support, Resistance, Supply/Demand, or Order Block controlling this setup")
    swing_prices: list[float] = Field(description="MANDATORY list of EXACTLY 4 future price levels (floats) starting AFTER the current price, representing a realistic 4-leg market structure anchored to real chart levels. Never use random numbers.")
    reason_bangla: str = Field(description="Sharp 1 to 2 sentence explanation in Bengali summarizing the exact SMC/ICT, Candlestick, and Indicator confluence.")

def parse_market_input(text: str):
    clean = text.upper().strip()
    
    tf_label = "M30"
    yf_interval = "30m"
    yf_period = "5d"

    if re.search(r'\b(M15|15M|15)\b', clean):
        tf_label, yf_interval, yf_period = "M15", "15m", "5d"
    elif re.search(r'\b(H1|1H|60M|60)\b', clean):
        tf_label, yf_interval, yf_period = "H1", "1h", "1mo"
    elif re.search(r'\b(H4|4H)\b', clean):
        tf_label, yf_interval, yf_period = "H4", "1h", "1mo"
    elif re.search(r'\b(D1|1D|DAILY)\b', clean):
        tf_label, yf_interval, yf_period = "D1", "1d", "6mo"
    elif re.search(r'\b(M5|5M|5)\b', clean):
        tf_label, yf_interval, yf_period = "M5", "5m", "2d"

    pair_part = re.sub(r'\b(M5|5M|M15|15M|M30|30M|H1|1H|H4|4H|D1|1D|DAILY|CHART|PLEASE)\b', '', clean).strip()
    pair_clean = re.sub(r'[^A-Z0-9]', '', pair_part)

    if len(pair_clean) < 3:
        return None, None, None, None

    crypto_bases = ["BTC", "ETH", "SOL", "XRP", "BNB", "ADA", "DOGE", "LTC", "DOT", "AVAX", "MATIC", "LINK"]
    if pair_clean in ["GOLD", "XAUUSD", "XAU"]:
        yf_ticker = "GC=F"
        display_name = "XAU/USD (Gold)"
    elif pair_clean in ["SILVER", "XAGUSD", "XAG"]:
        yf_ticker = "SI=F"
        display_name = "XAG/USD (Silver)"
    elif pair_clean in ["US30", "DJ30"]:
        yf_ticker = "^DJI"
        display_name = "US30"
    elif pair_clean in ["NAS100", "USTEC", "NASDAQ"]:
        yf_ticker = "^IXIC"
        display_name = "NAS100"
    elif any(pair_clean.startswith(c) for c in crypto_bases):
        base = next(c for c in crypto_bases if pair_clean.startswith(c))
        quote = pair_clean[len(base):] or "USD"
        if quote == "USDT":
            quote = "USD"
        yf_ticker = f"{base}-{quote}"
        display_name = f"{base}/{quote}"
    elif len(pair_clean) == 6:
        yf_ticker = f"{pair_clean}=X"
        display_name = f"{pair_clean[:3]}/{pair_clean[3:]}"
    else:
        yf_ticker = f"{pair_clean}=X"
        display_name = pair_clean

    return yf_ticker, display_name, tf_label, (yf_interval, yf_period)

def fetch_and_render_chart(yf_ticker: str, display_name: str, tf_label: str, interval: str, period: str):
    df = yf.download(yf_ticker, period=period, interval=interval, progress=False)
    if df is None or df.empty or len(df) < 30:
        return None, None, None

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[['Open', 'High', 'Low', 'Close']].dropna()
    
    df['EMA20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA50'] = df['Close'].ewm(span=50, adjust=False).mean()
    
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))

    recent = df.tail(65).copy()
    
    last = recent.iloc[-1]
    prev = recent.iloc[-2]
    
    swing_high_65 = float(recent['High'].max())
    swing_low_65 = float(recent['Low'].min())
    local_high_20 = float(recent['High'].tail(20).max())
    local_low_20 = float(recent['Low'].tail(20).min())
    current_close = float(last['Close'])

    last_12_ohlc = recent[['Open', 'High', 'Low', 'Close']].tail(12).round(5).to_string()
    tech_summary = (
        f"Asset: {display_name} | Timeframe: {tf_label}\n"
        f"Current Live Close Price: {current_close:.5f} | Previous Close: {float(prev['Close']):.5f}\n"
        f"EMA20: {float(last['EMA20']):.5f} | EMA50: {float(last['EMA50']):.5f}\n"
        f"RSI(14): {float(last['RSI']):.2f} ({'Overbought' if last['RSI']>70 else 'Oversold' if last['RSI']<30 else 'Neutral'})\n"
        f"Major 65-Candle Swing High (Resistance): {swing_high_65:.5f} | Major Swing Low (Support): {swing_low_65:.5f}\n"
        f"Recent 20-Candle Local High: {local_high_20:.5f} | Recent Local Low: {local_low_20:.5f}\n"
        f"Last 12 Candles Exact OHLC:\n{last_12_ohlc}"
    )

    time_diff = recent.index[-1] - recent.index[-2]
    future_dates = [recent.index[-1] + time_diff * (i + 1) for i in range(22)]
    future_df = pd.DataFrame(index=future_dates, columns=recent.columns, dtype=float)
    plot_df = pd.concat([recent, future_df])

    mc = mpf.make_marketcolors(up='#00d084', down='#ff4d4d', edge='inherit', wick='inherit')
    style = mpf.make_mpf_style(
        base_mpf_style='nightclouds',
        marketcolors=mc,
        facecolor='#0b1320',
        figcolor='#0b1320',
        gridcolor='#1c283d',
        gridstyle='--'
    )

    apds = [
        mpf.make_addplot(plot_df['EMA20'], color='#38bdf8', width=1.1),
        mpf.make_addplot(plot_df['EMA50'], color='#f59e0b', width=1.1),
    ]

    buf = io.BytesIO()
    fig, axes = mpf.plot(
        plot_df,
        type='candle',
        style=style,
        addplot=apds,
        title=f"\n{display_name} - {tf_label} Live Structure",
        ylabel='Price',
        figsize=(11, 6),
        returnfig=True
    )
    
    ax = axes[0]
    ylim = ax.get_ylim()
    xlim = ax.get_xlim()
    
    fig.savefig(buf, dpi=140, bbox_inches='tight', facecolor='#0b1320')
    buf.seek(0)
    
    axis_meta = {
        "ymin": ylim[0],
        "ymax": ylim[1],
        "xmin": xlim[0],
        "xmax": xlim[1],
        "current_price": current_close,
        "last_candle_idx": len(recent) - 1
    }
    return buf.read(), tech_summary, axis_meta

def draw_exact_price_structure(image_bytes: bytes, analysis: ChartAnalysis, meta: dict) -> io.BytesIO:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    width, height = img.size
    draw = ImageDraw.Draw(img, "RGBA")

    ymin, ymax = meta["ymin"], meta["ymax"]
    xmin, xmax = meta["xmin"], meta["xmax"]
    
    all_prices = [meta["current_price"], analysis.stop_loss, analysis.take_profit, analysis.key_zone_price] + analysis.swing_prices
    p_min = min(ymin, min(all_prices))
    p_max = max(ymax, max(all_prices))
    p_span = (p_max - p_min) if (p_max - p_min) > 0 else 1.0

    plot_top = height * 0.11
    plot_bottom = height * 0.89
    plot_left = width * 0.08
    plot_right = width * 0.96

    def price_to_y(price: float) -> int:
        ratio = (price - p_min) / p_span
        return int(plot_bottom - ratio * (plot_bottom - plot_top))

    def idx_to_x(idx: float) -> int:
        ratio = (idx - xmin) / (xmax - xmin)
        return int(plot_left + ratio * (plot_right - plot_left))

    is_up = "UP" in analysis.next_movement.upper()
    line_color = (0, 220, 255, 255) if is_up else (255, 70, 70, 255)
    zone_color = (0, 220, 255, 45) if is_up else (255, 70, 70, 45)

    last_idx = meta["last_candle_idx"]
    start_x = idx_to_x(last_idx)
    end_x = idx_to_x(last_idx + 20)

    kz_y = price_to_y(analysis.key_zone_price)
    zone_h = max(7, int(height * 0.013))
    draw.rectangle(
        [(idx_to_x(last_idx - 15), kz_y - zone_h), (end_x, kz_y + zone_h)],
        fill=zone_color,
        outline=line_color,
        width=1
    )

    tp_y = price_to_y(analysis.take_profit)
    sl_y = price_to_y(analysis.stop_loss)
    draw.line([(start_x, tp_y), (end_x, tp_y)], fill=(0, 230, 118, 230), width=2)
    draw.line([(start_x, sl_y), (end_x, sl_y)], fill=(255, 82, 82, 230), width=2)

    future_indices = [last_idx, last_idx + 4.5, last_idx + 9.0, last_idx + 14.0, last_idx + 19.5]
    prices_sequence = [meta["current_price"]] + analysis.swing_prices[:4]
    pixel_points = [(idx_to_x(i), price_to_y(p)) for i, p in zip(future_indices, prices_sequence)]

    line_width = max(3, int(width * 0.004))
    draw.line(pixel_points, fill=line_color, width=line_width)

    r = line_width + 1
    for pt in pixel_points[:-1]:
        draw.ellipse((pt[0] - r, pt[1] - r, pt[0] + r, pt[1] + r), fill=line_color)

    fx, fy = pixel_points[-1]
    draw.ellipse((fx - r - 3, fy - r - 3, fx + r + 3, fy + r + 3), fill=(255, 240, 0, 255), outline=line_color, width=2)

    img = img.convert("RGB")
    output = io.BytesIO()
    img.save(output, format="JPEG", quality=95)
    output.seek(0)
    return output

@bot.message_handler(commands=['start', 'help'])
@bot.message_handler(func=lambda m: m.text and m.text.lower().strip() in ['hi', 'hey', 'hello', 'hlw', 'hii', 'assalamualaikum'])
def ask_market_name(message):
    bot.reply_to(
        message,
        "Hello Leo sir! 👋\n\n**Market name please** (যেমন: `ETH/USD M30` বা `EUR/USD M30` লিখে পাঠান)।",
        parse_mode="Markdown"
    )

@bot.message_handler(func=lambda m: True, content_types=['text'])
def handle_market_query(message):
    yf_ticker, display_name, tf_label, tf_params = parse_market_input(message.text)
    
    if not yf_ticker:
        bot.reply_to(
            message,
            "Leo sir, মার্কেটের নামটি সঠিক ফরম্যাটে দিন। যেমন:\n`ETH/USD M30`\n`EUR/USD M30`\n`XAU/USD M30`",
            parse_mode="Markdown"
        )
        return

    wait_msg = bot.reply_to(
        message,
        f"⏳ Leo sir, **{display_name} ({tf_label})**-এর আসল প্রাইস লেভেল, ইএমএ, আরএসআই এবং SMC/ICT স্ট্রাকচার ক্যালকুলেট করা হচ্ছে...",
        parse_mode="Markdown"
    )

    try:
        chart_bytes, tech_summary, axis_meta = fetch_and_render_chart(yf_ticker, display_name, tf_label, tf_params[0], tf_params[1])
        
        if chart_bytes is None:
            bot.edit_message_text(
                f"❌ দুঃখিত Leo sir, `{display_name}` মার্কেটের লাইভ ডেটা এই মুহূর্তে পাওয়া যায়নি। অন্য পেয়ার (যেমন `EUR/USD M30` বা `BTC/USD M30`) দিয়ে চেষ্টা করুন।",
                message.chat.id,
                wait_msg.message_id,
                parse_mode="Markdown"
            )
            return

        prompt = f"""
        You are an elite institutional Forex & Crypto technical analyst. Analyze BOTH the attached live candlestick chart image AND the exact numerical market data below using ALL advanced trading concepts:
        {tech_summary}

        Apply ALL of these concepts objectively without any directional bias:
        1. Candle OHLC & Single/Multiple Patterns: Doji, Hammer, Shooting Star, Marubozu, Engulfing, Morning/Evening Star, Tweezer, Inside Bar.
        2. Trend, Channels & Multi-Timeframe Structure: Primary trend, HH/HL vs LH/LL, Trendlines.
        3. Supply/Demand, Support/Resistance, Breakout vs Fakeout, & Chart/Continuation Patterns.
        4. Indicators: EMA20 & EMA50 dynamic trend, RSI(14) Overbought (>70) / Oversold (<30) divergence/exhaustion.
        5. Smart Money Concepts (SMC) & ICT: Order Blocks (OB), Fair Value Gaps (FVG), Liquidity Sweeps, Break of Structure (BOS), Change of Character (CHoCH).

        CRITICAL INSTRUCTIONS FOR EXACT PRICE ANCHORING:
        - Decide whether the highest-probability next movement is 'UP (Buy)' or 'DOWN (Sell)'.
        - Provide exact numerical floats for 'entry_price', 'stop_loss', 'take_profit', and 'key_zone_price' strictly matching the numerical scale of the Current Live Close Price above!
        - Provide 'swing_prices': a list of EXACTLY 4 realistic future price floats showing how price will actually travel from the Current Live Close Price to the Take Profit:
          * Example for DOWN (Sell): [1st drop toward local support/FVG, 2nd upward pullback retesting EMA20/Order Block/broken support, 3rd strong bearish breakdown impulse, 4th final arrival at Take Profit].
          * Example for UP (Buy): [1st dip/liquidity sweep into support/Order Block, 2nd bullish breakout impulse above local high, 3rd pullback retest of broken resistance/FVG, 4th final arrival at Take Profit].
        - Every single price in 'swing_prices' MUST be logically anchored to the real S&R, EMA, and Swing numbers provided above—never random!
        - Provide a sharp 1 to 2 sentence reason in Bengali (বাংলা) summarizing the strongest technical confluence.
        """

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=chart_bytes, mime_type='image/png'),
                prompt
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ChartAnalysis,
                temperature=0.15
            )
        )

        result = ChartAnalysis.model_validate_json(response.text)
        final_image = draw_exact_price_structure(chart_bytes, result, axis_meta)

        dec = 2 if axis_meta["current_price"] > 50 else 5

        caption_text = (
            f"📊 **Market Name :** {display_name} ({tf_label})\n"
            f"🚀 **Next Movement :** {result.next_movement}\n"
            f"🎯 **Entry :** `{result.entry_price:.{dec}f}`\n"
            f"🛑 **Stop Loss (SL) :** `{result.stop_loss:.{dec}f}`\n"
            f"✅ **Take Profit (TP) :** `{result.take_profit:.{dec}f}`\n"
            f"💡 **Reason :** {result.reason_bangla}"
        )

        bot.delete_message(message.chat.id, wait_msg.message_id)
        bot.send_photo(message.chat.id, final_image, caption=caption_text, parse_mode="Markdown")

    except Exception as e:
        bot.edit_message_text(
            f"❌ দুঃখিত Leo sir, অ্যানালাইসিস করতে সমস্যা হয়েছে।\nError: {str(e)}",
            message.chat.id,
            wait_msg.message_id
        )

if __name__ == "__main__":
    threading.Thread(target=run_web).start()
    print("Bot is polling...")
    bot.infinity_polling()
