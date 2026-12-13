import io
import os
import threading
from flask import Flask
from google import genai
from google.genai import types
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field
import telebot

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

bot = telebot.TeleBot(TELEGRAM_TOKEN)
client = genai.Client(api_key=GEMINI_API_KEY)

app = Flask(__name__)


@app.route("/")
def home():
  return "Leo Sir's M30 Forex AI Bot is Running!"


def run_web():
  port = int(os.environ.get("PORT", 8080))
  app.run(host="0.0.0.0", port=port)


class Point(BaseModel):
  x: int = Field(description="X coordinate normalized from 0 to 1000")
  y: int = Field(description="Y coordinate normalized from 0 to 1000")


class ChartAnalysis(BaseModel):
  market_name: str = Field(
      description="Exact market or pair name shown on the chart"
  )
  next_movement: str = Field(
      description="Must be either 'UP (Buy)' or 'DOWN (Sell)'"
  )
  reason_bangla: str = Field(
      description=(
          "Concise 1 to 2 sentence explanation in Bengali summarizing the exact"
          " M30 technical reason"
      )
  )
  key_level_y: int = Field(
      description=(
          "Y coordinate (0-1000) of the most critical M30 Support, Resistance,"
          " Order Block, or Liquidity level"
      )
  )
  path_points: list[Point] = Field(
      description=(
          "3 to 5 unique (x, y) coordinates (0-1000) tailored strictly to THIS"
          " specific M30 chart's price action (e.g., direct impulse, liquidity"
          " sweep then reversal, or breakout-retest-continuation). Never use a"
          " generic wave."
      )
  )


def draw_prediction_on_image(
    image_bytes: bytes, points: list[Point], key_y: int, direction: str
) -> io.BytesIO:
  img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
  width, height = img.size
  draw = ImageDraw.Draw(img, "RGBA")

  is_up = "UP" in direction.upper()
  line_color = (0, 200, 255, 255) if is_up else (255, 70, 70, 255)
  zone_color = (0, 200, 255, 45) if is_up else (255, 70, 70, 45)

  # ১. M30 চার্টের মূল সাপোর্ট/রেজিস্ট্যান্স বা অর্ডার ব্লক জোন হাইলাইট করা
  if 50 < key_y < 950:
    ky_px = int((key_y / 1000.0) * height)
    zone_h = max(8, int(height * 0.015))
    draw.rectangle(
        [
            (int(width * 0.15), ky_px - zone_h),
            (int(width * 0.88), ky_px + zone_h),
        ],
        fill=zone_color,
        outline=line_color,
        width=1,
    )

  # ২. চার্টের ধরন অনুযায়ী ইউনিক প্রাইস অ্যাকশন পাথ আঁকা
  if len(points) >= 2:
    pixel_points = [
        (int((p.x / 1000.0) * width), int((p.y / 1000.0) * height))
        for p in points
    ]

    line_width = max(3, int(width * 0.0045))
    draw.line(pixel_points, fill=line_color, width=line_width)

    r = line_width + 1
    for pt in pixel_points[:-1]:
      draw.ellipse((pt[0] - r, pt[1] - r, pt[0] + r, pt[1] + r), fill=line_color)

    x2, y2 = pixel_points[-1]
    draw.ellipse(
        (x2 - r - 3, y2 - r - 3, x2 + r + 3, y2 + r + 3),
        fill=(255, 230, 0, 255),
        outline=line_color,
        width=2,
    )

  img = img.convert("RGB")
  output = io.BytesIO()
  img.save(output, format="JPEG", quality=95)
  output.seek(0)
  return output


@bot.message_handler(commands=["start", "help"])
@bot.message_handler(func=lambda message: True, content_types=["text"])
def greet_leo_sir(message):
  reply_text = (
      "Hello Leo sir! 👋\n\n"
      "আপনার ৩০ মিনিটের (M30) ফরেক্স চার্টের স্ক্রিনশটটি আমাকে পাঠান। "
      "আমি SMC, ICT, Liquidity, Price Action ও Market Structure অ্যানালাইসিস"
      " করে চার্টের ওপর ড্রয়িং সহ পরবর্তী মুভমেন্ট জানিয়ে দেব।"
  )
  bot.reply_to(message, reply_text)


@bot.message_handler(content_types=["photo"])
def analyze_chart(message):
  processing_msg = bot.reply_to(
      message,
      "⏳ Leo sir, M30 চার্টটি ডিপ অ্যানালাইসিস করা হচ্ছে... একটু অপেক্ষা করুন।",
  )

  try:
    file_info = bot.get_file(message.photo[-1].file_id)
    downloaded_file = bot.download_file(file_info.file_path)

    prompt = """
        You are an elite institutional Forex & Crypto technical analyst specializing in 30-Minute (M30) intraday timeframe analysis. Analyze this chart image using ALL advanced trading concepts simultaneously:
        1. Smart Money Concepts (SMC) & ICT: M30 Order Blocks (OB), Fair Value Gaps (FVG), Session Liquidity Sweeps (Equal Highs/Lows), Break of Structure (BOS), Change of Character (CHoCH).
        2. Classic Price Action: Key Support & Resistance zones, Trendlines, Chart Patterns, Supply & Demand.
        3. Candlestick Psychology, M30 Swing Structure, and Momentum cues.

        Tasks:
        - Read the exact Market/Asset Name from the chart.
        - Decide whether the high-probability next major M30 movement is 'UP (Buy)' or 'DOWN (Sell)'.
        - Provide a sharp, clear 1 to 2 sentence reason in Bengali (বাংলা) explaining the exact technical trigger (e.g. M30 Order Block bounce, Liquidity sweep, Trendline breakout).
        - Identify 'key_level_y' (0-1000): the Y-coordinate of the exact horizontal Support, Resistance, or Order Block level that validates this setup.
        - Generate 3 to 5 'path_points' (0-1000) starting at the current live candle and projecting into the empty right side. CRITICAL: Do NOT draw a repetitive, generic wave. Draw the EXACT realistic price action expected for THIS specific M30 chart:
          * If price is at a strong Order Block/Support: show a sharp rejection or small dip into the zone followed by a strong impulse.
          * If price needs a breakout: show a break above/below the key level, a short retest onto the broken level, then continuation.
          * If momentum is purely impulsive: show a clean directional move without fake waves.
        """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[
            types.Part.from_bytes(data=downloaded_file, mime_type="image/jpeg"),
            prompt,
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ChartAnalysis,
            temperature=0.3,
        ),
    )

    result = ChartAnalysis.model_validate_json(response.text)
    edited_image = draw_prediction_on_image(
        downloaded_file,
        result.path_points,
        result.key_level_y,
        result.next_movement,
    )

    caption_text = (
        f"📊 **Market Name :** {result.market_name}\n"
        f"🚀 **Next Movement :** {result.next_movement}\n"
        f"💡 **Reason :** {result.reason_bangla}"
    )

    bot.delete_message(message.chat.id, processing_msg.message_id)
    bot.send_photo(
        message.chat.id, edited_image, caption=caption_text, parse_mode="Markdown"
    )

  except Exception as e:
    bot.edit_message_text(
        (
            "❌ দুঃখিত Leo sir, ছবিটি অ্যানালাইসিস করতে সমস্যা হয়েছে। দয়া করে"
            f" আরেকটি পরিষ্কার চার্টের ছবি দিন।\nError: {str(e)}"
        ),
        message.chat.id,
        processing_msg.message_id,
    )


if __name__ == "__main__":
  threading.Thread(target=run_web).start()
  print("Bot is polling...")
  bot.infinity_polling()
