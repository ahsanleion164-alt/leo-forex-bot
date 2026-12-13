import io
import os
import threading
from flask import Flask
from google import genai
from google.genai import types
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field
import telebot

# এনভায়রনমেন্ট ভেরিয়েবল থেকে API Key নেওয়া হবে
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

bot = telebot.TeleBot(TELEGRAM_TOKEN)
client = genai.Client(api_key=GEMINI_API_KEY)

# Render-এ পোর্ট খোলা রাখার জন্য ছোট Flask সার্ভার
app = Flask(__name__)


@app.route("/")
def home():
  return "Leo Sir's Forex AI Bot is Running!"


def run_web():
  port = int(os.environ.get("PORT", 8080))
  app.run(host="0.0.0.0", port=port)


# AI থেকে নির্দিষ্ট ফরম্যাটে ডেটা নেওয়ার জন্য স্কিমা
class Point(BaseModel):
  x: int = Field(description="X coordinate normalized from 0 to 1000")
  y: int = Field(description="Y coordinate normalized from 0 to 1000")


class ChartAnalysis(BaseModel):
  market_name: str = Field(
      description=(
          "Exact market or pair name shown on the chart, e.g., EUR/USD, Bitcoin"
          " vs Japanese Yen"
      )
  )
  next_movement: str = Field(
      description="Must be either 'UP (Buy)' or 'DOWN (Sell)'"
  )
  reason_bangla: str = Field(
      description=(
          "Concise 1 to 2 sentence explanation in Bengali summarizing the deep"
          " technical analysis"
      )
  )
  path_points: list[Point] = Field(
      description=(
          "List of 4 to 6 (x, y) coordinates normalized 0-1000 starting right"
          " from the last live candle and projecting forward into the empty"
          " space on the right, showing realistic swing highs/lows (zigzag"
          " path) matching the predicted direction."
      )
  )


# ছবিতে আপনার দেওয়া স্ক্রিনশটের মতো নীল জিগজ্যাগ লাইন ও অ্যারো আঁকার ফাংশন
def draw_prediction_on_image(
    image_bytes: bytes, points: list[Point], direction: str
) -> io.BytesIO:
  img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
  width, height = img.size
  draw = ImageDraw.Draw(img)

  if len(points) >= 2:
    # আপনার ছবির মতো উজ্জ্বল নীল/সায়ান লাইন, অথবা ডাউন হলে লালচে/নীল রাখতে পারেন
    line_color = (0, 170, 255) if "UP" in direction.upper() else (255, 75, 75)
    pixel_points = [
        (int((p.x / 1000.0) * width), int((p.y / 1000.0) * height))
        for p in points
    ]

    # লাইনের পুরুত্ব ছবির সাইজ অনুযায়ী নির্ধারণ
    line_width = max(3, int(width * 0.004))

    # পয়েন্টগুলো যুক্ত করে জিগজ্যাগ পথ আঁকা
    draw.line(pixel_points, fill=line_color, width=line_width, joint="curve")

    # শুরু এবং প্রতিটি টার্নিং পয়েন্টে ছোট বৃত্ত আঁকা
    r = line_width + 2
    for pt in pixel_points[:-1]:
      draw.ellipse((pt[0] - r, pt[1] - r, pt[0] + r, pt[1] + r), fill=line_color)

    # শেষ পয়েন্টে তীর চিহ্ন (Arrowhead) আঁকা
    x1, y1 = pixel_points[-2]
    x2, y2 = pixel_points[-1]
    draw.ellipse(
        (x2 - r - 2, y2 - r - 2, x2 + r + 2, y2 + r + 2),
        fill=(255, 255, 0),
        outline=line_color,
        width=2,
    )

  output = io.BytesIO()
  img.save(output, format="JPEG", quality=95)
  output.seek(0)
  return output


# ১. ইউজার যেকোনো টেক্সট বা /start দিলে বটের রিপ্লাই
@bot.message_handler(commands=["start", "help"])
@bot.message_handler(func=lambda message: True, content_types=["text"])
def greet_leo_sir(message):
  reply_text = (
      "Hello Leo sir! 👋\n\n"
      "আপনার ফরেক্স বা ট্রেডিং চার্টের স্ক্রিনশটটি আমাকে পাঠান। "
      "আমি মার্কেটের সব টেকনিক্যাল কনসেপ্ট (SMC, ICT, Price Action, Trend,"
      " Liquidity) অ্যাপ্লাই করে চার্টের ওপর ড্রয়িং সহ পরবর্তী মুভমেন্ট জানিয়ে"
      " দেব।"
  )
  bot.reply_to(message, reply_text)


# ২. ইউজার চার্টের ছবি পাঠালে বটের কাজ
@bot.message_handler(content_types=["photo"])
def analyze_chart(message):
  processing_msg = bot.reply_to(
      message, "⏳ Leo sir, চার্টটি ডিপ অ্যানালাইসিস করা হচ্ছে... একটু অপেক্ষা করুন।"
  )
  try:
    # টেলিগ্রাম থেকে হাই-রেজোলিউশন ছবি ডাউনলোড
    file_info = bot.get_file(message.photo[-1].file_id)
    downloaded_file = bot.download_file(file_info.file_path)

    # Gemini AI-কে দেওয়া গভীর অ্যানালাইসিসের প্রম্পট
    prompt = """
        You are an elite institutional Forex & Crypto technical analyst.
        Analyze this chart image using ALL advanced trading concepts simultaneously:
        1. Smart Money Concepts (SMC) & ICT: Order Blocks (OB), Fair Value Gaps (FVG), Liquidity Sweeps, Break of Structure (BOS), Change of Character (CHoCH).
        2. Classic Price Action: Support & Resistance zones, Trendlines, Chart Patterns, Supply & Demand.
        3. Candlestick Psychology, Market Structure, and Volume/Momentum cues.

        Tasks:
        - Read the exact Market/Asset Name from the top-left of the chart. If not visible, write 'Unknown Market'.
        - Decide whether the high-probability next major movement is 'UP (Buy)' or 'DOWN (Sell)'.
        - Provide a sharp, clear 1 to 2 sentence reason in Bengali (বাংলা) summarizing the strongest technical confluence behind this move.
        - Generate 4 to 6 normalized (0-1000) coordinates for 'path_points'. The first point MUST start exactly at the current/latest live candle on the chart. The subsequent points must project forward into the empty space to the right, drawing realistic price swings (pullbacks and impulses, like a zigzag wave) leading toward the predicted UP or DOWN target. Make sure the points stay strictly inside the chart canvas area (avoid axes/borders).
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
            temperature=0.2,
        ),
    )

    # রেজাল্ট পার্স করা
    result = ChartAnalysis.model_validate_json(response.text)

    # ছবির ওপর প্রেডিকশন লাইন ড্র করা
    edited_image = draw_prediction_on_image(
        downloaded_file, result.path_points, result.next_movement
    )

    # ছবির নিচের ক্যাপশন তৈরি করা
    caption_text = (
        f"📊 **Market Name :** {result.market_name}\n"
        f"🚀 **Next Movement :** {result.next_movement}\n"
        f"💡 **Reason :** {result.reason_bangla}"
    )

    # প্রসেসিং মেসেজ ডিলিট করে এডিট করা ছবি ও রিপোর্ট পাঠানো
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
  # ওয়েব সার্ভার এবং টেলিগ্রাম বট একসাথে চালু করা
  threading.Thread(target=run_web).start()
  print("Bot is polling...")
  bot.infinity_polling()
