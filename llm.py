import os
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv()

# Initialize Groq client safely
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def generate_ai_insight(stock_data, prediction, confidence):
    """
    Explainable AI layer for ML stock prediction system.
    STRICTLY prevents hallucinated financial advice.
    """

    ticker = stock_data.get("ticker", "N/A")
    price = stock_data.get("price", "N/A")

    prompt = f"""
You are an explainable AI system for a machine learning stock prediction model.

STRICT RULES:
- Do NOT give investment advice (no BUY/SELL/HOLD suggestions)
- Do NOT predict future prices or targets
- Do NOT behave like a financial advisor
- Do NOT repeat ideas unnecessarily
- Keep output structured and concise

INPUT:
Ticker: {ticker}
Current Price: {price}
ML Prediction: {prediction}
Model Confidence: {confidence}%

TASK:
Return output in this EXACT format:

Summary:
<1-2 lines explaining what the model is indicating>

Key Factors:
- bullet points explaining possible technical reasons (RSI, MACD, trend, volatility, etc.)

Risk Level:
<Low / Medium / High based on confidence>

Important:
- If confidence < 60%, clearly indicate uncertainty
- Keep reasoning grounded in ML output only
"""

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": "You are a strict explainable AI system for financial ML models. You only explain outputs, never give advice."
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.2
        )

        return response.choices[0].message.content

    except Exception as e:
        return f"LLM Error: {str(e)}"