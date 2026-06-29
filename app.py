from flask import Flask, render_template, request
from extensions import db
from models import Holding, AnalysisHistory

from utils import get_stock_data
from llm import generate_ai_insight

from ml.predict import predict_next
from utils import get_stock_data, explain_features

import pandas as pd

app = Flask(__name__)

app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///finance.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db.init_app(app)
@app.route("/", methods=["GET", "POST"])
def home():
    feature_explanation = []

    stock = None
    ml_result = None

    if request.method == "POST":

        ticker = request.form.get("ticker")

        if ticker:

            try:
                ticker = ticker.upper()

                # 1. FETCH STOCK DATA
                stock = get_stock_data(ticker)
                feature_explanation = explain_features(stock)

                # 2. SAVE HISTORY
                history = AnalysisHistory(
                    ticker=ticker,
                    analysis=f"{stock['company']} | Price: {stock['price']}"
                )
                db.session.add(history)
                db.session.commit()

                # 3. BUILD FEATURE DATAFRAME (7 FEATURES ONLY)
                df = pd.DataFrame([{
                    "Return": stock.get("return", 0),
                    "MA5": stock.get("ma5", 0),
                    "MA10": stock.get("ma10", 0),
                    "Volatility": stock.get("volatility", 0),
                    "RSI": stock.get("rsi", 0),
                    "MACD": stock.get("macd", 0),
                    "MACD_Signal": stock.get("macd_signal", 0)
                }])
                feature_explanation = explain_features(stock)

                # 4. PREDICTION
                prediction, confidence = predict_next(df)

                confidence_pct = round(confidence * 100, 2)

                # 5. TRADE DECISION
                if prediction == 1 and confidence_pct >= 60:
                    decision = "BUY"
                elif prediction == 0 and confidence_pct >= 60:
                    decision = "SELL"
                else:
                    decision = "HOLD"

                prediction_text = "UP" if prediction == 1 else "DOWN"

                # 6. AI REPORT
                ai_report = generate_ai_insight(
                    {
                        "ticker": ticker,
                        "price": stock["price"],
                        "decision": decision,
                        "prediction": prediction_text,
                        
                        "confidence": confidence_pct
                    },
                    prediction_text,
                    confidence_pct
                )

                # 7. FINAL OUTPUT
                ml_result = {
                    "prediction": prediction_text,
                    "confidence": confidence_pct,
                    "decision": decision,
                    "feature_explanation": feature_explanation,
                    "ai_report": ai_report
                   
                    
                }

            except Exception as e:
                print("ERROR:", e)
                stock = None
                ml_result = None
   
    print("FEATURES:", feature_explanation)
    return render_template(
        "index.html",
        stock=stock,
        ml_result=ml_result
    )
@app.route("/portfolio")
def portfolio():

    holdings = Holding.query.all()

    data = []
    total = 0

    for h in holdings:

        stock = get_stock_data(h.ticker)
        price = stock["price"]

        value = price * h.quantity if isinstance(price, (int, float)) else 0
        total += value

        data.append({
            "ticker": h.ticker,
            "quantity": h.quantity,
            "price": price,
            "value": round(value, 2)
        })

    return render_template("portfolio.html", holdings=data, total_value=round(total, 2))


@app.route("/history")
def history():

    items = AnalysisHistory.query.order_by(
        AnalysisHistory.created_at.desc()
    ).all()

    return render_template("history.html", items=items)


with app.app_context():
    db.create_all()


if __name__ == "__main__":
    app.run(debug=True)