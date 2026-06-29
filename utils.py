import yfinance as yf

def get_stock_data(ticker):

    stock = yf.Ticker(ticker)
    info = stock.info

    return {
        "ticker": ticker.upper(),
        "company": info.get("shortName", "N/A"),
        "price": info.get("currentPrice", 0),
        "pe_ratio": info.get("trailingPE", "N/A"),
        "beta": info.get("beta", "N/A"),
        "sector": info.get("sector", "N/A")
    }
def explain_features(stock):
    features = []

    rsi = stock.get("rsi")
    ma5 = stock.get("ma5")
    ma10 = stock.get("ma10")
    macd = stock.get("macd")
    macd_signal = stock.get("macd_signal")

    if rsi is not None:
        if rsi < 30:
            features.append("RSI shows oversold condition (bullish)")
        elif rsi > 70:
            features.append("RSI shows overbought condition (bearish)")
        else:
            features.append("RSI is neutral")

    if ma5 is not None and ma10 is not None:
        if ma5 > ma10:
            features.append("MA5 > MA10 (uptrend)")
        else:
            features.append("MA5 < MA10 (downtrend)")

    if macd is not None and macd_signal is not None:
        if macd > macd_signal:
            features.append("MACD bullish crossover")
        else:
            features.append("MACD bearish signal")

    return features
