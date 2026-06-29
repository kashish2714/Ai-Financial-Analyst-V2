# AI Financial Analyst Platform

An end-to-end AI-powered stock analysis system that combines machine learning, financial feature engineering, backtesting, and LLM-based insights to simulate real-world investment decision-making.

---

## Features

- Real-time stock data ingestion using Yahoo Finance API  
- Machine Learning model for predicting next-day stock movement  
- Technical indicators including moving averages, volatility, and returns  
- Portfolio tracking system using SQLite database  
- Backtesting engine to simulate trading strategy performance  
- LLM-powered AI analyst reports for market interpretation  
- Flask-based full-stack web application  

---

## Project Architecture

AI-Financial-Analysr-V2/

├── app.py                  # Flask web application  
├── ml/  
│   ├── backtest.py        # Backtesting engine  
│   ├── predict.py         # ML inference  
│   └── train.py           # Model training pipeline  
│  
├── models/  
│   ├── model.pkl          # Trained ML model  
│   ├── model_info.pkl  
│   └── features.pkl  
│  
├── extensions.py          # Database setup  
├── models.py              # SQLAlchemy tables  
├── utils.py               # Stock data + indicators  
├── llm.py                 # Groq LLM integration  
├── templates/             # HTML frontend  
└── finance.db             # SQLite database  

---

## Machine Learning Pipeline

### Features Used
- Daily returns  
- Moving averages (5-day, 10-day)  
- Volatility (10-day standard deviation)  
- RSI (technical momentum indicator)  
- MACD components (placeholder in current version)  

### Models Tested
- Logistic Regression  
- Random Forest  
- Gradient Boosting  

### Best Model
Logistic Regression selected based on F1-score performance.

---

## Backtesting Strategy

The system simulates trading using model predictions:

- BUY signal when model predicts upward movement  
- SELL signal when model predicts downward movement  
- Portfolio value tracked over time  
- Comparison against Buy & Hold strategy  

---

## AI Analyst (LLM)

The system uses a Groq LLM to generate:

- Market explanation summaries  
- Risk interpretation  
- Human-readable investment insights  
- Contextual analysis based on ML output  

---

## Tech Stack

- Python  
- Flask  
- Scikit-learn  
- Pandas  
- NumPy  
- yFinance  
- SQLAlchemy  
- Groq LLM  

---

## Setup Instructions

### 1. Clone repository

git clone https://github.com/your-username/ai-financial-analyst.git  
cd AI-Financial-Analysr-V2  

---

### 2. Create virtual environment

python -m venv venv  
venv\Scripts\activate   # Windows  

---

### 3. Install dependencies

pip install -r requirements.txt  

---

### 4. Add environment variables

Create a .env file:

GROQ_API_KEY=your_api_key_here  

---

### 5. Run Flask app

python app.py  

---

## Example Output

- Stock Prediction: UP / DOWN  
- Confidence Score: 50–60% range  
- Strategy Return vs Buy & Hold comparison  
- AI-generated market explanation  

---

## Disclaimer

This project is for educational and research purposes only. It does not provide financial advice or guaranteed predictions.

---

## Key Learning Outcomes

- End-to-end machine learning system design  
- Financial time-series feature engineering  
- Backtesting strategy simulation  
- LLM integration for explainability  
- Full-stack deployment using Flask  

---

## Future Improvements

- LSTM / Transformer-based prediction models  
- Advanced technical indicators (RSI, MACD full implementation)  
- Sharpe ratio and drawdown metrics  
- Interactive dashboard with charts  
- Real-time trading simulation  

---

## Author

Kashish Singh  
AI / ML Engineering Student Project  