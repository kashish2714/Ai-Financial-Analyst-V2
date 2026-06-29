"""
train_model.py

Trains the machine learning model used by the AI Financial Analyst.

Workflow:
1. Download historical stock data
2. Engineer technical indicators
3. Create prediction target
4. Merge multiple stocks
5. Prepare dataset
6. Train and evaluate models (Phase 2)
7. Save best model (Phase 3)
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.model_selection import TimeSeriesSplit
from sklearn.model_selection import GridSearchCV

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

warnings.filterwarnings("ignore")
TICKERS = [
    "AAPL",
    "MSFT",
    "GOOGL",
    "AMZN",
    "META",
    "NVDA",
    "TSLA",
    "JPM",
    "NFLX",
    "AMD"
]

START_DATE = "2018-01-01"

END_DATE = None

FEATURE_COLUMNS = [
    "Return",
    "MA5",
    "MA10",
    "Volatility",
    "RSI",
    "MACD",
    "MACD_Signal"
]
def compute_rsi(close_prices, window=14):
    """
    Compute Relative Strength Index (RSI).

    Parameters
    ----------
    close_prices : pd.Series
    window : int

    Returns
    -------
    pd.Series
    """

    delta = close_prices.diff()

    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)

    avg_gain = gain.rolling(window=window).mean()
    avg_loss = loss.rolling(window=window).mean()

    rs = avg_gain / avg_loss

    rsi = 100 - (100 / (1 + rs))

    return rsi
def compute_macd(close_prices):
    """
    Compute MACD and Signal line.
    """

    ema12 = close_prices.ewm(span=12, adjust=False).mean()

    ema26 = close_prices.ewm(span=26, adjust=False).mean()

    macd = ema12 - ema26

    signal = macd.ewm(span=9, adjust=False).mean()

    return macd, signal
def create_features(data):
    """
    Generate all technical indicators required by the model.
    """

    df = data.copy()

    df["Return"] = df["Close"].pct_change()

    df["MA5"] = df["Close"].rolling(5).mean()

    df["MA10"] = df["Close"].rolling(10).mean()

    df["Volatility"] = df["Return"].rolling(5).std()

    df["RSI"] = compute_rsi(df["Close"])

    macd, signal = compute_macd(df["Close"])

    df["MACD"] = macd

    df["MACD_Signal"] = signal

    # Target:
    # 1 -> Tomorrow closes higher
    # 0 -> Tomorrow closes lower

    df["Target"] = (
        df["Close"].shift(-1) > df["Close"]
    ).astype(int)

    df.dropna(inplace=True)

    return df
def download_stock_data(ticker):
    """
    Download and prepare one stock.
    """

    print(f"Downloading {ticker}...")

    data = yf.download(
        ticker,
        start=START_DATE,
        end=END_DATE,
        progress=False,
        auto_adjust=True
    )

    if data.empty:
        print(f"Skipping {ticker} (no data).")
        return None

    data = create_features(data)

    data["Ticker"] = ticker

    return data
def build_dataset():
    """
    Download all stocks and combine them into one dataset.
    """

    all_data = []

    for ticker in TICKERS:

        stock_df = download_stock_data(ticker)

        if stock_df is not None:
            all_data.append(stock_df)

    if not all_data:
        raise ValueError("No stock data downloaded.")

    dataset = (
        pd.concat(all_data)
        .reset_index()
        .rename(columns={"index": "Date"})
        .sort_values(["Date", "Ticker"])
        .reset_index(drop=True)
    )

    return dataset

def prepare_data(dataset):
    """
    Split dataset into features and labels.
    """

    X = dataset[FEATURE_COLUMNS]

    y = dataset["Target"]

    return X, y
def get_models():
    """
    Create machine learning models for comparison.
    Each model is wrapped in a Pipeline.
    """

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=42))
        ]),

        "Random Forest": Pipeline([
            ("model", RandomForestClassifier(random_state=42))
        ]),

        "Gradient Boosting": Pipeline([
            ("model", GradientBoostingClassifier(random_state=42))
        ])
    }

    return models
RF_PARAM_GRID = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [5, 10, None],
    "model__min_samples_split": [2, 5],
    "model__min_samples_leaf": [1, 2]
}
def evaluate_model(model, X, y):
    """
    Evaluate a model using TimeSeriesSplit.

    Returns
    -------
    dict
        Average metrics across folds.
    """

    tscv = TimeSeriesSplit(n_splits=5)

    accuracy_scores = []
    precision_scores = []
    recall_scores = []
    f1_scores = []

    for train_index, test_index in tscv.split(X):

        X_train = X.iloc[train_index]
        X_test = X.iloc[test_index]

        y_train = y.iloc[train_index]
        y_test = y.iloc[test_index]

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy_scores.append(
            accuracy_score(y_test, predictions)
        )

        precision_scores.append(
            precision_score(y_test, predictions, zero_division=0)
        )

        recall_scores.append(
            recall_score(y_test, predictions, zero_division=0)
        )

        f1_scores.append(
            f1_score(y_test, predictions, zero_division=0)
        )

    return {
        "Accuracy": np.mean(accuracy_scores),
        "Precision": np.mean(precision_scores),
        "Recall": np.mean(recall_scores),
        "F1": np.mean(f1_scores)
    }
def train_models(X, y):
    """
    Train all candidate models and
    return the best-performing model.
    """

    models = get_models()

    results = []
    best_model = None
    best_model_name = None
    best_score = -1


    print("\nTraining models...\n")

    for name, model in models.items():

        print(f"Training {name}...")

        # Hyperparameter tuning only for Random Forest
        if name == "Random Forest":

            search = GridSearchCV(
                estimator=model,
                param_grid=RF_PARAM_GRID,
                cv=TimeSeriesSplit(n_splits=5),
                scoring="f1",
                n_jobs=-1
            )

            search.fit(X, y)

            model = search.best_estimator_

            print("Best Parameters:")
            print(search.best_params_)

        metrics = evaluate_model(model, X, y)

        results.append({
            "Model": name,
            **metrics
        })
       
        if metrics["F1"] > best_score:
            best_score = metrics["F1"]
            best_model = model
            best_model_name = name

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="F1",
        ascending=False
    )

    print("\n==============================")
    print("MODEL COMPARISON")
    print("==============================\n")

    print(results_df.round(4))

    return best_model, best_model_name, results_df
def save_artifacts(best_model, best_model_name, X, y, results_df):
    """
    Retrain the best model on the full dataset
    and save all training artifacts.
    """

    print("\nRetraining best model on full dataset...")

    best_model.fit(X, y)

    os.makedirs("models", exist_ok=True)

    joblib.dump(best_model, "models/model.pkl")
    joblib.dump(FEATURE_COLUMNS, "models/features.pkl")

    results_df.to_csv(
        "models/model_metrics.csv",
        index=False
    )

    model_info = {
        "best_model": best_model_name,
        "training_samples": len(X),
        "features": FEATURE_COLUMNS
    }

    joblib.dump(
        model_info,
        "models/model_info.pkl"
    )

    print("✓ model.pkl saved")
    print("✓ features.pkl saved")
    print("✓ model_metrics.csv saved")
    print("✓ model_info.pkl saved")
def main():
    """
    Main training workflow.
    """

    print("=" * 60)
    print("AI Financial Analyst - Model Training")
    print("=" * 60)

    print("\nDownloading and preparing stock data...")

    dataset = build_dataset()

    print(f"\nDataset Shape: {dataset.shape}")

    X, y = prepare_data(dataset)

    print(f"Number of Training Samples: {len(X)}")
    print(f"Number of Features: {len(FEATURE_COLUMNS)}")

    best_model, best_model_name, results_df = train_models(X, y)

    print(f"\nBest Model Selected: {best_model_name}")

    save_artifacts(
        best_model,
        best_model_name,
        X,
        y,
        results_df
    )

    print("\n" + "=" * 60)
    print("Training Completed Successfully!")
    print("Artifacts saved in the 'models/' directory.")
    print("=" * 60)


if __name__ == "__main__":
    main()