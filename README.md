# LSTM Stock Direction Classifier

An LSTM-based binary classifier that predicts whether a stock's price will go **UP or DOWN** the next day. Uses a rich multi-feature input: technical indicators (RSI, MACD, Bollinger Bands, ATR), price-derived ratios, and external market signals (S&P 500, VIX, crude oil).

## Overview

Rather than predicting exact prices, this project frames stock forecasting as a **binary classification** problem — predicting the direction of next-day price movement. The model is evaluated with classification metrics (accuracy, precision, recall, F1, ROC-AUC) and compared against naive baselines.

## Features

### Model
- Stacked LSTM with dropout + batch normalisation
- Binary cross-entropy loss with class-weight balancing for imbalanced labels
- Early stopping + learning rate reduction on plateau

### Input Features (30-day windows)
| Category | Features |
|---|---|
| Technical | RSI (14), MACD, MACD Signal, MACD Histogram |
| Volatility | Bollinger Band Width, BB Position, ATR (14) |
| Trend | Close/SMA ratios (5, 10, 20, 50-day) |
| Returns | 1-day and 5-day log returns |
| Volume | Volume % change |
| External | SPY log return, VIX level, Oil log return |

### Evaluation
- Accuracy, Precision, Recall, F1-score
- ROC-AUC
- Confusion matrix
- Baseline comparison (always-UP, majority-class)
- Direction probability chart over test period

## Project Structure

```
lstm-stock-direction-classifier/
├── lstm_direction_classifier.ipynb   # Main notebook — run this
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
jupyter notebook lstm_direction_classifier.ipynb
```

## Configuration

Edit the **Configuration** cell:

| Parameter   | Default | Description |
|-------------|---------|-------------|
| `TICKER`    | `AAL`   | Any ticker yfinance supports |
| `LOOKBACK`  | `30`    | Days of history per input window |
| `LSTM_UNITS`| `64`    | First LSTM layer units |
| `DROPOUT`   | `0.30`  | Dropout probability |
| `PATIENCE`  | `12`    | Early stopping patience |

## Model Architecture

```
Input: (batch, 30, n_features)
  → LSTM(64, return_sequences=True)
  → Dropout(0.30)
  → LSTM(32)
  → Dropout(0.30)
  → BatchNormalization
  → Dense(32, relu)
  → Dense(1, sigmoid)
Output: P(UP)  ∈ [0, 1]
```

## Outputs

- `evaluation.png` — Confusion matrix, ROC curve, training accuracy
- `direction_probabilities.png` — Price + UP probability over test period
- `lstm_{ticker}_direction.keras` — Saved model

## Requirements

- Python 3.8+
- tensorflow >= 2.12
- scikit-learn
- yfinance
- numpy, pandas, matplotlib

## Important Notes

- **Not financial advice.** Past accuracy does not guarantee future performance.
- Direction prediction ~55–60% accuracy is common; results vary by stock and market regime
- The model does not account for transaction costs, slippage, or liquidity constraints
- External features (VIX, oil) improve robustness across market regimes but require internet access at runtime
