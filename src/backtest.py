import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.data_processing import DataProcessor
from src.inference import StockPredictor
import sys

def run_backtest(ticker):
    print(f"🕵️‍♂️ Backtesting AI performance on {ticker}...")
    
    # 1. Get Data
    processor = DataProcessor()
    try:
        # We need the 'test' data which the model hasn't seen during training
        # Note: In a real rigorous backtest, we would use a completely separate dataset
        # For this demo, we use the validation split saved by processor
        X_test = np.load(f"data/processed/{ticker}/X_test.npy")
        y_test = np.load(f"data/processed/{ticker}/y_test.npy")
        scaler = joblib.load(f"data/processed/{ticker}/scaler.pkl")
    except FileNotFoundError:
        print("❌ Data not found. Please train the model first.")
        return

    # 2. Run Inference on all Test Data
    # Load model once
    predictor = StockPredictor(ticker)
    model = predictor.model
    
    # Predict in bulk
    import torch
    model.eval()
    with torch.no_grad():
        # Convert to tensor
        X_tensor = torch.from_numpy(X_test).type(torch.Tensor)
        predictions = model(X_tensor)
        
    # 3. Inverse Scale to get Real Prices
    actual_prices = scaler.inverse_transform(y_test.reshape(-1, 1))
    predicted_prices = scaler.inverse_transform(predictions.numpy())
    
# 4. Simulate Trading Strategy
    cash = 10000 # Start with $10,000
    shares = 0
    portfolio_value = []
    
    # Let's lower the threshold to 0.2% to force the bot to make trades
    BUY_THRESHOLD = 1.002  
    SELL_THRESHOLD = 0.998 

    print("\n--- Trading Log ---")
    for i in range(len(predicted_prices) - 1):
        current_price = actual_prices[i][0]
        next_pred_price = predicted_prices[i+1][0]
        
        # BUY LOGIC
        if next_pred_price > current_price * BUY_THRESHOLD and cash > 0:
            shares = cash / current_price
            print(f"🟢 BUY  at ${current_price:.2f} (AI Predicts: ${next_pred_price:.2f})")
            cash = 0
        
        # SELL LOGIC
        elif next_pred_price < current_price * SELL_THRESHOLD and shares > 0:
            cash = shares * current_price
            print(f"🔴 SELL at ${current_price:.2f} (AI Predicts: ${next_pred_price:.2f})")
            shares = 0
            
        # Calculate daily value
        val = cash if cash > 0 else (shares * current_price)
        portfolio_value.append(val)
    print("-------------------\n")

    # 5. Report Results
    final_value = portfolio_value[-1]
    profit = final_value - 10000
    return_pct = (profit / 10000) * 100
    
    print("\n" + "="*30)
    print(f"📊 BACKTEST RESULTS FOR {ticker}")
    print("="*30)
    print(f"Start Money:   $10,000.00")
    print(f"Final Money:   ${final_value:.2f}")
    print(f"Total Profit:  ${profit:.2f} ({return_pct:.2f}%)")
    print("="*30)
    
    # Optional: Plot
    plt.figure(figsize=(10,5))
    plt.plot(actual_prices, label='Actual Price', alpha=0.5)
    plt.plot(predicted_prices, label='AI Prediction', alpha=0.5)
    plt.legend()
    plt.title(f"AI Prediction vs Reality: {ticker}")
    plt.show()

if __name__ == "__main__":
    ticker = sys.argv[1] if len(sys.argv) > 1 else "GOOGL"
    import joblib # Import here to avoid circular issues
    run_backtest(ticker)