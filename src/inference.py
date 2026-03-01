import torch
import numpy as np
import pandas as pd
import joblib
import yfinance as yf
import os
from src.lstm_model import StockLSTM

class StockPredictor:
    def __init__(self, ticker, model_dir="models", data_dir="data/processed"):
        self.ticker = ticker
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Paths
        self.model_path = os.path.join(model_dir, f"{ticker}_lstm.pth")
        self.scaler_path = os.path.join(data_dir, ticker, "scaler.pkl")
        
        # 1. Load the Scaler (Crucial for translating prices)
        if not os.path.exists(self.scaler_path):
            raise FileNotFoundError(f"Scaler not found at {self.scaler_path}. Run processing first.")
        self.scaler = joblib.load(self.scaler_path)
        
        # 2. Load the Model
        self.model = self._load_model()

    def _load_model(self):
        # We must initialize the model with the EXACT same structure as training
        model = StockLSTM(input_size=1, hidden_size=64, num_layers=2, output_size=1)
        
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}. Run training first.")
            
        # Load weights
        model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        model.to(self.device)
        model.eval() # Set to evaluation mode (turns off dropout)
        return model

    def get_recent_data(self, seq_length=60):
        """
        Fetches recent data, converts to percentage returns, and formats for the LSTM.
        """
        print(f"📉 Fetching recent data for {self.ticker}...")
        
        # Fetch 6 months to ensure we have enough trading days
        df = yf.download(self.ticker, period="6mo", progress=False)
        
        # --- THE FIX: Flatten yfinance MultiIndex Columns ---
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            
        # Now pandas can easily find the 'Close' column without getting confused
        close_prices = df[['Close']].copy()

        # 1. Grab the actual last closing price to use later for our final calculation
        last_close_price = float(close_prices['Close'].iloc[-1])
        
        # 2. Calculate daily percentage returns and drop the empty first row
        close_prices['Returns'] = close_prices['Close'].pct_change()
        returns_data = close_prices.dropna(subset=['Returns'])[['Returns']].values
        
        if len(returns_data) < seq_length:
            raise ValueError(f"Not enough data. Needed {seq_length}, got {len(returns_data)}")
            
        # 3. Extract exactly the last 60 days of RETURNS
        last_sequence = returns_data[-seq_length:] 
        
        # 4. Scale the returns using the loaded scaler
        scaled_seq = self.scaler.transform(last_sequence)
        
        # Convert to Tensor (Batch Size=1, Seq Len=60, Features=1)
        X_tensor = torch.tensor(scaled_seq, dtype=torch.float32).unsqueeze(0).to(self.device)
        
        return X_tensor, last_close_price

    def predict_next_day(self):
        """
        Predicts tomorrow's percentage return and calculates the actual price.
        """
        X_input, last_close_price = self.get_recent_data()
        
        with torch.no_grad():
            # Get prediction (this is a scaled value representing a return, NOT a price)
            predicted_scaled = self.model(X_input).cpu().numpy()
            
        # 1. Inverse transform to get the actual predicted PERCENTAGE RETURN
        predicted_return = self.scaler.inverse_transform(predicted_scaled)[0][0]
        
        # 2. Calculate the final predicted PRICE
        # Formula: Last Price + (Last Price * Predicted Return)
        predicted_price = last_close_price * (1 + predicted_return)
        
        return last_close_price, predicted_price

if __name__ == "__main__":
    # Test for AAPL
    try:
        predictor = StockPredictor("AAPL")
        current, future = predictor.predict_next_day()
        
        print(f"\n--- Prediction for AAPL ---")
        print(f"📉 Last Close Price: ${current:.2f}")
        print(f"📈 Predicted Next Close: ${future:.2f}")
        
        if future > current:
            print("🚀 Trend: UP")
        else:
            print("🔻 Trend: DOWN")
        
    except Exception as e:
        print(f"Error: {e}")