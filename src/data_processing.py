import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib
import os
import sys

class DataProcessor:
    def __init__(self, data_dir="data/raw", processed_dir="data/processed"):
        self.data_dir = data_dir
        self.processed_dir = processed_dir
        os.makedirs(self.processed_dir, exist_ok=True)

    def create_sequences(self, data, seq_length=60):
        """
        Converts a list of prices into X (input sequence) and y (next day target).
        """
        xs, ys = [], []
        for i in range(len(data) - seq_length):
            x = data[i:i+seq_length]
            y = data[i+seq_length]
            xs.append(x)
            ys.append(y)
        return np.array(xs), np.array(ys)

    def process_ticker(self, ticker):
        """
        Reads raw data, cleans it, scales it, creates sequences, and saves everything.
        """
        raw_path = os.path.join(self.data_dir, f"{ticker}.csv")
        
        if not os.path.exists(raw_path):
            raise FileNotFoundError(f"❌ Raw data for {ticker} not found at {raw_path}. Run ingestion first.")
            
        print(f"⚙️ Processing data for {ticker}...")
        
        try:
            # 1. Robust CSV Reading
            df = pd.read_csv(raw_path)
            
            # Find the 'Close' column (handling case sensitivity and weird formatting)
            close_col = None
            for col in df.columns:
                if "Close" in str(col) or "close" in str(col):
                    close_col = col
                    break
            
            # If standard read failed, try skipping header rows (common in yfinance)
            if close_col is None:
                df = pd.read_csv(raw_path, header=1)
                for col in df.columns:
                    if "Close" in str(col) or "close" in str(col):
                        close_col = col
                        break

            if close_col is None:
                # Last resort: try header=2
                df = pd.read_csv(raw_path, header=2)
                for col in df.columns:
                    if "Close" in str(col):
                        close_col = col
                        break

            if close_col is None:
                raise ValueError(f"Could not find 'Close' column in {ticker}.csv")

            # --- THE HEDGE FUND UPGRADE: PERCENTAGE RETURNS ---
            
            # 1. Calculate day-to-day percentage change
            # e.g., if price goes from 100 to 102, this becomes 0.02 (2%)
            df['Returns'] = df[close_col].pct_change()
            
            # 2. Drop the first row because it will be NaN (nothing to compare to)
            df = df.dropna(subset=['Returns'])
            
            # 3. Extract the new feature
            data = df[['Returns']].values
            
            if len(data) == 0:
                raise ValueError(f"No valid return data found for {ticker}")

            # 4. Prevent Data Leakage (Fit only on the past!)
            split_idx_raw = int(len(data) * 0.8)
            
            # For returns, a range of (-1, 1) or (0, 1) works. Let's stick to (0, 1)
            scaler = MinMaxScaler(feature_range=(0, 1))
            scaler.fit(data[:split_idx_raw])
            
            scaled_data = scaler.transform(data)
            # --------------------------------------------------
            
            # 4. Create Sequences (This stays exactly the same!)
            SEQ_LENGTH = 60
            X, y = self.create_sequences(scaled_data, seq_length=SEQ_LENGTH)
            
            if len(X) == 0:
                raise ValueError(f"Not enough data to create sequences. Need more than {SEQ_LENGTH} days.")

            # 5. Split Train/Test (80/20 split)
            split_idx = int(len(X) * 0.8)
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]
            
            # 6. Save Everything
            ticker_dir = os.path.join(self.processed_dir, ticker)
            os.makedirs(ticker_dir, exist_ok=True)
            
            # Save the raw scaled data (for inference later)
            np.save(os.path.join(ticker_dir, "scaled_data.npy"), scaled_data)
            
            # Save the training files (for training now)
            np.save(os.path.join(ticker_dir, "X_train.npy"), X_train)
            np.save(os.path.join(ticker_dir, "y_train.npy"), y_train)
            np.save(os.path.join(ticker_dir, "X_test.npy"), X_test)
            np.save(os.path.join(ticker_dir, "y_test.npy"), y_test)
            
            # Save the scaler
            joblib.dump(scaler, os.path.join(ticker_dir, "scaler.pkl"))
            
            print(f"✔ Saved processed data (Train/Test) to {ticker_dir}")
            return ticker_dir

        except Exception as e:
            raise ValueError(f"❌ Processing Error: {e}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        ticker_arg = sys.argv[1]
    else:
        ticker_arg = "AAPL"
        print(f"⚠ No ticker provided. Defaulting to {ticker_arg}.")
    
    processor = DataProcessor()
    try:
        processor.process_ticker(ticker_arg)
    except Exception as e:
        print(f"❌ Failed: {e}")