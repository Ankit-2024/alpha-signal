import yfinance as yf
import pandas as pd
import os
import sys

class StockIngestor:
    def __init__(self, tickers=None):
        # We accept a list of tickers to be compatible with your Dashboard's request
        # If a single string is passed by mistake, we wrap it in a list
        if isinstance(tickers, str):
            tickers = [tickers]
            
        self.tickers = tickers if tickers else []
        self.data_dir = "data/raw"
        os.makedirs(self.data_dir, exist_ok=True)

    def download_data(self, ticker=None):
        """
        Downloads data for a specific ticker. 
        If no ticker is passed, it tries to use the one from __init__.
        """
        # Determine which ticker to use:
        # 1. The specific one passed to this function (Priority)
        # 2. The first one in the list passed to __init__ (Fallback)
        target_ticker = ticker if ticker else (self.tickers[0] if self.tickers else None)
        
        if not target_ticker:
            raise ValueError("❌ Error: No ticker specified for download.")

        print(f"📥 Downloading data for {target_ticker}...")
        
        # Download from Yahoo Finance
        try:
            data = yf.download(target_ticker, period="10y", interval="1d", progress=False)
        except Exception as e:
            raise RuntimeError(f"Failed to download from Yahoo: {e}")
        
        # Validation: Check if data is empty
        if len(data) == 0:
            raise ValueError(f"❌ No data found for {target_ticker}. Is the ticker symbol correct?")

        # Fix for new yfinance versions (handles MultiIndex columns)
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        # Save to CSV
        file_path = os.path.join(self.data_dir, f"{target_ticker}.csv")
        data.to_csv(file_path)
        print(f"✔ Data successfully saved to {file_path}")
        return file_path

if __name__ == "__main__":
    # This block runs ONLY when you use the terminal command
    # Default to AAPL, but allow command line input like: python -m src.data_ingestion MSFT
    ticker_arg = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    
    # We initialize it with the list format to be safe
    ingestion = StockIngestor(tickers=[ticker_arg])
    ingestion.download_data()