import sys
import time
from src.inference import StockPredictor
from src.sentiment_inference import SentimentAgent

def alpha_signal_report(ticker):
    print(f"\n🚀 --- STARTING ALPHA SIGNAL AGENT FOR {ticker} ---")
    print("---------------------------------------------------")
    
    # --- 1. QUANTITATIVE ANALYSIS (Price Prediction) ---
    quant_report = None
    try:
        print("\n📊 Running Technical Analysis (LSTM)...")
        predictor = StockPredictor(ticker)
        last_price, predicted_price = predictor.predict_next_day()
        
        # Calculate percentage move
        move_pct = ((predicted_price - last_price) / last_price) * 100
        direction = "UP 🟢" if move_pct > 0 else "DOWN 🔴"
        
        quant_report = {
            "current": last_price,
            "predicted": predicted_price,
            "direction": direction,
            "pct": move_pct
        }
        print(f"   ✔ Quant Done: Prediction is {direction} ({move_pct:.2f}%)")
        
    except Exception as e:
        print(f"   ❌ Quant Failed: {e}")

    # --- 2. QUALITATIVE ANALYSIS (News Sentiment) ---
    sent_result = None
    try:
        print("\n📰 Running Fundamental Analysis (FinBERT)...")
        sentiment_agent = SentimentAgent()
        sent_result = sentiment_agent.get_sentiment(ticker)
        print(f"   ✔ Qual Done: Sentiment is {sent_result['signal']}")
        
    except Exception as e:
        print(f"   ❌ Qual Failed: {e}")

    # --- 3. FINAL SYNTHESIS (The Report) ---
    print("\n\n===================================================")
    print(f"       📢 FINAL ALPHA REPORT: {ticker}")
    print("===================================================")
    
    if quant_report:
        print(f"💰 PRICE TARGET (Next Day):")
        print(f"   • Current:   ${quant_report['current']:.2f}")
        print(f"   • Predicted: ${quant_report['predicted']:.2f}")
        print(f"   • Trend:     {quant_report['direction']} ({quant_report['pct']:.2f}%)")
    
    if sent_result:
        print(f"\n🧠 MARKET SENTIMENT:")
        print(f"   • Signal:    {sent_result['signal']}")
        print(f"   • Score:     {sent_result['score']}")
        print(f"   • Headlines Scanned:")
        for h in sent_result['headlines']:
            print(f"     - {h}")

    print("\n---------------------------------------------------")
    
    # Logic to combine them into a final verdict
    if quant_report and sent_result:
        # We consider > 0.5% as a significant move for Quant
        q_bullish = quant_report['pct'] > 0.1 
        s_bullish = sent_result['score'] > 0
        
        q_bearish = quant_report['pct'] < -0.1
        s_bearish = sent_result['score'] < 0
        
        print("\n🤖 AGENT VERDICT:")
        if q_bullish and s_bullish:
            print("   🔥🔥 STRONG BUY (Math & News agree)")
        elif q_bearish and s_bearish:
            print("   ❄️❄️ STRONG SELL (Math & News agree)")
        elif q_bullish and s_bearish:
            print("   ⚠️ CONFLICT: Math says UP, News says DOWN.")
        elif q_bearish and s_bullish:
            print("   ⚠️ CONFLICT: Math says DOWN, News says UP.")
        else:
            print("   ⚪ NEUTRAL / HOLD (No strong signal)")
    
    print("===================================================\n")

if __name__ == "__main__":
    # Default to AAPL, but allow command line argument
    ticker = "AAPL"
    if len(sys.argv) > 1:
        ticker = sys.argv[1]
        
    alpha_signal_report(ticker)