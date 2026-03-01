from src.news_tool import NewsFetcher
from src.sentiment_analysis import SentimentAnalyzer

class SentimentAgent:
    def __init__(self):
        # Initialize the tools we built earlier
        self.news_fetcher = NewsFetcher()
        self.analyzer = SentimentAnalyzer()

    def get_sentiment(self, ticker: str):
        print(f"\n--- 🧠 Analyzing Sentiment for {ticker} ---")
        
        # 1. Get Real News (we fetch 5 to get a good sample)
        headlines = self.news_fetcher.get_news(ticker, max_results=5)
        
        # If no news is found, return a neutral default
        if not headlines:
            return {
                "signal": "NEUTRAL ⚪", 
                "score": 0, 
                "breakdown": {"positive": 0, "negative": 0, "neutral": 0},
                "headlines": []
            }

        print(f"📰 Found {len(headlines)} headlines. Running FinBERT...")

        # 2. Analyze with FinBERT
        # The analyzer returns the raw results and a summary count
        _, summary = self.analyzer.analyze(headlines)
        
        # 3. Calculate Signal
        # Logic: Net Score = Positive Headlines - Negative Headlines
        score = summary['positive'] - summary['negative']
        
        if score > 0:
            signal = "BULLISH 🟢"
        elif score < 0:
            signal = "BEARISH 🔴"
        else:
            signal = "NEUTRAL ⚪"

        return {
            "signal": signal,
            "score": score,
            "breakdown": summary,
            "headlines": headlines
        }

if __name__ == "__main__":
    agent = SentimentAgent()
    
    # Test on AAPL
    ticker = "AAPL"
    result = agent.get_sentiment(ticker)
    
    print(f"\n📊 Final Report for {ticker}")
    print(f"   Signal: {result['signal']}")
    print(f"   Score:  {result['score']} (Pos: {result['breakdown']['positive']}, Neg: {result['breakdown']['negative']})")
    print("   -----------------")
    print("   Headlines used:")
    for h in result['headlines']:
        print(f"   - {h}")