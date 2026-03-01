import time
import yfinance as yf

# Flexible import for DDGS
try:
    from ddgs import DDGS
except ImportError:
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        DDGS = None

class NewsFetcher:
    def __init__(self):
        self.use_ddg = True if DDGS else False

    def get_news(self, ticker: str, max_results: int = 5):
        headlines = []
        
        # --- STRATEGY 1: DuckDuckGo ---
        if self.use_ddg:
            try:
                print(f"📡 DDG Search: '{ticker} stock news'...")
                with DDGS() as ddgs:
                    # FIX: Pass the query string directly as the first argument
                    # We look for "latest news" to get date-sorted results
                    results = ddgs.news(f"{ticker} stock", max_results=max_results)
                    
                    if results:
                        for r in results:
                            # Safely get title (some results might be malformed)
                            title = r.get('title') or r.get('headline')
                            if title:
                                headlines.append(title)
                        return headlines 
            except Exception as e:
                print(f"⚠ DDG failed: {e}")
        
        # --- STRATEGY 2: YFinance (Fallback) ---
        print("📡 Switching to YFinance news source...")
        try:
            stock = yf.Ticker(ticker)
            yf_news = stock.news
            
            for item in yf_news[:max_results]:
                # FIX: Check multiple common keys for the title
                title = item.get('title') or item.get('headline')
                if title:
                    headlines.append(title)
                
        except Exception as e:
            print(f"✘ YFinance failed: {e}")

        return headlines

if __name__ == "__main__":
    fetcher = NewsFetcher()
    ticker = "AAPL"
    news = fetcher.get_news(ticker, max_results=3)
    
    print(f"\n--- Latest News for {ticker} ---")
    if news:
        for i, h in enumerate(news):
            print(f"{i+1}. {h}")
    else:
        print("No news found.")