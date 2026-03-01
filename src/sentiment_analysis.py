from transformers import BertTokenizer, BertForSequenceClassification, pipeline
import torch

class SentimentAnalyzer:
    def __init__(self):
        print("⏳ Loading FinBERT model... (this may take a moment first time)")
        self.model_name = "ProsusAI/finbert"
        self.tokenizer = BertTokenizer.from_pretrained(self.model_name)
        self.model = BertForSequenceClassification.from_pretrained(self.model_name)
        
        # Create a pipeline for easy usage
        self.pipe = pipeline("text-classification", model=self.model, tokenizer=self.tokenizer)

    def analyze(self, texts):
        """
        Analyzes a list of headlines and returns the aggregate sentiment.
        """
        if isinstance(texts, str):
            texts = [texts]
            
        print(f"🔍 Analyzing {len(texts)} headlines...")
        results = self.pipe(texts)
        
        # Aggregate scores
        summary = {"positive": 0, "negative": 0, "neutral": 0}
        
        for res in results:
            summary[res['label']] += 1
            
        return results, summary

if __name__ == "__main__":
    # Test Run
    analyzer = SentimentAnalyzer()
    
    test_headlines = [
        "Apple releases new iPhone with breakthrough AI features.",
        "Regulatory concerns grow over Tech Giant's monopoly.",
        "Quarterly earnings met expectations but guidance is weak."
    ]
    
    details, summary = analyzer.analyze(test_headlines)
    
    print("\n--- Test Results ---")
    print(f"Summary: {summary}")
    print(f"Details: {details}")