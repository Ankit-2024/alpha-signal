import sys
import os
import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
import time
import gc # Garbage collection to free up memory

# --- PATH SETUP ---
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

# --- IMPORTS ---
from src.inference import StockPredictor
from src.sentiment_inference import SentimentAgent
from src.data_ingestion import StockIngestor  
from src.data_processing import DataProcessor
from src.train import ModelTrainer

# --- PAGE CONFIG ---
st.set_page_config(page_title="AlphaSignal: AI-Powered Stock Analyst", page_icon="📈")
st.title("AlphaSignal: AI-Powered Stock Analyst")
st.markdown("---")

# --- MEMORY OPTIMIZATION: LOAD MODELS ONCE ---
@st.cache_resource
def get_sentiment_agent():
    """
    Loads the FinBERT model once and keeps it in cache.
    This prevents running out of memory.
    """
    return SentimentAgent()

# --- SIDEBAR: CONFIGURATION ---
st.sidebar.header("1. Select Stock")
ticker = st.sidebar.text_input("Enter Ticker (e.g., TSLA, NVDA)", value="GOOGL").upper()

# --- SIDEBAR: TRAINING PIPELINE ---
st.sidebar.markdown("---")
st.sidebar.header("2. Model Manager")
st.sidebar.info(f"Current Target: **{ticker}**")

# The "Magic Button" to automate the backend work
if st.sidebar.button(f"Train New AI for {ticker}"):
    status_text = st.sidebar.empty()
    progress_bar = st.sidebar.progress(0)
    
    try:
        # Step 1: Ingestion
        status_text.text("1/3: 📥 Downloading Data from Yahoo...")
        ingestor = StockIngestor(tickers=[ticker])  
        
        try:
            ingestor.download_data(ticker)
        except TypeError:
            ingestor.download_data()
            
        progress_bar.progress(33)
        
        # Step 2: Processing
        status_text.text("2/3: ⚙️ Processing & Scaling Data...")
        processor = DataProcessor()
        processor.process_ticker(ticker)
        progress_bar.progress(66)
        
        # Step 3: Training
        status_text.text("3/3: 🧠 Training LSTM Brain...")
        trainer = ModelTrainer(ticker=ticker)
        
        # --- THE TELEMETRY UPGRADE ---
        progress_bar = st.sidebar.progress(0) # Reset progress for the epoch loop
        metrics_text = st.sidebar.empty()
        chart_placeholder = st.sidebar.empty()
        
        # Create an empty dataframe to hold our live chart data
        loss_history = pd.DataFrame(columns=['Train Loss', 'Val Loss'])

        # Loop through the generator to get live updates
        for epoch, total_epochs, t_loss, v_loss in trainer.train():
            
            # 1. Update the progress bar
            progress_bar.progress(epoch / total_epochs)
            
            # 2. Update the text metrics
            metrics_text.markdown(f"**Epoch:** {epoch}/{total_epochs} | **Loss:** {t_loss:.5f}")
            
            # 3. Update the live chart
            loss_history.loc[epoch] = [t_loss, v_loss]
            chart_placeholder.line_chart(loss_history)
        # -----------------------------
        
        status_text.text("✅ READY! Model Trained.")
        time.sleep(1)
        
        # --- THE UX UPGRADE ---
        st.session_state['auto_generate'] = True 
        # ----------------------
        
        st.rerun()
        
    except Exception as e:
        st.sidebar.error(f"Training Failed: {e}")

# --- MAIN DASHBOARD: REPORT GENERATION ---
run_btn = st.sidebar.button("Generate Alpha Report")

# Initialize variables
quant_report = None
sent_result = None
last_price = 0.0
predicted_price = 0.0
delta_pct = 0.0
quant_color = "gray"
sent_signal = "NEUTRAL"
sent_score = 0

# --- THE UX UPGRADE ---
# Check if button clicked OR auto-generate flag is active
if run_btn or st.session_state.get('auto_generate', False):
    
    # Immediately turn off the flag so it doesn't loop infinitely
    if 'auto_generate' in st.session_state:
        st.session_state['auto_generate'] = False
# ----------------------

    # 1. QUANT MODEL (LSTM)
    with st.spinner(f"🤖 Consulting the Quant Brain (LSTM)..."):
        try:
            # We initialize this fresh because it's light and depends on the specific ticker
            predictor = StockPredictor(ticker)
            last_price, predicted_price = predictor.predict_next_day()
            
            delta = predicted_price - last_price
            delta_pct = (delta / last_price) * 100
            quant_color = "green" if delta > 0 else "red"
            
            quant_report = {
                "current": last_price,
                "predicted": predicted_price,
                "delta_pct": delta_pct
            }
        except FileNotFoundError:
            st.error(f"⚠️ No model found for {ticker}!")
            st.warning(f"👉 Please click 'Train New AI for {ticker}' in the sidebar first.")
            st.stop()
        except Exception as e:
            st.error(f"Quant Error: {e}")

    # 2. QUAL MODEL (FinBERT)
    with st.spinner(f"📰 Consulting the Analyst Brain (FinBERT)..."):
        try:
            # OPTIMIZED: Use the cached agent instead of creating a new one
            sent_agent = get_sentiment_agent()
            
            # Explicitly clear memory before running heavy inference
            gc.collect() 
            
            sent_result = sent_agent.get_sentiment(ticker)
            sent_score = sent_result['score']
            sent_signal = sent_result['signal']
        except Exception as e:
            st.error(f"Sentiment Error: {e}")

# --- THE UX UPGRADE: SESSION STATE LOCK ---

# 1. SAVE: If we just generated fresh data, pack it into the session state
if quant_report and sent_result:
    st.session_state['report_data'] = {
        'ticker': ticker,
        'quant_report': quant_report,
        'sent_result': sent_result,
        'last_price': last_price,
        'predicted_price': predicted_price,
        'delta_pct': delta_pct,
        'quant_color': quant_color,
        'sent_signal': sent_signal,
        'sent_score': sent_score
    }

# 2. RESTORE: If the page reruns, unpack the saved data (only if the ticker matches!)
if 'report_data' in st.session_state and st.session_state['report_data']['ticker'] == ticker:
    saved = st.session_state['report_data']
    quant_report = saved['quant_report']
    sent_result = saved['sent_result']
    last_price = saved['last_price']
    predicted_price = saved['predicted_price']
    delta_pct = saved['delta_pct']
    quant_color = saved['quant_color']
    sent_signal = saved['sent_signal']
    sent_score = saved['sent_score']

# ------------------------------------------

# --- DISPLAY RESULTS ---
if quant_report and sent_result:
        # Row 1: KPI Cards
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Current Price", f"${last_price:.2f}")
        with col2:
            st.metric("AI Price Target (24h)", f"${predicted_price:.2f}", f"{delta_pct:.2f}%")
        with col3:
            st.metric("Market Sentiment", sent_signal, f"Score: {sent_score}")

        st.markdown("---")

        # Row 2: Charts & News
        col_chart, col_news = st.columns([2, 1])
        
        with col_chart:
            st.subheader("📉 Technical Projection")
            fig = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = predicted_price,
                title = {'text': f"Target for {ticker}"},
                delta = {'reference': last_price},
                gauge = {
                    'axis': {'range': [last_price * 0.85, last_price * 1.15]},
                    'bar': {'color': quant_color},
                    'steps': [
                        {'range': [last_price * 0.85, last_price], 'color': "lightgray"},
                        {'range': [last_price, last_price * 1.15], 'color': "gray"}],
                }))
            st.plotly_chart(fig, use_container_width=True)
            
            # Final Verdict
            is_bullish = (delta_pct > 0) and (sent_score > 0)
            is_bearish = (delta_pct < 0) and (sent_score < 0)
            
            if is_bullish:
                st.success("### ✅ VERDICT: STRONG BUY")
                st.write("Both Technicals and Fundamentals align positively.")
            elif is_bearish:
                st.error("### 🛑 VERDICT: STRONG SELL")
                st.write("Both Technicals and Fundamentals align negatively.")
            else:
                st.warning("### ⚠️ VERDICT: MIXED SIGNALS")
                st.write("Models disagree. Proceed with caution.")

        with col_news:
            st.subheader("Recent Headlines")
            for i, head in enumerate(sent_result['headlines']):
                st.info(f"{i+1}. {head}")

        # --- VERIFICATION LAYER (Restored!) ---
        st.markdown("---")
        with st.expander("🔍 VERIFY: Show Raw Data (Debug Mode)"):
            
            # 1. Price Verification
            st.write("### 1. Raw Price Data (Last 5 Days)")
            try:
                # Fetch small sample to prove we are looking at real data
                raw_df = yf.download(ticker, period="5d", progress=False)
                st.dataframe(raw_df.tail())
            except:
                st.write("Could not fetch raw table.")

            # 2. Sentiment Verification
            st.write("### 2. Sentiment Breakdown")
            st.write("This is the raw JSON data the AI generated from the news:")
            st.json(sent_result)

else:
    st.info("👈 Enter a ticker (like NVDA) and generate a report. If it's a new stock, train the model first!")