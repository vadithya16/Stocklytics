import yfinance as yf 
import streamlit as st  
import pandas as pd  
import numpy as np  
import google.generativeai as genai  
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import os  
from dotenv import load_dotenv  
import requests
from bs4 import BeautifulSoup
import logging
import re
import time
import datetime
import warnings
import plotly.graph_objects as go
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# Configure logging to terminal only
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load API keys and configuration from environment file
load_dotenv()  # This reads the .env file in the project folder
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")  # Get Google AI API key
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")  # Get News API key for fetching news

# Set up Google AI (Gemini) for market analysis
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
else:
    warnings.warn("GEMINI_API_KEY not found in .env file.")

# Initialize the latest Gemini AI model for generating market insights
model = genai.GenerativeModel('models/gemini-2.0-flash')

def load_data(stock_symbol):
    """
    Download historical stock data from Yahoo Finance with enhanced error handling
    """
    try:
        today = pd.Timestamp.today().strftime("%Y-%m-%d")

        symbol_mapping = {
            'ICICIBANK.BSE': 'ICICIBANK.NS',  
            'HDFCBANK.BSE': 'HDFCBANK.NS',   
            'SBIN.BSE': 'SBIN.NS',           
            'TCS.BSE': 'TCS.NS',     
            'INFY.BSE': 'INFY.NS',          
        }
        
        # Check if we need to map the symbol
        original_symbol = stock_symbol
        if stock_symbol in symbol_mapping:
            stock_symbol = symbol_mapping[stock_symbol]
            logger.info(f"Mapping {original_symbol} to {stock_symbol} for better data availability")
        
        try:
            data = yf.download(stock_symbol, start="2010-01-01", end=today, progress=False)
        except Exception as e1:
            logger.warning(f"First attempt failed for {stock_symbol}: {str(e1)}")
            try:
                start_date = (pd.Timestamp.today() - pd.DateOffset(years=5)).strftime("%Y-%m-%d")
                data = yf.download(stock_symbol, start=start_date, end=today, progress=False)
            except Exception as e2:
                logger.warning(f"Second attempt failed for {stock_symbol}: {str(e2)}")
                start_date = (pd.Timestamp.today() - pd.DateOffset(years=2)).strftime("%Y-%m-%d")
                data = yf.download(stock_symbol, start=start_date, end=today, progress=False)
        
        # If BSE symbol failed, try NSE equivalent
        if (data is None or data.empty) and original_symbol.endswith('.BSE'):
            nse_symbol = original_symbol.replace('.BSE', '.NS')
            logger.info(f"BSE data unavailable for {original_symbol}, trying NSE equivalent: {nse_symbol}")
            try:
                data = yf.download(nse_symbol, start="2010-01-01", end=today, progress=False)
                if data is not None and not data.empty:
                    logger.info(f"Successfully retrieved data using NSE symbol: {nse_symbol}")
            except Exception as e:
                logger.warning(f"NSE fallback also failed for {nse_symbol}: {str(e)}")
        
        if data is None or data.empty:
            logger.error(f"No data retrieved for {original_symbol} (tried {stock_symbol})")
            return None
            
        # Handle multi-level column names
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = [' '.join([str(i) for i in col if i]).strip() for col in data.columns.values]
            for col in data.columns:
                if col.startswith('Close'):
                    data.rename(columns={col: 'Close'}, inplace=True)
                    
        if 'Close' not in data.columns:
            logger.error(f"Close column not found for {stock_symbol}")
            return None
            
        data['Date'] = data.index
        logger.info(f"Successfully loaded {len(data)} days of data for {stock_symbol}")
        return data
        
    except Exception as e:
        logger.error(f"Error loading data for {stock_symbol}: {str(e)}")
        return None

def scrape_stock_price(symbol):
    """
    Web scrape stock price from NSE/BSE websites as fallback method
    """
    try:
        nse_url = f"https://www.nseindia.com/get-quotes/equity?symbol={symbol}"
        
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
        }
        
        session = requests.Session()
        session.headers.update(headers)

        try:
            session.get("https://www.nseindia.com/", timeout=5)
        except:
            pass
        
        try:
            response = session.get(nse_url, timeout=8)
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, 'html.parser')
                
                price_element = soup.find('span', {'id': 'lastPrice'}) or soup.find('div', class_='quoteLtp')
                if price_element:
                    price_text = price_element.text.strip().replace(',', '').replace('₹', '')
                    try:
                        price = float(price_text)
                        return {
                            'symbol': symbol,
                            'companyName': symbol,
                            'lastPrice': price,
                            'change': 0.0,
                            'pChange': 0.0,
                            'dayHigh': price,
                            'dayLow': price,
                            'open': price,
                            'previousClose': price
                        }
                    except ValueError:
                        pass
        except Exception as e:
            logger.warning(f"NSE scraping failed for {symbol}: {str(e)}")
        
        mc_url = f"https://www.moneycontrol.com/india/stockpricequote/{symbol}"
        try:
            response = requests.get(mc_url, headers=headers, timeout=8)
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, 'html.parser')
                
                price_element = soup.find('div', class_='inprice1') or soup.find('span', class_='span_price_wrap')
                if price_element:
                    price_text = price_element.text.strip().replace(',', '').replace('₹', '').replace('Rs ', '')
                    try:
                        price = float(price_text)
                        return {
                            'symbol': symbol,
                            'companyName': symbol,
                            'lastPrice': price,
                            'change': 0.0,
                            'pChange': 0.0,
                            'dayHigh': price,
                            'dayLow': price,
                            'open': price,
                            'previousClose': price
                        }
                    except ValueError:
                        pass
        except Exception as e:
            logger.warning(f"MoneyControl scraping failed for {symbol}: {str(e)}")
        
        return None
        
    except Exception as e:
        logger.error(f"Web scraping failed for {symbol}: {str(e)}")
        return None

def get_realtime_stock_data(symbol):
    """
    Get real-time stock data with improved fallback mechanisms and BSE handling
    """
    try:
        clean_symbol = symbol.upper().replace('.NS', '').replace('.BSE', '')
        
        # Primary symbols mapping - prefer NSE for major stocks
        primary_exchange = {
            'ICICIBANK': 'NS',
            'HDFCBANK': 'NS', 
            'SBIN': 'NS',
            'TCS': 'NS',
            'INFY': 'NS',
            'RELIANCE': 'NS',
            'WIPRO': 'NS',
            'AXISBANK': 'NS',
            'KOTAKBANK': 'NS'
        }
        
        # Try yfinance first with primary exchange
        logger.info(f"Getting stock data for {symbol} via yfinance")
        
        # Determine which exchange to try first
        preferred_exchange = primary_exchange.get(clean_symbol, 'NS')
        ticker_symbol = f"{clean_symbol}.{preferred_exchange}"
        
        try:
            stock = yf.Ticker(ticker_symbol)
            # Use faster method to get current price
            hist = stock.history(period="1d", interval="1m")
            if not hist.empty:
                current_price = hist['Close'].iloc[-1]
                prev_close = hist['Close'].iloc[0] if len(hist) > 1 else current_price
                change = current_price - prev_close
                pchange = (change / prev_close * 100) if prev_close != 0 else 0
                
                return {
                    'symbol': clean_symbol,
                    'companyName': clean_symbol,
                    'lastPrice': float(current_price),
                    'change': float(change),
                    'pChange': float(pchange),
                    'dayHigh': float(hist['High'].max()),
                    'dayLow': float(hist['Low'].min()),
                    'open': float(hist['Open'].iloc[0]),
                    'previousClose': float(prev_close)
                }
        except Exception as e:
            logger.warning(f"Primary exchange {preferred_exchange} failed for {ticker_symbol}: {str(e)}")
        
        # Try alternative exchange if primary failed
        alt_exchange = 'BSE' if preferred_exchange == 'NS' else 'NS'
        ticker_symbol = f"{clean_symbol}.{alt_exchange}"
        
        try:
            stock = yf.Ticker(ticker_symbol)
            hist = stock.history(period="1d")
            if not hist.empty:
                current_price = hist['Close'].iloc[-1]
                prev_close = hist['Close'].iloc[0] if len(hist) > 1 else current_price
                change = current_price - prev_close
                pchange = (change / prev_close * 100) if prev_close != 0 else 0
                
                logger.info(f"Using alternative exchange {alt_exchange} for {clean_symbol}")
                return {
                    'symbol': clean_symbol,
                    'companyName': clean_symbol,
                    'lastPrice': float(current_price),
                    'change': float(change),
                    'pChange': float(pchange),
                    'dayHigh': float(hist['High'].max()),
                    'dayLow': float(hist['Low'].min()),
                    'open': float(hist['Open'].iloc[0]),
                    'previousClose': float(prev_close)
                }
        except Exception as e:
            logger.warning(f"Alternative exchange {alt_exchange} also failed for {ticker_symbol}: {str(e)}")
        
        # Fallback to web scraping if yfinance fails
        logger.info(f"Trying web scraping for {clean_symbol} as fallback")
        scraped_data = scrape_stock_price(clean_symbol)
        if scraped_data:
            return scraped_data
        
        return None
        
    except Exception as e:
        logger.error(f"Error getting stock data for {symbol}: {str(e)}")
        return None

def fetch_news(company, api_key=NEWSAPI_KEY, symbol=None):
    """
    Fetch news with better error handling for network issues
    """
    if not api_key:
        return ["NewsAPI key not set. Please add NEWSAPI_KEY to your .env file."]
    
    try:
        # Simplified query to avoid complex requests
        if company.strip().lower() in ["news", "recent news", "headlines", "market"]:
            query = "Indian stock market"
        else:
            query = f'{company} stock India'
        
        # Use fewer domains to reduce complexity
        domains = "economictimes.indiatimes.com,moneycontrol.com"
        
        url = f"https://newsapi.org/v2/everything?q={query}&language=en&sortBy=publishedAt&pageSize=5&domains={domains}&apiKey={api_key}"
        
        # Use shorter timeout and retry logic
        for attempt in range(2):
            try:
                resp = requests.get(url, timeout=5)
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("status") == "ok":
                        articles = data.get("articles", [])
                        if articles:
                            formatted = []
                            for a in articles[:3]:  # Limit to 3 articles
                                title = a.get('title', 'No title').replace('<', '&lt;').replace('>', '&gt;')
                                source = a.get('source', {}).get('name', 'Unknown source')
                                url_link = a.get('url', '#')
                                
                                formatted.append(
                                    f"<div style='background:#f8f9fa; border-left:4px solid #1976d2; padding:0.8rem 1.2rem; margin-bottom:1rem; border-radius:0.7rem;'>"
                                    f"<div style='font-weight:600; color:#1565c0; margin-bottom:0.3rem;'>{title}</div>"
                                    f"<div style='font-size:0.9rem; color:#666; margin-bottom:0.5rem;'>{source}</div>"
                                    f"<a href='{url_link}' target='_blank' style='color:#1976d2;font-weight:500;text-decoration:none;'>📖 Read Article →</a>"
                                    f"</div>"
                                )
                            return formatted
                break
            except Exception as e:
                if attempt == 0:
                    time.sleep(1)
                continue
        
        return [f"📰 Unable to fetch news for **{company}** due to network issues. Please try again later."]
        
    except Exception as e:
        logger.error(f"News fetch error: {str(e)}")
        return [f"❌ News service temporarily unavailable. Please try again later."]

def extract_company_name(text):
    """
    Extract company name from user input text
    
    This function recognizes common company names and converts them
    to proper stock symbols for data retrieval.
    
    Args:
        text: User input text
        
    Returns:
        Company symbol or name
    """
    # Map common company name variations to their stock symbols
    company_mapping = {
        'hdfc bank': 'HDFCBANK',
        'hdfc': 'HDFCBANK',
        'sbi': 'SBIN',
        'state bank': 'SBIN',
        'icici bank': 'ICICIBANK',
        'icici': 'ICICIBANK',
        'axis bank': 'AXISBANK',
        'axis': 'AXISBANK',
        'kotak': 'KOTAKBANK',
        'kotak bank': 'KOTAKBANK',
        'reliance': 'RELIANCE',
        'tcs': 'TCS',
        'infosys': 'INFY',
        'wipro': 'WIPRO',
        'hcl tech': 'HCLTECH',
        'tech mahindra': 'TECHM',
        'bharti airtel': 'BHARTIARTL',
        'airtel': 'BHARTIARTL'
    }
    
    # Clean and normalize the input text
    text = text.lower().strip()
    
    # Check if the input matches any known company variations
    for key, value in company_mapping.items():
        if key in text:
            return value
    
    # Use regular expressions to find company names in text
    patterns = [
        r'(?:news|price|about|for|of|show|me)\s+([A-Za-z][A-Za-z0-9 &.-]{2,}?)(?:\s+(?:news|price|financials|stock|shares))?',
        r'\b([A-Z]{3,})\b',  # Find all-caps words (likely stock symbols)
        r'\b([A-Z][a-z]+(?:[A-Z][a-z]+)*)\b'  # Find CamelCase words
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            clean_match = match.strip().upper()
            # Skip common English words
            if clean_match not in ['NEWS', 'LATEST', 'RECENT', 'TELL', 'ME', 'ABOUT', 'SHOW', 'CURRENT', 'PRICE', 'WHAT', 'IS', 'THE', 'MARKET', 'TODAY', 'FINANCIALS', 'STOCK', 'SHARES']:
                # Check if it's a mapped company
                clean_lower = clean_match.lower()
                if clean_lower in company_mapping:
                    return company_mapping[clean_lower]
                return clean_match
    
    # Default to general market news if no specific company found
    return "market"

def fmt2(val):
    """
    Format a number to show 2 decimal places
    
    Args:
        val: Number to format
        
    Returns:
        Formatted string with 2 decimal places
    """
    try:
        return f"{float(val):.2f}"
    except Exception:
        return val

# Main Streamlit application setup
def app():
    """
    Main application function that sets up the Streamlit interface
    
    This creates the sidebar navigation and routes to different pages
    based on user selection.
    """
    # Configure the web page
    st.set_page_config(page_title="Stocklytics", layout="wide")
    
    # Create sidebar with navigation options
    with st.sidebar:
        st.markdown("""
        <div style='text-align: center; margin-bottom: 2rem;'>
            <div style='font-size: 2rem; font-weight: 800; color: #1976d2; margin-bottom: 0.5rem;'>📊 Stocklytics</div>
            <div style='font-size: 0.9rem; color: #666; font-weight: 500;'>AI-Powered Stock Market Analysis</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Navigation section
        st.markdown("### Navigation")
        page = st.radio(
            "Choose a feature:",
            ("Stock Prediction", "AI Chat"),
            key="nav_radio",
            help="Select between stock prediction analysis or chat with our AI assistant"
        )
          
        # Sample queries section for chat
        if "AI Chat" in page:
            # Removed "Try These Queries" section as requested
            pass
        
        # Market status indicator
        st.markdown("---")
        st.markdown("### Market Status")
        
        # Simple market status (you can enhance this with real-time data)
        import datetime
        now = datetime.datetime.now()
        if now.weekday() < 5 and 9 <= now.hour <= 15:  # Monday-Friday, 9 AM to 3 PM
            st.success("🟢 **Market Open** (9:15 AM - 3:30 PM)")
        else:
            st.info("🔴 **Market Closed**")
        
        # Footer with useful links
        st.markdown("---")
        st.markdown("### Useful Links")
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("[NSE](https://www.nseindia.com)", help="National Stock Exchange")
            st.markdown("[BSE](https://www.bseindia.com)", help="Bombay Stock Exchange")
        with col2:
            st.markdown("[SEBI](https://www.sebi.gov.in)", help="Securities & Exchange Board")
            st.markdown("[RBI](https://www.rbi.org.in)", help="Reserve Bank of India")
        
        # Disclaimer
        st.markdown("---")
        st.markdown("""
        <div style='font-size: 0.8rem; color: #888; text-align: center; padding: 0.5rem; background: #f8f9fa; border-radius: 0.5rem;'>
            ⚠️ <strong>Disclaimer:</strong><br>
            For educational purposes only.<br>
            Not financial advice.
        </div>
        """, unsafe_allow_html=True)
    
    # Route to appropriate page based on user selection - Fixed the routing logic
    if "Stock Prediction" in page:
        main_page(model)
    elif "AI Chat" in page:
        chat_page(model)

def get_stock_price(company):
    """
    Get real-time stock price information with web scraping
    """
    try:
        stock_data = get_realtime_stock_data(company)
        
        if stock_data and stock_data.get('lastPrice', 0) > 0:
            price = stock_data['lastPrice']
            change = stock_data.get('change', 0)
            pchange = stock_data.get('pChange', 0)
            company_name = stock_data.get('companyName', company)
            
            change_color = '#388e3c' if change >= 0 else '#d32f2f'
            
            return f"""<div style='background:#f8f9fa; padding:0.8rem; border-radius:0.7rem;'>
                <div style='font-size:1.1rem; margin-bottom:0.3rem;'><b>{company_name}</b></div>
                <div style='font-size:1.3rem; font-weight:600;'>₹{price:.2f}</div>
                <div style='font-size:0.95rem; color:{change_color};'>
                    {'+' if change >= 0 else ''}{change:.2f} ({'+' if pchange >= 0 else ''}{pchange:.2f}%) today
                </div>
            </div>"""
        
        return None
        
    except Exception as e:
        logger.error(f"Error getting stock price for {company}: {str(e)}")
        return None

def main_page(model):
    """
    Create the main stock prediction page with improved autocomplete stock input
    """
    try:
        # Stock selection interface
        exchange = st.radio("Select Exchange:", ["NSE", "BSE"], horizontal=True)
        
        # Stock input with autocomplete
        st.markdown("### 📈 Select Stock for Analysis")
        
        # Simple stock input without suggestions
        company_code = st.text_input(
            "Enter Stock Symbol", 
            placeholder="Type stock symbol (e.g., TCS, INFY, HDFCBANK, RELIANCE)",
            help="Enter Indian stock symbols for NSE/BSE listed companies",
            key="stock_input"
        )
        
        # Clear button positioned below the input field
        col1, col2, col3 = st.columns([1, 1, 2])
        with col1:
            if st.button("🗑️ Clear", key="clear_input", help="Clear the input field"):
                st.session_state.stock_input = ""
                st.rerun()
        
        # Simple validation
        final_company_code = company_code.upper().strip()
        
        if not final_company_code:
            st.info("💡 **Examples:** TCS, INFY, HDFCBANK, RELIANCE, SBIN, ICICIBANK")
            return
        
        # Add a button to proceed with analysis
        st.markdown("---")
        if st.button("🚀 **Start Analysis**", type="primary", use_container_width=True):
            suffix = ".NS" if exchange == "NSE" else ".BSE"
            stock_symbol = final_company_code + suffix
            
            # Store the analysis request
            st.session_state.analyze_stock = stock_symbol
            st.session_state.analyze_company_code = final_company_code
            st.rerun()
        
        # Check if analysis was requested
        if hasattr(st.session_state, 'analyze_stock'):
            stock_symbol = st.session_state.analyze_stock
            company_code_for_analysis = st.session_state.analyze_company_code
            
            # Clear the analysis request
            del st.session_state.analyze_stock
            del st.session_state.analyze_company_code
            
            # Load historical stock data with better error handling
            with st.spinner("Loading stock data..."):
                try:
                    data = load_data(stock_symbol)
                    if data is None:
                        st.error("Error Occurred")
                        return
                except Exception as e:
                    st.error("Error Occurred")
                    return

            # Get real-time data with fallback - moved earlier for better integration
            try:
                realtime_data = get_realtime_stock_data(company_code_for_analysis)
                if realtime_data and realtime_data.get('lastPrice'):
                    current_price = realtime_data['lastPrice']
                    live_data_available = True
                    logger.info(f"Using live price: ₹{current_price:.2f} for {company_code_for_analysis}")
                else:
                    current_price = float(data['Close'].iloc[-1])
                    live_data_available = False
                    logger.info(f"Using historical price: ₹{current_price:.2f} for {company_code_for_analysis}")
            except Exception as e:
                logger.warning(f"Real-time data failed: {str(e)}")
                current_price = float(data['Close'].iloc[-1])
                live_data_available = False
                realtime_data = None

            # Company Info with error handling
            try:
                stock = yf.Ticker(stock_symbol)
                info = stock.info
                name = info.get("shortName", stock_symbol)
                sector = info.get("sector", "-")
                website = info.get("website", "")
                logo_url = info.get("logo_url", "")
                market_cap = info.get("marketCap")
                description = info.get("longBusinessSummary", "-")
                market_cap_str = f"₹{market_cap/1e7:.2f} Cr" if market_cap else "-"
                
                def get_logo_url(logo_url, website):
                    if logo_url and logo_url.startswith("http"):
                        return logo_url
                    if website:
                        domain = website.replace("https://", "").replace("http://", "").split("/")[0]
                        return f"https://logo.clearbit.com/{domain}"
                    return "https://upload.wikimedia.org/wikipedia/commons/a/ac/No_image_available.svg"
                
                logo_final = get_logo_url(logo_url, website)
            except Exception as e:
                logger.error(f"Error getting company info: {str(e)}")
                name, sector, website, logo_final, market_cap_str, description = stock_symbol, "-", "", "https://upload.wikimedia.org/wikipedia/commons/a/ac/No_image_available.svg", "-", "Company information unavailable."

            # Display Company Info
            st.markdown(f"""
            <div style='background:#fff; border-radius:1.2rem; box-shadow:0 2px 8px #0001; padding:1.1rem 1.3rem; margin-bottom:1.1rem; border:1.2px solid #e3e6ea; width:100%;'>
                <div style='font-size:1.08rem; font-weight:500; color:#2c5364; margin-bottom:0.5rem;'>Company Info</div>
                <div style='font-size:1.01rem; color:#444; margin-bottom:0.3rem;'><b>Market Cap:</b> {market_cap_str}</div>
                <div style='font-size:1.01rem; color:#444; margin-bottom:0.3rem;'><b>Website:</b> <a href='{website}' target='_blank' style='color:#1a73e8;font-weight:bold;text-decoration:none;'>{website}</a></div>
                <div style='color:#444; background:#f8f9fa; border-radius:0.7rem; padding:0.6rem 1rem; font-size:1.01rem; margin-top:0.5rem; font-family:Segoe UI,Arial,sans-serif; text-align:justify;'>{description}</div>
            </div>
            """, unsafe_allow_html=True)

            # Data Preprocessing and Model Training with only progress indicators
            try:
                start_time = time.time()
                
                with st.spinner("Loading and preprocessing data..."):
                    # Enhance preprocessing with live price data (already fetched above)
                    data_scaled, scaler = preprocess_data(data, realtime_data, company_code_for_analysis)
                    time_step = 60
                    X, y = create_dataset(data_scaled, time_step)
                    
                    if len(data_scaled) < time_step:
                        st.error("Error Occurred")
                        return
                    
                    if len(X) == 0 or len(y) == 0:
                        st.error("Error Occurred")
                        return
                        
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

                with st.spinner("Training the LSTM model..."):
                    try:
                        model_lstm = train_model(
                            X_train, y_train,
                            epochs=20,
                            batch_size=32,
                            lstm_units=50,
                            dropout_rate=0.2,
                            optimizer='adam',
                            learning_rate=None
                        )
                    except Exception as e:
                        logger.error(f"Model training failed: {str(e)}")
                        st.error("Error Occurred")
                        return

                with st.spinner("Predicting stock prices..."):
                    try:
                        # Test predictions
                        y_test_pred = model_lstm.predict(X_test, verbose=0)
                        y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
                        y_test_predicted = scaler.inverse_transform(y_test_pred).flatten()
                        
                        mae = mean_absolute_error(y_test_actual, y_test_predicted)
                        r2 = r2_score(y_test_actual, y_test_predicted)
                        
                        # Next day prediction
                        last_sequence = data_scaled[-time_step:]
                        predicted_price = predict_next_day(model_lstm, last_sequence, scaler)
                        
                        if predicted_price is not None and len(predicted_price) > 0:
                            predicted_price_value = float(predicted_price[0][0])
                        else:
                            st.error("Error Occurred")
                            predicted_price_value = None
                            
                    except Exception as e:
                        logger.error(f"Prediction failed: {str(e)}")
                        st.error("Error Occurred")
                        return
                
                prediction_time = time.time() - start_time
                    
            except Exception as e:
                logger.error(f"Error in model training/prediction: {str(e)}")
                st.error("Error Occurred")
                return

            # Calculate 52-week high and low
            try:
                last_52_weeks = data.loc[data.index[-252:]]
                high_52wk = last_52_weeks['Close'].max()
                low_52wk = last_52_weeks['Close'].min()
            except Exception as e:
                logger.error(f"Error calculating 52-week data: {str(e)}")
                high_52wk, low_52wk = current_price, current_price

            # Display stats cards with real-time current price
            last_close = float(current_price)  # Use real-time price
            high_52wk = float(high_52wk)
            low_52wk = float(low_52wk)
            predicted_price_value = float(predicted_price_value) if predicted_price_value is not None else None

            st.markdown(f"""
            <div style='display:flex; gap:1.2rem; margin-bottom:1.2rem;'>
                <div style='background:#fff; border-radius:1.2rem; box-shadow:0 2px 8px #0001; padding:1.1rem 1.3rem; min-width:210px; display:flex; align-items:center;'>
                    <img src='{logo_final}' style='width:48px; height:48px; object-fit:contain; border-radius:0.7rem; background:#f1f3f6; border:1.2px solid #e3e6ea; margin-right:1rem;'>
                    <div>
                        <div style='font-size:1.08rem; font-weight:600; color:#2c5364;'>{name}</div>
                        <div style='font-size:0.98rem; color:#888;'>{sector}</div>
                    </div>
                </div>
                <div style='background:#fff; border-radius:1.2rem; box-shadow:0 2px 8px #0001; padding:1.1rem 1.3rem; min-width:150px; text-align:center;'>
                    <div style='font-size:0.98rem; color:#888; margin-bottom:0.3rem;'>Current Price</div>
                    <div style='font-size:1.35rem; font-weight:700; color:#1a237e;'>₹{fmt2(last_close)}</div>
                </div>
                <div style='background:linear-gradient(90deg,#e0eafc,#cfdef3); border-radius:1.2rem; box-shadow:0 2px 12px #0002; padding:1.1rem 1.3rem; min-width:180px; text-align:center;'>
                    <div style='font-size:0.98rem; color:#888; margin-bottom:0.3rem;'>Predicted Price</div>
                    <div style='font-size:1.35rem; font-weight:700; color:#1976d2;'>₹{fmt2(predicted_price_value) if predicted_price_value is not None else "-"}</div>
                </div>
                <div style='background:#fff; border-radius:1.2rem; box-shadow:0 2px 8px #0001; padding:1.1rem 1.3rem; min-width:150px; text-align:center;'>
                    <div style='font-size:0.98rem; color:#888; margin-bottom:0.3rem;'>52-Week High</div>
                    <div style='font-size:1.35rem; font-weight:700; color:#388e3c;'>₹{fmt2(high_52wk)}</div>
                </div>
                <div style='background:#fff; border-radius:1.2rem; box-shadow:0 2px 8px #0001; padding:1.1rem 1.3rem; min-width:150px; text-align:center;'>
                    <div style='font-size:0.98rem; color:#888; margin-bottom:0.3rem;'>52-Week Low</div>
                    <div style='font-size:1.35rem; font-weight:700; color:#d32f2f;'>₹{fmt2(low_52wk)}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # --- Stock Data Table ---
            st.markdown(f"""
            <div style='background:#fff; border-radius:1.2rem; box-shadow:0 2px 8px #0001; padding:1.1rem 1.3rem; margin-bottom:1.1rem; border:1.2px solid #e3e6ea;'>
                <div style='font-size:1.08rem; font-weight:500; color:#2c5364; margin-bottom:0.5rem;'>Stock Data for {stock_symbol}</div>
            </div>
            """, unsafe_allow_html=True)
            st.dataframe(data.tail(), use_container_width=True, hide_index=True)

            # --- Charts Row ---
            st.markdown("""
            <div style='display:flex; gap:1.2rem; margin-bottom:1.1rem;'>
                <div style='flex:1; background:#fff; border-radius:1.2rem; box-shadow:0 2px 8px #0001; padding:1.1rem 1.3rem; border:1.2px solid #e3e6ea;'>
                    <div style='font-size:1.08rem; font-weight:500; color:#2c5364; margin-bottom:0.5rem;'>Actual Close Price History</div>
                    <div id='chart1'></div>
                </div>
                <div style='flex:1; background:#fff; border-radius:1.2rem; box-shadow:0 2px 8px #0001; padding:1.1rem 1.3rem; border:1.2px solid #e3e6ea;'>
                    <div style='font-size:1.08rem; font-weight:500; color:#2c5364; margin-bottom:0.5rem;'>52-Week High/Low vs Close Price</div>
                    <div id='chart2'></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            chart_data = data[['Close']].tail(180)
            chart_52wk = data[['Close']].tail(252).copy()
            chart_52wk['52-Week High'] = high_52wk
            chart_52wk['52-Week Low'] = low_52wk
            col1, col2 = st.columns(2)
            with col1:
                st.line_chart(chart_data, use_container_width=True)
            with col2:
                st.line_chart(chart_52wk, use_container_width=True)

            # --- Market Analysis Card ---
            if predicted_price_value is not None:
                price_change = predicted_price_value - last_close
                price_change_pct = (price_change / last_close * 100) if last_close != 0 else 0
                
                analysis = f"""
**1. Technical Analysis:**  
The predicted next-day price (₹{fmt2(predicted_price_value)}) shows a {'positive' if price_change >= 0 else 'negative'} outlook with a {'+' if price_change >= 0 else ''}{price_change:.2f} ({'+' if price_change_pct >= 0 else ''}{price_change_pct:.2f}%) change from the current price (₹{fmt2(last_close)}). The current price is trading closer to the 52-week high (₹{fmt2(high_52wk)}) than the 52-week low (₹{fmt2(low_52wk)}), indicating the stock's position in its trading range.

**2. Market Sentiment:**  
{'Positive' if price_change >= 0 else 'Cautious'} sentiment indicated by the prediction model. News flow, analyst ratings, and broader market conditions significantly influence the overall sentiment.

**3. Risk Assessment:**  
The potential for price movements exists based on technical indicators. Consider market volatility and external factors when evaluating the prediction.

**4. Investment Recommendation:**  
For educational purposes only. Consider current market conditions and conduct thorough research before making investment decisions.
"""
                st.markdown("""
                <div style='background:#fff; border-radius:1.2rem; box-shadow:0 2px 8px #0001; padding:1.1rem 1.3rem; margin-bottom:1.1rem; border:1.2px solid #e3e6ea; width:100%;'>
                    <div style='font-size:1.08rem; font-weight:500; color:#2c5364; margin-bottom:0.5rem;'>Market Analysis</div>
                    <div style='font-size:1.01rem; color:#444; margin-top:0.5rem; font-family:Segoe UI,Arial,sans-serif;'>
                """, unsafe_allow_html=True)
                st.markdown(analysis, unsafe_allow_html=False)
                st.markdown("""
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Create chart_df after market analysis
                # Take only last 100 points for clearer visualization
                last_n = 100  # Show last 100 points for clarity
                y_actual = y_test_actual[-last_n:]
                y_pred = y_test_predicted[-last_n:]
                dates = pd.date_range(end=data.index[-1], periods=last_n)
                
                chart_df = pd.DataFrame({
                    'Date': dates,
                    'Actual': y_actual,
                    'Predicted': y_pred
                }).set_index('Date')

                # --- Actual vs Predicted Plot with Plotly ---
                st.markdown("""
                <div style='background:#fff; border-radius:1.2rem; box-shadow:0 2px 8px #0001; padding:1.1rem 1.3rem; margin-bottom:1.1rem; border:1.2px solid #e3e6ea;'>
                    <div style='font-size:1.08rem; font-weight:500; color:#2c5364; margin-bottom:0.5rem;'>Actual vs Predicted Close Price (Last 100 Days)</div>
                </div>
                """, unsafe_allow_html=True)

                try:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=chart_df.index,
                        y=chart_df['Actual'],
                        name='Actual Price',
                        line=dict(color='#388e3c', width=2),
                        hovertemplate='Date: %{x}<br>Actual Price: ₹%{y:.2f}<extra></extra>'
                    ))
                    fig.add_trace(go.Scatter(
                        x=chart_df.index,
                        y=chart_df['Predicted'],
                        name='Predicted Price',
                        line=dict(color='#1976d2', width=2, dash='dash'),
                        hovertemplate='Date: %{x}<br>Predicted Price: ₹%{y:.2f}<extra></extra>'
                    ))

                    fig.update_layout(
                        height=400,
                        hovermode='x unified',
                        hoverlabel=dict(bgcolor='white'),
                        margin=dict(l=0, r=0, t=20, b=0),
                        yaxis_title='Price (₹)',
                        xaxis_title='Date',
                        legend=dict(
                            yanchor="top",
                            y=0.99,
                            xanchor="left",
                            x=0.01
                        ),
                        yaxis=dict(
                            tickprefix='₹',
                            tickformat='.2f'
                        )
                    )
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    # Fallback to simpler line chart if plotly fails
                    st.line_chart(chart_df, use_container_width=True)

                # --- Model Accuracy Card ---
                if mae != 0 and r2 != 0:  # Only show if we have valid metrics
                    st.markdown(f"""
                    <div style='background:#fff; border-radius:1.2rem; box-shadow:0 2px 8px #0001; padding:1.1rem 1.3rem; margin-bottom:1.1rem; border:1.2px solid #e3e6ea;'>
                        <div style='font-size:1.08rem; font-weight:500; color:#2c5364; margin-bottom:0.5rem;'>Model Performance</div>
                        <div style='display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:1.2rem; margin-top:0.8rem;'>
                            <div>
                                <div style='font-size:1rem; color:#666; margin-bottom:0.3rem;'>Mean Absolute Error (MAE)</div>
                                <div style='font-size:1.25rem; font-weight:600; color:#1a237e;'>₹{mae:.2f}</div>
                            </div>
                            <div>
                                <div style='font-size:1rem; color:#666; margin-bottom:0.3rem;'>R-squared (R²)</div>
                                <div style='font-size:1.25rem; font-weight:600; color:#1a237e;'>{r2:.4f}</div>
                            </div>
                            <div>
                                <div style='font-size:1rem; color:#666; margin-bottom:0.3rem;'>Prediction Time</div>
                                <div style='font-size:1.25rem; font-weight:600; color:#1a237e;'>{prediction_time:.2f}s</div>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

    except Exception as e:
        logger.error(f"Error in main_page: {str(e)}")
        st.error("Error Occurred")

def chat_page(model):
    """
    Create the AI chat interface for stock market queries
    """
    # Add custom CSS for chat styling
    st.markdown("""
    <style>
    .suggestion-btn {
        background: #f1f3f6;
        padding: 0.4rem 0.8rem;
        border-radius: 1rem;
        font-size: 0.9rem;
        color: #1976d2;
        cursor: pointer;
        border: none;
        margin: 0.2rem;
    }
    .suggestion-btn:hover {
        background: #e3e6ea;
    }
    </style>
    """, unsafe_allow_html=True)

    # Display chat interface header with examples
    st.markdown("""
    <div style='background:#fff; border-radius:1.2rem; box-shadow:0 2px 8px #0001; padding:1.1rem 1.3rem; margin-bottom:1.1rem; border:1.2px solid #e3e6ea;'>
        <div style='font-size:1.08rem; font-weight:500; color:#2c5364; margin-bottom:0.5rem;'>AI Stock Chat</div>
        <div style='color:#666; margin-bottom:0.8rem;'>Ask anything about Indian stocks, finance, or markets.</div>
        <div style='font-size:0.95rem; color:#444;'>
            <b>Try asking about:</b>
            <ul style='margin:0.5rem 0;'>
                <li>Stock Prices (e.g., "What's the current price of TCS?")</li>
                <li>Company News (e.g., "Show me latest news for INFY")</li>
                <li>Financial Data (e.g., "Show me HDFC Bank financials")</li>
                <li>Market Analysis (e.g., "How is RELIANCE performing?")</li>
            </ul>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Set instructions for the AI assistant with current date and time
    current_datetime = datetime.datetime.now()
    current_date_str = current_datetime.strftime("%A, %B %d, %Y")
    current_time_str = current_datetime.strftime("%I:%M %p")
    
    # Check if market is open (weekdays 9:15 AM to 3:30 PM IST)
    market_status = "CLOSED"
    if current_datetime.weekday() < 5:  # Monday to Friday
        if 9 <= current_datetime.hour <= 15:
            if current_datetime.hour == 9 and current_datetime.minute >= 15:
                market_status = "OPEN"
            elif 10 <= current_datetime.hour <= 14:
                market_status = "OPEN"
            elif current_datetime.hour == 15 and current_datetime.minute <= 30:
                market_status = "OPEN"
    
    system_instruction = f"""
You are a financial assistant focused only on Indian stock markets (NSE, BSE, Indian companies, and related news).

IMPORTANT CONTEXT:
- Current Date: {current_date_str}
- Current Time: {current_time_str} (Indian Standard Time)
- Market Status: {market_status}
- You are operating in July 2025

Do not give direct buy, sell, or hold recommendations for any stock.
Instead, provide relevant information, analysis, and context (such as recent news, financials, analyst opinions, and market trends) to help users make their own informed decisions.
If the user asks about non-Indian markets, politely decline.
Always mention the current date and time when relevant to market discussions or trading hours.
"""

    # Initialize chat history and input state
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "chat_input" not in st.session_state:
        st.session_state.chat_input = ""

    # Display existing chat history
    chat_container = st.container()
    with chat_container:
        for sender, msg in st.session_state.chat_history:
            from html import escape
            if sender == "You":
                # Display user messages on the right side
                safe_msg = escape(msg)
                st.markdown(
                    f"""
                    <div style='display: flex; justify-content: flex-end; margin-bottom: 0.5rem;'>
                        <div style='background: #2c5364; color: #fff; padding: 0.7rem 1.2rem; border-radius: 1.2rem 1.2rem 0 1.2rem; max-width: 70%;'>
                            {safe_msg}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                # Skip displaying the system message to users
                if msg.strip().startswith("I will avoid giving any direct buy, sell, or hold recommendations"):
                    continue
                    
                # Display AI messages on the left side
                if msg.strip().startswith("<div"):
                    # If message is HTML (like news articles), render as HTML
                    st.markdown(msg, unsafe_allow_html=True)
                else:
                    # If message is plain text, display in chat bubble
                    safe_msg = escape(msg)
                    st.markdown(
                        f"""
                        <div style='display: flex; justify-content: flex-start; margin-bottom: 0.5rem;'>
                            <div style='background: #f1f3f6; color: #222; padding: 0.7rem 1.2rem; border-radius: 1.2rem 1.2rem 1.2rem 0; max-width: 70%;'>
                                {safe_msg}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    # Initialize additional state for proper input handling
    if "current_input" not in st.session_state:
        st.session_state.current_input = ""

    # Create chat input area
    st.markdown("<div style='height: 2rem'></div>", unsafe_allow_html=True)
    input_col, button_col = st.columns([5, 1])
    
    with input_col:
        user_input = st.text_input(
            "Your question:",
            value="",
            key=f"chat_input_{len(st.session_state.chat_history)}",
            placeholder="Try: 'What's the current price of TCS?' or 'Show me INFY news'",
            label_visibility="collapsed"
        )
    with button_col:
        send_clicked = st.button("Send", key="send_button")
    
    # Display disclaimer
    st.markdown(
        "<div style='margin-top:1.5rem; color: #888; font-size: 0.95rem; text-align: center;'>"
        "Disclaimer: This chat is for informational purposes only and does not constitute financial advice. Please consult a qualified financial advisor before making investment decisions."
        "</div>",
        unsafe_allow_html=True,
    )

    # Check if user clicked an example query from sidebar
    if hasattr(st.session_state, 'example_query'):
        # Auto-fill the input with the example query
        example_input = st.session_state.example_query
        # Clear the example query from session state
        del st.session_state.example_query
        
        # Add the example query to chat history and process it
        st.session_state.chat_history.append(("You", example_input))
        st.session_state.chat_history.append(("AI", "<div style='background:#f1f3f6; color:#888; padding:0.7rem 1.2rem; border-radius:1.2rem 1.2rem 1.2rem 0; max-width:70%; display:inline-block;'><i>AI is typing...</i></div>"))
        st.rerun()

    # Handle user input when Send button is clicked
    if send_clicked and user_input.strip():
        # Add user message to chat history
        if not (st.session_state.chat_history and st.session_state.chat_history[-1][0] == "You" and st.session_state.chat_history[-1][1] == user_input):
            st.session_state.chat_history.append(("You", user_input))
        
        # Add typing indicator to show AI is processing
        st.session_state.chat_history.append(("AI", "<div style='background:#f1f3f6; color:#888; padding:0.7rem 1.2rem; border-radius:1.2rem 1.2rem 1.2rem 0; max-width:70%; display:inline-block;'><i>AI is typing...</i></div>"))
        st.rerun()
        return

    # Process the user's query after page refresh
    if st.session_state.chat_history and st.session_state.chat_history[-1][1].find("AI is typing...") != -1:
        # Remove the typing indicator
        st.session_state.chat_history = st.session_state.chat_history[:-1]
        
        # Find the most recent user message
        user_input = ""
        for sender, msg in reversed(st.session_state.chat_history):
            if sender == "You":
                user_input = msg
                break
        
        try:
            # Build context from recent chat history (exclude HTML content and limit context)
            recent_history = st.session_state.chat_history[-6:] if len(st.session_state.chat_history) > 6 else st.session_state.chat_history
            
            # Filter out HTML content and only include meaningful conversation
            filtered_history = []
            for sender, msg in recent_history:
                if sender == "You":
                    filtered_history.append(f"{sender}: {msg}")
                elif sender == "AI" and not msg.startswith("<div") and len(msg) < 200:
                    filtered_history.append(f"{sender}: {msg}")
            
            # If this is a standalone question, don't include previous context
            standalone_keywords = ["brief", "explain", "what is", "tell me about", "history of", "overview of"]
            is_standalone = any(keyword in user_input.lower() for keyword in standalone_keywords)
            
            if is_standalone:
                chat_prompt = system_instruction + f"\n\nUser: {user_input}\nAI:"
            else:
                history_prompt = "\n".join(filtered_history[-4:])
                chat_prompt = system_instruction + "\n" + history_prompt + f"\nUser: {user_input}\nAI:"

            # Handle stock price queries
            if any(word in user_input.lower() for word in ["price", "current price", "stock price", "trading at", "what is", "current rate"]):
                company = extract_company_name(user_input)
                price_response = get_stock_price(company)
                if price_response:
                    st.session_state.chat_history.append(("AI", price_response))
                else:
                    st.session_state.chat_history.append(("AI", "Error Occurred"))
                st.rerun()
                return

            # Handle news queries
            elif any(word in user_input.lower() for word in ["news", "recent news", "headlines", "latest news"]):
                try:
                    company = extract_company_name(user_input)
                    
                    symbol = None
                    if company != "market" and company.lower() not in ["news", "recent news", "headlines", "latest news"]:
                        symbol_try = company.upper().replace(' ', '') + ".NS"
                        try:
                            stock = yf.Ticker(symbol_try)
                            info = stock.info
                            if info and info.get('regularMarketPrice') is not None:
                                symbol = symbol_try
                        except:
                            pass
                    
                    news_list = fetch_news(company, symbol=symbol)
                    for news_html in news_list:
                        st.session_state.chat_history.append(("AI", news_html))
                except Exception as e:
                    st.session_state.chat_history.append(("AI", "Error Occurred"))
                st.rerun()
                return
            
            # Handle financial data queries
            elif any(word in user_input.lower() for word in ["financials", "market cap", "p/e", "ratio", "dividend", "financial data"]):
                try:
                    company = extract_company_name(user_input)
                    symbol = company.upper().replace(' ', '') + ".NS"
                    
                    stock = yf.Ticker(symbol)
                    info = stock.info
                    
                    if not info or info.get('regularMarketPrice') is None:
                        symbol = company.upper().replace(' ', '') + ".BSE"
                        stock = yf.Ticker(symbol)
                        info = stock.info
                    
                    if info and info.get('regularMarketPrice'):
                        cap = info.get("marketCap")
                        pe = info.get("trailingPE")
                        div = info.get("dividendYield")
                        name = info.get("shortName", symbol)
                        
                        answer = f"**{name} ({symbol}) Key Financials:**\n\n"
                        if cap:
                            answer += f"📊 **Market Cap:** ₹{cap/1e7:.2f} Cr\n"
                        if pe:
                            answer += f"📈 **P/E Ratio:** {pe:.2f}\n"
                        if div:
                            div_percent = div * 100 if div < 1 else div
                            answer += f"💰 **Dividend Yield:** {div_percent:.2f}%\n"
                        
                        book_value = info.get("bookValue")
                        if book_value:
                            answer += f"📚 **Book Value:** ₹{book_value:.2f}\n"
                        
                        eps = info.get("trailingEps")
                        if eps:
                            answer += f"💹 **EPS (TTM):** ₹{eps:.2f}\n"
                            
                        if not any([cap, pe, div, book_value, eps]):
                            answer += "⚠️ Limited financial data available for this stock."
                    else:
                        answer = "Error Occurred"
                        
                except Exception as e:
                    answer = "Error Occurred"
                
                st.session_state.chat_history.append(("AI", answer))
                st.rerun()
                return
            
            # Handle general queries using Gemini AI
            else:
                try:
                    enhanced_prompt = chat_prompt + "\n\nIMPORTANT: Provide a direct, concise answer to the user's question. Do not repeat previous questions or conversations. Focus only on answering the current query."
                    response = model.generate_content(enhanced_prompt)
                    answer = response.text.strip()
                    st.session_state.chat_history.append(("AI", answer))
                except Exception as e:
                    st.session_state.chat_history.append(("AI", "Error Occurred"))
                st.rerun()
                return
                    
        except Exception as e:
            st.session_state.chat_history.append(("AI", "Error Occurred"))
            st.rerun()
            return

def augment_data_with_live_price(data, live_price_data, symbol):
    """
    Augment historical data with live price data for more accurate predictions
    """
    try:
        if live_price_data and live_price_data.get('lastPrice'):
            # Get today's date
            today = pd.Timestamp.now().strftime('%Y-%m-%d')
            
            # Check if today's data is already in the dataset
            latest_date = data.index[-1].strftime('%Y-%m-%d')
            
            if latest_date < today:
                # Create a new row with live data
                live_row = pd.DataFrame({
                    'Close': [live_price_data['lastPrice']],
                    'Open': [live_price_data.get('open', live_price_data['lastPrice'])],
                    'High': [live_price_data.get('dayHigh', live_price_data['lastPrice'])],
                    'Low': [live_price_data.get('dayLow', live_price_data['lastPrice'])],
                    'Volume': [0],  # Volume data might not be available from live feed
                    'Date': [pd.Timestamp.now()]
                }, index=[pd.Timestamp.now()])
                
                # Append live data to historical data
                data_with_live = pd.concat([data, live_row])
                
                logger.info(f"Added live price data for {symbol}: ₹{live_price_data['lastPrice']:.2f} (Date: {today})")
                return data_with_live
            else:
                # Update today's data with live price if it exists
                if latest_date == today:
                    data.iloc[-1, data.columns.get_loc('Close')] = live_price_data['lastPrice']
                    if 'open' in live_price_data:
                        data.iloc[-1, data.columns.get_loc('Open')] = live_price_data['open']
                    if 'dayHigh' in live_price_data:
                        data.iloc[-1, data.columns.get_loc('High')] = live_price_data['dayHigh']
                    if 'dayLow' in live_price_data:
                        data.iloc[-1, data.columns.get_loc('Low')] = live_price_data['dayLow']
                    
                    logger.info(f"Updated today's data with live price for {symbol}: ₹{live_price_data['lastPrice']:.2f}")
                
                return data
                
    except Exception as e:
        logger.warning(f"Failed to augment data with live price for {symbol}: {str(e)}")
        return data
    
    return data

def preprocess_data(data, live_price_data=None, symbol=None):
    """
    Prepare the stock data for machine learning with optional live price integration
    """
    # Augment data with live price if available
    if live_price_data and symbol:
        data = augment_data_with_live_price(data, live_price_data, symbol)
    
    # We only need the closing price for prediction
    data = data[['Close']]
    
    # Scale data to range 0-1 (neural networks work better with normalized data)
    scaler = MinMaxScaler(feature_range=(0, 1))
    data_scaled = scaler.fit_transform(data)
    
    return data_scaled, scaler

def create_dataset(data_scaled, time_step=60):
    """
    Create training datasets for the LSTM neural network
    """
    X, y = [], []  # Features and targets
    
    # Create sequences: use 60 days to predict the 61st day
    for i in range(time_step, len(data_scaled)):
        X.append(data_scaled[i-time_step:i, 0])  # Previous 60 days
        y.append(data_scaled[i, 0])  # The day we want to predict
        
    # Convert to numpy arrays and reshape for LSTM input
    X = np.array(X)
    y = np.array(y)
    X = X.reshape(X.shape[0], X.shape[1], 1)  # LSTM expects 3D input
    
    return X, y

def train_model(X_train, y_train, epochs=20, batch_size=32, lstm_units=50, dropout_rate=0.2, optimizer='adam', learning_rate=None):
    """
    Build and train the LSTM neural network model
    """
    from tensorflow.keras.optimizers import Adam, RMSprop
    
    # Build the neural network architecture
    model = Sequential()
    
    # First LSTM layer (returns sequences for the next layer)
    model.add(LSTM(lstm_units, return_sequences=True, input_shape=(X_train.shape[1], 1)))
    model.add(Dropout(dropout_rate))  # Prevent overfitting
    
    # Second LSTM layer (doesn't return sequences)
    model.add(LSTM(lstm_units))
    model.add(Dropout(dropout_rate))  # Prevent overfitting
    
    # Output layer (predicts single price value)
    model.add(Dense(1))
    
    # Choose optimizer (algorithm that updates model weights)
    if optimizer == 'adam':
        opt = Adam(learning_rate=learning_rate) if learning_rate else Adam()
    elif optimizer == 'rmsprop':
        opt = RMSprop(learning_rate=learning_rate) if learning_rate else RMSprop()
    else:
        opt = optimizer
        
    # Configure the model for training
    model.compile(optimizer=opt, loss='mean_squared_error')
    
    # Train the model on our data
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)
    
    return model

def predict_next_day(model, last_sequence, scaler):
    """
    Use the trained model to predict tomorrow's stock price
    """
    try:
        # Reshape data for model input (model expects specific shape)
        last_sequence = np.array(last_sequence).reshape(1, -1, 1)
        
        # Get prediction from model (will be normalized between 0-1)
        prediction = model.predict(last_sequence)
        prediction = prediction.reshape(-1, 1)
        
        # Convert normalized prediction back to actual stock price
        return scaler.inverse_transform(prediction)
        
    except Exception as e:
        logger.error(f"Error in prediction: {e}")
        return None

if __name__ == "__main__":
    app()