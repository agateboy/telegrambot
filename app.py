from flask import Flask, render_template_string, request, redirect, url_for, flash
from telethon.sync import TelegramClient
from apscheduler.schedulers.background import BackgroundScheduler
import asyncio
import ccxt
import yfinance as yf  # Library untuk saham
import datetime
import pandas as pd
import pandas_ta as ta
import joblib
import numpy as np
import os

app = Flask(__name__)
app.secret_key = 'rahasia_ultimate_trader'

# --- 1. KONFIGURASI TELEGRAM ---
API_ID = '32175614'
API_HASH = 'cc08a1b88e8c2bbcecc8c426cc7026fa'
SESSION_NAME = 'session_admin'
GROUP_LINK = 'https://t.me/+_U-f4K-VQrhiNTk1'

# --- 2. KONFIGURASI ASET (BTC & BBCA) ---
# Di sini kita daftarkan semua aset yang mau ditradingkan
ASSETS_CONFIG = {
    'BTC/USDT': {
        'type': 'crypto',
        'symbol': 'BTC/USDT',
        'timeframe': '1h',
        'model_file': 'best_model_btc_wide.pkl', # Model Crypto Wide Mode
        'atr_period': 48,  # Sesuai training crypto terakhir
        'risk_default': {'multiplier': 1.5, 'reward_ratio': 2.0}
    },
    'BBCA.JK': {
        'type': 'stock',
        'symbol': 'BBCA.JK', # Kode Yahoo Finance
        'timeframe': '1d',
        'model_file': 'best_model_saham_bbca.pkl', # Model Saham
        'atr_period': 48,  # Sesuai training saham terakhir
        'risk_default': {'multiplier': 1.0, 'reward_ratio': 2.0}
    }
}

# Inisialisasi Exchange Crypto
EXCHANGE_CRYPTO = ccxt.binance({'enableRateLimit': True})

# --- 3. GLOBAL STATE (PENYIMPANAN MEMORY) ---
# Struktur: {'BTC/USDT': {data...}, 'BBCA.JK': {data...}}
market_state = {} 
loaded_models = {} # Tempat simpan model AI

# Inisialisasi State Awal
for symbol in ASSETS_CONFIG:
    market_state[symbol] = {
        'price': 0,
        'prob': 0,
        'signal': 'WAITING...',
        'candle_time': 'N/A',
        'in_position': False,
        'tp': 0,
        'sl': 0,
        'threshold': 55.0, # Default
        'risk_config': ASSETS_CONFIG[symbol]['risk_default']
    }

bot_logs = ["System Started. Loading Multi-Asset Models..."]

# --- 4. FUNGSI LOAD MODELS ---
def load_all_models():
    print("🧠 Memuat Model AI...")
    for symbol, config in ASSETS_CONFIG.items():
        fname = config['model_file']
        if os.path.exists(fname):
            try:
                data_pack = joblib.load(fname)
                if isinstance(data_pack, dict):
                    loaded_models[symbol] = {
                        'model': data_pack['model'],
                        'features': data_pack['features'],
                        'threshold': data_pack['threshold'] * 100,
                        'risk_config': data_pack.get('risk_config', config['risk_default'])
                    }
                    # Update state awal dengan config dari model
                    market_state[symbol]['threshold'] = loaded_models[symbol]['threshold']
                    market_state[symbol]['risk_config'] = loaded_models[symbol]['risk_config']
                    print(f"✅ {symbol}: Model Loaded (Thres: {market_state[symbol]['threshold']}%)")
                else:
                    print(f"⚠️ {symbol}: Format model lama.")
            except Exception as e:
                print(f"❌ {symbol}: Error load model - {e}")
        else:
            print(f"⚠️ {symbol}: File {fname} tidak ditemukan.")

load_all_models()

# --- 5. TEMPLATE HTML (MULTI-CARD DASHBOARD) ---
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>AI Multi-Asset Commander</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        .prob-high { color: #198754; font-weight: bold; font-size: 1.8rem; }
        .prob-low { color: #dc3545; font-weight: bold; font-size: 1.8rem; }
        .price-tag { font-family: monospace; font-weight: bold; color: #0d6efd; font-size: 2rem; }
        .log-box { font-family: 'Courier New', monospace; font-size: 0.9em; }
        .progress-bar-refresh {
            height: 4px; background-color: #0d6efd; width: 0%;
            transition: width 1s linear; position: fixed; top: 0; left: 0; z-index: 9999;
        }
        .asset-card { transition: transform 0.2s; }
        .asset-card:hover { transform: translateY(-5px); }
    </style>
</head>
<body class="bg-light container-fluid p-4">
    <div id="refresh-bar" class="progress-bar-refresh"></div>

    <div class="row mb-4">
        <div class="col-12 text-center">
            <h2>🤖 AI Multi-Asset Commander</h2>
            <span class="badge bg-dark">Crypto & Stocks Enabled</span>
            <span class="badge bg-success">Status: ACTIVE</span>
        </div>
    </div>

    <!-- FLASH MESSAGES -->
    {% with messages = get_flashed_messages(with_categories=true) %}
      {% if messages %}
        <div class="row justify-content-center">
            <div class="col-md-6">
            {% for category, message in messages %}
              <div class="alert alert-{{ category }}">{{ message }}</div>
            {% endfor %}
            </div>
        </div>
      {% endif %}
    {% endwith %}

    <!-- ASSET CARDS LOOP -->
    <div class="row justify-content-center">
        {% for symbol, data in state.items() %}
        <div class="col-md-5 mb-4">
            <div class="card shadow-sm asset-card border-{{ 'warning' if data.in_position else 'primary' }}">
                <div class="card-header {{ 'bg-warning text-dark' if data.in_position else 'bg-primary text-white' }} d-flex justify-content-between align-items-center">
                    <h5 class="m-0 fw-bold">{{ symbol }}</h5>
                    <span class="badge bg-light text-dark">{{ configs[symbol]['timeframe'] }} | ATR {{ configs[symbol]['atr_period'] }}</span>
                </div>
                <div class="card-body text-center">
                    <h6 class="text-muted">CURRENT PRICE</h6>
                    <div class="price-tag mb-2">
                        {% if configs[symbol]['type'] == 'crypto' %}${% else %}Rp {% endif %}
                        {{ "{:,.2f}".format(data.price) }}
                    </div>
                    <div class="small text-muted mb-3">Data: {{ data.candle_time }}</div>

                    {% if data.in_position %}
                        <div class="alert alert-light border-warning">
                            <strong>🛡️ HOLDING POSITION</strong><br>
                            TP: {{ "{:,.2f}".format(data.tp) }} | SL: {{ "{:,.2f}".format(data.sl) }}
                        </div>
                    {% else %}
                        <div class="row">
                            <div class="col border-end">
                                <small class="text-muted d-block">AI Confidence</small>
                                <span class="{{ 'prob-high' if data.prob >= data.threshold else 'prob-low' }}">
                                    {{ data.prob }}%
                                </span>
                                <div class="small text-muted">Thres: {{ data.threshold }}%</div>
                            </div>
                            <div class="col">
                                <small class="text-muted d-block">Action</small>
                                <span class="h3 {{ 'text-success' if 'BUY' in data.signal else 'text-secondary' }}">
                                    {{ data.signal }}
                                </span>
                            </div>
                        </div>
                    {% endif %}
                </div>
                <div class="card-footer text-muted small text-center">
                    Strategy: SL {{ data.risk_config.multiplier }}x ATR | RR 1:{{ data.risk_config.reward_ratio }}
                </div>
            </div>
        </div>
        {% endfor %}
    </div>

    <!-- LOGS & CONTROL -->
    <div class="row justify-content-center">
        <div class="col-md-10">
            <div class="card mb-4">
                <div class="card-header bg-secondary text-white">📜 Live Activity Log</div>
                <div class="card-body bg-dark text-white log-box" style="height: 200px; overflow-y: scroll;">
                    {% for log in logs %}
                        <div class="border-bottom border-secondary py-1">> {{ log }}</div>
                    {% endfor %}
                </div>
            </div>

            <div class="card p-3 shadow-sm">
                <div class="d-flex gap-2">
                    <form action="/check-now" method="POST">
                        <button type="submit" class="btn btn-warning fw-bold">⚡ Force Check All</button>
                    </form>
                    <form action="/send-message" method="POST" class="d-flex gap-2 flex-grow-1">
                        <input type="text" name="message" class="form-control" placeholder="Broadcast manual ke Telegram..." required>
                        <button type="submit" class="btn btn-success">Kirim</button>
                    </form>
                </div>
            </div>
        </div>
    </div>

    <div class="text-center mt-3 text-muted small">
        Auto-refresh in <span id="countdown">30</span>s
    </div>

    <script>
        let timeLeft = 30; 
        const totalTime = 30;
        const countdownEl = document.getElementById('countdown');
        const progressBar = document.getElementById('refresh-bar');

        const interval = setInterval(() => {
            timeLeft--;
            countdownEl.innerText = timeLeft;
            const percentage = ((totalTime - timeLeft) / totalTime) * 100;
            progressBar.style.width = percentage + "%";

            if (timeLeft <= 0) {
                clearInterval(interval);
                window.location.reload();
            }
        }, 1000);
    </script>
</body>
</html>
"""

# --- 6. DATA FETCHING ENGINE ---
def fetch_data(symbol, config):
    try:
        # A. FETCH DATA CRYPTO (BINANCE)
        if config['type'] == 'crypto':
            limit = 300 
            bars = EXCHANGE_CRYPTO.fetch_ohlcv(symbol, timeframe=config['timeframe'], limit=limit)
            df = pd.DataFrame(bars, columns=['time', 'open', 'high', 'low', 'close', 'volume'])
            df['time_readable'] = pd.to_datetime(df['time'], unit='ms')
            return df
        
        # B. FETCH DATA SAHAM (YFINANCE)
        elif config['type'] == 'stock':
            # yfinance butuh periode, misal '2y' untuk daily
            ticker = yf.Ticker(symbol)
            df = ticker.history(period="2y", interval="1d")
            
            if df.empty: return None
            
            # Normalisasi kolom (Yfinance pakai huruf besar, kita butuh kecil)
            df.columns = df.columns.str.lower()
            
            # Yfinance indexnya sudah datetime, kita buat kolom time_readable
            df['time_readable'] = df.index
            
            # Pastikan kolom volume ada dan tidak 0
            df['volume'] = df['volume'].replace(0, 1)
            
            return df

    except Exception as e:
        log_activity(f"Error fetching {symbol}: {e}")
        return None

# --- 7. AI ENGINE (GENERIC) ---
def analyze_market(symbol):
    config = ASSETS_CONFIG[symbol]
    state = market_state[symbol]
    
    # Cek apakah model tersedia
    if symbol not in loaded_models:
        state['signal'] = "NO MODEL"
        return

    model_data = loaded_models[symbol]
    
    # 1. Ambil Data
    df = fetch_data(symbol, config)
    if df is None or len(df) < 100:
        state['signal'] = "DATA ERROR"
        return

    # 2. Update Harga Terakhir (Untuk Dashboard)
    current_price = df['close'].iloc[-1]
    state['price'] = current_price
    state['candle_time'] = df['time_readable'].iloc[-1].strftime('%Y-%m-%d %H:%M')

    # 3. Logic Posisi (TP/SL Monitor)
    if state['in_position']:
        state['signal'] = "HOLDING 🛡️"
        
        # Cek TP/SL
        if current_price >= state['tp']:
            msg = f"✅ **TP HIT: {symbol}**\nPrice: {current_price}\nProfit Secured! 💰"
            run_telethon_task(task_send_message, msg)
            log_activity(f"✅ {symbol} TP Hit!")
            state['in_position'] = False
        elif current_price <= state['sl']:
            msg = f"❌ **SL HIT: {symbol}**\nPrice: {current_price}\nCut Loss. ⚠️"
            run_telethon_task(task_send_message, msg)
            log_activity(f"❌ {symbol} SL Hit!")
            state['in_position'] = False
        return # Keluar jika sedang holding

    # 4. Feature Engineering (Harus SAMA dengan training masing-masing)
    try:
        df['RSI'] = df.ta.rsi(length=14)
        macd = df.ta.macd(fast=12, slow=26, signal=9)
        df['MACD_Line'] = macd['MACD_12_26_9']
        df['MACD_Signal'] = macd['MACDs_12_26_9']
        df['MACD_Hist'] = macd['MACDh_12_26_9']
        df['SMA_50'] = df.ta.sma(length=50)
        
        # ATR Period dinamis sesuai config (Crypto=48, Stock=14)
        df['ATR'] = df.ta.atr(length=config['atr_period']) 

        df['dist_sma50'] = (df['close'] - df['SMA_50']) / df['SMA_50']
        df['volatility'] = df['ATR'] / df['close']
        df['vol_change'] = df['volume'].pct_change()

        # Data Cleaning
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.ffill(inplace=True) # Fix deprecation warning
        df.fillna(0, inplace=True)

        # Seleksi Fitur (Sesuai model)
        features = model_data['features']
        input_data = df[features].iloc[[-1]] # Candle terakhir

        # Prediksi AI
        prob_win = model_data['model'].predict_proba(input_data)[0][1]
        prob_percent = round(prob_win * 100, 2)
        
        # Update State
        state['prob'] = prob_percent
        
        log_activity(f"Scan {symbol}: {prob_percent}% (Thres: {state['threshold']}%)")

        # 5. Logic Entry
        if prob_percent >= state['threshold']:
            state['signal'] = "BUY SIGNAL 🚀"
            
            # Hitung Risk
            atr = df['ATR'].iloc[-1]
            risk_cfg = state['risk_config']
            
            sl_dist = atr * risk_cfg['multiplier']
            sl_price = current_price - sl_dist
            tp_price = current_price + (sl_dist * risk_cfg['reward_ratio'])
            
            # Formatting pesan beda untuk Crypto ($) dan Saham (Rp)
            currency = "$" if config['type'] == 'crypto' else "Rp"
            
            msg = (
                f"🚀 **AI SIGNAL: {symbol}**\n"
                f"Conf: **{prob_percent}%**\n"
                f"📈 Buy: {currency} {current_price:,.2f}\n"
                f"🎯 TP: {currency} {tp_price:,.2f}\n"
                f"🛡️ SL: {currency} {sl_price:,.2f}\n"
                f"Model: {config['type'].upper()}"
            )
            run_telethon_task(task_send_message, msg)
            log_activity(f"🚀 {symbol} Entry Signal!")
            
            # Set Posisi
            state['in_position'] = True
            state['tp'] = tp_price
            state['sl'] = sl_price
        else:
            state['signal'] = "WAITING..."

    except Exception as e:
        log_activity(f"Error Analysis {symbol}: {e}")
        state['signal'] = "ERR"

# --- 8. SCHEDULER & TELETHON UTILS ---
def automated_job_all():
    # Loop semua aset yang terdaftar
    for symbol in ASSETS_CONFIG:
        analyze_market(symbol)

scheduler = BackgroundScheduler()
# Interval agak lama (30s) karena fetch yfinance kadang lambat
scheduler.add_job(func=automated_job_all, trigger="interval", seconds=30)
scheduler.start()

def run_telethon_task(task_func, *args):
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        with TelegramClient(SESSION_NAME, API_ID, API_HASH, loop=loop) as client:
            return client.loop.run_until_complete(task_func(client, *args))
    except Exception as e:
        return False, str(e)

async def task_send_message(client, message):
    try:
        await client.send_message(GROUP_LINK, message)
        return True, "Terkirim"
    except Exception as e:
        return False, str(e)

def log_activity(msg):
    timestamp = datetime.datetime.now().strftime("%H:%M:%S")
    bot_logs.insert(0, f"[{timestamp}] {msg}")
    if len(bot_logs) > 50: bot_logs.pop()

# --- 9. FLASK ROUTES ---
@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE, 
                                  state=market_state, 
                                  configs=ASSETS_CONFIG, 
                                  logs=bot_logs)

@app.route('/check-now', methods=['POST'])
def check_now():
    automated_job_all()
    flash("Force Check All Assets Success!", "success")
    return redirect(url_for('home'))

@app.route('/send-message', methods=['POST'])
def send_message():
    msg = request.form.get('message')
    run_telethon_task(task_send_message, msg)
    flash('Pesan terkirim!', 'success')
    return redirect(url_for('home'))

if __name__ == '__main__':
    print("🤖 Ultimate Multi-Asset Bot Starting...")
    try:
        automated_job_all()
    except:
        pass
    app.run(debug=True, port=5000, use_reloader=False)