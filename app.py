from flask import Flask, render_template_string, request, redirect, url_for, flash
from telethon.sync import TelegramClient
from apscheduler.schedulers.background import BackgroundScheduler
import asyncio
import ccxt
import yfinance as yf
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

# --- 2. KONFIGURASI ASET ---
ASSETS_CONFIG = {
    'BTC/USDT': {
        'type': 'crypto',
        'symbol': 'BTC/USDT',
        'timeframe': '1h',
        'model_file': 'best_model_btc_wide.pkl',
        'atr_period': 48,
        'risk_default': {'multiplier': 1.5, 'reward_ratio': 2.0}
    },
    'BBCA.JK': {
        'type': 'stock',
        'symbol': 'BBCA.JK',
        'timeframe': '1d',
        'model_file': 'best_model_saham_bbca.pkl',
        'atr_period': 48, # Sesuaikan dengan training terakhir
        'risk_default': {'multiplier': 1.0, 'reward_ratio': 2.0}
    },
    'BBNI.JK': {
        'type': 'stock',
        'symbol': 'BBNI.JK',
        'timeframe': '1d',
        'model_file': 'best_model_saham_bbni.pkl',
        'atr_period': 48,
        'risk_default': {'multiplier': 1.0, 'reward_ratio': 1.5}
    },
    'BBRI.JK': {
        'type': 'stock',
        'symbol': 'BBRI.JK', # Fix typo simbol (sebelumnya BBNI)
        'timeframe': '1d',
        'model_file': 'best_model_saham_bbri.pkl',
        'atr_period': 48,
        'risk_default': {'multiplier': 1.0, 'reward_ratio': 1.5}
    },
    'BMRI.JK': {
        'type': 'stock',
        'symbol': 'BMRI.JK',
        'timeframe': '1d',
        'model_file': 'best_model_saham_bmri.pkl',
        'atr_period': 48,
        'risk_default': {'multiplier': 1.5, 'reward_ratio': 1.5}
    },
}

# Inisialisasi Exchange Crypto
EXCHANGE_CRYPTO = ccxt.binance({'enableRateLimit': True})

# --- 3. GLOBAL STATE ---
market_state = {} 
loaded_models = {}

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
        'threshold': 55.0,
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
                    market_state[symbol]['threshold'] = loaded_models[symbol]['threshold']
                    market_state[symbol]['risk_config'] = loaded_models[symbol]['risk_config']
                    print(f"✅ {symbol}: Model Loaded (Thres: {market_state[symbol]['threshold']:.2f}%)")
                else:
                    print(f"⚠️ {symbol}: Format model lama.")
            except Exception as e:
                print(f"❌ {symbol}: Error load model - {e}")
        else:
            print(f"⚠️ {symbol}: File {fname} tidak ditemukan.")

load_all_models()

# --- 5. TEMPLATE HTML ---
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>AI Multi-Asset Commander</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        .prob-high { color: #198754; font-weight: bold; font-size: 1.8rem; }
        .prob-low { color: #dc3545; font-weight: bold; font-size: 1.8rem; }
        .price-tag { font-family: monospace; font-weight: bold; color: #0d6efd; font-size: 1.5rem; }
        .log-box { font-family: 'Courier New', monospace; font-size: 0.9em; }
        .progress-bar-refresh {
            height: 4px; background-color: #0d6efd; width: 0%;
            transition: width 1s linear; position: fixed; top: 0; left: 0; z-index: 9999;
        }
        .asset-card { transition: transform 0.2s; font-size: 0.9rem; }
        .asset-card:hover { transform: translateY(-3px); }
    </style>
</head>
<body class="bg-light container-fluid p-4">
    <div id="refresh-bar" class="progress-bar-refresh"></div>

    <div class="row mb-3">
        <div class="col-12 text-center">
            <h3>🤖 AI Multi-Asset Commander</h3>
            <span class="badge bg-success">Status: ACTIVE</span>
        </div>
    </div>

    <!-- FLASH MESSAGES -->
    {% with messages = get_flashed_messages(with_categories=true) %}
      {% if messages %}
        <div class="row justify-content-center">
            <div class="col-md-6">
            {% for category, message in messages %}
              <div class="alert alert-{{ category }} py-2">{{ message }}</div>
            {% endfor %}
            </div>
        </div>
      {% endif %}
    {% endwith %}

    <!-- ASSET CARDS LOOP -->
    <div class="row justify-content-center">
        {% for symbol, data in state.items() %}
        <div class="col-md-4 col-lg-3 mb-3">
            <div class="card shadow-sm asset-card border-{{ 'warning' if data.in_position else 'primary' }}">
                <div class="card-header {{ 'bg-warning text-dark' if data.in_position else 'bg-primary text-white' }} d-flex justify-content-between align-items-center py-2">
                    <strong class="m-0">{{ symbol }}</strong>
                    <span class="badge bg-light text-dark" style="font-size: 0.7rem;">{{ configs[symbol]['timeframe'] }}</span>
                </div>
                <div class="card-body text-center py-3">
                    <div class="price-tag mb-1">
                        {% if configs[symbol]['type'] == 'crypto' %}${% else %}Rp {% endif %}
                        {{ "{:,.2f}".format(data.price) }}
                    </div>
                    <div class="small text-muted mb-2">{{ data.candle_time }}</div>

                    {% if data.in_position %}
                        <div class="alert alert-light border-warning p-1 mb-0">
                            <strong>🛡️ HOLDING</strong><br>
                            TP: {{ "{:,.0f}".format(data.tp) }} | SL: {{ "{:,.0f}".format(data.sl) }}
                        </div>
                    {% else %}
                        <div class="row g-0">
                            <div class="col border-end">
                                <small class="text-muted d-block">Conf</small>
                                <span class="{{ 'prob-high' if data.prob >= data.threshold else 'prob-low' }}">
                                    {{ "{:.2f}".format(data.prob) }}%
                                </span>
                            </div>
                            <div class="col">
                                <small class="text-muted d-block">Signal</small>
                                <span class="{{ 'text-success fw-bold' if 'BUY' in data.signal else 'text-secondary' }}">
                                    {{ data.signal }}
                                </span>
                            </div>
                        </div>
                    {% endif %}
                </div>
            </div>
        </div>
        {% endfor %}
    </div>

    <!-- LOGS & CONTROL -->
    <div class="row justify-content-center">
        <div class="col-md-8">
            <div class="card mb-3">
                <div class="card-header bg-secondary text-white py-1">📜 Activity Log</div>
                <div class="card-body bg-dark text-white log-box p-2" style="height: 150px; overflow-y: scroll;">
                    {% for log in logs %}
                        <div class="border-bottom border-secondary py-1">> {{ log }}</div>
                    {% endfor %}
                </div>
            </div>

            <div class="card p-2 shadow-sm">
                <div class="d-flex gap-2">
                    <form action="/check-now" method="POST">
                        <button type="submit" class="btn btn-warning btn-sm fw-bold">⚡ Check All</button>
                    </form>
                    <form action="/send-message" method="POST" class="d-flex gap-2 flex-grow-1">
                        <input type="text" name="message" class="form-control form-control-sm" placeholder="Broadcast manual..." required>
                        <button type="submit" class="btn btn-success btn-sm">Kirim</button>
                    </form>
                </div>
            </div>
        </div>
    </div>

    <div class="text-center mt-2 text-muted small">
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

# --- 6. DATA FETCHING ---
def fetch_data(symbol, config):
    try:
        # A. CRYPTO
        if config['type'] == 'crypto':
            limit = 300 
            bars = EXCHANGE_CRYPTO.fetch_ohlcv(symbol, timeframe=config['timeframe'], limit=limit)
            df = pd.DataFrame(bars, columns=['time', 'open', 'high', 'low', 'close', 'volume'])
            df['time_readable'] = pd.to_datetime(df['time'], unit='ms')
            return df
        
        # B. STOCKS
        elif config['type'] == 'stock':
            ticker = yf.Ticker(symbol)
            df = ticker.history(period="2y", interval="1d")
            
            if df.empty: return None
            
            df.columns = df.columns.str.lower()
            df['time_readable'] = df.index
            df['volume'] = df['volume'].replace(0, 1)
            return df

    except Exception as e:
        log_activity(f"Error fetching {symbol}: {e}")
        return None

# --- 7. AI ENGINE ---
def analyze_market(symbol):
    config = ASSETS_CONFIG[symbol]
    state = market_state[symbol]
    
    if symbol not in loaded_models:
        state['signal'] = "NO MODEL"
        return

    model_data = loaded_models[symbol]
    
    # 1. Fetch Data
    df = fetch_data(symbol, config)
    if df is None or len(df) < 100:
        state['signal'] = "DATA ERR"
        return

    # 2. Update Dashboard Info
    current_price = df['close'].iloc[-1]
    state['price'] = current_price
    state['candle_time'] = df['time_readable'].iloc[-1].strftime('%Y-%m-%d %H:%M')

    # 3. Monitor Posisi
    if state['in_position']:
        state['signal'] = "HOLDING 🛡️"
        
        if current_price >= state['tp']:
            msg = f"✅ **TP HIT: {symbol}**\nPrice: {current_price:,.2f}\nProfit Secured! 💰"
            run_telethon_task(task_send_message, msg)
            log_activity(f"✅ {symbol} TP Hit!")
            state['in_position'] = False
        elif current_price <= state['sl']:
            msg = f"❌ **SL HIT: {symbol}**\nPrice: {current_price:,.2f}\nCut Loss. ⚠️"
            run_telethon_task(task_send_message, msg)
            log_activity(f"❌ {symbol} SL Hit!")
            state['in_position'] = False
        return

    # 4. Feature Engineering
    try:
        df['RSI'] = df.ta.rsi(length=14)
        macd = df.ta.macd(fast=12, slow=26, signal=9)
        df['MACD_Line'] = macd['MACD_12_26_9']
        df['MACD_Signal'] = macd['MACDs_12_26_9']
        df['MACD_Hist'] = macd['MACDh_12_26_9']
        df['SMA_50'] = df.ta.sma(length=50)
        
        # ATR Period Sesuai Config
        df['ATR'] = df.ta.atr(length=config['atr_period']) 

        df['dist_sma50'] = (df['close'] - df['SMA_50']) / df['SMA_50']
        df['volatility'] = df['ATR'] / df['close']
        df['vol_change'] = df['volume'].pct_change()

        # Clean Data
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.ffill(inplace=True) # Fix deprecation warning
        df.fillna(0, inplace=True)

        # Predict
        features = model_data['features']
        input_data = df[features].iloc[[-1]]
        
        prob_win = model_data['model'].predict_proba(input_data)[0][1]
        prob_percent = prob_win * 100
        
        state['prob'] = prob_percent
        log_activity(f"Scan {symbol}: {prob_percent:.2f}% (Thres: {state['threshold']:.2f}%)")

        # 5. Signal Logic
        if prob_percent >= state['threshold']:
            state['signal'] = "BUY SIGNAL 🚀"
            
            atr = df['ATR'].iloc[-1]
            risk_cfg = state['risk_config']
            
            sl_dist = atr * risk_cfg['multiplier']
            sl_price = current_price - sl_dist
            tp_price = current_price + (sl_dist * risk_cfg['reward_ratio'])
            
            currency = "$" if config['type'] == 'crypto' else "Rp"
            
            # FORMAT PESAN TELEGRAM (2 DIGIT DECIMAL FIX)
            msg = (
                f"🚀 **SIGNAL: {symbol}**\n"
                f"Confidence: **{prob_percent:.2f}%**\n"
                f"📈 Buy: {currency} {current_price:,.2f}\n"
                f"🎯 TP: {currency} {tp_price:,.2f}\n"
                f"🛡️ SL: {currency} {sl_price:,.2f}\n"
                f"Model: {config['type'].upper()}"
            )
            run_telethon_task(task_send_message, msg)
            log_activity(f"🚀 {symbol} Entry Signal!")
            
            state['in_position'] = True
            state['tp'] = tp_price
            state['sl'] = sl_price
        else:
            state['signal'] = "WAITING..."

    except Exception as e:
        log_activity(f"Error Analysis {symbol}: {e}")
        state['signal'] = "ERR"

# --- 8. SYSTEM UTILS ---
def automated_job_all():
    for symbol in ASSETS_CONFIG:
        analyze_market(symbol)

scheduler = BackgroundScheduler()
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

# --- 9. ROUTES ---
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