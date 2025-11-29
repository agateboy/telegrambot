import joblib
import pandas as pd
import ccxt
import pandas_ta as ta

# --- KONFIGURASI ---
MODEL_FILE = 'best_optimized_model.pkl'
SYMBOL = 'BTC/USDT'
TIMEFRAME = '1h'

print(f"🕵️‍♂️ Memulai Diagnosa AI: {MODEL_FILE}")

# 1. LOAD MODEL
try:
    model = joblib.load(MODEL_FILE)
    print("✅ Model berhasil dimuat.")
    
    # Coba intip fitur yang diharapkan model (Khusus XGBoost/Sklearn tertentu)
    try:
        if hasattr(model, 'feature_names_in_'):
            print(f"\n📋 Fitur yang diharapkan Model ({len(model.feature_names_in_)}):")
            print(model.feature_names_in_)
        else:
            print("\n⚠️ Model tidak menyimpan nama fitur. Kita harus pastikan urutan manual.")
    except:
        pass
        
except Exception as e:
    print(f"❌ Gagal load model: {e}")
    exit()

# 2. AMBIL DATA LIVE
print("\n📉 Mengambil data Binance...")
exchange = ccxt.binance()
bars = exchange.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, limit=200)
df = pd.DataFrame(bars, columns=['time', 'open', 'high', 'low', 'close', 'volume'])

# 3. HITUNG INDIKATOR (REPLIKA APP.PY)
print("🧮 Menghitung Indikator...")
df.ta.rsi(length=14, append=True)
df.ta.macd(fast=12, slow=26, signal=9, append=True)
df.ta.sma(length=50, append=True)
df.ta.atr(length=14, append=True)

# Fitur Tambahan
df['dist_sma50'] = (df['close'] - df['SMA_50']) / df['SMA_50']
df['volatility'] = df['ATRr_14'] / df['close']

# Bersihkan NaN
df.dropna(inplace=True)

# 4. FILTER INPUT
feature_cols = [c for c in df.columns if 'RSI' in c or 'MACD' in c or 'dist' in c or 'volatility' in c]
input_data = df[feature_cols].iloc[[-1]]

print("\n--- 🔍 DATA YANG DIKIRIM KE AI ---")
print(input_data.T) # Transpose biar gampang dibaca

# 5. PREDIKSI
prob = model.predict_proba(input_data)[0][1]
print(f"\n🤖 HASIL PREDIKSI: {prob * 100:.2f}%")

if prob * 100 == 31.55:
    print("\n❌ DIAGNOSA: MASALAH TERKONFIRMASI (STUCK).")
    print("Kemungkinan besar urutan kolom salah atau ada data infinity.")
else:
    print("\n✅ DIAGNOSA: HASIL BERUBAH. Masalah mungkin di app.py yang jarang update.")