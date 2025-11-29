import joblib
import pandas as pd
import ccxt
import pandas_ta as ta

# Load Model
MODEL_FILE = 'best_optimized_model.pkl' # Pastikan nama file sama
print(f"🧠 Sedang memeriksa otak {MODEL_FILE}...")

try:
    model = joblib.load(MODEL_FILE)
    print("✅ Model berhasil dimuat!")
except:
    print("❌ Model TIDAK DITEMUKAN atau RUSAK.")
    exit()

# Ambil Data Baru
print("📉 Sedang mengambil data Binance terbaru...")
exchange = ccxt.binance()
try:
    # Kita ambil data real-time
    bars = exchange.fetch_ohlcv('BTC/USDT', timeframe='1h', limit=200)
    df = pd.DataFrame(bars, columns=['time', 'open', 'high', 'low', 'close', 'volume'])
    
    # Hitung Indikator (Sama persis dengan training)
    df.ta.rsi(length=14, append=True)
    df.ta.macd(fast=12, slow=26, signal=9, append=True)
    df.ta.sma(length=50, append=True)
    df.ta.atr(length=14, append=True)
    df['dist_sma50'] = (df['close'] - df['SMA_50']) / df['SMA_50']
    df['volatility'] = df['ATRr_14'] / df['close']
    df.dropna(inplace=True)
    
    # Cek Input Terakhir
    feature_cols = [c for c in df.columns if 'RSI' in c or 'MACD' in c or 'dist' in c or 'volatility' in c]
    input_data = df[feature_cols].iloc[[-1]]
    
    print("\n--- DATA INPUT TERAKHIR ---")
    print(input_data)
    
    # Prediksi
    prob = model.predict_proba(input_data)[0][1]
    print(f"\n🤖 HASIL PREDIKSI BARU: {prob * 100:.2f}%")
    
    if prob * 100 == 31.55:
        print("⚠️ Hati-hati: Angka MASIH SAMA PERSIS. Berarti datanya yang gak berubah.")
    else:
        print("✅ Otak Normal: Angka berubah (berarti bot app.py kamu yang tadi error koneksi).")

except Exception as e:
    print(f"❌ Error saat tes: {e}")