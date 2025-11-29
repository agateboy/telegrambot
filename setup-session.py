from telethon.sync import TelegramClient

# Ganti dengan data dari my.telegram.org
api_id = '32175614' 
api_hash = 'cc08a1b88e8c2bbcecc8c426cc7026fa'
phone_number = '+6281617854276' # Nomor HP akun Telegram kamu (Admin)

with TelegramClient('session_admin', api_id, api_hash) as client:
    # Ini akan minta kode OTP di terminal saat pertama kali run
    client.send_message('me', 'Session berhasil dibuat!')
    print("Session file 'session_admin.session' berhasil dibuat. Sekarang jalankan Flask.")