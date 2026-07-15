import streamlit as st
import pandas as pd
import joblib
import html
from urllib.parse import quote

# =========================================================
# KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="Prediksi Genre Musik",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================================================
# CSS
# =========================================================
st.markdown("""
<style>
header[data-testid="stHeader"] {
    background: transparent;
}

.stApp {
    background:
        radial-gradient(circle at top left, #121222 0%, transparent 35%),
        radial-gradient(circle at bottom right, #171126 0%, transparent 35%),
        #080910;
    color: white;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

.logo {
    text-align: center;
    font-size: 55px;
}

.main-title {
    text-align: center;
    font-size: 48px;
    font-weight: 800;
    color: #a855f7;
    margin-bottom: 12px;
}

.subtitle {
    text-align: center;
    color: #b8b8c5;
    font-size: 19px;
    margin-bottom: 25px;
}

.badge {
    width: fit-content;
    margin: 0 auto 35px auto;
    padding: 12px 25px;
    border-radius: 30px;
    background: linear-gradient(135deg, #6657f5, #a855f7);
    font-weight: bold;
}

div[data-testid="stNumberInput"] input {
    background-color: #191a24 !important;
    color: white !important;
    border-radius: 15px !important;
    min-height: 55px;
}

div.stButton > button {
    width: 100%;
    min-height: 58px;
    border: none;
    border-radius: 16px;
    color: white;
    font-size: 18px;
    font-weight: bold;
    background: linear-gradient(135deg, #6657f5, #a855f7);
}

div.stButton > button:hover {
    transform: translateY(-2px);
    color: white;
    box-shadow: 0 8px 25px rgba(139, 92, 246, 0.35);
}

.result-card {
    background: linear-gradient(
        135deg,
        rgba(102, 87, 245, 0.18),
        rgba(166, 77, 244, 0.12)
    );
    border: 1px solid #694ff4;
    border-radius: 24px;
    padding: 30px;
    text-align: center;
    margin-top: 30px;
}

.genre-result {
    font-size: 42px;
    font-weight: 800;
    color: #a855f7;
    margin: 12px 0;
}

.section-box {
    background: #101118;
    border: 1px solid #292a35;
    border-radius: 25px;
    padding: 35px;
    margin-top: 35px;
}

.section-title {
    text-align: center;
    font-size: 27px;
    font-weight: bold;
    margin-bottom: 30px;
}

.song-link {
    text-decoration: none !important;
    color: inherit !important;
    display: block;
}

.song-card {
    background: #191a23;
    border: 1px solid #30313c;
    padding: 20px 24px;
    border-radius: 15px;
    margin-bottom: 12px;
    transition: 0.3s;
    cursor: pointer;
}

.song-card:hover {
    transform: translateY(-3px);
    border-color: #a855f7;
    box-shadow: 0 8px 25px rgba(139, 92, 246, 0.25);
}

.song-title {
    font-size: 18px;
    font-weight: bold;
    color: white;
}

.artist-name {
    color: #a9a9b5;
    margin-top: 6px;
}

.spotify-text {
    color: #1DB954;
    margin-top: 12px;
    font-weight: bold;
}

.cards-container {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 20px;
}

.info-card {
    background: #191a23;
    border: 1px solid #30313c;
    border-radius: 18px;
    padding: 25px;
    text-align: center;
}

.number-circle {
    width: 58px;
    height: 58px;
    margin: 0 auto 20px auto;
    border-radius: 50%;
    background: linear-gradient(135deg, #6657f5, #a855f7);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 23px;
    font-weight: bold;
}

.card-title {
    font-size: 19px;
    font-weight: bold;
    margin-bottom: 12px;
}

.card-text {
    color: #b9b9c5;
    line-height: 1.7;
}

.features-container {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 15px;
}

.feature-item {
    background: #191a23;
    border: 1px solid #30313c;
    padding: 18px;
    border-radius: 14px;
    color: #c5c5cf;
}

.check {
    display: inline-flex;
    width: 30px;
    height: 30px;
    align-items: center;
    justify-content: center;
    border-radius: 50%;
    background: linear-gradient(135deg, #6657f5, #a855f7);
    margin-right: 10px;
    color: white;
    font-weight: bold;
}

.footer {
    text-align: center;
    color: #777785;
    margin-top: 50px;
    padding: 25px;
}

@media (max-width: 768px) {
    .cards-container,
    .features-container {
        grid-template-columns: 1fr;
    }

    .main-title {
        font-size: 35px;
    }
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD MODEL
# =========================================================
try:
    model = joblib.load("knn_music_genre_model.pkl")
    scaler = joblib.load("scaler_age.pkl")
    genre_encoder = joblib.load("label_encoder_genre.pkl")

except FileNotFoundError as e:
    st.error(f"File model tidak ditemukan: {e}")
    st.stop()

except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

# =========================================================
# 60 REKOMENDASI LAGU
# 12 GENRE × 5 LAGU
# =========================================================
rekomendasi_lagu = {

    "Bollywood": [
        ("Tum Hi Ho", "Arijit Singh"),
        ("Kesariya", "Arijit Singh"),
        ("Chaleya", "Arijit Singh & Shilpa Rao"),
        ("Kal Ho Naa Ho", "Sonu Nigam"),
        ("Agar Tum Saath Ho", "Alka Yagnik & Arijit Singh")
    ],

    "Classical": [
        ("Für Elise", "Ludwig van Beethoven"),
        ("Clair de Lune", "Claude Debussy"),
        ("The Four Seasons", "Antonio Vivaldi"),
        ("Moonlight Sonata", "Ludwig van Beethoven"),
        ("Canon in D", "Johann Pachelbel")
    ],

    "Country": [
        ("Take Me Home, Country Roads", "John Denver"),
        ("Jolene", "Dolly Parton"),
        ("Tennessee Whiskey", "Chris Stapleton"),
        ("The Gambler", "Kenny Rogers"),
        ("Need You Now", "Lady A")
    ],

    "Electronic": [
        ("Wake Me Up", "Avicii"),
        ("Faded", "Alan Walker"),
        ("The Nights", "Avicii"),
        ("Closer", "The Chainsmokers ft. Halsey"),
        ("Titanium", "David Guetta ft. Sia")
    ],

    "Hip-Hop": [
        ("Lose Yourself", "Eminem"),
        ("God's Plan", "Drake"),
        ("SICKO MODE", "Travis Scott"),
        ("Industry Baby", "Lil Nas X & Jack Harlow"),
        ("HUMBLE.", "Kendrick Lamar")
    ],

    "Indie": [
        ("Do I Wanna Know?", "Arctic Monkeys"),
        ("Sweater Weather", "The Neighbourhood"),
        ("The Less I Know the Better", "Tame Impala"),
        ("Space Song", "Beach House"),
        ("505", "Arctic Monkeys")
    ],

    "Jazz": [
        ("Take Five", "The Dave Brubeck Quartet"),
        ("Fly Me to the Moon", "Frank Sinatra"),
        ("What a Wonderful World", "Louis Armstrong"),
        ("Feeling Good", "Nina Simone"),
        ("So What", "Miles Davis")
    ],

    "K-Pop": [
        ("Dynamite", "BTS"),
        ("How You Like That", "BLACKPINK"),
        ("Super Shy", "NewJeans"),
        ("LOVE DIVE", "IVE"),
        ("God's Menu", "Stray Kids")
    ],

    "Latin": [
        ("Despacito", "Luis Fonsi ft. Daddy Yankee"),
        ("Taki Taki", "DJ Snake ft. Selena Gomez, Ozuna & Cardi B"),
        ("Bailando", "Enrique Iglesias"),
        ("Havana", "Camila Cabello ft. Young Thug"),
        ("DÁKITI", "Bad Bunny & Jhay Cortez")
    ],

    "Pop": [
        ("Perfect", "Ed Sheeran"),
        ("Blinding Lights", "The Weeknd"),
        ("As It Was", "Harry Styles"),
        ("Levitating", "Dua Lipa"),
        ("Cruel Summer", "Taylor Swift")
    ],

    "R&B": [
        ("Die For You", "The Weeknd"),
        ("Snooze", "SZA"),
        ("Best Part", "Daniel Caesar ft. H.E.R."),
        ("Leave the Door Open", "Silk Sonic"),
        ("Kill Bill", "SZA")
    ],

    "Rock": [
        ("Numb", "Linkin Park"),
        ("Bohemian Rhapsody", "Queen"),
        ("Smells Like Teen Spirit", "Nirvana"),
        ("It's My Life", "Bon Jovi"),
        ("In the End", "Linkin Park")
    ]
}

# =========================================================
# HEADER
# =========================================================
st.markdown("""
<div class="logo">🎵</div>
<div class="main-title">Prediksi Genre Musik</div>
<div class="subtitle">
Temukan genre musik yang sesuai dengan usiamu dan nikmati rekomendasi lagu pilihan untuk menemani setiap suasana.
</div>
<div class="badge">
🎧 Prediksi Berdasarkan Usia
</div>
""", unsafe_allow_html=True)

# =========================================================
# INPUT USIA
# =========================================================
col1, col2, col3 = st.columns([1, 6, 1])

with col2:
    usia = st.number_input(
        "Masukkan usia pengguna",
        min_value=15,
        max_value=60,
        value=21,
        step=1
    )

    tombol_prediksi = st.button(
        "🎵 Cari Genre",
        use_container_width=True
    )

# =========================================================
# HASIL PREDIKSI
# =========================================================
if tombol_prediksi:

    # Membuat data input
    data_baru = pd.DataFrame(
        [[usia]],
        columns=["age"]
    )

    # Standardisasi
    data_scaled = scaler.transform(data_baru)

    # Prediksi KNN
    hasil_prediksi = model.predict(data_scaled)

    # Mengubah angka encoding menjadi nama genre
    genre = genre_encoder.inverse_transform(
        hasil_prediksi
    )[0]

    genre = str(genre).strip()

    # =====================================================
    # HASIL GENRE
    # =====================================================
    st.markdown(f"""
<div class="result-card">
<div style="color:#b8b8c5;">
Hasil Prediksi Genre Musik
</div>

<div class="genre-result">
🎶 {html.escape(genre)}
</div>

<div style="color:#b8b8c5;">
Berdasarkan usia pengguna:
<b>{usia} tahun</b>
</div>
</div>
""", unsafe_allow_html=True)

    # =====================================================
    # CARI GENRE
    # =====================================================
    genre_key = next(
        (
            key for key in rekomendasi_lagu
            if key.lower() == genre.lower()
        ),
        None
    )

    # =====================================================
    # REKOMENDASI LAGU
    # =====================================================
    st.markdown("""
<div class="section-box">
<div class="section-title">
🎧 5 Rekomendasi Lagu
</div>
""", unsafe_allow_html=True)

    if genre_key:

        # Mengambil semua 5 lagu dari genre
        daftar_lagu = rekomendasi_lagu[genre_key]

        for nomor, (judul, artis) in enumerate(
            daftar_lagu,
            start=1
        ):

            # Membuat pencarian Spotify
            kata_kunci = quote(
                f"{judul} {artis}"
            )

            spotify_url = (
                f"https://open.spotify.com/search/"
                f"{kata_kunci}"
            )

            # Kartu lagu dapat diklik
            st.markdown(f"""
<a href="{spotify_url}"
target="_blank"
class="song-link">

<div class="song-card">

<div class="song-title">
{nomor}. 🎵 {html.escape(judul)}
</div>

<div class="artist-name">
🎤 {html.escape(artis)}
</div>

<div class="spotify-text">
▶ Dengarkan di Spotify
</div>

</div>
</a>
""", unsafe_allow_html=True)

    else:
        st.warning(
            f"Rekomendasi untuk genre '{genre}' belum tersedia."
        )

    # Menutup section rekomendasi
    st.markdown(
        "</div>",
        unsafe_allow_html=True
    )

# =========================================================
# CARA KERJA
# =========================================================
st.markdown("""
<div class="section-box">

<div class="section-title">
Cara Kerja Prediksi Genre Musik
</div>

<div class="cards-container">

<div class="info-card">
<div class="number-circle">1</div>
<div class="card-title">Masukkan Usia</div>
<div class="card-text">
Pengguna memasukkan usia yang akan digunakan
sebagai data input sistem.
</div>
</div>

<div class="info-card">
<div class="number-circle">2</div>
<div class="card-title">Proses Prediksi KNN</div>
<div class="card-text">
Model K-Nearest Neighbor memproses data usia
berdasarkan pola yang telah dipelajari.
</div>
</div>

<div class="info-card">
<div class="number-circle">3</div>
<div class="card-title">Hasil dan Rekomendasi</div>
<div class="card-text">
Sistem menampilkan genre hasil prediksi dan
lima rekomendasi lagu yang dapat dibuka di Spotify.
</div>
</div>

</div>
</div>
""", unsafe_allow_html=True)

# =========================================================
# FITUR SISTEM
# =========================================================
st.markdown("""
<div class="section-box">

<div class="section-title">
Fitur Sistem Prediksi Genre Musik
</div>

<div class="features-container">

<div class="feature-item">
<span class="check">✓</span>
Prediksi genre berdasarkan usia pengguna
</div>

<div class="feature-item">
<span class="check">✓</span>
Menggunakan algoritma K-Nearest Neighbor
</div>

<div class="feature-item">
<span class="check">✓</span>
Menampilkan 5 rekomendasi lagu
</div>

<div class="feature-item">
<span class="check">✓</span>
Lagu dapat dibuka melalui Spotify
</div>

</div>
</div>
""", unsafe_allow_html=True)

# =========================================================
# FOOTER
# =========================================================
st.markdown("""
<div class="footer">
🎧 Temukan Genre Favoritmu, Dengarkan Musik yang Sesuai dengan Gayamu
</div>
""", unsafe_allow_html=True)