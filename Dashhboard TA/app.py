"""Dashboard Streamlit - Tahap 1-8 (Data Understanding -> Statistik, Korelasi & Uji Hipotesis)
Capstone: Tata Kelola SOP Approval & Analisis Scoring Risiko Gangguan Jalur Fiber Optik
PT Aplikanusa Lintasarta Samarinda. Approval, Evaluasi & UAT, dan Deployment ada di app_modul2.py."""
import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from pathlib import Path

st.set_page_config(page_title="Dashboard Risiko Fiber Optik", page_icon="📡", layout="wide")

# ---- konfigurasi bawaan tabel aturan L x C (draf yang disetujui; bisa diedit di tahap 7 atau diganti lewat unggahan)
DEFAULT_RULES = r'''kategori,L,C,skor,level,alasan_L,alasan_C
Tiang LA hilang,5,5,25,High,"Kejadian sudah terjadi (3 tiang hilang), dugaan vandalisme",Kabel menggantung/putus; jalur utama terdampak
Kebakaran aktif / titik panas,4,5,20,High,"Api/titik panas di seberang jalur kabel, musim kering; sudah terjadi 2x dalam 3 hari patroli","Kabel bisa terbakar -> putus layanan B2B, perbaikan lama"
Kabel tertimpa pohon,4,5,20,High,Pohon kering sudah menimpa kabel,Beban pada kabel bisa memutus kabel
Tiang LA miring,3,5,15,High,Belum roboh tapi kondisi bisa memburuk,Tiang roboh = kabel putus
Kabel kendor/menurun,4,3,12,Medium,"Sudah terjadi, umum di Palaran (4 temuan)","Layanan umumnya masih jalan, risiko tersangkut/tertarik"
Breaket lepas,3,4,12,Medium,Penyebab kabel kendor; bisa memburuk,Kabel turun hingga menyentuh tanah
Kabel tertarik vegetasi,3,3,9,Medium,Tanaman merambat menarik kabel (3 temuan),"Redaman/kabel tertarik, belum putus"
Bekas kebakaran,2,4,8,Medium,"Api sudah padam, vegetasi hangus dekat jalur","Tiang/kabel dapat melemah, dampak sedang"
Kabel tertimbun tanah,2,3,6,Low,"Kondisi statis, tidak langsung memburuk","Sulit diakses saat perbaikan, belum mengganggu layanan"
Pembersihan vegetasi,2,3,6,Low,Ranting di jalur kabel sudah dibersihkan (mitigasi),Dampak kecil setelah dibersihkan
'''


# ------------------------------------------------------------------ util
KOLOM_WAJIB = ["id", "sumber", "no", "datetime", "tanggal", "waktu", "lat", "lon", "segmen", "kecamatan", "jalan", "kondisi",
               "kategori", "faktor", "gangguan_kabel", "flag", "lat_raw", "lon_raw", "waktu_raw"]

@st.cache_data
def load_data(file):
    """Data hanya dibaca dari file yang diunggah pengguna (CSV hasil cleaning)."""
    df = pd.read_csv(file, parse_dates=["datetime"])
    kurang = [c for c in KOLOM_WAJIB if c not in df.columns]
    if kurang:
        raise ValueError("Kolom wajib tidak ditemukan: " + ", ".join(kurang))
    for c in ["kecamatan", "jalan", "flag", "kondisi"]:
        df[c] = df[c].fillna("")
    df["tanggal"] = pd.to_datetime(df["tanggal"]).dt.date
    return df

@st.cache_data
def load_rules(file=None):
    return pd.read_csv(file if file is not None else io.StringIO(DEFAULT_RULES))

def iqr_stats(s: pd.Series) -> dict:
    """Rumus materi suplemen: IQR = Q3-Q1, batas = Q1-1.5*IQR dan Q3+1.5*IQR."""
    q1, q2, q3 = s.quantile(.25), s.quantile(.5), s.quantile(.75)
    iqr = q3 - q1
    return dict(Q1=q1, Q2=q2, Q3=q3, IQR=iqr, batas_bawah=q1 - 1.5 * iqr, batas_atas=q3 + 1.5 * iqr)

def raw_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Nilai koordinat SEBELUM koreksi (dari kolom *_raw). Lintang selalu selatan -> negatif."""
    out = df.copy()
    out["lat_sebelum"] = -out["lat_raw"].astype(float).abs()
    out["lon_sebelum"] = out["lon_raw"].astype(float)
    return out

def info(text):  # kotak kaitan materi
    with st.expander("📘 Kaitan dengan Materi Suplemen & Resume CP", expanded=False):
        st.markdown(text)

def aggregate(df, keys, bin_jam=None):
    d = df.copy()
    if bin_jam:
        d["bin_jam"] = (d["datetime"].dt.hour // bin_jam * bin_jam).map(lambda h: f"{h:02d}:00-{min(h+bin_jam,24):02d}:00")
        keys = keys + ["bin_jam"]
    d["is_kebakaran"] = d["faktor"].str.startswith("Kebakaran").astype(int)
    d["gangguan_int"] = d["gangguan_kabel"].astype(int)
    g = d.groupby(keys, dropna=False).agg(
        jumlah_record=("id", "count"),                 # COUNT
        jumlah_gangguan=("gangguan_int", "sum"),       # SUM
        rasio_gangguan=("gangguan_int", "mean"),       # AVERAGE
        jumlah_kebakaran=("is_kebakaran", "sum"),      # SUM
        waktu_awal=("datetime", "min"),                # MIN
        waktu_akhir=("datetime", "max"),               # MAX
    ).reset_index()
    g["waktu_awal"] = g["waktu_awal"].dt.strftime("%d-%m %H:%M")
    g["waktu_akhir"] = g["waktu_akhir"].dt.strftime("%d-%m %H:%M")
    g["rasio_gangguan"] = g["rasio_gangguan"].round(3)
    return g

def minmax(df, cols):
    """Normalisasi Min-Max (materi): (x - min) / (max - min). Jika max == min -> 0."""
    out = df.copy()
    for c in cols:
        mn, mx = df[c].min(), df[c].max()
        out[c] = 0.0 if mx == mn else ((df[c] - mn) / (mx - mn)).round(4)
    return out

LEVEL_WARNA = {"High": "#d62728", "Medium": "#f2c200", "Low": "#2ca02c"}

def level_of(skor, high_min, med_min):
    if pd.isna(skor): return "Tidak dinilai"
    return "High" if skor >= high_min else "Medium" if skor >= med_min else "Low"

def score_df(df, rules, high_min=15, med_min=8):
    """Engine Risk Scoring: skor = L x C, lalu label level sesuai ambang."""
    r = rules[["kategori", "L", "C"]].copy()
    r["skor"] = r["L"] * r["C"]
    out = df.merge(r, on="kategori", how="left")
    out["level"] = out["skor"].map(lambda x: level_of(x, high_min, med_min))
    return out

def priority_sort(scored):
    """Priority Sorting Engine: High di atas; di dalam level urut skor menurun, lalu waktu terbaru."""
    d = scored[scored["skor"].notna()].copy()
    d["_o"] = d["level"].map({"High": 0, "Medium": 1, "Low": 2})
    d = d.sort_values(["_o", "skor", "datetime"], ascending=[True, False, False]).drop(columns="_o")
    d.insert(0, "prioritas", range(1, len(d) + 1))
    return d

def perm_test(a, b, n=10000, seed=42):
    """Uji permutasi dua sisi untuk selisih rata-rata (tidak mengasumsikan sebaran normal)."""
    rng = np.random.default_rng(seed); a, b = np.asarray(a, float), np.asarray(b, float)
    obs = a.mean() - b.mean(); pool = np.concatenate([a, b]); cnt = 0
    for _ in range(n):
        rng.shuffle(pool); cnt += abs(pool[:len(a)].mean() - pool[len(a):].mean()) >= abs(obs) - 1e-12
    return obs, (cnt + 1) / (n + 1)

def cliffs_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum()) / (len(a) * len(b)))

def boot_ci(a, b, n=5000, seed=42):
    rng = np.random.default_rng(seed); a, b = np.asarray(a, float), np.asarray(b, float)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return np.percentile(d, [2.5, 97.5])

def paired_perm(diff, n=10000, seed=42):
    """Uji permutasi berpasangan satu sisi (H1: rata-rata selisih > 0) dengan membalik tanda selisih."""
    rng = np.random.default_rng(seed); diff = np.asarray(diff, float); obs = diff.mean(); cnt = 0
    for _ in range(n):
        cnt += (diff * rng.choice([-1, 1], len(diff))).mean() >= obs - 1e-12
    return (cnt + 1) / (n + 1)

TINDAKAN = {  # DRAF rekomendasi preventif - harus divalidasi Supervisor/Engineer mitra
    "Tiang LA hilang": "Amankan/ganti tiang segera; koordinasi aparat setempat; tambah frekuensi patroli di titik hilang",
    "Kebakaran aktif / titik panas": "Koordinasi BPP/P3 & pemadam; patroli intensif musim kering; pantau sisi jalur kabel",
    "Kabel tertimpa pohon": "Pangkas/tebang pohon kering di koridor kabel; inspeksi pohon rawan tumbang",
    "Tiang LA miring": "Perkuat/tegakkan tiang sebelum roboh; jadwalkan inspeksi lanjutan",
    "Kabel kendor/menurun": "Pengencangan kabel; cek tinggi lintasan kabel",
    "Breaket lepas": "Pasang ulang/kencangkan breaket; cek seluruh tiang di ruas yang sama",
    "Kabel tertarik vegetasi": "Pembersihan tanaman merambat rutin di sekitar kabel",
    "Bekas kebakaran": "Periksa kondisi tiang/kabel pasca-kebakaran; pantau kemungkinan api susulan",
    "Kabel tertimbun tanah": "Gali/rapikan kabel tertimbun; periksa selubung kabel",
    "Pembersihan vegetasi": "Jadwalkan pembersihan berkala di jalur LA",
}

# ------------------------------------------------------------------ sidebar
st.sidebar.title("📡 Risiko Fiber Optik")
st.sidebar.caption("Lintasarta Samarinda · Capstone TI 5B")
up = st.sidebar.file_uploader("① Unggah data bersih (taskforce_clean.csv)", type="csv")
up_rules = st.sidebar.file_uploader("② Tabel aturan L×C (opsional)", type="csv",
                                    help="Kosongkan untuk memakai draf aturan L×C bawaan; bisa diedit di tahap 7.")
if up is None:
    st.title("📡 Dashboard Risiko Jalur Fiber Optik")
    st.info("Belum ada data. Unggah file **taskforce_clean.csv** (hasil cleaning) lewat panel kiri untuk memulai.")
    st.markdown("File harus memuat kolom: `" + "`, `".join(KOLOM_WAJIB) + "`.")
    st.stop()
try:
    df = load_data(up)
except Exception as ex:
    st.error(f"File tidak bisa dibaca: {ex}"); st.stop()
TAHAP = ["1 · Data Understanding", "2 · Data Preparation (Cleaning)", "3 · Deteksi Outlier",
         "4 · Penanganan Outlier", "5 · Agregasi Data", "6 · Normalisasi Min-Max",
         "7 · Risk Scoring & Priority Sorting", "8 · Statistik, Korelasi & Uji Hipotesis"]
tahap = st.sidebar.radio("Tahapan", TAHAP)
st.sidebar.divider()
st.sidebar.caption("Tahap 1–8 tersedia.")
st.title(tahap)

# ================================================================== 1
if tahap == TAHAP[0]:
    info("""**Materi:** transformasi data dimulai dari tahap *Data Understanding* pada siklus sains data.
**Resume CP:** masalah #1 — dokumentasi patroli belum terurai jadi data terstruktur dan belum terikat koordinat.
**Penerapan:** kita lihat struktur, tipe kolom, rentang waktu, dan sebaran lokasi sebelum menyentuh data.""")
    c = st.columns(4)
    c[0].metric("Jumlah record", len(df))
    c[1].metric("File sumber", df["sumber"].nunique())
    c[2].metric("Rentang tanggal", f'{df["tanggal"].min():%d/%m} – {df["tanggal"].max():%d/%m/%Y}')
    c[3].metric("Record bertanda flag", int((df["flag"].fillna("") != "").sum()))
    st.subheader("Struktur kolom")
    st.dataframe(pd.DataFrame({"tipe": df.dtypes.astype(str), "terisi": df.notna().sum(), "kosong": df.isna().sum(),
                               "unik": df.nunique()}), width="stretch")
    st.subheader("Cuplikan data")
    st.dataframe(df.drop(columns=["lat_raw", "lon_raw", "waktu_raw"]).head(15), width="stretch")
    a, b = st.columns(2)
    with a:
        st.subheader("Record per sumber & segmen")
        st.dataframe(pd.crosstab(df["sumber"], df["segmen"], margins=True), width="stretch")
    with b:
        st.subheader("Sebaran titik patroli")
        fig = px.scatter_map(df, lat="lat", lon="lon", color="segmen", hover_name="kategori",
                             hover_data=["waktu", "jalan"], zoom=9, height=380)
        st.plotly_chart(fig, width="stretch")
    st.subheader("Temuan penting saat memahami data")
    st.warning("• Data hanya berisi teks temuan — **belum ada nilai Likelihood (L) dan Impact (C)**; akan dibuat lewat tabel aturan di tahap 7.\n\n"
               "• Isi data: kebakaran lahan, kabel kendor/menurun, vegetasi, breaket/tiang — **belum ada 'galian proyek'/'longsor'** seperti di Resume CP.\n\n"
               f"• Hanya {len(df)} record dari {df['tanggal'].nunique()} hari patroli → statistik inferensial (H₁, H₂) bersifat eksploratif.")

# ================================================================== 2
elif tahap == TAHAP[1]:
    info("""**Materi:** langkah agregasi no.2 — *membersihkan data dari duplikat dan kesalahan*; Penyebab outlier: *kesalahan input*.
**Resume CP:** tahap 1 solusi — skrip *data cleaning* & *parsing* Python (Pandas) untuk mengurai logbook.
**Penerapan:** file mentah adalah hasil ekstraksi PDF (kolom teracak) → di-parse dengan regex di `clean_taskforce.py`.""")
    st.subheader("Log cleaning")
    n_lat = int((~df["lat_raw"].astype(str).str.startswith("-")).sum())
    n_t = int(df["waktu_raw"].astype(str).str.contains(r"\.|\d{3}").sum())
    st.code("\n".join([f"Record bersih pada file ini: {len(df)}",
                       f"Lintang tanpa tanda minus (x° S) diubah ke negatif: {n_lat} baris",
                       f"Format waktu tidak baku diseragamkan: {n_t} baris",
                       f"Record bertanda flag (perlu dicek): {int((df['flag'] != '').sum())}",
                       "Duplikat yang dibuang tidak ada di file bersih; lihat cleaning_log.txt dari proses cleaning."]))
    st.subheader("Perbandingan sebelum → sesudah")
    ch_lat = df[~df["lat_raw"].astype(str).str.startswith("-")]
    st.markdown("**a. Lintang tanpa tanda minus (ditulis `x° S`) → negatif**")
    st.dataframe(ch_lat[["id", "sumber", "no", "lat_raw", "lat"]].head(20), width="stretch")
    ch_t = df[df["waktu_raw"].astype(str).str.contains(r"\.|\d{3}")]
    st.markdown("**b. Format waktu tidak baku → HH:MM:SS**")
    st.dataframe(ch_t[["id", "sumber", "no", "waktu_raw", "waktu"]], width="stretch")
    st.markdown("**c. Record yang diberi flag**")
    st.dataframe(df[df["flag"].fillna("") != ""][["id", "sumber", "no", "flag"]], width="stretch")
    st.subheader("Uji kualitas data (setelah cleaning)")
    checks = {
        "Tidak ada duplikat (tanggal+waktu+koordinat+kondisi)": not df.duplicated(["tanggal", "waktu", "lat", "lon", "kondisi"]).any(),
        "Tidak ada nilai kosong di kolom inti": df[["datetime", "lat", "lon", "kondisi", "kategori"]].notna().all().all(),
        "Lintang valid (−1° s/d 0°, wilayah Kaltim studi)": df["lat"].between(-1, 0).all(),
        "Bujur valid (117.1° s/d 117.3°)": df["lon"].between(117.1, 117.3).all(),
        "Waktu patroli 06:00–18:00 WITA": df["datetime"].dt.hour.between(6, 18).all(),
    }
    for k, v in checks.items():
        (st.success if v else st.error)(("✅ " if v else "❌ ") + k)
    st.caption("Catatan: duplikat sudah dibuang di skrip cleaning (11 Sep no.9), jadi di tabel ini hasil uji harus lolos semua.")

# ================================================================== 3
elif tahap == TAHAP[2]:
    info("""**Materi:** *Data Outlier* — deteksi dengan **Boxplot, Z-Score, dan IQR**:
Q1, Q3 → IQR = Q3 − Q1 → batas bawah = Q1 − 1.5×IQR, batas atas = Q3 + 1.5×IQR.
**Penerapan:** materi memakai kolom "Jumlah Terjual"; di sini variabel yang diperiksa adalah **koordinat sebelum koreksi** (kesalahan input paling mungkin terjadi di sana).
Skor risiko (L×C) akan diperiksa dengan cara yang sama setelah tahap 7.""")
    d = raw_numeric(df)
    c1, c2 = st.columns(2)
    var = c1.selectbox("Variabel", ["lon_sebelum", "lat_sebelum"], format_func=lambda x: "Bujur (lon)" if x == "lon_sebelum" else "Lintang (lat)")
    scope = c2.radio("Cakupan IQR", ["Seluruh data", "Per segmen"], horizontal=True)
    rows = []
    groups = [("Seluruh data", d)] if scope == "Seluruh data" else list(d.groupby("segmen"))
    for name, g in groups:
        s = iqr_stats(g[var]); s["kelompok"] = name; s["n"] = len(g)
        s["outlier_bawah"] = int((g[var] < s["batas_bawah"]).sum()); s["outlier_atas"] = int((g[var] > s["batas_atas"]).sum())
        rows.append(s)
    st.subheader("Langkah IQR")
    st.dataframe(pd.DataFrame(rows).set_index("kelompok").round(6), width="stretch")
    d["outlier_iqr"] = False
    for name, g in groups:
        s = iqr_stats(g[var])
        d.loc[g.index, "outlier_iqr"] = (g[var] < s["batas_bawah"]) | (g[var] > s["batas_atas"])
    z = (d[var] - d[var].mean()) / d[var].std(ddof=0)
    d["z_score"] = z.round(3)
    st.subheader("Boxplot")
    fig = px.box(d, x="segmen" if scope == "Per segmen" else None, y=var, points="all",
                 hover_data=["sumber", "no", "kondisi"], color_discrete_sequence=["#1f77b4"])
    out = d[d["outlier_iqr"]]
    if len(out):
        fig.add_trace(go.Scatter(x=out["segmen"] if scope == "Per segmen" else [None] * len(out), y=out[var], mode="markers",
                                 marker=dict(color="red", size=12, symbol="x"), name="Outlier IQR"))
    st.plotly_chart(fig, width="stretch")
    st.subheader("Titik terdeteksi outlier")
    if len(out):
        st.dataframe(out[["id", "sumber", "no", "segmen", var, "z_score", "kondisi"]], width="stretch")
    else:
        st.success("Tidak ada outlier pada pengaturan ini.")
    thr = st.slider("Ambang |Z-Score|", 1.5, 4.0, 3.0, 0.5)
    zo = d[d["z_score"].abs() > thr]
    st.markdown(f"**Z-Score** (jarak dari rata-rata dalam satuan standar deviasi) — {len(zo)} titik melewati ±{thr}.")
    if len(zo):
        st.dataframe(zo[["id", "sumber", "no", var, "z_score"]], width="stretch")
    st.info("Bacaan hasil: pada **bujur**, satu titik (16 Sep no.8, 117.1194398) keluar jauh dari titik tetangganya → dugaan salah ketik. "
            "Pada **lintang** tidak ada outlier IQR (baik seluruh data maupun per segmen): perbedaan Palaran (≈ −0,60) dan Sanga-Sanga (≈ −0,72) adalah perbedaan lokasi yang nyata, bukan kesalahan input. "
            "Pola ini penting: jangan menghapus titik hanya karena jauh dari titik lain — di data geospasial, jarak bisa berarti segmen yang berbeda.")

# ================================================================== 4
elif tahap == TAHAP[3]:
    info("""**Materi:** *Jangan asal hapus*. Kesalahan ukur → dibuang/diperbaiki; fakta alami yang penting → dipertahankan.
Metode: Deletion, Transformasi, Imputasi/Winsorization, Statistik Robust. Teknik sederhana di materi:
outlier bawah → (outlier + batas bawah)/2; outlier atas → (outlier + batas atas)/2.
**Penerapan:** kita bandingkan tiga perlakuan untuk titik outlier bujur, lalu pilih yang masuk akal secara geospasial.""")
    d = raw_numeric(df)
    s = iqr_stats(d["lon_sebelum"])
    mask = (d["lon_sebelum"] < s["batas_bawah"]) | (d["lon_sebelum"] > s["batas_atas"])
    o = d[mask].copy()
    st.write(f"Batas IQR bujur: **{s['batas_bawah']:.4f} – {s['batas_atas']:.4f}** · outlier: **{int(mask.sum())} titik**")
    if len(o):
        o["(a) Koreksi typo"] = o["lon"]
        o["(b) Rumus materi (outlier+batas)/2"] = np.where(o["lon_sebelum"] < s["batas_bawah"],
                                                            (o["lon_sebelum"] + s["batas_bawah"]) / 2, (o["lon_sebelum"] + s["batas_atas"]) / 2)
        o["(c) Winsorization (clip ke batas)"] = o["lon_sebelum"].clip(s["batas_bawah"], s["batas_atas"])
        st.dataframe(o[["id", "sumber", "no", "lon_sebelum", "(a) Koreksi typo", "(b) Rumus materi (outlier+batas)/2",
                        "(c) Winsorization (clip ke batas)"]].round(6), width="stretch")
        tetangga = d[(d["sumber"] == o.iloc[0]["sumber"]) & (d["no"].isin([o.iloc[0]["no"] - 1, o.iloc[0]["no"] + 1]))]["lon_sebelum"].tolist()
        st.caption(f"Bujur titik tetangga pada rute yang sama: {tetangga}. Nilai yang masuk akal harus berada di antaranya.")
    metode = st.radio("Perlakuan yang dipakai dashboard", ["(a) Koreksi typo", "(b) Rumus materi", "(c) Winsorization", "(d) Hapus titik"], horizontal=True)
    st.session_state["metode_outlier"] = metode
    st.success("Rekomendasi: **(a) Koreksi typo**. Rumus (b) dan (c) dirancang untuk angka seperti jumlah penjualan; "
               "pada koordinat, hasil rata-ratanya (≈117,126 / 117,133) jatuh di lokasi yang tidak pernah dilewati patroli → menggeser titik ke tempat yang salah.")
    final = d.copy()
    if len(o):
        if metode.startswith("(b)"):
            final.loc[mask, "lon"] = o["(b) Rumus materi (outlier+batas)/2"]
        elif metode.startswith("(c)"):
            final.loc[mask, "lon"] = o["(c) Winsorization (clip ke batas)"]
        elif metode.startswith("(d)"):
            final = final[~mask]
    st.subheader(f"Peta hasil — perlakuan {metode}")
    fig = px.scatter_map(final, lat="lat", lon="lon", color="segmen", hover_name="kategori", zoom=9, height=420)
    st.plotly_chart(fig, width="stretch")
    st.subheader("Perbandingan sebelum vs sesudah (diurutkan, seperti grafik di materi)")
    comp = pd.DataFrame({"urutan": range(len(d)), "Dengan outlier": np.sort(d["lon_sebelum"].values)})
    comp2 = pd.DataFrame({"urutan": range(len(final)), "Tanpa outlier": np.sort(final["lon"].values)})
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=comp["urutan"], y=comp["Dengan outlier"], mode="lines+markers", name="Dengan outlier"))
    fig2.add_trace(go.Scatter(x=comp2["urutan"], y=comp2["Tanpa outlier"], mode="lines+markers", name="Tanpa outlier"))
    st.plotly_chart(fig2, width="stretch")
    st.markdown(f"Mean bujur: sebelum **{d['lon_sebelum'].mean():.6f}** → sesudah **{final['lon'].mean():.6f}** · "
                f"Median: **{d['lon_sebelum'].median():.6f}** → **{final['lon'].median():.6f}** "
                "(median hampir tak berubah — contoh *statistik robust* di materi).")

# ================================================================== 5
elif tahap == TAHAP[4]:
    info("""**Materi:** Agregasi = mengumpulkan & meringkas data; fungsi **SUM, AVERAGE, COUNT, MIN/MAX**; langkah: ambil data → bersihkan → kelompokkan (waktu, wilayah, kategori) → terapkan fungsi.
Di materi, penjualan harian dikelompokkan per 5 hari (bin).
**Resume CP:** *mean risk score* per segmen rute & pola penyebab (alam vs proyek).
**Penerapan:** bin = **segmen / hari / faktor penyebab / rentang jam**. Karena skor L×C belum ada, ringkasan memakai jumlah temuan dulu; kolom skor ditambahkan di tahap 7.""")
    keys = st.multiselect("Kelompokkan berdasarkan", ["segmen", "tanggal", "faktor", "kategori"], default=["segmen", "tanggal"])
    bj = st.selectbox("Bin rentang jam (opsional)", [None, 2, 3, 4, 6], format_func=lambda x: "tanpa bin jam" if x is None else f"per {x} jam")
    if not keys and not bj:
        st.warning("Pilih minimal satu pengelompokan."); st.stop()
    agg = aggregate(df, keys, bj)
    st.subheader("Tabel agregasi")
    st.dataframe(agg, width="stretch")
    st.session_state["agg"] = (keys, bj)
    lab = agg[keys + (["bin_jam"] if bj else [])].astype(str).agg(" | ".join, axis=1)
    fig = go.Figure()
    fig.add_bar(x=lab, y=agg["jumlah_record"], name="Jumlah record (COUNT)")
    fig.add_bar(x=lab, y=agg["jumlah_gangguan"], name="Jumlah gangguan kabel (SUM)")
    fig.add_bar(x=lab, y=agg["jumlah_kebakaran"], name="Temuan kebakaran (SUM)")
    fig.update_layout(barmode="group", height=420)
    st.plotly_chart(fig, width="stretch")
    st.subheader("Deteksi outlier pada hasil agregasi (IQR)")
    s = iqr_stats(agg["jumlah_record"])
    o = agg[(agg["jumlah_record"] < s["batas_bawah"]) | (agg["jumlah_record"] > s["batas_atas"])]
    st.write(f"Batas: {s['batas_bawah']:.2f} – {s['batas_atas']:.2f}. " + ("Tidak ada outlier — seperti di materi, agregasi meredam nilai ekstrem." if o.empty else f"{len(o)} kelompok outlier."))
    if len(o): st.dataframe(o)

# ================================================================== 6
elif tahap == TAHAP[5]:
    info("""**Materi:** Normalisasi **Min-Max** agar semua variabel berada pada skala yang sama (0–1): `x' = (x − min) / (max − min)`.
Di materi, grafik sesudah normalisasi memperlihatkan "Jumlah & Rata-rata" berhimpit karena skalanya disamakan.
**Penerapan:** menormalkan hasil agregasi tahap 5 supaya jumlah record, jumlah gangguan, rasio, dan kebakaran bisa dibandingkan dalam satu grafik — dasar *indeks kerawanan* per segmen.""")
    keys, bj = st.session_state.get("agg", (["segmen", "tanggal"], None))
    keys = st.multiselect("Kelompokkan (sama seperti tahap 5)", ["segmen", "tanggal", "faktor", "kategori"], default=keys)
    if not keys:
        st.warning("Pilih minimal satu pengelompokan."); st.stop()
    agg = aggregate(df, keys, bj)
    cols = st.multiselect("Kolom yang dinormalisasi", ["jumlah_record", "jumlah_gangguan", "rasio_gangguan", "jumlah_kebakaran"],
                          default=["jumlah_record", "jumlah_gangguan", "rasio_gangguan", "jumlah_kebakaran"])
    if not cols: st.stop()
    lab = agg[keys + (["bin_jam"] if bj else [])].astype(str).agg(" | ".join, axis=1)
    norm = minmax(agg, cols)
    a, b = st.columns(2)
    with a:
        st.markdown("**Sebelum normalisasi**"); st.dataframe(agg[keys + cols], width="stretch")
    with b:
        st.markdown("**Setelah normalisasi**"); st.dataframe(norm[keys + cols], width="stretch")
    mm = pd.DataFrame({"min": agg[cols].min(), "max": agg[cols].max()}).T
    st.markdown("**Nilai min & max yang dipakai rumus** (seperti baris min/max di materi)"); st.dataframe(mm)
    g1, g2 = st.columns(2)
    for col_ui, data, title in [(g1, agg, "Sebelum (skala berbeda-beda)"), (g2, norm, "Sesudah (skala 0–1)")]:
        fig = go.Figure()
        for c in cols:
            fig.add_trace(go.Scatter(x=lab, y=data[c], mode="lines+markers", name=c))
        fig.update_layout(title=title, height=380)
        col_ui.plotly_chart(fig, width="stretch")
    if len(agg) > 1 and "segmen" in keys:
        st.subheader("Indeks kerawanan sementara per segmen (rata-rata nilai ter-normalisasi)")
        seg = norm.assign(segmen=agg["segmen"]).groupby("segmen")[cols].mean()
        seg["indeks_sementara"] = seg.mean(axis=1).round(3)
        st.dataframe(seg.sort_values("indeks_sementara", ascending=False).round(3), width="stretch")
        st.caption("Ini baru indeks berbasis jumlah temuan. Skor risiko L×C sesungguhnya dibuat di tahap 7.")
    st.download_button("Unduh hasil normalisasi (CSV)", norm.to_csv(index=False).encode("utf-8-sig"), "agregasi_normalisasi.csv", "text/csv")

# ================================================================== 7
elif tahap == TAHAP[6]:
    info("""**Resume CP:** *Engine Risk Scoring* — skor = Likelihood (L) × Impact (C) skala 1–5, label warna High / Medium / Low;
*Priority Sorting Engine* — insiden High di baris teratas untuk mempercepat approval pimpinan; *mean risk score* per segmen.
**Materi suplemen:** skor yang terbentuk kembali diperiksa dengan IQR (tahap 3), diringkas dengan agregasi (tahap 5), dan dinormalisasi Min-Max (tahap 6).
**Penyesuaian:** ambang CP '>15' diubah jadi '≥15' karena satu-satunya skor yang jatuh di celah 13–15 adalah 15 (3×5 / 5×3). Tabel L dan C masih draf dan harus divalidasi mitra.""")
    st.subheader("1) Tabel aturan L × C (bisa diedit)")
    rules0 = load_rules(up_rules)
    rules = st.data_editor(rules0[["kategori", "L", "C", "alasan_L", "alasan_C"]], disabled=["kategori", "alasan_L", "alasan_C"],
                           column_config={"L": st.column_config.NumberColumn(min_value=1, max_value=5, step=1),
                                          "C": st.column_config.NumberColumn(min_value=1, max_value=5, step=1)},
                           hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    high_min = c1.number_input("Ambang High (skor ≥)", 2, 25, 15)
    med_min = c2.number_input("Ambang Medium (skor ≥)", 1, 24, 8)
    if med_min >= high_min:
        st.error("Ambang Medium harus lebih kecil dari ambang High."); st.stop()
    scored = score_df(df, rules, high_min, med_min)
    st.session_state["scored"] = scored
    nilai = scored[scored["skor"].notna()]
    m = st.columns(4)
    m[0].metric("Record dinilai", f"{len(nilai)} / {len(scored)}")
    for col, lv in zip(m[1:], ["High", "Medium", "Low"]):
        col.metric(lv, int((nilai["level"] == lv).sum()))
    st.caption("Kategori 'Aman / tidak ada temuan', 'Kegiatan rutin', dan 'Pengawasan jalur' tidak dinilai karena bukan temuan gangguan.")

    st.subheader("2) Matriks risiko 5×5 (jumlah temuan per sel)")
    cnt = nilai.groupby(["L", "C"]).size()
    z = np.array([[l * c for c in range(1, 6)] for l in range(1, 6)])
    txt = [[str(cnt.get((l, c), "")) for c in range(1, 6)] for l in range(1, 6)]
    a = (med_min - 1) / 24; b = (high_min - 1) / 24
    cs = [[0, LEVEL_WARNA["Low"]], [a, LEVEL_WARNA["Low"]], [a, LEVEL_WARNA["Medium"]], [b, LEVEL_WARNA["Medium"]],
          [b, LEVEL_WARNA["High"]], [1, LEVEL_WARNA["High"]]]
    fig = go.Figure(go.Heatmap(z=z, x=[1, 2, 3, 4, 5], y=[1, 2, 3, 4, 5], text=txt, texttemplate="%{text}", zmin=1, zmax=25,
                               colorscale=cs, showscale=False, opacity=.75, xgap=3, ygap=3, textfont=dict(size=22)))
    fig.update_layout(xaxis_title="Impact (C)", yaxis_title="Likelihood (L)", height=420, xaxis=dict(dtick=1), yaxis=dict(dtick=1))
    st.plotly_chart(fig, width="stretch")

    st.subheader("3) Tabel prioritas penanganan (High di teratas)")
    pr = priority_sort(scored)
    show = pr[["prioritas", "tanggal", "waktu", "segmen", "jalan", "kategori", "L", "C", "skor", "level", "kondisi"]]
    st.dataframe(show.style.map(lambda v: f"background-color:{LEVEL_WARNA.get(v,'')};color:white" if v in LEVEL_WARNA else "", subset=["level"]),
                 width="stretch", hide_index=True)

    st.subheader("4) Peta insiden menurut level risiko")
    fig = px.scatter_map(pr, lat="lat", lon="lon", color="level", color_discrete_map=LEVEL_WARNA, size="skor",
                         hover_name="kategori", hover_data=["waktu", "skor", "segmen"], zoom=9, height=420,
                         category_orders={"level": ["High", "Medium", "Low"]})
    st.plotly_chart(fig, width="stretch")

    st.subheader("5) Ringkasan skor per segmen (mean risk score)")
    seg = nilai.groupby("segmen").agg(jumlah_temuan=("skor", "size"), mean_skor=("skor", "mean"), median_skor=("skor", "median"),
                                      skor_maks=("skor", "max"), jumlah_high=("level", lambda x: (x == "High").sum())).round(2)
    seg = seg.reindex(sorted(df["segmen"].unique()))
    seg["mean_ternormalisasi"] = minmax(seg.reset_index().fillna(0), ["mean_skor"])["mean_skor"].values
    st.dataframe(seg, width="stretch")
    st.caption("Segmen tanpa temuan bernilai (mis. Muara Jawa: hanya titik awal patroli) tampil kosong — H₁ Muara Jawa vs Palaran belum bisa diuji; "
               "gunakan Palaran vs Sanga-Sanga. 'mean_ternormalisasi' memakai Min-Max seperti tahap 6. Pakai median bila ada skor ekstrem (mis. tiang hilang = 25).")
    st.subheader("6) Outlier pada skor (IQR, materi tahap 3)")
    si = iqr_stats(nilai["skor"])
    oo = nilai[(nilai["skor"] < si["batas_bawah"]) | (nilai["skor"] > si["batas_atas"])]
    st.write(f"Batas IQR skor: {si['batas_bawah']:.2f} – {si['batas_atas']:.2f} · outlier: {len(oo)} record.")
    if len(oo):
        st.dataframe(oo[["id", "tanggal", "waktu", "kategori", "skor", "level"]], hide_index=True, width="stretch")
        st.info("Skor tinggi yang valid adalah **sinyal risiko**, bukan kesalahan input — sesuai materi, data seperti ini dipertahankan, bukan dihapus.")
    st.download_button("Unduh tabel prioritas (CSV)", show.to_csv(index=False).encode("utf-8-sig"), "tabel_prioritas_risiko.csv", "text/csv")

# ================================================================== 8
elif tahap == TAHAP[7]:
    info("""**Resume CP:** statistik deskriptif (Mean, Median, frekuensi), matriks korelasi pemicu insiden, analisis sensitivitas ambang, rekomendasi preventif,
H₁ (kerawanan antar segmen berbeda signifikan) dan H₂ (pemilahan otomatis lebih cepat dari manual).
**Materi suplemen:** agregasi (COUNT/AVG/MIN/MAX), outlier & *statistik robust* (median, bukan mean) — dipakai karena skor ekstrem dipertahankan.
**Penyesuaian:** n kecil → uji **non-parametrik** (Mann-Whitney, permutasi, Wilcoxon) dan **Spearman**; H₁ dibandingkan pada pasangan segmen yang punya temuan bernilai.""")
    scored = st.session_state.get("scored", score_df(df, load_rules(up_rules)))
    nilai = scored[scored["skor"].notna()].copy()
    nilai["jam"] = nilai["datetime"].dt.hour + nilai["datetime"].dt.minute / 60
    tabs = st.tabs(["Statistik deskriptif", "Korelasi", "Uji H₁", "Uji H₂", "Sensitivitas & rekomendasi"])

    with tabs[0]:
        sk = nilai["skor"]
        c = st.columns(5)
        c[0].metric("n temuan", len(sk)); c[1].metric("Mean", f"{sk.mean():.2f}"); c[2].metric("Median", f"{sk.median():.1f}")
        c[3].metric("Std", f"{sk.std():.2f}"); c[4].metric("Min – Maks", f"{sk.min():.0f} – {sk.max():.0f}")
        a, b = st.columns(2)
        with a:
            st.markdown("**Frekuensi per kategori temuan**")
            f = nilai.groupby("kategori").agg(frekuensi=("skor", "size"), skor=("skor", "first")).sort_values("frekuensi", ascending=False)
            st.plotly_chart(px.bar(f.reset_index(), x="kategori", y="frekuensi", color="skor", height=340), width="stretch")
        with b:
            st.markdown("**Distribusi skor**")
            st.plotly_chart(px.histogram(nilai, x="skor", nbins=10, color="level", color_discrete_map=LEVEL_WARNA, height=340), width="stretch")
        st.markdown("**Per segmen dan per hari**")
        st.dataframe(nilai.groupby(["segmen", "tanggal"]).skor.agg(n="size", mean="mean", median="median", min="min", max="max").round(2), width="stretch")
        st.markdown("**Per faktor penyebab**")
        st.dataframe(nilai.groupby("faktor").skor.agg(n="size", mean="mean", median="median", max="max").round(2), width="stretch")

    with tabs[1]:
        fk = nilai["faktor"].value_counts(); fk = fk[fk >= 2].index
        X = pd.DataFrame({"skor": nilai["skor"], "L": nilai["L"], "C": nilai["C"], "jam": nilai["jam"],
                          "di_Palaran": nilai["segmen"].str.startswith("Palaran").astype(int)})
        for k in fk:
            X["f: " + k.split(" (")[0].split("/")[0]] = (nilai["faktor"] == k).astype(int)
        X = X.loc[:, X.nunique() > 1]
        corr = X.corr(method="spearman")
        st.plotly_chart(px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r", height=520), width="stretch")
        st.caption("Spearman (berbasis peringkat, tahan outlier). Kolom 'f:' adalah dummy faktor penyebab yang saling eksklusif, jadi korelasi negatif antar-dummy "
                   "terjadi dengan sendirinya — abaikan. Fokus pada baris **skor**. Dengan n ≈ 20, korelasi |ρ| < 0,45 praktis tidak bisa dibedakan dari kebetulan.")
        rho = corr["skor"].drop(["skor", "L", "C"], errors="ignore").sort_values(key=abs, ascending=False)
        st.dataframe(rho.rename("ρ terhadap skor").round(3), width="stretch")

    with tabs[2]:
        st.markdown("**H₀**: sebaran skor risiko dua segmen sama · **H₁**: berbeda · α = 0,05 (dua sisi)")
        ok = nilai["segmen"].value_counts(); ok = list(ok[ok >= 2].index)
        miss = sorted(set(df["segmen"]) - set(nilai["segmen"]))
        if miss: st.warning(f"Segmen tanpa temuan bernilai: {', '.join(miss)} — pasangan **Muara Jawa vs Palaran** (rumusan CP) belum bisa diuji dengan data ini.")
        if len(ok) < 2:
            st.error("Butuh minimal dua segmen dengan ≥ 2 temuan."); st.stop()
        c1, c2 = st.columns(2)
        sa = c1.selectbox("Segmen A", ok, index=0); sb = c2.selectbox("Segmen B", [x for x in ok if x != sa], index=0)
        ga, gb = nilai.loc[nilai.segmen == sa, "skor"].values, nilai.loc[nilai.segmen == sb, "skor"].values
        u = stats.mannwhitneyu(ga, gb, alternative="two-sided")
        obs, pp = perm_test(ga, gb); lo, hi = boot_ci(ga, gb); cd = cliffs_delta(ga, gb)
        st.dataframe(pd.DataFrame({"n": [len(ga), len(gb)], "mean": [ga.mean(), gb.mean()], "median": [np.median(ga), np.median(gb)],
                                   "maks": [ga.max(), gb.max()]}, index=[sa, sb]).round(2), width="stretch")
        m = st.columns(4)
        m[0].metric("p Mann-Whitney", f"{u.pvalue:.3f}"); m[1].metric("p permutasi", f"{pp:.3f}")
        m[2].metric("Selisih mean (A−B)", f"{obs:.2f}", help=f"CI bootstrap 95%: [{lo:.2f}, {hi:.2f}]")
        m[3].metric("Cliff's δ", f"{cd:.2f}", help="Ukuran efek: |δ| <0,15 diabaikan, <0,33 kecil, <0,47 sedang, ≥0,47 besar")
        st.plotly_chart(px.box(nilai[nilai.segmen.isin([sa, sb])], x="segmen", y="skor", points="all", height=340), width="stretch")
        if max(u.pvalue, pp) < 0.05:
            st.success(f"kedua uji p < 0,05 → **H₀ ditolak**: ada perbedaan skor antara {sa} dan {sb} (CI selisih mean [{lo:.2f}, {hi:.2f}]).")
        else:
            st.info(f"salah satu uji p ≥ 0,05 → **gagal menolak H₀**: perbedaan skor {sa} vs {sb} belum terbukti signifikan (CI bootstrap selisih mean: [{lo:.2f}, {hi:.2f}]). "
                    "Ini bukan bukti bahwa kedua segmen sama — datanya terlalu sedikit.")
        st.caption("Keterbatasan: temuan dalam satu hari patroli di ruas yang sama saling berdekatan (bukan sampel independen penuh), "
                   "sehingga p-value cenderung terlalu optimis. Tulis ini di bab keterbatasan laporan.")

    with tabs[3]:
        st.markdown("**H₀**: waktu pemilahan otomatis = manual · **H₁**: otomatis **lebih cepat** (uji berpasangan, satu sisi, α = 0,05)")
        st.markdown("Ukur bersama admin: untuk tiap ulangan (satu set laporan yang sama), catat detik yang dibutuhkan memilah insiden kritis **manual** vs **dengan dashboard**.")
        tpl = pd.DataFrame({"ulangan": range(1, 9), "waktu_manual_detik": [np.nan] * 8, "waktu_otomatis_detik": [np.nan] * 8})
        up2 = st.file_uploader("Unggah CSV pengukuran (kolom: ulangan, waktu_manual_detik, waktu_otomatis_detik)", type="csv", key="h2up")
        base = pd.read_csv(up2) if up2 else tpl
        demo = st.toggle("Pakai data contoh DEMO (BUKAN data riil)", value=False)
        if demo:
            r = np.random.default_rng(7); man = r.normal(180, 25, 10).round(0)
            base = pd.DataFrame({"ulangan": range(1, 11), "waktu_manual_detik": man, "waktu_otomatis_detik": (man * r.uniform(.2, .45, 10)).round(0)})
            st.error("DATA DEMO — dibangkitkan acak hanya untuk mencoba tampilan. Jangan dimasukkan ke laporan.")
        ed = st.data_editor(base, num_rows="dynamic", width="stretch", key=f"h2ed_{bool(up2)}_{demo}")
        st.download_button("Unduh template CSV", tpl.to_csv(index=False).encode("utf-8-sig"), "template_h2_waktu.csv", "text/csv")
        v = ed.dropna(subset=["waktu_manual_detik", "waktu_otomatis_detik"])
        if len(v) < 6:
            st.info(f"Terisi {len(v)} pasangan. Minimal **6 pasangan** agar uji Wilcoxon bisa mencapai p < 0,05; disarankan ≥ 10.")
        else:
            man, otm = v["waktu_manual_detik"].astype(float).values, v["waktu_otomatis_detik"].astype(float).values
            diff = man - otm
            w = stats.wilcoxon(man, otm, alternative="greater"); pp = paired_perm(diff)
            m = st.columns(4)
            m[0].metric("Rata-rata manual", f"{man.mean():.0f} dtk"); m[1].metric("Rata-rata otomatis", f"{otm.mean():.0f} dtk")
            m[2].metric("Efisiensi waktu", f"{diff.mean() / man.mean() * 100:.1f}%"); m[3].metric("p Wilcoxon / permutasi", f"{w.pvalue:.4f} / {pp:.4f}")
            fig = go.Figure()
            fig.add_bar(x=v["ulangan"], y=man, name="Manual"); fig.add_bar(x=v["ulangan"], y=otm, name="Otomatis")
            fig.update_layout(barmode="group", height=340, xaxis_title="Ulangan", yaxis_title="detik")
            st.plotly_chart(fig, width="stretch")
            (st.success if max(w.pvalue, pp) < 0.05 else st.info)(
                "p < 0,05 → **H₀ ditolak**: pemilahan otomatis terbukti lebih cepat." if max(w.pvalue, pp) < 0.05
                else "p ≥ 0,05 → belum terbukti lebih cepat pada data ini.")

    with tabs[4]:
        st.markdown("**Sensitivitas ambang High** (ambang Medium tetap seperti di tahap 7)")
        med = st.number_input("Ambang Medium", 1, 20, 8, key="med_sens")
        rows = []
        for hm in range(max(med + 1, 10), 22):
            lv = nilai["skor"].map(lambda x: level_of(x, hm, med))
            rows.append(dict(ambang_high=f"≥{hm}", High=int((lv == "High").sum()), Medium=int((lv == "Medium").sum()), Low=int((lv == "Low").sum())))
        sens = pd.DataFrame(rows)
        st.plotly_chart(px.bar(sens.melt("ambang_high", var_name="level", value_name="jumlah"), x="ambang_high", y="jumlah", color="level",
                               color_discrete_map=LEVEL_WARNA, height=340), width="stretch")
        st.dataframe(sens, hide_index=True, width="stretch")
        st.caption("Perhatikan titik di mana jumlah High berubah (mis. antara ≥15 dan ≥16): di situ keputusan ambang paling berpengaruh pada antrean approval pimpinan.")
        st.markdown("**Rekomendasi tindakan preventif (DRAF — validasi ke Supervisor/Engineer mitra)**")
        rk = nilai.groupby("kategori").agg(frekuensi=("skor", "size"), skor=("skor", "first"), segmen=("segmen", lambda x: ", ".join(sorted(set(x))))).reset_index()
        rk["indeks_prioritas"] = rk["frekuensi"] * rk["skor"]
        rk["tindakan_preventif"] = rk["kategori"].map(TINDAKAN)
        st.dataframe(rk.sort_values("indeks_prioritas", ascending=False), hide_index=True, width="stretch")
        st.caption("indeks_prioritas = frekuensi × skor: menggabungkan seberapa sering dan seberapa parah, agar tindakan preventif diarahkan ke kategori yang paling berdampak.")