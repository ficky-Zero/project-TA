"""Dashboard MODUL 2 - Verifikasi & Approval, Evaluasi & UAT, Deployment
Capstone: Tata Kelola SOP Approval & Analisis Scoring Risiko Gangguan Jalur Fiber Optik
PT Aplikanusa Lintasarta Samarinda.
Dijalankan terpisah dari Modul 1 (app.py):  streamlit run app_modul2.py
Data masukan: taskforce_clean.csv (hasil cleaning), sama seperti Modul 1."""
import io
import re as _re
import sys as _sys
from datetime import datetime
from importlib import metadata as _md

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats

st.set_page_config(page_title="Modul 2 - Approval & Deployment", page_icon="🛡️", layout="wide")

# ------------------------------------------------------------------ konfigurasi
DEFAULT_RULES = r'''kategori,L,C,skor,level,alasan_L,alasan_C
Tiang LA hilang,5,5,25,High,"Kejadian sudah terjadi (3 tiang hilang), dugaan vandalisme",Kabel menggantung/putus; jalur utama terdampak
Kebakaran aktif / titik panas,4,5,20,High,"Api/titik panas di seberang jalur kabel, musim kering","Kabel bisa terbakar -> putus layanan B2B, perbaikan lama"
Kabel tertimpa pohon,4,5,20,High,Pohon kering sudah menimpa kabel,Beban pada kabel bisa memutus kabel
Tiang LA miring,3,5,15,High,Belum roboh tapi kondisi bisa memburuk,Tiang roboh = kabel putus
Kabel kendor/menurun,4,3,12,Medium,"Sudah terjadi, umum di Palaran","Layanan umumnya masih jalan, risiko tersangkut/tertarik"
Breaket lepas,3,4,12,Medium,Penyebab kabel kendor; bisa memburuk,Kabel turun hingga menyentuh tanah
Kabel tertarik vegetasi,3,3,9,Medium,Tanaman merambat menarik kabel,"Redaman/kabel tertarik, belum putus"
Bekas kebakaran,2,4,8,Medium,"Api sudah padam, vegetasi hangus dekat jalur","Tiang/kabel dapat melemah, dampak sedang"
Kabel tertimbun tanah,2,3,6,Low,"Kondisi statis, tidak langsung memburuk","Sulit diakses saat perbaikan, belum mengganggu layanan"
Pembersihan vegetasi,2,3,6,Low,Ranting di jalur kabel sudah dibersihkan (mitigasi),Dampak kecil setelah dibersihkan
'''
KOLOM_WAJIB = ["id", "sumber", "no", "datetime", "tanggal", "waktu", "lat", "lon", "segmen", "kecamatan", "jalan", "kondisi",
               "kategori", "faktor", "gangguan_kabel", "flag", "lat_raw", "lon_raw", "waktu_raw"]
LEVEL_WARNA = {"High": "#d62728", "Medium": "#f2c200", "Low": "#2ca02c"}
SOP_ALUR = {"High": "Teknisi → Admin (verifikasi) → Pimpinan (pengesahan)",
            "Medium": "Teknisi → Admin (verifikasi & pengesahan)",
            "Low": "Teknisi → Admin (verifikasi & pengesahan, boleh massal)"}
ANTREAN = {"Teknisi": "Ditolak – Revisi", "Admin": "Menunggu Admin", "Pimpinan": "Menunggu Pimpinan"}


# ------------------------------------------------------------------ util & engine (sama dengan Modul 1)
@st.cache_data
def load_data(file):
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

def level_of(skor, high_min, med_min):
    if pd.isna(skor): return "Tidak dinilai"
    return "High" if skor >= high_min else "Medium" if skor >= med_min else "Low"

def score_df(df, rules, high_min=15, med_min=8):
    r = rules[["kategori", "L", "C"]].copy()
    r["skor"] = r["L"] * r["C"]
    out = df.merge(r, on="kategori", how="left")
    out["level"] = out["skor"].map(lambda x: level_of(x, high_min, med_min))
    return out

def priority_sort(scored):
    d = scored[scored["skor"].notna()].copy()
    d["_o"] = d["level"].map({"High": 0, "Medium": 1, "Low": 2})
    d = d.sort_values(["_o", "skor", "datetime"], ascending=[True, False, False]).drop(columns="_o")
    d.insert(0, "prioritas", range(1, len(d) + 1))
    return d

def perm_test(a, b, n=10000, seed=42):
    rng = np.random.default_rng(seed); a, b = np.asarray(a, float), np.asarray(b, float)
    obs = a.mean() - b.mean(); pool = np.concatenate([a, b]); cnt = 0
    for _ in range(n):
        rng.shuffle(pool); cnt += abs(pool[:len(a)].mean() - pool[len(a):].mean()) >= abs(obs) - 1e-12
    return obs, (cnt + 1) / (n + 1)

def cliffs_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum()) / (len(a) * len(b)))

def info(text):
    with st.expander("📘 Kaitan dengan Resume CP & dokumen UAT", expanded=False):
        st.markdown(text)

# ---- workflow approval (st.session_state -> hilang saat refresh)
def wf_init(scored):
    base = priority_sort(scored)[["id", "prioritas", "level", "skor"]].copy()
    base["status"] = "Menunggu Admin"; base["catatan"] = ""; base["diputuskan_oleh"] = ""; base["waktu_keputusan"] = ""
    return base.set_index("id")

def wf_set(rid, status, role, aksi, catatan=""):
    w = st.session_state["wf"]
    w.loc[rid, ["status", "catatan", "diputuskan_oleh", "waktu_keputusan"]] = [status, catatan, role, datetime.now().strftime("%H:%M:%S")]
    st.session_state["wf_log"].append(dict(waktu=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), id=int(rid), peran=role, aksi=aksi, catatan=catatan))


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🛡️ Modul 2")
st.sidebar.caption("Verifikasi & Approval · Evaluasi · Deployment\nLintasarta Samarinda · Capstone TI 5B")
up = st.sidebar.file_uploader("① Unggah data bersih (taskforce_clean.csv)", type="csv")
up_rules = st.sidebar.file_uploader("② Tabel aturan L×C (opsional)", type="csv",
                                    help="Kosongkan untuk memakai draf aturan L×C bawaan.")
if up is None:
    st.title("🛡️ Dashboard Modul 2: Verifikasi & Approval, Evaluasi, dan Deployment")
    st.info("Belum ada data. Unggah file **taskforce_clean.csv** (hasil cleaning) lewat panel kiri untuk memulai.")
    st.markdown("File harus memuat kolom: `" + "`, `".join(KOLOM_WAJIB) + "`.")
    st.stop()
try:
    df = load_data(up)
except Exception as ex:
    st.error(f"File tidak bisa dibaca: {ex}"); st.stop()

HALAMAN = ["1 · Dashboard Verifikasi & Approval", "2 · Evaluasi & UAT", "3 · Deployment"]
halaman = st.sidebar.radio("Halaman", HALAMAN)
st.sidebar.divider()
st.sidebar.caption("Modul 2 tersedia: 3 halaman.")
st.title(halaman)

rules = load_rules(up_rules)
scored = score_df(df, rules)

# ================================================================== 1. APPROVAL
if halaman == HALAMAN[0]:
    info("""**Resume CP:** SOP approval berjenjang berbasis kategori risiko; teknisi mengirim laporan → Admin/Pimpinan memverifikasi → **Approve** atau **Reject (dengan catatan revisi)**; High Risk di baris teratas; hak akses multi-user; ekspor rekap ke Excel.
**UAT:** UAT-2.2 (antrean & approval berjenjang), UAT-2.3 (reject, ajukan ulang, approve massal), UAT-2.4 (rekap, log, ekspor).
**Penyesuaian:** peran dipilih lewat pilihan peran (simulasi, belum login sungguhan). Status disimpan di sesi dan **hilang saat refresh/restart**. Foto bukti belum tersedia di data PDF.""")
    if "wf" not in st.session_state:
        st.session_state["wf"] = wf_init(scored); st.session_state["wf_log"] = []
    wf = st.session_state["wf"]
    info_df = scored.set_index("id")[["tanggal", "waktu", "segmen", "jalan", "kategori", "kondisi", "lat", "lon", "L", "C"]]
    full = wf.join(info_df)
    st.caption("⚠️ Status approval hanya tersimpan di sesi browser ini.")
    role = st.radio("Masuk sebagai (simulasi)", ["Teknisi", "Admin", "Pimpinan"], horizontal=True)
    m = st.columns(5)
    m[0].metric("Total laporan", len(wf))
    for col, stt in zip(m[1:], ["Menunggu Admin", "Menunggu Pimpinan", "Disetujui", "Ditolak – Revisi"]):
        col.metric(stt, int((wf["status"] == stt).sum()))
    tabs = st.tabs(["Antrean & keputusan", "Rekap, log & ekspor", "SOP alur"])

    with tabs[0]:
        q = full[full["status"] == ANTREAN[role]].sort_values("prioritas")
        st.subheader(f"Antrean {role}: {len(q)} laporan (High di teratas)")
        if q.empty:
            st.success("Tidak ada laporan di antrean peran ini.")
        else:
            view = q.reset_index()[["prioritas", "id", "level", "skor", "kategori", "segmen", "jalan", "tanggal", "waktu", "status"]]
            st.dataframe(view.style.map(lambda v: f"background-color:{LEVEL_WARNA.get(v,'')};color:white" if v in LEVEL_WARNA else "", subset=["level"]),
                         hide_index=True, width="stretch")
            pilih = st.selectbox("Pilih laporan", list(q.index),
                                 format_func=lambda i: f"#{int(q.loc[i,'prioritas'])} · {q.loc[i,'level']} ({int(q.loc[i,'skor'])}) · {q.loc[i,'kategori']} · {q.loc[i,'segmen']}")
            r = full.loc[pilih]
            a, b = st.columns([3, 2])
            with a:
                st.markdown(f"**{r['kategori']}** — {r['tanggal']} {r['waktu']} WITA")
                st.write(r["kondisi"])
                st.caption(f"Lokasi: {r['jalan'] or '—'} · koordinat {r['lat']:.6f}, {r['lon']:.6f} · L={int(r['L'])} × C={int(r['C'])} = **{int(r['skor'])}** ({r['level']})")
                if r["catatan"]:
                    st.warning(f"Catatan sebelumnya ({r['diputuskan_oleh']}): {r['catatan']}")
                st.info("Foto bukti: belum tersedia pada data PDF. Pada form mobile, foto diunggah teknisi dan diverifikasi di sini bersama koordinat.")
                st.caption("Alur SOP: " + SOP_ALUR[r["level"]])
            with b:
                st.plotly_chart(px.scatter_map(pd.DataFrame([r]), lat="lat", lon="lon", zoom=13, height=260), width="stretch")
            note = st.text_area("Catatan (wajib untuk Reject / Ajukan ulang)", key=f"note_{role}_{pilih}")
            c1, c2 = st.columns(2)
            if role in ("Admin", "Pimpinan"):
                if c1.button("✅ Approve", key="btn_approve", type="primary"):
                    nxt = "Menunggu Pimpinan" if (role == "Admin" and r["level"] == "High") else "Disetujui"
                    wf_set(pilih, nxt, role, "Approve", note); st.rerun()
                if c2.button("❌ Reject (revisi)", key="btn_reject"):
                    if not note.strip(): st.error("Catatan revisi wajib diisi saat Reject.")
                    else: wf_set(pilih, "Ditolak – Revisi", role, "Reject", note); st.rerun()
            else:
                if c1.button("🔁 Ajukan ulang", key="btn_resubmit", type="primary"):
                    if not note.strip(): st.error("Tulis ringkasan revisi sebelum mengajukan ulang.")
                    else: wf_set(pilih, "Menunggu Admin", role, "Ajukan ulang", note); st.rerun()
        if role == "Admin":
            low = full[(full["status"] == "Menunggu Admin") & (full["level"] == "Low")]
            if st.button(f"Setujui massal semua Low yang menunggu ({len(low)})", key="btn_batch_low", disabled=low.empty):
                for i in low.index: wf_set(i, "Disetujui", "Admin", "Approve massal (Low)")
                st.rerun()

    with tabs[1]:
        st.subheader("Status per level risiko")
        st.dataframe(pd.crosstab(wf["level"], wf["status"], margins=True).reindex(["High", "Medium", "Low", "All"]), width="stretch")
        st.subheader("Rekap laporan")
        rekap = full.reset_index()[["prioritas", "id", "level", "skor", "kategori", "segmen", "tanggal", "waktu", "status", "diputuskan_oleh", "waktu_keputusan", "catatan"]].sort_values("prioritas")
        st.dataframe(rekap, hide_index=True, width="stretch")
        st.subheader("Log aktivitas (audit trail)")
        lg = pd.DataFrame(st.session_state["wf_log"], columns=["waktu", "id", "peran", "aksi", "catatan"])
        st.dataframe(lg, hide_index=True, width="stretch")
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            rekap.to_excel(xw, sheet_name="Rekap", index=False); lg.to_excel(xw, sheet_name="Log", index=False)
        d1, d2 = st.columns(2)
        d1.download_button("Unduh rekap (Excel)", buf.getvalue(), "rekap_approval.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        d2.download_button("Unduh rekap (CSV)", rekap.to_csv(index=False).encode("utf-8-sig"), "rekap_approval.csv", "text/csv")
        if st.button("Reset semua status", key="btn_reset"):
            del st.session_state["wf"], st.session_state["wf_log"]; st.rerun()

    with tabs[2]:
        st.markdown("**Alur persetujuan berdasarkan level risiko (usulan — validasi ke mitra)**")
        st.dataframe(pd.DataFrame({"Level": list(SOP_ALUR), "Alur": list(SOP_ALUR.values()),
                                   "Dashboard": ["Wajib 2 tingkat, tampil paling atas", "1 tingkat", "1 tingkat, bisa massal"]}),
                     hide_index=True, width="stretch")
        st.markdown("""**Hak akses**
- **Teknisi** — melihat laporan yang ditolak dan mengajukan ulang dengan ringkasan revisi.
- **Admin** — verifikasi laporan; Approve (Medium/Low langsung sah, High diteruskan ke Pimpinan) atau Reject dengan catatan.
- **Pimpinan** — pengesahan akhir laporan High Risk.
- **Pengunjung publik** — tidak mengakses dashboard ini.""")

# ================================================================== 2. EVALUASI & UAT
elif halaman == HALAMAN[1]:
    info("""**Resume CP:** *memvalidasi alur dashboard secara menyeluruh melalui UAT bersama mitra sebelum pengesahan akhir (sign-off)*, mencatat keterbatasan, dan menguji sensitivitas ambang.
**UAT:** UAT-2.5 (evaluasi otomatis & checklist UAT).
**Penerapan:** (1) uji otomatis konsistensi data & engine, (2) checklist UAT yang diisi bersama mitra, (3) ringkasan hipotesis, sensitivitas, dan keterbatasan.""")
    nilai = scored[scored["skor"].notna()].copy()
    pr = priority_sort(scored)
    tabs = st.tabs(["Uji otomatis", "UAT bersama mitra", "Hipotesis, sensitivitas & keterbatasan"])

    with tabs[0]:
        ganggu = scored["gangguan_kabel"].astype(bool)
        seg_ulang = scored.apply(lambda r: "Palaran/Samarinda" if r.lat > -0.65 else "Muara Jawa" if r.lat < -0.76 else "Sanga-Sanga", axis=1)
        lv_ulang = nilai["skor"].map(lambda x: level_of(x, 15, 8))
        urut_level = pr["level"].map({"High": 0, "Medium": 1, "Low": 2}).is_monotonic_increasing
        urut_skor = all(g["skor"].is_monotonic_decreasing for _, g in pr.groupby("level"))
        checks = {
            "Data: jumlah record = 31 (sesuai Resume CP)": len(df) == 31,
            "Data: temuan gangguan = 20 (sesuai Resume CP)": int(ganggu.sum()) == 20,
            "Data: tidak ada duplikat (tanggal+waktu+koordinat+kondisi)": not df.duplicated(["tanggal", "waktu", "lat", "lon", "kondisi"]).any(),
            "Data: segmen konsisten dengan aturan koordinat": bool((seg_ulang == scored["segmen"]).all()),
            "Aturan: semua nilai L dan C berada pada skala 1–5": bool(rules[["L", "C"]].apply(lambda s: s.between(1, 5)).all().all()),
            "Engine: setiap temuan gangguan memiliki skor": bool(scored.loc[ganggu, "skor"].notna().all()),
            "Engine: record non-gangguan tidak dinilai": bool(scored.loc[~ganggu, "skor"].isna().all()),
            "Engine: skor = L × C untuk semua record dinilai": bool((nilai["skor"] == nilai["L"] * nilai["C"]).all()),
            "Engine: level sesuai ambang CP (High ≥ 15, Medium 8–14, Low < 8)": bool((lv_ulang == nilai["level"]).all()),
            "Sorting: urutan level High → Medium → Low": bool(urut_level),
            "Sorting: di dalam level, skor menurun": bool(urut_skor),
            "Sorting: nomor prioritas unik 1..n": bool(pr["prioritas"].tolist() == list(range(1, len(pr) + 1))),
        }
        if "wf" in st.session_state:
            checks["Workflow: jumlah laporan di antrean = jumlah record dinilai"] = len(st.session_state["wf"]) == len(nilai)
        lulus = sum(checks.values())
        m = st.columns(3)
        m[0].metric("Uji lulus", f"{lulus} / {len(checks)}"); m[1].metric("Record dinilai", len(nilai))
        m[2].metric("Record bertanda flag", int((df["flag"] != "").sum()))
        for k, v in checks.items():
            (st.success if v else st.error)(("✅ " if v else "❌ ") + k)
        st.caption("Uji workflow baru muncul setelah halaman 1 dibuka pada sesi ini (13/13); sebelumnya 12/12.")
        fl = df[df["flag"] != ""][["id", "sumber", "no", "flag"]]
        if len(fl):
            st.markdown("**Record yang masih bertanda flag (perlu konfirmasi mitra saat UAT)**")
            st.dataframe(fl, hide_index=True, width="stretch")

    with tabs[1]:
        st.markdown("Checklist ini diisi **bersama mitra (Supervisor/Engineer/Admin)**. Hasil akhir menjadi dasar sign-off.")
        if "uat" not in st.session_state:
            items = [
                ("U01", "Unggah taskforce_clean.csv", "Data terbaca; pesan error jelas bila kolom wajib hilang"),
                ("U02", "Tabel aturan L×C dapat diedit dan disetujui mitra", "Nilai L dan C per kategori sesuai penilaian mitra"),
                ("U03", "Skor dan level risiko benar", "Skor = L×C; warna High/Medium/Low sesuai ambang"),
                ("U04", "Priority Sorting", "Insiden High berada di baris teratas tabel"),
                ("U05", "Peta insiden", "Koordinat dan segmen sesuai kondisi lapangan"),
                ("U06", "Alur approval High", "Teknisi → Admin → Pimpinan berjalan; Reject wajib catatan"),
                ("U07", "Alur approval Medium dan Low", "Admin saja; Low dapat disetujui massal"),
                ("U08", "Audit trail", "Setiap aksi tercatat (waktu, peran, aksi, catatan)"),
                ("U09", "Ekspor rekap", "File Excel dan CSV terbuka dan isinya benar"),
                ("U10", "Rekomendasi preventif", "Tindakan per kategori divalidasi Supervisor/Engineer"),
                ("U11", "Pengukuran waktu H₂ bersama Admin", "Minimal 6 pasangan, disarankan ≥ 10 ulangan"),
            ]
            st.session_state["uat"] = pd.DataFrame(items, columns=["kode", "skenario", "kriteria lulus"]).assign(status="Belum diuji", catatan="")
        ed = st.data_editor(st.session_state["uat"], hide_index=True, width="stretch", key="uat_editor",
                            disabled=["kode", "skenario", "kriteria lulus"],
                            column_config={"status": st.column_config.SelectboxColumn(options=["Belum diuji", "Lulus", "Gagal"], required=True)})
        st.session_state["uat"] = ed
        n_l, n_g, n_b = int((ed["status"] == "Lulus").sum()), int((ed["status"] == "Gagal").sum()), int((ed["status"] == "Belum diuji").sum())
        m = st.columns(3); m[0].metric("Lulus", n_l); m[1].metric("Gagal", n_g); m[2].metric("Belum diuji", n_b)
        c1, c2 = st.columns(2)
        penguji = c1.text_input("Nama penguji / wakil mitra"); tgl = c2.date_input("Tanggal UAT")
        if n_g == 0 and n_b == 0:
            st.success("Semua skenario lulus — siap diajukan untuk sign-off.")
        else:
            st.info("Sign-off belum bisa diajukan: masih ada skenario gagal atau belum diuji.")
        out = ed.assign(penguji=penguji, tanggal_uat=str(tgl))
        st.download_button("Unduh hasil UAT (CSV)", out.to_csv(index=False).encode("utf-8-sig"), "hasil_uat.csv", "text/csv")
        st.caption("Isi checklist hanya tersimpan di sesi browser ini — unduh sebelum menutup halaman.")

    with tabs[2]:
        st.markdown("**H₁ — perbedaan kerawanan antar segmen (Palaran/Samarinda vs Sanga-Sanga)**")
        ga = nilai.loc[nilai.segmen == "Palaran/Samarinda", "skor"].values
        gb = nilai.loc[nilai.segmen == "Sanga-Sanga", "skor"].values
        if len(ga) >= 2 and len(gb) >= 2:
            u = stats.mannwhitneyu(ga, gb, alternative="two-sided"); obs, pp = perm_test(ga, gb)
            m = st.columns(4)
            m[0].metric("n (Palaran / Sanga-Sanga)", f"{len(ga)} / {len(gb)}"); m[1].metric("p Mann-Whitney", f"{u.pvalue:.3f}")
            m[2].metric("p permutasi", f"{pp:.3f}"); m[3].metric("Cliff's δ", f"{cliffs_delta(ga, gb):.2f}")
            if max(u.pvalue, pp) < 0.05:
                st.success("H₀ ditolak: skor kedua segmen berbeda (α = 0,05).")
            else:
                st.info("Gagal menolak H₀: perbedaan belum terbukti signifikan. Ini bukan bukti kedua segmen sama — datanya sedikit.")
        else:
            st.warning("Salah satu segmen punya < 2 temuan dinilai, H₁ belum bisa dihitung.")
        st.markdown("**H₂ — efisiensi pemilahan otomatis vs manual**")
        st.info("Status: menunggu pengukuran riil bersama Admin (skenario U11). Pengujian H₂ dilakukan di Modul 1 (tahap 8, tab Uji H₂). Data DEMO tidak boleh masuk laporan.")
        st.markdown("**Sensitivitas ambang High**")
        rows = []
        for hm in (14, 15, 16):
            lv = nilai["skor"].map(lambda x: level_of(x, hm, 8))
            rows.append(dict(ambang_high=f"≥{hm}", High=int((lv == "High").sum()), Medium=int((lv == "Medium").sum()), Low=int((lv == "Low").sum())))
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.markdown("**Keterbatasan (untuk bab pembahasan)**")
        st.markdown(
            "- Hanya 31 record dari 3 hari patroli; 20 record dinilai risikonya, sehingga uji inferensial bersifat eksploratif.\n"
            "- Temuan dalam satu patroli saling berdekatan (bukan sampel independen penuh), p-value cenderung terlalu optimis.\n"
            "- Segmen Muara Jawa hanya memuat titik awal patroli tanpa temuan bernilai, sehingga H₁ memakai Palaran vs Sanga-Sanga.\n"
            "- Nilai L dan C serta rekomendasi preventif masih draf sampai divalidasi mitra.\n"
            "- Foto bukti tidak ikut terekstrak dari PDF, dan peran pengguna masih simulasi (belum ada autentikasi).\n"
            "- Status approval hanya tersimpan di sesi browser, bukan database permanen.")

# ================================================================== 3. DEPLOYMENT
else:
    info("""**Resume CP:** autentikasi dan penyimpanan permanen disebut sebagai *pengembangan lanjutan*; prototipe berjalan sebagai dashboard Streamlit untuk Admin Lintasarta Samarinda.
**UAT:** UAT-2.6 (kesiapan lingkungan & deployment).
**Penerapan:** memeriksa kesiapan lingkungan, memberi langkah deploy (Streamlit Community Cloud atau Docker), berkas konfigurasi siap pakai, dan daftar batasan sebelum dipakai produksi.""")
    REQ = {"streamlit": "1.50", "pandas": "2.0", "numpy": "1.24", "plotly": "5.24", "scipy": "1.11", "openpyxl": "3.1"}
    def _v(s): return tuple(int(x) for x in _re.findall(r"\d+", s)[:2])
    tabs = st.tabs(["Kesiapan lingkungan", "Langkah deploy", "Berkas konfigurasi", "Batasan produksi"])

    with tabs[0]:
        st.markdown(f"**Python:** `{_sys.version.split()[0]}` (disarankan 3.11 atau 3.12)")
        rows = []
        for pkg, minv in REQ.items():
            try:
                cur = _md.version(pkg); ok = _v(cur) >= _v(minv)
            except _md.PackageNotFoundError:
                cur, ok = "tidak terpasang", False
            rows.append(dict(paket=pkg, minimal=f">={minv}", terpasang=cur, status="✅ OK" if ok else "❌ Perlu diperbarui"))
        rd = pd.DataFrame(rows)
        st.dataframe(rd, hide_index=True, width="stretch")
        if rd["status"].str.startswith("✅").all():
            st.success("Semua dependensi sesuai requirements.txt.")
        else:
            st.error("Ada dependensi yang belum memenuhi requirements.txt.")
        st.caption("`width='stretch'` pada tabel/grafik membutuhkan Streamlit ≥ 1.50 dan `px.scatter_map` membutuhkan Plotly ≥ 5.24.")
        st.markdown("**Berkas yang harus ada di repositori:** `app.py` (Modul 1), `app_modul2.py` (Modul 2), `requirements.txt`. "
                    "`clean_taskforce.py` dan `parse.py` hanya untuk proses cleaning lokal (path `/mnt/project/...`), bukan untuk dijalankan di server.")

    with tabs[1]:
        st.markdown("**Opsi A — Streamlit Community Cloud**")
        st.markdown("1. Buat repositori GitHub (disarankan **private**, karena data jaringan perusahaan) berisi `app.py`, `app_modul2.py`, `requirements.txt`, dan `.streamlit/config.toml`.\n"
                    "2. Jangan commit `taskforce_clean.csv` bila data bersifat internal; dashboard memintanya lewat unggahan.\n"
                    "3. Buka share.streamlit.io, login GitHub, pilih *New app*, pilih repositori, branch, dan file utama (`app.py` untuk Modul 1 atau `app_modul2.py` untuk Modul 2).\n"
                    "4. Pilih Python 3.11/3.12 pada *Advanced settings*, lalu *Deploy*.\n"
                    "5. Atur akses (hanya email tertentu) di pengaturan *Sharing*, lalu jalankan UAT pada URL hasil deploy.")
        st.markdown("**Opsi B — Server sendiri / Docker (disarankan bila data harus tetap di jaringan perusahaan)**")
        st.code("docker build -t risiko-fiber .\ndocker run -d -p 8501:8501 --name risiko-fiber risiko-fiber", language="bash")
        st.markdown("**Opsi C — Lokal untuk demo**")
        st.code("pip install -r requirements.txt\nstreamlit run app.py          # Modul 1\nstreamlit run app_modul2.py   # Modul 2", language="bash")

    with tabs[2]:
        cfg = "[server]\nheadless = true\nmaxUploadSize = 10\n\n[browser]\ngatherUsageStats = false\n"
        dock = ("FROM python:3.12-slim\nWORKDIR /app\nCOPY requirements.txt .\nRUN pip install --no-cache-dir -r requirements.txt\n"
                "COPY app.py app_modul2.py ./\nCOPY .streamlit .streamlit\nEXPOSE 8501 8502\n"
                'CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]\n')
        st.markdown("**`.streamlit/config.toml`**"); st.code(cfg, language="toml")
        st.download_button("Unduh config.toml", cfg, "config.toml", "text/plain")
        st.markdown("**`Dockerfile`**"); st.code(dock, language="docker")
        st.download_button("Unduh Dockerfile", dock, "Dockerfile", "text/plain")
        st.caption("Untuk menjalankan Modul 2 di Docker, ganti `app.py` pada baris CMD menjadi `app_modul2.py`.")

    with tabs[3]:
        st.warning("Prototipe ini belum siap sebagai sistem produksi tanpa pengembangan lanjutan berikut.")
        st.dataframe(pd.DataFrame({
            "Batasan saat ini": ["Peran Teknisi/Admin/Pimpinan hanya pilihan (simulasi)", "Status approval dan audit trail hilang saat refresh/restart",
                                 "Data harus diunggah ulang tiap sesi", "Foto bukti belum tersedia", "Nilai L×C dan rekomendasi masih draf"],
            "Pengembangan lanjutan": ["Login sungguhan (mis. st.login/OIDC atau streamlit-authenticator) dengan hak akses per peran",
                                      "Simpan ke database (SQLite/PostgreSQL) dan cadangkan berkala", "Hubungkan ke sumber data tetap atau database",
                                      "Form mobile dengan unggah foto dan GPS otomatis", "Validasi tertulis Supervisor/Engineer mitra sebelum sign-off"]}),
            hide_index=True, width="stretch")
        st.markdown("**Daftar periksa sebelum go-live**")
        for i, t in enumerate(["UAT di halaman 2 semua Lulus dan hasilnya diunduh", "Nilai L×C dan ambang risiko disahkan mitra",
                               "Repositori/server bersifat privat dan akses dibatasi", "Autentikasi dan penyimpanan permanen aktif (bila dipakai operasional)",
                               "Penanggung jawab pemeliharaan aplikasi ditetapkan"]):
            st.checkbox(t, key=f"golive_{i}")