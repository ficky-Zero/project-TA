"""Cleaning 3 file Task Force (hasil ekstraksi PDF) -> 1 tabel terstruktur.
Tahap: parse blok -> ambil NO/waktu/koordinat dengan regex -> perbaiki format -> deteksi duplikat
-> deteksi outlier IQR -> koreksi typo -> klasifikasi kata kunci."""
import re, pandas as pd, numpy as np
from parse import blocks, FILES

# ---- 1. teks kondisi/lokasi: PDF mengacak kolom, sehingga disusun ulang dan diverifikasi manual per record
TXT = {
"09-Sep MJW-PAL": {
 1:("Jl. Houling Batubara","Sanga-Sanga","Patroli MJW-PAL siang ini termonitor cuaca cerah berawan, tidak ditemukan titik api."),
 2:("Unnamed Road","","Patroli MJW-PAL siang ini termonitor cuaca cerah berawan, tidak ditemukan titik api."),
 3:("Unnamed Road","","Patroli MJW-PAL siang ini termonitor cuaca cerah berawan, tidak ditemukan titik api."),
 4:("","Sanga-Sanga","Patroli MJW-PAL siang ini termonitor cuaca cerah berawan, tidak ditemukan titik api."),
 5:("Unnamed Road","Sanga-Sanga","Patroli MJW-PAL siang ini termonitor cuaca cerah berawan, tidak ditemukan titik api."),
 6:("Unnamed Road","Sanga-Sanga","Patroli MJW-PAL siang ini termonitor cuaca cerah berawan, tidak ditemukan titik api."),
 7:("Dondang","Muara Jawa","Tim SMD change shift tim BPP untuk posko antisipasi karhutla & vandalism MJW-PAL."),
 8:("Jalan Kawasan","","Ditemukan titik api di seberang jalur kabel, saat ini sedang progres pemadaman."),
 9:("Jalan Kawasan","","Pengecekan dampak kebakaran vegetasi kering terhadap keamanan kabel melintas."),
 10:("Jalan Kawasan","","Pengawasan kondisi tiang penyangga dan jalur jaringan kabel lintas kawasan pada sore hari guna memastikan tidak ada potensi gangguan dari pohon di sekitarnya."),
},
"11-Sep MJW-SMD": {
 1:("Dondang","Muara Jawa","Tim akan pergi menuju lokasi patroli/titik pengamatan."),
 2:("Jalan Kawasan","","Terpantau adanya bekas kebakaran pada area lahan. Kondisi api saat ini sudah padam dan tidak terlihat adanya titik api aktif di sekitar lokasi."),
 3:("Jalan Kawasan","","Terpantau adanya bekas kebakaran pada area tebing/lahan. Kondisi api saat ini sudah padam dan tidak terlihat adanya titik api aktif di sekitar lokasi. Vegetasi di [teks terpotong]"),
 4:("Jalan Kawasan","","Terpantau adanya bekas kebakaran pada area tebing/lahan. Kondisi api saat ini sudah padam dan tidak terlihat adanya titik api aktif di sekitar lokasi."),
 5:("Jalan Provinsi","Samarinda","Tim patroli menemukan kabel LA menurun dan terdapat 3 tiang LA hilang."),
 6:("Jalan Kawasan","","Tim patroli menemukan titik panas & aktivitas P3. Posisi titik panas berada di seberang jalur kabel LA & EBTEL."),
 7:("Jalan Kawasan","","Tim patroli melakukan pembersihan ranting-ranting di jalur kabel LA."),
 8:("Jalan Provinsi","Samarinda","Tim tidak menemukan titik panas & aktivitas P3."),
 9:("Jalan Provinsi","Samarinda","Tim tidak menemukan titik panas & aktivitas P3."),
 10:("Jalan Provinsi","Samarinda","Terpantau adanya bekas lahan kebakaran. Kondisi api saat ini sudah padam dan tidak ada titik api di lokasi."),
},
"16-Sep MJW-PAL": {
 1:("Dondang","Muara Jawa","Tim akan pergi menuju lokasi patroli/titik pengamatan."),
 2:("Jl. Ampera, RW Makmur","Palaran","Tim patroli menemukan adanya kabel tertimbun tanah."),
 3:("Jl. Ampera, RW Makmur","Palaran","Tim patroli menemukan perlu pengencangan kabel agar aman, dan terdapat breaket kabel di tiang terlepas."),
 4:("Jl. Ampera, RW Makmur","Palaran","Tim menemukan bahwa kabel tertimbun dan ketarik tanaman/vegetasi sekitar."),
 5:("Jl. Samarinda-Sanga-Sanga-Handil Bakti","Palaran","Tim menemukan bahwa kabel mengendor hingga menyentuh tanah."),
 6:("Jl. Samarinda-Sanga-Sanga-Handil Bakti","Palaran","Tim patroli menemukan kabel tertimpa pohon kering dan tertarik tanaman/vegetasi sekitar."),
 7:("Jl. Samarinda-Sanga-Sanga-Handil Bakti","Palaran","Tim patroli menemukan kabel menurun dikarenakan terlepas dari breaket."),
 8:("Jl. Samarinda-Sanga-Sanga-Handil Bakti","Palaran","Tim patroli menemukan bahwa perlu pengencangan kabel, karena kabel kendor/menurun."),
 9:("Bukuan","Palaran","Tim patroli menemukan kabel kendor dan tertarik tanaman/vegetasi sekitar."),
 10:("Bukuan","Palaran","Tim menemukan tiang LA miring."),
 11:("Bukuan","Palaran","Tim patroli menemukan kabel kendor dan tertarik tanaman/vegetasi sekitar."),
 12:("Bukuan","Palaran","Tim patroli menemukan kabel kendor dan tertarik tanaman/vegetasi sekitar."),
}}
DATE={"09-Sep MJW-PAL":"2026-09-09","11-Sep MJW-SMD":"2026-09-11","16-Sep MJW-PAL":"2026-09-16"}

LAT=re.compile(r'(-?\d\.\d{3,})\s*(?:°)?\s*(S)?\b')
LON=re.compile(r'(\d{3}\.\d{3,})\s*°?\s*E?')
def fix_time(t):
    t=t.replace('.',':'); p=t.split(':')
    if len(p[1])==3: p[1]=p[1][:2]; p=[p[0],p[1],p[2]] if len(p)>2 else p   # "14:222.17"
    return ':'.join(x.zfill(2)[:2] for x in p)+('' if len(p)==3 else ':00')

rows=[]
for src,path in FILES.items():
    for no,b in enumerate([x for x in blocks(path)[1:] if ' '.join(x).strip()],1):
        t=re.sub(r'\s+',' ',' '.join(b))
        lon=LON.search(t); lon_s=lon.group(1)
        t2=t.replace(lon.group(0),' ')
        lat=re.search(r'(-?\d\.\d{3,})',t2); lat_s=lat.group(1)
        t3=t2.replace(lat.group(1),' ')
        tm=re.search(r'\b(\d{1,2}[:.]\d{2,3}(?:[:.]\d{2})?)\b',re.sub(r'\b75\d{3}\b','',t3))
        jalan,kec,kond=TXT[src][no]
        lat_v=-abs(float(lat_s)); lon_v=float(lon_s)      # semua titik ada di belahan selatan (S)
        rows.append(dict(sumber=src,no=no,tanggal=DATE[src],waktu_raw=tm.group(1),waktu=fix_time(tm.group(1)),
            lat_raw=lat_s,lon_raw=lon_s,lat=lat_v,lon=lon_v,jalan=jalan,kecamatan=kec,kondisi=kond))
df=pd.DataFrame(rows)
log=[]
# ---- 2. tanda negatif / format waktu
fx=df[df.lat_raw.str.startswith('-')==False]
log.append(f"Lintang tanpa tanda minus (ditulis 'x° S') diubah ke negatif: {len(fx)} baris")
fw=df[df.waktu_raw.str.contains(r'\.|\d{3}')]
log.append(f"Format waktu tidak baku (titik/3 digit menit) diseragamkan: {len(fw)} baris")
# ---- 3. duplikat (koordinat+waktu+kondisi sama)
dup=df.duplicated(['tanggal','waktu','lat','lon','kondisi'],keep='first')
log.append("Duplikat dihapus: "+', '.join(f"{s} no.{n}" for s,n in df[dup][['sumber','no']].values))
df['flag']=''
df=df[~dup].copy()
# ---- 4. outlier IQR pada koordinat (materi suplemen: Q1-1.5*IQR, Q3+1.5*IQR)
def iqr_bounds(s):
    q1,q3=s.quantile(.25),s.quantile(.75); i=q3-q1; return q1-1.5*i,q3+1.5*i
lo,hi=iqr_bounds(df.lon)
out=df[(df.lon<lo)|(df.lon>hi)]
log.append(f"IQR longitude: batas [{lo:.4f}, {hi:.4f}] -> outlier: "+', '.join(f"{s} no.{n} ({v})" for s,n,v in out[['sumber','no','lon']].values))
# koreksi typo: 117.1194398 -> 117.194398 (digit '1' berlebih; cocok dengan titik tetangga 117.1935 dan 117.2005)
m=(df.sumber=='16-Sep MJW-PAL')&(df.no==8)
df.loc[m,'lon']=117.194398; df.loc[m,'flag']+='lon_dikoreksi(typo 117.1194398);'
# ---- 5. flag kecurigaan
m=(df.sumber=='11-Sep MJW-SMD')&(df.no==10)
df.loc[m,'flag']+='waktu_sama_dgn_no8(17:10:18);label_lokasi_Samarinda_tapi_koordinat_dekat_titik_Kutai_Kartanegara;'
m=(df.sumber=='11-Sep MJW-SMD')&(df.no==3)
df.loc[m,'flag']+='teks_terpotong;'
df.loc[df.kecamatan=='','flag']+='kecamatan_kosong_di_sumber;'
# ---- 6. segmen dari koordinat (bukan dari teks alamat, karena alamat sering kosong/tidak konsisten)
def seg(r):
    if r.lat>-0.65: return 'Palaran/Samarinda'
    if r.lat<-0.76: return 'Muara Jawa'
    return 'Sanga-Sanga'
df['segmen']=df.apply(seg,axis=1)
# ---- 7. klasifikasi kata kunci
def kat(k):
    k=k.lower()
    if 'menuju lokasi' in k or 'change shift' in k: return 'Kegiatan rutin'
    if 'tidak ditemukan titik api' in k or 'tidak menemukan titik panas' in k: return 'Aman / tidak ada temuan'
    if 'ditemukan titik api' in k or 'titik panas &' in k: return 'Kebakaran aktif / titik panas'
    if 'bekas' in k and 'kebakaran' in k: return 'Bekas kebakaran'
    if 'dampak kebakaran' in k: return 'Bekas kebakaran'
    if 'tiang' in k and 'hilang' in k: return 'Tiang LA hilang'
    if 'tiang la miring' in k: return 'Tiang LA miring'
    if 'pohon kering' in k: return 'Kabel tertimpa pohon'
    if 'tertimbun' in k: return 'Kabel tertimbun tanah'
    if 'tertarik' in k or 'ketarik' in k: return 'Kabel tertarik vegetasi'
    if 'breaket' in k: return 'Breaket lepas'
    if 'kendor' in k or 'mengendor' in k or 'menurun' in k: return 'Kabel kendor/menurun'
    if 'ranting' in k: return 'Pembersihan vegetasi'
    if 'pengawasan' in k: return 'Pengawasan jalur'
    return 'Lainnya'
df['kategori']=df.kondisi.map(kat)
FAK={'Kebakaran aktif / titik panas':'Kebakaran (karhutla/P3)','Bekas kebakaran':'Kebakaran (karhutla/P3)',
 'Kabel tertimpa pohon':'Vegetasi/alam','Kabel tertarik vegetasi':'Vegetasi/alam','Pembersihan vegetasi':'Vegetasi/alam',
 'Kabel tertimbun tanah':'Tanah/alam','Kabel kendor/menurun':'Struktural/pemasangan','Breaket lepas':'Struktural/pemasangan',
 'Tiang LA miring':'Struktural/pemasangan','Tiang LA hilang':'Vandalisme/kehilangan (dugaan)'}
df['faktor']=df.kategori.map(FAK).fillna('Tidak ada gangguan')
df['gangguan_kabel']=~df.kategori.isin(['Kegiatan rutin','Aman / tidak ada temuan','Pengawasan jalur'])
df['datetime']=pd.to_datetime(df.tanggal+' '+df.waktu)
df=df.sort_values('datetime').reset_index(drop=True); df.insert(0,'id',range(1,len(df)+1))
df['foto_bukti']=''   # kolom kosong: foto tidak ikut terekstrak dari PDF
cols=['id','sumber','no','datetime','tanggal','waktu','lat','lon','segmen','kecamatan','jalan','kondisi','kategori','faktor','gangguan_kabel','flag','lat_raw','lon_raw','waktu_raw','foto_bukti']
df[cols].to_csv('/mnt/user-data/outputs/taskforce_clean.csv',index=False,encoding='utf-8-sig')
open('/mnt/user-data/outputs/cleaning_log.txt','w').write('\n'.join(log)+f"\nTotal baris mentah: 32 -> bersih: {len(df)}\n")
print('\n'.join(log)); print(len(df))
print(df[['id','sumber','no','waktu','lat','lon','segmen','kategori','faktor','flag']].to_string())
print(df.groupby('segmen').size()); print(df.kategori.value_counts())
