# ============================================================
# 1. IMPORT & KONFIGURASI
# ============================================================
import os
import re
import glob
import zipfile
import tempfile
from functools import reduce

import pandas as pd

DATA_DIR = "data_uber"        # folder tempat CSV/ZIP berada
PEMBULATAN_MENIT = 5          # interval dibulatkan ke kelipatan ini (jadwal operasional)
MIN_EVENT_TITIK = 30          # minimal pickup di titik tersibuk agar dipakai
CONTOH_INPUT = [20, 30, 50]   # input contoh dari soal


# %%
# ============================================================
# 2. ALGORITMA EUCLIDEAN (MANUAL, TANPA math.gcd)
# ============================================================
def euclid_gcd(a, b, catat_langkah=None):
    """
    FPB(a, b) dengan Algoritma Euclidean (iteratif).

        gcd(a, b) = gcd(b, a mod b),   berhenti saat b == 0

    Jika `catat_langkah` berupa list, setiap langkah dicatat sebagai
    tuple (a, b, q, r) yang bermakna  a = q*b + r.
    """
    if a <= 0 or b <= 0:
        raise ValueError("Interval harus bilangan bulat positif (menit).")
    while b != 0:
        q, r = a // b, a % b
        if catat_langkah is not None:
            catat_langkah.append((a, b, q, r))
        a, b = b, r
    return a


def fpb_banyak_bilangan(daftar, verbose=True):
    """
    FPB dari banyak bilangan: gcd(x1, x2, ..., xn)
    = gcd(gcd(x1, x2), x3) ... (dilipat dari kiri ke kanan).
    Mengembalikan (hasil_fpb, total_langkah).
    """
    if len(daftar) < 2:
        raise ValueError("Minimal dua interval diperlukan.")
    hasil, total = daftar[0], 0
    for i, x in enumerate(daftar[1:], start=1):
        langkah = []
        baru = euclid_gcd(hasil, x, langkah)
        total += len(langkah)
        if verbose:
            print(f"\nTahap {i}: FPB({hasil}, {x})")
            for (a, b, q, r) in langkah:
                print(f"   {a:>6} = {q:>4} x {b:<6} + {r}")
            print(f"   -> FPB({hasil}, {x}) = {baru}")
        hasil = baru
    return hasil, total


def kpk(a, b):
    """KPK memakai FPB Euclidean: lcm(a,b) = a*b / gcd(a,b)."""
    return a // euclid_gcd(a, b) * b


# %%
# ============================================================
# 3. PEMUATAN DATASET (NYC FHV / Uber Pickups)
# ============================================================
def siapkan_csv(dir_data):
    """Ekstrak semua ZIP lalu kembalikan daftar path CSV operator."""
    tmp = tempfile.mkdtemp(prefix="fhv_")
    for z in glob.glob(os.path.join(dir_data, "**", "*.zip"), recursive=True):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(os.path.join(tmp, os.path.basename(z)))
    semua = glob.glob(os.path.join(dir_data, "**", "*.csv"), recursive=True)
    semua += glob.glob(os.path.join(tmp, "**", "*.csv"), recursive=True)
    # FHV-services = ringkasan harian semua basis (skema berbeda), tidak dipakai
    return sorted(p for p in set(semua)
                  if os.path.isfile(p) and "FHV-services" not in p)


def nama_operator(path):
    nama = os.path.basename(path).replace(".csv", "")
    nama = re.sub(r"^([0-9a-f]{8}-)?(other-)?", "", nama)
    return nama.split("_")[0]


def baca_pickup(path):
    """Baca satu CSV operator -> DataFrame[waktu, lokasi]; skema tiap file berbeda."""
    df = pd.read_csv(path, dtype=str, on_bad_lines="skip",
                     skipinitialspace=True, encoding="latin-1")
    df.columns = [c.strip() for c in df.columns]
    kol = list(df.columns)

    if "time_of_trip" in kol:                       # Lyft: lat/lng
        waktu = pd.to_datetime(df["time_of_trip"], errors="coerce")
        lokasi = df["start_lat"].str[:6] + "," + df["start_lng"].str[:7]
    else:
        kd = next(c for c in kol if c.lower() == "date")
        kt = next(c for c in kol if c.lower() == "time")
        waktu = pd.to_datetime(df[kd].str.strip() + " " + df[kt].str.strip(),
                               errors="coerce", format="mixed")
        if "PuFrom" in kol:                          # Dial7
            lokasi = df["Address"].str.strip() + " " + df["Street"].str.strip()
        elif "Street_Address" in kol:                # Skyline
            lokasi = df["Street_Address"]
        else:                                        # kolom alamat pertama
            lokasi = df[next(c for c in kol if c.lower() not in ("date", "time"))]
        lokasi = lokasi.astype(str).str.strip().str.upper()

    out = pd.DataFrame({"waktu": waktu, "lokasi": lokasi}).dropna()
    return out.sort_values("waktu")


def interval_dari_data(df):
    """
    Interval keberangkatan (menit) satu moda:
      - Titik pickup tersibuk dianggap 'halte' operator tsb.
      - Interval = median selang antar-keberangkatan berurutan pada hari yang sama.
      - Bila data titik tersibuk < MIN_EVENT_TITIK, dipakai seluruh data operator.
      - Dibulatkan ke kelipatan PEMBULATAN_MENIT (minimal sebesar itu).
    """
    vc = df["lokasi"].value_counts()
    sub = df[df["lokasi"] == vc.index[0]] if vc.iloc[0] >= MIN_EVENT_TITIK else df
    sub = sub.sort_values("waktu")
    selang = sub["waktu"].diff().dt.total_seconds().div(60)
    sama_hari = sub["waktu"].dt.date == sub["waktu"].shift().dt.date
    selang = selang[sama_hari & (selang > 0)]
    median = float(selang.median())
    bulat = max(PEMBULATAN_MENIT, int(round(median / PEMBULATAN_MENIT)) * PEMBULATAN_MENIT)
    return bulat, round(median, 1), len(sub)


def muat_interval_operator():
    daftar_csv = siapkan_csv(DATA_DIR) if os.path.isdir(DATA_DIR) else []
    if not daftar_csv:
        try:                                     
            from google.colab import files
            print("Unggah file CSV/ZIP dataset (atau Cancel untuk memakai contoh)...")
            os.makedirs(DATA_DIR, exist_ok=True)
            for nama, isi in files.upload().items():
                with open(os.path.join(DATA_DIR, nama), "wb") as f:
                    f.write(isi)
            daftar_csv = siapkan_csv(DATA_DIR)
        except Exception:
            pass
    if not daftar_csv:
        return None

    baris = []
    for p in daftar_csv:
        try:
            interval, median, n = interval_dari_data(baca_pickup(p))
            baris.append({"Moda/Operator": nama_operator(p),
                          "Median selang (mnt)": median,
                          "Data dipakai": n,
                          "Interval (mnt)": interval})
        except Exception as e:
            print(f"  [lewati] {os.path.basename(p)}: {e}")
    return pd.DataFrame(baris)


# %%
# ============================================================
# 4. ANALISIS KOMPLEKSITAS O(log(min(a, b)))
# ============================================================
def analisis_kompleksitas(pasangan):
    import math
    print("\n" + "=" * 62)
    print("ANALISIS KOMPLEKSITAS  O(log(min(a, b)))")
    print("=" * 62)
    print("Teorema Lame: jumlah langkah <= ~ 4,785 * log10(min(a,b)) + 1,6")
    print("Kasus terburuk: dua bilangan Fibonacci berurutan.\n")
    print(f"{'a':>8} {'b':>8} {'langkah':>8} {'log2(min)':>10}  {'batas Lame':>10}")
    for a, b in pasangan:
        langkah = []
        euclid_gcd(a, b, langkah)
        m = min(a, b)
        print(f"{a:>8} {b:>8} {len(langkah):>8} {math.log2(m):>10.2f}  "
              f"{4.785 * math.log10(m) + 1.6:>10.2f}")
    print("""
Penjelasan singkat:
 - Tiap dua langkah, nilai 'a mod b' selalu < setengah dari a. Maka ukuran
   masalah menyusut minimal separuh setiap dua iterasi.
 - Dari min(a,b) hingga 0 dibutuhkan paling banyak ~ 2*log2(min(a,b)) iterasi
   -> T(n) = O(log(min(a,b))).
 - Setiap iterasi hanya satu pembagian + sisa bagi (O(1)); memori O(1) (iteratif).
 - Untuk n interval, FPB dilipat n-1 kali: O(n * log(max)) -- jauh lebih
   efisien daripada mencoba semua faktor (O(min(a,b))).""")


# %%
# ============================================================
# 5. PROGRAM UTAMA
# ============================================================
def tampilkan_hasil(interval, label):
    print("=" * 62)
    print(f"PROSES ALGORITMA EUCLIDEAN  ({label})")
    print("=" * 62)
    print(f"Interval Keberangkatan: {interval}")
    fpb, total = fpb_banyak_bilangan(interval)

    print("\n" + "-" * 62)
    print(f"Interval Keberangkatan: {interval}")
    print(f"FPB (GCD): {fpb} menit  (total {total} langkah pembagian)")
    kel = reduce(kpk, interval)
    print(f"KPK (keberangkatan serentak berikutnya): {kel} menit")
    print("\nKesimpulan:")
    print(f"Seluruh moda transportasi memiliki interval waktu bersama setiap "
          f"{fpb} menit berdasarkan hasil perhitungan Algoritma Euclidean.")
    return fpb


def main():
    # --- Bagian A: contoh dari soal ---
    tampilkan_hasil(CONTOH_INPUT, "contoh input soal")

    # --- Bagian B: data nyata (dataset NYC) ---
    tabel = muat_interval_operator()
    if tabel is not None and len(tabel) >= 2:
        print("\n\n" + "#" * 62)
        print("INTERVAL KEBERANGKATAN DARI DATASET")
        print("#" * 62)
        try:
            from IPython.display import display
            display(tabel)
        except Exception:
            print(tabel.to_string(index=False))
        print()
        tampilkan_hasil([int(x) for x in tabel["Interval (mnt)"]], "dataset NYC")
    else:
        print("\n(Dataset tidak ditemukan -> hanya contoh input yang diproses.)")

    # --- Bagian C: analisis kompleksitas ---
    analisis_kompleksitas([(20, 30), (1071, 462), (144, 89), (1597, 987),
                           (10946, 6765), (1_000_000, 999_983)])


main()