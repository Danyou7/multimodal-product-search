# CLAUDE.md — Multimodal Product Search (CLIP)

## Tentang project ini

Mesin pencari produk fashion yang menerima **teks** ("kemeja flanel merah") atau **gambar** (foto produk) dan
mengembalikan produk paling mirip. Gambar dan teks diubah ke embedding di ruang yang sama dengan CLIP, lalu dicari
tetangga terdekatnya dengan FAISS. **Inti project ini adalah evaluasi retrieval yang terukur**, bukan sekadar demo.

Pemilik: Danu Tirta (GitHub: Danyou7). Project portofolio Data Science — kode, README, dan notebook harus rapi
dan bisa dibaca recruiter.

## Pertanyaan riset

1. Seberapa jauh pencarian semantik (CLIP) mengungguli pencarian kata kunci (TF-IDF atas nama produk)?
2. Bagaimana trade-off akurasi vs kecepatan antara model CLIP kecil dan besar?
3. Seberapa buruk CLIP asli untuk query **bahasa Indonesia**, dan mana solusi terbaik: CLIP multilingual atau
   menerjemahkan query ke bahasa Inggris dulu?
4. (Tahap lanjutan) Berapa kenaikan Recall@K setelah fine-tuning CLIP pada data produk?
5. Jenis query apa yang paling sering gagal (warna, pola, atribut detail, query terlalu spesifik)?

## Stack

- Python 3.11+, `requirements.txt`
- Model: `open_clip` / Hugging Face `transformers`
  - Baseline: CLIP ViT-B/32; pembanding: model yang lebih besar (mis. ViT-L/14)
  - Multilingual: model CLIP multilingual (pilih yang tersedia & berlisensi jelas; catat nama persisnya di README)
- Vector search: FAISS (`IndexFlatIP` di atas embedding yang dinormalisasi L2 = cosine similarity)
- Baseline kata kunci: scikit-learn `TfidfVectorizer`
- Analisis: pandas, numpy, scipy (bootstrap), matplotlib
- Demo: Gradio atau Streamlit, deploy ke Hugging Face Spaces
- Compute: harus bisa jalan di Google Colab gratis (GPU T4) untuk embedding; inference demo di CPU
- Test: pytest

## Dataset

**Fashion Product Images** (Kaggle) — ±44 ribu gambar + `styles.csv` (gender, masterCategory, subCategory,
articleType, baseColour, season, usage, productDisplayName).

- Gunakan versi gambar kecil untuk iterasi cepat; cek lisensi dataset dan tulis di README
- Bersihkan: baris tanpa gambar, gambar rusak, label kosong; catat berapa yang dibuang
- Simpan sampel tetap (mis. 10 ribu produk, stratified per `articleType`) untuk eksperimen cepat; jalankan versi
  penuh di akhir
- Split untuk fine-tuning: train / val / test **berdasarkan produk**, dan index pencarian untuk evaluasi hanya
  memakai produk test — produk yang dipakai fine-tuning tidak boleh muncul sebagai hasil evaluasi

## Struktur folder

```
multimodal-product-search/
├── CLAUDE.md
├── README.md
├── requirements.txt
├── configs/
│   └── experiments.yaml        # model x metode yang dijalankan
├── data/
│   ├── raw/                    # dataset Kaggle (di-gitignore)
│   └── processed/              # metadata bersih, split, sampel (parquet)
├── eval/
│   ├── text_queries.jsonl      # query teks + aturan relevansi (DISUSUN DANU)
│   └── results/                # hasil per run
├── artifacts/                  # embedding .npy & index FAISS (di-gitignore)
├── src/
│   ├── prepare_data.py         # bersih-bersih, sampling, split
│   ├── embed.py                # embedding gambar & teks, batch, cache ke .npy
│   ├── index.py                # bangun & simpan index FAISS
│   ├── search.py               # fungsi search(text|image, k)
│   ├── baselines.py            # TF-IDF keyword search
│   ├── translate.py            # terjemahan query id -> en (untuk RQ3)
│   ├── finetune.py             # fine-tuning kontrastif (tahap lanjutan)
│   └── evaluate.py             # metrik, bootstrap, simpan hasil
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_results_analysis.ipynb
│   └── 03_error_analysis.ipynb
├── app/app.py
└── tests/
```

## Evaluation set

### Teks → gambar (`eval/text_queries.jsonl`)

```json
{"id": "t023", "query": "kaos biru pria", "lang": "id", "paired_with": "t022",
 "relevant_if": {"articleType": "Tshirts", "baseColour": "Blue", "gender": "Men"},
 "type": "category+color+gender"}
```

- Target **±100 query**: separuh `en`, separuh `id`; setiap query `id` punya pasangan `en` yang maknanya sama
  (`paired_with`) agar perbandingan bahasa adil
- Variasi tipe: hanya kategori, kategori+warna, kategori+warna+gender, gaya/penggunaan (`usage`), dan
  query deskriptif bebas
- Relevansi ditentukan otomatis dari metadata lewat `relevant_if`. Catat keterbatasannya di README: metadata bisa
  salah, dan produk yang sebenarnya relevan bisa terhitung tidak relevan

### Gambar → gambar

- Ambil ±500 produk test acak sebagai query; produk itu sendiri dikeluarkan dari hasil
- Relevan jika `articleType` **dan** `baseColour` sama (laporkan juga versi longgar: hanya `articleType`)

### ATURAN untuk Claude Code

**Danu yang menyusun query teks dan aturan relevansinya** — bagian ini menentukan kualitas evaluasi dan harus ia
pahami sendiri. Claude Code:
- **TIDAK** mengisi `text_queries.jsonl` dengan query jadi
- **BOLEH**: menunjukkan distribusi nilai metadata untuk membantu memilih query, mengusulkan tipe query yang belum
  tercakup, membuat script yang mengecek setiap query punya minimal 5 produk relevan di index, dan me-review
  query yang Danu tulis
- Saat menjelaskan konsep (contrastive loss, cosine similarity, mAP), beri penjelasan singkat dengan contoh kecil

## Metrik

- **Recall@K** (K = 1, 5, 10): ada minimal satu produk relevan di K teratas
- **Precision@K** (K = 5, 10)
- **mAP@10** dan **nDCG@10**
- **Latency**: waktu encode query + waktu search (median & p95), ukuran index di memori
- Bandingkan metode dengan **paired bootstrap** (≥1000 resample) per query; laporkan selisih + 95% CI. Jangan klaim
  satu metode lebih baik tanpa CI
- Laporkan hasil terpisah per bahasa dan per tipe query

## Eksperimen

| Kode | Metode |
|---|---|
| `tfidf` | TF-IDF atas `productDisplayName` (hanya teks → gambar) |
| `clip_b32` | CLIP ViT-B/32, zero-shot |
| `clip_large` | CLIP yang lebih besar, zero-shot |
| `clip_b32_translate` | Query `id` diterjemahkan ke `en` dulu, lalu `clip_b32` |
| `mclip` | CLIP multilingual, zero-shot |
| `clip_b32_ft` | `clip_b32` setelah fine-tuning (tahap lanjutan) |

Fine-tuning: contrastive learning pada pasangan (gambar, teks deskripsi dari metadata + `productDisplayName`) di
split train, early stopping di val. Bandingkan juga "full fine-tune" vs "hanya proyeksi/layer akhir" kalau GPU
terbatas. Catat semua hyperparameter.

## Reproducibility

- Seed tetap untuk sampling, split, dan training
- Embedding di-cache per (model, versi data) — jangan hitung ulang jika sudah ada
- Setiap run menyimpan config, nama + versi model, tanggal, dan metrik ke `eval/results/<run_id>/`
- Satu perintah menjalankan semua evaluasi: `python -m src.evaluate --config configs/experiments.yaml`

## Demo (`app/app.py`)

- Tab teks dan tab unggah gambar; tampilkan grid 12 hasil + skor kemiripan + metadata
- Pilihan model (zero-shot vs fine-tuned) jika ukurannya muat di Spaces CPU
- Muat embedding & index yang sudah dihitung — jangan embed seluruh katalog saat aplikasi start
- Validasi file unggahan (tipe & ukuran), tangani error dengan pesan yang jelas

## Gaya kerja

- Kerjakan bertahap sesuai urutan di bawah; setelah tiap tahap, berhenti dan ringkas apa yang sudah jadi
- Kode: type hints, fungsi kecil, docstring singkat; logika inti di `src/`, notebook hanya untuk analisis
- Commit kecil dengan pesan jelas (bahasa Inggris)
- Diskusi dalam bahasa Indonesia; kode, komentar, dan README dalam bahasa Inggris
- Jangan menambah fitur di luar rencana tanpa bertanya dulu

## Urutan pengerjaan

1. `prepare_data.py` + `01_eda.ipynb` (distribusi kategori, warna, gender; contoh gambar)
2. `embed.py` + `index.py` + `search.py` dengan `clip_b32` di sampel 10 ribu → coba beberapa query manual
3. Danu menyusun 30 query teks pertama → script validasi query
4. `evaluate.py` + baseline `tfidf` → hasil pertama `tfidf` vs `clip_b32`
5. Evaluasi gambar → gambar
6. Danu melengkapi query sampai ±100 (id + en); tambah `clip_large`, `clip_b32_translate`, `mclip`
7. `02_results_analysis.ipynb`: tabel metrik + CI per metode, bahasa, tipe query; grafik akurasi vs latency
8. `03_error_analysis.ipynb`: galeri contoh gagal + kategorisasi penyebab (ditulis Danu)
9. (Lanjutan) `finetune.py` → `clip_b32_ft`
10. Demo Gradio/Streamlit → Hugging Face Spaces
11. README: tujuan, arsitektur (diagram alur indexing & query), hasil utama (1 tabel + 1 grafik), contoh hasil
    pencarian, keterbatasan, cara menjalankan, link demo

## Definisi selesai

- ±100 query teks tervalidasi + evaluasi gambar → gambar
- Minimal 5 metode dievaluasi dengan CI, terpisah per bahasa
- Analisis error dengan contoh gambar nyata
- Demo online berjalan
- README menjawab pertanyaan riset 1–3 dan 5 dengan angka (dan 4 jika fine-tuning dikerjakan)
