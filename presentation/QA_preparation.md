# Persiapan presentasi & tanya jawab

**Format:** 10 menit, dibawakan dalam Bahasa Indonesia, slide berbahasa Inggris (8 slide). Speaker notes ada di setiap slide (`2802511585_final_presentation.pptx`).

## Pembagian waktu
| Bagian | Slide | Waktu |
|---|---|---|
| Business case & key questions | 1 | 1:00 |
| Pipeline & preprocessing | 2–3 | 2:00 |
| Tiga jenis analytics | 4–6 | 4:00 (1:15 deskriptif, 1:15 prediktif, 1:30 preskriptif) |
| Demo dashboard | 7 | 2:00 |
| Rekomendasi | 8 | 1:00 |

**Sebelum presentasi:** buka dashboard publik di tab browser dan cek bisa dibuka tanpa login. Siapkan cadangan lokal (`streamlit run dashboard/app.py`) dan notebook yang sudah dijalankan.

## Pertanyaan yang kemungkinan muncul

**1. R² kamu cuma 0,15. Bukankah modelnya gagal?**
Tidak. Pertanyaan bisnisnya adalah *seberapa besar* audio bisa menjelaskan popularitas, dan jawabannya "sedikit". Itu informasi penting untuk label. Batasnya ada di data, bukan algoritma: tuning hanya mengubah R² sekitar 0,01, dan gradient boosting memberi hasil yang sama (0,150 vs 0,148 di CV). Untuk keputusan shortlist, model tetap berguna: hit rate naik dari 10,9% ke 24,7% (audio) atau 40,1% (genre-informed).

**2. Kenapa R² rendah tapi lift shortlist tinggi?**
R² mengukur ketepatan angka prediksi untuk semua lagu. Shortlist hanya butuh model memisahkan lagu yang kemungkinan besar populer dari yang tidak, terutama di ujung atas ranking. Model yang "main aman" di tengah tetap bisa mengurutkan dengan benar.

**3. Kenapa split per artis, bukan acak?**
Dalam praktik, label memprediksi lagu baru yang sering dari artis baru. Kalau split acak, lagu dari artis yang sama ada di train dan test, sehingga model "mengenali" artis. R² naik dari 0,141 ke 0,176 (sekitar 25%). Itu data leakage.

**4. Kenapa simpan versi lagu yang paling populer? Bukankah itu cherry-picking?**
Itu memang memilih berdasarkan target, jadi saya uji: kalau versi median yang dipakai, R² turun sekitar 0,01 (audio 0,147 → 0,135; genre+audio 0,419 → 0,407) dan semua kesimpulan sama. Alasan utamanya: pendengar memutar satu versi kanonik, salinan lain bernilai 0 karena duplikasi, bukan karena lagunya jelek (41% vs 5% nol).

**5. Apakah genre itu leakage?**
Bukan dalam arti ketat: label tahu genre lagunya sebelum rilis, dan tidak ada fitur yang diturunkan dari popularitas. Tapi genre di sini adalah genre list Spotify, bukan tag dari label, dan Spotify mungkin cenderung memasukkan lagu populer. Jadi hasil genre saya sebut "kemungkinan optimistis". Kalau 7 list mood (chill, sad, dll.) dibuang, R² hanya turun ke 0,385.

**6. Bagian preskriptifnya apa? Bukankah itu cuma rekomendasi umum?**
Bukan. Ini decision rule yang dievaluasi di data test: variabel keputusan (lagu mana masuk shortlist), constraint (budget k%), tiga aturan dibandingkan, dampak dikuantifikasi (hit rate, lift dengan 95% CI dari cluster bootstrap, hit per 1.000 kandidat), plus asumsi. Contoh: budget 10% → 40 vs 11 hit per 1.000 kandidat.

**7. Kenapa tidak ada simulasi what-if ("naikkan danceability, popularitas naik berapa")?**
Karena model menangkap asosiasi, bukan sebab-akibat. Mengubah sound lagu tidak terbukti mengubah popularitas. Lagi pula efek fitur berlawanan arah antar genre. Jadi saya pakai model hanya untuk meranking lagu yang sudah ada.

**8. Kenapa tidak ada ROI dalam rupiah?**
Biaya promosi dan pendapatan tidak ada di dataset. Rule R3 dirumuskan supaya label bisa memasukkan angkanya sendiri: tambah slot selama hit rate marginal × nilai satu hit > biaya per slot.

**9. Kenapa Random Forest, bukan regresi linear?**
Hubungan audio–popularitas berbentuk U terbalik dan berbeda per genre (interaksi). Garis lurus tidak bisa menangkap itu. R² test: linear 0,049, Random Forest 0,147. RF tidak butuh scaling dan tahan outlier.

**10. Kenapa Spearman / Mann-Whitney / Kruskal-Wallis, bukan uji parametrik?**
Popularitas dibatasi 0–100, beberapa fitur sangat miring dan tidak normal. Uji berbasis ranking lebih aman. Karena n = 81.206, hampir semuanya signifikan, jadi saya menilai dari effect size (ρ², r, ε²).

**11. Kenapa pakai permutation importance?**
Diukur di data test, jadi menunjukkan fitur yang benar-benar membantu prediksi pada data baru. Importance bawaan Random Forest dihitung di data train dan bias ke fitur kontinu dengan banyak nilai unik.

**12. Apa keterbatasan terbesar?**
Popularitas hanya satu snapshot (sekitar 2022–23) tanpa tanggal rilis, sampel kuota 1.000 per genre, dan faktor penting seperti marketing dan ketenaran artis tidak ada di data.

**13. Notebook bisa dijalankan dari awal?**
Ya, Restart & Run All tanpa error (sekitar 20–25 menit karena cross-validation). Path relatif, seed 42. Script `python -m src.pipeline` menghasilkan angka yang sama, dan `pytest` memeriksanya otomatis.

**14. Jelaskan cell X di notebook.**
Struktur notebook mengikuti Step 1–5. Setiap cell punya penjelasan "What this cell does" di atasnya dan interpretasi hasil di bawahnya. Pelajari terutama: cleaning cell (3.5), decision log (3.9), split per artis (4B.3), genre ladder (4B.9) dan prescriptive (4C).
