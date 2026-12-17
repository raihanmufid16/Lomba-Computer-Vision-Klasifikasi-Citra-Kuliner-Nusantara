# Klasifikasi Citra Kuliner Nusantara

Klasifikasi 15 jenis makanan Indonesia dengan transfer learning, untuk mendukung
digitalisasi UMKM kuliner. Model terbaik, EfficientNet-B3, mencapai akurasi
validasi **87,65%**.

![Kurva pelatihan EfficientNet-B3](results/training_curve.png)

## Perbandingan model

| Model | Akurasi validasi | Loss validasi |
|---|---|---|
| **EfficientNet-B3** | **0,8765** | **0,4259** |
| ResNet50 | 0,7589 | 0,7313 |
| VGG16 | 0,1537 | 2,6736 |

Angka diambil dari makalah. Kode pada repositori ini mencakup EfficientNet-B3.

## Kelas

Ayam Bakar, Ayam Betutu, Ayam Goreng, Ayam Pop, Bakso, Coto Makassar, Gado Gado,
Gudeg, Nasi Goreng, Pempek, Rawon, Rendang, Sate Madura, Sate Padang, Soto.

## Struktur

| Lokasi | Isi |
|---|---|
| `src/config.py` | path dan hyperparameter |
| `src/data.py` | transformasi dan pembagian data |
| `src/engine.py` | satu epoch latih atau validasi |
| `src/train.py` | pelatihan |
| `src/predict.py` | prediksi data uji |
| `src/remove_blank.py` | memisahkan citra hampir putih (opsional) |
| `notebooks/` | menjalankan pipeline dari notebook |
| `results/` | log pelatihan dan kurva |
| `docs/` | makalah |

## Menjalankan

```bash
pip install -r requirements.txt
```

Susun dataset (tidak disertakan) seperti berikut:

```
data/
├── train/<nama kelas>/*.jpg
├── test/*.jpg
└── test.csv            kolom ID
```

```bash
python -m src.train
python -m src.predict
```

## Konfigurasi

Input 300×300, batch 12, 10 epoch, AdamW (lr 1e-4), ReduceLROnPlateau,
pembagian latih/validasi 80:20, seed 42.

## Catatan reproduksi

Pada run yang menghasilkan angka di atas, augmentasi data tidak aktif: subset latih
dan validasi berbagi satu objek dataset, sehingga transformasi validasi berlaku untuk
keduanya. Kode ini memisahkan keduanya dan menyediakan opsi `augment` di
`src/config.py`. Nilai bawaan `False` mengikuti run tersebut.

## Tim

Raihan Mufid, Muhammad Handika Maulana Sifa, Salwa Zahra Rahmawati, dan
Alfan Rizaldy Pratama. Fakultas Ilmu Komputer, UPN "Veteran" Jawa Timur.
