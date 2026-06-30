# Peace Gesture Auto-Blur

Deteksi gesture "peace" (✌️) secara real-time pakai kamera, dan otomatis nge-blur seluruh layar selama tangan menunjukkan gesture tersebut.

Dibuat pakai [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) (API `mp.tasks`, bukan `mp.solutions` lama) dan OpenCV.

## Cara Pakai

### 1. Requirements
- Python **3.11** (MediaPipe belum support Python 3.13/3.14)
- Webcam

### 2. Setup environment

```bash
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1      # Windows PowerShell
# atau
source .venv/bin/activate       # macOS/Linux
```

### 3. Install dependencies

```bash
pip install mediapipe opencv-python
```

### 4. Jalankan

```bash
python blur.py
```

Model `hand_landmarker.task` (~8 MB) akan otomatis terdownload saat pertama kali dijalankan.

Tekan **Q** untuk keluar.

## Cara Kerja

1. Setiap frame dari webcam diproses lewat MediaPipe Hand Landmarker untuk mendapatkan 21 titik landmark tangan.
2. Status tiap jari (terbuka/tertutup) dihitung berdasarkan perbandingan jarak ujung jari ke pergelangan tangan terhadap jarak pangkal jari ke pergelangan tangan — pendekatan ini lebih tahan terhadap rotasi/kemiringan tangan dibanding sekadar membandingkan koordinat sumbu Y.
3. Gesture dianggap "peace" jika jari telunjuk & tengah terbuka, sementara jari manis & kelingking tertutup.
4. Selama gesture peace terdeteksi, seluruh frame video di-blur (`cv2.GaussianBlur`) secara real-time.

## Struktur Project

```
.
├── blur.py              # Script utama
├── .gitignore
└── README.md
```

## Lisensi

Bebas dipakai dan dimodifikasi untuk keperluan pembelajaran.
