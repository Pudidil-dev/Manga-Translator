# Manga-Translator

Manga translation tool dengan AI-powered text detection, OCR, dan translation.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Flask](https://img.shields.io/badge/Flask-2.2+-green)
![Chrome Extension](https://img.shields.io/badge/Chrome-Extension-yellow)

## Features

- **Speech Bubble Detection**: YOLOv8 untuk deteksi bubble
- **OSB Detection**: Deteksi teks di luar bubble (SFX, narasi, judul)
- **Multi-language OCR**: Japanese (MangaOCR), Korean/Chinese/English (EasyOCR)
- **Inpainting**: OpenCV atau Canvas untuk menghapus teks original
- **SAM2 Segmentation**: Precise bubble masking (optional)
- **Translation Cache**: Cache untuk mempercepat terjemahan berulang
- **Browser Extension**: Chrome/Edge extension dengan interactive settings

---

## Quick Start

### 1. Installation

```bash
# Clone repository
git clone https://github.com/user/manga-translator.git
cd manga-translator

# Create virtual environment
python -m venv .venv

# Activate
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download models
python utils/downloader.py all
```

### 2. Setup Environment

```bash
cp .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.0-flash
```

### 3. Run Server

```bash
python main.py
```

Server berjalan di `http://localhost:5000`

---

## Project Structure

```
manga-translator/
├── main.py                      # ← Entry point utama
│
├── api/                         # HTTP Routes / Controllers
│   ├── routes_core.py           # UI routes (/ dan /translate)
│   ├── routes_unified.py        # Unified API (/api/translate)
│   ├── routes_extension.py      # Legacy API (V1/V2)
│   ├── routes_fast.py           # Fast API (/api/fast/*)
│   └── routes_parallel.py       # Parallel API (/api/parallel/*)
│
├── core/                        # Konfigurasi & Utilities
│   ├── config.py                # Dataclass configs + language maps
│   └── cache.py                 # LRU + SQLite translation cache
│
├── services/                    # Business Logic & AI Models
│   ├── manager.py               # Singleton model loader
│   ├── pipeline/
│   │   ├── base.py              # Pipeline utama
│   │   ├── fast.py              # Fast pipeline
│   │   ├── ultra.py             # Ultra pipeline
│   │   └── workers.py           # Parallel workers
│   ├── translation/
│   │   └── translator.py        # MangaTranslator (Gemini)
│   ├── image_processing/
│   │   ├── cleaning.py          # Advanced cleaning
│   │   ├── inpainting.py        # Text removal / inpainting
│   │   ├── detect_bubbles.py    # YOLO bubble detection
│   │   ├── process_bubble.py    # Bubble processor
│   │   └── bubble_split.py      # Bubble splitter
│   ├── detection/
│   │   ├── text_detector.py     # Advanced SAM2 detection
│   │   ├── yolo.py              # OpenVINO YOLO
│   │   └── osb.py               # Outside Speech Bubble detector
│   ├── ocr/
│   │   └── hybrid.py            # Hybrid OCR (MangaOCR + EasyOCR)
│   └── rendering/
│       ├── smart_text.py        # Smart text renderer
│       └── add_text.py          # Text overlay helper
│
├── utils/                       # Helper scripts
│   ├── downloader.py            # Download models
│   └── exporter.py              # Export ke OpenVINO
│
├── models/                      # (Reserved) Request/Response schemas
├── model/                       # ML model weights
├── fonts/                       # Font assets
├── templates/                   # Flask HTML templates
├── static/                      # CSS/JS assets
├── extension/                   # Browser extension
└── backup/                      # File lama sebelum refactor (bisa dihapus)
```

---

## API Usage

### Unified API (`/api/translate`)

```bash
curl -X POST http://localhost:5000/api/translate \
  -H "Content-Type: application/json" \
  -d '{
    "image_b64": "data:image/png;base64,...",
    "source_lang": "ja",
    "target_lang": "id",
    "detect_osb": true,
    "use_inpainting": true,
    "inpaint_method": "opencv",
    "use_sam": false,
    "use_advanced": false,
    "render_text": true
  }'
```

### Feature Toggles

| Feature | Default | Description |
|---------|---------|-------------|
| `detect_osb` | `true` | Deteksi SFX, narasi di luar bubble |
| `use_inpainting` | `true` | Hapus teks original |
| `inpaint_method` | `opencv` | `opencv` (clean) atau `canvas` (fast) |
| `use_sam` | `false` | SAM2 untuk mask presisi (slower) |
| `use_advanced` | `false` | Dual-YOLO detection (slower) |
| `render_text` | `true` | Render teks terjemahan ke gambar |

### Response

```json
{
  "success": true,
  "regions": [
    {
      "id": "r0",
      "bbox": [100, 50, 200, 100],
      "type": "bubble",
      "src_text": "こんにちは",
      "tgt_text": "Halo",
      "confidence": 0.95
    }
  ],
  "image_b64": "iVBORw0KGgo...",
  "meta": {
    "bubble_count": 5,
    "osb_count": 2,
    "timings": {
      "detection_ms": 45,
      "ocr_ms": 200,
      "translate_ms": 150,
      "inpaint_ms": 80
    }
  }
}
```

### Health Check

```bash
curl http://localhost:5000/api/health
```

---

## Browser Extension

### Build

```bash
cd extension
npm install
npm run build
```

### Install

1. Buka `chrome://extensions`
2. Enable **Developer mode**
3. Click **Load unpacked**
4. Select folder `extension/dist`

---

## Download Models

```bash
# Cek status model
python utils/downloader.py status

# Download semua model
python utils/downloader.py all

# Download spesifik
python utils/downloader.py yolo
python utils/downloader.py manga_ocr
python utils/downloader.py sam
```

---

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `GEMINI_API_KEY` | Gemini API key | **Required** |
| `GEMINI_MODEL` | Model name | `gemini-2.0-flash` |
| `HOST` | Server host | `0.0.0.0` |
| `PORT` | Server port | `5000` |
| `OCR_WORKERS` | Parallel OCR threads | `4` |

---

## Docker

```bash
# Build
docker build -t manga-translator .

# Run
docker run -d \
  --name manga-translator \
  -p 5000:5000 \
  -e GEMINI_API_KEY=your_key \
  manga-translator
```

---

## Supported Languages

**Source (OCR):**
| Code | Language | Engine |
|------|----------|--------|
| `ja` | Japanese | MangaOCR |
| `ko` | Korean | EasyOCR |
| `zh` | Chinese (Simplified) | EasyOCR |
| `zh-tw` | Chinese (Traditional) | EasyOCR |
| `en` | English | EasyOCR |

**Target (Translation):**
`id`, `en`, `es`, `fr`, `de`, `pt`, `ru`, `vi`, `th`, `ar`, `hi`, `it`, `ms`, `tr`

---

## Troubleshooting

### Extension tidak connect
1. Pastikan server berjalan di `http://localhost:5000`
2. Check: `curl http://localhost:5000/api/health`
3. Reload extension di browser

### OCR lambat
```bash
# Kurangi workers jika memory terbatas
OCR_WORKERS=2 python main.py
```

### numpy conflict
```bash
pip install 'numpy>=1.24.2,<2.0'
```

---

## License

MIT License

## Credits

- [MangaOCR](https://github.com/kha-white/manga-ocr)
- [EasyOCR](https://github.com/JaidedAI/EasyOCR)
- [Ultralytics](https://github.com/ultralytics/ultralytics)
- [Gemini API](https://ai.google.dev/)
