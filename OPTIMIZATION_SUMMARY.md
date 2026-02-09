# OPTIMASI ARSITEKTUR MANGA-TRANSLATOR

## Hardware: Intel i7-1185G7 + Iris Xe GPU

---

## 1. GPU Acceleration (OpenVINO)

### Performance

| Mode | Waktu CPU | Waktu GPU | Speedup |
|------|-----------|-----------|---------|
| Bubble detection | ~500ms | **31ms** | **16x** |
| OSB detection | ~3000ms | **272ms** | **11x** |
| Total detection | ~3500ms | **~300ms** | **12x** |

### Thread Safety
- `openvino_yolo.py` menggunakan `_infer_lock` untuk thread-safe inference
- Multiple threads dapat memanggil model secara bergantian

---

## 2. API Endpoints

### Legacy Endpoints
| Endpoint | Deskripsi |
|----------|-----------|
| `/v1/translate` | V1 API (extension) |
| `/v2/translate` | V2 API (extension) |
| `/api/translate` | Unified API |

### Fast Endpoints
| Endpoint | Waktu | Deskripsi |
|----------|-------|-----------|
| `/api/fast/detect` | ~30-300ms | Detection only |
| `/api/fast/translate` | ~300ms | Deferred OCR |
| `/api/fast/translate_sync` | ~1.5s | Full sync |

### Parallel Endpoint (BARU)
| Endpoint | Waktu | Deskripsi |
|----------|-------|-----------|
| `/api/parallel/translate` | ~1.5s/4 pages | 4 workers paralel |

---

## 3. Parallel Pipeline Architecture

```
┌───────────────────────────────────────────────────────────┐
│              ThreadPoolExecutor (4 workers)               │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐     │
│  │ Worker 1 │ │ Worker 2 │ │ Worker 3 │ │ Worker 4 │     │
│  │ Page 1   │ │ Page 2   │ │ Page 3   │ │ Page 4   │     │
│  │          │ │          │ │          │ │          │     │
│  │ Detect   │ │ Detect   │ │ Detect   │ │ Detect   │     │
│  │ OCR      │ │ OCR      │ │ OCR      │ │ OCR      │     │
│  │ Gemini   │ │ Gemini   │ │ Gemini   │ │ Gemini   │     │
│  │ Render   │ │ Render   │ │ Render   │ │ Render   │     │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘     │
└───────────────────────────────────────────────────────────┘
```

### Performance

| Mode | 4 Pages | Per Page |
|------|---------|----------|
| Sequential | ~5000ms | ~1250ms |
| **Parallel** | **~1500ms** | **~375ms** |

---

## 4. Files Structure

### Core Files
| File | Fungsi |
|------|--------|
| `app.py` | Flask app, register semua API |
| `services.py` | Model singletons (thread-safe) |
| `parallel_workers.py` | Parallel pipeline |
| `api_parallel.py` | Parallel API endpoint |

### GPU Acceleration
| File | Fungsi |
|------|--------|
| `openvino_yolo.py` | Intel GPU wrapper (thread-safe) |
| `export_osb_openvino.py` | Export model ke OpenVINO |

### Detection & OCR
| File | Fungsi |
|------|--------|
| `detect_bubbles.py` | Bubble detection |
| `osb_detection.py` | OSB detection |
| `ocr_hybrid.py` | MangaOCR + EasyOCR |

### Translation
| File | Fungsi |
|------|--------|
| `translator/translator.py` | MangaTranslator dengan context-aware |

---

## 5. Cara Menjalankan

```bash
# Set API key
set GEMINI_API_KEY=your_key_here

# Start server
cd D:\manga2\Manga-Translator
python app.py
```

### Test Parallel API

```bash
curl -X POST http://localhost:5000/api/parallel/translate \
  -H "Content-Type: application/json" \
  -d '{
    "images": [
      {"page_id": "p1", "image_b64": "..."},
      {"page_id": "p2", "image_b64": "..."},
      {"page_id": "p3", "image_b64": "..."},
      {"page_id": "p4", "image_b64": "..."}
    ],
    "source_lang": "ja",
    "target_lang": "id"
  }'
```

---

## 6. Context-Aware Translation

`translator.py` memiliki `STYLE_HINTS` untuk setiap bahasa:

```python
STYLE_HINTS = {
    "id": (
        "Gunakan bahasa Indonesia baku yang tetap luwes dan enak dibaca.\n"
        "Gunakan pronomina netral: aku untuk 'I', kamu atau kau untuk 'you'.\n"
        "Jangan gunakan gaya slang keras seperti 'gue/lo'.\n"
        ...
    ),
    "en": (...),
    "ja": (...),
    ...
}
```

---

## 7. GPU Utilization

| Sebelum | Sesudah |
|---------|---------|
| 7-10% | 50-80% (saat inference) |

Cek dengan: Task Manager → Performance → GPU
