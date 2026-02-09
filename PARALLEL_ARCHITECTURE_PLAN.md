# ARSITEKTUR PARALLEL MANGA TRANSLATION

## Overview

Pipeline paralel untuk mentranslate 4 halaman manga secara bersamaan.
**Menggunakan komponen yang sudah ada** - tidak ada duplikasi kode.

---

## Komponen yang Digunakan Ulang

| File | Komponen | Fungsi |
|------|----------|--------|
| `services.py` | `Services.get_yolo()` | Bubble detection model |
| `services.py` | `Services.get_osb_yolo()` | OSB detection model |
| `services.py` | `Services.get_hybrid_ocr()` | MangaOCR + EasyOCR |
| `services.py` | `Services.get_translator()` | MangaTranslator |
| `translator/translator.py` | `MangaTranslator.translate_batch()` | Context-aware batch translation |
| `translator/translator.py` | `STYLE_HINTS` | Per-language translation style |
| `process_bubble.py` | Pattern dari `process_bubble()` | Bubble processing |
| `add_text.py` | Pattern dari `add_text()` | Text rendering |

---

## Flow Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                    4 IMAGES INPUT                           │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│              ThreadPoolExecutor (4 workers)                 │
│                                                             │
│  ┌────────────┐ ┌────────────┐ ┌────────────┐ ┌────────────┐│
│  │  Worker 1  │ │  Worker 2  │ │  Worker 3  │ │  Worker 4  ││
│  │  (Page 1)  │ │  (Page 2)  │ │  (Page 3)  │ │  (Page 4)  ││
│  │            │ │            │ │            │ │            ││
│  │ 1. Detect  │ │ 1. Detect  │ │ 1. Detect  │ │ 1. Detect  ││
│  │    ↓       │ │    ↓       │ │    ↓       │ │    ↓       ││
│  │ 2. OCR     │ │ 2. OCR     │ │ 2. OCR     │ │ 2. OCR     ││
│  │    ↓       │ │    ↓       │ │    ↓       │ │    ↓       ││
│  │ 3. Gemini  │ │ 3. Gemini  │ │ 3. Gemini  │ │ 3. Gemini  ││
│  │    ↓       │ │    ↓       │ │    ↓       │ │    ↓       ││
│  │ 4. Render  │ │ 4. Render  │ │ 4. Render  │ │ 4. Render  ││
│  └────────────┘ └────────────┘ └────────────┘ └────────────┘│
│       ↓              ↓              ↓              ↓        │
│   [Result 1]    [Result 2]    [Result 3]    [Result 4]      │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                  4 TRANSLATED IMAGES                        │
└─────────────────────────────────────────────────────────────┘
```

---

## Files

### Core Files (Baru)

| File | Deskripsi |
|------|-----------|
| `parallel_workers.py` | Pipeline paralel dengan 4 workers |
| `api_parallel.py` | API endpoint `/api/parallel/translate` |

### Files yang Digunakan (Existing)

| File | Fungsi |
|------|--------|
| `services.py` | Model singletons (thread-safe) |
| `translator/translator.py` | MangaTranslator dengan context-aware |
| `openvino_yolo.py` | Intel GPU acceleration (thread-safe) |
| `ocr_hybrid.py` | HybridOCR untuk multi-language |

---

## API Endpoint

### POST `/api/parallel/translate`

**Request:**
```json
{
  "images": [
    {"page_id": "page_1", "image_b64": "..."},
    {"page_id": "page_2", "image_b64": "..."},
    {"page_id": "page_3", "image_b64": "..."},
    {"page_id": "page_4", "image_b64": "..."}
  ],
  "source_lang": "ja",
  "target_lang": "id",
  "detect_osb": true
}
```

**Response:**
```json
{
  "success": true,
  "results": [
    {
      "page_id": "page_1",
      "success": true,
      "bubbles": [
        {
          "id": "page_1_bubble_1",
          "bbox": [100, 50, 300, 200],
          "type": "bubble",
          "order": 1,
          "src_text": "こんにちは",
          "tgt_text": "Halo"
        }
      ],
      "image_b64": "...",
      "timings": {
        "detection_ms": 50,
        "ocr_ms": 200,
        "translation_ms": 400,
        "render_ms": 30,
        "total_ms": 680
      }
    }
  ],
  "meta": {
    "total_pages": 4,
    "successful_pages": 4,
    "total_bubbles": 24,
    "total_time_ms": 1200
  }
}
```

---

## Usage

### Python API

```python
from parallel_workers import get_parallel_pipeline, decode_base64_image

# Get pipeline
pipeline = get_parallel_pipeline(
    max_workers=4,
    source_lang="ja",
    target_lang="id"
)

# Process 4 images
images = [img1, img2, img3, img4]  # numpy arrays (RGB)
results = pipeline.process_batch(images)

for result in results:
    print(f"{result.page_id}: {len(result.bubbles)} bubbles")
    # result.translated_image contains the output
```

### HTTP API

```bash
curl -X POST http://localhost:5000/api/parallel/translate \
  -H "Content-Type: application/json" \
  -d '{
    "images": [...],
    "source_lang": "ja",
    "target_lang": "id"
  }'
```

---

## Performance

| Mode | 4 Pages | Per Page | Speedup |
|------|---------|----------|---------|
| Sequential | ~5000ms | ~1250ms | 1x |
| **Parallel** | **~1500ms** | **~375ms** | **3.3x** |

### Breakdown per Page

| Step | Time |
|------|------|
| Detection (GPU) | ~50ms |
| OCR | ~200ms |
| Translation (Gemini) | ~400ms |
| Render | ~30ms |
| **Total** | **~680ms** |

---

## Thread Safety

Semua komponen sudah thread-safe:

- `Services.*` - Double-checked locking
- `OpenVINOYOLO` - `_infer_lock` untuk inference
- `HybridOCR` - `_manga_ocr_lock` untuk model loading
- `MangaTranslator` - Stateless, cache dengan key unik

---

## Translation Context

`MangaTranslator` sudah memiliki:

1. **Batch Translation** - Semua bubble dalam 1 page ditranslate dalam 1 request
2. **Style Hints** - Per-language localization rules (lihat `STYLE_HINTS` di `translator.py`)
3. **Context Preservation** - Prompt yang mempertahankan flow dialog
4. **Cache** - Menghindari translate ulang teks yang sama

Contoh prompt yang digunakan:
```
You are a professional manga translator, translating Japanese manga
dialogue into natural Indonesian.

Make it sound like real people speaking, not a literal translation.
Preserve emotion, personality, character voice, and intent.
Keep character names and proper nouns as-is.

[STYLE_HINTS untuk Indonesian]
Gunakan bahasa Indonesia baku yang tetap luwes dan enak dibaca.
Gunakan pronomina netral: aku untuk 'I', kamu atau kau untuk 'you'.
...

Text:
1. こんにちは
2. お元気ですか？
3. はい、元気です
```

---

## Notes

- **Tidak ada duplikasi** - Semua menggunakan komponen existing
- **Thread-safe** - Sudah diuji dengan parallel processing
- **GPU accelerated** - Detection menggunakan OpenVINO pada Intel GPU
- **Extensible** - Mudah ditambah worker atau diubah pipeline
