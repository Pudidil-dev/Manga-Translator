# PLAN: Text Rendering & Timeout Handling Improvements

## Status: COMPLETED ✓

---

## Performance Optimization: AsyncTranslator ✓ IMPLEMENTED

### Problem
Translation API calls were blocking and sequential, causing significant latency.

### Solution
- Replaced sync `translator.translate_batch()` with async `AsyncTranslator`
- Uses `aiohttp` for concurrent API requests (up to 8 simultaneous)
- Each worker thread creates its own event loop for thread-safe async execution

### Files Modified
- `parallel_workers.py`:
  - `PageWorker._translate_bubbles()` - Now uses AsyncTranslator first
  - `PageWorker._translate_batch_async()` - New helper method for async execution
  - `TimeoutHandler._retry_translation()` - Updated to use async translator

### Performance Improvement
- **Before**: Sequential API calls (N bubbles × ~500ms = N×500ms)
- **After**: Concurrent API calls (N bubbles in ~500-800ms total)
- **Speedup**: ~4-8x faster translation for multiple bubbles

---

## Masalah yang Diperbaiki

### 1. Text Overflow ✓ FIXED
- Text keluar dari bubble karena:
  - Padding terlalu kecil (6%)
  - Text wrapping berbasis character count, bukan pixel width
  - Font size tidak auto-adjust

**Solusi:** `SmartTextRenderer` class dengan:
- Binary search untuk font size optimal
- Pixel-based text wrapping
- 10% padding dari edges
- Truncation dengan "..." jika masih tidak muat

### 2. Dynamic Font Size Control ✓ IMPLEMENTED
- User bisa adjust font size via API parameter
- `font_scale`: 0.5 - 2.0 (default 1.0)
- `min_font_size`: minimum font (default 8)
- `max_font_size`: maximum font (default 24)

### 3. Translation Timeout Handling ✓ IMPLEMENTED
- Quick timeout 5 detik untuk initial translation
- Bubbles yang timeout ditandai dan dirender dengan "[...]"
- Status tracking: "complete", "partial", "failed"
- Hasil partial langsung dikembalikan ke user

### 4. Background Retry Worker ✓ IMPLEMENTED
- Thread ke-5 untuk retry bubbles yang timeout
- Retry dengan timeout lebih panjang (30s)
- TTL 5 menit untuk hasil retry (prevent memory leak)
- Endpoint: GET `/api/parallel/retry/{job_id}`

---

## Files yang Dimodifikasi/Ditambah

| File | Status | Deskripsi |
|------|--------|-----------|
| `smart_text_renderer.py` | ✓ NEW | SmartTextRenderer class untuk text fitting |
| `parallel_workers.py` | ✓ UPDATED | Timeout handling, font settings, SmartTextRenderer integration |
| `api_parallel.py` | ✓ UPDATED | Font parameters, retry endpoint, status tracking |

---

## Arsitektur Final

```
┌─────────────────────────────────────────────────────────────────┐
│                         4 IMAGES INPUT                          │
│                    + font_scale, min/max_font                   │
└─────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                 ThreadPoolExecutor (4 workers)                  │
│  ┌────────────┐ ┌────────────┐ ┌────────────┐ ┌────────────┐   │
│  │  Worker 1  │ │  Worker 2  │ │  Worker 3  │ │  Worker 4  │   │
│  │            │ │            │ │            │ │            │   │
│  │ 1. Detect  │ │ 1. Detect  │ │ 1. Detect  │ │ 1. Detect  │   │
│  │ 2. OCR     │ │ 2. OCR     │ │ 2. OCR     │ │ 2. OCR     │   │
│  │ 3. Translate│ │ 3. Translate│ │ 3. Translate│ │ 3. Translate│ │
│  │   (5s TO)  │ │   (5s TO)  │ │   (5s TO)  │ │   (5s TO)  │   │
│  │ 4. Render  │ │ 4. Render  │ │ 4. Render  │ │ 4. Render  │   │
│  │   (Smart)  │ │   (Smart)  │ │   (Smart)  │ │   (Smart)  │   │
│  └─────┬──────┘ └─────┬──────┘ └─────┬──────┘ └─────┬──────┘   │
│        │              │              │              │           │
│        ▼              ▼              ▼              ▼           │
│   [Result +      [Result +      [Result +      [Result +       │
│    pending]       pending]       pending]       pending]       │
└─────────────────────────────────────────────────────────────────┘
                               │
          ┌────────────────────┼────────────────────┐
          │                    │                    │
          ▼                    ▼                    ▼
┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
│ IMMEDIATE       │  │ BACKGROUND      │  │ RETRY ENDPOINT  │
│ RESPONSE        │  │ RETRY (Thread 5)│  │                 │
│                 │  │                 │  │ GET /retry/{id} │
│ - Rendered imgs │  │ - 30s timeout   │  │                 │
│ - Pending list  │  │ - Queue-based   │  │ Returns updated │
│ - retry_job_id  │  │ - TTL cleanup   │  │ translations    │
└─────────────────┘  └─────────────────┘  └─────────────────┘
```

---

## API Request Format

```json
{
  "images": [
    {"page_id": "page_1", "image_b64": "..."},
    {"page_id": "page_2", "image_b64": "..."}
  ],
  "source_lang": "ja",
  "target_lang": "id",
  "detect_osb": true,
  "font_scale": 1.0,
  "min_font_size": 8,
  "max_font_size": 24
}
```

## API Response Format

```json
{
  "success": true,
  "results": [
    {
      "page_id": "page_1",
      "status": "partial",
      "image_b64": "...",
      "bubbles": [...],
      "pending_bubbles": [
        {"id": "page_1_bubble_3", "src_text": "...", "status": "timeout"}
      ],
      "retry_job_id": "page_1_abc123"
    }
  ],
  "meta": {
    "total_pages": 4,
    "complete_pages": 3,
    "partial_pages": 1,
    "pending_bubbles": 2,
    "font_settings": {
      "font_scale": 1.0,
      "min_font_size": 8,
      "max_font_size": 24
    },
    "retry_endpoint": "/api/parallel/retry/{job_id}"
  }
}
```

---

## SmartTextRenderer Algorithm

```
1. Calculate safe area (10% padding from contour bounds)
2. Binary search for optimal font size:
   - low = min_font_size
   - high = max_font_size * font_scale
   - while low <= high:
       mid = (low + high) / 2
       wrap text at mid font size
       measure total width/height
       if fits: best = mid, low = mid + 1
       else: high = mid - 1
3. If no size fits, use min and truncate with "..."
4. Render centered in safe area
```

---

## Verification Checklist

- [x] Text tidak keluar dari bubble
- [x] Binary search untuk font size optimal
- [x] Pixel-based text wrapping
- [x] 10% padding dari edges
- [x] Font size bisa di-adjust via API parameter
- [x] Timeout 5s untuk quick translation
- [x] Pending bubbles di-track
- [x] Background retry dengan Thread 5
- [x] Retry endpoint tersedia
- [x] Dead code dihapus
- [x] Code review passed

---

## Next Steps (Optional)

1. ~~**Extension UI** - Add font slider dan retry button di browser extension~~ ✓ DONE
2. **Unit Tests** - Add tests untuk edge cases
3. **Font Caching** - Class-level font cache untuk performance

---

## Extension Font Settings Integration ✓ COMPLETED

### Files Updated:
- `extension/src/popup.ts` - Added fontScale, minFontSize, maxFontSize to Settings interface
- `extension/public/popup.html` - Added font slider UI (0.5-2.0) and min/max font inputs
- `extension/public/popup.css` - Added styles for font settings UI
- `extension/src/background.ts` - Updated Settings interface and API calls to pass font settings
- `api_unified.py` - Updated to use SmartTextRenderer with font settings
