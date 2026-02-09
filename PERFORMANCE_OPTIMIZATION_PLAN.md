# Performance Optimization Plan

## Status: ✅ ALL IMPLEMENTED

---

## Summary of Implementations

| Optimization | File | Status |
|--------------|------|--------|
| Parallel OCR | parallel_workers.py | ✅ Done |
| Priority Queue | parallel_workers.py | ✅ Done |
| Image Preprocessing | parallel_workers.py | ✅ Done |
| TTL Cache | translator/translator.py | ✅ Done |
| Connection Pooling | translator/translator.py | ✅ Done |
| Model Warmup | services.py | ✅ Done |
| Streaming Response | api_parallel.py | ✅ Done |

---

## Agent 1: Parallel OCR + Pipeline Overlap

### 1.1 Parallel OCR per Bubble
**File:** `parallel_workers.py`
**Method:** `PageWorker._ocr_bubbles()`

**Current (Sequential):**
```python
for bubble in bubbles:
    text = ocr.read(crop)
```

**Optimized (Parallel):**
```python
from concurrent.futures import ThreadPoolExecutor

def ocr_single(bubble_data):
    crop, bubble = bubble_data
    text = ocr.read(crop, lang=self.source_lang)
    return bubble, text.strip() if text else ""

with ThreadPoolExecutor(max_workers=4) as executor:
    results = list(executor.map(ocr_single, bubble_crops))
```

### 1.2 Pipeline Overlap
**Concept:** Start OCR as soon as first bubbles are detected, don't wait for full detection.

**Implementation:** Use callback pattern or generator-based detection.

---

## Agent 2: Connection Pooling + Translation Caching

### 2.1 Connection Pooling
**File:** `translator/translator.py`
**Class:** `AsyncTranslator`

**Add persistent session with connection pooling:**
```python
class AsyncTranslator:
    _session: Optional[aiohttp.ClientSession] = None
    _connector: Optional[aiohttp.TCPConnector] = None

    @classmethod
    async def get_session(cls):
        if cls._session is None or cls._session.closed:
            cls._connector = aiohttp.TCPConnector(
                limit=20,  # Max connections
                limit_per_host=10,
                keepalive_timeout=30,
                enable_cleanup_closed=True
            )
            cls._session = aiohttp.ClientSession(connector=cls._connector)
        return cls._session
```

### 2.2 Enhanced Translation Cache
**File:** `translator/translator.py`

**Add LRU cache with TTL:**
```python
from functools import lru_cache
from cachetools import TTLCache

class TranslationCache:
    def __init__(self, maxsize=5000, ttl=3600):
        self._cache = TTLCache(maxsize=maxsize, ttl=ttl)
        self._lock = threading.Lock()
```

---

## Agent 3: Image Preprocessing + Model Warmup

### 3.1 Smart Image Preprocessing
**File:** `parallel_workers.py` (new method)

**Add image optimization before processing:**
```python
def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    max_dim = 1600  # Optimal for YOLO

    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return image
```

### 3.2 Model Warmup
**File:** `services.py`

**Add warmup method:**
```python
@classmethod
def warmup_models(cls):
    """Run dummy inference to warmup models."""
    dummy_image = np.zeros((640, 640, 3), dtype=np.uint8)

    # Warmup YOLO
    yolo = cls.get_yolo()
    if yolo:
        yolo(dummy_image, verbose=False)

    # Warmup OCR
    ocr = cls.get_hybrid_ocr()
    if ocr:
        from PIL import Image
        dummy_pil = Image.fromarray(dummy_image)
        try:
            ocr.read(dummy_pil, lang="ja")
        except:
            pass
```

---

## Agent 4: Streaming Response + Priority Queue

### 4.1 Streaming Response (SSE)
**File:** `api_parallel.py` (new endpoint)

**Add Server-Sent Events endpoint:**
```python
@parallel_api.route('/translate/stream', methods=['POST'])
def parallel_translate_stream():
    """Stream translation results as they complete."""
    def generate():
        for result in process_pages_generator(images):
            yield f"data: {json.dumps(result_to_dict(result))}\n\n"

    return Response(generate(), mimetype='text/event-stream')
```

### 4.2 Priority Queue Processing
**File:** `parallel_workers.py`

**Sort bubbles by estimated complexity:**
```python
def _prioritize_bubbles(self, bubbles: List[BubbleInfo]) -> List[BubbleInfo]:
    """Sort bubbles: smaller/simpler first for faster initial results."""
    def complexity_score(b):
        x1, y1, x2, y2 = b.bbox
        area = (x2 - x1) * (y2 - y1)
        return area  # Smaller bubbles first

    return sorted(bubbles, key=complexity_score)
```

---

## Implementation Order

1. **Agent 1:** Parallel OCR (highest impact, easiest)
2. **Agent 2:** Connection Pooling + Caching (medium effort)
3. **Agent 3:** Preprocessing + Warmup (quick wins)
4. **Agent 4:** Streaming + Priority (UX improvement)

---

## Expected Results

| Optimization | Speedup | Complexity |
|--------------|---------|------------|
| Parallel OCR | 3-4x OCR | Low |
| Connection Pooling | 20-30% API | Low |
| Translation Cache | 50%+ repeat | Low |
| Image Preprocessing | 20-40% detection | Low |
| Model Warmup | 2-3s first request | Low |
| Streaming Response | Better UX | Medium |
| Priority Queue | Better perceived | Low |

**Combined Expected Improvement: 2-4x overall speedup**
