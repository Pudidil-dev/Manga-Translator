"""
ARCHITECTURE OPTIMIZATION GUIDE
================================

Current Pipeline (Sequential with some parallelism):
```
Image → Bubble Detection → OSB Detection → OCR (per region) → Translation → Inpaint → Render
         [200ms]            [300ms]        [1200ms]           [100ms]      [10ms]   [10ms]
                                           ↑ BOTTLENECK!
```

OPTIMIZED Architecture Options:

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

OPTION 1: DETECTION-ONLY MODE (Ultra-Fast, ~250ms)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Skip OCR and Translation - just detect and clean bubbles.
Good for: Preview mode, quick cleaning without translation.

```
Image → [Parallel Detection] → Inpaint → Done
         Bubble | OSB
         [~250ms total]
```

Usage: detect_only=True

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

OPTION 2: DEFERRED OCR (Fast preview, ~300ms + background)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Return cleaned image immediately, OCR+Translate in background.
Good for: Realtime browsing with eventual translation.

Phase 1 (Immediate): Detection → Inpaint → Return
Phase 2 (Background): OCR → Translate → Update regions

```
Image → [Parallel Detection] → Inpaint → RETURN IMAGE (fast!)
                    ↓
              [Background]
                    ↓
              OCR → Translate → (update via callback/websocket)
```

Usage: deferred_ocr=True

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

OPTION 3: BATCH OCR (Efficient for many regions)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Combine all text regions into one image, OCR once.
Reduces OCR overhead significantly.

```
[region1]  [region2]  [region3]
     ↓          ↓          ↓
     └────── COMBINE ──────┘
              ↓
         [Single OCR Call]
              ↓
         Parse & Split Results
```

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

OPTION 4: LIGHTER OCR MODEL
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Replace MangaOCR with faster alternatives:

| Model          | Speed    | Quality | GPU Support   |
|----------------|----------|---------|---------------|
| MangaOCR       | ~150ms   | Best    | CUDA only     |
| PaddleOCR      | ~50ms    | Good    | CUDA + Intel  |
| Tesseract      | ~30ms    | Medium  | CPU only      |
| TrOCR          | ~100ms   | Good    | CUDA          |

PaddleOCR is recommended - supports Intel GPU via PaddlePaddle-OpenVINO!

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

OPTION 5: STREAMING PIPELINE (Lowest Latency)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Process regions as they're detected (no waiting):

```
Detection starts → Region 1 detected → OCR Region 1 → Translate 1
                → Region 2 detected → OCR Region 2 → Translate 2
                → Region 3 detected → OCR Region 3 → Translate 3
                       ↓
                 [All done in parallel streams]
```

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

RECOMMENDED ARCHITECTURE FOR YOUR HARDWARE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Intel i7-1185G7 + Iris Xe GPU:

1. Use OpenVINO for YOLO detection (✓ already done)
2. Use PaddleOCR with OpenVINO backend (NEW)
3. Use deferred OCR for realtime mode
4. Use batch translation (✓ already done)

Expected performance:
- Detection only: ~250ms
- With OCR (PaddleOCR): ~400ms
- Full pipeline: ~500ms

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor, Future
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Callable, Any
from threading import Thread
import queue

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class Region:
    """Text region with metadata."""
    bbox: Tuple[int, int, int, int]
    confidence: float
    region_type: str
    crop: Optional[np.ndarray] = None
    src_text: str = ""
    tgt_text: str = ""


@dataclass
class FastResult:
    """Fast pipeline result."""
    regions: List[Region] = field(default_factory=list)
    image: Optional[np.ndarray] = None
    timings: Dict[str, int] = field(default_factory=dict)
    ocr_pending: bool = False  # True if OCR running in background


class FastPipeline:
    """
    Optimized pipeline with multiple speed modes.
    """

    def __init__(self):
        self._bubble_model = None
        self._osb_model = None
        self._ocr = None
        self._translator = None
        self._loaded = False

        # Background OCR
        self._ocr_executor = ThreadPoolExecutor(max_workers=2)
        self._translation_cache: Dict[str, str] = {}

    def _ensure_models(self):
        """Load models if not loaded."""
        if self._loaded:
            return

        from services.manager import Services

        self._bubble_model = Services.get_yolo()
        self._osb_model = Services.get_osb_yolo()
        self._ocr = Services.get_hybrid_ocr()
        self._translator = Services.get_translator()
        self._loaded = True

    def _detect_parallel(
        self,
        image_bgr: np.ndarray,
        detect_osb: bool = True,
        conf: float = 0.5
    ) -> Tuple[List[Region], int, int]:
        """
        Run bubble + OSB detection in parallel.
        Returns (regions, bubble_ms, osb_ms)
        """
        regions = []
        bubble_ms = 0
        osb_ms = 0

        if detect_osb and self._osb_model:
            # Parallel execution
            with ThreadPoolExecutor(max_workers=2) as executor:
                def run_bubble():
                    t0 = time.time()
                    return self._bubble_model(image_bgr, conf=conf, verbose=False), time.time() - t0

                def run_osb():
                    t0 = time.time()
                    return self._osb_model(image_bgr, conf=conf), time.time() - t0

                f_bubble = executor.submit(run_bubble)
                f_osb = executor.submit(run_osb)

                bubble_results, bubble_time = f_bubble.result()
                osb_results, osb_time = f_osb.result()

                bubble_ms = int(bubble_time * 1000)
                osb_ms = int(osb_time * 1000)

            # Process bubble results
            bubble_boxes = []
            for result in bubble_results:
                if hasattr(result, 'boxes') and result.boxes is not None:
                    for box in result.boxes:
                        bbox = tuple(int(x) for x in box.xyxy[0].tolist())
                        conf = float(box.conf[0]) if hasattr(box, 'conf') else 0.5
                        regions.append(Region(bbox=bbox, confidence=conf, region_type="bubble"))
                        bubble_boxes.append(bbox)

            # Process OSB, filter overlapping
            for result in osb_results:
                if hasattr(result, 'boxes') and result.boxes is not None:
                    for box in result.boxes:
                        bbox = tuple(int(x) for x in box.xyxy[0].tolist())
                        conf = float(box.conf[0]) if hasattr(box, 'conf') else 0.5

                        # Check overlap with bubbles
                        overlaps = False
                        for bb in bubble_boxes:
                            # IoA calculation
                            ix1, iy1 = max(bbox[0], bb[0]), max(bbox[1], bb[1])
                            ix2, iy2 = min(bbox[2], bb[2]), min(bbox[3], bb[3])
                            if ix2 > ix1 and iy2 > iy1:
                                inter = (ix2 - ix1) * (iy2 - iy1)
                                area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                                if area > 0 and inter / area > 0.5:
                                    overlaps = True
                                    break

                        if not overlaps:
                            regions.append(Region(bbox=bbox, confidence=conf, region_type="osb"))
        else:
            # Bubble only
            t0 = time.time()
            results = self._bubble_model(image_bgr, conf=conf, verbose=False)
            bubble_ms = int((time.time() - t0) * 1000)

            for result in results:
                if hasattr(result, 'boxes') and result.boxes is not None:
                    for box in result.boxes:
                        bbox = tuple(int(x) for x in box.xyxy[0].tolist())
                        conf = float(box.conf[0]) if hasattr(box, 'conf') else 0.5
                        regions.append(Region(bbox=bbox, confidence=conf, region_type="bubble"))

        return regions, bubble_ms, osb_ms

    def _inpaint_fast(self, image: np.ndarray, regions: List[Region]) -> np.ndarray:
        """Fast white-fill inpainting."""
        result = image.copy()
        for r in regions:
            x1, y1, x2, y2 = r.bbox
            if r.region_type == "bubble":
                center = ((x1 + x2) // 2, (y1 + y2) // 2)
                axes = (max(1, (x2 - x1) // 2 - 5), max(1, (y2 - y1) // 2 - 5))
                cv2.ellipse(result, center, axes, 0, 0, 360, (255, 255, 255), -1)
            else:
                result[y1:y2, x1:x2] = 255
        return result

    def detect_only(
        self,
        image: np.ndarray,
        detect_osb: bool = True,
        do_inpaint: bool = True
    ) -> FastResult:
        """
        FASTEST MODE: Detection + Inpaint only.
        No OCR, No Translation.
        Target: ~250ms
        """
        self._ensure_models()
        result = FastResult()
        timings = {}

        # Convert to BGR
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            image_bgr = image

        t_start = time.time()

        # Parallel detection
        regions, bubble_ms, osb_ms = self._detect_parallel(image_bgr, detect_osb)
        timings["bubble_ms"] = bubble_ms
        timings["osb_ms"] = osb_ms
        timings["detection_ms"] = max(bubble_ms, osb_ms)  # Parallel, so take max

        # Inpaint
        output = image
        if do_inpaint and regions:
            t0 = time.time()
            output = self._inpaint_fast(image, regions)
            timings["inpaint_ms"] = int((time.time() - t0) * 1000)

        timings["total_ms"] = int((time.time() - t_start) * 1000)

        result.regions = regions
        result.image = output
        result.timings = timings
        return result

    def process_deferred(
        self,
        image: np.ndarray,
        source_lang: str = "ja",
        target_lang: str = "id",
        detect_osb: bool = True,
        on_complete: Optional[Callable[[List[Region]], None]] = None
    ) -> FastResult:
        """
        DEFERRED MODE: Return cleaned image immediately.
        OCR + Translation runs in background.
        Target: ~300ms return, OCR completes async.

        Args:
            on_complete: Callback called when OCR+Translation finishes
        """
        self._ensure_models()

        # Phase 1: Fast detection + inpaint
        result = self.detect_only(image, detect_osb=detect_osb, do_inpaint=True)
        result.ocr_pending = True

        # Extract crops for background OCR
        h, w = image.shape[:2]
        for r in result.regions:
            x1, y1, x2, y2 = r.bbox
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 > x1 and y2 > y1:
                r.crop = image[y1:y2, x1:x2].copy()

        # Phase 2: Background OCR + Translation
        def background_work():
            try:
                # OCR
                for r in result.regions:
                    if r.crop is not None and r.crop.size > 0:
                        try:
                            pil_img = Image.fromarray(r.crop)
                            text = self._ocr.read(pil_img, lang=source_lang)
                            r.src_text = text.strip() if text else ""
                        except:
                            pass

                # Translation
                texts = [r.src_text for r in result.regions if r.src_text]
                if texts and self._translator:
                    try:
                        translations = self._translator.translate_batch(
                            texts, source_lang=source_lang, target_lang=target_lang
                        )
                        idx = 0
                        for r in result.regions:
                            if r.src_text:
                                r.tgt_text = translations[idx]
                                idx += 1
                    except:
                        pass

                result.ocr_pending = False

                if on_complete:
                    on_complete(result.regions)

            except Exception as e:
                logger.error(f"Background OCR failed: {e}")

        # Start background thread
        self._ocr_executor.submit(background_work)

        return result

    def process_full(
        self,
        image: np.ndarray,
        source_lang: str = "ja",
        target_lang: str = "id",
        detect_osb: bool = True,
        do_render: bool = True
    ) -> FastResult:
        """
        FULL MODE: Complete pipeline with all features.
        Slower but complete.
        """
        self._ensure_models()
        result = FastResult()
        timings = {}

        # Convert to BGR
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            image_bgr = image

        t_start = time.time()

        # 1. Detection
        regions, bubble_ms, osb_ms = self._detect_parallel(image_bgr, detect_osb)
        timings["bubble_ms"] = bubble_ms
        timings["osb_ms"] = osb_ms
        timings["detection_ms"] = max(bubble_ms, osb_ms)

        # 2. Extract crops
        h, w = image.shape[:2]
        for r in regions:
            x1, y1, x2, y2 = r.bbox
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 > x1 and y2 > y1:
                r.crop = image[y1:y2, x1:x2].copy()

        # 3. Parallel OCR
        t0 = time.time()
        if self._ocr and regions:
            def ocr_one(r):
                if r.crop is not None and r.crop.size > 0:
                    try:
                        pil_img = Image.fromarray(r.crop)
                        text = self._ocr.read(pil_img, lang=source_lang)
                        return text.strip() if text else ""
                    except Exception as e:
                        logger.warning(f"OCR error: {e}")
                        return ""
                return ""

            with ThreadPoolExecutor(max_workers=4) as executor:
                texts = list(executor.map(ocr_one, regions))
                for r, t in zip(regions, texts):
                    r.src_text = t

            # Log OCR results
            ocr_count = sum(1 for r in regions if r.src_text)
            logger.info(f"OCR completed: {ocr_count}/{len(regions)} regions have text")

        timings["ocr_ms"] = int((time.time() - t0) * 1000)

        # 4. Batch translation
        t0 = time.time()
        src_texts = [r.src_text for r in regions if r.src_text]
        if src_texts and self._translator:
            try:
                logger.info(f"Translating {len(src_texts)} texts: {source_lang} -> {target_lang}")
                translations = self._translator.translate_batch(
                    src_texts, source_lang=source_lang, target_lang=target_lang
                )
                idx = 0
                for r in regions:
                    if r.src_text:
                        r.tgt_text = translations[idx]
                        idx += 1
                logger.info(f"Translation completed: {len(translations)} texts")
            except Exception as e:
                logger.error(f"Translation failed: {e}")
        else:
            if not src_texts:
                logger.warning("No text extracted by OCR - nothing to translate")
            elif not self._translator:
                logger.warning("Translator not loaded")

        timings["translate_ms"] = int((time.time() - t0) * 1000)

        # 5. Inpaint
        t0 = time.time()
        output = self._inpaint_fast(image, regions)
        timings["inpaint_ms"] = int((time.time() - t0) * 1000)

        # 6. Render text
        if do_render:
            t0 = time.time()
            render_count = sum(1 for r in regions if r.tgt_text)
            logger.info(f"Rendering {render_count} translated texts")
            output = self._render_text(output, regions)
            timings["render_ms"] = int((time.time() - t0) * 1000)

        timings["total_ms"] = int((time.time() - t_start) * 1000)

        result.regions = regions
        result.image = output
        result.timings = timings
        return result

    def _render_text(self, image: np.ndarray, regions: List[Region]) -> np.ndarray:
        """Render translated text with proper word wrapping."""
        from PIL import Image, ImageDraw, ImageFont
        import textwrap
        import os

        pil = Image.fromarray(image)
        draw = ImageDraw.Draw(pil)

        # Find font file
        base_dir = os.path.dirname(os.path.abspath(__file__))
        font_paths = [
            os.path.join(base_dir, "fonts", "animeace_i.ttf"),
            os.path.join(base_dir, "fonts", "ariali.ttf"),
            os.path.join(base_dir, "fonts", "mangati.ttf"),
            "C:/Windows/Fonts/arial.ttf",
        ]

        default_font_path = None
        for fp in font_paths:
            if os.path.exists(fp):
                default_font_path = fp
                break

        for r in regions:
            if not r.tgt_text:
                continue

            x1, y1, x2, y2 = r.bbox
            w, h = x2 - x1, y2 - y1

            # Add padding
            pad = max(4, int(min(w, h) * 0.06))
            inner_w = max(20, w - 2 * pad)
            inner_h = max(20, h - 2 * pad)
            inner_x = x1 + pad
            inner_y = y1 + pad

            # Calculate font size based on text length and area
            text = r.tgt_text
            font_size = 14
            min_font_size = 8
            line_height = 16
            wrapping_ratio = 0.075

            # Try to fit text by reducing font size
            while font_size >= min_font_size:
                try:
                    if default_font_path:
                        font = ImageFont.truetype(default_font_path, size=font_size)
                    else:
                        font = ImageFont.load_default()
                except:
                    font = ImageFont.load_default()

                # Word wrap
                wrap_width = max(1, int(inner_w * wrapping_ratio))
                wrapped_text = textwrap.fill(text, width=wrap_width, break_long_words=False)
                lines = wrapped_text.split('\n') if wrapped_text else []

                total_text_height = len(lines) * line_height
                max_line_width = 0
                for line in lines:
                    bbox_line = draw.textbbox((0, 0), line, font=font)
                    max_line_width = max(max_line_width, bbox_line[2] - bbox_line[0])

                if total_text_height <= inner_h and max_line_width <= inner_w:
                    break

                font_size -= 1
                line_height = max(8, int(font_size * 1.2))
                wrapping_ratio += 0.01

            # Draw text centered
            text_y = inner_y + (inner_h - total_text_height) // 2

            for line in lines:
                bbox_line = draw.textbbox((0, 0), line, font=font)
                text_width = bbox_line[2] - bbox_line[0]
                text_x = inner_x + (inner_w - text_width) // 2
                draw.text((text_x, text_y), line, fill=(0, 0, 0), font=font)
                text_y += line_height

        return np.array(pil)


# Singleton with thread-safe initialization
_fast_pipeline = None
_fast_pipeline_lock = __import__('threading').Lock()


def get_fast_pipeline() -> FastPipeline:
    global _fast_pipeline
    if _fast_pipeline is None:
        with _fast_pipeline_lock:
            if _fast_pipeline is None:
                _fast_pipeline = FastPipeline()
    return _fast_pipeline
