"""
Parallel Workers for Manga Translation.
4 independent workers processing 4 pages simultaneously.

REUSES EXISTING COMPONENTS:
- translator.py: MangaTranslator, AsyncTranslator
- services.py: Services.get_yolo(), get_osb_yolo(), get_hybrid_ocr()
- add_text.py: add_text() for proper text rendering

Each worker runs the FULL pipeline independently:
  1. Detect bubbles (via Services)
  2. OCR text (via Services.get_hybrid_ocr())
  3. Collect all texts for the page
  4. Translate via MangaTranslator.translate_batch()
  5. Render text (via add_text pattern)
  6. Return result
"""

import base64
import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from io import BytesIO
from queue import Queue, Empty
from threading import Lock, Thread
from typing import List, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Phase 1: Import SmartTextRenderer for proper text fitting
from services.rendering.smart_text import SmartTextRenderer

logger = logging.getLogger(__name__)

# ============================================================================
# Global Font Path - Resolved once at module load to avoid race conditions
# ============================================================================

def _find_global_font() -> Optional[str]:
    """Find font file once at module load. Thread-safe."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    # Priority: Arial (Unicode support) > MangaTi > AnimeAce (limited charset)
    font_paths = [
        os.path.join(base_dir, "fonts", "ariali.ttf"),      # Arial Italic - full Unicode
        os.path.join(base_dir, "fonts", "mangati.ttf"),     # MangaTi
        os.path.join(base_dir, "fonts", "animeace_i.ttf"),  # AnimeAce - limited charset
        "C:/Windows/Fonts/arial.ttf",                        # System Arial fallback
        "C:/Windows/Fonts/segoeui.ttf",                      # Segoe UI fallback
        "C:/Windows/Fonts/tahoma.ttf",                       # Tahoma fallback
    ]
    for fp in font_paths:
        if os.path.exists(fp):
            logger.info(f"Global font path resolved: {fp}")
            return fp
    logger.warning("No suitable font found!")
    return None

# Resolve font path once at module load
_GLOBAL_FONT_PATH: Optional[str] = _find_global_font()

# ============================================================================
# Data Models
# ============================================================================

@dataclass
class BubbleInfo:
    """Single bubble/text region information."""
    bubble_id: str                      # Unique ID: "page_1_bubble_3"
    bbox: Tuple[int, int, int, int]     # (x1, y1, x2, y2)
    region_type: str                    # "bubble" or "osb"
    confidence: float
    reading_order: int                  # 1, 2, 3... (manga reading order)
    src_text: str = ""                  # Original Japanese text
    tgt_text: str = ""                  # Translated text
    contour: Optional[np.ndarray] = None  # For proper text rendering
    status: str = "complete"            # "complete", "timeout", "failed"


@dataclass
class RetryJob:
    """A job for the retry queue."""
    job_id: str
    page_id: str
    bubbles: List[BubbleInfo]
    source_lang: str = "ja"
    target_lang: str = "id"
    created_at: float = field(default_factory=time.time)


@dataclass
class PageResult:
    """Result from processing one page."""
    page_id: str
    original_image: np.ndarray
    translated_image: Optional[np.ndarray] = None
    bubbles: List[BubbleInfo] = field(default_factory=list)

    # Timings
    detection_ms: int = 0
    ocr_ms: int = 0
    translation_ms: int = 0
    render_ms: int = 0
    total_ms: int = 0

    # Status
    success: bool = True
    error: Optional[str] = None

    # Retry tracking (Phase 4)
    pending_bubbles: List[BubbleInfo] = field(default_factory=list)
    status: str = "complete"  # "complete", "partial", "failed"
    retry_job_id: Optional[str] = None


# ============================================================================
# Retry Result Data (Phase 4)
# ============================================================================

@dataclass
class RetryResult:
    """Result from a retry job."""
    job_id: str
    status: str  # "pending", "processing", "completed", "failed"
    results: List[Dict] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None
    error: Optional[str] = None


# ============================================================================
# Timeout Handler - Background Retry Worker (Thread 5) - Phase 4
# ============================================================================

class TimeoutHandler:
    """
    Handles translation timeouts gracefully.
    Runs a background thread (Thread 5) for retrying failed translations.

    Features:
    - Thread-safe queue operations
    - Background daemon thread (auto-cleanup on exit)
    - TTL for retry results (5 minutes to prevent memory leak)
    - FIFO processing of retry queue
    """

    # TTL for retry results in seconds (5 minutes)
    RESULT_TTL_SECONDS = 300

    def __init__(self):
        self.retry_queue: Queue = Queue()
        self.retry_results: Dict[str, RetryResult] = {}
        self._results_lock = Lock()
        self.retry_worker: Optional[Thread] = None
        self._running = False
        self._retry_timeout = 30  # Longer timeout for retries (30s)

    def start_retry_worker(self):
        """Start background thread for retrying failed translations."""
        if self.retry_worker is not None and self.retry_worker.is_alive():
            logger.info("Retry worker already running")
            return

        self._running = True
        self.retry_worker = Thread(target=self._retry_loop, daemon=True, name="RetryWorker-Thread5")
        self.retry_worker.start()
        logger.info("Background retry worker started (Thread 5)")

    def stop_retry_worker(self):
        """Stop the background retry worker."""
        self._running = False
        # Put None to unblock the queue.get()
        self.retry_queue.put(None)
        if self.retry_worker is not None:
            self.retry_worker.join(timeout=5)
        logger.info("Background retry worker stopped")

    def _retry_loop(self):
        """Main loop for retry worker - processes retry queue with longer timeout."""
        logger.info("Retry worker loop started")

        while self._running:
            try:
                # Wait for a job with timeout to allow periodic cleanup
                try:
                    job: Optional[RetryJob] = self.retry_queue.get(timeout=30)
                except Empty:
                    # Timeout - do cleanup and continue
                    self._cleanup_expired_results()
                    continue

                if job is None:
                    # Shutdown signal
                    break

                logger.info(f"Processing retry job {job.job_id} with {len(job.bubbles)} bubbles")

                # Mark as processing
                with self._results_lock:
                    if job.job_id in self.retry_results:
                        self.retry_results[job.job_id].status = "processing"

                # Retry translation with longer timeout
                result = self._retry_translation(job)

                # Store result
                with self._results_lock:
                    self.retry_results[job.job_id] = result

                logger.info(f"Retry job {job.job_id} completed: {result.status}")

            except Exception as e:
                logger.error(f"Error in retry loop: {e}")
                import traceback
                traceback.print_exc()

        logger.info("Retry worker loop ended")

    def _retry_translation(self, job: RetryJob) -> RetryResult:
        """Retry translation for failed bubbles using AsyncTranslator."""
        result = RetryResult(
            job_id=job.job_id,
            status="processing",
            created_at=job.created_at
        )

        try:
            # Collect texts to translate
            texts_to_translate = []
            bubble_indices = []

            for i, bubble in enumerate(job.bubbles):
                if bubble.src_text and bubble.status in ("timeout", "failed"):
                    texts_to_translate.append(bubble.src_text)
                    bubble_indices.append(i)

            if not texts_to_translate:
                result.status = "completed"
                result.completed_at = time.time()
                return result

            # Try async translation first (faster with concurrent requests)
            try:
                import asyncio
                from services.translation.translator import AsyncTranslator

                async_translator = AsyncTranslator(
                    max_concurrent=min(len(texts_to_translate), 8),
                    timeout_seconds=self._retry_timeout / 2,
                )

                async def run_translation():
                    result = await async_translator.translate_batch_async(
                        texts_to_translate,
                        source_lang=job.source_lang,
                        target_lang=job.target_lang
                    )
                    # Clean up session for this loop before it closes
                    await AsyncTranslator.close_session_for_loop()
                    return result

                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                logger.debug(f"Retry worker: Created event loop {id(loop)}")
                try:
                    translations = loop.run_until_complete(
                        asyncio.wait_for(run_translation(), timeout=self._retry_timeout)
                    )
                finally:
                    loop.close()
                    logger.debug(f"Retry worker: Closed event loop {id(loop)}")

                # Build results
                for idx, translation in zip(bubble_indices, translations):
                    bubble = job.bubbles[idx]
                    result.results.append({
                        "bubble_id": bubble.bubble_id,
                        "src_text": bubble.src_text,
                        "tgt_text": translation,
                        "success": bool(translation and translation != bubble.src_text)
                    })

                result.status = "completed"
                result.completed_at = time.time()
                return result

            except Exception as e:
                logger.warning(f"Async retry failed: {e}, falling back to sync")

            # Fallback to sync translator
            from services.manager import Services
            translator = Services.get_translator()

            if not translator:
                result.status = "failed"
                result.error = "Translator not available"
                result.completed_at = time.time()
                return result

            from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError

            def do_batch_translate():
                return translator.translate_batch(
                    texts_to_translate,
                    source_lang=job.source_lang,
                    target_lang=job.target_lang
                )

            try:
                with ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(do_batch_translate)
                    translations = future.result(timeout=self._retry_timeout)

                    # Build results
                    for idx, translation in zip(bubble_indices, translations):
                        bubble = job.bubbles[idx]
                        result.results.append({
                            "bubble_id": bubble.bubble_id,
                            "src_text": bubble.src_text,
                            "tgt_text": translation,
                            "success": bool(translation)
                        })

                    result.status = "completed"

            except FutureTimeoutError:
                logger.warning(f"Retry translation timed out for job {job.job_id}")
                result.status = "failed"
                result.error = f"Translation timed out after {self._retry_timeout}s"

            result.completed_at = time.time()

        except Exception as e:
            logger.error(f"Retry translation failed for job {job.job_id}: {e}")
            result.status = "failed"
            result.error = str(e)
            result.completed_at = time.time()

        return result

    def queue_for_retry(
        self,
        page_id: str,
        bubbles: List[BubbleInfo],
        source_lang: str = "ja",
        target_lang: str = "id"
    ) -> str:
        """
        Queue failed bubbles for background retry.

        Args:
            page_id: The page ID for the bubbles
            bubbles: List of bubbles that need retry (timeout/failed)
            source_lang: Source language code
            target_lang: Target language code

        Returns:
            job_id: Unique job ID for checking status later
        """
        job_id = f"{page_id}_{uuid.uuid4().hex[:8]}"

        job = RetryJob(
            job_id=job_id,
            page_id=page_id,
            bubbles=bubbles,
            source_lang=source_lang,
            target_lang=target_lang
        )

        # Create initial result entry (pending)
        with self._results_lock:
            self.retry_results[job_id] = RetryResult(
                job_id=job_id,
                status="pending",
                created_at=job.created_at
            )

        # Add to queue (thread-safe FIFO)
        self.retry_queue.put(job)
        logger.info(f"Queued retry job {job_id} for page {page_id} with {len(bubbles)} bubbles")

        return job_id

    def get_retry_status(self, job_id: str) -> Dict:
        """
        Check retry status for a job.

        Args:
            job_id: The job ID returned from queue_for_retry

        Returns:
            Dict with job status and results
        """
        with self._results_lock:
            if job_id not in self.retry_results:
                return {
                    "job_id": job_id,
                    "status": "not_found",
                    "error": "Job not found or expired"
                }

            result = self.retry_results[job_id]

            return {
                "job_id": result.job_id,
                "status": result.status,
                "results": result.results,
                "created_at": result.created_at,
                "completed_at": result.completed_at,
                "error": result.error
            }

    def _cleanup_expired_results(self):
        """Remove expired results to prevent memory leak (TTL = 5 minutes)."""
        current_time = time.time()
        expired_jobs = []

        with self._results_lock:
            for job_id, result in self.retry_results.items():
                # Check if result is expired (TTL from completion or creation)
                reference_time = result.completed_at or result.created_at
                if current_time - reference_time > self.RESULT_TTL_SECONDS:
                    expired_jobs.append(job_id)

            for job_id in expired_jobs:
                del self.retry_results[job_id]

        if expired_jobs:
            logger.info(f"Cleaned up {len(expired_jobs)} expired retry results")

    def get_queue_size(self) -> int:
        """Get the current size of the retry queue."""
        return self.retry_queue.qsize()

    def get_pending_jobs_count(self) -> int:
        """Get count of pending/processing jobs."""
        with self._results_lock:
            return sum(
                1 for r in self.retry_results.values()
                if r.status in ("pending", "processing")
            )


# Singleton instance for TimeoutHandler
_timeout_handler: Optional[TimeoutHandler] = None
_timeout_handler_lock = Lock()


def get_timeout_handler() -> TimeoutHandler:
    """Get singleton TimeoutHandler instance. Starts retry worker automatically."""
    global _timeout_handler

    if _timeout_handler is None:
        with _timeout_handler_lock:
            if _timeout_handler is None:
                _timeout_handler = TimeoutHandler()
                _timeout_handler.start_retry_worker()

    return _timeout_handler


# ============================================================================
# Page Worker - Uses Existing Services
# ============================================================================

class PageWorker:
    """
    Independent worker that processes ONE page completely.
    Thread-safe - uses existing Services singletons.
    """

    def __init__(
        self,
        source_lang: str = "ja",
        target_lang: str = "id",
        detect_osb: bool = True,
        font_scale: float = 1.0,
        min_font_size: int = 6,
        max_font_size: int = 24
    ):
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.detect_osb = detect_osb

        # Font settings (Phase 2)
        self.font_scale = font_scale
        self.min_font_size = min_font_size
        self.max_font_size = max_font_size

        # Use global font path (resolved once at module load)
        self._font_path = _GLOBAL_FONT_PATH

    def _find_font(self) -> Optional[str]:
        """Find available font file that supports Unicode/Indonesian characters."""
        # Use global font path for consistency across all workers
        return _GLOBAL_FONT_PATH

    def _preprocess_image(self, image: np.ndarray, max_dim: int = 1600) -> Tuple[np.ndarray, float]:
        """
        Preprocess image for optimal detection performance.

        - Resizes large images to max_dim while preserving aspect ratio
        - Returns (processed_image, scale_factor)

        Args:
            image: Input image (RGB numpy array)
            max_dim: Maximum dimension (width or height)

        Returns:
            Tuple of (processed_image, scale_factor)
            scale_factor is used to scale bboxes back to original size
        """
        h, w = image.shape[:2]

        if max(h, w) <= max_dim:
            return image, 1.0

        # Calculate scale to fit within max_dim
        scale = max_dim / max(h, w)
        new_w = int(w * scale)
        new_h = int(h * scale)

        # Use INTER_AREA for downscaling (best quality)
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

        logger.debug(f"Image resized from {w}x{h} to {new_w}x{new_h} (scale={scale:.2f})")

        return resized, scale

    def _scale_bbox(self, bbox: Tuple[int, int, int, int], scale: float) -> Tuple[int, int, int, int]:
        """Scale bbox back to original image coordinates."""
        if scale == 1.0:
            return bbox
        x1, y1, x2, y2 = bbox
        return (
            int(x1 / scale),
            int(y1 / scale),
            int(x2 / scale),
            int(y2 / scale)
        )

    def process(self, image: np.ndarray, page_id: str) -> PageResult:
        """
        Process one page completely.
        This is the main entry point for each worker.
        """
        result = PageResult(
            page_id=page_id,
            original_image=image.copy()
        )

        total_start = time.time()

        try:
            # Import services (lazy, thread-safe)
            from services.manager import Services

            # Get models via Services singleton (thread-safe)
            bubble_model = Services.get_yolo()
            osb_model = Services.get_osb_yolo() if self.detect_osb else None
            ocr = Services.get_hybrid_ocr()
            translator = Services.get_translator()

            # Convert to BGR for OpenCV/YOLO
            if len(image.shape) == 3 and image.shape[2] == 3:
                image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            else:
                image_bgr = image

            # Preprocess image for detection (resize large images)
            preprocessed_bgr, scale_factor = self._preprocess_image(image_bgr)

            # Step 1: Detect bubbles on preprocessed image
            t0 = time.time()
            bubbles = self._detect_bubbles(preprocessed_bgr, page_id, bubble_model, osb_model)

            # Scale bboxes back to original image coordinates
            if scale_factor != 1.0:
                for bubble in bubbles:
                    bubble.bbox = self._scale_bbox(bubble.bbox, scale_factor)

            result.detection_ms = int((time.time() - t0) * 1000)
            logger.info(f"[{page_id}] Detected {len(bubbles)} bubbles in {result.detection_ms}ms")

            # Prioritize bubbles for faster initial results
            bubbles = self._prioritize_bubbles(bubbles)

            # Step 2: OCR all bubbles
            t0 = time.time()
            bubbles = self._ocr_bubbles(image, bubbles, ocr)
            result.ocr_ms = int((time.time() - t0) * 1000)
            ocr_count = sum(1 for b in bubbles if b.src_text)
            logger.info(f"[{page_id}] OCR: {ocr_count}/{len(bubbles)} bubbles in {result.ocr_ms}ms")

            # Step 3: Batch translate using existing MangaTranslator
            # Phase 3: Uses timeout handling - returns (bubbles, pending_bubbles)
            t0 = time.time()
            bubbles, pending_bubbles = self._translate_bubbles(bubbles, translator)
            result.translation_ms = int((time.time() - t0) * 1000)
            trans_count = sum(1 for b in bubbles if b.tgt_text and b.status == "complete")
            timeout_count = len(pending_bubbles)
            logger.info(f"[{page_id}] Translated {trans_count} bubbles, {timeout_count} pending in {result.translation_ms}ms")

            # Step 4: Render (includes placeholders for timed-out bubbles)
            t0 = time.time()
            translated_image = self._render(image, image_bgr, bubbles)
            result.render_ms = int((time.time() - t0) * 1000)
            logger.info(f"[{page_id}] Rendered in {result.render_ms}ms")

            result.bubbles = bubbles
            result.translated_image = translated_image
            result.pending_bubbles = pending_bubbles
            result.success = True

            # Set page status based on pending bubbles
            if pending_bubbles:
                result.status = "partial"
                # Generate retry job ID for background retry (Phase 4)
                result.retry_job_id = f"{page_id}_{uuid.uuid4().hex[:8]}"
                logger.info(f"[{page_id}] Partial result - {len(pending_bubbles)} bubbles pending retry")
            else:
                result.status = "complete"

        except Exception as e:
            logger.error(f"[{page_id}] Worker failed: {e}")
            import traceback
            traceback.print_exc()
            result.error = str(e)
            result.success = False
            result.status = "failed"  # Phase 3: Set status on error
            result.translated_image = image  # Return original on error

        result.total_ms = int((time.time() - total_start) * 1000)
        logger.info(f"[{page_id}] Complete in {result.total_ms}ms (success={result.success})")

        return result

    def _detect_bubbles(
        self,
        image_bgr: np.ndarray,
        page_id: str,
        bubble_model,
        osb_model
    ) -> List[BubbleInfo]:
        """Detect speech bubbles and OSB using existing models."""
        bubbles = []
        bubble_boxes = []

        # Detect speech bubbles
        if bubble_model:
            results = bubble_model(image_bgr, conf=0.5, verbose=False)
            for result in results:
                if hasattr(result, 'boxes') and result.boxes is not None:
                    for i, box in enumerate(result.boxes):
                        # Handle both OpenVINO wrapper and Ultralytics formats
                        try:
                            if hasattr(box, 'xyxy'):
                                xyxy = box.xyxy[0]
                                if hasattr(xyxy, 'tolist'):
                                    bbox = tuple(int(x) for x in xyxy.tolist())
                                elif hasattr(xyxy, 'cpu'):
                                    bbox = tuple(int(x) for x in xyxy.cpu().numpy())
                                else:
                                    bbox = tuple(int(x) for x in xyxy)
                            else:
                                # Direct bbox format
                                bbox = tuple(int(x) for x in box[:4])

                            conf = float(box.conf[0]) if hasattr(box, 'conf') else 0.5
                        except Exception as e:
                            logger.warning(f"Error parsing box: {e}")
                            continue

                        bubble = BubbleInfo(
                            bubble_id=f"{page_id}_bubble_{i+1}",
                            bbox=bbox,
                            region_type="bubble",
                            confidence=conf,
                            reading_order=0
                        )
                        bubbles.append(bubble)
                        bubble_boxes.append(bbox)

        # Detect OSB (text outside bubbles)
        if osb_model and self.detect_osb:
            results = osb_model(image_bgr, conf=0.5, verbose=False)
            osb_idx = 0
            for result in results:
                if hasattr(result, 'boxes') and result.boxes is not None:
                    for box in result.boxes:
                        try:
                            if hasattr(box, 'xyxy'):
                                xyxy = box.xyxy[0]
                                if hasattr(xyxy, 'tolist'):
                                    bbox = tuple(int(x) for x in xyxy.tolist())
                                elif hasattr(xyxy, 'cpu'):
                                    bbox = tuple(int(x) for x in xyxy.cpu().numpy())
                                else:
                                    bbox = tuple(int(x) for x in xyxy)
                            else:
                                bbox = tuple(int(x) for x in box[:4])

                            conf = float(box.conf[0]) if hasattr(box, 'conf') else 0.5
                        except Exception as e:
                            logger.warning(f"Error parsing OSB box: {e}")
                            continue

                        # Check if overlaps with bubble
                        if not self._overlaps_any(bbox, bubble_boxes):
                            osb_idx += 1
                            bubble = BubbleInfo(
                                bubble_id=f"{page_id}_osb_{osb_idx}",
                                bbox=bbox,
                                region_type="osb",
                                confidence=conf,
                                reading_order=0
                            )
                            bubbles.append(bubble)

        # Calculate reading order (right-to-left, top-to-bottom for manga)
        bubbles = self._calculate_reading_order(bubbles)

        return bubbles

    def _overlaps_any(self, bbox: Tuple, boxes: List[Tuple], threshold: float = 0.5) -> bool:
        """Check if bbox overlaps with any box in list."""
        x1, y1, x2, y2 = bbox
        area = (x2 - x1) * (y2 - y1)
        if area <= 0:
            return False

        for bx in boxes:
            bx1, by1, bx2, by2 = bx
            ix1, iy1 = max(x1, bx1), max(y1, by1)
            ix2, iy2 = min(x2, bx2), min(y2, by2)

            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                if inter / area > threshold:
                    return True

        return False

    def _calculate_reading_order(self, bubbles: List[BubbleInfo]) -> List[BubbleInfo]:
        """Calculate manga reading order: right-to-left, top-to-bottom."""
        if not bubbles:
            return bubbles

        def sort_key(b):
            x1, y1, x2, y2 = b.bbox
            cy = (y1 + y2) // 2
            cx = (x1 + x2) // 2
            row = cy // 150
            return (row, -cx)  # Negative cx for right-to-left

        sorted_bubbles = sorted(bubbles, key=sort_key)
        for i, bubble in enumerate(sorted_bubbles):
            bubble.reading_order = i + 1

        return sorted_bubbles

    def _prioritize_bubbles(self, bubbles: List[BubbleInfo]) -> List[BubbleInfo]:
        """
        Sort bubbles by processing priority for better perceived performance.

        Strategy: Process smaller bubbles first (usually simpler text, faster OCR).
        This gives users faster initial feedback.

        Args:
            bubbles: List of detected bubbles

        Returns:
            Sorted list with smaller/simpler bubbles first
        """
        if not bubbles or len(bubbles) <= 1:
            return bubbles

        def complexity_score(bubble: BubbleInfo) -> float:
            """Lower score = higher priority (processed first)."""
            x1, y1, x2, y2 = bubble.bbox
            area = (x2 - x1) * (y2 - y1)

            # Normalize area (smaller = lower score = higher priority)
            # Typical bubble areas: 1000-50000 pixels
            normalized_area = min(area / 50000, 1.0)

            # Bubbles have higher priority than OSB
            type_weight = 0.0 if bubble.region_type == "bubble" else 0.3

            return normalized_area + type_weight

        # Sort by complexity (lower = first)
        prioritized = sorted(bubbles, key=complexity_score)

        # Update reading order after prioritization
        for i, bubble in enumerate(prioritized):
            bubble.reading_order = i + 1

        return prioritized

    def _ocr_bubbles(self, image: np.ndarray, bubbles: List[BubbleInfo], ocr) -> List[BubbleInfo]:
        """Run OCR on all bubbles in PARALLEL using ThreadPoolExecutor."""
        if not ocr or not bubbles:
            return bubbles

        h, w = image.shape[:2]
        ocr_start = time.time()

        # Prepare crops - collect all bubble crops first
        bubble_crops = []  # List of (bubble_index, crop_pil)
        for i, bubble in enumerate(bubbles):
            x1, y1, x2, y2 = bubble.bbox
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            if x2 > x1 and y2 > y1:
                crop = image[y1:y2, x1:x2]
                crop_pil = Image.fromarray(crop)
                bubble_crops.append((i, crop_pil))

        if not bubble_crops:
            return bubbles

        # OCR function for single crop
        def ocr_single(data):
            idx, crop_pil = data
            try:
                text = ocr.read(crop_pil, lang=self.source_lang)
                return idx, text.strip() if text else ""
            except Exception as e:
                logger.warning(f"OCR failed for bubble {idx}: {e}")
                return idx, ""

        # Parallel OCR with ThreadPoolExecutor
        max_workers = min(4, len(bubble_crops))  # Don't create more workers than crops
        logger.debug(f"Starting parallel OCR with {max_workers} workers for {len(bubble_crops)} bubbles")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(ocr_single, data): data[0] for data in bubble_crops}
            for future in as_completed(futures):
                try:
                    idx, text = future.result()
                    bubbles[idx].src_text = text
                except Exception as e:
                    bubble_idx = futures[future]
                    logger.warning(f"OCR future failed for bubble {bubble_idx}: {e}")
                    bubbles[bubble_idx].src_text = ""

        ocr_duration = (time.time() - ocr_start) * 1000
        logger.debug(f"Parallel OCR completed in {ocr_duration:.1f}ms for {len(bubble_crops)} bubbles")

        return bubbles

    def _translate_bubbles(
        self,
        bubbles: List[BubbleInfo],
        translator,
        quick_timeout: float = 8.0
    ) -> Tuple[List[BubbleInfo], List[BubbleInfo]]:
        """
        Batch translate using AsyncTranslator for concurrent API requests.

        OPTIMIZED: Uses AsyncTranslator with aiohttp for parallel API calls.
        This is significantly faster than sequential sync calls.

        Phase 3 Timeout Handling:
        - Try translation with quick timeout (8 seconds default)
        - Track bubbles that timeout in pending_bubbles list
        - Use placeholder "[...]" for timed-out bubbles
        - Return partial results so user sees content quickly

        Args:
            bubbles: List of bubbles to translate
            translator: MangaTranslator instance (used as fallback)
            quick_timeout: Timeout in seconds for initial translation attempt

        Returns:
            Tuple of (updated bubbles, pending bubbles that timed out)
        """
        pending_bubbles = []

        if not translator:
            return bubbles, pending_bubbles

        # Collect texts to translate
        texts_to_translate = []
        indices = []

        for i, bubble in enumerate(bubbles):
            if bubble.src_text:
                texts_to_translate.append(bubble.src_text)
                indices.append(i)

        if not texts_to_translate:
            return bubbles, pending_bubbles

        # Try async batch translation (FASTER - concurrent API calls)
        try:
            translations = self._translate_batch_async(
                texts_to_translate,
                timeout=quick_timeout
            )

            if translations and len(translations) == len(texts_to_translate):
                # Success - assign translations
                for i, (idx, translation) in enumerate(zip(indices, translations)):
                    original_text = texts_to_translate[i]
                    if translation and translation != original_text:
                        bubbles[idx].tgt_text = translation
                        bubbles[idx].status = "complete"
                    else:
                        # Translation failed or returned original
                        logger.warning(f"Translation returned original for bubble {bubbles[idx].bubble_id}")
                        bubbles[idx].status = "timeout"
                        bubbles[idx].tgt_text = "..."  # Simple ASCII placeholder
                        pending_bubbles.append(bubbles[idx])

                return bubbles, pending_bubbles

        except Exception as e:
            logger.warning(f"Async batch translation failed: {e}, falling back to sync")

        # Fallback: Use sync translator with timeout
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError

        def do_batch_translate():
            return translator.translate_batch(
                texts_to_translate,
                source_lang=self.source_lang,
                target_lang=self.target_lang
            )

        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(do_batch_translate)
                try:
                    translations = future.result(timeout=quick_timeout)

                    # FIXED: Validate translations before assigning
                    for i, (idx, translation) in enumerate(zip(indices, translations)):
                        original_text = texts_to_translate[i]
                        if translation and translation != original_text:
                            bubbles[idx].tgt_text = translation
                            bubbles[idx].status = "complete"
                        else:
                            # Translation failed or returned original - use placeholder
                            logger.warning(f"Sync translation returned original for bubble {bubbles[idx].bubble_id}")
                            bubbles[idx].status = "timeout"
                            bubbles[idx].tgt_text = "..."
                            pending_bubbles.append(bubbles[idx])

                    return bubbles, pending_bubbles

                except FutureTimeoutError:
                    logger.warning(f"Sync batch translation timed out after {quick_timeout}s")
                    # Mark all as timeout
                    for idx in indices:
                        bubbles[idx].status = "timeout"
                        bubbles[idx].tgt_text = "..."  # Simple ASCII placeholder
                        pending_bubbles.append(bubbles[idx])

        except Exception as e:
            logger.error(f"Batch translation failed: {e}")
            for idx in indices:
                bubbles[idx].status = "failed"
                bubbles[idx].tgt_text = "[...]"
                pending_bubbles.append(bubbles[idx])

        return bubbles, pending_bubbles

    def _translate_batch_async(
        self,
        texts: List[str],
        timeout: float = 8.0
    ) -> List[str]:
        """
        Run async batch translation from sync context.
        Creates new event loop for thread-safe async execution.

        IMPORTANT: Each call gets a fresh event loop. The AsyncTranslator
        now uses per-loop sessions to avoid cross-event-loop corruption
        that was causing batch 2+ failures.

        Args:
            texts: List of texts to translate
            timeout: Overall timeout in seconds

        Returns:
            List of translated texts
        """
        import asyncio

        try:
            from services.translation.translator import AsyncTranslator

            # Create async translator with optimized settings
            async_translator = AsyncTranslator(
                max_concurrent=min(len(texts), 8),  # Up to 8 concurrent requests
                timeout_seconds=timeout / 2,  # Per-request timeout
            )

            async def run_translation():
                result = await async_translator.translate_batch_async(
                    texts,
                    source_lang=self.source_lang,
                    target_lang=self.target_lang
                )
                # Clean up session for this loop before it closes
                await AsyncTranslator.close_session_for_loop()
                return result

            # Run async code in new event loop (thread-safe)
            # Each worker thread gets its own event loop
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                logger.debug(f"Created event loop {id(loop)} for async translation")
                try:
                    result = loop.run_until_complete(
                        asyncio.wait_for(run_translation(), timeout=timeout)
                    )
                    return result
                finally:
                    loop.close()
                    logger.debug(f"Closed event loop {id(loop)}")
            except asyncio.TimeoutError:
                logger.warning(f"Async translation timed out after {timeout}s")
                raise TimeoutError(f"Translation timed out after {timeout}s")

        except ImportError as e:
            logger.warning(f"AsyncTranslator not available: {e}")
            raise
        except Exception as e:
            logger.warning(f"Async translation error: {e}")
            raise

    def _render(self, image_rgb: np.ndarray, image_bgr: np.ndarray, bubbles: List[BubbleInfo]) -> np.ndarray:
        """Inpaint and render translated text using SmartTextRenderer."""
        # Work on BGR copy for OpenCV operations
        result_bgr = image_bgr.copy()

        # Verify font path is available
        if not self._font_path:
            logger.error("No font path available for rendering!")
            return cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)

        # Phase 1: Create SmartTextRenderer with font settings
        renderer = SmartTextRenderer(
            font_path=self._font_path,
            font_scale=self.font_scale,
            min_font_size=self.min_font_size,
            max_font_size=self.max_font_size,
            padding_ratio=0.10  # 10% padding from edges
        )

        for bubble in bubbles:
            x1, y1, x2, y2 = bubble.bbox
            w, h = x2 - x1, y2 - y1

            if w <= 0 or h <= 0:
                continue

            # Extract crop for processing
            crop = result_bgr[y1:y2, x1:x2].copy()

            if bubble.region_type == "bubble":
                # Process bubble: make interior white, get contour
                processed, contour = self._process_bubble(crop)
                result_bgr[y1:y2, x1:x2] = processed

                # Render text using SmartTextRenderer
                if bubble.tgt_text and contour is not None:
                    renderer.render_to_bubble(result_bgr[y1:y2, x1:x2], bubble.tgt_text, contour)
            else:
                # OSB: fill with background color
                border = np.concatenate([
                    crop[0, :], crop[-1, :], crop[:, 0], crop[:, -1]
                ])
                fill_color = np.median(border, axis=0).astype(np.uint8)
                result_bgr[y1:y2, x1:x2] = fill_color

                # Render OSB text using SmartTextRenderer
                if bubble.tgt_text:
                    renderer.render_osb(result_bgr, bubble.bbox, bubble.tgt_text)

        # Convert back to RGB
        return cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)

    def _process_bubble(self, image: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Process speech bubble: make contents white, return contour.
        Based on existing process_bubble.py
        """
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY)

            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return image, None

            largest_contour = max(contours, key=cv2.contourArea)

            mask = np.zeros_like(gray)
            cv2.drawContours(mask, [largest_contour], -1, 255, cv2.FILLED)

            image[mask == 255] = (255, 255, 255)

            return image, largest_contour
        except Exception:
            return image, None


# ============================================================================
# Parallel Pipeline
# ============================================================================

class ParallelMangaPipeline:
    """
    Main pipeline that runs N workers in parallel.
    Each worker processes one page independently.
    Uses existing Services and MangaTranslator.
    """

    def __init__(
        self,
        max_workers: int = 4,
        source_lang: str = "ja",
        target_lang: str = "id",
        detect_osb: bool = True,
        font_scale: float = 1.0,
        min_font_size: int = 6,
        max_font_size: int = 24
    ):
        self.max_workers = max_workers
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.detect_osb = detect_osb

        # Font settings (Phase 2)
        self.font_scale = font_scale
        self.min_font_size = min_font_size
        self.max_font_size = max_font_size

        # Thread pool for workers
        self.executor = ThreadPoolExecutor(max_workers=max_workers)

        logger.info(f"ParallelMangaPipeline: {max_workers} workers, {source_lang}->{target_lang}")

    def process_batch(
        self,
        images: List[np.ndarray],
        page_ids: List[str] = None
    ) -> List[PageResult]:
        """
        Process multiple images in parallel.
        Each image gets its own worker thread.
        """
        if not images:
            return []

        # Generate page IDs if not provided
        if page_ids is None:
            page_ids = [f"page_{i+1}" for i in range(len(images))]

        logger.info(f"Starting parallel processing: {len(images)} pages")
        start_time = time.time()

        # Preload models before parallel processing
        self._preload_models()

        # Submit all jobs to thread pool
        futures = {}
        for image, page_id in zip(images, page_ids):
            worker = PageWorker(
                source_lang=self.source_lang,
                target_lang=self.target_lang,
                detect_osb=self.detect_osb,
                font_scale=self.font_scale,
                min_font_size=self.min_font_size,
                max_font_size=self.max_font_size
            )
            future = self.executor.submit(worker.process, image, page_id)
            futures[future] = page_id

        # Collect results
        results = []
        for future in as_completed(futures):
            page_id = futures[future]
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                logger.error(f"[{page_id}] Failed: {e}")
                results.append(PageResult(
                    page_id=page_id,
                    original_image=np.zeros((100, 100, 3), dtype=np.uint8),
                    success=False,
                    error=str(e)
                ))

        # Sort by original order
        results.sort(key=lambda r: page_ids.index(r.page_id) if r.page_id in page_ids else 999)

        total_time = int((time.time() - start_time) * 1000)
        total_bubbles = sum(len(r.bubbles) for r in results)
        successful = sum(1 for r in results if r.success)

        logger.info(f"Complete: {successful}/{len(results)} pages, {total_bubbles} bubbles, {total_time}ms")

        return results

    def _preload_models(self):
        """Preload models to avoid race conditions."""
        from services.manager import Services
        Services.get_yolo()
        Services.get_hybrid_ocr()
        Services.get_translator()
        if self.detect_osb:
            Services.get_osb_yolo()

    def shutdown(self):
        """Shutdown the thread pool."""
        self.executor.shutdown(wait=True)


# ============================================================================
# Singleton & Helpers
# ============================================================================

_parallel_pipeline = None
_pipeline_lock = Lock()


def get_parallel_pipeline(
    max_workers: int = 4,
    source_lang: str = "ja",
    target_lang: str = "id"
) -> ParallelMangaPipeline:
    """Get singleton parallel pipeline instance."""
    global _parallel_pipeline

    if _parallel_pipeline is None:
        with _pipeline_lock:
            if _parallel_pipeline is None:
                _parallel_pipeline = ParallelMangaPipeline(
                    max_workers=max_workers,
                    source_lang=source_lang,
                    target_lang=target_lang
                )

    return _parallel_pipeline


def decode_base64_image(b64_string: str) -> np.ndarray:
    """Decode base64 image to RGB numpy array."""
    if ',' in b64_string:
        b64_string = b64_string.split(',')[1]

    image_bytes = base64.b64decode(b64_string)
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def encode_image_base64(image: np.ndarray) -> str:
    """Encode RGB numpy array to base64 PNG."""
    pil = Image.fromarray(image)
    buffer = BytesIO()
    pil.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode('utf-8')


def result_to_dict(result: PageResult) -> Dict:
    """Convert PageResult to JSON-serializable dict.

    Phase 3: Includes status, pending_bubbles, and retry_job_id for timeout handling.
    """
    bubbles = []
    for b in result.bubbles:
        bubbles.append({
            "id": b.bubble_id,
            "bbox": list(b.bbox),
            "type": b.region_type,
            "order": b.reading_order,
            "src_text": b.src_text,
            "tgt_text": b.tgt_text,
            "confidence": b.confidence,
            "status": b.status  # Phase 3: Include bubble status
        })

    # Phase 3: Build pending_bubbles list for timed-out translations
    pending_bubbles = []
    for b in result.pending_bubbles:
        pending_bubbles.append({
            "id": b.bubble_id,
            "src_text": b.src_text,
            "status": b.status
        })

    return {
        "page_id": result.page_id,
        "success": result.success,
        "status": result.status,  # Phase 3: "complete", "partial", "failed"
        "error": result.error,
        "bubbles": bubbles,
        "pending_bubbles": pending_bubbles,  # Phase 3: Bubbles that need retry
        "retry_job_id": result.retry_job_id,  # Phase 3: For background retry
        "image_b64": encode_image_base64(result.translated_image) if result.translated_image is not None else None,
        "timings": {
            "detection_ms": result.detection_ms,
            "ocr_ms": result.ocr_ms,
            "translation_ms": result.translation_ms,
            "render_ms": result.render_ms,
            "total_ms": result.total_ms
        }
    }
