"""
API Endpoints for Parallel Manga Translation.
4 workers processing 4 pages simultaneously.
"""

import json
import logging
import time
from typing import Dict, List

from flask import Blueprint, jsonify, request, Response, stream_with_context

from services.pipeline.workers import (
    get_parallel_pipeline,
    get_timeout_handler,
    decode_base64_image,
    result_to_dict,
    PageResult
)

logger = logging.getLogger(__name__)

parallel_api = Blueprint('parallel_api', __name__)


@parallel_api.route('/translate', methods=['POST'])
def parallel_translate():
    """
    Translate multiple manga pages in parallel.
    Each page is processed by its own worker thread.

    Request:
    {
        "images": [
            {"page_id": "page_1", "image_b64": "..."},
            {"page_id": "page_2", "image_b64": "..."},
            {"page_id": "page_3", "image_b64": "..."},
            {"page_id": "page_4", "image_b64": "..."}
        ],
        "source_lang": "ja",      // Default: "ja"
        "target_lang": "id",      // Default: "id"
        "detect_osb": true,       // Default: true
        "font_scale": 1.0,        // Default: 1.0 (0.5-2.0)
        "min_font_size": 8,       // Default: 8
        "max_font_size": 24       // Default: 24
    }

    Response:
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
                        "tgt_text": "Halo",
                        "confidence": 0.95
                    },
                    ...
                ],
                "image_b64": "...",
                "timings": {
                    "detection_ms": 50,
                    "ocr_ms": 200,
                    "translation_ms": 400,
                    "render_ms": 30,
                    "total_ms": 680
                }
            },
            ...
        ],
        "meta": {
            "total_pages": 4,
            "successful_pages": 4,
            "total_bubbles": 24,
            "total_time_ms": 1200,
            "avg_time_per_page_ms": 300
        }
    }
    """
    start_time = time.time()

    data = request.get_json()
    if not data:
        return jsonify({"success": False, "error": "No data provided"}), 400

    images_data = data.get("images", [])
    if not images_data:
        return jsonify({"success": False, "error": "No images provided"}), 400

    source_lang = data.get("source_lang", "ja")
    target_lang = data.get("target_lang", "id")
    detect_osb = data.get("detect_osb", True)

    # Font configuration (Phase 2)
    font_scale = float(data.get("font_scale", 1.0))
    font_scale = max(0.5, min(2.0, font_scale))  # Clamp to 0.5-2.0
    min_font_size = int(data.get("min_font_size", 8))
    max_font_size = int(data.get("max_font_size", 24))

    logger.info(f"Parallel translate request: {len(images_data)} pages, {source_lang} -> {target_lang}, font_scale={font_scale}")

    # Decode images
    images = []
    page_ids = []
    decode_errors = []

    for img_data in images_data:
        page_id = img_data.get("page_id", f"page_{len(images) + 1}")
        image_b64 = img_data.get("image_b64", "")

        if not image_b64:
            decode_errors.append({"page_id": page_id, "error": "No image data"})
            continue

        try:
            image = decode_base64_image(image_b64)
            images.append(image)
            page_ids.append(page_id)
        except Exception as e:
            decode_errors.append({"page_id": page_id, "error": f"Decode failed: {e}"})

    if not images:
        return jsonify({
            "success": False,
            "error": "No valid images to process",
            "decode_errors": decode_errors
        }), 400

    # Get pipeline and process
    try:
        pipeline = get_parallel_pipeline(
            max_workers=4,
            source_lang=source_lang,
            target_lang=target_lang
        )

        # Update settings if different
        pipeline.source_lang = source_lang
        pipeline.target_lang = target_lang
        pipeline.detect_osb = detect_osb

        # Font settings (Phase 2)
        pipeline.font_scale = font_scale
        pipeline.min_font_size = min_font_size
        pipeline.max_font_size = max_font_size

        results = pipeline.process_batch(images, page_ids)

    except Exception as e:
        logger.error(f"Pipeline error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False,
            "error": f"Pipeline error: {e}"
        }), 500

    # Phase 4: Queue timeout bubbles for background retry
    timeout_handler = get_timeout_handler()
    retry_job_ids = {}  # page_id -> job_id

    for result in results:
        if result.pending_bubbles:
            # Queue pending bubbles for background retry
            job_id = timeout_handler.queue_for_retry(
                page_id=result.page_id,
                bubbles=result.pending_bubbles,
                source_lang=source_lang,
                target_lang=target_lang
            )
            result.retry_job_id = job_id
            retry_job_ids[result.page_id] = job_id
            logger.info(f"Queued {len(result.pending_bubbles)} bubbles from {result.page_id} for retry: {job_id}")

    # Build response
    total_time_ms = int((time.time() - start_time) * 1000)
    successful_pages = sum(1 for r in results if r.success)
    total_bubbles = sum(len(r.bubbles) for r in results)

    # Phase 3: Track partial and complete pages
    complete_pages = sum(1 for r in results if r.status == "complete")
    partial_pages = sum(1 for r in results if r.status == "partial")
    failed_pages = sum(1 for r in results if r.status == "failed")
    total_pending_bubbles = sum(len(r.pending_bubbles) for r in results)

    response = {
        "success": True,
        "results": [result_to_dict(r) for r in results],
        "decode_errors": decode_errors if decode_errors else None,
        "retry_jobs": retry_job_ids if retry_job_ids else None,  # Phase 4: All retry job IDs
        "meta": {
            "total_pages": len(results),
            "successful_pages": successful_pages,
            "complete_pages": complete_pages,  # Phase 3
            "partial_pages": partial_pages,    # Phase 3
            "failed_pages": failed_pages,      # Phase 3
            "total_bubbles": total_bubbles,
            "pending_bubbles": total_pending_bubbles,  # Phase 3
            "total_time_ms": total_time_ms,
            "avg_time_per_page_ms": total_time_ms // len(results) if results else 0,
            "font_settings": {
                "font_scale": font_scale,
                "min_font_size": min_font_size,
                "max_font_size": max_font_size
            },
            "retry_endpoint": "/api/parallel/retry/{job_id}"  # Phase 4: Background retry endpoint
        }
    }

    logger.info(f"Parallel translate complete: {complete_pages}/{len(results)} complete, {partial_pages} partial, {total_bubbles} bubbles, {total_time_ms}ms")

    return jsonify(response)


@parallel_api.route('/translate/stream', methods=['POST'])
def parallel_translate_stream():
    """
    Stream translation results as they complete using Server-Sent Events.

    Each page result is sent as soon as it's ready, allowing the client
    to display partial results immediately.

    Request format: Same as /translate

    Response: SSE stream with events:
    - event: page_complete
      data: {page result JSON}
    - event: complete
      data: {meta summary}
    """
    start_time = time.time()

    data = request.get_json()
    if not data:
        return jsonify({"success": False, "error": "No data provided"}), 400

    images_data = data.get("images", [])
    if not images_data:
        return jsonify({"success": False, "error": "No images provided"}), 400

    source_lang = data.get("source_lang", "ja")
    target_lang = data.get("target_lang", "id")
    detect_osb = data.get("detect_osb", True)
    font_scale = float(data.get("font_scale", 1.0))
    min_font_size = int(data.get("min_font_size", 8))
    max_font_size = int(data.get("max_font_size", 24))

    def generate():
        """Generator that yields SSE events as pages complete."""
        try:
            # Decode images
            images = []
            page_ids = []

            for img_data in images_data:
                page_id = img_data.get("page_id", f"page_{len(images) + 1}")
                image_b64 = img_data.get("image_b64", "")

                if image_b64:
                    try:
                        image = decode_base64_image(image_b64)
                        images.append(image)
                        page_ids.append(page_id)
                    except Exception as e:
                        # Send error for this page
                        error_event = {
                            "page_id": page_id,
                            "success": False,
                            "error": f"Decode failed: {e}"
                        }
                        yield f"event: page_error\ndata: {json.dumps(error_event)}\n\n"

            if not images:
                yield f"event: error\ndata: {json.dumps({'error': 'No valid images'})}\n\n"
                return

            # Get pipeline
            pipeline = get_parallel_pipeline(
                max_workers=4,
                source_lang=source_lang,
                target_lang=target_lang
            )
            pipeline.font_scale = font_scale
            pipeline.min_font_size = min_font_size
            pipeline.max_font_size = max_font_size

            # Process with streaming results
            from services.pipeline.workers import PageWorker
            from concurrent.futures import ThreadPoolExecutor, as_completed

            completed_count = 0
            total_bubbles = 0

            with ThreadPoolExecutor(max_workers=4) as executor:
                futures = {}
                for image, page_id in zip(images, page_ids):
                    worker = PageWorker(
                        source_lang=source_lang,
                        target_lang=target_lang,
                        detect_osb=detect_osb,
                        font_scale=font_scale,
                        min_font_size=min_font_size,
                        max_font_size=max_font_size
                    )
                    future = executor.submit(worker.process, image, page_id)
                    futures[future] = page_id

                # Yield results as they complete
                for future in as_completed(futures):
                    page_id = futures[future]
                    try:
                        result = future.result()
                        result_dict = result_to_dict(result)
                        completed_count += 1
                        total_bubbles += len(result.bubbles)

                        # Add progress info
                        result_dict["progress"] = {
                            "completed": completed_count,
                            "total": len(images)
                        }

                        yield f"event: page_complete\ndata: {json.dumps(result_dict)}\n\n"

                    except Exception as e:
                        error_event = {
                            "page_id": page_id,
                            "success": False,
                            "error": str(e)
                        }
                        yield f"event: page_error\ndata: {json.dumps(error_event)}\n\n"

            # Send completion event
            total_time_ms = int((time.time() - start_time) * 1000)
            complete_event = {
                "success": True,
                "meta": {
                    "total_pages": len(images),
                    "completed_pages": completed_count,
                    "total_bubbles": total_bubbles,
                    "total_time_ms": total_time_ms
                }
            }
            yield f"event: complete\ndata: {json.dumps(complete_event)}\n\n"

        except Exception as e:
            logger.error(f"Streaming error: {e}")
            yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype='text/event-stream',
        headers={
            'Cache-Control': 'no-cache',
            'Connection': 'keep-alive',
            'X-Accel-Buffering': 'no'  # Disable nginx buffering
        }
    )


@parallel_api.route('/health', methods=['GET'])
def parallel_health():
    """Health check for parallel API."""
    from services.manager import Services

    return jsonify({
        "ok": True,
        "service": "parallel_manga_translation",
        "max_workers": 4,
        "models": Services.get_loaded_models(),
        "gpu": Services.get_gpu_info()
    })


@parallel_api.route('/test', methods=['GET'])
def parallel_test():
    """
    Test endpoint - process a sample image.
    Useful for verifying the pipeline works.
    """
    import numpy as np

    # Create a simple test image
    test_image = np.ones((800, 600, 3), dtype=np.uint8) * 255

    try:
        pipeline = get_parallel_pipeline(max_workers=1)

        # Process single test image
        results = pipeline.process_batch([test_image], ["test_page"])

        if results and results[0].success:
            return jsonify({
                "ok": True,
                "message": "Pipeline test successful",
                "timings": {
                    "detection_ms": results[0].detection_ms,
                    "ocr_ms": results[0].ocr_ms,
                    "translation_ms": results[0].translation_ms,
                    "render_ms": results[0].render_ms,
                    "total_ms": results[0].total_ms
                }
            })
        else:
            error = results[0].error if results else "No results"
            return jsonify({
                "ok": False,
                "error": error
            }), 500

    except Exception as e:
        return jsonify({
            "ok": False,
            "error": str(e)
        }), 500


# ============================================================================
# Phase 4: Background Retry Endpoints
# ============================================================================

@parallel_api.route('/retry/<job_id>', methods=['GET'])
def get_retry_status(job_id: str):
    """
    Check the status of a background retry job.

    Phase 4: Background Retry Worker

    GET /api/parallel/retry/{job_id}

    Response:
    {
        "job_id": "page_1_abc12345",
        "status": "completed",  // "pending", "processing", "completed", "failed", "not_found"
        "results": [
            {
                "bubble_id": "page_1_bubble_3",
                "src_text": "Long text...",
                "tgt_text": "Translated text...",
                "success": true
            }
        ],
        "created_at": 1234567890.123,
        "completed_at": 1234567895.456,
        "error": null
    }
    """
    try:
        timeout_handler = get_timeout_handler()
        result = timeout_handler.get_retry_status(job_id)

        return jsonify(result)

    except Exception as e:
        logger.error(f"Error getting retry status for {job_id}: {e}")
        return jsonify({
            "job_id": job_id,
            "status": "error",
            "error": str(e)
        }), 500


@parallel_api.route('/retry/status', methods=['GET'])
def get_retry_queue_status():
    """
    Get overall status of the retry queue.

    Phase 4: Background Retry Worker

    GET /api/parallel/retry/status

    Response:
    {
        "ok": true,
        "queue_size": 3,
        "pending_jobs": 2,
        "worker_running": true
    }
    """
    try:
        timeout_handler = get_timeout_handler()

        return jsonify({
            "ok": True,
            "queue_size": timeout_handler.get_queue_size(),
            "pending_jobs": timeout_handler.get_pending_jobs_count(),
            "worker_running": timeout_handler.retry_worker is not None and timeout_handler.retry_worker.is_alive()
        })

    except Exception as e:
        logger.error(f"Error getting retry queue status: {e}")
        return jsonify({
            "ok": False,
            "error": str(e)
        }), 500


def register_parallel_api(app):
    """Register parallel API blueprint with Flask app."""
    app.register_blueprint(parallel_api, url_prefix='/api/parallel')
    logger.info("Parallel API registered at /api/parallel/*")
