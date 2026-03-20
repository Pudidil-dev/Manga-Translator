"""
FAST API Endpoints for Ultra-Fast Manga Translation.
Uses optimized pipeline with multiple speed modes.

Endpoints:
- POST /api/fast/detect     - Detection only (~30-300ms)
- POST /api/fast/translate  - Full translation (deferred OCR)
- GET  /api/fast/status     - Check processing status
"""

import base64
import logging
import time
from io import BytesIO
from typing import Dict, Optional

import numpy as np
from flask import Blueprint, jsonify, request
from PIL import Image

from services.pipeline.fast import get_fast_pipeline, FastResult

logger = logging.getLogger(__name__)

fast_api = Blueprint('fast_api', __name__)


def decode_image(b64_string: str) -> np.ndarray:
    """Decode base64 image to RGB numpy array."""
    if ',' in b64_string:
        b64_string = b64_string.split(',')[1]

    import cv2
    image_bytes = base64.b64decode(b64_string)
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def encode_image(image: np.ndarray) -> str:
    """Encode RGB numpy array to base64 PNG."""
    pil = Image.fromarray(image)
    buffer = BytesIO()
    pil.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode('utf-8')


def result_to_json(result: FastResult, include_image: bool = True) -> Dict:
    """Convert FastResult to JSON-serializable dict."""
    regions = []
    for r in result.regions:
        regions.append({
            'bbox': list(r.bbox),
            'type': r.region_type,
            'confidence': r.confidence,
            'src_text': r.src_text,
            'tgt_text': r.tgt_text,
        })

    data = {
        'success': True,
        'regions': regions,
        'timings': result.timings,
        'ocr_pending': result.ocr_pending,
    }

    if include_image and result.image is not None:
        data['image_b64'] = encode_image(result.image)

    return data


@fast_api.route('/detect', methods=['POST'])
def fast_detect():
    """
    Ultra-fast detection only (no OCR/translation).

    Request:
    {
        "image_b64": "...",
        "detect_osb": true,      // Include OSB detection (slower)
        "do_inpaint": true,      // Clean text regions
        "return_image": true     // Return processed image
    }

    Response:
    {
        "success": true,
        "regions": [...],
        "timings": {"detection_ms": 30, "total_ms": 40},
        "image_b64": "..."
    }

    Performance:
    - Bubble only:  ~30-40ms
    - With OSB:     ~280-320ms
    """
    data = request.get_json()
    if not data or 'image_b64' not in data:
        return jsonify({'success': False, 'error': 'Missing image_b64'}), 400

    try:
        image = decode_image(data['image_b64'])
    except Exception as e:
        return jsonify({'success': False, 'error': f'Invalid image: {e}'}), 400

    detect_osb = data.get('detect_osb', False)  # Default: fast mode
    do_inpaint = data.get('do_inpaint', True)
    return_image = data.get('return_image', True)

    pipeline = get_fast_pipeline()
    result = pipeline.detect_only(image, detect_osb=detect_osb, do_inpaint=do_inpaint)

    return jsonify(result_to_json(result, include_image=return_image))


@fast_api.route('/translate', methods=['POST'])
def fast_translate():
    """
    Fast translation with deferred OCR.
    Returns cleaned image immediately, OCR runs in background.

    Request:
    {
        "image_b64": "...",
        "source_lang": "ja",
        "target_lang": "id",
        "detect_osb": true,
        "return_image": true
    }

    Response:
    {
        "success": true,
        "regions": [...],       // Initially empty texts
        "timings": {...},
        "image_b64": "...",     // Cleaned image (immediate)
        "ocr_pending": true     // OCR running in background
    }

    Performance:
    - Initial return: ~300ms
    - OCR completes: +1-2s in background
    """
    data = request.get_json()
    if not data or 'image_b64' not in data:
        return jsonify({'success': False, 'error': 'Missing image_b64'}), 400

    try:
        image = decode_image(data['image_b64'])
    except Exception as e:
        return jsonify({'success': False, 'error': f'Invalid image: {e}'}), 400

    source_lang = data.get('source_lang', 'ja')
    target_lang = data.get('target_lang', 'id')
    detect_osb = data.get('detect_osb', True)
    return_image = data.get('return_image', True)

    pipeline = get_fast_pipeline()
    result = pipeline.process_deferred(
        image,
        source_lang=source_lang,
        target_lang=target_lang,
        detect_osb=detect_osb
    )

    return jsonify(result_to_json(result, include_image=return_image))


@fast_api.route('/translate_sync', methods=['POST'])
def fast_translate_sync():
    """
    Synchronous full translation (waits for OCR).
    Slower but returns complete results.

    Request:
    {
        "image_b64": "...",
        "source_lang": "ja",
        "target_lang": "id",
        "detect_osb": true,
        "do_render": true,
        "return_image": true
    }

    Response:
    {
        "success": true,
        "regions": [...],       // With translated text
        "timings": {...},
        "image_b64": "...",     // With rendered text
        "ocr_pending": false
    }

    Performance:
    - Full pipeline: ~1.5-2s (depending on text regions)
    """
    data = request.get_json()
    if not data or 'image_b64' not in data:
        return jsonify({'success': False, 'error': 'Missing image_b64'}), 400

    try:
        image = decode_image(data['image_b64'])
    except Exception as e:
        return jsonify({'success': False, 'error': f'Invalid image: {e}'}), 400

    source_lang = data.get('source_lang', 'ja')
    target_lang = data.get('target_lang', 'id')
    detect_osb = data.get('detect_osb', True)
    do_render = data.get('do_render', True)
    return_image = data.get('return_image', True)

    pipeline = get_fast_pipeline()
    result = pipeline.process_full(
        image,
        source_lang=source_lang,
        target_lang=target_lang,
        detect_osb=detect_osb,
        do_render=do_render
    )

    return jsonify(result_to_json(result, include_image=return_image))


@fast_api.route('/health', methods=['GET'])
def fast_health():
    """Health check with model info."""
    from services.manager import Services

    return jsonify({
        'ok': True,
        'models': {
            'bubble': Services._yolo_format,
            'osb': Services._osb_yolo_format,
        },
        'modes': {
            'detect_only': '30-300ms',
            'translate_deferred': '300ms + background',
            'translate_sync': '1.5-2s',
        }
    })


def register_fast_api(app):
    """Register fast API blueprint."""
    app.register_blueprint(fast_api, url_prefix='/api/fast')
    logger.info("Fast API registered at /api/fast/*")
