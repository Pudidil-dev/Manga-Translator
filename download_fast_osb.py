"""
Download smaller text detection model for faster OSB detection.
Current: YOLOv12x (114MB) → ~270ms
Target:  YOLOv8s (~22MB)  → ~60-80ms (estimated)

Options:
1. Train custom YOLOv8s on anime text detection dataset
2. Use existing smaller model from HuggingFace
3. Use PaddleOCR's text detection (very fast)
"""

import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")


def download_paddleocr_model():
    """
    PaddleOCR has very fast text detection models.
    Much faster than YOLO for text detection specifically.
    """
    try:
        from paddleocr import PaddleOCR

        logger.info("Downloading PaddleOCR models...")
        # This will download models on first use
        ocr = PaddleOCR(
            use_angle_cls=False,
            lang='japan',
            use_gpu=False,  # Will auto-detect
            det_model_dir=os.path.join(MODEL_DIR, "paddle_det"),
            rec_model_dir=os.path.join(MODEL_DIR, "paddle_rec"),
        )
        logger.info("PaddleOCR models ready!")
        return True
    except ImportError:
        logger.warning("PaddleOCR not installed. Install with:")
        logger.warning("  pip install paddlepaddle paddleocr")
        return False


def test_paddle_speed():
    """Test PaddleOCR detection speed."""
    try:
        import time
        import numpy as np
        from paddleocr import PaddleOCR

        logger.info("Testing PaddleOCR speed...")

        ocr = PaddleOCR(use_angle_cls=False, lang='japan', use_gpu=False)

        # Test image
        img = np.random.randint(200, 255, (1800, 1280, 3), dtype=np.uint8)

        # Warmup
        for _ in range(3):
            ocr.ocr(img, cls=False, rec=False)  # Detection only

        # Benchmark
        times = []
        for _ in range(10):
            start = time.time()
            result = ocr.ocr(img, cls=False, rec=False)  # Detection only
            times.append(time.time() - start)

        avg = sum(times) / len(times) * 1000
        logger.info(f"PaddleOCR Detection: {avg:.0f}ms avg")
        return avg

    except Exception as e:
        logger.error(f"PaddleOCR test failed: {e}")
        return None


if __name__ == "__main__":
    print("="*60)
    print("OSB SPEEDUP OPTIONS")
    print("="*60)
    print()

    print("Current OSB model (YOLOv12x): ~270ms")
    print()

    print("Option 1: PaddleOCR text detection")
    print("-" * 40)

    if download_paddleocr_model():
        speed = test_paddle_speed()
        if speed:
            print(f"  Speed: {speed:.0f}ms")
            if speed < 100:
                print("  → RECOMMENDED! Much faster than YOLO")
    else:
        print("  Not available (install paddleocr)")

    print()
    print("Option 2: Download smaller YOLO model")
    print("-" * 40)
    print("  Coming soon...")
    print()

    print("Option 3: Skip OSB for ultra-fast mode")
    print("-" * 40)
    print("  Use detect_osb=False for ~30ms detection")
