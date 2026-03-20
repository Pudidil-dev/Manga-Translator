"""
Export OSB YOLO model to OpenVINO format for Intel GPU acceleration.
Run this once to create optimized model for Intel Iris Xe GPU.

Usage:
    python export_osb_openvino.py
    python export_osb_openvino.py --int8  # For INT8 quantization (faster)
"""

import os
import sys
import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Model paths
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
OSB_MODEL = os.path.join(MODEL_DIR, "animetext_yolov12x.pt")
OSB_OPENVINO_FP32 = os.path.join(MODEL_DIR, "animetext_yolov12x_openvino")
OSB_OPENVINO_INT8 = os.path.join(MODEL_DIR, "animetext_yolov12x_int8_openvino")

CONJOINED_MODEL = os.path.join(MODEL_DIR, "comic-speech-bubble-detector-yolov8m.pt")
CONJOINED_OPENVINO = os.path.join(MODEL_DIR, "comic-speech-bubble-detector_openvino")


def export_model(model_path: str, output_dir: str, int8: bool = False) -> bool:
    """Export YOLO model to OpenVINO format."""
    if not os.path.exists(model_path):
        logger.error(f"Model not found: {model_path}")
        return False

    if os.path.exists(output_dir):
        logger.info(f"OpenVINO model already exists: {output_dir}")
        return True

    try:
        from ultralytics import YOLO

        logger.info(f"Loading model: {model_path}")
        model = YOLO(model_path)

        logger.info(f"Exporting to OpenVINO {'INT8' if int8 else 'FP32'}...")

        if int8:
            # INT8 quantization needs calibration data
            export_path = model.export(format="openvino", int8=True, half=False)
        else:
            export_path = model.export(format="openvino", half=False)

        logger.info(f"Exported to: {export_path}")
        return True

    except Exception as e:
        logger.error(f"Export failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description="Export YOLO models to OpenVINO")
    parser.add_argument("--int8", action="store_true", help="Use INT8 quantization")
    parser.add_argument("--osb-only", action="store_true", help="Only export OSB model")
    parser.add_argument("--all", action="store_true", help="Export all models")
    args = parser.parse_args()

    success = True

    # Export OSB model (largest, slowest)
    if os.path.exists(OSB_MODEL):
        logger.info("=" * 60)
        logger.info("Exporting OSB YOLO model (animetext_yolov12x)...")
        logger.info("This is the slowest model - OpenVINO will speed it up significantly!")
        logger.info("=" * 60)

        output = OSB_OPENVINO_INT8 if args.int8 else OSB_OPENVINO_FP32
        if not export_model(OSB_MODEL, output, args.int8):
            success = False
    else:
        logger.warning(f"OSB model not found: {OSB_MODEL}")

    # Export conjoined model
    if args.all and os.path.exists(CONJOINED_MODEL):
        logger.info("=" * 60)
        logger.info("Exporting Conjoined YOLO model...")
        logger.info("=" * 60)

        if not export_model(CONJOINED_MODEL, CONJOINED_OPENVINO, args.int8):
            success = False

    if success:
        logger.info("")
        logger.info("=" * 60)
        logger.info("Export completed successfully!")
        logger.info("")
        logger.info("OpenVINO models created:")
        for model_dir in [OSB_OPENVINO_FP32, OSB_OPENVINO_INT8, CONJOINED_OPENVINO]:
            if os.path.exists(model_dir):
                logger.info(f"  - {model_dir}")
        logger.info("")
        logger.info("Restart the server to use the optimized models.")
        logger.info("=" * 60)
    else:
        logger.error("Some exports failed. Check the errors above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
