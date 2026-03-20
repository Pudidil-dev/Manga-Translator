"""
OpenVINO YOLO Wrapper for Intel GPU Acceleration.
Uses Intel Iris Xe GPU for YOLO inference instead of CPU.

This provides 5-10x speedup compared to CPU inference.
"""

import logging
import os
from typing import List, Tuple, Optional, Any
from dataclasses import dataclass
from threading import Lock
import numpy as np
import cv2

logger = logging.getLogger(__name__)

# Check OpenVINO availability
try:
    from openvino import Core
    import openvino.properties as props
    OPENVINO_AVAILABLE = True
except ImportError:
    OPENVINO_AVAILABLE = False
    logger.warning("OpenVINO not installed. GPU acceleration disabled.")


@dataclass
class Detection:
    """YOLO detection result."""
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    class_id: int


class OpenVINOYOLO:
    """
    YOLO model using OpenVINO for Intel GPU acceleration.
    Thread-safe with inference locking.

    Supports both CPU and GPU (Intel Iris Xe, Arc, etc.)
    GPU provides 5-10x speedup over CPU.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "AUTO",  # AUTO, CPU, GPU
        cache_dir: str = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ):
        """
        Initialize OpenVINO YOLO model.

        Args:
            model_path: Path to OpenVINO model (.xml) or folder
            device: Device to run on (AUTO, CPU, GPU)
            cache_dir: Directory to cache compiled models
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
        """
        if not OPENVINO_AVAILABLE:
            raise RuntimeError("OpenVINO not installed")

        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.model = None
        self.input_shape = (640, 640)  # Default YOLO input size

        # Thread safety - OpenVINO infer request is NOT thread-safe
        self._infer_lock = Lock()

        # Find model file
        if os.path.isdir(model_path):
            # Look for .xml file in directory
            for f in os.listdir(model_path):
                if f.endswith('.xml'):
                    model_path = os.path.join(model_path, f)
                    break

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")

        self.model_path = model_path
        self.cache_dir = cache_dir or os.path.join(
            os.path.dirname(model_path), "openvino_cache"
        )

        # Initialize OpenVINO
        self._core = Core()
        self._compiled_model = None
        self._infer_request = None

        # Log available devices
        devices = self._core.available_devices
        logger.info(f"OpenVINO available devices: {devices}")

        # Check if GPU is available
        self.gpu_available = "GPU" in devices
        if self.gpu_available:
            gpu_name = self._core.get_property("GPU", "FULL_DEVICE_NAME")
            logger.info(f"Intel GPU detected: {gpu_name}")

        # Auto-select device
        if device == "AUTO":
            self.device = "GPU" if self.gpu_available else "CPU"
            logger.info(f"Auto-selected device: {self.device}")

        self._load_model()

    def _load_model(self):
        """Load and compile the model."""
        logger.info(f"Loading OpenVINO model on {self.device}...")

        # Read model
        model = self._core.read_model(self.model_path)

        # Get input shape
        input_layer = model.input(0)
        self.input_shape = tuple(input_layer.shape[2:4])  # H, W
        logger.info(f"Model input shape: {self.input_shape}")

        # Configure device
        config = {
            "PERFORMANCE_HINT": "LATENCY",
        }

        # Enable model caching for faster subsequent loads
        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)
            config["CACHE_DIR"] = self.cache_dir

        # GPU-specific optimizations (only add supported options)
        if self.device == "GPU":
            # Check which properties are supported
            try:
                supported = self._core.get_property("GPU", "SUPPORTED_PROPERTIES")
                if "GPU_QUEUE_PRIORITY" in supported:
                    config["GPU_QUEUE_PRIORITY"] = "HIGH"
            except Exception:
                pass  # Use defaults

        # Compile model
        self._compiled_model = self._core.compile_model(
            model, self.device, config
        )
        self._infer_request = self._compiled_model.create_infer_request()

        logger.info(f"Model compiled on {self.device}")

    def _preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """
        Preprocess image for YOLO inference.

        Args:
            image: Input image (BGR or RGB, HWC format)

        Returns:
            (preprocessed_tensor, scale, original_size)
        """
        original_h, original_w = image.shape[:2]
        target_h, target_w = self.input_shape

        # Calculate scale
        scale = min(target_w / original_w, target_h / original_h)
        new_w = int(original_w * scale)
        new_h = int(original_h * scale)

        # Resize
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Create padded image (letterbox)
        padded = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        pad_x = (target_w - new_w) // 2
        pad_y = (target_h - new_h) // 2
        padded[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

        # Convert to NCHW format and normalize
        tensor = padded.transpose(2, 0, 1).astype(np.float32) / 255.0
        tensor = np.expand_dims(tensor, 0)

        return tensor, scale, (pad_x, pad_y)

    def _postprocess(
        self,
        output: np.ndarray,
        scale: float,
        pad: Tuple[int, int],
        original_size: Tuple[int, int]
    ) -> List[Detection]:
        """
        Postprocess YOLO output to get detections.

        Args:
            output: Raw model output
            scale: Preprocessing scale factor
            pad: Padding offset (x, y)
            original_size: Original image size (w, h)

        Returns:
            List of Detection objects
        """
        # Output shape: (1, num_classes + 4, num_boxes) -> transpose to (num_boxes, num_classes + 4)
        predictions = output[0].T

        # Filter by confidence
        # For detection models: [x, y, w, h, conf, class_scores...]
        # For some models: [x, y, w, h, class_scores...]

        boxes = []
        scores = []
        class_ids = []

        num_outputs = predictions.shape[1]

        if num_outputs == 5:
            # Format: [x, y, w, h, conf] - single class
            for pred in predictions:
                x, y, w, h, conf = pred
                if conf >= self.conf_threshold:
                    boxes.append([x - w/2, y - h/2, x + w/2, y + h/2])
                    scores.append(conf)
                    class_ids.append(0)
        else:
            # Format: [x, y, w, h, class_scores...]
            for pred in predictions:
                x, y, w, h = pred[:4]
                class_scores = pred[4:]
                class_id = np.argmax(class_scores)
                conf = class_scores[class_id]

                if conf >= self.conf_threshold:
                    boxes.append([x - w/2, y - h/2, x + w/2, y + h/2])
                    scores.append(conf)
                    class_ids.append(class_id)

        if not boxes:
            return []

        boxes = np.array(boxes)
        scores = np.array(scores)
        class_ids = np.array(class_ids)

        # Apply NMS
        indices = cv2.dnn.NMSBoxes(
            boxes.tolist(),
            scores.tolist(),
            self.conf_threshold,
            self.iou_threshold
        )

        if len(indices) == 0:
            return []

        # Convert coordinates back to original image space
        pad_x, pad_y = pad
        orig_w, orig_h = original_size

        detections = []
        for i in indices:
            idx = i[0] if isinstance(i, (list, np.ndarray)) else i

            x1, y1, x2, y2 = boxes[idx]

            # Remove padding offset
            x1 = (x1 - pad_x) / scale
            y1 = (y1 - pad_y) / scale
            x2 = (x2 - pad_x) / scale
            y2 = (y2 - pad_y) / scale

            # Clip to image bounds
            x1 = max(0, min(x1, orig_w))
            y1 = max(0, min(y1, orig_h))
            x2 = max(0, min(x2, orig_w))
            y2 = max(0, min(y2, orig_h))

            detections.append(Detection(
                bbox=(int(x1), int(y1), int(x2), int(y2)),
                confidence=float(scores[idx]),
                class_id=int(class_ids[idx])
            ))

        return detections

    def __call__(
        self,
        image: np.ndarray,
        conf: float = None,
        verbose: bool = False,
        **kwargs
    ) -> List[List[Detection]]:
        """
        Run inference on image.

        Args:
            image: Input image (BGR format, HWC)
            conf: Override confidence threshold
            verbose: Print timing info

        Returns:
            List containing list of Detection objects (batch format for compatibility)
        """
        import time

        if conf is not None:
            self.conf_threshold = conf

        start = time.time()

        # Preprocess
        original_h, original_w = image.shape[:2]
        tensor, scale, pad = self._preprocess(image)

        preprocess_time = time.time() - start

        # Inference (thread-safe - OpenVINO infer request is NOT thread-safe)
        infer_start = time.time()
        with self._infer_lock:
            self._infer_request.infer({0: tensor})
            output = self._infer_request.get_output_tensor(0).data.copy()  # Copy to release lock faster
        infer_time = time.time() - infer_start

        # Postprocess
        post_start = time.time()
        detections = self._postprocess(
            output, scale, pad, (original_w, original_h)
        )
        postprocess_time = time.time() - post_start

        total_time = time.time() - start

        if verbose:
            logger.info(
                f"Inference: {infer_time*1000:.1f}ms, "
                f"Pre: {preprocess_time*1000:.1f}ms, "
                f"Post: {postprocess_time*1000:.1f}ms, "
                f"Total: {total_time*1000:.1f}ms"
            )

        # Return in Ultralytics-compatible format
        return [OpenVINOResult(detections, image.shape)]

    def predict(self, image: np.ndarray, **kwargs) -> List:
        """Alias for __call__ for compatibility."""
        return self(image, **kwargs)


class OpenVINOResult:
    """Ultralytics-compatible result wrapper."""

    def __init__(self, detections: List[Detection], img_shape: Tuple):
        self._detections = detections
        self._img_shape = img_shape
        self.boxes = OpenVINOBoxes(detections)

    def __len__(self):
        return len(self._detections)


class OpenVINOBoxes:
    """Ultralytics-compatible boxes wrapper."""

    def __init__(self, detections: List[Detection]):
        self._detections = detections

        if detections:
            import torch
            self.xyxy = torch.tensor([d.bbox for d in detections])
            self.conf = torch.tensor([d.confidence for d in detections])
            self.cls = torch.tensor([d.class_id for d in detections])
            self.data = torch.tensor([
                [d.bbox[0], d.bbox[1], d.bbox[2], d.bbox[3], d.confidence, d.class_id]
                for d in detections
            ])
        else:
            import torch
            self.xyxy = torch.tensor([])
            self.conf = torch.tensor([])
            self.cls = torch.tensor([])
            self.data = torch.tensor([])

    def __len__(self):
        return len(self._detections)

    def __iter__(self):
        for det in self._detections:
            yield OpenVINOBox(det)


class OpenVINOBox:
    """Single box wrapper."""

    def __init__(self, detection: Detection):
        import torch
        self.xyxy = [torch.tensor(detection.bbox)]
        self.conf = [torch.tensor(detection.confidence)]
        self.cls = [torch.tensor(detection.class_id)]


# Singleton instances for each model
_osb_yolo_gpu = None
_bubble_yolo_gpu = None


def get_osb_yolo_gpu() -> Optional[OpenVINOYOLO]:
    """Get OSB YOLO model optimized for Intel GPU."""
    global _osb_yolo_gpu

    if _osb_yolo_gpu is None:
        model_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "model", "animetext_yolov12x_openvino_model"
        )

        if os.path.exists(model_dir):
            try:
                _osb_yolo_gpu = OpenVINOYOLO(
                    model_path=model_dir,
                    device="GPU",  # Force GPU
                    conf_threshold=0.5,
                )
                logger.info("OSB YOLO loaded on Intel GPU")
            except Exception as e:
                logger.warning(f"Failed to load OSB YOLO on GPU: {e}")
                return None
        else:
            logger.warning(f"OSB OpenVINO model not found: {model_dir}")
            return None

    return _osb_yolo_gpu


def get_bubble_yolo_gpu() -> Optional[OpenVINOYOLO]:
    """Get Bubble YOLO model optimized for Intel GPU."""
    global _bubble_yolo_gpu

    if _bubble_yolo_gpu is None:
        # Try INT8 first, then FP32
        model_dirs = [
            os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "model", "model_int8_openvino_model"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "model", "model_openvino_model"),
        ]

        for model_dir in model_dirs:
            if os.path.exists(model_dir):
                try:
                    _bubble_yolo_gpu = OpenVINOYOLO(
                        model_path=model_dir,
                        device="GPU",  # Force GPU
                        conf_threshold=0.25,
                    )
                    logger.info(f"Bubble YOLO loaded on Intel GPU from {model_dir}")
                    break
                except Exception as e:
                    logger.warning(f"Failed to load from {model_dir}: {e}")

        if _bubble_yolo_gpu is None:
            logger.warning("No Bubble OpenVINO model found for GPU")
            return None

    return _bubble_yolo_gpu
