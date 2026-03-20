"""
Core web routes: UI home page and single-image translate form.
"""
from pathlib import Path
from dotenv import load_dotenv

# Load .env file from project root BEFORE any other imports
_env_path = Path(__file__).parent.parent / ".env"
if _env_path.exists():
    load_dotenv(_env_path)

import os
import base64
import logging
import concurrent.futures

import cv2
import numpy as np
from flask import Blueprint, render_template, request, redirect
from PIL import Image

from services.manager import Services
from services.image_processing.detect_bubbles import detect_bubbles
from services.image_processing.process_bubble import process_bubble
from services.rendering.add_text import add_text
from core.config import LANGUAGE_MAP, SOURCE_LANGUAGE_MAP

logger = logging.getLogger(__name__)

core_bp = Blueprint("core", __name__)

MODEL_PATH = "model/model.pt"


@core_bp.route("/")
def home():
    return render_template("index.html")


@core_bp.route("/translate", methods=["POST"])
def upload_file():
    selected_source = request.form.get("source_language", "Japanese").lower()
    source_lang = SOURCE_LANGUAGE_MAP.get(selected_source, "ja")

    selected_language = request.form.get("selected_language", "English").lower()
    target_lang = LANGUAGE_MAP.get(selected_language, "en")

    selected_font = request.form.get("selected_font", "animeace").lower()
    if selected_font == "animeace":
        selected_font += "_"

    if "file" in request.files:
        file = request.files["file"]
        name = file.filename.split(".")[0]

        file_stream = file.stream
        file_bytes = np.frombuffer(file_stream.read(), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        results = detect_bubbles(MODEL_PATH, image)

        hybrid_ocr = Services.get_hybrid_ocr()
        manga_translator = Services.get_translator()

        logger.info(f"Source: {source_lang}, Target: {target_lang}")

        ocr_images = []
        bubbles = []

        for result in results:
            x1, y1, x2, y2, score, class_id = result
            detected_image = image[int(y1):int(y2), int(x1):int(x2)]
            rgb_image = cv2.cvtColor(detected_image, cv2.COLOR_BGR2RGB)
            im = Image.fromarray(rgb_image)
            detected_image, cont = process_bubble(detected_image)
            ocr_images.append(im)
            bubbles.append((detected_image, cont))

        max_workers = max(1, int(os.getenv("OCR_WORKERS", "4")))

        def ocr_one(img):
            return hybrid_ocr.read(img, lang=source_lang)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            texts = list(executor.map(ocr_one, ocr_images))

        translations = manga_translator.translate_batch(
            texts,
            source_lang=source_lang,
            target_lang=target_lang,
        )

        for (detected_image, cont), text_translated in zip(bubbles, translations):
            add_text(detected_image, text_translated, f"fonts/{selected_font}i.ttf", cont)

        _, buffer = cv2.imencode(".png", image)
        image = buffer.tobytes()
        encoded_image = base64.b64encode(image).decode("utf-8")

        return render_template("translate.html", name=name, uploaded_image=encoded_image)

    return redirect("/")
