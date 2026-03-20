"""
main.py — Application entry point.
Initializes the Flask app and registers all Blueprints.

Previous entry point: app.py (kept for backward compatibility)
"""
from pathlib import Path
from dotenv import load_dotenv

# Load .env file from project root BEFORE any other imports
_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    load_dotenv(_env_path)

import os
import logging

from flask import Flask
from flask_cors import CORS

from services.manager import Services
from api.routes_core import core_bp
from api.routes_extension import extension_api
from api.routes_unified import register_unified_api, unified_api as unified_blueprint
from api.routes_fast import register_fast_api
from api.routes_parallel import register_parallel_api

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "secret_key")

# Enable CORS
CORS(app, resources={
    r"/health": {"origins": "*"},
    r"/v1/*": {"origins": "*"},
    r"/v2/*": {"origins": "*"},
    r"/api/*": {"origins": "*"},
})

# Register Blueprints
app.register_blueprint(core_bp)         # Core UI routes: / and /translate
app.register_blueprint(extension_api)   # Legacy V1/V2 APIs
register_unified_api(app)               # Unified API at /api/translate
register_fast_api(app)                  # Fast API at /api/fast/*
register_parallel_api(app)             # Parallel API at /api/parallel/*

# Preload models at startup for faster first request
logger.info("Preloading models...")
try:
    Services.preload_all()
    logger.info("Models loaded!")
    logger.info("Warming up models...")
    warmup_timings = Services.warmup_models()
    logger.info(f"Model warmup complete: {warmup_timings}")
except Exception as e:
    logger.warning(f"Preload failed (will load on first request): {e}")
    logger.warning("If you see numpy errors, try: pip install 'numpy<2.0'")


if __name__ == "__main__":
    app.run(debug=True)
