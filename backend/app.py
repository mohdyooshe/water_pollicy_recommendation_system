"""
Flask Backend Application for Water Policy Recommendation System.
Serves state-aware, severity-aware water rationing recommendations derived from historical policy corpus.
"""

import sys
import os
import logging
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, jsonify, send_from_directory, request
from flask_cors import CORS

from backend.routes.api import api_bp
from backend.services.recommendation_service import RecommendationService

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("water_policy_flask_api")

FRONTEND_DIR = PROJECT_ROOT / "frontend"


def create_app() -> Flask:
    """
    Application factory for the Flask backend.
    Configures CORS, registers API routes, serves frontend assets,
    and initializes precomputed embedding caches.
    """
    app = Flask(
        __name__,
        static_folder=str(FRONTEND_DIR),
        static_url_path=""
    )

    # Enable CORS for all API endpoints to allow fetch() from any client port or origin
    CORS(
        app,
        resources={
            r"/api/*": {
                "origins": "*",
                "methods": ["GET", "POST", "OPTIONS"],
                "allow_headers": ["Content-Type", "Authorization"]
            }
        },
        supports_credentials=True
    )

    # Register API blueprint
    app.register_blueprint(api_bp)

    # Warm up NLP recommendation engine and precomputed caches once at startup
    with app.app_context():
        logger.info("Initializing PolicyRecommendationEngine and precomputed corpus caches...")
        try:
            service = RecommendationService.get_instance()
            service.initialize()
            logger.info("Engine warm-up complete. Ready to serve Flask requests.")
        except Exception as e:
            logger.error("Error warming up recommendation engine: %s", str(e), exc_info=True)

    # Frontend serving routes
    @app.route("/")
    def index():
        """Serves the main HTML single-page application."""
        if (FRONTEND_DIR / "index.html").exists():
            return send_from_directory(str(FRONTEND_DIR), "index.html")
        return jsonify({
            "message": "Water Policy Recommendation Engine Flask API is running.",
            "health": "/api/health",
            "states": "/api/states",
            "recommend": "/api/recommend [POST]"
        })

    @app.route("/<path:filename>")
    def static_files(filename):
        """Serves CSS, JS, and asset files from the frontend directory."""
        file_path = FRONTEND_DIR / filename
        if file_path.exists() and file_path.is_file():
            return send_from_directory(str(FRONTEND_DIR), filename)
        # Fallback to index.html for client-side navigation
        if (FRONTEND_DIR / "index.html").exists():
            return send_from_directory(str(FRONTEND_DIR), "index.html")
        return jsonify({"error": "File not found"}), 404

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    logger.info("Starting Flask application on http://127.0.0.1:%d", port)
    app.run(host="127.0.0.1", port=port, debug=debug)
