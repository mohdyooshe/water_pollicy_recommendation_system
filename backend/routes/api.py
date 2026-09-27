"""
Flask API Blueprint for Water Policy Recommendation System.
Provides endpoints for health checks, corpus states, and policy recommendations.
"""

import time
import logging
from flask import Blueprint, request, jsonify
from pydantic import ValidationError

from backend.schemas import WaterSituationRequest
from backend.services.recommendation_service import RecommendationService

logger = logging.getLogger("water_policy_flask_api.routes")

api_bp = Blueprint("api", __name__, url_prefix="/api")


@api_bp.route("/health", methods=["GET"])
def health_check():
    """
    Returns operational health status and service identifier.
    Matches FastAPI GET /api/health schema.
    """
    return jsonify({
        "status": "ok",
        "service": "water-policy-recommendation-api"
    }), 200


@api_bp.route("/states", methods=["GET"])
def get_states():
    """
    Returns list of distinct Indian states dynamically retrieved from the historical policy corpus.
    Matches FastAPI GET /api/states schema.
    """
    try:
        service = RecommendationService.get_instance()
        states = service.get_available_states()
        return jsonify({"states": states}), 200
    except Exception as e:
        logger.error("Error retrieving available states: %s", str(e), exc_info=True)
        return jsonify({
            "detail": f"Failed to retrieve states from corpus: {str(e)}"
        }), 500


@api_bp.route("/recommend", methods=["POST"])
def recommend_policy():
    """
    Core recommendation endpoint:
    1. Validates input scenario using Pydantic WaterSituationRequest.
    2. Passes validated request to RecommendationService (which queries the existing NLP engine).
    3. Returns structured JSON recommendation payload.
    Matches FastAPI POST /api/recommend schema.
    """
    start_time = time.perf_counter()

    data = request.get_json(silent=True)
    if data is None:
        return jsonify({
            "detail": "Request body must be valid JSON."
        }), 422

    # Validate input data against Pydantic schema
    try:
        situation_request = WaterSituationRequest(**data)
    except ValidationError as val_err:
        error_msgs = []
        for err in val_err.errors():
            field = " -> ".join(str(loc) for loc in err.get("loc", []))
            msg = err.get("msg", "Invalid value")
            error_msgs.append(f"{field}: {msg}" if field else msg)
        detail_msg = "; ".join(error_msgs)
        logger.warning("Validation error on /api/recommend: %s", detail_msg)
        return jsonify({"detail": detail_msg}), 422
    except ValueError as ve:
        logger.warning("Value error on /api/recommend: %s", str(ve))
        return jsonify({"detail": str(ve)}), 422

    logger.info(
        "Received recommendation request for state='%s', season='%s', demand='%s', severity='%s', availability='%s', reservoir='%s', rainfall='%s'",
        situation_request.state,
        situation_request.season,
        situation_request.primary_water_demand,
        situation_request.shortage_severity,
        situation_request.water_availability,
        situation_request.reservoir_level,
        situation_request.rainfall_status
    )

    try:
        service = RecommendationService.get_instance()
        response = service.get_recommendations(situation_request)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        logger.info(
            "Processed request for state='%s' [severity='%s'] in %.2f ms | Generated %d recommendations | Retrieved %d evidence clauses",
            situation_request.state,
            situation_request.shortage_severity,
            elapsed_ms,
            len(response.recommendations),
            len(response.evidence)
        )
        return jsonify(response.model_dump()), 200

    except ValueError as ve:
        logger.warning("Business logic validation error: %s", str(ve))
        return jsonify({"detail": str(ve)}), 422
    except Exception as e:
        logger.error("Internal error during recommendation generation: %s", str(e), exc_info=True)
        return jsonify({
            "detail": "An unexpected error occurred while generating water policy recommendations."
        }), 500
