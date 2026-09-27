"""
Recommendation Service Module.
Integrates the existing PolicyRecommendationEngine with the FastAPI application,
handling lifecycle caching and presentation mapping.
"""

import sys
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.recommendation_engine import PolicyRecommendationEngine, WaterSituation
from backend.schemas import (
    WaterSituationRequest,
    RecommendationResponse,
    SituationModel,
    RecommendationItem,
    EvidenceItem
)

logger = logging.getLogger("water_policy_api.service")


class RecommendationService:
    """
    Singleton service wrapper around the existing PolicyRecommendationEngine.
    Ensures precomputed embeddings and corpus chunks are loaded once into memory.
    """
    _instance: Optional["RecommendationService"] = None

    def __init__(self):
        self.engine: Optional[PolicyRecommendationEngine] = None
        self._is_initialized: bool = False

    @classmethod
    def get_instance(cls) -> "RecommendationService":
        if cls._instance is None:
            cls._instance = RecommendationService()
        return cls._instance

    def initialize(self) -> None:
        """
        Initializes the recommendation engine using cached embeddings and metadata.
        Safe to call multiple times; only initializes once.
        """
        if self._is_initialized and self.engine is not None:
            return

        logger.info("Initializing PolicyRecommendationEngine and loading corpus cache...")
        self.engine = PolicyRecommendationEngine()
        self.engine.initialize_corpus()
        self._is_initialized = True
        logger.info(
            "PolicyRecommendationEngine initialized successfully with %d indexed chunks across states: %s",
            len(self.engine.chunks),
            self.engine.get_available_states()
        )

    def get_available_states(self) -> List[str]:
        """
        Returns sorted list of distinct Indian states present in the policy corpus.
        """
        if not self._is_initialized or self.engine is None:
            self.initialize()
        return self.engine.get_available_states()

    def get_recommendations(self, request: WaterSituationRequest) -> RecommendationResponse:
        """
        Generates policy recommendations and maps existing engine outputs to the API presentation schema.
        """
        if not self._is_initialized or self.engine is None:
            self.initialize()

        # Build domain entity
        situation = WaterSituation(
            state=request.state,
            water_availability=request.water_availability,
            reservoir_level=request.reservoir_level,
            rainfall_status=request.rainfall_status,
            shortage_severity=request.shortage_severity,
            season=getattr(request, "season", "SUMMER"),
            primary_water_demand=getattr(request, "primary_water_demand", "MIXED")
        )

        # Execute existing recommendation engine
        raw_result = self.engine.recommend(situation)

        # Map situation
        situation_model = SituationModel(
            state=situation.state,
            season=situation.season,
            water_availability=situation.water_availability,
            reservoir_level=situation.reservoir_level,
            rainfall_status=situation.rainfall_status,
            shortage_severity=situation.shortage_severity,
            primary_water_demand=situation.primary_water_demand
        )

        # Flatten synthesized recommendations from immediate, short-term, and long-term groups
        raw_recs = (
            raw_result.get("immediate_recommendations", []) +
            raw_result.get("short_term_recommendations", []) +
            raw_result.get("long_term_measures", [])
        )

        recommendations = [
            RecommendationItem(
                action=r["action_category"],
                policy_measure=r["recommendation"],
                severity=r["severity"],
                timeframe=r["timeframe"],
                evidence_quality=r["evidence_quality"],
                evidence_count=r.get("evidence_count", 1),
                supporting_documents=r.get("supporting_documents", [])
            )
            for r in raw_recs
        ]

        # Map retrieved historical evidence
        evidence = [
            EvidenceItem(
                document=e["document"],
                state=e["state"],
                score=round(float(e["final_score"]), 4),
                evidence_type=e["evidence_tier"],
                action=e["action_category"],
                severity=e["action_severity"],
                timeframe=e["action_timeframe"],
                clause=e["action_sentence"]
            )
            for e in raw_result.get("retrieved_evidence", [])
        ]

        # Determine message
        status = raw_result.get("status", "RECOMMENDATIONS_GENERATED")
        message = raw_result.get("message")
        if not message and len(recommendations) == 0 and len(evidence) == 0:
            message = "No sufficiently relevant historical policy evidence was found for this situation."

        return RecommendationResponse(
            success=True,
            status=status,
            message=message,
            situation=situation_model,
            recommendations=recommendations,
            evidence=evidence,
            disclaimer=raw_result.get("disclaimer")
        )
