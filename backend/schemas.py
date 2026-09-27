"""
Pydantic Schemas for the Water Policy Recommendation API.
Defines clean request validation models and structured presentation response models.
Includes season and primary_water_demand context variables.
"""

from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


# ==============================================================================
# REQUEST SCHEMAS
# ==============================================================================

class WaterSituationRequest(BaseModel):
    """
    Input scenario representing the regional water situation.
    """
    state: str = Field(
        ...,
        description="Name of the Indian State (e.g. 'Maharashtra', 'Tamil Nadu', 'Karnataka', 'Rajasthan')",
        examples=["Maharashtra"]
    )
    season: str = Field(
        default="SUMMER",
        description="Hydrological season: 'MONSOON', 'POST_MONSOON', 'WINTER', or 'SUMMER'",
        examples=["SUMMER"]
    )
    water_availability: str = Field(
        ...,
        description="Current water availability level: 'Very Low', 'Low', 'Normal', or 'High'",
        examples=["Low"]
    )
    reservoir_level: str = Field(
        ...,
        description="Reservoir storage indicator, e.g. '25%', 'Low', '50%', '80%', 'Normal'",
        examples=["25%"]
    )
    rainfall_status: str = Field(
        ...,
        description="Seasonal rainfall status: 'Severe Deficit', 'Below Normal', 'Normal', 'Above Normal'",
        examples=["Below Normal"]
    )
    shortage_severity: str = Field(
        ...,
        description="Water shortage severity classification: 'None', 'Mild', 'Moderate', or 'Severe'",
        examples=["Severe"]
    )
    primary_water_demand: str = Field(
        default="MIXED",
        description="Main water-demand sector: 'DRINKING_WATER', 'AGRICULTURE', 'INDUSTRIAL', or 'MIXED'",
        examples=["DRINKING_WATER"]
    )

    @field_validator("state")
    @classmethod
    def validate_state(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("State name must not be empty.")
        return cleaned

    @field_validator("season")
    @classmethod
    def validate_season(cls, v: str) -> str:
        cleaned = v.strip().upper().replace(" ", "_").replace("-", "_")
        if cleaned in ["PRE_MONSOON", "PREMONSOON", "ZAID"]:
            cleaned = "SUMMER"
        elif cleaned in ["KHARIF"]:
            cleaned = "MONSOON"
        elif cleaned in ["RABI"]:
            cleaned = "WINTER"
        valid = {"MONSOON", "POST_MONSOON", "WINTER", "SUMMER"}
        if cleaned not in valid:
            raise ValueError(f"Season must be one of: MONSOON, POST_MONSOON, WINTER, SUMMER. Got: '{v}'")
        return cleaned

    @field_validator("water_availability")
    @classmethod
    def validate_water_availability(cls, v: str) -> str:
        cleaned = v.strip()
        valid = {"very low", "low", "normal", "high"}
        if cleaned.lower() not in valid:
            raise ValueError(f"Water availability must be one of: Very Low, Low, Normal, High. Got: '{v}'")
        return cleaned.title()

    @field_validator("reservoir_level")
    @classmethod
    def validate_reservoir_level(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Reservoir level must not be empty.")
        return cleaned

    @field_validator("rainfall_status")
    @classmethod
    def validate_rainfall_status(cls, v: str) -> str:
        cleaned = v.strip()
        valid_terms = {"severe deficit", "below normal", "normal", "above normal", "deficit", "excess"}
        if cleaned.lower() not in valid_terms:
            raise ValueError(f"Rainfall status must be one of: Severe Deficit, Below Normal, Normal, Above Normal. Got: '{v}'")
        return cleaned.title()

    @field_validator("shortage_severity")
    @classmethod
    def validate_shortage_severity(cls, v: str) -> str:
        cleaned = v.strip().title()
        valid = {"None", "Mild", "Moderate", "Severe"}
        if cleaned not in valid:
            raise ValueError(f"Shortage severity must be one of: None, Mild, Moderate, Severe. Got: '{v}'")
        return cleaned

    @field_validator("primary_water_demand")
    @classmethod
    def validate_primary_water_demand(cls, v: str) -> str:
        cleaned = v.strip().upper().replace(" ", "_").replace("-", "_")
        valid = {"DRINKING_WATER", "AGRICULTURE", "INDUSTRIAL", "MIXED"}
        if cleaned not in valid:
            raise ValueError(f"Primary water demand must be one of: DRINKING_WATER, AGRICULTURE, INDUSTRIAL, MIXED. Got: '{v}'")
        return cleaned


# ==============================================================================
# RESPONSE SCHEMAS
# ==============================================================================

class SituationModel(BaseModel):
    """Echoed situation parameters including season and demand context."""
    state: str = Field(..., description="Indian State evaluated")
    season: str = Field(default="SUMMER", description="Hydrological season evaluated")
    water_availability: str = Field(..., description="Availability status")
    reservoir_level: str = Field(..., description="Reservoir level percentage/status")
    rainfall_status: str = Field(..., description="Rainfall condition")
    shortage_severity: str = Field(..., description="Shortage severity category")
    primary_water_demand: str = Field(default="MIXED", description="Primary water demand context evaluated")


class RecommendationItem(BaseModel):
    """
    Synthesized policy recommendation item mapped from the engine output.
    """
    action: str = Field(..., description="Action category (e.g. DRINKING_WATER_PRIORITY, IRRIGATION_RESTRICTION)")
    policy_measure: str = Field(..., description="Operational policy recommendation description")
    severity: str = Field(..., description="Action severity level (LOW, MODERATE, HIGH, CRITICAL)")
    timeframe: str = Field(..., description="Action implementation timeframe (IMMEDIATE, SHORT_TERM, LONG_TERM)")
    evidence_quality: str = Field(..., description="Quality of supporting historical evidence (STRONG, MODERATE, WEAK, INSUFFICIENT)")
    evidence_count: int = Field(..., description="Number of supporting document passages retrieved")
    supporting_documents: List[str] = Field(default_factory=list, description="List of source policy document filenames")


class EvidenceItem(BaseModel):
    """
    Specific historical policy passage retrieved as evidence.
    """
    document: str = Field(..., description="Source policy document filename")
    state: str = Field(..., description="Jurisdiction / state of the source document")
    score: float = Field(..., description="Composite relevance score combining semantic similarity and state alignment")
    evidence_type: str = Field(..., description="Evidence tier: PRIMARY (same-state) or SECONDARY (cross-state)")
    action: str = Field(..., description="Action category classified from the clause")
    severity: str = Field(..., description="Severity level of the action")
    timeframe: str = Field(..., description="Timeframe of the action")
    clause: str = Field(..., description="Verbatim or extracted action clause from the government document")


class RecommendationResponse(BaseModel):
    """
    Complete recommendation response payload for the frontend.
    """
    success: bool = Field(True, description="Indicates whether the request completed successfully")
    status: Optional[str] = Field("RECOMMENDATIONS_GENERATED", description="Status code from engine")
    message: Optional[str] = Field(None, description="Informational message, e.g. for normal conditions")
    situation: SituationModel = Field(..., description="Echoed water situation")
    recommendations: List[RecommendationItem] = Field(default_factory=list, description="List of synthesized policy recommendations")
    evidence: List[EvidenceItem] = Field(default_factory=list, description="Historical evidence passages retrieved from corpus")
    disclaimer: Optional[str] = Field(
        None,
        description="Advisory disclaimer regarding the prototype nature of the recommendation engine"
    )


class HealthResponse(BaseModel):
    """Health check response schema."""
    status: str = Field("ok", description="Service status")
    service: str = Field("water-policy-recommendation-api", description="Service identifier")


class StatesResponse(BaseModel):
    """List of available states represented in the corpus."""
    states: List[str] = Field(..., description="List of Indian states available in the historical policy corpus")
