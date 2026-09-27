"""
Enhanced Recommendation Engine for State-wise Water Rationing.
Phase 2.5: Season-Aware, Demand-Aware, Action-Diverse, and Strictly Consistent.

Integrates:
  1. Action Severity Levels (LOW, MODERATE, HIGH, CRITICAL)
  2. Severity-Aware Filtering (prevents harsh rationing under mild conditions)
  3. Timeframe Separation (IMMEDIATE vs. SHORT_TERM vs. LONG_TERM)
  4. State-Aware Composite Scoring (PRIMARY same-state vs. SECONDARY cross-state)
  5. Season-Aware Context & Scoring (MONSOON, POST_MONSOON, WINTER, SUMMER)
  6. Demand-Aware Context & Scoring (DRINKING_WATER, AGRICULTURE, INDUSTRIAL, MIXED)
  7. Strict Sentence-Level Action-Evidence Consistency Check (no clause-action mismatch)
  8. Action Diversity Mechanism (prevents single-action irrigation domination)
  9. Precomputed Embeddings Caching for Sub-Second Interactive Execution
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataclasses import dataclass, asdict
from enum import Enum
from typing import List, Dict, Any, Optional, Tuple
import json
import re
import numpy as np
import pandas as pd

from config import RECOMMENDATIONS_DIR, EMBEDDING_MODEL_NAME, DATA_DIR, CLEANED_DIR
from src.bert_embeddings import PolicyEmbedder, split_text_into_chunks
from src.similarity import compute_cosine_similarity
from src.preprocessing import tokenize_for_lda
from src.lda_model import WaterPolicyLDATrainer


CACHE_EMBEDDINGS_FILE = DATA_DIR / "cache_embeddings.npz"
CACHE_CHUNKS_FILE = DATA_DIR / "cache_chunks.json"


# Standard Enums
class ActionSeverity(str, Enum):
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class ActionTimeframe(str, Enum):
    IMMEDIATE = "IMMEDIATE"
    SHORT_TERM = "SHORT_TERM"
    LONG_TERM = "LONG_TERM"


class PassageType(str, Enum):
    ACTION = "ACTION"              # Direct operational rule, restriction, quota
    OBJECTIVE = "OBJECTIVE"        # Broad policy goal or principle
    AUTHORITY = "AUTHORITY"        # Statutory power / establishment
    PROCEDURAL = "PROCEDURAL"      # Procedural order, index, court heading
    BACKGROUND = "BACKGROUND"      # Preamble, history, definition
    STATISTICAL = "STATISTICAL"    # Data table, census, rainfall index


class EvidenceTier(str, Enum):
    PRIMARY = "PRIMARY"            # Same-state historical precedent
    SECONDARY = "SECONDARY"        # Cross-state comparative precedent


class EvidenceQuality(str, Enum):
    STRONG = "STRONG"              # Multiple relevant primary passages
    MODERATE = "MODERATE"          # At least one primary or multiple high-similarity secondary
    WEAK = "WEAK"                  # Mostly cross-state or borderline similarity
    INSUFFICIENT = "INSUFFICIENT"  # Insufficient or no matching action evidence


# Canonical Project Seasons
VALID_SEASONS = {"MONSOON", "POST_MONSOON", "WINTER", "SUMMER"}

# Canonical Water Demands
VALID_DEMANDS = {"DRINKING_WATER", "AGRICULTURE", "INDUSTRIAL", "MIXED"}

# Season Keywords for Evidence Detection
SEASON_KEYWORDS: Dict[str, List[str]] = {
    "MONSOON": [r"\bmonsoon\b", r"\bkharif\b", r"\bsouth-west\s+monsoon\b", r"\brainy\s+season\b"],
    "POST_MONSOON": [r"\bpost-monsoon\b", r"\bnorth-east\s+monsoon\b", r"\bretrieval\s+monsoon\b"],
    "WINTER": [r"\brabi\b", r"\bwinter\b"],
    "SUMMER": [r"\bsummer\b", r"\bzaid\b", r"\bpre-monsoon\b", r"\bhot\s+weather\b", r"\bacute\s+summer\b"]
}

# Demand Keywords for Evidence Detection
DEMAND_KEYWORDS: Dict[str, List[str]] = {
    "DRINKING_WATER": [r"\bdrinking\b", r"\bdomestic\b", r"\bpotable\b", r"\bmunicipal\b", r"\btanker\b"],
    "AGRICULTURE": [r"\birrigation\b", r"\bcanal\b", r"\bcrop\b", r"\bagricultur\b", r"\bfarming\b", r"\bpaddy\b", r"\bsugarcane\b"],
    "INDUSTRIAL": [r"\bindustr\b", r"\bcommercial\b", r"\beffluent\b", r"\bmanufacturing\b"]
}

# LDA Topic Mapping
LDA_TOPIC_LABELS: Dict[int, str] = {
    0: "Drought Vulnerability & Agricultural Scarcity Assessment",
    1: "Inter-State River Disputes & Environmental Flow Management",
    2: "State Water Planning & Sectoral Allocation",
    3: "Volumetric Irrigation Entitlements & Regulatory Enforcement"
}


# Action Category Configuration
CATEGORY_METADATA: Dict[str, Dict[str, Any]] = {
    "DRINKING_WATER_PRIORITY": {
        "severity": ActionSeverity.CRITICAL,
        "timeframe": ActionTimeframe.IMMEDIATE,
        "default_type": PassageType.ACTION,
        "description": "Prioritize domestic and drinking water supply as the mandatory first charge on available storage, restricting competing demands."
    },
    "EMERGENCY_ALLOCATION": {
        "severity": ActionSeverity.CRITICAL,
        "timeframe": ActionTimeframe.IMMEDIATE,
        "default_type": PassageType.ACTION,
        "description": "Deploy emergency drinking water supply logistics, water tankers, deepening borewells, and activating scarcity contingency relief funds."
    },
    "IRRIGATION_RESTRICTION": {
        "severity": ActionSeverity.HIGH,
        "timeframe": ActionTimeframe.IMMEDIATE,
        "default_type": PassageType.ACTION,
        "description": "Curtail canal water supply for seasonal agriculture, defer water-intensive perennial crops (e.g. sugarcane/paddy), and enforce rotational rationing."
    },
    "SUPPLY_ROTATION": {
        "severity": ActionSeverity.HIGH,
        "timeframe": ActionTimeframe.IMMEDIATE,
        "default_type": PassageType.ACTION,
        "description": "Enforce strict rotational canal supply (warabandi/shejpali), alternate-day municipal distribution rosters, and interval delivery schedules."
    },
    "INDUSTRIAL_RESTRICTION": {
        "severity": ActionSeverity.HIGH,
        "timeframe": ActionTimeframe.SHORT_TERM,
        "default_type": PassageType.ACTION,
        "description": "Implement staged percentage cuts on surface water allocations to industrial units, restricting fresh water allocations to water-intensive industries."
    },
    "RESERVOIR_MANAGEMENT": {
        "severity": ActionSeverity.HIGH,
        "timeframe": ActionTimeframe.IMMEDIATE,
        "default_type": PassageType.ACTION,
        "description": "Enforce strict reservoir rule curve management, reserve remaining live storage for drinking, and strictly protect dead storage."
    },
    "WATER_ALLOCATION": {
        "severity": ActionSeverity.MODERATE,
        "timeframe": ActionTimeframe.SHORT_TERM,
        "default_type": PassageType.ACTION,
        "description": "Review and rebalance sectoral water allocations across domestic, irrigation, and industrial categories to reflect basin deficit sharing."
    },
    "NON_ESSENTIAL_USE_RESTRICTION": {
        "severity": ActionSeverity.MODERATE,
        "timeframe": ActionTimeframe.IMMEDIATE,
        "default_type": PassageType.ACTION,
        "description": "Restrict non-potable and non-essential potable water usage, including vehicle washing, construction, and recreational water bodies."
    },
    "WATER_USE_REGULATION": {
        "severity": ActionSeverity.LOW,
        "timeframe": ActionTimeframe.SHORT_TERM,
        "default_type": PassageType.ACTION,
        "description": "Conduct water audits, inspect conveyance losses, mandate bulk metering, and enforce penalties for unauthorized extraction."
    },
    "WASTEWATER_REUSE": {
        "severity": ActionSeverity.LOW,
        "timeframe": ActionTimeframe.LONG_TERM,
        "default_type": PassageType.OBJECTIVE,
        "description": "Mandate secondary treated sewage effluent utilization for industrial cooling, processing, and non-potable municipal applications."
    },
    "WATER_CONSERVATION": {
        "severity": ActionSeverity.LOW,
        "timeframe": ActionTimeframe.LONG_TERM,
        "default_type": PassageType.OBJECTIVE,
        "description": "Promote micro-irrigation (drip/sprinkler), canal lining, artificial groundwater recharge, and public water conservation."
    },
    "OTHER": {
        "severity": ActionSeverity.LOW,
        "timeframe": ActionTimeframe.SHORT_TERM,
        "default_type": PassageType.PROCEDURAL,
        "description": "General administrative, legal, or procedural provisions."
    }
}

# Backward compatibility aliases for existing metadata lookups
CATEGORY_METADATA["EMERGENCY_WATER_SUPPLY"] = CATEGORY_METADATA["EMERGENCY_ALLOCATION"]
CATEGORY_METADATA["INDUSTRIAL_WATER_RESTRICTION"] = CATEGORY_METADATA["INDUSTRIAL_RESTRICTION"]
CATEGORY_METADATA["RESERVOIR_PRESERVATION"] = CATEGORY_METADATA["RESERVOIR_MANAGEMENT"]
CATEGORY_METADATA["SECTORAL_ALLOCATION_ADJUSTMENT"] = CATEGORY_METADATA["WATER_ALLOCATION"]
CATEGORY_METADATA["ENTITLEMENT_REGULATION"] = CATEGORY_METADATA["WATER_ALLOCATION"]
CATEGORY_METADATA["DROUGHT_RESPONSE"] = CATEGORY_METADATA["EMERGENCY_ALLOCATION"]


@dataclass
class WaterSituation:
    """Represents the user's current regional water scenario."""
    state: str
    water_availability: str                # High, Normal, Low, Very Low
    reservoir_level: str                   # e.g., "25%", "Low", "50%", "Normal", "80%"
    rainfall_status: str                   # Above Normal, Normal, Below Normal, Severe Deficit
    shortage_severity: str                 # None, Mild, Moderate, Severe
    season: str = "SUMMER"                 # MONSOON, POST_MONSOON, WINTER, SUMMER
    primary_water_demand: str = "MIXED"    # DRINKING_WATER, AGRICULTURE, INDUSTRIAL, MIXED

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


class QueryBuilder:
    """
    Constructs clean, targeted, non-repetitive search queries incorporating
    state, season, severity, reservoir status, and primary water demand.
    """
    @staticmethod
    def build_query(situation: WaterSituation) -> str:
        state = situation.state.strip()
        avail = situation.water_availability.strip().lower()
        res_raw = situation.reservoir_level.strip().lower()
        rain = situation.rainfall_status.strip().lower()
        sev = situation.shortage_severity.strip().lower()
        season = getattr(situation, "season", "SUMMER").strip().upper()
        demand = getattr(situation, "primary_water_demand", "MIXED").strip().upper()

        # Check for normal / surplus conditions
        if (avail == "high" or "80" in res_raw or "above" in rain) and (sev in ["none", "mild"]):
            return f"{state} normal water supply seasonal reservoir storage allocation regular water distribution"

        parts = [state]

        # 1. Season context
        if season == "SUMMER":
            parts.append("summer acute water scarcity pre-monsoon")
        elif season == "MONSOON":
            parts.append("monsoon kharif seasonal inflow")
        elif season == "POST_MONSOON":
            parts.append("post-monsoon reservoir conservation")
        elif season == "WINTER":
            parts.append("winter rabi seasonal allocation")

        # 2. Severity descriptor
        if sev == "severe":
            parts.append("severe water shortage drought distress")
        elif sev == "moderate":
            parts.append("water deficit shortage allocation adjustment")
        elif sev == "mild":
            parts.append("water scarcity conservation regulation")
        else:
            parts.append("water supply management")

        # 3. Reservoir level descriptor
        pct_match = re.search(r"(\d+)\s*%", res_raw)
        pct_val = int(pct_match.group(1)) if pct_match else None

        if (pct_val is not None and pct_val <= 30) or avail in ["very low", "low"] or "low" in res_raw:
            parts.append("low reservoir live storage deficit")
        elif (pct_val is not None and pct_val <= 60) or avail == "normal" or "normal" in res_raw:
            parts.append("reservoir storage management")
        else:
            parts.append("reservoir storage")

        # 4. Rainfall descriptor
        if "severe" in rain or "deficit" in rain:
            parts.append("severe rainfall deficit")
        elif "below" in rain:
            parts.append("below normal rainfall")

        # 5. Targeted demand descriptor
        if demand == "DRINKING_WATER":
            parts.append("drinking water priority domestic municipal supply tanker emergency reservation")
        elif demand == "AGRICULTURE":
            parts.append("agricultural irrigation restriction canal water supply rotation crop quota")
        elif demand == "INDUSTRIAL":
            parts.append("industrial water allocation restriction cut treated wastewater reuse")
        elif demand == "MIXED":
            parts.append("sectoral water allocation domestic irrigation industry distress sharing")

        return " ".join(parts).strip()


class EnhancedActionClassifier:
    """
    Context-aware rule-based classifier with sentence-level consistency verification.
    Guarantees that a passage is only classified under an action category if an actual
    individual sentence in the passage directly and unambiguously supports that action.
    """

    PROCEDURAL_PATTERNS = [
        r"(?i)^\s*BEFORE\s+THE\s+HON['’]BLE\s+NATIONAL\s+GREEN\s+TRIBUNAL",
        r"(?i)ORIGINAL\s+APPLICATION\s+NO\.\s*\d+",
        r"(?i)^\s*WHEREAS\b",
        r"(?i)^\s*DISCLAIMER\s*:",
        r"(?i)This\s+paper\s+can\s+be\s+downloaded\s+in\s+PDF\s+format",
        r"(?i)^\s*\(For\s+Office\s+Use\s+Only\)",
        r"(?i)^\s*TABLE\s+OF\s+CONTENTS\b",
        r"(?i)^\s*INDEX\b",
        r"(?i)^\s*SHORT\s+TITLE\s+AND\s+COMMENCEMENT\b",
        r"(?i)^\s*STATEMENT\s+OF\s+OBJECTS\s+AND\s+REASONS\b"
    ]

    ACTION_RULES: Dict[str, Dict[str, Any]] = {
        "DRINKING_WATER_PRIORITY": {
            "severity": ActionSeverity.CRITICAL,
            "timeframe": ActionTimeframe.IMMEDIATE,
            "default_type": PassageType.ACTION,
            "patterns": [
                r"(?:first|top)\s+priority.*(?:drinking|domestic|basic)",
                r"priority.*(?:drinking|domestic)\s+water",
                r"drinking\s+water.*(?:shall\s+be\s+met|first\s+charge|top\s+priority)",
                r"reservation\s+(?:of\s+water\s+)?for\s+drinking"
            ]
        },
        "EMERGENCY_ALLOCATION": {
            "severity": ActionSeverity.CRITICAL,
            "timeframe": ActionTimeframe.IMMEDIATE,
            "default_type": PassageType.ACTION,
            "patterns": [
                r"emergency\s+(?:drinking\s+)?water\s+(?:supply|allocation|relief|measures?)",
                r"(?:tanker|tankers)\b.*(?:drinking\s+water|water\s+supply)",
                r"drinking\s+water.*(?:via|through|by)\s+tankers?",
                r"scarcity\s+(?:contingency|relief)\s+(?:action\s+)?plan",
                r"relief\s+works\s+undertaken.*drought"
            ]
        },
        "IRRIGATION_RESTRICTION": {
            "severity": ActionSeverity.HIGH,
            "timeframe": ActionTimeframe.IMMEDIATE,
            "default_type": PassageType.ACTION,
            "patterns": [
                r"cut\s+to\s+the\s+irrigation",
                r"(?:curtail|curtailment|restrict|restriction|cut|reduction)\s+(?:of\s+|in\s+)?(?:canal|irrigation|water\s+to\s+irrigation)",
                r"(?:irrigation|canal)\s+(?:water\s+)?(?:shall\s+be\s+)?(?:curtailed|restricted|reduced|cut|stopped)",
                r"protective\s+irrigation\s+only",
                r"no\s+water.*(?:perennial|summer\s+crop|sugarcane|paddy)",
                r"curtailment\s+of\s+water"
            ]
        },
        "SUPPLY_ROTATION": {
            "severity": ActionSeverity.HIGH,
            "timeframe": ActionTimeframe.IMMEDIATE,
            "default_type": PassageType.ACTION,
            "patterns": [
                r"rotation\s+schedule",
                r"programme\s+of\s+rotation",
                r"rotational\s+(?:water\s+supply|canal|irrigation|distribution|system)",
                r"during\s+the\s+rotation\s+period",
                r"roster\s+(?:system|schedule)",
                r"warabandi|shejpali"
            ]
        },
        "INDUSTRIAL_RESTRICTION": {
            "severity": ActionSeverity.HIGH,
            "timeframe": ActionTimeframe.SHORT_TERM,
            "default_type": PassageType.ACTION,
            "patterns": [
                r"cut\s+for\s+industr",
                r"cut\s+in\s+non-irrigation\s+uses.*industr",
                r"(?:curtail|curtailment|restrict|restriction|cut|reduction)\s+(?:of\s+|in\s+)?(?:water\s+(?:to|for)\s+industr|industrial\s+water)",
                r"industrial.*(?:curtailed|restricted|reduced|cut)",
                r"fresh\s+water\s+(?:to|for)\s+industr.*(?:restrict|curtail|cut|reduc)"
            ]
        },
        "RESERVOIR_MANAGEMENT": {
            "severity": ActionSeverity.HIGH,
            "timeframe": ActionTimeframe.IMMEDIATE,
            "default_type": PassageType.ACTION,
            "patterns": [
                r"reservoir.*not\s+attained\s+its\s+designed\s+capacity",
                r"storage\s+in\s+reservoirs?\s+shall\s+be\s+reserved",
                r"reservoir\s+storage.*reserved\s+for\s+drinking",
                r"rule\s+curve",
                r"proportion\s+to\s+the\s+live\s+storage",
                r"dead\s+storage"
            ]
        },
        "NON_ESSENTIAL_USE_RESTRICTION": {
            "severity": ActionSeverity.MODERATE,
            "timeframe": ActionTimeframe.IMMEDIATE,
            "default_type": PassageType.ACTION,
            "patterns": [
                r"non[- ]essential.*(?:use|consumption)",
                r"(?:ban|prohibit).*(?:washing\s+vehicles?|washing\s+cars?|gardening|construction)",
                r"potable\s+water.*(?:prohibited|banned)\s+for\s+construction"
            ]
        },
        "WATER_ALLOCATION": {
            "severity": ActionSeverity.MODERATE,
            "timeframe": ActionTimeframe.SHORT_TERM,
            "default_type": PassageType.ACTION,
            "patterns": [
                r"distribution\s+of\s+entitlements",
                r"sectoral\s+(?:water\s+)?allocation",
                r"allocation\s+to\s+domestic,\s*industry\s*&\s*irrigation",
                r"share\s+the\s+distress",
                r"deficit\s+sharing",
                r"allocation\s+criteria.*water\s+deficit",
                r"equitable\s+distribution\s+of\s+water.*scarcity"
            ]
        },
        "WATER_USE_REGULATION": {
            "severity": ActionSeverity.LOW,
            "timeframe": ActionTimeframe.SHORT_TERM,
            "default_type": PassageType.ACTION,
            "patterns": [
                r"water\s+audit",
                r"penalty\s+will\s+be\s+imposed.*(?:meter|lift|unauthorized|wasteful)",
                r"water\s+meters?\s+in\s+pressure\s+pipelines",
                r"volumetric\s+metering",
                r"tariff\s+for\s+bulk\s+water",
                r"unauthorized\s+(?:lifting|extraction|use)\s+of\s+water",
                r"penalty\s+for\s+(?:unauthorized|wasteful)"
            ]
        },
        "WASTEWATER_REUSE": {
            "severity": ActionSeverity.LOW,
            "timeframe": ActionTimeframe.LONG_TERM,
            "default_type": PassageType.OBJECTIVE,
            "patterns": [
                r"recycled\s+water",
                r"treated\s+(?:domestic\s+)?sewage",
                r"reuse\s+of\s+(?:waste\s*water|treated\s+effluent)",
                r"effluent.*(?:cooling|industrial\s+use)",
                r"dual\s+piping\s+system"
            ]
        },
        "WATER_CONSERVATION": {
            "severity": ActionSeverity.LOW,
            "timeframe": ActionTimeframe.LONG_TERM,
            "default_type": PassageType.OBJECTIVE,
            "patterns": [
                r"micro[- ]irrigation",
                r"rain\s*water\s+harvesting",
                r"aquifer\s+recharge",
                r"soil\s+and\s+water\s+conservation",
                r"drought\s+mitigation\s+measure",
                r"canal\s+lining"
            ]
        }
    }

    @classmethod
    def identify_passage_type(cls, passage: str) -> PassageType:
        """Determines whether text contains an operational action, objective, or boilerplate."""
        sample = passage[:300].strip()
        for pat in cls.PROCEDURAL_PATTERNS:
            if re.search(pat, sample):
                return PassageType.PROCEDURAL

        text_lower = passage.lower()

        # Check for tables / indices
        if "vulnerability index" in text_lower and ("component" in text_lower or "class" in text_lower):
            return PassageType.STATISTICAL

        # Check for statutory establishment
        if "there shall be established" in text_lower or "powers and functions of the authority" in text_lower:
            return PassageType.AUTHORITY

        return PassageType.ACTION

    @classmethod
    def is_valid_action_sentence(cls, sentence: str) -> bool:
        """
        Validates that a candidate sentence is an operational action clause,
        not a table of contents entry, heading, or outline fragment.
        """
        s = sentence.strip()
        if len(s) < 25 or len(s.split()) < 5:
            return False

        # Reject pure outline / index / heading lines (e.g. '8.2 Sectoral Allocation')
        if re.search(r"^\s*(?:\d+\.\d+|\d+\.0|[A-Z\s]{6,}:)", s) and not re.search(r"\b(?:shall|will|must|should|is|are)\b", s, re.IGNORECASE):
            return False

        # Must contain an operational action modal or normative verb
        action_modal_verb = re.search(
            r"\b(?:shall|will|must|should|is\s+to\s+be|are\s+to\s+be|curtailed|curtail|restricted|restrict|cut|priority|penalty|reserved|reserve|recycled|mandat|enforce|distribut|sharing|allocat|prohibit)\b",
            s,
            re.IGNORECASE
        )
        return bool(action_modal_verb)

    @classmethod
    def clean_clause(cls, sentence: str) -> str:
        """Cleans stray markers, legal item numbering, and leading junk from sentence."""
        clean = re.sub(r"^\s*(?:\([a-z0-9ivx]+\)|\d+\.\d+|\d+\.|\*|-)\s*", "", sentence.strip(), flags=re.IGNORECASE)
        # Collapse multiple spaces
        clean = re.sub(r"\s+", " ", clean).strip()
        return clean

    @classmethod
    def classify(cls, passage: str) -> Dict[str, Any]:
        """
        Classifies passage using strict sentence-level validation:
        1. Checks for non-actionable boilerplate.
        2. Splits passage into discrete sentences.
        3. Tests each action category against individual sentences.
        4. Verifies that the matching sentence contains an operational action modal/verb.
        5. If a valid sentence matches, returns that category and that exact sentence.
        6. If no valid sentence matches, marks as OTHER / BACKGROUND.
        """
        p_type = cls.identify_passage_type(passage)

        if p_type in [PassageType.PROCEDURAL, PassageType.STATISTICAL, PassageType.AUTHORITY]:
            return {
                "category": "OTHER",
                "passage_type": p_type,
                "severity": ActionSeverity.LOW,
                "timeframe": ActionTimeframe.SHORT_TERM,
                "action_sentence": cls.clean_clause(passage[:160]) + "..."
            }

        sentences = re.split(r"(?<=[.!?])\s+", passage)

        # Evaluate against action categories in order of policy priority
        for category, meta in cls.ACTION_RULES.items():
            for pat in meta["patterns"]:
                for s in sentences:
                    s_clean = s.strip()
                    if cls.is_valid_action_sentence(s_clean) and re.search(pat, s_clean, re.IGNORECASE):
                        return {
                            "category": category,
                            "passage_type": meta["default_type"],
                            "severity": meta["severity"],
                            "timeframe": meta["timeframe"],
                            "action_sentence": cls.clean_clause(s_clean)
                        }

        # If no specific action matched, return OTHER / BACKGROUND
        first_clean = cls.clean_clause(sentences[0]) if sentences else passage[:160]
        return {
            "category": "OTHER",
            "passage_type": PassageType.BACKGROUND,
            "severity": ActionSeverity.LOW,
            "timeframe": ActionTimeframe.SHORT_TERM,
            "action_sentence": first_clean[:180] + ("..." if len(first_clean) > 180 else "")
        }


class PolicyRecommendationEngine:
    """
    Context-Aware, State-Aware, Severity-Aware, and Demand-Diverse Policy Recommendation Engine.
    """
    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        self.model_name = model_name
        self.embedder: Optional[PolicyEmbedder] = None
        self.chunks: List[Dict[str, Any]] = []
        self.chunk_embeddings: Optional[np.ndarray] = None
        self.doc_metadata: Dict[str, Dict[str, Any]] = {}
        self.doc_topics: Dict[str, Dict[str, Any]] = {}

    def initialize_corpus(self, cleaned_dir: Path = CLEANED_DIR, force_recompute: bool = False):
        """
        Loads corpus, metadata, and embeddings.
        Utilizes caching for sub-second re-initialization.
        """
        if self.embedder is None:
            self.embedder = PolicyEmbedder(self.model_name)

        # Check if cache exists
        if not force_recompute and CACHE_EMBEDDINGS_FILE.exists() and CACHE_CHUNKS_FILE.exists():
            data = np.load(str(CACHE_EMBEDDINGS_FILE))
            self.chunk_embeddings = data["embeddings"]
            with open(CACHE_CHUNKS_FILE, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
            return

        # Otherwise compute from cleaned documents
        cleaned_files = sorted(list(cleaned_dir.glob("*.txt")))
        tokenized_docs = []
        doc_ids = []
        raw_texts = {}

        for cf in cleaned_files:
            text = cf.read_text(encoding="utf-8")
            raw_texts[cf.stem] = text
            tokens = tokenize_for_lda(text)
            if len(tokens) >= 50:
                tokenized_docs.append(tokens)
                doc_ids.append(cf.stem)

        # Fit 4-topic LDA model to assign dominant topics
        lda_trainer = WaterPolicyLDATrainer(tokenized_docs, doc_ids, max_iter=15)
        lda_trainer.evaluate_topic_range([4])
        doc_topics_df = lda_trainer.get_document_topics(4)

        for idx, row in doc_topics_df.iterrows():
            d_id = row["document_id"]
            t_id = int(row["dominant_topic"])
            t_prob = float(row["topic_probability"])
            self.doc_topics[d_id] = {
                "topic_id": t_id,
                "topic_label": LDA_TOPIC_LABELS.get(t_id, f"Topic {t_id}"),
                "topic_probability": round(t_prob, 4)
            }

        # Build passage chunks
        from src.document_loader import parse_metadata_heuristics
        all_chunks = []
        for d_id, text in raw_texts.items():
            meta = parse_metadata_heuristics(f"{d_id}.pdf", text)
            self.doc_metadata[d_id] = meta
            doc_chunks = split_text_into_chunks(
                text=text,
                doc_id=d_id,
                state=meta.get("state", "unknown"),
                year=meta.get("year", "unknown")
            )
            lda_info = self.doc_topics.get(d_id, {
                "topic_id": -1,
                "topic_label": "Unassigned",
                "topic_probability": 0.0
            })
            for c in doc_chunks:
                c["topic_id"] = lda_info["topic_id"]
                c["topic_label"] = lda_info["topic_label"]
                c["document"] = f"{d_id}.pdf"
                c["authority"] = meta.get("authority", "unknown")
                c["category"] = meta.get("category", "unknown")
            all_chunks.extend(doc_chunks)

        self.chunks = all_chunks
        self.chunk_embeddings = self.embedder.encode_chunks(all_chunks)

        # Cache embeddings to disk
        np.savez_compressed(str(CACHE_EMBEDDINGS_FILE), embeddings=self.chunk_embeddings)
        with open(CACHE_CHUNKS_FILE, "w", encoding="utf-8") as f:
            json.dump(all_chunks, f, ensure_ascii=False)

    def get_available_states(self) -> List[str]:
        """Returns sorted list of distinct states represented in the policy corpus."""
        if not self.chunks:
            self.initialize_corpus()
        states = {c["state"] for c in self.chunks if c.get("state") and c["state"] != "unknown"}
        return sorted(list(states))

    def is_action_allowed_by_severity(self, action_severity: ActionSeverity, user_severity: str) -> Tuple[bool, str]:
        """
        Determines whether an action is appropriate for the user's situation severity.
        Returns: (is_allowed, reason)
        """
        u_sev = user_severity.strip().lower()

        if u_sev == "none":
            return False, "Shortage severity is NONE. Rationing interventions are not triggered."

        if u_sev == "mild":
            if action_severity in [ActionSeverity.HIGH, ActionSeverity.CRITICAL]:
                return False, f"Action severity ({action_severity.value}) is disproportionate for a MILD shortage situation."
            return True, "Permitted under MILD shortage (LOW and MODERATE actions)."

        if u_sev == "moderate":
            if action_severity == ActionSeverity.CRITICAL:
                return False, "Action severity (CRITICAL) is reserved for SEVERE emergency shortage situations."
            return True, "Permitted under MODERATE shortage."

        if u_sev == "severe":
            return True, "Permitted under SEVERE shortage."

        return True, "Permitted."

    def calculate_composite_score(
        self,
        semantic_sim: float,
        chunk_state: str,
        user_state: str,
        action_severity: ActionSeverity,
        user_severity: str,
        passage_type: PassageType,
        passage_text: str = "",
        user_season: str = "SUMMER",
        user_demand: str = "MIXED",
        action_category: str = "OTHER"
    ) -> Dict[str, Any]:
        """
        Multi-criteria scoring system:
          final_score = semantic_similarity + state_bonus + severity_bonus + clarity_bonus + season_bonus + demand_bonus
        """
        user_st_clean = user_state.strip().lower()
        chunk_st_clean = chunk_state.strip().lower()

        # 1. State relevance bonus
        if chunk_st_clean == user_st_clean and user_st_clean != "unknown":
            state_bonus = 0.10
            state_rel = 1.0
            tier = EvidenceTier.PRIMARY
        elif chunk_st_clean == "unknown":
            state_bonus = 0.02
            state_rel = 0.6
            tier = EvidenceTier.SECONDARY
        else:
            state_bonus = 0.00
            state_rel = 0.4
            tier = EvidenceTier.SECONDARY

        # 2. Severity relevance bonus
        u_sev = user_severity.strip().lower()
        if (u_sev == "severe" and action_severity in [ActionSeverity.HIGH, ActionSeverity.CRITICAL]) or \
           (u_sev == "moderate" and action_severity == ActionSeverity.MODERATE) or \
           (u_sev == "mild" and action_severity == ActionSeverity.LOW):
            sev_bonus = 0.05
            sev_rel = 1.0
        else:
            sev_bonus = 0.02
            sev_rel = 0.7

        # 3. Action clarity bonus
        if passage_type == PassageType.ACTION:
            clarity_bonus = 0.05
        elif passage_type == PassageType.OBJECTIVE:
            clarity_bonus = 0.01
        else:
            clarity_bonus = 0.00

        # 4. Season relevance bonus (ONLY when passage explicitly contains seasonal evidence)
        season_bonus = 0.00
        text_lower = passage_text.lower()
        season_pats = SEASON_KEYWORDS.get(user_season.upper(), [])
        if any(re.search(pat, text_lower) for pat in season_pats):
            season_bonus = 0.03

        # 5. Demand relevance bonus (strictly rewards actions that directly address the user's demand context)
        demand_bonus = 0.00
        u_dem = user_demand.upper()
        if u_dem == "DRINKING_WATER":
            if action_category in ["DRINKING_WATER_PRIORITY", "EMERGENCY_ALLOCATION", "RESERVOIR_MANAGEMENT"]:
                demand_bonus = 0.08
            elif action_category in ["WATER_USE_REGULATION", "NON_ESSENTIAL_USE_RESTRICTION"]:
                demand_bonus = 0.03
            else:
                demand_bonus = 0.00
        elif u_dem == "AGRICULTURE":
            if action_category in ["IRRIGATION_RESTRICTION", "SUPPLY_ROTATION", "WATER_ALLOCATION"]:
                demand_bonus = 0.08
            elif action_category in ["WATER_CONSERVATION", "WATER_USE_REGULATION"]:
                demand_bonus = 0.03
            else:
                demand_bonus = 0.00
        elif u_dem == "INDUSTRIAL":
            if action_category in ["INDUSTRIAL_RESTRICTION", "WASTEWATER_REUSE"]:
                demand_bonus = 0.08
            elif action_category in ["WATER_ALLOCATION", "WATER_USE_REGULATION"]:
                demand_bonus = 0.03
            else:
                demand_bonus = 0.00
        elif u_dem == "MIXED":
            demand_bonus = 0.03

        final_score = round(semantic_sim + state_bonus + sev_bonus + clarity_bonus + season_bonus + demand_bonus, 4)

        return {
            "semantic_similarity": round(semantic_sim, 4),
            "state_relevance": state_rel,
            "state_bonus": state_bonus,
            "severity_relevance": sev_rel,
            "severity_bonus": sev_bonus,
            "clarity_bonus": clarity_bonus,
            "season_bonus": season_bonus,
            "demand_bonus": demand_bonus,
            "final_score": final_score,
            "evidence_tier": tier.value
        }

    def evaluate_evidence_quality(
        self,
        primary_count: int,
        secondary_count: int,
        mean_similarity: float
    ) -> EvidenceQuality:
        """Determines the evidence quality rating based on transparent rules."""
        if primary_count >= 2 and mean_similarity >= 0.68:
            return EvidenceQuality.STRONG
        if (primary_count >= 1 and mean_similarity >= 0.64) or (secondary_count >= 2 and mean_similarity >= 0.68):
            return EvidenceQuality.MODERATE
        if (primary_count + secondary_count) >= 1 and mean_similarity >= 0.58:
            return EvidenceQuality.WEAK
        return EvidenceQuality.INSUFFICIENT

    def recommend(self, situation: WaterSituation, top_k: int = 10) -> Dict[str, Any]:
        """
        Executes the context-aware, state-aware, severity-aware, and demand-diverse recommendation pipeline.
        """
        if not self.chunks or self.chunk_embeddings is None:
            self.initialize_corpus()

        # Handle Phase 13: Normal / No-Shortage Condition
        avail = situation.water_availability.strip().lower()
        sev = situation.shortage_severity.strip().lower()
        if (avail == "high" or "80" in situation.reservoir_level) and sev == "none":
            query = QueryBuilder.build_query(situation)
            return {
                "status": "NORMAL_CONDITIONS",
                "message": "Normal water conditions — no rationing recommendation triggered.",
                "input": situation.to_dict(),
                "generated_query": query,
                "retrieved_evidence": [],
                "filtered_out_actions": [],
                "immediate_recommendations": [],
                "short_term_recommendations": [],
                "long_term_measures": [
                    {
                        "action_category": "WATER_CONSERVATION",
                        "recommendation": "Maintain standard seasonal reservoir observation, canal maintenance, and regular water conservation monitoring.",
                        "timeframe": "LONG_TERM",
                        "severity": "LOW",
                        "evidence_tier": "PRIMARY",
                        "evidence_quality": "STRONG"
                    }
                ],
                "primary_evidence_count": 0,
                "secondary_evidence_count": 0,
                "disclaimer": "Routine operational baseline. No rationing or restriction measures apply."
            }

        # Step 1: Query generation
        query = QueryBuilder.build_query(situation)

        # Step 2: Semantic retrieval
        query_emb = self.embedder.encode_query(query)
        scores = compute_cosine_similarity(query_emb, self.chunk_embeddings)

        # Retrieve top 30 candidate passages to allow category diversity and state prioritization
        candidate_count = max(top_k * 3, 30)
        candidate_indices = np.argsort(scores)[::-1][:candidate_count]

        retrieved_candidates = []
        for rank, idx in enumerate(candidate_indices, 1):
            score = float(scores[idx])
            chunk = self.chunks[idx]
            passage = chunk["text"]

            # Classify action using sentence-level consistency verification
            classification = EnhancedActionClassifier.classify(passage)
            cat = classification["category"]
            p_type = classification["passage_type"]
            act_sev = classification["severity"]
            act_time = classification["timeframe"]
            act_sent = classification["action_sentence"]

            # Compute composite score
            score_meta = self.calculate_composite_score(
                semantic_sim=score,
                chunk_state=chunk["state"],
                user_state=situation.state,
                action_severity=act_sev,
                user_severity=situation.shortage_severity,
                passage_type=p_type,
                passage_text=passage,
                user_season=getattr(situation, "season", "SUMMER"),
                user_demand=getattr(situation, "primary_water_demand", "MIXED"),
                action_category=cat
            )

            retrieved_candidates.append({
                "initial_rank": rank,
                "document_id": chunk["document_id"],
                "document": chunk["document"],
                "state": chunk["state"],
                "year": chunk["year"],
                "topic_id": chunk["topic_id"],
                "topic_label": chunk["topic_label"],
                "passage_type": p_type.value,
                "action_category": cat,
                "action_severity": act_sev.value,
                "action_timeframe": act_time.value,
                "action_sentence": act_sent,
                "passage": passage,
                "scoring": score_meta,
                "final_score": score_meta["final_score"],
                "evidence_tier": score_meta["evidence_tier"]
            })

        # Re-sort candidates by final composite score
        retrieved_candidates.sort(key=lambda x: x["final_score"], reverse=True)

        # Step 3: Controlled Action Diversity & Severity Filtering
        allowed_groups: Dict[str, List[Dict[str, Any]]] = {}
        filtered_out_actions: List[Dict[str, Any]] = []

        for item in retrieved_candidates:
            cat = item["action_category"]
            p_type = item["passage_type"]

            # Skip pure procedural or background boilerplate from actionable recommendations
            if cat == "OTHER" or p_type in [PassageType.PROCEDURAL.value, PassageType.BACKGROUND.value, PassageType.STATISTICAL.value]:
                continue

            act_sev = ActionSeverity(item["action_severity"])
            is_allowed, reason = self.is_action_allowed_by_severity(act_sev, situation.shortage_severity)

            if not is_allowed:
                # Avoid duplicate filtered reason entries
                if not any(f["action_category"] == cat and f["document"] == item["document"] for f in filtered_out_actions):
                    filtered_out_actions.append({
                        "action_category": cat,
                        "action_severity": act_sev.value,
                        "action_timeframe": item["action_timeframe"],
                        "document": item["document"],
                        "similarity_score": item["scoring"]["semantic_similarity"],
                        "reason_filtered": reason,
                        "action_sentence": item["action_sentence"]
                    })
            else:
                if cat not in allowed_groups:
                    allowed_groups[cat] = []
                allowed_groups[cat].append(item)

        # Step 4: Synthesize Recommendations partitioned by Timeframe
        immediate_recs = []
        short_term_recs = []
        long_term_recs = []

        # For each distinct allowed action category, pick the strongest evidence
        for cat, items in allowed_groups.items():
            count = len(items)
            cat_meta = CATEGORY_METADATA.get(cat, CATEGORY_METADATA["OTHER"])
            default_desc = cat_meta["description"]

            # Sort items by final_score descending
            items.sort(key=lambda x: x["final_score"], reverse=True)
            best_item = items[0]

            timeframe = best_item["action_timeframe"]
            severity = best_item["action_severity"]

            primary_items = [it for it in items if it["evidence_tier"] == EvidenceTier.PRIMARY.value]
            secondary_items = [it for it in items if it["evidence_tier"] == EvidenceTier.SECONDARY.value]

            primary_count = len(primary_items)
            secondary_count = len(secondary_items)
            mean_sim = round(float(np.mean([it["scoring"]["semantic_similarity"] for it in items])), 4)
            weighted_score = round(float(best_item["final_score"]), 4)

            # Determine quality rating
            quality = self.evaluate_evidence_quality(primary_count, secondary_count, mean_sim)

            # Identify primary evidence tier
            dominant_tier = EvidenceTier.PRIMARY.value if primary_count > 0 else EvidenceTier.SECONDARY.value

            # Extract distinct faithful quotes from sources
            faithful_quotes = list(dict.fromkeys([it["action_sentence"] for it in items if len(it["action_sentence"]) > 10]))

            rec_obj = {
                "action_category": cat,
                "recommendation": default_desc,
                "timeframe": timeframe,
                "severity": severity,
                "evidence_count": count,
                "primary_evidence_count": primary_count,
                "secondary_evidence_count": secondary_count,
                "dominant_evidence_tier": dominant_tier,
                "evidence_quality": quality.value,
                "mean_similarity_score": mean_sim,
                "evidence_weighted_score": weighted_score,
                "supporting_documents": sorted(list(set(it["document"] for it in items))),
                "states_covered": sorted(list(set(it["state"] for it in items if it["state"] != "unknown"))),
                "supporting_evidence_passages": [
                    {
                        "document": it["document"],
                        "state": it["state"],
                        "year": it["year"],
                        "evidence_tier": it["evidence_tier"],
                        "semantic_similarity": it["scoring"]["semantic_similarity"],
                        "final_score": it["final_score"],
                        "action_text": it["action_sentence"]
                    } for it in items[:3]
                ],
                "faithful_source_excerpts": faithful_quotes[:2]
            }

            if timeframe == ActionTimeframe.IMMEDIATE.value:
                immediate_recs.append(rec_obj)
            elif timeframe == ActionTimeframe.SHORT_TERM.value:
                short_term_recs.append(rec_obj)
            else:
                long_term_recs.append(rec_obj)

        # Sort each timeframe list prioritizing direct demand alignment, then evidence score
        u_dem = getattr(situation, "primary_water_demand", "MIXED").upper()
        demand_priority_cats = {
            "DRINKING_WATER": ["DRINKING_WATER_PRIORITY", "EMERGENCY_ALLOCATION", "RESERVOIR_MANAGEMENT"],
            "AGRICULTURE": ["IRRIGATION_RESTRICTION", "SUPPLY_ROTATION", "WATER_ALLOCATION", "WATER_CONSERVATION"],
            "INDUSTRIAL": ["INDUSTRIAL_RESTRICTION", "WASTEWATER_REUSE"],
            "MIXED": []
        }.get(u_dem, [])

        immediate_recs.sort(
            key=lambda x: (x["action_category"] in demand_priority_cats, x["evidence_weighted_score"]),
            reverse=True
        )
        short_term_recs.sort(
            key=lambda x: (x["action_category"] in demand_priority_cats, x["evidence_weighted_score"]),
            reverse=True
        )
        long_term_recs.sort(
            key=lambda x: (x["action_category"] in demand_priority_cats, x["evidence_weighted_score"]),
            reverse=True
        )

        # Assemble top evidence passages for presentation (top_k highest scoring)
        top_evidence = retrieved_candidates[:top_k]

        total_primary = sum(1 for it in top_evidence if it["evidence_tier"] == EvidenceTier.PRIMARY.value)
        total_secondary = len(top_evidence) - total_primary

        output_data = {
            "status": "RECOMMENDATIONS_GENERATED",
            "input": situation.to_dict(),
            "generated_query": query,
            "total_passages_indexed": len(self.chunks),
            "primary_same_state_evidence_count": total_primary,
            "secondary_cross_state_evidence_count": total_secondary,
            "retrieved_evidence": top_evidence,
            "filtered_out_actions": filtered_out_actions,
            "immediate_recommendations": immediate_recs,
            "short_term_recommendations": short_term_recs,
            "long_term_measures": long_term_recs,
            "disclaimer": (
                "Prototype evidence-based recommendation engine. "
                "Similarity scores denote semantic relatedness in wording, not legal equivalence. "
                "Recommendations reflect recurring documented policy actions extracted from historical government water records."
            )
        }

        # Save to data/recommendations/
        clean_state = re.sub(r"\W+", "_", situation.state).strip("_")
        clean_sev = re.sub(r"\W+", "_", situation.shortage_severity).strip("_")
        out_filename = f"improved_recommendations_{clean_state}_{clean_sev}.json"
        out_path = RECOMMENDATIONS_DIR / out_filename

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        output_data["saved_json_path"] = str(out_path)
        return output_data
