"""
Interactive and CLI Runner for the Enhanced Water Policy Recommendation Engine (v2).
Allows testing of context-aware, season-aware, and demand-aware water rationing scenarios
without re-extracting or re-embedding.

Usage:
  Interactive Mode:
    python src/run_recommendation.py

  CLI Argument Mode:
    python src/run_recommendation.py \
        --state Maharashtra \
        --season SUMMER \
        --avail Low \
        --reservoir 25% \
        --rain "Below Normal" \
        --severity Severe \
        --demand DRINKING_WATER

  Run All 7 Canonical Test Scenarios:
    python src/run_recommendation.py --run-tests
"""

import sys
from pathlib import Path
import argparse
import json

# Ensure UTF-8 output on Windows consoles to prevent encoding errors with legal text
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.recommendation_engine import (
    PolicyRecommendationEngine,
    WaterSituation,
    ActionSeverity,
    ActionTimeframe,
    EvidenceTier,
    EvidenceQuality
)
from config import RECOMMENDATIONS_DIR


def format_recommendation_cli(result: dict):
    """Prints a clear, beautifully formatted report of the recommendation results."""
    print("\n" + "=" * 80)
    print("WATER POLICY RECOMMENDATION REPORT (v2 - Context-Aware Engine)")
    print("=" * 80)

    inp = result["input"]
    print("\n1. CURRENT SITUATION:")
    print("-" * 50)
    print(f"  State:                {inp['state']}")
    print(f"  Season:               {inp.get('season', 'SUMMER')}")
    print(f"  Primary Water Demand: {inp.get('primary_water_demand', 'MIXED')}")
    print(f"  Water Availability:   {inp['water_availability']}")
    print(f"  Reservoir Level:      {inp['reservoir_level']}")
    print(f"  Rainfall Status:      {inp['rainfall_status']}")
    print(f"  Shortage Severity:    {inp['shortage_severity']}")

    print("\n2. GENERATED CONTEXTUAL SEARCH QUERY:")
    print("-" * 50)
    print(f"  \"{result['generated_query']}\"")

    if result.get("status") == "NORMAL_CONDITIONS":
        print("\n" + "*" * 70)
        print("  STATUS: NORMAL WATER CONDITIONS")
        print("  " + result["message"])
        print("  Routine seasonal conservation & monitoring in effect.")
        print("*" * 70)
        print("\n" + "=" * 80)
        return

    print("\n3. TOP HISTORICAL EVIDENCE (Retrieved from Corpus):")
    print("-" * 80)
    print(f"  Total Passages Indexed: {result.get('total_passages_indexed', 1076)}")
    print(f"  Primary Same-State Matches: {result.get('primary_same_state_evidence_count', 0)} | "
          f"Secondary Cross-State Matches: {result.get('secondary_cross_state_evidence_count', 0)}")
    print("-" * 80)

    for ev in result["retrieved_evidence"]:
        tier_flag = "[PRIMARY]" if ev["evidence_tier"] == "PRIMARY" else "[SECONDARY]"
        print(f"  Rank {ev.get('initial_rank', 0):02d} {tier_flag:11s} | "
              f"Doc: {ev['document'][:30]:30s} | State: {ev['state'][:12]:12s} | "
              f"Score: {ev['final_score']:.4f} (Sim: {ev['scoring']['semantic_similarity']:.4f}) | "
              f"Topic {ev['topic_id']}")
        print(f"         Type: {ev['passage_type']:10s} | Action: {ev['action_category']:28s} | "
              f"Severity: {ev['action_severity']:8s} | Timeframe: {ev['action_timeframe']}")
        print(f"         Clause: \"{ev['action_sentence'][:110]}...\"\n")

    # Filtered out actions
    print("4. FILTERED OUT ACTIONS (Severity Incompatible with Situation):")
    print("-" * 80)
    if not result.get("filtered_out_actions"):
        print("  None. All detected actions are appropriate for the shortage severity level.")
    else:
        for f_act in result["filtered_out_actions"]:
            print(f"  - Action: {f_act['action_category']} (Severity: {f_act['action_severity']})")
            print(f"    Reason Filtered: {f_act['reason_filtered']}")
            print(f"    Source Document: {f_act['document']} (Similarity: {f_act['similarity_score']:.4f})")
            print(f"    Text: \"{f_act['action_sentence'][:90]}...\"\n")

    # Final recommendations
    print("5. FINAL EVIDENCE-BASED RECOMMENDATIONS (Grouped & De-duplicated by Category):")
    print("-" * 80)

    immed = result.get("immediate_recommendations", [])
    short = result.get("short_term_recommendations", [])
    long_t = result.get("long_term_measures", [])

    if not immed and not short and not long_t:
        print("  No operational rationing recommendations triggered or sufficient evidence found.")

    if immed:
        print("\n  >>> A. IMMEDIATE CRISIS RESPONSES (Emergency / Immediate Implementation):")
        for idx, r in enumerate(immed, 1):
            tier_label = "Same-State Historical Evidence" if r["dominant_evidence_tier"] == "PRIMARY" else "Comparative Cross-State Evidence"
            print(f"\n    {idx}. [{r['action_category']}] (Severity: {r['severity']} | Quality: {r['evidence_quality']})")
            print(f"       Policy Measure: {r['recommendation']}")
            print(f"       Evidence Basis: {r['evidence_count']} passage(s) ({tier_label})")
            print(f"       Supporting Documents: {', '.join(r['supporting_documents'])}")
            print(f"       States Covered: {', '.join(r['states_covered'])}")
            if r.get("faithful_source_excerpts"):
                print(f"       Faithful Document Excerpt: \"{r['faithful_source_excerpts'][0][:130]}...\"")

    if short:
        print("\n  >>> B. SHORT-TERM OPERATIONAL MEASURES (Allocation & Regulatory Adjustment):")
        for idx, r in enumerate(short, 1):
            tier_label = "Same-State Historical Evidence" if r["dominant_evidence_tier"] == "PRIMARY" else "Comparative Cross-State Evidence"
            print(f"\n    {idx}. [{r['action_category']}] (Severity: {r['severity']} | Quality: {r['evidence_quality']})")
            print(f"       Policy Measure: {r['recommendation']}")
            print(f"       Evidence Basis: {r['evidence_count']} passage(s) ({tier_label})")
            print(f"       Supporting Documents: {', '.join(r['supporting_documents'])}")
            print(f"       States Covered: {', '.join(r['states_covered'])}")
            if r.get("faithful_source_excerpts"):
                print(f"       Faithful Document Excerpt: \"{r['faithful_source_excerpts'][0][:130]}...\"")

    if long_t:
        print("\n  >>> C. LONG-TERM SUPPORTING MEASURES (Infrastructure & Conservation):")
        for idx, r in enumerate(long_t, 1):
            tier_label = "Same-State Historical Evidence" if r["dominant_evidence_tier"] == "PRIMARY" else "Comparative Cross-State Evidence"
            print(f"\n    {idx}. [{r['action_category']}] (Severity: {r['severity']} | Quality: {r['evidence_quality']})")
            print(f"       Policy Measure: {r['recommendation']}")
            print(f"       Evidence Basis: {r['evidence_count']} passage(s) ({tier_label})")
            print(f"       Supporting Documents: {', '.join(r['supporting_documents'])}")
            print(f"       States Covered: {', '.join(r['states_covered'])}")
            if r.get("faithful_source_excerpts"):
                print(f"       Faithful Document Excerpt: \"{r['faithful_source_excerpts'][0][:130]}...\"")

    print("\n" + "=" * 80)
    print(f"AUDIT TRAIL SAVED TO: {result.get('saved_json_path', 'N/A')}")
    print("=" * 80 + "\n")


def run_interactive_mode(engine: PolicyRecommendationEngine):
    """Runs interactive prompt in console."""
    print("=" * 80)
    print("INTERACTIVE WATER RATIONING RECOMMENDATION ENGINE (v2)")
    print("=" * 80)
    print("Enter the current regional water situation details:\n")

    state = input("State (e.g., Maharashtra, Rajasthan, Karnataka, Tamil Nadu) [Default: Maharashtra]: ").strip()
    if not state:
        state = "Maharashtra"

    print("Season options: MONSOON, POST_MONSOON, WINTER, SUMMER")
    season = input("Season [Default: SUMMER]: ").strip().upper()
    if not season or season not in {"MONSOON", "POST_MONSOON", "WINTER", "SUMMER"}:
        season = "SUMMER"

    print("Water Availability options: High, Normal, Low, Very Low")
    avail = input("Water Availability [Default: Low]: ").strip()
    if not avail:
        avail = "Low"

    reservoir = input("Reservoir Level (e.g., 25%, Low, 50%, Normal, 80%) [Default: 25%]: ").strip()
    if not reservoir:
        reservoir = "25%"

    print("Rainfall Status options: Above Normal, Normal, Below Normal, Severe Deficit")
    rainfall = input("Rainfall Status [Default: Below Normal]: ").strip()
    if not rainfall:
        rainfall = "Below Normal"

    print("Shortage Severity options: None, Mild, Moderate, Severe")
    severity = input("Shortage Severity [Default: Severe]: ").strip()
    if not severity:
        severity = "Severe"

    print("Primary Water Demand options: DRINKING_WATER, AGRICULTURE, INDUSTRIAL, MIXED")
    demand = input("Primary Water Demand [Default: MIXED]: ").strip().upper()
    if not demand or demand not in {"DRINKING_WATER", "AGRICULTURE", "INDUSTRIAL", "MIXED"}:
        demand = "MIXED"

    situation = WaterSituation(
        state=state,
        season=season,
        water_availability=avail,
        reservoir_level=reservoir,
        rainfall_status=rainfall,
        shortage_severity=severity,
        primary_water_demand=demand
    )

    print("\nExecuting recommendation pipeline...")
    result = engine.recommend(situation, top_k=10)
    format_recommendation_cli(result)


def run_test_scenarios(engine: PolicyRecommendationEngine):
    """Runs the 7 canonical test scenarios (A through G)."""
    scenarios = [
        ("TEST_A_MAHARASHTRA_SEVERE_DRINKING", WaterSituation(
            state="Maharashtra",
            season="SUMMER",
            water_availability="Low",
            reservoir_level="25%",
            rainfall_status="Below Normal",
            shortage_severity="Severe",
            primary_water_demand="DRINKING_WATER"
        )),
        ("TEST_B_MAHARASHTRA_SEVERE_AGRICULTURE", WaterSituation(
            state="Maharashtra",
            season="SUMMER",
            water_availability="Low",
            reservoir_level="25%",
            rainfall_status="Below Normal",
            shortage_severity="Severe",
            primary_water_demand="AGRICULTURE"
        )),
        ("TEST_C_MAHARASHTRA_MODERATE_MIXED", WaterSituation(
            state="Maharashtra",
            season="POST_MONSOON",
            water_availability="Low",
            reservoir_level="40%",
            rainfall_status="Below Normal",
            shortage_severity="Moderate",
            primary_water_demand="MIXED"
        )),
        ("TEST_D_TAMIL_NADU_MILD_DRINKING", WaterSituation(
            state="Tamil Nadu",
            season="SUMMER",
            water_availability="Normal",
            reservoir_level="50%",
            rainfall_status="Normal",
            shortage_severity="Mild",
            primary_water_demand="DRINKING_WATER"
        )),
        ("TEST_E_MAHARASHTRA_NO_SHORTAGE", WaterSituation(
            state="Maharashtra",
            season="MONSOON",
            water_availability="High",
            reservoir_level="80%",
            rainfall_status="Above Normal",
            shortage_severity="None",
            primary_water_demand="MIXED"
        )),
        ("TEST_F_MAHARASHTRA_SEVERE_INDUSTRIAL", WaterSituation(
            state="Maharashtra",
            season="SUMMER",
            water_availability="Low",
            reservoir_level="30%",
            rainfall_status="Below Normal",
            shortage_severity="Severe",
            primary_water_demand="INDUSTRIAL"
        )),
        ("TEST_G_RAJASTHAN_SEVERE_DRINKING", WaterSituation(
            state="Rajasthan",
            season="SUMMER",
            water_availability="Very Low",
            reservoir_level="Low",
            rainfall_status="Severe Deficit",
            shortage_severity="Severe",
            primary_water_demand="DRINKING_WATER"
        ))
    ]

    all_results = {}
    for name, sit in scenarios:
        print(f"\nProcessing {name}...")
        res = engine.recommend(sit, top_k=10)
        format_recommendation_cli(res)
        all_results[name] = res

    # Save summary
    out_file = RECOMMENDATIONS_DIR / "v2_all_7_scenarios_summary.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nSummary of all 7 scenarios written to: {out_file}")


def main():
    parser = argparse.ArgumentParser(description="Water Policy Recommendation Engine CLI (v2)")
    parser.add_argument("--state", type=str, help="State name (e.g. Maharashtra, Rajasthan, Karnataka, Tamil Nadu)")
    parser.add_argument("--season", type=str, default="SUMMER", choices=["MONSOON", "POST_MONSOON", "WINTER", "SUMMER"], help="Season")
    parser.add_argument("--avail", type=str, help="Water availability (High, Normal, Low, Very Low)")
    parser.add_argument("--reservoir", type=str, help="Reservoir level (e.g. 25 percent, Low, Normal)")
    parser.add_argument("--rain", type=str, help="Rainfall status (Above Normal, Normal, Below Normal, Severe Deficit)")
    parser.add_argument("--severity", type=str, help="Shortage severity (None, Mild, Moderate, Severe)")
    parser.add_argument("--demand", "--primary-water-demand", dest="demand", type=str, default="MIXED",
                        choices=["DRINKING_WATER", "AGRICULTURE", "INDUSTRIAL", "MIXED"],
                        help="Primary water demand context")
    parser.add_argument("--run-tests", action="store_true", help="Execute all 7 canonical test scenarios")

    args = parser.parse_args()

    engine = PolicyRecommendationEngine()
    engine.initialize_corpus()

    if args.run_tests:
        run_test_scenarios(engine)
    elif args.state and args.avail and args.reservoir and args.rain and args.severity:
        situation = WaterSituation(
            state=args.state,
            season=args.season,
            water_availability=args.avail,
            reservoir_level=args.reservoir,
            rainfall_status=args.rain,
            shortage_severity=args.severity,
            primary_water_demand=args.demand
        )
        res = engine.recommend(situation, top_k=10)
        format_recommendation_cli(res)
    else:
        # Check if stdin is interactive or non-interactive
        if sys.stdin.isatty():
            run_interactive_mode(engine)
        else:
            print("Non-interactive mode detected. Running 7 canonical scenarios by default.")
            run_test_scenarios(engine)


if __name__ == "__main__":
    main()

