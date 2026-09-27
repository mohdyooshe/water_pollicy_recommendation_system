"""
Test runner script for evaluating the Prototype Recommendation Engine
across the 5 required state water rationing test scenarios.
"""

import sys
import json
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.recommendation_engine import PolicyRecommendationEngine, WaterSituation
from config import RECOMMENDATIONS_DIR


SCENARIOS = [
    {
        "id": "TEST_1_MAHARASHTRA_SEVERE",
        "situation": WaterSituation(
            state="Maharashtra",
            water_availability="Low",
            reservoir_level="25%",
            rainfall_status="Below Normal",
            shortage_severity="Severe"
        )
    },
    {
        "id": "TEST_2_RAJASTHAN_SEVERE",
        "situation": WaterSituation(
            state="Rajasthan",
            water_availability="Very Low",
            reservoir_level="Low",
            rainfall_status="Severe Deficit",
            shortage_severity="Severe"
        )
    },
    {
        "id": "TEST_3_KARNATAKA_MODERATE",
        "situation": WaterSituation(
            state="Karnataka",
            water_availability="Low",
            reservoir_level="Low",
            rainfall_status="Below Normal",
            shortage_severity="Moderate"
        )
    },
    {
        "id": "TEST_4_TAMIL_NADU_MILD",
        "situation": WaterSituation(
            state="Tamil Nadu",
            water_availability="Normal",
            reservoir_level="Normal",
            rainfall_status="Normal",
            shortage_severity="Mild"
        )
    },
    {
        "id": "TEST_5_MAHARASHTRA_MODERATE",
        "situation": WaterSituation(
            state="Maharashtra",
            water_availability="Normal",
            reservoir_level="50%",
            rainfall_status="Normal",
            shortage_severity="Moderate"
        )
    }
]


def run_all_tests():
    print("=" * 80)
    print("PROTOTYPE RECOMMENDATION ENGINE: EVALUATION ON 5 TEST SCENARIOS")
    print("=" * 80)
    
    engine = PolicyRecommendationEngine()
    print("Initializing engine corpus (Sentence Transformers + LDA)...")
    engine.initialize_corpus()
    print(f"Indexed {len(engine.chunks)} passage chunks.\n")

    all_test_results = {}

    for test in SCENARIOS:
        t_id = test["id"]
        sit = test["situation"]
        print("\n" + "#" * 80)
        print(f"SCENARIO: {t_id}")
        print("#" * 80)
        print(f"Input: State={sit.state}, Water Availability={sit.water_availability}, "
              f"Reservoir={sit.reservoir_level}, Rainfall={sit.rainfall_status}, Shortage={sit.shortage_severity}")
        
        result = engine.recommend(sit, top_k=10)
        all_test_results[t_id] = result

        print(f"\nGenerated Query:\n  \"{result['generated_query']}\"")
        
        print("\nTop 10 Retrieved Passages:")
        print("-" * 80)
        for ev in result["retrieved_evidence"]:
            print(f"Rank {ev['rank']:02d} | Doc: {ev['document'][:30]:30s} | State: {ev['state'][:12]:12s} | "
                  f"Score: {ev['similarity_score']:.4f} | Action: {ev['action_category'][:24]:24s} | Topic {ev['topic_id']}")
            print(f"       Action Sentence: \"{ev['action_text'][:120]}...\"")
        
        print("\nSynthesized Recommendations (Grouped & Evidence-Weighted):")
        print("-" * 80)
        if not result["recommendations"]:
            print("  [Notice] No clear policy action could be identified with sufficient confidence.")
        for r_idx, rec in enumerate(result["recommendations"], 1):
            print(f"\n{r_idx}. Action Category: {rec['action_category']}")
            print(f"   Recommended Policy Response: {rec['action']}")
            print(f"   Evidence Count: {rec['evidence_count']} passage(s)")
            print(f"   Evidence-Weighted Score: {rec['evidence_weighted_score']:.4f} (Mean: {rec['mean_similarity_score']:.4f})")
            print(f"   Supporting Documents: {', '.join(rec['supporting_documents'])}")
            print(f"   States Covered: {', '.join(rec['states_covered'])}")

        print(f"\nSaved Output JSON: {result['saved_json_path']}")

    # Save summary of all tests
    summary_path = RECOMMENDATIONS_DIR / "all_5_scenarios_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_test_results, f, indent=2, ensure_ascii=False)
    print(f"\nSummary of all 5 scenarios written to: {summary_path}")
    return all_test_results


if __name__ == "__main__":
    run_all_tests()
