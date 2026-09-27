"""
Comprehensive Test Suite for Flask Water Policy Recommendation Backend.
Tests endpoints using Flask test_client:
  - GET /api/health
  - GET /api/states
  - POST /api/recommend: Maharashtra Severe (with season and demand)
  - POST /api/recommend: Maharashtra No Shortage (baseline)
  - POST /api/recommend: Tamil Nadu Mild
  - POST /api/recommend: Backward compatibility test (no season/demand in payload)
  - POST /api/recommend: Invalid Requests (Validation Errors for state, season, demand)
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app import app

client = app.test_client()


def test_health_endpoint():
    """Verify GET /api/health returns 200 and correct status payload."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert data["service"] == "water-policy-recommendation-api"
    print("\n[PASS] Flask GET /api/health verified successfully.")


def test_states_endpoint():
    """Verify GET /api/states dynamically returns corpus states."""
    response = client.get("/api/states")
    assert response.status_code == 200
    data = response.get_json()
    assert "states" in data
    assert isinstance(data["states"], list)
    assert len(data["states"]) > 0
    # Expected Indian states from indexed corpus
    expected_states = {"Karnataka", "Maharashtra", "Rajasthan", "Tamil Nadu"}
    assert expected_states.issubset(set(data["states"]))
    print(f"\n[PASS] Flask GET /api/states verified: {data['states']}")


def test_recommend_maharashtra_severe_drinking():
    """TEST 1: Maharashtra Severe Shortage with Summer and Drinking Water Demand."""
    payload = {
        "state": "Maharashtra",
        "season": "SUMMER",
        "water_availability": "Low",
        "reservoir_level": "25%",
        "rainfall_status": "Below Normal",
        "shortage_severity": "Severe",
        "primary_water_demand": "DRINKING_WATER"
    }
    response = client.post("/api/recommend", json=payload)
    assert response.status_code == 200
    data = response.get_json()

    assert data["success"] is True
    assert data["situation"]["state"] == "Maharashtra"
    assert data["situation"]["season"] == "SUMMER"
    assert data["situation"]["shortage_severity"] == "Severe"
    assert data["situation"]["primary_water_demand"] == "DRINKING_WATER"

    # Must contain recommendations and evidence
    assert len(data["recommendations"]) > 0
    assert len(data["evidence"]) > 0

    # Verify recommendation item structure
    rec = data["recommendations"][0]
    assert "action" in rec
    assert "policy_measure" in rec
    assert "severity" in rec
    assert "timeframe" in rec
    assert "evidence_quality" in rec
    assert "evidence_count" in rec
    assert "supporting_documents" in rec

    # Verify evidence item structure
    ev = data["evidence"][0]
    assert "document" in ev
    assert "state" in ev
    assert "score" in ev
    assert "evidence_type" in ev
    assert "action" in ev
    assert "severity" in ev
    assert "timeframe" in ev
    assert "clause" in ev
    assert ev["evidence_type"] in ["PRIMARY", "SECONDARY"]

    print(f"\n[PASS] Flask TEST 1: Maharashtra Severe Drinking: {len(data['recommendations'])} recs, {len(data['evidence'])} evidence passages.")


def test_recommend_maharashtra_backward_compatible():
    """Verify backward compatibility when season and demand are omitted."""
    payload = {
        "state": "Maharashtra",
        "water_availability": "Low",
        "reservoir_level": "25%",
        "rainfall_status": "Below Normal",
        "shortage_severity": "Severe"
    }
    response = client.post("/api/recommend", json=payload)
    assert response.status_code == 200
    data = response.get_json()
    assert data["situation"]["season"] == "SUMMER"
    assert data["situation"]["primary_water_demand"] == "MIXED"
    print("\n[PASS] Flask Backward compatibility verified: default season and demand applied.")


def test_recommend_maharashtra_no_shortage():
    """TEST 2: Baseline scenario with high water availability and no shortage."""
    payload = {
        "state": "Maharashtra",
        "season": "MONSOON",
        "water_availability": "High",
        "reservoir_level": "80%",
        "rainfall_status": "Above Normal",
        "shortage_severity": "None",
        "primary_water_demand": "MIXED"
    }
    response = client.post("/api/recommend", json=payload)
    assert response.status_code == 200
    data = response.get_json()

    assert data["status"] == "NORMAL_CONDITIONS"
    assert data["message"] is not None
    assert len(data["evidence"]) == 0
    print("\n[PASS] Flask TEST 2: Maharashtra No Shortage correctly returned NORMAL_CONDITIONS.")


def test_recommend_tamil_nadu_mild():
    """TEST 3: Tamil Nadu with Mild shortage — verify severity gating."""
    payload = {
        "state": "Tamil Nadu",
        "season": "SUMMER",
        "water_availability": "Normal",
        "reservoir_level": "50%",
        "rainfall_status": "Normal",
        "shortage_severity": "Mild",
        "primary_water_demand": "DRINKING_WATER"
    }
    response = client.post("/api/recommend", json=payload)
    assert response.status_code == 200
    data = response.get_json()

    # Under Mild severity, CRITICAL actions must not appear
    for rec in data["recommendations"]:
        assert rec["severity"] != "CRITICAL", f"Found critical action under mild severity: {rec['action']}"

    print(f"\n[PASS] Flask TEST 3: Tamil Nadu Mild: {len(data['recommendations'])} recs (severity-appropriate, no CRITICAL actions).")


def test_invalid_requests():
    """TEST 4: Validation errors should return HTTP 422."""
    # Empty state
    r1 = client.post("/api/recommend", json={
        "state": "",
        "water_availability": "Low",
        "reservoir_level": "25%",
        "rainfall_status": "Below Normal",
        "shortage_severity": "Severe"
    })
    assert r1.status_code == 422

    # Invalid water availability
    r2 = client.post("/api/recommend", json={
        "state": "Maharashtra",
        "water_availability": "Extreme",
        "reservoir_level": "25%",
        "rainfall_status": "Below Normal",
        "shortage_severity": "Severe"
    })
    assert r2.status_code == 422

    # Invalid season
    r3 = client.post("/api/recommend", json={
        "state": "Maharashtra",
        "season": "AUTUMN",
        "water_availability": "Low",
        "reservoir_level": "25%",
        "rainfall_status": "Below Normal",
        "shortage_severity": "Severe"
    })
    assert r3.status_code == 422

    # Invalid demand
    r4 = client.post("/api/recommend", json={
        "state": "Maharashtra",
        "season": "SUMMER",
        "water_availability": "Low",
        "reservoir_level": "25%",
        "rainfall_status": "Below Normal",
        "shortage_severity": "Severe",
        "primary_water_demand": "TOURISM"
    })
    assert r4.status_code == 422

    # Non-JSON payload
    r5 = client.post("/api/recommend", data="not json", content_type="text/plain")
    assert r5.status_code == 422

    print("\n[PASS] Flask TEST 4: Invalid requests correctly rejected with HTTP 422.")


if __name__ == "__main__":
    print("=" * 60)
    print("RUNNING FLASK BACKEND TEST SUITE")
    print("=" * 60)
    test_health_endpoint()
    test_states_endpoint()
    test_recommend_maharashtra_severe_drinking()
    test_recommend_maharashtra_backward_compatible()
    test_recommend_maharashtra_no_shortage()
    test_recommend_tamil_nadu_mild()
    test_invalid_requests()
    print("\n" + "=" * 60)
    print("ALL FLASK API TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)
