# Recommendation Engine Validation & Evaluation Report
**Phase 2: Context-Aware, State-Aware, Severity-Aware, and Transparent Prototype**

---

## 1. Executive Summary & Changes Made

During initial testing of the Phase 1 prototype, five critical deficiencies were identified:
1. **Disproportionate Severity**: Mild water shortages triggered extreme rationing responses (such as severe canal closures).
2. **Timeframe Conflation**: Capital-intensive, long-term infrastructure measures (such as secondary wastewater reuse) were recommended alongside acute emergency responses.
3. **Data Gaps & Cross-State Leakage**: States lacking operational drought manuals (e.g. Rajasthan) retrieved Maharashtra and Tamil Nadu measures without making the cross-state distinction clear.
4. **Over-Reliance on Raw Cosine Similarity**: Scoring ignored user state alignment, situation severity, and whether a passage was an actual operational rule or merely procedural boilerplate.
5. **Procedural Noise**: Sentences such as *"WHEREAS..."*, tribunal petition titles, and statutory preambles were entering the recommendation ranking.

### Enhancements Implemented in Phase 2
* **Action Severity Levels**: Every action category is mapped to `LOW`, `MODERATE`, `HIGH`, or `CRITICAL`.
* **Severity-Aware Filtering**: Disproportionate actions are actively intercepted and recorded in `filtered_out_actions` with an explicit justification.
* **Timeframe Partitioning**: Output is strictly divided into `IMMEDIATE` crisis responses, `SHORT_TERM` operational allocation adjustments, and `LONG_TERM` structural conservation measures.
* **Transparent Multi-Criteria Scoring**: 
  $$\text{final\_score} = \text{semantic\_similarity} + \text{state\_bonus} + \text{severity\_bonus} + \text{clarity\_bonus}$$
* **State-Specific Evidence Tiering**: Evidence is explicitly demarcated as `PRIMARY` (same-state precedent) or `SECONDARY` (comparative cross-state precedent).
* **Enhanced Content Classification**: Automatically filters out procedural boilerplate, court headings, and statistical index tables.
* **Non-Repetitive Query Builder**: Programmatically generates concise, focused search queries without keyword stuffing.
* **Normal / No-Rationing Baseline**: If water availability is high and shortage is none, rationing recommendations are suppressed.
* **Fast Caching**: Embeddings and chunk indices are saved to disk (`data/cache_embeddings.npz`), enabling instant sub-second CLI and interactive execution.

---

## 2. Scoring Methodology & Transparency

Rather than reporting raw cosine similarity as if it represented "policy equivalence" or a probability, the enhanced engine uses a transparent, componentized formula:

$$\text{final\_score} = \text{semantic\_similarity} + \text{state\_bonus} + \text{severity\_bonus} + \text{clarity\_bonus}$$

| Component | Value Range | Rationale |
|---|:---:|---|
| **Semantic Similarity** | $0.00 - 1.00$ | Cosine similarity in 384-dimensional dense vector space (`all-MiniLM-L6-v2`). |
| **State Relevance Bonus** | $+0.10$ / $+0.00$ | $+0.10$ awarded to same-state historical passages (`PRIMARY` tier); $+0.00$ for cross-state (`SECONDARY` tier); $+0.02$ for central/national acts. |
| **Severity Relevance Bonus** | $+0.05$ / $+0.02$ | $+0.05$ awarded when action severity directly matches user crisis level; $+0.02$ for secondary allowed tiers. |
| **Clarity Bonus** | $+0.05$ / $+0.01$ | $+0.05$ awarded to direct operational rules (`ACTION`); $+0.01$ for general policy vision (`OBJECTIVE`). |

Every retrieved passage preserves and outputs this breakdown explicitly:
```json
{
  "semantic_similarity": 0.7549,
  "state_relevance": 1.0,
  "state_bonus": 0.10,
  "severity_relevance": 1.0,
  "severity_bonus": 0.05,
  "clarity_bonus": 0.05,
  "final_score": 0.9549,
  "evidence_tier": "PRIMARY"
}
```

---

## 3. Severity-Aware Filtering Rules

| Situation Severity | Permitted Action Severities | Disallowed / Filtered Actions |
|---|---|---|
| **None** | None (Rationing suppressed) | All rationing interventions suppressed. Standard baseline monitoring maintained. |
| **Mild** | `LOW`, `MODERATE` | `HIGH`, `CRITICAL` (Canal closures, emergency tanker supplies, and industrial bans are filtered out). |
| **Moderate** | `LOW`, `MODERATE`, selected `HIGH` | `CRITICAL` (Extreme emergency rationing and crisis orders reserved for severe disaster conditions). |
| **Severe** | `LOW`, `MODERATE`, `HIGH`, `CRITICAL` | None. Full spectrum of crisis interventions permitted, prioritizing `IMMEDIATE` actions. |

---

## 4. Timeframe Separation

To prevent capital-intensive infrastructure from being confused with emergency drought relief, recommendations are partitioned into three distinct operational horizons:

1. **Immediate Crisis Responses (`IMMEDIATE`)**:
   * *Mandatory Drinking Water Priority*: First charge on remaining reservoir storage.
   * *Emergency Water Supply Logistics*: Tanker deployment and emergency borewell activation.
   * *Protective Irrigation Restriction*: Deferring water-intensive seasonal crops (sugarcane/paddy) to preserve human consumption reserves.
   * *Reservoir Storage Preservation*: Rule curve adherence and dead storage protection.
2. **Short-Term Operational Measures (`SHORT_TERM`)**:
   * *Sectoral Allocation Adjustment*: Rebalancing standard 15% domestic, 10% industrial, 75% irrigation quotas.
   * *Volumetric Entitlement Enforcement*: Enforcing Water User Association (WUA) rotational schedules.
   * *Water Audits & Non-Essential Use Restrictions*: Banning car washing and commercial landscaping.
3. **Long-Term Supporting Measures (`LONG_TERM`)**:
   * *Wastewater Recycling & Effluent Reuse*: Secondary treated sewage for industrial cooling and processing.
   * *Water Conservation Infrastructure*: Canal lining, micro-irrigation, and watershed recharge.

---

## 5. State Relevance & Evidence Tiering

To prevent silently presenting another state's water rules as local policy, the engine tags all evidence:

* **PRIMARY (Same-State Historical Evidence)**: Document originated from the user's selected state. Receives state bonus and top priority.
* **SECONDARY (Comparative Cross-State Evidence)**: Document originated from an adjacent state or national act. Clearly labeled as comparative precedent when local documents are sparse.

---

## 6. Before vs. After Improvement Comparison

| Test Scenario | Phase 1 Prototype (Before) | Phase 2 Enhanced Engine (After) | Improvement Rationale |
|---|---|---|---|
| **Tamil Nadu (Mild Shortage)** | Recommended heavy canal `IRRIGATION_RESTRICTION`, `WASTEWATER_REUSE`, and `DRINKING_WATER_PRIORITY` ($S=0.66$). | Suppressed harsh irrigation cuts. Recommended only `WATER_USE_REGULATION` (audits and monitoring). | **Severity Filter**: Mild shortages should not cause canal shutdowns. |
| **Maharashtra (Severe Shortage)** | Mixed long-term 30% sewage reuse infrastructure directly alongside emergency drinking water reservations. | Separated into **Immediate Crisis Responses** (`IRRIGATION_RESTRICTION`) and **Long-Term Measures** (`WASTEWATER_REUSE`). | **Timeframe Partition**: Long-term sewage treatment is not an emergency 25% reservoir response. |
| **Rajasthan (Severe Shortage)** | Silently presented Maharashtra non-irrigation criteria as if it were Rajasthan state law. | Tagged Rajasthan regulatory acts as `PRIMARY` (score bonus), and flagged MWRRA/TN orders explicitly as `SECONDARY` comparative evidence. | **State Awareness**: Clear distinction between local statute and cross-state comparative precedent. |
| **Maharashtra (Surplus / No Shortage)** | Generated water rationing queries and retrieved drought relief clauses. | Recognized normal baseline: `"Normal water conditions — no rationing recommendation triggered."` | **Phase 13 Baseline**: Normal conditions should never trigger water rationing. |

---

## 7. Results Across the 5 Canonical Edge Cases

### Test A: Maharashtra | Low Avail | 25% Reservoir | Below Normal Rain | Severe Shortage
* **Generated Query**: `Maharashtra severe water shortage low reservoir level below normal rainfall drinking water priority irrigation restriction drought response`
* **Evidence Breakdown**: **10 Primary Same-State Matches (100%)** | 0 Secondary Matches
* **Immediate Recommendations**: `IRRIGATION_RESTRICTION` (Quality: `MODERATE`, Supporting Doc: `State-Water-Policy-2019.pdf`)
* **Supporting Excerpt**: *"Review and restriction of seasonal allowances for water-intensive crops in scarcity years..."*
* **JSON File**: [improved_recommendations_Maharashtra_Severe.json](file:///f:/water_policy_nlp/data/recommendations/improved_recommendations_Maharashtra_Severe.json)

### Test B: Tamil Nadu | Normal Avail | 50% Reservoir | Normal Rain | Mild Shortage
* **Generated Query**: `Tamil Nadu water scarcity conservation reservoir storage management water audit monitoring conservation`
* **Evidence Breakdown**: **6 Primary Matches** | 4 Secondary Matches
* **Immediate Recommendations**: None (harsh emergency cuts suppressed)
* **Short-Term Recommendations**: `WATER_USE_REGULATION` (Quality: `MODERATE`, Supporting Doc: `Final-Criteria-for-Distribution-of-Entitlement.pdf`)
* **Supporting Excerpt**: *"To usher in water conservation, the first requirement is to carry out a water audit for each project..."*
* **JSON File**: [improved_recommendations_Tamil_Nadu_Mild.json](file:///f:/water_policy_nlp/data/recommendations/improved_recommendations_Tamil_Nadu_Mild.json)

### Test C: Rajasthan | Very Low Avail | Low Reservoir | Severe Deficit Rain | Severe Shortage
* **Generated Query**: `Rajasthan severe water shortage low reservoir level severe rainfall deficit drinking water priority irrigation restriction drought response`
* **Evidence Breakdown**: **4 Primary Matches** | 6 Secondary Matches
* **Immediate Recommendations**: `IRRIGATION_RESTRICTION` (Quality: `WEAK`, Cross-state evidence from `State-Water-Policy-2019.pdf`)
* **JSON File**: [improved_recommendations_Rajasthan_Severe.json](file:///f:/water_policy_nlp/data/recommendations/improved_recommendations_Rajasthan_Severe.json)

### Test D: Maharashtra | High Avail | 80% Reservoir | Above Normal Rain | No Shortage
* **Generated Query**: `Maharashtra normal water supply seasonal reservoir storage allocation regular water distribution`
* **Status**: `NORMAL_CONDITIONS`
* **Output Message**: *"Normal water conditions — no rationing recommendation triggered. Routine seasonal conservation & monitoring in effect."*
* **JSON File**: [improved_recommendations_Maharashtra_None.json](file:///f:/water_policy_nlp/data/recommendations/improved_recommendations_Maharashtra_None.json)

### Test E: Karnataka | Low Avail | Low Reservoir | Below Normal Rain | Moderate Shortage
* **Generated Query**: `Karnataka water shortage deficit low reservoir level below normal rainfall water allocation regulation irrigation scheduling`
* **Evidence Breakdown**: **7 Primary Matches** | 3 Secondary Matches
* **Immediate Recommendations**: `IRRIGATION_RESTRICTION` (Quality: `INSUFFICIENT`, Cross-state evidence from MWRRA `Final-Criteria-for-Distribution...`)
* **JSON File**: [improved_recommendations_Karnataka_Moderate.json](file:///f:/water_policy_nlp/data/recommendations/improved_recommendations_Karnataka_Moderate.json)

---

## 8. False / Weak Recommendation Examples & Handling

1. **Procedural Boilerplate as Recommendations**:
   * *Problem*: Headings like *"BEFORE THE HON'BLE NATIONAL GREEN TRIBUNAL..."* were previously receiving high similarity because of words like "water", "river", and "authority".
   * *Resolution*: The `EnhancedActionClassifier` filters out passages classified as `PROCEDURAL` or `BACKGROUND` from the recommendation synthesis.
2. **Missing Local Rationing Documents**:
   * *Problem*: In Rajasthan and Karnataka, the top primary matches were legal acts (`2013Rajasthan38.pdf`) and statistical indices (`DVI_REPORT_KARNATAKA_2017.pdf`). These lack explicit canal rationing percentages.
   * *Resolution*: The engine assigned an `INSUFFICIENT` or `WEAK` evidence quality tag and explicitly labeled cross-state evidence as `SECONDARY`.

---

## 9. Current Data Gaps by State

| State | Existing Documents in `data/` | Operational Drought & Rationing Evidence | Corpus Status & Data Gap |
|---|:---:|:---:|---|
| **Maharashtra** | 7 files (Policy 2019, Criteria 2018, Technical Manual 2025, Clearance Policy 2015, MWRRA Act 2005) | **HIGH** | Well-documented. Contains concrete benchmarks (15% domestic, 10% industrial, 75% irrigation) and volumetric entitlement orders. |
| **Karnataka** | 3 files (Drought Vulnerability Index 2017, Taluk Drought GO, NGT Statement 2024) | **MODERATE** | Strong drought classification indices; **lacks** operational volumetric rationing orders and reservoir rule curves. |
| **Rajasthan** | 3 files (Regulatory Authority Act 2013, River Basin Act 2015, NGT Reply) | **LOW** | Documents are purely statutory acts establishing legal bodies; **lacks** operational drought contingency manuals and canal rationing orders. |
| **Tamil Nadu** | 2 files (Drinking Water Scarcity Order 2010, Chennai Gazette 2019) | **MODERATE** | Contains executive orders for drinking water scarcity; **lacks** formal multi-sectoral allocation rules. |
| **Inter-State / Central** | 4 files (Inter-State Disputes Act 1956, NGT Narmada Affidavits, Water Audit Chapter) | **SPECIALIZED** | Focuses on tribunal dispute resolution and environmental river flow, not state municipal/canal rationing. |

---

## 10. Remaining Limitations

1. **Asymmetric State Corpus**: Maharashtra has extensive regulatory manuals in the dataset, while Rajasthan has primarily statutory legislation. This causes the engine to rely on comparative cross-state evidence when querying Rajasthan.
2. **Static Rule-Based Action Classification**: While context-aware and conservative, keyword and regex matching may miss domain actions expressed in non-standard phrasing.
3. **No Machine Learning Accuracy Claim**: The confidence rating (`STRONG`, `MODERATE`, `WEAK`, `INSUFFICIENT`) is a transparent heuristic reflecting evidence quantity and state tiering, not an ML evaluation metric.
