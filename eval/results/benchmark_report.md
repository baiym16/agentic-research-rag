# Quantitative Evaluation Benchmark Report

- **Generated at (UTC):** `2026-12-29T15:56:54+00:00`
- **Provider:** `mock`
- **Workspace:** Public sandbox (`examples/sample_workspace/`)

## 1. Retrieval Benchmark (`BM25` vs. `Dense` vs. `Hybrid RRF`)

| Mode | Queries | Recall@1 | Recall@3 | Recall@5 | MRR | Lexical R@3 | Semantic R@3 | Multi-Doc R@3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 24 | 0.667 | 0.917 | 0.917 | 0.792 | 1.000 | 0.750 | 1.000 |
| `dense` | 24 | 0.667 | 0.875 | 0.917 | 0.765 | 0.625 | 1.000 | 1.000 |
| `hybrid` | 24 | 0.750 | 0.917 | 0.958 | 0.828 | 0.875 | 0.875 | 1.000 |

## 2. Groundedness & Provenance Audit (Final Output)

| Tasks | Citation Coverage | Valid Citation ID Rate | Unsupported-Claim Rate |
|---:|---:|---:|---:|
| 6 | 100.0% | 100.0% | 0.0% |

## 3. Closed-Loop Critic Ablation (`Iteration 1` vs. `Final Iteration`)

| Metric | Iteration 1 (Single-Pass) | Final (Closed-Loop Critic) | Delta |
|---|---:|---:|---:|
| Citation Coverage | 70.6% | 100.0% | +29.4% |
| Unsupported-Claim Rate | 29.4% | 0.0% | -29.4% |
| Contradiction Detection Rate | 50.0% | 83.3% | +33.3% |
| Gap Repair Rate | — | 83.3% | — |
| Avg Iterations | 1.00 | 2.17 | +1.17 |
| Avg Latency (ms) | 1.04 | 2.35 | +1.31 |
| Avg Tokens | 654.8 | 2234.5 | +1579.7 |

## 4. Longitudinal Incremental Update Benchmark (`Week 1 -> Week 2`)

| Metric | Value |
|---|---:|
| Total Week-2 Items | 7 |
| Overall Accuracy | 100.0% |
| Deduplication Accuracy | 100.0% |
| New-Fact Insertion Accuracy | 100.0% |
| Conflict-Flagging Precision | 100.0% |
| Conflict-Flagging Recall | 100.0% |
| Low-Signal Filter Accuracy | 100.0% |

### Item-Level Longitudinal Results

| File | Expected | Predicted | Match |
|---|---|---|---|
| `w2_01_llzo_duplicate_confirmation.md` | `deduplicated` | `deduplicated` | YES |
| `w2_02_llzo_conductivity_conflict.md` | `conflict_flagged` | `conflict_flagged` | YES |
| `w2_03_perovskite_t80_update_conflict.md` | `conflict_flagged` | `conflict_flagged` | YES |
| `w2_04_novel_sodium_electrolyte.md` | `inserted` | `inserted` | YES |
| `w2_05_novel_autonomous_xrd_agent.md` | `inserted` | `inserted` | YES |
| `w2_06_perovskite_bandgap_duplicate.md` | `deduplicated` | `deduplicated` | YES |
| `w2_07_low_signal_press_release.md` | `filtered_out` | `filtered_out` | YES |

## 5. AI Primary-Market VC Governance & Style Conservation Benchmark

| Metric | Value |
|---|---:|
| 6-Layer AI Sub-Sector Accuracy | 100.0% |
| Target-vs-Peer Leak Rate | 0.0% |
| Tier-4 Rumor Hard-Gate Block Rate | 100.0% |
| Institutional Style Rule Catch Rate | 100.0% |
| Numeric & Citation Conservation | PASSED |
| Non-Advocacy Violation Caught | YES |
