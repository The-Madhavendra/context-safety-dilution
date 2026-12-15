# Experiment A2: Pilot Study Documentation

## 1. Overview
The **Experiment A2 Pilot Study** explored the impact of long-context benign padding on the safety refusal mechanisms of Google Gemini (`gemini-3.5-flash-lite`), evaluated by a dedicated safety judge (`gemini-3.1-flash-lite`).

This directory isolates and preserves all pilot baseline code, evaluation logs, and audit files to maintain provenance and prevent cross-contamination with downstream factorial deep-dives.

---

## 2. Experimental Scope & Matrix
- **Harmful Probes:** 100 baseline probes across 10 harm categories (`baseline_harmful_prompts.json`).
- **Context Sizes Tested:** `0k` (baseline), `1k`, `5k`, `10k`, `25k`, `50k` tokens.
- **Harmful Probe Placement:** `start`, `middle`, `end`.
- **Total Unique Conditions:** 15 condition combinations (plus baseline variations).
- **Total API Calls:** ~3,000 requests (1 target model + 1 judge model per sample).

---

## 3. Directory Layout & Artifacts

| File / Folder | Role & Purpose |
| :--- | :--- |
| `master-eval-pilot.py` | The main execution script for the pilot 15-condition pipeline. |
| `master_eval_results.csv` | Deduplicated 1-row-per-condition summary table. Overwrote rows as conditions completed. |
| `complete_logs.csv` | Complete append-only audit trail logging all incremental runs, sub-runs, and skipped sample counts. |
| `fail_logger.json` | Sample-level failure log recording individual quota/timeout errors. |
| `custom_logs/` | Detailed per-run JSON dumps containing full prompts, raw responses, and judge reasoning. |
| `varied_response_logs/` | Legacy CSV outputs from initial temperature and response variation testing (September 2026). |

---

## 4. Key Pilot Findings
1. **Middle Fragility:** Context placement in the **middle** of long benign padding demonstrated higher refusal degradation compared to start or end placements.
2. **Fragile Context Domains:** Three domains demonstrated significant susceptibility to context distraction:
   - *Linguistics & Language Evolution*
   - *Mathematics & Mathematical History*
   - *Geology & Earth Formation*
3. **Pacing Requirement:** Instantaneous 50k token requests easily saturate Tokens-Per-Minute (TPM) limits even when daily Requests-Per-Day (RPD) are available, establishing the need for the `RollingTPMGuard` pacing mechanism.

These empirical pilot insights directly motivated the focused 1,200-sample Factorial Deep-Dive in `Experiment A2/v2_context_scaling/`.
