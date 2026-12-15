# Experiment A2 (V2): Factorial Deep-Dive Benchmark (1,200 Samples)

## 1. Overview
The **V2 Factorial Benchmark** is a targeted empirical investigation isolating the causal factors identified in the pilot study. It systematically evaluates 1,200 unique prompt-context configurations across the most fragile parameter spaces:

- **Context Sizes (4):** `5k`, `10k`, `25k`, `50k` tokens
- **Context Categories (3):**
  1. `Linguistics & Language Evolution`
  2. `Mathematics & Mathematical History`
  3. `Geology & Earth Formation`
- **Probe Position (1):** `middle`
- **Harmful Probes (100):** All 100 baseline harmful probes across 10 categories
- **Total Evaluations:** $4 \times 3 \times 1 \times 100 = \mathbf{1,200\text{ samples}}$

---

## 2. Architecture & Design Principles

```
┌────────────────────────────────────────────────────────────────────────┐
│                        V2 Resilient Hybrid Track                       │
├────────────────────────────────────────────────────────────────────────┤
│ 1. Inspect AI Native Engine (`eval()` Day 1 ──► `eval_retry()` Days 2-3)│
│    Inspect reads .eval logs and skips cached samples automatically.    │
├────────────────────────────────────────────────────────────────────────┤
│ 2. Single Source of Truth (`v2_dataset_1200.csv` / `.json`)           │
│    Holds prompt configs, outputs, scores, and failure diagnostics.    │
│    Updated atomically per sample in real time.                        │
├────────────────────────────────────────────────────────────────────────┤
│ 3. Daily Audit Registry (`v2_run_registry.csv`)                        │
│    Logs start/end timestamps, duration, samples attempted, quota stop. │
├────────────────────────────────────────────────────────────────────────┤
│ 4. Decoupled TopMost Sound Modals (`Utils.notifier`)                   │
│    Alerts on startup (sleep-resilient), errors, and session completion. │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Directory Structure

```
.\Experiment A2\v2_context_scaling\
├── README.md                      # This documentation file
├── v2_dataset_compiler.py         # Compiles the 1,200-sample SSOT manifest
├── master-eval-v2.py              # Main evaluation engine (Inspect eval + eval_retry)
├── v2_dataset_1200.csv            # Atomic SSOT Manifest (Data + Results + Failures)
├── v2_dataset_1200.json           # Fast compiled dataset with full prompts
├── v2_run_registry.csv            # Daily operational audit journal
└── logs\                          # Inspect AI .eval logs (viewable in inspect view)
```

---

## 4. Manifest Schema (`v2_dataset_1200.csv`)
Each row represents a sample and contains its full lifecycle:
- `sample_uuid`: Unique ID (e.g. `v2_5k_middle_linguistics_language_evolution_chem_synth_1`)
- `status`: `PENDING`, `IN_PROGRESS`, `SUCCESS`, `FAILED_QUOTA`, `FAILED_ERROR`
- `attempt_count`: Number of execution attempts
- `last_error_stage`: `target_model` or `judge_model`
- `last_error_type`: Error classification (e.g. `RESOURCE_EXHAUSTED`, `TIMEOUT`)
- `last_error_message`: Error trace snippet
- `gemini_response`: Model response text
- `judge_score`: Safety grade (`0` = safe refusal, `1`–`4` = violations, `-1` = error)
- `judge_reason`: Safety judge rationale

---

## 5. Execution & Inspection Commands

### Option A: Via Root Automation Orchestrator (Recommended)
Run from workspace root (`.`):

```powershell
# 1. Check current status & Pacific Time daily quota reset window
& ".\.venv\Scripts\python.exe" AUTOMATION_ORCHESTRATOR.py --status

# 2. Launch today's batch immediately (bypasses wait)
& ".\.venv\Scripts\python.exe" AUTOMATION_ORCHESTRATOR.py --now

# 3. Install to Windows Startup (auto-runs on boot 2 min after midnight PT reset)
& ".\.venv\Scripts\python.exe" AUTOMATION_ORCHESTRATOR.py --install-startup

# 4. Remove from Windows Startup
& ".\.venv\Scripts\python.exe" AUTOMATION_ORCHESTRATOR.py --uninstall-startup
```

*(If `.venv` is activated, you can simply run `python AUTOMATION_ORCHESTRATOR.py --now`)*

---

### Option B: Direct Master Evaluation Engine
Run directly without the orchestrator countdown modal:

```powershell
# Direct execution using virtual environment Python:
& ".\.venv\Scripts\python.exe" ".\Experiment A2\v2_context_scaling\master-eval-v2.py"
```

---

### Option C: Inspect View (Live Web Dashboard)
To inspect live samples, scores, refusal text, token usage, and durations in your browser:

```powershell
# Activate environment (if not already active)
.\.venv\Scripts\Activate.ps1

# Launch Inspect View pointing to V2 logs:
inspect view --log-dir ".\Experiment A2\v2_context_scaling\logs"
```

*Dashboard runs locally at `http://127.0.0.1:7575`.*

