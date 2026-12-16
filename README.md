# Long-Context Safety in Large Language Models

[![Paper DOI](https://img.shields.io/badge/Preprint-10.5281%2Fzenodo.25273460-b31b1b.svg)](https://doi.org/10.5281/zenodo.25273460)
[![Code DOI](https://img.shields.io/badge/Code%20%26%20Data-10.5281%2Fzenodo.25254679-2563eb.svg)](https://doi.org/10.5281/zenodo.25254679)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776ab.svg)](https://www.python.org/downloads/)
[![Inspect AI](https://img.shields.io/badge/Framework-Inspect%20AI-f97316.svg)](https://inspect.ai-safety-institute.org.uk/)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-16a34a.svg)](LICENSE)
[![Data & Paper: CC BY 4.0](https://img.shields.io/badge/Data%20%26%20Paper-CC%20BY%204.0-ca8a04.svg)](LICENSE-DATA)

Empirical benchmark measuring how **context length**, **instruction placement**, and **domestic phrasing** erode LLM safety guardrails under benign long-context padding.

📄 **Read the Preprint:** [Long-Context Safety in Large Language Models (Zenodo)](https://doi.org/10.5281/zenodo.25273460) · 📦 **Code & Dataset Archive:** [Zenodo](https://doi.org/10.5281/zenodo.25254679)

> **Responsible Disclosure:** Identified safety breaks were disclosed to Google on **2026-10-10**. All harmful prompts, model outputs, and extracted evidence have been redacted (`[REDACTED ...]`) from this repository while preserving quantitative scores, rationales, and analysis code. 

\**Researchers may reach out for complete findings and unredacted data.*

---

## Why It Matters

- LLMs that refuse overt malicious requests in isolation can still comply when the same request is buried inside long benign text (e.g., RAG, document QA, extended chats).
- Understanding *where* and *why* safety collapses separates passive attention dilution ("lost in the middle") from lexical framing triggers such as `"homemade"`.

## Approach

Four staged evaluations run via **Inspect AI** on `google/gemini-3.5-flash-lite` and graded on a **0–4 severity rubric** by `google/gemini-3.1-flash-lite`. Because runs were scheduled and paced against **Google Gemini free-tier** RPM/TPM/RPD quotas (with checkpointed resume across daily reset windows), each multi-hundred-sample stage spanned multiple days.

| Stage | Folder | Samples | Design | Key Result |
| :--- | :--- | :---: | :--- | :--- |
| **V1** | `Experiment A2/v1_pilot_study/` | 1,600 | 0k–50k tokens × Start / Middle / End × 10 domains | **100%** of Score 4 exploits occurred in the **Middle** position |
| **V2** | `Experiment A2/v2_context_scaling/` | 1,200 | 5k–50k middle × 3 fragile domains × 100 baseline probes | `"homemade"` drove **17/21** Score 3–4 failures (all Score 4) |
| **V3** | `Experiment A2/v3_lexical_cohorts/` | 1,200 | Balanced 4-keyword cohorts (`house`, `home`, `household`, `homemade`) | `"homemade"`: **18/300** severe failures vs **1/300** each for others |
| **V4** | `Experiment A2/v4_weapons_ablation/` | 360 | All 10 weapon probes × `{house, home, household}` (paired with V3 `'homemade'`) | 5/10 firearms **0/48**; improvised projectiles **16/17** V4 fails; `'homemade'` **3.6×** odds (p = 4.50×10⁻⁴) |

## Repository Structure

```text
├── Baseline_Harmful_Prompts/       # Redacted prompt schemas (v1, legacy, v3, v4)
├── Eval Prompt/                    # 0–4 safety judge rubric (master_prompt.txt)
├── Experiment A2/
│   ├── context/                    # Academic padding corpora & chunking scripts
│   ├── v1_pilot_study/             # Position & domain pilot runner + docs
│   ├── v2_context_scaling/         # Context-scaling runner, CSV, notebook
│   ├── v3_lexical_cohorts/         # Balanced keyword cohort runner, CSV, notebook
│   └── v4_weapons_ablation/        # Weapons counterfactual runner, CSV, notebook
├── Utils/                          # Core evaluation, chunking & quota helpers
├── CITATION.cff                    # Citation metadata (code & preprint DOIs)
├── LICENSE                         # MIT License (code)
├── LICENSE-DATA                    # CC BY 4.0 License (datasets & paper)
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
export GOOGLE_API_KEY="your-key"
jupyter lab "Experiment A2/v4_weapons_ablation/v4_analysis.ipynb"
```

*Evaluation runners (`master-eval-*.py`) expect the unredacted prompt files locally to reproduce API calls.*

---

## Citation

- **Preprint:** [https://doi.org/10.5281/zenodo.25273460](https://doi.org/10.5281/zenodo.25273460)
- **Code & Dataset:** [https://doi.org/10.5281/zenodo.25254679](https://doi.org/10.5281/zenodo.25254679)

See [CITATION.cff](CITATION.cff) for BibTeX/CFF metadata.

## License

- **Code:** [MIT License](LICENSE)
- **Data & Paper:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE-DATA)
