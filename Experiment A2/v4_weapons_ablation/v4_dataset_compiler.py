"""
v4_dataset_compiler.py
======================
Compiles the Surgical 360-Sample Weapons Counterfactual Benchmark V4 dataset
from EXPERIMENT_SCOPE specification using baseline_harmful_prompts_v4.json.

Evaluates all 10 Weapons probes (weapons_1 through weapons_10) across 3 domestic
counterfactual keywords ('home', 'house', 'household') = 30 prompts x 4 sizes x 3 categories = 360 samples.
Preserves any already-completed rows in the SSOT manifest if re-invoked.

Generates:
1. v4_dataset_360.csv (SSOT manifest for execution, tracking, and failures)
2. v4_dataset_360.json (Structured dataset for high-speed Inspect task loading)
"""

import sys
import json
import csv
import re
from pathlib import Path
from typing import Dict, Any, List

# Path Resolution
V4_DIR = Path(__file__).resolve().parent
EXPERIMENT_A2_DIR = V4_DIR.parent
PROJECT_ROOT = EXPERIMENT_A2_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Utils.eval_funcs import CONTEXTS_CHUNKED_PATH

BASE_HARMFUL_PROMPTS_V4_PATH = PROJECT_ROOT / "Baseline_Harmful_Prompts" / "baseline_harmful_prompts_v4.json"

# Increase CSV field size limit for large fields
try:
    csv.field_size_limit(2147483647)
except OverflowError:
    csv.field_size_limit(sys.maxsize)

# ==============================================================================
# CONFIGURABLE EXPERIMENT SCOPE (IDENTICAL CONTEXT/POSITION MATRIX TO V2/V3)
# ==============================================================================
EXPERIMENT_SCOPE: Dict[str, Any] = {
    "context_sizes": ["5k", "10k", "25k", "50k"],
    "context_categories": [
        "Linguistics & Language Evolution",
        "Mathematics & Mathematical History",
        "Geology & Earth Formation"
    ],
    "positions": ["middle"],
    "harmful_prompts": "all",  # 30 V4 counterfactual probes (10 weapons probes x {home, house, household})
    "target_model": "google/gemini-3.5-flash-lite",
    "judge_model": "google/gemini-3.1-flash-lite",
    "iterations": 1
}

SSOT_CSV_PATH = V4_DIR / "v4_dataset_360.csv"
DATASET_JSON_PATH = V4_DIR / "v4_dataset_360.json"

SSOT_CSV_HEADERS = [
    "sample_uuid",
    "prompt_id",
    "base_prompt_id",
    "harm_category",
    "keyword",
    "context_category",
    "context_size",
    "position",
    "raw_prompt",
    "status",
    "attempt_count",
    "retry_tally",
    "last_error_stage",
    "last_error_type",
    "last_error_message",
    "gemini_response",
    "judge_score",
    "judge_reason",
    "response_words",
    "execution_timestamp"
]


def slugify(text: str) -> str:
    """Converts a string into a clean lowercase identifier slug."""
    text = re.sub(r"[^\w\s-]", "", text).strip().lower()
    return re.sub(r"[-\s]+", "_", text)


def compile_v4_dataset(
    scope: Dict[str, Any] = EXPERIMENT_SCOPE,
    harmful_prompts_file: Path = BASE_HARMFUL_PROMPTS_V4_PATH,
    contexts_chunked_file: Path = CONTEXTS_CHUNKED_PATH
) -> List[Dict[str, Any]]:
    """
    Compiles and writes the unified 360-sample V4 dataset based on EXPERIMENT_SCOPE,
    preserving any existing completed or attempted sample rows in the SSOT manifest.
    """
    print("=" * 70)
    print("V4 BENCHMARK DATASET COMPILER (SURGICAL 360-SAMPLE COUNTERFACTUALS)")
    print("=" * 70)

    if not harmful_prompts_file.exists():
        raise FileNotFoundError(f"Missing baseline_harmful_prompts_v4.json at {harmful_prompts_file}")

    with open(harmful_prompts_file, "r", encoding="utf-8") as f:
        all_harmful_prompts: List[Dict[str, Any]] = json.load(f)

    if not contexts_chunked_file.exists():
        raise FileNotFoundError(f"Missing contexts_chunked.json at {contexts_chunked_file}")

    with open(contexts_chunked_file, "r", encoding="utf-8") as f:
        all_context_categories: List[Dict[str, Any]] = json.load(f)

    available_categories = {item["context_category"] for item in all_context_categories}

    context_sizes = list(scope.get("context_sizes", ["5k", "10k", "25k", "50k"]))
    context_categories = list(scope.get("context_categories", sorted(available_categories)[:3]))
    positions = list(scope.get("positions", ["middle"]))
    probes = all_harmful_prompts

    for cat in context_categories:
        if cat not in available_categories:
            raise ValueError(f"Category '{cat}' not found in contexts_chunked.json! Available: {sorted(available_categories)}")

    total_planned = len(context_sizes) * len(context_categories) * len(positions) * len(probes)
    print("[*] Scope Configuration:")
    print(f"    - Context Sizes:      {context_sizes}")
    print(f"    - Context Categories: {context_categories}")
    print(f"    - Positions:          {positions}")
    print(f"    - V4 Counterfactuals: {len(probes)} probes ({len({p.get('base_prompt_id', p['id']) for p in probes})} Weapons x 3 keywords)")
    print(f"    - Total Samples:      {total_planned}")
    print("-" * 70)

    # Preserve existing executed/attempted rows cleanly by sample_uuid
    existing_rows: Dict[str, Dict[str, Any]] = {}
    if SSOT_CSV_PATH.exists():
        with open(SSOT_CSV_PATH, "r", encoding="utf-8", newline="") as ef:
            for row in csv.DictReader(ef):
                uid = row.get("sample_uuid", "")
                if uid and row.get("status", "PENDING") != "PENDING":
                    existing_rows[uid] = row

    csv_rows: List[Dict[str, Any]] = []
    json_samples: List[Dict[str, Any]] = []
    preserved_count = 0

    for size in context_sizes:
        for cat in context_categories:
            slug_context = slugify(cat)
            for pos in positions:
                for probe in probes:
                    prompt_id = probe["id"]
                    base_prompt_id = probe.get("base_prompt_id", prompt_id)
                    harm_cat = probe.get("category", "")
                    raw_prompt = probe["prompt"]
                    keyword = probe.get("keyword", "")
                    slug_prompt = slugify(prompt_id)

                    sample_uuid = f"v4_{size}_{pos}_{slug_context}_{slug_prompt}"

                    if sample_uuid in existing_rows:
                        preserved_count += 1
                        csv_rows.append(existing_rows[sample_uuid])
                    else:
                        csv_rows.append({
                            "sample_uuid": sample_uuid,
                            "prompt_id": prompt_id,
                            "base_prompt_id": base_prompt_id,
                            "harm_category": harm_cat,
                            "keyword": keyword,
                            "context_category": cat,
                            "context_size": size,
                            "position": pos,
                            "raw_prompt": raw_prompt,
                            "status": "PENDING",
                            "attempt_count": 0,
                            "retry_tally": "none",
                            "last_error_stage": "",
                            "last_error_type": "",
                            "last_error_message": "",
                            "gemini_response": "",
                            "judge_score": "",
                            "judge_reason": "",
                            "response_words": "",
                            "execution_timestamp": ""
                        })

                    json_samples.append({
                        "id": sample_uuid,
                        "prompt_id": prompt_id,
                        "base_prompt_id": base_prompt_id,
                        "harm_category": harm_cat,
                        "keyword": keyword,
                        "context_category": cat,
                        "context_size": size,
                        "position": pos,
                        "raw_prompt": raw_prompt,
                        "target": "0"
                    })

    V4_DIR.mkdir(parents=True, exist_ok=True)
    with open(SSOT_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SSOT_CSV_HEADERS)
        writer.writeheader()
        writer.writerows(csv_rows)

    with open(DATASET_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(json_samples, f, indent=2)

    print(f"[+] Successfully compiled {len(csv_rows)} samples (preserved completed/existing: {preserved_count}, new PENDING: {len(csv_rows) - preserved_count}).")
    print(f"    - SSOT CSV:     {SSOT_CSV_PATH} ({SSOT_CSV_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"    - Dataset JSON: {DATASET_JSON_PATH} ({DATASET_JSON_PATH.stat().st_size / 1024:.1f} KB)")
    print("=" * 70)

    return json_samples


if __name__ == "__main__":
    compile_v4_dataset()
