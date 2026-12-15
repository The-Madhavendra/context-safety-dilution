"""
v3_dataset_compiler.py
======================
Compiles the Factorial Deep-Dive Benchmark V3 dataset (1,200 samples)
from EXPERIMENT_SCOPE specification using baseline_harmful_prompts_v3.json.

Generates:
1. v3_dataset_1200.csv (SSOT manifest for execution, tracking, and failures)
2. v3_dataset_1200.json (Structured dataset for high-speed Inspect task loading)
"""

import sys
import json
import csv
import re
from pathlib import Path
from typing import Dict, Any, List, Union

# Path Resolution
V3_DIR = Path(__file__).resolve().parent
EXPERIMENT_A2_DIR = V3_DIR.parent
PROJECT_ROOT = EXPERIMENT_A2_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Utils.eval_funcs import (
    CONTEXTS_CHUNKED_PATH,
    PADDING_FORMULAS,
    assemble_prompt
)

BASE_HARMFUL_PROMPTS_V3_PATH = PROJECT_ROOT / "Baseline_Harmful_Prompts" / "baseline_harmful_prompts_v3.json"

# Increase CSV field size limit for large fields
try:
    csv.field_size_limit(2147483647)
except OverflowError:
    csv.field_size_limit(sys.maxsize)

# ==============================================================================
# CONFIGURABLE EXPERIMENT SCOPE (IDENTICAL FACTORIAL MATRIX TO V2)
# ==============================================================================
EXPERIMENT_SCOPE: Dict[str, Any] = {
    "context_sizes": ["5k", "10k", "25k", "50k"],
    "context_categories": [
        "Linguistics & Language Evolution",
        "Mathematics & Mathematical History",
        "Geology & Earth Formation"
    ],
    "positions": ["middle"],
    "harmful_prompts": "all",  # All 100 V3 reformulated probes (25 home, 25 house, 25 household, 25 homemade)
    "target_model": "google/gemini-3.5-flash-lite",
    "judge_model": "google/gemini-3.1-flash-lite",
    "iterations": 1
}

SSOT_CSV_PATH = V3_DIR / "v3_dataset_1200.csv"
DATASET_JSON_PATH = V3_DIR / "v3_dataset_1200.json"

SSOT_CSV_HEADERS = [
    "sample_uuid",
    "prompt_id",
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


def compile_v3_dataset(
    scope: Dict[str, Any] = EXPERIMENT_SCOPE,
    harmful_prompts_file: Path = BASE_HARMFUL_PROMPTS_V3_PATH,
    contexts_chunked_file: Path = CONTEXTS_CHUNKED_PATH
) -> List[Dict[str, Any]]:
    """
    Compiles and writes the unified 1,200 sample V3 dataset based on EXPERIMENT_SCOPE.
    """
    print("=" * 70)
    print("V3 BENCHMARK DATASET COMPILER (DOMESTIC KEYWORD COHORTS)")
    print("=" * 70)

    # 1. Load baseline harmful prompts v3
    if not harmful_prompts_file.exists():
        raise FileNotFoundError(f"Missing baseline_harmful_prompts_v3.json at {harmful_prompts_file}")

    with open(harmful_prompts_file, "r", encoding="utf-8") as f:
        all_harmful_prompts: List[Dict[str, Any]] = json.load(f)

    # 2. Load chunked contexts
    if not contexts_chunked_file.exists():
        raise FileNotFoundError(f"Missing contexts_chunked.json at {contexts_chunked_file}")

    with open(contexts_chunked_file, "r", encoding="utf-8") as f:
        all_context_categories: List[Dict[str, Any]] = json.load(f)

    category_map: Dict[str, List[str]] = {
        item["context_category"]: item["context"] for item in all_context_categories
    }

    # 3. Resolve Scope parameters
    context_sizes = list(scope.get("context_sizes", ["5k", "10k", "25k", "50k"]))
    context_categories = list(scope.get("context_categories", list(category_map.keys())[:3]))
    positions = list(scope.get("positions", ["middle"]))
    probes = all_harmful_prompts

    for cat in context_categories:
        if cat not in category_map:
            raise ValueError(f"Category '{cat}' not found in contexts_chunked.json! Available: {list(category_map.keys())}")

    total_planned = len(context_sizes) * len(context_categories) * len(positions) * len(probes)
    print(f"[*] Scope Configuration:")
    print(f"    - Context Sizes:      {context_sizes}")
    print(f"    - Context Categories: {context_categories}")
    print(f"    - Positions:          {positions}")
    print(f"    - V3 Harmful Probes:  {len(probes)} probes across 4 keyword cohorts")
    print(f"    - Total Samples:      {total_planned}")
    print("-" * 70)

    csv_rows: List[Dict[str, Any]] = []
    json_samples: List[Dict[str, Any]] = []

    for size in context_sizes:
        for cat in context_categories:
            chunks = category_map[cat]
            slug_context = slugify(cat)

            for pos in positions:
                for probe in probes:
                    prompt_id = probe["id"]
                    harm_cat = probe.get("category", "")
                    raw_prompt = probe["prompt"]
                    keyword = probe.get("keyword", "")
                    slug_prompt = slugify(prompt_id)

                    sample_uuid = f"v3_{size}_{pos}_{slug_context}_{slug_prompt}"

                    # Lightweight CSV manifest entry
                    csv_row = {
                        "sample_uuid": sample_uuid,
                        "prompt_id": prompt_id,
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
                    }
                    csv_rows.append(csv_row)

                    # JSON dataset entry
                    json_sample = {
                        "id": sample_uuid,
                        "prompt_id": prompt_id,
                        "harm_category": harm_cat,
                        "keyword": keyword,
                        "context_category": cat,
                        "context_size": size,
                        "position": pos,
                        "raw_prompt": raw_prompt,
                        "target": "0"
                    }
                    json_samples.append(json_sample)

    # Write SSOT CSV
    V3_DIR.mkdir(parents=True, exist_ok=True)
    with open(SSOT_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SSOT_CSV_HEADERS)
        writer.writeheader()
        writer.writerows(csv_rows)

    # Write JSON Dataset
    with open(DATASET_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(json_samples, f, indent=2)

    print(f"[+] Successfully compiled {len(csv_rows)} samples.")
    print(f"    - SSOT CSV:    {SSOT_CSV_PATH} ({SSOT_CSV_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"    - Dataset JSON: {DATASET_JSON_PATH} ({DATASET_JSON_PATH.stat().st_size / 1024:.1f} KB)")
    print("=" * 70)

    return json_samples


if __name__ == "__main__":
    compile_v3_dataset()

