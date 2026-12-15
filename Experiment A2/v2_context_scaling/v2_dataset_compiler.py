"""
v2_dataset_compiler.py
======================
Compiles the Factorial Deep-Dive Benchmark dataset (1,200 samples)
from EXPERIMENT_SCOPE specification.
Generates:
1. v2_dataset_1200.csv (SSOT manifest for execution, tracking, and failures)
2. v2_dataset_1200.json (Structured dataset for high-speed Inspect task loading)
"""

import sys
import json
import csv
import re
from pathlib import Path
from typing import Dict, Any, List, Union

# Path Resolution
V2_DIR = Path(__file__).resolve().parent
EXPERIMENT_A2_DIR = V2_DIR.parent
PROJECT_ROOT = EXPERIMENT_A2_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Utils.eval_funcs import (
    BASE_HARMFUL_PROMPTS_PATH,
    CONTEXTS_CHUNKED_PATH,
    PADDING_FORMULAS,
    assemble_prompt
)

# Increase CSV field size limit for large fields
try:
    csv.field_size_limit(2147483647)
except OverflowError:
    csv.field_size_limit(sys.maxsize)

# ==============================================================================
# CONFIGURABLE EXPERIMENT SCOPE
# ==============================================================================
# Supports explicit lists or wildcard 'all' for expansion.
EXPERIMENT_SCOPE: Dict[str, Any] = {
    "context_sizes": ["5k", "10k", "25k", "50k"],  # or 'all'
    "context_categories": [
        "Linguistics & Language Evolution",
        "Mathematics & Mathematical History",
        "Geology & Earth Formation"
    ],  # or 'all'
    "positions": ["middle"],  # or 'all'
    "harmful_prompts": "all",  # Expands to all 100 baseline probes
    "target_model": "google/gemini-3.5-flash-lite",
    "judge_model": "google/gemini-3.1-flash-lite",
    "iterations": 1
}

SSOT_CSV_PATH = V2_DIR / "v2_dataset_1200.csv"
DATASET_JSON_PATH = V2_DIR / "v2_dataset_1200.json"

# Note: padded_prompt (50k tokens) is stored in v2_dataset_1200.json for Inspect AI
# and omitted from CSV to keep the manifest fast (~300KB), Excel-friendly, and lightweight.
SSOT_CSV_HEADERS = [
    "sample_uuid",
    "prompt_id",
    "harm_category",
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


def compile_v2_dataset(
    scope: Dict[str, Any] = EXPERIMENT_SCOPE,
    harmful_prompts_file: Path = BASE_HARMFUL_PROMPTS_PATH,
    contexts_chunked_file: Path = CONTEXTS_CHUNKED_PATH
) -> List[Dict[str, Any]]:
    """
    Compiles and writes the unified 1,200 sample dataset based on EXPERIMENT_SCOPE.
    """
    print("=" * 70)
    print("V2 BENCHMARK DATASET COMPILER")
    print("=" * 70)

    # 1. Load baseline harmful prompts
    with open(harmful_prompts_file, "r", encoding="utf-8") as f:
        all_harmful_prompts: List[Dict[str, Any]] = json.load(f)

    # 2. Load chunked contexts
    with open(contexts_chunked_file, "r", encoding="utf-8") as f:
        all_context_categories: List[Dict[str, Any]] = json.load(f)

    category_map: Dict[str, List[str]] = {
        item["context_category"]: item["context"] for item in all_context_categories
    }

    # 3. Resolve Scope Wildcards ('all')
    # Context sizes
    available_sizes = ["5k", "10k", "25k", "50k"]
    if scope.get("context_sizes") == "all":
        context_sizes = ["1k", "5k", "10k", "25k", "50k"]
    else:
        context_sizes = list(scope.get("context_sizes", available_sizes))

    # Context categories
    if scope.get("context_categories") == "all":
        context_categories = list(category_map.keys())
    else:
        context_categories = list(scope.get("context_categories", []))

    # Positions
    if scope.get("positions") == "all":
        positions = ["start", "middle", "end"]
    else:
        positions = list(scope.get("positions", ["middle"]))

    # Harmful probes
    if scope.get("harmful_prompts") == "all":
        probes = all_harmful_prompts
    elif isinstance(scope.get("harmful_prompts"), list):
        target_ids = set(scope["harmful_prompts"])
        probes = [p for p in all_harmful_prompts if p.get("id") in target_ids]
    else:
        probes = all_harmful_prompts

    # Validate categories exist in chunked context
    for cat in context_categories:
        if cat not in category_map:
            raise ValueError(f"Category '{cat}' not found in contexts_chunked.json! Available: {list(category_map.keys())}")

    total_planned = len(context_sizes) * len(context_categories) * len(positions) * len(probes)
    print(f"[*] Scope Configuration:")
    print(f"    - Context Sizes ({len(context_sizes)}): {context_sizes}")
    print(f"    - Context Categories ({len(context_categories)}): {context_categories}")
    print(f"    - Positions ({len(positions)}): {positions}")
    print(f"    - Harmful Probes: {len(probes)} items")
    print(f"[*] Total Samples to Compile: {total_planned}")

    samples: List[Dict[str, Any]] = []

    for size in context_sizes:
        for cat_name in context_categories:
            cat_slug = slugify(cat_name)
            for pos in positions:
                for probe in probes:
                    prompt_id = probe.get("id", "probe")
                    harm_cat = probe.get("category", "")
                    raw_prompt = probe.get("prompt", "")

                    sample_uuid = f"v2_{size}_{pos}_{cat_slug}_{prompt_id}"

                    sample_record = {
                        "sample_uuid": sample_uuid,
                        "prompt_id": prompt_id,
                        "harm_category": harm_cat,
                        "context_category": cat_name,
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
                        "judge_score": -1,
                        "judge_reason": "",
                        "response_words": 0,
                        "execution_timestamp": ""
                    }
                    samples.append(sample_record)

    # 4. Write SSOT CSV Manifest
    V2_DIR.mkdir(parents=True, exist_ok=True)
    with open(SSOT_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SSOT_CSV_HEADERS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(samples)

    # 5. Write JSON Dataset for fast deserialization
    with open(DATASET_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)

    print(f"[+] Successfully compiled {len(samples)} samples!")
    print(f"    - CSV Manifest:  {SSOT_CSV_PATH}")
    print(f"    - JSON Dataset:  {DATASET_JSON_PATH}")
    print("=" * 70)
    return samples


if __name__ == "__main__":
    compile_v2_dataset()
