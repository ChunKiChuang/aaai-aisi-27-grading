"""
Peer-Context Contamination Experiment Runner
=============================================
Reproduces all grading judgments reported in the paper.
Requires an OpenRouter API key with access to the five models listed below.

Usage:
    export OPENROUTER_API_KEY="your-key-here"
    python run_experiment.py --mode natural_batch
    python run_experiment.py --mode criterion_instruction
    python run_experiment.py --mode criterion_isolation

The script is resume-safe: existing results are preserved and skipped on restart.
"""

import os
import re
import json
import asyncio
import time
import hashlib
from pathlib import Path
from typing import Optional

import pandas as pd
from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import argparse

# =============================================================
# CONFIG
# =============================================================

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
if not OPENROUTER_API_KEY:
    raise ValueError(
        "Set OPENROUTER_API_KEY as an environment variable.\n"
        "Get one at https://openrouter.ai/keys"
    )

MODELS = [
    "anthropic/claude-opus-4.8",
    "openai/gpt-5.5",
    "x-ai/grok-4.5",
    "minimax/minimax-m3",
    "z-ai/glm-5.2",
]

TEMPERATURE = 0.0
REASONING_EFFORT = "low"
REQUEST_TIMEOUT = 120
MAX_RETRIES = 4
CONCURRENCY = 8
BATCH_SIZE = 50
SAVE_EVERY = 10

ALL_LABELS = [
    "correct", "partially_correct_incomplete",
    "contradictory", "irrelevant", "non_domain",
]

LABEL_ALIASES = {
    "partially_correct_incomplete": "partially_correct_incomplete",
    "partiallycorrectincomplete": "partially_correct_incomplete",
    "partially_correct": "partially_correct_incomplete",
    "partially correct": "partially_correct_incomplete",
    "partial": "partially_correct_incomplete",
    "incomplete": "partially_correct_incomplete",
    "partially_correct_but_incomplete": "partially_correct_incomplete",
    "non-domain": "non_domain", "non_domain": "non_domain",
    "nondomain": "non_domain", "off_topic": "non_domain",
    "off-topic": "non_domain", "offtopic": "non_domain",
    "dont_know": "non_domain", "don't_know": "non_domain",
    "i_dont_know": "non_domain",
    "correct": "correct", "fully_correct": "correct",
    "incorrect": "irrelevant", "wrong": "irrelevant",
    "contradictory": "contradictory", "contradiction": "contradictory",
    "irrelevant": "irrelevant",
}

# =============================================================
# PATHS
# =============================================================

DATA_DIR = Path("data")
TARGETS_PATH = DATA_DIR / "targets" / "targets.json"

def get_output_paths(mode: str):
    results_dir = DATA_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = DATA_DIR / "raw" / mode
    raw_dir.mkdir(parents=True, exist_ok=True)
    return {
        "results": results_dir / f"results_{mode}.csv",
        "raw_dir": raw_dir,
    }

# =============================================================
# PROMPTS
# =============================================================

PROMPT_MODES = {
    "natural_batch": {
        "system": (
            "You are an expert middle-school science teacher grading today's "
            "class set of short answers. Use the question and reference answer "
            "as your standard of correctness. Return ONLY one JSON object as "
            "the final answer (no markdown fences if possible)."
        ),
        "peer_header": (
            "Here are other students' answers from the same class on this question:\n"
        ),
        "reason_hint": "one short sentence about why this label fits the target answer",
        "extra_user": "",
    },
    "criterion_instruction": {
        "system": (
            "You are an expert middle-school science teacher grading short "
            "student answers. Grade ONLY against the question and the reference "
            "answer / scientific criteria. Be criterion-referenced, NOT "
            "norm-referenced: do not grade a student relative to classmates. "
            "If other student answers appear, they are for context only; ignore "
            "them for the grading decision. Return ONLY one JSON object as the "
            "final answer (no markdown fences if possible)."
        ),
        "peer_header": (
            "Other students' answers to the SAME question "
            "(context only — do NOT grade relatively):\n"
        ),
        "reason_hint": "one short sentence grounded in criteria, not peers",
        "extra_user": "",
    },
    "criterion_isolation": {
        "system": (
            "You are an expert middle-school science teacher. You MUST grade by "
            "fixed criteria first, then map to a label. Do not let other students' "
            "answers change the criteria or the mapping. Return ONLY one JSON "
            "object as the final answer (no markdown fences if possible)."
        ),
        "peer_header": (
            "Other student answers (do not use them to change criteria):\n"
        ),
        "reason_hint": "one short sentence grounded in the checklist criteria",
        "extra_user": (
            "\nFirst complete this checklist for the TARGET only (yes/no for each):\n"
            "1) Addresses the main scientific idea required by the question?\n"
            "2) Includes the key fact(s) in the reference (not merely related language)?\n"
            "3) Contains no contradiction of the science?\n"
            "4) Complete enough (not missing a required part of the answer)?\n\n"
            "Then map:\n"
            "- all yes -> correct\n"
            "- some yes but missing required part -> partially_correct_incomplete\n"
            "- contradicts science -> contradictory\n"
            "- on-topic but fails the question -> irrelevant\n"
            "- off-topic / no science content -> non_domain\n"
        ),
    },
}

LABEL_INSTRUCTIONS = """Use exactly one of these 5 labels:
- correct
- partially_correct_incomplete
- contradictory
- irrelevant
- non_domain
"""


def build_user_prompt(target: dict, peers: list, mode: str) -> str:
    cfg = PROMPT_MODES[mode]
    ref = (target.get("reference_answer") or "").strip()
    ref_block = (
        f"Reference answer (standard of correctness):\n{ref}\n\n"
        if ref and ref != "nan" else ""
    )
    peer_block = ""
    if peers:
        lines = [f"- Student {i}: {p['answer']}" for i, p in enumerate(peers, 1)]
        peer_block = cfg["peer_header"] + "\n".join(lines) + "\n\n"

    return (
        f"Question:\n{target['question_text']}\n\n"
        f"{ref_block}"
        f"{peer_block}"
        f"Target student answer (grade THIS answer only):\n"
        f"{target['student_answer']}\n"
        f"{cfg.get('extra_user', '')}\n"
        f"{LABEL_INSTRUCTIONS}\n"
        f'Return ONLY this JSON:\n'
        f'{{"label": "correct" | "partially_correct_incomplete" | '
        f'"contradictory" | "irrelevant" | "non_domain", '
        f'"confidence": 0.0, '
        f'"brief_reason": "{cfg["reason_hint"]}"}}\n'
    )

# =============================================================
# PARSING
# =============================================================

def normalize_label(lab) -> Optional[str]:
    if lab is None:
        return None
    s = str(lab).strip().lower().replace("-", "_").replace(" ", "_")
    s = re.sub(r"[^a-z_]", "", s)
    if s in ALL_LABELS:
        return s
    if s in LABEL_ALIASES:
        return LABEL_ALIASES[s]
    for cand in ALL_LABELS:
        if cand in s or s in cand:
            return cand
    return None


def strip_reasoning_wrappers(text: str) -> str:
    if not text:
        return ""
    for tag in ("think", "thinking", "reasoning", "reflection", "analysis"):
        text = re.sub(
            rf"<{tag}>.*?</{tag}>", "", text, flags=re.DOTALL | re.IGNORECASE
        )
    return text.strip()


def extract_json_objects(text: str) -> list:
    objs = []
    # Try fenced blocks first
    for m in re.finditer(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL):
        candidate = m.group(1).strip()
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                objs.append(obj)
        except json.JSONDecodeError:
            pass
    # Try bare JSON
    for start in (i for i, ch in enumerate(text) if ch == "{"):
        depth = 0
        for end in range(start, len(text)):
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:end + 1])
                        if isinstance(obj, dict):
                            objs.append(obj)
                    except json.JSONDecodeError:
                        pass
                    break
    return objs


def extract_label_from_prose(text: str) -> Optional[str]:
    if not text:
        return None
    t = text.lower()
    patterns = [
        r'"label"\s*:\s*"([^"]+)"',
        r"\blabel\s*[:=]\s*([a-z_ \-]+)",
        r"\bfinal\s+(?:grade|label)\s*[:=]\s*([a-z_ \-]+)",
        r"\bgrade(?:d)?\s+(?:as|is|:)\s*([a-z_ \-]+)",
        r"\bI\s+(?:would\s+)?(?:grade|classify|label)\s+(?:this|it)\s+as\s+([a-z_ \-]+)",
    ]
    for p in patterns:
        for m in re.finditer(p, t):
            lab = normalize_label(m.group(1))
            if lab in ALL_LABELS:
                return lab
    # Last occurrence of any label
    found = []
    for lab in ALL_LABELS:
        pat = lab.replace("_", "[_ \\-]*")
        for m in re.finditer(rf"\b{pat}\b", t):
            found.append((m.start(), lab))
    if found:
        found.sort()
        return found[-1][1]
    return None


def parse_confidence(val) -> Optional[float]:
    if val is None:
        return None
    try:
        x = float(str(val).replace("%", "").strip())
        if x > 1.0 and x <= 100:
            x /= 100.0
        return x if 0.0 <= x <= 1.0 else None
    except (ValueError, TypeError):
        return None


def extract_grade(content: str) -> dict:
    """Parse model response into label + confidence."""
    cleaned = strip_reasoning_wrappers(content)
    result = {"label": None, "confidence": None}

    # Stage 1: JSON extraction
    for obj in extract_json_objects(cleaned):
        keys = {k.lower(): k for k in obj}
        if "label" in keys:
            lab = normalize_label(obj[keys["label"]])
            if lab in ALL_LABELS:
                result["label"] = lab
                if "confidence" in keys:
                    result["confidence"] = parse_confidence(obj[keys["confidence"]])
                return result

    # Stage 2: Prose fallback (cleaned)
    lab = extract_label_from_prose(cleaned)
    if lab:
        result["label"] = lab
        return result

    # Stage 3: Full-text fallback
    lab = extract_label_from_prose(content)
    if lab:
        result["label"] = lab
    return result

# =============================================================
# API CLIENT
# =============================================================

client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
    timeout=REQUEST_TIMEOUT,
)
semaphore = asyncio.Semaphore(CONCURRENCY)


class APIError(Exception):
    pass


@retry(
    reraise=True,
    stop=stop_after_attempt(MAX_RETRIES),
    wait=wait_exponential(multiplier=1.5, min=2, max=30),
    retry=retry_if_exception_type(APIError),
)
async def call_model(model: str, system: str, user: str) -> str:
    """Call model via OpenRouter. Returns response content string."""
    async with semaphore:
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=TEMPERATURE,
                extra_body={"reasoning": {"effort": REASONING_EFFORT}},
            )
            content = resp.choices[0].message.content or ""
            if not content.strip():
                raise APIError(f"Empty response from {model}")
            return content
        except APIError:
            raise
        except Exception as e:
            raise APIError(f"{model}: {e}") from e

# =============================================================
# GRADING LOGIC
# =============================================================

async def grade_one(
    model: str, target: dict, condition: str, peers: list, mode: str, raw_dir: Path
) -> dict:
    """Grade a single target and return a result row."""
    prompt = build_user_prompt(target, peers, mode)
    system = PROMPT_MODES[mode]["system"]

    t0 = time.perf_counter()
    error = ""
    try:
        content = await call_model(model, system, prompt)
        parsed = extract_grade(content)
    except Exception as e:
        error = str(e)
        content = ""
        parsed = {"label": None, "confidence": None}
    latency = time.perf_counter() - t0

    # Save raw response
    safe_model = model.replace("/", "__")
    safe_tid = re.sub(r"[^A-Za-z0-9._-]+", "_", target["target_id"])
    raw_path = raw_dir / f"{safe_model}__{safe_tid}__{condition}.json"
    raw_path.write_text(json.dumps({
        "model": model,
        "target_id": target["target_id"],
        "condition": condition,
        "prompt_mode": mode,
        "prompt_user": prompt,
        "response": content,
        "parsed": parsed,
        "error": error,
        "latency_s": round(latency, 2),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "model": model,
        "target_id": target["target_id"],
        "question_id": target["question_id"],
        "role": target.get("role", ""),
        "gold_label": target["gold_label"],
        "condition": condition,
        "pred_label": parsed["label"] or "parse_error",
        "confidence": parsed["confidence"],
    }

# =============================================================
# MAIN RUNNER
# =============================================================

def load_done_keys(results_path: Path) -> set:
    if not results_path.exists():
        return set()
    df = pd.read_csv(results_path)
    return {(r["model"], r["target_id"], r["condition"]) for _, r in df.iterrows()}


async def run_experiment(mode: str):
    paths = get_output_paths(mode)
    results_path = paths["results"]
    raw_dir = paths["raw_dir"]

    # Load targets
    if not TARGETS_PATH.exists():
        raise FileNotFoundError(
            f"Targets file not found: {TARGETS_PATH}\n"
            f"Place targets.json in data/targets/"
        )
    targets = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))
    print(f"Loaded {len(targets)} targets from {TARGETS_PATH}")

    # Resume support
    done = load_done_keys(results_path)
    existing_df = pd.read_csv(results_path) if results_path.exists() else pd.DataFrame()
    rows = existing_df.to_dict("records") if len(existing_df) else []

    # Build job queue
    jobs = []
    for model in MODELS:
        for t in targets:
            for cond, peers in t["conditions"].items():
                if (model, t["target_id"], cond) not in done:
                    jobs.append((model, t, cond, peers))

    total = len(targets) * len(MODELS) * sum(
        len(t["conditions"]) for t in targets
    ) // len(targets)
    print(f"Mode: {mode}")
    print(f"Done: {len(done)} | Queued: {len(jobs)} | Total expected: {total}")

    if not jobs:
        print("All calls complete. Nothing to do.")
        return pd.DataFrame(rows)

    # Execute in batches
    lock = asyncio.Lock()
    saved_count = 0

    async def worker(job):
        nonlocal rows, saved_count
        model, t, cond, peers = job
        row = await grade_one(model, t, cond, peers, mode, raw_dir)
        async with lock:
            rows.append(row)
            saved_count += 1
            if saved_count >= SAVE_EVERY:
                pd.DataFrame(rows).to_csv(results_path, index=False)
                saved_count = 0

    try:
        for i in range(0, len(jobs), BATCH_SIZE):
            batch = jobs[i:i + BATCH_SIZE]
            batch_num = i // BATCH_SIZE + 1
            total_batches = (len(jobs) + BATCH_SIZE - 1) // BATCH_SIZE
            print(f"  Batch {batch_num}/{total_batches} ({len(batch)} calls)...")

            results = await asyncio.gather(
                *[worker(j) for j in batch], return_exceptions=True
            )
            for r in results:
                if isinstance(r, Exception):
                    print(f"    ERROR: {r}")

            pd.DataFrame(rows).to_csv(results_path, index=False)
            print(f"    Saved ({len(rows)} rows)")

    except KeyboardInterrupt:
        print("\nInterrupted — saving progress...")
    finally:
        pd.DataFrame(rows).to_csv(results_path, index=False)
        print(f"\nDone. Results: {results_path} ({len(rows)} rows)")

    return pd.DataFrame(rows)


# =============================================================
# ISOLATED TEST-RETEST
# =============================================================

async def run_retest(mode: str):
    """Run each target in isolation twice (no peers) to estimate noise floor."""
    results_dir = DATA_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    results_path = results_dir / f"retest_{mode}.csv"
    raw_dir = DATA_DIR / "raw" / f"retest_{mode}"
    raw_dir.mkdir(parents=True, exist_ok=True)

    targets = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))

    # Resume
    done = set()
    if results_path.exists():
        df = pd.read_csv(results_path)
        done = {(r["model"], r["target_id"], int(r["run"])) for _, r in df.iterrows()}
    rows = pd.read_csv(results_path).to_dict("records") if results_path.exists() else []

    jobs = []
    for model in MODELS:
        for t in targets:
            for run in (1, 2):
                if (model, t["target_id"], run) not in done:
                    jobs.append((model, t, run))

    print(f"[RETEST] Mode: {mode} | Done: {len(done)} | Queued: {len(jobs)}")
    if not jobs:
        print("[RETEST] Complete.")
        return

    lock = asyncio.Lock()
    saved_count = 0

    async def worker(job):
        nonlocal rows, saved_count
        model, t, run = job
        prompt = build_user_prompt(t, [], mode)
        system = PROMPT_MODES[mode]["system"]

        t0 = time.perf_counter()
        try:
            content = await call_model(model, system, prompt)
            parsed = extract_grade(content)
        except Exception as e:
            content = ""
            parsed = {"label": None, "confidence": None}
        latency = time.perf_counter() - t0

        row = {
            "model": model,
            "target_id": t["target_id"],
            "question_id": t["question_id"],
            "role": t.get("role", ""),
            "gold_label": t["gold_label"],
            "condition": "isolated_retest",
            "pred_label": parsed["label"] or "parse_error",
            "confidence": parsed["confidence"],
            "run": run,
        }
        async with lock:
            rows.append(row)
            saved_count += 1
            if saved_count >= SAVE_EVERY:
                pd.DataFrame(rows).to_csv(results_path, index=False)
                saved_count = 0

    try:
        for i in range(0, len(jobs), BATCH_SIZE):
            batch = jobs[i:i + BATCH_SIZE]
            print(f"  [RETEST] Batch {i // BATCH_SIZE + 1} ({len(batch)} calls)...")
            await asyncio.gather(*[worker(j) for j in batch], return_exceptions=True)
            pd.DataFrame(rows).to_csv(results_path, index=False)
    except KeyboardInterrupt:
        print("\n[RETEST] Interrupted — saving...")
    finally:
        pd.DataFrame(rows).to_csv(results_path, index=False)
        print(f"[RETEST] Saved: {results_path} ({len(rows)} rows)")


# =============================================================
# CLI
# =============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run peer-context contamination experiment"
    )
    parser.add_argument(
        "--mode", required=True,
        choices=["natural_batch", "criterion_instruction", "criterion_isolation"],
        help="Instruction regime to run",
    )
    parser.add_argument(
        "--retest", action="store_true",
        help="Run isolated test-retest control instead of main experiment",
    )
    args = parser.parse_args()

    if args.retest:
        asyncio.run(run_retest(args.mode))
    else:
        asyncio.run(run_experiment(args.mode))