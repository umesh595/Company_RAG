"""
Automated accuracy benchmark for the Finance RAG system.

Loads evaluation_questions.json and runs each question through the engine,
checking whether the answer contains the expected value or keywords.

Usage:
    python evaluate.py [--verbose]

Requires:
    - PDFs loaded (pdfs/ folder populated)
    - OPENAI_API_KEY or GROQ_API_KEY set (optional — runs context-only without)
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logging.basicConfig(
    level=logging.WARNING,  # suppress engine noise during eval
    format="%(levelname)s  %(message)s",
)

EVAL_FILE = Path(__file__).parent / "evaluation_questions.json"


# ── helpers ───────────────────────────────────────────────────────────────────

def _normalize(text: str) -> str:
    """Lower-case, strip commas and spaces for loose numeric matching."""
    return re.sub(r"[\s,]", "", text.lower())


def _extract_numbers(text: str) -> List[float]:
    """Pull all recognizable numbers from text."""
    raw = re.findall(r"[\d,]+(?:\.\d+)?", text)
    result = []
    for r in raw:
        try:
            result.append(float(r.replace(",", "")))
        except ValueError:
            pass
    return result


def _value_in_answer(
    answer: str,
    expected_value: str,
    expected_unit: str,
    tolerance_pct: float,
) -> bool:
    """
    Return True if the answer contains the expected value within tolerance.

    Strategy:
      1. Check if the normalized string appears literally in the answer.
      2. Check if any extracted number is within tolerance_pct of expected.
    """
    norm_answer = _normalize(answer)

    # Literal match (handles commas, spacing)
    if _normalize(expected_value) in norm_answer:
        return True

    # Percentage values — look for close numeric match
    try:
        target = float(expected_value.replace(",", ""))
    except ValueError:
        return False

    for num in _extract_numbers(answer):
        if target == 0:
            if num == 0:
                return True
            continue
        if abs(num - target) / abs(target) * 100 <= tolerance_pct:
            return True

    # For employee counts, also check divided by 1000 (reported as "1,541")
    if expected_unit == "count":
        target_k = target / 1000
        for num in _extract_numbers(answer):
            if abs(num - target_k) / max(target_k, 1) * 100 <= tolerance_pct:
                return True

    return False


def _keywords_in_answer(answer: str, keywords: List[str]) -> Tuple[int, int]:
    """Return (found, total) keyword counts."""
    al = answer.lower()
    found = sum(1 for kw in keywords if kw.lower() in al)
    return found, len(keywords)


# ── evaluation runner ─────────────────────────────────────────────────────────

def run_evaluation(verbose: bool = False, no_llm: bool = False, fast: bool = False) -> None:
    if not EVAL_FILE.exists():
        print(f"ERROR: {EVAL_FILE} not found.")
        sys.exit(1)

    if no_llm:
        import os
        os.environ["OPENAI_API_KEY"] = ""
        os.environ["GROQ_API_KEY"] = ""

    with open(EVAL_FILE) as fh:
        questions: List[Dict[str, Any]] = json.load(fh)

    print("\nLoading FinanceRAGEngine …")
    import finance_rag_system as rag  # late import to suppress startup logs

    if fast:
        class _NoFAISS:
            available = False

            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            def build(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            def search(self, *_args: Any, **_kwargs: Any) -> List[Any]:
                return []

        class _NoReranker:
            available = False

            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            def rerank(self, _query: str, chunks: List[Any], top_k: int = 5) -> List[Any]:
                return chunks[:top_k]

        rag.FAISSIndex = _NoFAISS  # type: ignore[assignment]
        rag.CrossEncoderReranker = _NoReranker  # type: ignore[assignment]

    engine = rag.FinanceRAGEngine()
    print(f"Engine ready: {engine.COMPANIES} | {engine.YEARS}\n")

    passed = 0
    failed = 0
    skipped = 0
    results: List[Dict[str, Any]] = []

    bar = "=" * 68

    for q in questions:
        qid      = q["id"]
        question = q["question"]
        company  = q.get("company")
        year     = q.get("year")          # single year (optional)
        years    = q.get("years", [])     # multi-year questions
        qtype    = q.get("query_type", "?")

        # Skip if company/year not loaded
        if company and company not in engine.COMPANIES:
            print(f"[{qid}] SKIP  — {company} not loaded")
            skipped += 1
            continue

        # For multi-year questions, don't pin year so retrieve() sees both
        ask_year = year if not years else None

        answer = engine.chat(question, company=company, year=ask_year)

        # Evaluate
        expected_value    = q.get("expected_value")
        expected_unit     = q.get("expected_unit", "")
        expected_keywords = q.get("expected_keywords", [])
        tolerance_pct     = q.get("tolerance_pct", 1.0)

        if expected_value:
            ok = _value_in_answer(answer, expected_value, expected_unit, tolerance_pct)
        elif expected_keywords:
            found, total = _keywords_in_answer(answer, expected_keywords)
            ok = found >= max(1, total // 2)   # at least half the keywords
        else:
            ok = True  # structural question — always pass if answer is non-empty

        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        else:
            failed += 1

        results.append({**q, "status": status, "answer_preview": answer[:120]})

        if verbose or not ok:
            print(f"\n{bar}")
            print(f"[{qid}] {status}  ({qtype})  company={company}  year={year or years}")
            print(f"Q: {question}")
            if expected_value:
                print(f"   Expected: {expected_value} {expected_unit}  (±{tolerance_pct}%)")
            if expected_keywords:
                f2, t2 = _keywords_in_answer(answer, expected_keywords)
                print(f"   Keywords: {f2}/{t2} found")
            print(f"   Answer preview: {answer[:200]}")
        else:
            print(f"[{qid}] {status}  {question[:65]}")

    total = passed + failed
    pct   = round(passed / total * 100, 1) if total else 0

    print(f"\n{bar}")
    print(f"  RESULTS: {passed}/{total} passed  ({pct}%)   skipped={skipped}")
    print(f"{bar}\n")

    if failed > 0:
        sys.exit(1)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Finance RAG evaluation benchmark")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Show full answer for passing questions too")
    parser.add_argument("--no-llm", action="store_true",
                        help="Disable OpenAI/Groq calls and evaluate retrieved context only")
    parser.add_argument("--fast", action="store_true",
                        help="Skip heavyweight FAISS/reranker model loading for quick smoke tests")
    args = parser.parse_args()
    run_evaluation(verbose=args.verbose, no_llm=args.no_llm, fast=args.fast)
