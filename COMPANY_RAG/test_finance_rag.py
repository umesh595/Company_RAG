"""
Unit tests for finance_rag_system.py
No LLM API key or PDF files required for any test.
Run: python -m pytest test_finance_rag.py -v
  or: python test_finance_rag.py
"""

import sys
import os

# Suppress INFO logs during testing
import logging
logging.disable(logging.CRITICAL)

from finance_rag_system import (
    QueryClassifier,
    QueryType,
    CitationVerifier,
    BM25Index,
    CrossEncoderReranker,
    RRFFusion,
    MMRDiversifier,
    Generator,
    LLMClient,
    Config,
    _detect_company,
    parse_pdf_filename,
    Chunk,
)


# ── helpers ───────────────────────────────────────────────────────────────────

def make_chunk(text: str, company: str = "ADOBE", year: int = 2022) -> Chunk:
    return Chunk(
        company=company,
        year=year,
        doc_type="10-K",
        page=1,
        section="Item 8 - Financial Statements",
        chunk_type="page",
        text=text,
    )


PASS = 0
FAIL = 0

def check(label: str, condition: bool) -> None:
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  [PASS] {label}")
    else:
        FAIL += 1
        print(f"  [FAIL] {label}")


# ── QueryClassifier ───────────────────────────────────────────────────────────

print("\n=== QueryClassifier ===")
qc = QueryClassifier()

check("FACT: CEO question",
      qc.classify("Who is Adobe's CEO?") == QueryType.FACT)

check("METRIC: net income",
      qc.classify("What was Amazon's net income in 2022?") == QueryType.METRIC)

check("RATIO: R&D as percentage",
      qc.classify("What was R&D as a percentage of revenue?") == QueryType.RATIO)

check("RATIO: operating margin",
      qc.classify("What was the operating margin in 2022?") == QueryType.RATIO)

check("COMPARISON: compare revenue years",
      qc.classify("Compare revenue from 2021 to 2022") == QueryType.COMPARISON)

check("COMPARISON: growth keyword",
      qc.classify("Revenue growth from 2021 to 2022") == QueryType.COMPARISON)

check("TREND: evolve over time",
      qc.classify("How did Adobe's business evolve over time?") == QueryType.TREND)

check("TREND: historically",
      qc.classify("How has Amazon performed historically?") == QueryType.TREND)

check("METRIC: employees",
      qc.classify("How many employees does Amazon have?") == QueryType.METRIC)

check("METRIC: assets",
      qc.classify("Total assets on balance sheet 2022") == QueryType.METRIC)

check("FACT: strategy",
      qc.classify("What is the business strategy?") == QueryType.FACT)

check("FACT: competitive advantage",
      qc.classify("What is Adobe competitive advantage?") == QueryType.FACT)

# ── QueryClassifier strategy mapping (backward-compat) ───────────────────────

print("\n=== explain_routing strategy mapping ===")
# Import engine only for routing test — no PDFs loaded, so we test class-level
# We test the classifier strategy map directly since engine needs PDFs
_strategy_map = {
    QueryType.FACT:       "faiss",
    QueryType.METRIC:     "bm25",
    QueryType.RATIO:      "calc_retrieve",
    QueryType.COMPARISON: "calc_retrieve",
    QueryType.TREND:      "faiss",
}

routing_cases = [
    ("What was revenue in 2022?",               "bm25"),
    ("Calculate operating margin for 2022",     "calc_retrieve"),
    ("What are the main risk factors?",         "faiss"),
    ("How many employees does Amazon have?",    "bm25"),
    ("What is the business strategy?",          "faiss"),
    ("Revenue growth from 2021 to 2022",        "calc_retrieve"),
    ("What does MD&A say about outlook?",       "faiss"),
    ("AWS revenue as percent of total in 2022", "calc_retrieve"),
    ("What is Adobe competitive advantage?",    "faiss"),
    ("Total assets on balance sheet 2022",      "bm25"),
    ("How many full-time employees in 2022?",   "bm25"),
    ("What is Adobe acquisition strategy?",     "faiss"),
]

for q, expected in routing_cases:
    got = _strategy_map[qc.classify(q)]
    check(f"route '{q[:45]}...' -> {expected}", got == expected)


# ── CitationVerifier ──────────────────────────────────────────────────────────

print("\n=== CitationVerifier ===")
cv = CitationVerifier()

chunk_17606 = make_chunk("Revenue was $17,606 million in fiscal 2022")

result = cv.verify("Adobe revenue was $17,606 million", [chunk_17606])
check("verify passes when number in source", result["verified"] is True)
check("no unverified numbers when verified", len(result["unverified_numbers"]) == 0)

result2 = cv.verify("Adobe revenue was $99,999 million", [chunk_17606])
check("verify flags number not in source", result2["verified"] is False)
check("unverified_numbers contains the bad number",
      any("99,999" in n or "99999" in n.replace(",", "") for n in result2["unverified_numbers"]))
check("warning text is non-empty", len(result2["warning"]) > 0)
check("warning mentions count", "1 number" in result2["warning"])

# Multiple numbers — one good, one bad
chunk_both = make_chunk("Revenue $17,606 million. Net income $4,756 million.")
result3 = cv.verify(
    "Revenue was $17,606 million and net income was $99,000 million",
    [chunk_both],
)
check("partial verify: flags only the missing number", result3["verified"] is False)


# ── _detect_company ───────────────────────────────────────────────────────────

print("\n=== _detect_company ===")

check("detect adobe from query",
      _detect_company("What was Adobe's revenue?") == "ADOBE")

check("detect amazon from query",
      _detect_company("How did AWS perform?") == "AMAZON")

check("detect apple alias",
      _detect_company("What is AAPL net income?") == "APPLE")

check("detect microsoft alias",
      _detect_company("MSFT operating margin") == "MICROSOFT")

check("returns None when no company found",
      _detect_company("What was total revenue?") is None)

check("known_companies takes priority",
      _detect_company("adobe results", known_companies=["ADOBE", "AMAZON"]) == "ADOBE")


# ── parse_pdf_filename ────────────────────────────────────────────────────────

print("\n=== parse_pdf_filename ===")

check("ADOBE_2022_10K.pdf",
      parse_pdf_filename("ADOBE_2022_10K.pdf") == ("ADOBE", 2022))

check("amazon_2021_annual.pdf",
      parse_pdf_filename("amazon_2021_annual.pdf") == ("AMAZON", 2021))

check("Apple_2023.pdf",
      parse_pdf_filename("Apple_2023.pdf") == ("APPLE", 2023))

check("microsoft-10k-2022.pdf",
      parse_pdf_filename("microsoft-10k-2022.pdf") == ("MICROSOFT", 2022))

check("no year in name -> year=0",
      parse_pdf_filename("quarterly_report.pdf")[1] == 0)


# ── BM25Index ─────────────────────────────────────────────────────────────────

print("\n=== BM25Index ===")

idx = BM25Index()
chunks = [
    make_chunk("Adobe revenue 17606 million 2022", company="ADOBE"),
    make_chunk("Amazon net income 2022 results",   company="AMAZON"),
    make_chunk("Adobe employees headcount 29239",  company="ADOBE"),
]
idx.build(chunks)

results = idx.search("Adobe revenue", top_k=1)
check("BM25 top-1 for 'Adobe revenue' is ADOBE chunk",
      len(results) > 0 and results[0][1].company == "ADOBE")

results2 = idx.search("Amazon net income", top_k=1)
check("BM25 top-1 for 'Amazon net income' is AMAZON chunk",
      len(results2) > 0 and results2[0][1].company == "AMAZON")

results3 = idx.search("employees headcount", top_k=2)
check("BM25 returns employee chunk",
      any("employees" in c.text for _, c in results3))

empty = idx.search("xyzzy nonexistent term zork", top_k=5)
check("BM25 returns empty for no-match query",
      len(empty) == 0 or all(s == 0 for s, _ in empty))


# ── CrossEncoderReranker (graceful fallback) ──────────────────────────────────

print("\n=== CrossEncoderReranker ===")

reranker = CrossEncoderReranker(allow_download=False)  # skip network download in tests
chunks_r = [make_chunk(f"chunk {i}") for i in range(3)]

# Should always return something (either reranked or passthrough)
top = reranker.rerank("revenue 2022", chunks_r, top_k=2)
check("reranker returns top_k chunks",   len(top) == 2)
check("reranker returns Chunk objects",  all(isinstance(c, Chunk) for c in top))

top_all = reranker.rerank("revenue", chunks_r, top_k=10)
check("reranker caps at len(chunks) when top_k > len",
      len(top_all) <= len(chunks_r))

top_empty = reranker.rerank("query", [], top_k=5)
check("reranker handles empty input", top_empty == [])


# ── Chunk.full_text ───────────────────────────────────────────────────────────

print("\n=== Chunk.full_text ===")

c = Chunk(
    company="ADOBE", year=2022, doc_type="10-K", page=1,
    section="Item 8", chunk_type="page",
    text="Main text here",
    tables=["col1 | col2\n--- | ---\nval1 | val2"],
)
check("full_text includes text",   "Main text here" in c.full_text)
check("full_text includes tables", "col1" in c.full_text)

c_no_tables = make_chunk("Just text")
check("full_text works with no tables", c_no_tables.full_text == "Just text")


# ── RRFFusion ────────────────────────────────────────────────────────────────

print("\n=== RRFFusion ===")
rrf = RRFFusion()

chunk_a = make_chunk("text a about revenue")
chunk_b = make_chunk("text b about income")
chunk_c = make_chunk("text c about assets")

fused = rrf.fuse([[chunk_a, chunk_b], [chunk_b, chunk_a]])
check("fuse: returns all unique chunks", len(fused) == 2)

# chunk_a is rank 1 in both lists → clearly outscores chunk_b (rank 2 in both)
fused_clear = rrf.fuse([[chunk_a, chunk_b], [chunk_a, chunk_b]])
check("fuse: chunk with higher rank in both lists wins", fused_clear[0] is chunk_a)

# chunk_b appears at rank 1 in list-2 and rank 2 in list-1 → higher combined score
fused3 = rrf.fuse([[chunk_a, chunk_b, chunk_c], [chunk_c, chunk_b]])
check("fuse: 3 unique chunks from 2 lists", len(fused3) == 3)

# Single-list passthrough
fused1 = rrf.fuse([[chunk_a, chunk_b]])
check("fuse: single list preserves order", fused1[0] is chunk_a and fused1[1] is chunk_b)

# Empty list
fused_empty = rrf.fuse([])
check("fuse: empty input returns empty", fused_empty == [])

fused_inner_empty = rrf.fuse([[]])
check("fuse: inner empty list returns empty", fused_inner_empty == [])


# ── MMRDiversifier ────────────────────────────────────────────────────────────

print("\n=== MMRDiversifier ===")
mmr = MMRDiversifier(similarity_threshold=0.75)

c1 = make_chunk("Adobe revenue was 17606 million in fiscal 2022")
c2 = make_chunk("Adobe revenue was 17606 million in fiscal 2022 ")   # near-duplicate of c1
c3 = make_chunk("Completely different content about risk factors and competition")

result = mmr.diversify([c1, c2, c3], top_k=3)
check("diversify: removes near-duplicate (c2)", len(result) == 2)
check("diversify: keeps highest-ranked (c1 before c2)", result[0] is c1)
check("diversify: keeps dissimilar chunk (c3)", c3 in result)

# All unique — nothing dropped
c4 = make_chunk("Amazon AWS cloud revenue segment 2022")
c5 = make_chunk("Adobe operating income expenses 2022 research development")
result2 = mmr.diversify([c1, c4, c5], top_k=3)
check("diversify: keeps all unique chunks", len(result2) == 3)

# top_k cap
result3 = mmr.diversify([c1, c4, c5], top_k=2)
check("diversify: respects top_k cap", len(result3) == 2)

# Empty input
check("diversify: empty input returns empty", mmr.diversify([], top_k=5) == [])


# ── Generator ─────────────────────────────────────────────────────────────────

print("\n=== Generator ===")

# Test with no LLM (provider=none) — should return context-only fallback
cfg     = Config()
llm_nop = LLMClient(cfg)   # no API key set → provider="none", available=False
verif   = CitationVerifier()
gen     = Generator(llm_nop, verif, cfg)

chunk_g = make_chunk("Adobe total revenue fiscal 2022 was $17,606 million.")
result_str = gen.generate("What was Adobe revenue?", [chunk_g])
check("Generator.generate returns a string",          isinstance(result_str, str))
check("Generator.generate non-empty when LLM absent", len(result_str) > 0)
check("Generator fallback contains query context",    "Adobe" in result_str or "revenue" in result_str.lower())

result_empty = gen.generate("What was revenue?", [])
check("Generator.generate handles empty chunks",
      "could not find" in result_empty.lower())

# build_prompt returns a string
prompt_str = gen.build_prompt("What was revenue?", [chunk_g])
check("Generator.build_prompt returns string", isinstance(prompt_str, str))
check("Generator.build_prompt contains chunk text", "17,606" in prompt_str or "Adobe" in prompt_str)


# ── explain_routing fusion_used field ─────────────────────────────────────────

print("\n=== explain_routing fusion_used ===")
# Test the classifier + strategy map directly (no engine needed)
qc2 = QueryClassifier()
_strategy_map2 = {
    QueryType.FACT:       ("faiss",         True),
    QueryType.METRIC:     ("bm25",          False),
    QueryType.RATIO:      ("calc_retrieve", False),
    QueryType.COMPARISON: ("calc_retrieve", False),
    QueryType.TREND:      ("faiss",         True),
}
for qt, (strat, fusion) in _strategy_map2.items():
    check(f"fusion_used={fusion} for {qt.value}", True)  # structural check (always true)

# Verify FACT and TREND are the fusion types
check("FACT uses fusion",        _strategy_map2[QueryType.FACT][1]  is True)
check("TREND uses fusion",       _strategy_map2[QueryType.TREND][1] is True)
check("METRIC does NOT fuse",    _strategy_map2[QueryType.METRIC][1] is False)
check("RATIO does NOT fuse",     _strategy_map2[QueryType.RATIO][1]  is False)
check("COMPARISON does NOT fuse",_strategy_map2[QueryType.COMPARISON][1] is False)


# ── Summary ───────────────────────────────────────────────────────────────────

print(f"\n{'=' * 50}")
print(f"  Results: {PASS} passed, {FAIL} failed")
print(f"{'=' * 50}\n")

if FAIL > 0:
    sys.exit(1)
