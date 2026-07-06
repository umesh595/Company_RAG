import logging
logging.disable(logging.CRITICAL)
from finance_rag_system import FinanceRAGEngine, Config
engine = FinanceRAGEngine(pdfs_dir="pdfs", config=Config.from_env())

SEP = "=" * 62

def run(q, co=None, yr=None):
    return engine.chat(q, company=co, year=yr)

def show(q, a, route=None):
    tag = f"[route={route['strategy']}, section={route['section_filter']}]" if route else ""
    print(f"  Q: {q}")
    if tag:
        print(f"  {tag}")
    print(f"  A: {a[:300]}")
    print()

# ── CAT 1: Exact numerical facts ─────────────────────────────────────────────
print(SEP)
print("CAT 1 -- EXACT NUMERICAL FACTS")
print(SEP)
tests = [
    ("Adobe revenue 2022",     "What was Adobe total revenue in fiscal 2022?",  "ADOBE",  2022, "17,606"),
    ("Adobe revenue 2021",     "What was Adobe total revenue in fiscal 2021?",  "ADOBE",  2021, "15,785"),
    ("Amazon net sales 2022",  "What were Amazon net sales in fiscal 2022?",    "AMAZON", 2022, "513,983"),
    ("Amazon net sales 2021",  "What were Amazon net sales in fiscal 2021?",    "AMAZON", 2021, "469,822"),
    ("Adobe net income 2022",  "What was Adobe net income in fiscal 2022?",     "ADOBE",  2022, "4,756"),
    ("Amazon net income 2021", "What was Amazon net income in fiscal 2021?",    "AMAZON", 2021, "33,364"),
]
cat1_pass = 0
for label, q, co, yr, expected in tests:
    a = run(q, co, yr)
    ok = expected in a
    cat1_pass += ok
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    if not ok:
        print(f"        Expected: {expected!r} | Got: {a[:180]}")
print(f"  Score: {cat1_pass}/{len(tests)}\n")

# ── CAT 2: Margins & calculations ─────────────────────────────────────────────
print(SEP)
print("CAT 2 -- MARGINS & CALCULATIONS")
print(SEP)
for q, co, yr in [
    ("What was Adobe gross profit margin in fiscal 2022?",           "ADOBE",  2022),
    ("What was Adobe operating income and margin in fiscal 2022?",   "ADOBE",  2022),
    ("What percentage of Amazon revenue comes from AWS in 2022?",    "AMAZON", 2022),
    ("What was Amazon operating margin in fiscal 2022?",             "AMAZON", 2022),
]:
    a = run(q, co, yr)
    r = engine.explain_routing(q)
    show(q, a, r)

# ── CAT 3: YoY growth (cross-year retrieval) ──────────────────────────────────
print(SEP)
print("CAT 3 -- YoY GROWTH (cross-year retrieval)")
print(SEP)
for q, co in [
    ("Calculate Adobe revenue growth from fiscal 2021 to fiscal 2022", "ADOBE"),
    ("Calculate Amazon net sales growth from 2021 to 2022",            "AMAZON"),
]:
    c21 = engine.retrieve(q, company=co, year=2021)
    c22 = engine.retrieve(q, company=co, year=2022)
    a = engine.generate(q, c22 + c21)
    show(q, a)

# ── CAT 4: Conceptual & qualitative ──────────────────────────────────────────
print(SEP)
print("CAT 4 -- CONCEPTUAL & QUALITATIVE")
print(SEP)
for q, co, yr in [
    ("What are Adobe main risk factors?",             "ADOBE",  2022),
    ("What is Amazon business strategy?",             "AMAZON", 2022),
    ("What are Adobe cybersecurity risks?",           "ADOBE",  2022),
    ("How many employees does Amazon have in 2022?",  "AMAZON", 2022),
    ("Who is Adobe CEO?",                             "ADOBE",  2022),
    ("What does Adobe do as a company?",              "ADOBE",  2022),
]:
    a = run(q, co, yr)
    r = engine.explain_routing(q)
    show(q, a, r)

# ── CAT 5: Section-scoped queries ─────────────────────────────────────────────
print(SEP)
print("CAT 5 -- SECTION-SCOPED QUERIES")
print(SEP)
for q, co, yr in [
    ("What does the MD&A say about Adobe revenue trends?",       "ADOBE",  2022),
    ("What does Amazon balance sheet show for total assets?",    "AMAZON", 2022),
    ("What is Amazon cash flow from operations in 2022?",        "AMAZON", 2022),
    ("What are Adobe properties and facilities?",                "ADOBE",  2022),
]:
    a = run(q, co, yr)
    r = engine.explain_routing(q)
    show(q, a, r)

# ── CAT 6: Cross-company compare ─────────────────────────────────────────────
print(SEP)
print("CAT 6 -- CROSS-COMPANY COMPARE")
print(SEP)
for q in [
    "What was operating income and margin in fiscal 2022?",
    "Compare R&D spending in 2022",
    "Which company had more employees in 2022?",
]:
    r = engine.compare(q)
    print(f"  Q: {q}")
    print(f"  ADOBE  : {r['ADOBE'][:200]}")
    print(f"  AMAZON : {r['AMAZON'][:200]}")
    print(f"  COMPARE: {r['COMPARISON'][:280]}")
    print()

# ── CAT 7: Edge cases ─────────────────────────────────────────────────────────
print(SEP)
print("CAT 7 -- EDGE CASES")
print(SEP)
for label, q, co, yr in [
    ("No scope",           "What was total revenue in fiscal 2022?",            None,     None),
    ("Out-of-range year",  "What was Adobe revenue in 2019?",                   "ADOBE",  None),
    ("Nonsense query",     "What was Adobe AWS cloud revenue?",                 "ADOBE",  2022),
    ("Hallucination guard","What is Adobe revenue forecast for 2030?",          "ADOBE",  None),
    ("Multi-part",         "What was Adobe revenue, net income, EPS in 2022?",  "ADOBE",  2022),
]:
    a = run(q, co, yr)
    print(f"  [{label}]")
    show(q, a)

# ── CAT 8: Routing logic (no LLM) ────────────────────────────────────────────
print(SEP)
print("CAT 8 -- ROUTING LOGIC (no LLM calls)")
print(SEP)
routing_cases = [
    ("What was revenue in 2022?",                 "bm25"),
    ("Calculate operating margin for 2022",       "calc_retrieve"),
    ("What are the main risk factors?",           "faiss"),
    ("How many employees does Amazon have?",      "bm25"),
    ("What is the business strategy?",            "faiss"),
    ("Revenue growth from 2021 to 2022",          "calc_retrieve"),
    ("What does MD&A say about outlook?",         "faiss"),
    ("AWS revenue as percent of total in 2022",   "calc_retrieve"),
    ("What is Adobe competitive advantage?",      "faiss"),
    ("Total assets on balance sheet 2022",        "bm25"),
    ("How many full-time employees in 2022?",     "bm25"),
    ("What is Adobe acquisition strategy?",       "faiss"),
]
r_pass, r_fail = 0, 0
for q, exp in routing_cases:
    got = engine.explain_routing(q)["strategy"]
    ok = got == exp
    r_pass += ok
    r_fail += not ok
    print(f"  [{'PASS' if ok else 'FAIL'}] got={got:14s} exp={exp:14s}  {q}")
print(f"  Score: {r_pass}/{r_pass+r_fail}\n")

# ── CAT 9: API / utility methods ─────────────────────────────────────────────
print(SEP)
print("CAT 9 -- API & UTILITY METHODS")
print(SEP)
s = engine.stats()
print(f"  stats()             : page_chunks={s['page_chunks']}, section_chunks={s['section_chunks']}, llm={s['llm_provider']}, faiss={s['faiss_available']}")
print(f"  __repr__            : {repr(engine)[:110]}")
print(f"  list_sections ADOBE : {engine.list_sections('ADOBE', 2022)}")
sec = engine.get_section_chunks("ADOBE", 2022, "MD&A")
print(f"  get_section_chunks  : {len(sec)} chunks, first_page={sec[0].page if sec else 'N/A'}")
r = engine.explain_routing("What was AWS revenue percentage in 2022?")
print(f"  explain_routing     : {r}")
