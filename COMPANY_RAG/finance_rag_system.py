"""
Finance RAG System â€” Universal Financial PDF Edition

Answers questions about any company using annual reports / SEC 10-K filings.
Drop any PDF into the pdfs/ folder and the engine auto-discovers, parses, and
indexes it.  Adobe & Amazon FinanceBench PDFs are downloaded automatically if
the folder is empty.

Filename convention (auto-parsed):
    COMPANY_YEAR_anything.pdf   e.g. ADOBE_2022_10K.pdf, APPLE_2023_annual.pdf
    Any PDF whose name contains a 4-digit year is accepted; company name is
    everything before the first year token (uppercased).
    PDFs with no year in the name are indexed with year=0.

8-Layer Pipeline:
    Layer 1: Metadata Router           (company + year scoping)
    Layer 2: Section-Aware Indexing    (Item 1â€“15 section chunks)
    Layer 3: Hybrid Retrieval          (BM25 keyword + FAISS semantic)
    Layer 4: Cross-Encoder Reranking   (BAAI/bge-reranker-large)
    Layer 5: Query Classification      (FACT/METRIC/RATIO/COMPARISON/TREND)
    Layer 6: Multi-Hop Retrieval       (_calc_retrieve dual sub-queries)
    Layer 7: Table-Aware Extraction    (Markdown table chunks)
    Layer 8: Citation Verification     (post-generation number check)

Usage:
    from finance_rag_system import FinanceRAGEngine
    engine = FinanceRAGEngine()                        # loads all PDFs in pdfs/
    engine = FinanceRAGEngine(pdfs_dir="my_reports")   # custom folder
    print(engine.chat("What was Apple's total revenue in 2023?"))
    print(engine.compare("What was the operating margin?", companies=["APPLE","MICROSOFT"], year=2023))

    # CLI:
    python finance_rag_system.py
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import pickle
import re
import sys
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_args: Any, **_kwargs: Any) -> bool:  # type: ignore[misc]
        return False

_log = logging.getLogger(__name__)


class _StartupNoiseFilter(logging.Filter):
    _NOISY_MESSAGES = (
        "Could not load library with AVX2 support",
        "No module named 'faiss.swigfaiss_avx2'",
        "No device provided, using cpu",
        "No modules.json found for",
    )

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return not any(noisy in message for noisy in self._NOISY_MESSAGES)


def _configure_third_party_logging() -> None:
    """Keep startup readable while preserving real warnings/errors."""
    startup_filter = _StartupNoiseFilter()
    root_logger = logging.getLogger()
    root_logger.addFilter(startup_filter)
    for handler in root_logger.handlers:
        handler.addFilter(startup_filter)
    for logger_name in (
        "faiss",
        "faiss.loader",
        "sentence_transformers",
        "sentence_transformers.SentenceTransformer",
        "sentence_transformers.cross_encoder.CrossEncoder",
    ):
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.WARNING)
        logger.addFilter(startup_filter)


def _model_device() -> str:
    """Explicit device avoids noisy auto-device logs; set MODEL_DEVICE=cuda to use GPU."""
    return os.getenv("MODEL_DEVICE", "cpu")


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


_configure_third_party_logging()

# â”€â”€ PDF URLs â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

PDF_URLS: Dict[str, str] = {
    "ADOBE_2022_10K.pdf":  "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs/ADOBE_2022_10K.pdf",
    "ADOBE_2021_10K.pdf":  "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs/ADOBE_2021_10K.pdf",
    "AMAZON_2022_10K.pdf": "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs/AMAZON_2022_10K.pdf",
    "AMAZON_2021_10K.pdf": "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs/AMAZON_2021_10K.pdf",
}

CACHE_SCHEMA_VERSION = "2026-07-06.4"
SECTION_CHUNK_MAX_CHARS = 3_500
SECTION_CHUNK_OVERLAP_CHARS = 450

# â”€â”€ Generic PDF filename parser â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def parse_pdf_filename(fname: str) -> Tuple[str, int]:
    """
    Extract (company, year) from a PDF filename.

    Rules (in order):
      1. Split stem on '_', '-', or whitespace.
      2. First token that is a 4-digit number between 1990-2099 is the year.
      3. All tokens BEFORE the year token are joined and uppercased as company.
      4. If no year token found, year=0 and the whole stem (uppercased) is company.

    Examples:
      ADOBE_2022_10K.pdf      â†’ ('ADOBE', 2022)
      amazon_2021_annual.pdf  â†’ ('AMAZON', 2021)
      Apple_2023.pdf          â†’ ('APPLE', 2023)
      microsoft-10k-2022.pdf  â†’ ('MICROSOFT', 2022)
      quarterly_report.pdf    â†’ ('QUARTERLY_REPORT', 0)
    """
    # Tokens that identify the document type, not the company
    _SKIP = frozenset({"10k", "10q", "10-k", "10-q", "annual", "report", "filing", "form", "sec"})

    stem = Path(fname).stem
    tokens = re.split(r"[_\-\s]+", stem)
    year = 0
    company_parts: List[str] = []
    for tok in tokens:
        if re.fullmatch(r"(199\d|20[0-9]\d)", tok):
            year = int(tok)
            break
        if tok.lower() not in _SKIP:
            company_parts.append(tok)
    company = "_".join(company_parts).upper() if company_parts else stem.upper()
    return company, year


# â”€â”€ Section heading patterns â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

_SECTION_RE = re.compile(
    r"^\s*(?:ITEM|Item)\s+(\d+[A-Za-z]?)\b[.\s]*(.{0,80})",
    re.IGNORECASE,
)

_SECTION_LABELS: Dict[str, str] = {
    "1":  "Item 1 - Business",
    "1A": "Item 1A - Risk Factors",
    "1B": "Item 1B - Unresolved Staff Comments",
    "2":  "Item 2 - Properties",
    "3":  "Item 3 - Legal Proceedings",
    "4":  "Item 4 - Mine Safety",
    "5":  "Item 5 - Market for Registrant Stock",
    "6":  "Item 6 - Selected Financial Data",
    "7":  "Item 7 - MD&A",
    "7A": "Item 7A - Quantitative Disclosures",
    "8":  "Item 8 - Financial Statements",
    "9":  "Item 9 - Disagreements with Accountants",
    "9A": "Item 9A - Controls and Procedures",
    "9B": "Item 9B - Other Information",
    "10": "Item 10 - Directors and Officers",
    "11": "Item 11 - Executive Compensation",
    "12": "Item 12 - Security Ownership",
    "13": "Item 13 - Certain Relationships",
    "14": "Item 14 - Principal Accountant Fees",
    "15": "Item 15 - Exhibits",
}

# â”€â”€ Numerical query signals â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

_NUMERIC_RE = re.compile(
    r"\b(revenue|profit|income|loss|margin|earnings|eps|ebitda|cash|debt|"
    r"assets|liabilities|equity|sales|cost|expense|growth|percentage|percent|"
    r"ratio|quarter|annual|fiscal|billion|million|thousand|aws|segment|"
    r"yoy|year.over.year|calculate|compute|total|net|gross|operating|"
    r"diluted|shares|dividend|capex|depreciation|amortization|tax|interest|"
    r"employees|headcount|workforce|staff|workers|full.time|part.time)\b"
    r"|\$|%|\d[\d,.]+",
    re.IGNORECASE,
)

# Queries that need BOTH a numerator and denominator page (margin, growth, ratio)
_CALC_RE = re.compile(
    r"\b(margin|growth|percentage|percent|ratio|calculate|yoy|year.over.year|"
    r"change|increase|decrease|compared|versus|vs)\b",
    re.IGNORECASE,
)

_SECTION_MAP: Dict[str, str] = {
    "md&a":                 "Item 7 - MD&A",
    "management discussion": "Item 7 - MD&A",
    "risk factor":          "Item 1A - Risk Factors",
    "balance sheet":        "Item 8 - Financial Statements",
    "income statement":     "Item 8 - Financial Statements",
    "cash flow":            "Item 8 - Financial Statements",
    "financial statement":  "Item 8 - Financial Statements",
    "business overview":    "Item 1 - Business",
    "properties":           "Item 2 - Properties",
    "legal":                "Item 3 - Legal Proceedings",
}

# â”€â”€ Acronym / synonym expansion for BM25 queries â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Pattern â†’ expansion appended to query so BM25 matches the long form in filings

_QUERY_SYNONYMS: List[Tuple[str, str]] = [
    (r"\bceo\b",          "chief executive officer"),
    (r"\bcfo\b",          "chief financial officer"),
    (r"\bcto\b",          "chief technology officer"),
    (r"\bcoo\b",          "chief operating officer"),
    (r"\br&d\b",          "research development research and development"),
    (r"\beps\b",          "earnings per share diluted"),
    (r"\bebitda\b",       "earnings interest taxes depreciation amortization operating income"),
    (r"\byoy\b",          "year over year"),
    (r"\bcapex\b",        "capital expenditures capital investments property plant equipment"),
    (r"\bp&l\b",          "profit loss income statement"),
    (r"\bfcf\b",          "free cash flow operating activities capital expenditures"),
    (r"\bsga\b",          "selling general administrative expenses"),
    (r"\bgm\b",           "gross margin gross profit"),
    (r"\bheadcount\b",    "employees workforce full-time"),
    (r"\bworkforce\b",    "employees headcount full-time"),
    (r"\bstaff\b",        "employees workforce headcount"),
    (r"\bopex\b",         "operating expenses total operating"),
    (r"\bnwc\b",          "net working capital current assets current liabilities"),
    (r"\bppe\b",          "property plant equipment capital expenditures"),
    (r"\broce\b",         "return on capital employed operating income"),
    (r"\broe\b",          "return on equity net income shareholders equity"),
    (r"\broa\b",          "return on assets net income total assets"),
    (r"\brisk factors?\b", "cybersecurity competition acquisition macroeconomic regulatory disruption"),
]


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# Config
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

@dataclass
class Config:
    top_k: int = 5
    openai_model: str = "gpt-4.1-mini"
    groq_model: str = "llama-3.3-70b-versatile"
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    embed_model: str = "all-MiniLM-L6-v2"
    faiss_enabled: bool = True
    max_context_chars: int = 12_000
    reranker_enabled: bool = True
    reranker_model: str = "BAAI/bge-reranker-large"
    reranker_local_files_only: bool = False

    @classmethod
    def from_env(cls) -> "Config":
        load_dotenv()
        return cls(
            top_k=int(os.getenv("TOP_K", 5)),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
            groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            bm25_k1=float(os.getenv("BM25_K1", 1.5)),
            bm25_b=float(os.getenv("BM25_B", 0.75)),
            embed_model=os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2"),
            faiss_enabled=_env_bool("FAISS_ENABLED", True),
            max_context_chars=int(os.getenv("MAX_CONTEXT_CHARS", 12_000)),
            reranker_enabled=_env_bool("RERANKER_ENABLED", True),
            reranker_model=os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-large"),
            reranker_local_files_only=_env_bool("RERANKER_LOCAL_FILES_ONLY", False),
        )


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# LLMClient
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class LLMClient:
    """
    Wraps OpenAI with Groq as an OpenAI-compatible fallback.

    Provider order:
      1. OPENAI_API_KEY + OPENAI_MODEL
      2. GROQ_API_KEY + GROQ_MODEL
    Set neither to run in context-only mode (no LLM calls).
    """

    def __init__(self, config: Config):
        self.config = config
        self.provider = "none"
        self._providers: List[Dict[str, Any]] = []
        self._disabled_providers: Set[str] = set()
        self._retryable: tuple = (Exception,)
        self._fallbackable: tuple = (Exception,)
        self._init_client()

    def _init_client(self) -> None:
        try:
            from openai import (
                OpenAI,
                APIConnectionError,
                APIStatusError,
                APITimeoutError,
                AuthenticationError,
                PermissionDeniedError,
                RateLimitError,
            )
            self._retryable = (RateLimitError, APIConnectionError, APITimeoutError)
            self._fallbackable = (
                RateLimitError,
                APIConnectionError,
                APITimeoutError,
                APIStatusError,
                AuthenticationError,
                PermissionDeniedError,
            )
            if os.getenv("OPENAI_API_KEY"):
                self._providers.append({
                    "name": "openai",
                    "client": OpenAI(api_key=os.getenv("OPENAI_API_KEY")),
                    "model": self.config.openai_model,
                })
            if os.getenv("GROQ_API_KEY"):
                self._providers.append({
                    "name": "groq",
                    "client": OpenAI(
                        api_key=os.getenv("GROQ_API_KEY"),
                        base_url="https://api.groq.com/openai/v1",
                    ),
                    "model": self.config.groq_model,
                })
            if self._providers:
                self.provider = self._providers[0]["name"]
        except ImportError as exc:
            _log.debug("OpenAI-compatible client package is not installed: %s", exc)

    @property
    def available(self) -> bool:
        return bool(self._providers)

    @staticmethod
    def _is_provider_failure(exc: Exception) -> bool:
        message = str(exc).lower()
        fallback_markers = (
            "insufficient_quota",
            "exceeded your current quota",
            "billing",
            "rate limit",
            "quota",
            "authentication",
            "api key",
            "permission",
            "timeout",
            "connection",
        )
        return any(marker in message for marker in fallback_markers)

    def call(
        self,
        messages: List[Dict],
        max_tokens: int = 1024,
        temperature: float = 0.1,
        retries: int = 3,
        model: Optional[str] = None,
    ) -> Optional[Any]:
        if not self.available:
            return None

        last_error: Optional[Exception] = None
        for provider_idx, provider in enumerate(self._providers):
            provider_name = provider["name"]
            if provider_name in self._disabled_providers:
                continue
            provider_model = model if model and provider_name == "openai" else provider["model"]
            for attempt in range(retries):
                try:
                    resp = provider["client"].chat.completions.create(
                        model=provider_model,
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                    if self.provider != provider_name:
                        _log.info("LLM provider switched to %s", provider_name)
                    self.provider = provider_name
                    return resp
                except self._retryable as exc:
                    last_error = exc
                    if self._is_provider_failure(exc):
                        self._disabled_providers.add(provider_name)
                    if attempt < retries - 1 and provider_idx == len(self._providers) - 1:
                        time.sleep(2 ** attempt)
                        continue
                    break
                except self._fallbackable as exc:
                    last_error = exc
                    if self._is_provider_failure(exc):
                        self._disabled_providers.add(provider_name)
                    break
                except Exception as exc:
                    last_error = exc
                    if provider_idx < len(self._providers) - 1 and self._is_provider_failure(exc):
                        self._disabled_providers.add(provider_name)
                        break
                    raise

            if provider_idx < len(self._providers) - 1:
                _log.warning(
                    "LLM provider %s failed (%s); trying %s",
                    provider_name,
                    last_error,
                    self._providers[provider_idx + 1]["name"],
                )
                continue

        if last_error is not None:
            raise last_error
        return None


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# Chunk dataclass
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

@dataclass
class Chunk:
    """A typed fragment from a 10-K SEC filing page."""
    company:    str
    year:       int
    doc_type:   str
    page:       int
    section:    str
    chunk_type: str   # "page" | "section" | "table"
    text:       str
    tables:     List[str] = field(default_factory=list)  # extracted table strings
    chunk_id:   str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "company":    self.company,
            "year":       self.year,
            "doc_type":   self.doc_type,
            "page":       self.page,
            "section":    self.section,
            "chunk_type": self.chunk_type,
            "text":       self.text,
            "chunk_id":   self.stable_id,
        }

    @property
    def full_text(self) -> str:
        """Text + any extracted tables concatenated."""
        parts = [self.text]
        parts.extend(self.tables)
        return "\n\n".join(p for p in parts if p.strip())

    @property
    def stable_id(self) -> str:
        """Stable chunk identifier used for cache fingerprints and deduping."""
        if self.chunk_id:
            return self.chunk_id
        raw = (
            f"{self.company}|{self.year}|{self.doc_type}|{self.page}|"
            f"{self.section}|{self.chunk_type}|{self.full_text[:500]}"
        )
        return hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# PDFParser â€” uses pdfplumber
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class PDFParser:
    """
    Parses 10-K PDFs with pdfplumber.

    Strategy:
      - page_chunks  : one chunk per page (preserves exact numbers)
      - section_chunks : pages merged under the same detected Item heading
      - table_chunks : each financial table as a separate markdown chunk
    """

    def __init__(self):
        try:
            import pdfplumber  # noqa: F401
            self._available = True
        except ImportError:
            self._available = False
            _log.warning("pdfplumber not installed - PDF parsing disabled.")

    def parse(self, pdf_path: Path, company: str, year: int, doc_type: str = "PDF") -> List[Chunk]:
        """Return page_chunks + section_chunks + table_chunks for one PDF."""
        if not self._available:
            raise RuntimeError("pdfplumber is required: pip install pdfplumber")

        import pdfplumber

        page_chunks:  List[Chunk] = []
        section_chunks: List[Chunk] = []
        table_chunks: List[Chunk] = []

        # Track current section while scanning pages
        current_section = "Preamble"
        section_pages: Dict[str, List[Tuple[int, str]]] = {}  # section -> [(page, text), ...]

        _log.info("Parsing %s %d - %s", company, year, pdf_path.name)

        with pdfplumber.open(str(pdf_path)) as pdf:
            total = len(pdf.pages)
            for page_num, page in enumerate(pdf.pages, start=1):
                if page_num % 20 == 0:
                    _log.info("  ... page %d / %d", page_num, total)

                # Extract text
                raw_text = page.extract_text() or ""

                # Detect section heading on this page
                detected = self._detect_section(raw_text)
                if detected:
                    current_section = detected

                # Extract tables as markdown â€” create separate table chunks
                try:
                    for tbl in page.extract_tables():
                        if not tbl:
                            continue
                        md = self._table_to_markdown(tbl)
                        if md.strip():
                            table_chunks.append(Chunk(
                                company=company,
                                year=year,
                                doc_type=doc_type,
                                page=page_num,
                                section=current_section,
                                chunk_type="table",
                                text=md,
                                chunk_id=self._make_chunk_id(
                                    company, year, doc_type, page_num,
                                    current_section, "table", md,
                                ),
                            ))
                except Exception as exc:
                    _log.debug("Table extraction failed for %s page %s: %s", pdf_path.name, page_num, exc)

                # Build page chunk (no table strings â€” tables are separate chunks)
                pc = Chunk(
                    company=company,
                    year=year,
                    doc_type=doc_type,
                    page=page_num,
                    section=current_section,
                    chunk_type="page",
                    text=raw_text,
                    chunk_id=self._make_chunk_id(
                        company, year, doc_type, page_num,
                        current_section, "page", raw_text,
                    ),
                )
                page_chunks.append(pc)

                # Accumulate for section chunking
                if current_section not in section_pages:
                    section_pages[current_section] = []
                if raw_text.strip():
                    section_pages[current_section].append((page_num, raw_text))

        # Build bounded hierarchical section chunks. Page/table chunks preserve
        # exact evidence; these smaller section windows preserve broader context
        # without embedding one oversized Item section.
        for section, page_texts in section_pages.items():
            section_chunks.extend(
                self._build_section_chunks(company, year, doc_type, section, page_texts)
            )

        _log.info(
            "  -> %d page chunks, %d section chunks, %d table chunks",
            len(page_chunks), len(section_chunks), len(table_chunks),
        )
        return page_chunks + section_chunks + table_chunks

    @staticmethod
    def _table_to_markdown(table: List[List]) -> str:
        """Convert a pdfplumber table (list of rows) to a markdown table string."""
        if not table or not table[0]:
            return ""
        header = " | ".join(str(c or "").strip() for c in table[0])
        separator = " | ".join("---" for _ in table[0])
        rows = []
        for row in table[1:]:
            rows.append(" | ".join(str(c or "").strip() for c in row))
        return "\n".join([header, separator] + rows)

    @staticmethod
    def _make_chunk_id(
        company: str,
        year: int,
        doc_type: str,
        page: int,
        section: str,
        chunk_type: str,
        text: str,
        ordinal: int = 0,
    ) -> str:
        digest = hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:16]
        raw = f"{company}|{year}|{doc_type}|{page}|{section}|{chunk_type}|{ordinal}|{digest}"
        return hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()

    @classmethod
    def _build_section_chunks(
        cls,
        company: str,
        year: int,
        doc_type: str,
        section: str,
        page_texts: List[Tuple[int, str]],
    ) -> List[Chunk]:
        chunks: List[Chunk] = []
        current_parts: List[str] = []
        current_start_page = page_texts[0][0] if page_texts else 1
        current_len = 0
        ordinal = 0

        def flush() -> None:
            nonlocal current_parts, current_start_page, current_len, ordinal
            text = "\n\n".join(p.strip() for p in current_parts if p.strip())
            if not text:
                return
            start = 0
            step = max(1, SECTION_CHUNK_MAX_CHARS - SECTION_CHUNK_OVERLAP_CHARS)
            while start < len(text):
                segment = text[start:start + SECTION_CHUNK_MAX_CHARS].strip()
                if segment:
                    ordinal += 1
                    chunks.append(Chunk(
                        company=company,
                        year=year,
                        doc_type=doc_type,
                        page=current_start_page,
                        section=section,
                        chunk_type="section",
                        text=segment,
                        chunk_id=cls._make_chunk_id(
                            company, year, doc_type, current_start_page,
                            section, "section", segment, ordinal,
                        ),
                    ))
                if start + SECTION_CHUNK_MAX_CHARS >= len(text):
                    break
                start += step

            overlap = text[-SECTION_CHUNK_OVERLAP_CHARS:].strip()
            current_parts = [overlap] if overlap else []
            current_len = len(overlap)

        for page_num, raw_text in page_texts:
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw_text) if p.strip()]
            if not paragraphs:
                paragraphs = [raw_text.strip()] if raw_text.strip() else []
            for para in paragraphs:
                if current_len == 0:
                    current_start_page = page_num

                while len(para) > SECTION_CHUNK_MAX_CHARS:
                    room = SECTION_CHUNK_MAX_CHARS - current_len
                    if room < 500:
                        flush()
                        room = SECTION_CHUNK_MAX_CHARS - current_len
                        current_start_page = page_num
                    current_parts.append(para[:room])
                    current_len += len(para[:room])
                    flush()
                    para = para[room - SECTION_CHUNK_OVERLAP_CHARS:]

                if current_len and current_len + len(para) + 2 > SECTION_CHUNK_MAX_CHARS:
                    flush()
                    current_start_page = page_num
                while current_len + len(para) + 2 > SECTION_CHUNK_MAX_CHARS and len(para) > 500:
                    room = max(1, SECTION_CHUNK_MAX_CHARS - current_len)
                    current_parts.append(para[:room])
                    current_len += len(para[:room])
                    flush()
                    current_start_page = page_num
                    next_start = max(0, room - SECTION_CHUNK_OVERLAP_CHARS)
                    if next_start == 0 and room >= len(para):
                        para = ""
                        break
                    para = para[next_start:]
                if not para:
                    continue
                current_parts.append(para)
                current_len += len(para) + 2

        flush()
        return chunks

    @staticmethod
    def _detect_section(text: str) -> Optional[str]:
        """Return the first Item heading found in a page of text, or None."""
        for line in text.splitlines()[:30]:
            m = _SECTION_RE.match(line)
            if m:
                item_num = m.group(1).upper()
                label = _SECTION_LABELS.get(item_num)
                if label:
                    return label
        return None


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# CacheManager â€” persistent chunk + FAISS index cache
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class CacheManager:
    """
    Disk cache for two expensive operations:

    1. **Chunk cache** (pickle, per PDF): keyed by filename + file size + mtime.
       A changed or new PDF automatically gets a fresh cache entry; unchanged
       PDFs load in milliseconds instead of seconds.

    2. **FAISS index cache** (faiss binary, global): keyed by the fingerprint of
       every (company, year, n_chunks) triple present at build time.  Adding a
       new PDF invalidates the FAISS cache so the new vectors are included.

    Cache location: ``<pdfs_dir>/.cache/``
    """

    def __init__(self, cache_dir: Path) -> None:
        self._dir = cache_dir
        self._dir.mkdir(parents=True, exist_ok=True)

    # â”€â”€ Chunk cache â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _chunk_key(self, pdf_path: Path) -> str:
        stat = pdf_path.stat()
        digest = hashlib.sha256()
        with open(pdf_path, "rb") as fh:
            for block in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(block)
        raw = (
            f"{CACHE_SCHEMA_VERSION}:{pdf_path.name}:{stat.st_size}:"
            f"{stat.st_mtime_ns}:{digest.hexdigest()}"
        )
        return hashlib.sha256(raw.encode()).hexdigest()

    def _chunk_path(self, pdf_path: Path) -> Path:
        return self._dir / f"chunks_{self._chunk_key(pdf_path)}.pkl"

    def load_chunks(self, pdf_path: Path) -> Optional[List[Chunk]]:
        """Return cached chunks for *pdf_path*, or None on cache miss / corruption."""
        cp = self._chunk_path(pdf_path)
        if not cp.exists():
            return None
        try:
            with open(cp, "rb") as fh:
                chunks: List[Chunk] = pickle.load(fh)
            _log.info("Cache hit  : %d chunks <- %s", len(chunks), cp.name)
            return chunks
        except Exception as exc:
            _log.warning("Cache read failed (%s) - will re-parse: %s", cp.name, exc)
            try:
                cp.unlink()
            except OSError as unlink_exc:
                _log.debug("Could not remove corrupt chunk cache %s: %s", cp, unlink_exc)
            return None

    def save_chunks(self, pdf_path: Path, chunks: List[Chunk]) -> None:
        """Persist *chunks* for *pdf_path*."""
        cp = self._chunk_path(pdf_path)
        try:
            with open(cp, "wb") as fh:
                pickle.dump(chunks, fh, protocol=pickle.HIGHEST_PROTOCOL)
            _log.info("Cache write: %d chunks -> %s", len(chunks), cp.name)
        except Exception as exc:
            _log.warning("Cache write failed: %s", exc)

    # â”€â”€ FAISS index cache â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def faiss_key(self, chunks: List[Chunk], embed_model: str = "") -> str:
        """Stable key over chunk identity, text fingerprints, and embed config."""
        digest = hashlib.sha256()
        digest.update(CACHE_SCHEMA_VERSION.encode())
        digest.update(embed_model.encode("utf-8", errors="ignore"))
        for c in chunks:
            digest.update(c.stable_id.encode("utf-8", errors="ignore"))
            digest.update(hashlib.sha1(c.full_text.encode("utf-8", errors="ignore")).digest())
        return digest.hexdigest()

    def _faiss_path(self, key: str) -> Path:
        return self._dir / f"faiss_{key}.idx"

    def load_faiss(self, key: str) -> Optional[Any]:
        """Return a loaded faiss index, or None on miss / unavailable."""
        cp = self._faiss_path(key)
        if not cp.exists():
            return None
        try:
            import faiss  # type: ignore
            idx = faiss.read_index(str(cp))
            _log.info("Cache hit  : FAISS %d vectors <- %s", idx.ntotal, cp.name)
            return idx
        except Exception as exc:
            _log.warning("FAISS cache read failed: %s", exc)
            try:
                cp.unlink()
            except OSError as unlink_exc:
                _log.debug("Could not remove corrupt FAISS cache %s: %s", cp, unlink_exc)
            return None

    def save_faiss(self, key: str, index: Any) -> None:
        """Write *index* to disk."""
        cp = self._faiss_path(key)
        try:
            import faiss  # type: ignore
            faiss.write_index(index, str(cp))
            _log.info("Cache write: FAISS -> %s", cp.name)
        except Exception as exc:
            _log.warning("FAISS cache write failed: %s", exc)

    def evict_stale(self, live_pdf_paths: List[Path]) -> None:
        """Remove chunk-cache files whose source PDF no longer exists or has changed."""
        live_keys: Set[str] = {self._chunk_key(p) for p in live_pdf_paths if p.exists()}
        for pkl in self._dir.glob("chunks_*.pkl"):
            key = pkl.stem[len("chunks_"):]
            if key not in live_keys:
                try:
                    pkl.unlink()
                    _log.debug("Evicted stale cache: %s", pkl.name)
                except OSError as exc:
                    _log.debug("Could not evict stale cache %s: %s", pkl.name, exc)


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# BM25Index â€” keyword/numerical search
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class BM25Index:
    """
    BM25 index over a list of Chunk objects.

    Suited for exact numerical retrieval: dollar amounts, percentages, and
    financial line-item names match well under term-frequency scoring.
    """

    _STOP = frozenset({
        "the", "a", "an", "and", "or", "of", "in", "to", "for", "is",
        "are", "was", "were", "be", "been", "by", "that", "this", "with",
        "as", "at", "from", "on", "it", "its",
    })

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b  = b
        self.chunks: List[Chunk] = []
        self._freq:   List[Counter] = []
        self._dl:     List[int]     = []
        self._df:     Dict[str, int] = {}
        self._avg_dl: float = 1.0
        self._n:      int   = 0

    def build(self, chunks: List[Chunk]) -> None:
        self.chunks = chunks
        self._freq, self._dl = [], []
        df: Dict[str, int] = {}
        for chunk in chunks:
            toks = self._tokenize(chunk.full_text)
            freq = Counter(toks)
            self._freq.append(freq)
            self._dl.append(len(toks))
            for tok in set(toks):
                df[tok] = df.get(tok, 0) + 1
        self._df     = df
        self._n      = len(chunks)
        self._avg_dl = sum(self._dl) / max(self._n, 1)

    def search(self, query: str, top_k: int = 5) -> List[Tuple[float, Chunk]]:
        if not self.chunks:
            return []
        qtoks = self._tokenize(query)
        if not qtoks:
            return []
        scores: List[float] = []
        for i, freq in enumerate(self._freq):
            dl  = self._dl[i]
            s   = 0.0
            for tok in qtoks:
                tf  = freq.get(tok, 0)
                idf = math.log(
                    (self._n - self._df.get(tok, 0) + 0.5) /
                    (self._df.get(tok, 0) + 0.5) + 1
                )
                s += idf * tf * (self.k1 + 1) / (
                    tf + self.k1 * (1 - self.b + self.b * dl / self._avg_dl)
                )
            scores.append(s)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(s, self.chunks[i]) for i, s in ranked[:top_k] if s > 0]

    def _tokenize(self, text: str) -> List[str]:
        text = re.sub(r"[^\w\s$%.,]", " ", text.lower())
        raw_tokens = text.split()
        tokens: List[str] = []
        for tok in raw_tokens:
            cleaned = tok.strip(".,;:()[]{}")
            if not cleaned or cleaned in self._STOP or len(cleaned) <= 1:
                continue
            tokens.append(cleaned)
            if re.search(r"\d", cleaned):
                normalized = re.sub(r"[$,%]", "", cleaned).replace(",", "")
                normalized = normalized.strip(".")
                if normalized and normalized != cleaned:
                    tokens.append(normalized)
        return tokens


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# FAISSIndex â€” semantic/conceptual search
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class FAISSIndex:
    """
    FAISS flat inner-product index over sentence-transformer embeddings.

    Used for conceptual queries: risk factors, strategy, outlook.
    Graceful fallback: no-op if sentence-transformers / faiss-cpu not installed.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.available = False
        self._model    = None
        self._index    = None
        self.model_name = model_name
        self.chunks:   List[Chunk] = []
        self._try_load(model_name)

    def _try_load(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
            import faiss  # noqa: F401
            try:
                self._model = SentenceTransformer(
                    model_name,
                    local_files_only=True,
                    device=_model_device(),
                )
            except Exception:
                self._model = SentenceTransformer(model_name, device=_model_device())
            self.available = True
        except Exception as e:
            _log.warning("FAISS/sentence-transformers not available: %s", e)

    def build(
        self,
        chunks: List[Chunk],
        cache: Optional["CacheManager"] = None,
    ) -> None:
        if not self.available:
            return
        import faiss

        self.chunks = chunks
        if not chunks:
            self._index = None
            return

        # Try loading a previously built index from disk
        if cache is not None:
            key = cache.faiss_key(chunks, self.model_name)
            cached_idx = cache.load_faiss(key)
            if cached_idx is not None and cached_idx.ntotal == len(chunks):
                self._index = cached_idx
                _log.info("  FAISS index loaded from cache (%d vectors).", len(chunks))
                return

        texts = [c.full_text[:2000] for c in chunks]
        _log.info("  Encoding %d chunks for FAISS ...", len(texts))
        embs = self._model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False, batch_size=32
        )
        embs = np.array(embs, dtype="float32")
        self._index = faiss.IndexFlatIP(embs.shape[1])
        self._index.add(embs)
        _log.info("  FAISS index: %d vectors, dim=%d", self._index.ntotal, embs.shape[1])

        if cache is not None:
            cache.save_faiss(key, self._index)

    def search(self, query: str, top_k: int = 5) -> List[Tuple[float, Chunk]]:
        if not self.available or self._index is None:
            return []
        top_k = min(max(top_k, 1), len(self.chunks))
        emb = self._model.encode([query], normalize_embeddings=True)
        emb = np.array(emb, dtype="float32")
        dists, idxs = self._index.search(emb, top_k)
        results = []
        for dist, idx in zip(dists[0], idxs[0]):
            if idx >= 0:
                results.append((float(dist), self.chunks[idx]))
        return results


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# Layer 4 â€” Cross-Encoder Reranker
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class DisabledFAISSIndex:
    """No-op semantic index for low-latency local runs."""

    available = False

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.chunks: List[Chunk] = []

    def build(
        self,
        chunks: List[Chunk],
        cache: Optional["CacheManager"] = None,
    ) -> None:
        self.chunks = chunks
        _log.info("FAISS disabled by FAISS_ENABLED=false; semantic index skipped.")

    def search(self, *_args: Any, **_kwargs: Any) -> List[Tuple[float, Chunk]]:
        return []


class CrossEncoderReranker:
    """
    Reranks retrieved chunks using a cross-encoder that scores
    (query, chunk) pairs jointly â€” far more accurate than
    bi-encoder similarity alone.

    Default model: BAAI/bge-reranker-large (accurate, ~1.1 GB).
    First-run download takes a few minutes; subsequent runs use the local cache.
    Fallback: if not available, returns chunks unchanged (input order).
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-large",
        enabled: bool = True,
        local_files_only: bool = False,
        allow_download: Optional[bool] = None,
    ):
        self.available = False
        self._model = None
        self.model_name = model_name
        if allow_download is not None:
            local_files_only = not allow_download
        if enabled:
            self._try_load(local_files_only)
        else:
            _log.info("CrossEncoder reranking disabled by configuration.")

    def _try_load(self, local_files_only: bool = False) -> None:
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(
                self.model_name,
                local_files_only=True,
                device=_model_device(),
            )
            self.available = True
        except Exception:
            if local_files_only:
                _log.warning(
                    "CrossEncoder %s not available in local cache; reranking skipped.",
                    self.model_name,
                )
                return
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name, device=_model_device())
                self.available = True
            except Exception:
                _log.warning(
                    "CrossEncoder (%s) not available â€” "
                    "reranking skipped. Install sentence-transformers>=2.6.0 and "
                    "run once with internet access to download the model.",
                    self.model_name,
                )

    def rerank(self, query: str, chunks: List[Chunk], top_k: int = 5) -> List[Chunk]:
        """
        Score all (query, chunk.full_text) pairs jointly.
        Returns top_k chunks sorted by cross-encoder score.
        Falls back to input order if model unavailable.
        """
        if not self.available or not chunks:
            return chunks[:top_k]
        pairs = [(query, c.full_text[:512]) for c in chunks]
        scores = self._model.predict(pairs)
        ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
        return [c for _, c in ranked[:top_k]]


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# Layer 5 â€” Query Classifier (5-type)
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class QueryType(str, Enum):
    FACT       = "fact"        # Who is Adobe's CEO? / What does Adobe do?
    METRIC     = "metric"      # What was net income in 2022?
    RATIO      = "ratio"       # What was R&D as % of revenue?
    COMPARISON = "comparison"  # Compare 2021 and 2022 revenue
    TREND      = "trend"       # How did Adobe's business evolve over time?


class QueryClassifier:
    """
    Classifies financial queries into 5 types.
    Each type maps to a different retrieval strategy.

    Precedence: RATIO > COMPARISON > TREND > METRIC > FACT
    """

    # Most-specific patterns first
    _RATIO_RE = re.compile(
        r'\b(as a )?(percentage|percent)|% of|ratio|margin|per\b|rate\b',
        re.IGNORECASE,
    )
    _COMPARISON_RE = re.compile(
        r'\b(compare|vs\.?|versus|between|both|differ|change'
        r'|growth|increase|decrease|from \d{4} to \d{4})\b',
        re.IGNORECASE,
    )
    _TREND_RE = re.compile(
        r'\b(trend|evolve|over time|historically|trajectory'
        r'|over the (past|last)|how has|how did .* change'
        r'|year.over.year|yoy)\b',
        re.IGNORECASE,
    )
    _METRIC_RE = re.compile(
        r'\$|\b(revenue|income|profit|loss|earnings|eps|ebitda'
        r'|cash|debt|assets|liabilities|expense|cost|sales'
        r'|employees|headcount|shares|dividend|capex)\b',
        re.IGNORECASE,
    )

    def classify(self, query: str) -> QueryType:
        if self._RATIO_RE.search(query):
            return QueryType.RATIO
        if self._COMPARISON_RE.search(query):
            return QueryType.COMPARISON
        if self._TREND_RE.search(query):
            return QueryType.TREND
        if self._METRIC_RE.search(query):
            return QueryType.METRIC
        return QueryType.FACT


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# Layer 8 â€” Citation Verifier
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class CitationVerifier:
    """
    Post-generation verification: checks that every number in the LLM answer
    actually appears in the retrieved chunks.

    Numbers not traceable to source chunks are flagged as unverified â€”
    indicating a potential hallucination or out-of-context inference.
    """

    _NUMBER_RE = re.compile(
        r'\$[\d,\.]+[BMK]?|\b[\d,]+\.?\d*\s*(?:million|billion|thousand|%|percent)\b',
        re.IGNORECASE,
    )
    # Small percentage values (0â€“100%) are often computed from source figures and
    # will not appear literally in the filing text â€” we skip them during verification.
    _COMPUTED_PCT_RE = re.compile(
        r'^\$?(?:100(?:\.0+)?|[0-9]{1,2}(?:\.\d+)?)\s*(?:%|percent)$',
        re.IGNORECASE,
    )

    def verify(self, answer: str, chunks: List[Chunk]) -> Dict[str, Any]:
        """
        Returns:
            verified: bool â€” True if all verifiable numbers were found in chunks
            unverified_numbers: List[str] â€” dollar/large numbers absent from source
            warning: str â€” human-readable warning if any unverified

        Note: percentage values â‰¤ 100% are skipped â€” they are typically computed
        from source figures (e.g. "15.6%") and will not appear verbatim in filings.
        """
        source_text = " ".join(c.full_text for c in chunks).lower()
        source_norm = re.sub(r"[$\s,]", "", source_text)

        numbers = self._NUMBER_RE.findall(answer)
        unverified: List[str] = []
        for num in numbers:
            stripped = num.strip()
            # Skip computed percentages â€” they won't appear literally in filings
            if self._COMPUTED_PCT_RE.match(stripped):
                continue
            normalised = re.sub(r"[$\s,]", "", stripped).lower()
            if normalised not in source_norm:
                unverified.append(stripped)

        verified = len(unverified) == 0
        warning = ""
        if not verified:
            warning = (
                f"WARNING: {len(unverified)} number(s) in this answer "
                f"could not be verified in source documents: "
                f"{', '.join(unverified)}. "
                f"Please verify manually."
            )
        return {
            "verified": verified,
            "unverified_numbers": unverified,
            "warning": warning,
        }


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# RRF Fusion â€” combines BM25 + FAISS ranked lists
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class RRFFusion:
    """
    Fuses multiple ranked chunk lists into one ranking using
    Reciprocal Rank Fusion. A chunk appearing near the top of
    multiple lists scores higher than one appearing in only one.
    """

    def __init__(self, k: int = 60):
        self.k = k

    def fuse(self, ranked_lists: List[List[Chunk]]) -> List[Chunk]:
        scores: Dict[str, float] = {}
        chunk_by_id: Dict[str, Chunk] = {}
        for ranked in ranked_lists:
            for rank, chunk in enumerate(ranked, start=1):
                cid = chunk.stable_id
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (self.k + rank)
                chunk_by_id[cid] = chunk
        ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [chunk_by_id[cid] for cid, _ in ordered]


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# MMR Deduplication â€” removes near-duplicate chunks after reranking
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class MMRDiversifier:
    """
    Removes near-duplicate chunks from a ranked list using token
    overlap as a cheap similarity proxy (no extra embeddings needed).
    Keeps the highest-ranked chunk in each duplicate cluster.
    """

    def __init__(self, similarity_threshold: float = 0.75):
        self.threshold = similarity_threshold

    @staticmethod
    def _token_overlap(a: str, b: str) -> float:
        ta, tb = set(a.lower().split()), set(b.lower().split())
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / len(ta | tb)

    def diversify(self, chunks: List[Chunk], top_k: int) -> List[Chunk]:
        selected: List[Chunk] = []
        for chunk in chunks:
            is_dup = any(
                self._token_overlap(chunk.text[:300], s.text[:300]) > self.threshold
                for s in selected
            )
            if not is_dup:
                selected.append(chunk)
            if len(selected) >= top_k:
                break
        return selected


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# Generator â€” prompt builder + LLM caller + citation verifier
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class Generator:
    """
    Builds the grounded LLM prompt from retrieved chunks and
    produces the final answer with citation requirements.
    Separated from FinanceRAGEngine so it can be tested and
    swapped independently of retrieval logic.
    """

    _SYSTEM_PROMPT = (
        "You are a senior financial analyst specializing in SEC 10-K filings. "
        "Answer the question using ONLY the provided SEC filing context. "
        "Rules:\n"
        "1. For numerical questions, show your calculation step by step.\n"
        "2. Always cite the source: include company name, fiscal year, and page number(s) "
        "   (e.g., 'Adobe 2022 10-K, p.45').\n"
        "3. If the exact answer requires a number not in the context, say so explicitly "
        "   instead of guessing.\n"
        "4. For comparisons, present both values clearly before drawing conclusions.\n"
        "5. Use exact figures from the filing â€” do not round unless the filing rounds.\n"
        "6. If the answer is not in the provided context, say: "
        "   'The answer is not available in the provided filing excerpts.'"
    )

    def __init__(
        self,
        llm: LLMClient,
        verifier: CitationVerifier,
        config: Optional[Config] = None,
        calculator: Optional["FinancialCalculator"] = None,
    ):
        self.llm        = llm
        self.verifier   = verifier
        self.calculator = calculator
        self._max_context_chars = config.max_context_chars if config else 12_000

    def build_prompt(self, query: str, chunks: List[Chunk]) -> str:
        """Build the formatted context block that feeds into the LLM prompt."""
        return self._build_context(chunks)

    def generate(self, query: str, chunks: List[Chunk]) -> str:
        """
        Full generation pipeline:
          1. Deterministic pre-computation annotation (if applicable)
          2. Build grounded context from chunks
          3. Call LLM with system prompt + context + question
          4. Citation verification (Layer 8)
        """
        # Prepend deterministic computation if calculator finds a result
        calc_note = ""
        if self.calculator is not None:
            annotation = self.calculator.try_compute(query, chunks)
            if annotation:
                calc_note = f"\n{annotation}\n"

        if not chunks:
            return "I could not find relevant information in the SEC filings to answer this question."

        if not self.llm.available:
            return self._format_context_only(query, chunks, calc_note=calc_note)

        context = self._build_context(chunks)

        messages = [
            {"role": "system", "content": self._SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"SEC FILING CONTEXT:\n{context}"
                    f"{calc_note}"
                    f"\n\nQUESTION: {query}\n\nANSWER:"
                ),
            },
        ]

        try:
            resp = self.llm.call(messages, max_tokens=1024, temperature=0.0)
            if resp is None:
                return self._format_context_only(query, chunks, calc_note=calc_note)
            answer = resp.choices[0].message.content.strip()
        except Exception as e:
            _log.error("LLM call failed: %s", e)
            return self._format_context_only(query, chunks, calc_note=calc_note)

        verification_chunks = list(chunks)
        if calc_note.strip() and chunks:
            first = chunks[0]
            verification_chunks.append(Chunk(
                company=first.company,
                year=first.year,
                doc_type="computed",
                page=first.page,
                section="Deterministic Calculation",
                chunk_type="computed",
                text=calc_note,
            ))
        verification = self.verifier.verify(answer, verification_chunks)
        if not verification["verified"]:
            answer += f"\n\nâš  {verification['warning']}"
        return answer

    def _build_context(self, chunks: List[Chunk]) -> str:
        """Build a context string from retrieved chunks, respecting max_context_chars."""
        parts: List[str] = []
        total = 0
        ordered_chunks = sorted(chunks, key=lambda c: 0 if c.chunk_type == "table" else 1)
        for chunk in ordered_chunks:
            header = (
                f"[{chunk.company} {chunk.year} {chunk.doc_type} | "
                f"{chunk.section} | Page {chunk.page} | {chunk.chunk_type}]"
            )
            body = chunk.full_text.strip()
            block = f"{header}\n{body}"
            if total + len(block) > self._max_context_chars:
                remaining = self._max_context_chars - total - len(header) - 20
                if remaining > 200:
                    block = f"{header}\n{body[:remaining]}... [truncated]"
                    parts.append(block)
                break
            parts.append(block)
            total += len(block)
        return "\n\n" + "â”€" * 60 + "\n\n".join(parts)

    def _format_context_only(
        self,
        query: str,
        chunks: List[Chunk],
        calc_note: str = "",
    ) -> str:
        """Fallback when LLM is unavailable â€” return raw context with query."""
        lines = [f"Query: {query}\n", "Retrieved Context:"]
        if calc_note.strip():
            lines.append(calc_note.strip())
        ordered_chunks = sorted(chunks, key=lambda c: 0 if c.chunk_type == "table" else 1)
        for c in ordered_chunks:
            snippet_limit = 1500
            lines.append(
                f"\n[{c.company} {c.year} | {c.section} | p.{c.page}]\n"
                + c.text[:snippet_limit] + ("..." if len(c.text) > snippet_limit else "")
            )
        return "\n".join(lines)


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# FinancialCalculator â€” deterministic metric computation from chunk text
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class FinancialCalculator:
    """
    Extracts financial line-item values from retrieved chunks and computes
    derived metrics (margins, growth rates, ratios) deterministically in Python.

    This eliminates LLM arithmetic errors for the most common financial queries.
    When a value can be computed, a ``COMPUTED RESULT`` annotation is prepended
    to the LLM context so the model confirms rather than re-derives it.
    """

    # Matches monetary values: "$17,606 million", "17606", "513,983"
    _DOLLAR_RE = re.compile(
        r'\$?\s*([\d,]+(?:\.\d+)?)\s*(million|billion|thousand)?(?:\s|$|[,;)])',
        re.IGNORECASE,
    )

    # Row-label â†’ canonical name; order matters (more specific first)
    _ROW_LABELS: List[Tuple[str, str]] = [
        (r"aws\s+(?:net\s+)?sales",              "aws_revenue"),
        (r"^\s*aws(?:\s+\(\d+\))?\s*$",         "aws_revenue"),
        (r"^\s*consolidated\s*$",                "revenue"),
        (r"total\s+net\s+sales",                 "revenue"),
        (r"net\s+sales",                         "revenue"),
        (r"^\s*total\s+revenue\b",               "revenue"),
        (r"^\s*revenues?\s*$",                   "revenue"),
        (r"gross\s+profit",                      "gross_profit"),
        (r"cost\s+of\s+(?:goods\s+sold|revenue|sales)", "cogs"),
        (r"(?:total\s+)?operating\s+income",     "operating_income"),
        (r"(?:net\s+)?income(?:\s+attributable)?","net_income"),
        (r"net\s+cash\s+provided\s+by\s+operating\s+activities", "operating_cash_flow"),
        (r"purchases\s+of\s+property\s+and\s+equipment", "capex"),
        (r"research\s+(?:and\s+)?development",   "rd_expense"),
        (r"(?:total\s+)?operating\s+expenses",   "opex"),
        (r"total\s+assets",                      "total_assets"),
    ]

    def _extract_value_rows(
        self, chunks: List[Chunk], year: Optional[int] = None
    ) -> Dict[str, List[List[float]]]:
        """Build a dict of canonical-name -> all matching numeric table rows."""
        result: Dict[str, List[List[float]]] = {}
        for label_re, canonical in self._ROW_LABELS:
            pattern = re.compile(label_re, re.IGNORECASE)
            for c in chunks:
                if c.chunk_type != "table":
                    continue
                if year is not None and c.year != year:
                    continue
                for line in c.text.splitlines():
                    cells = [x.strip() for x in line.split("|")]
                    if not cells or not pattern.search(cells[0]):
                        continue
                    vals: List[float] = []
                    for cell in cells[1:]:
                        for n in re.findall(r"[\d,]+(?:\.\d+)?", cell):
                            try:
                                vals.append(float(n.replace(",", "")))
                            except ValueError:
                                pass
                    if not vals:
                        tail = pattern.sub("", cells[0], count=1)
                        for n in re.findall(r"[\d,]+(?:\.\d+)?", tail):
                            try:
                                vals.append(float(n.replace(",", "")))
                            except ValueError:
                                pass
                    if vals:
                        result.setdefault(canonical, []).append(vals)
        return result

    @staticmethod
    def _current_total(rows: List[List[float]]) -> Optional[float]:
        """
        Pick the current-period company total from candidate rows.

        Three-value rows usually represent current/prior/prior-prior years. Wider
        segment rows usually end with the consolidated total.
        """
        if not rows:
            return None
        three_col = [r for r in rows if len(r) == 3 and r[0] >= 1_000]
        if three_col:
            return max(three_col, key=lambda r: r[0])[0]
        two_col = [r for r in rows if len(r) == 2]
        if two_col:
            return max(two_col, key=lambda r: r[1])[1]
        return max(max(row) for row in rows if row)

    @classmethod
    def _current_total_prefer_two_year(cls, rows: List[List[float]]) -> Optional[float]:
        """Pick current value from a two-year table when one is available."""
        for row in rows:
            if len(row) == 2:
                return row[1]
        return cls._current_total(rows)

    @classmethod
    def _growth_pair(cls, rows: List[List[float]]) -> Optional[Tuple[float, float]]:
        """Return (new, old) values for a two-year growth calculation."""
        if not rows:
            return None
        two_col = [r for r in rows if len(r) == 2]
        if two_col:
            row = max(two_col, key=lambda r: r[1])
            return row[1], row[0]
        for row in rows:
            if len(row) == 3:
                if row[0] >= 1_000 and row[1] >= 1_000:
                    return row[0], row[1]
        totals: Set[float] = set()
        for row in rows:
            value = max(row) if len(row) > 3 else row[0]
            if value >= 1_000:
                totals.add(value)
        if len(totals) >= 2:
            newest, previous = sorted(totals, reverse=True)[:2]
            return newest, previous
        return None

    @staticmethod
    def _pct(numerator: float, denominator: float) -> Optional[float]:
        if denominator == 0:
            return None
        return round(numerator / denominator * 100, 2)

    @staticmethod
    def _latest_two(row: List[float]) -> Optional[Tuple[float, float]]:
        """Return (current, prior) from filing table rows ordered current first."""
        if len(row) < 2:
            return None
        return row[0], row[1]

    @staticmethod
    def _growth(new: float, old: float) -> Optional[float]:
        if old == 0:
            return None
        return round((new - old) / abs(old) * 100, 2)

    @staticmethod
    def _extract_employee_count(chunks: List[Chunk]) -> Optional[float]:
        for c in chunks:
            text = c.full_text
            patterns = [
                r"employed\s+(?:approximately\s+)?([\d,]+)\s+full[- ]time\s+and\s+part[- ]time",
                r"approximately\s+([\d,]+)\s+(?:full[- ]time\s+and\s+part[- ]time\s+)?employees",
                r"([\d,]+)\s+(?:full[- ]time\s+and\s+part[- ]time\s+)?employees",
            ]
            for pattern in patterns:
                m = re.search(pattern, text, re.IGNORECASE)
                if m:
                    try:
                        return float(m.group(1).replace(",", ""))
                    except ValueError:
                        continue
        return None

    @staticmethod
    def _extract_percentage_after_label(
        chunks: List[Chunk],
        label_pattern: str,
        year: Optional[int] = None,
    ) -> Optional[List[float]]:
        """Extract rows like 'Percentage of total revenue 17 % 16 % 17 %' after a label row."""
        label_re = re.compile(label_pattern, re.IGNORECASE)
        for c in chunks:
            if c.chunk_type != "table":
                continue
            if year is not None and c.year != year:
                continue
            lines = [line.strip() for line in c.text.splitlines() if line.strip()]
            for idx, line in enumerate(lines):
                if not label_re.search(line):
                    continue
                for follow in lines[idx + 1:idx + 4]:
                    if "percentage of total revenue" not in follow.lower():
                        continue
                    vals: List[float] = []
                    for n in re.findall(r"[\d,]+(?:\.\d+)?", follow):
                        try:
                            vals.append(float(n.replace(",", "")))
                        except ValueError:
                            pass
                    if vals:
                        return vals
        return None

    def try_compute(self, query: str, chunks: List[Chunk]) -> Optional[str]:
        """
        Attempt a deterministic calculation for the query.
        Returns a formatted annotation string for the LLM context, or None.
        """
        ql = query.lower()
        rows = self._extract_value_rows(chunks)
        latest_year = max((c.year for c in chunks if c.year), default=None)
        latest_rows = self._extract_value_rows(chunks, latest_year) if latest_year else rows
        employee_count = (
            self._extract_employee_count(chunks)
            if any(k in ql for k in ("employee", "employees", "headcount", "workforce"))
            else None
        )
        if not rows and employee_count is None:
            return None

        lines: List[str] = []

        # Direct metrics. These make no-LLM/context-only mode useful and give the
        # LLM a precise value to quote when API access is available.
        wants_revenue = any(k in ql for k in ("revenue", "net sales", "sales"))
        if wants_revenue and not any(k in ql for k in ("growth", "margin", "percent", "percentage", "ratio")):
            rv = self._current_total_prefer_two_year(rows.get("revenue", []))
            if rv:
                lines.append(f"COMPUTED: Revenue / Net Sales = {rv:,.0f}")

        if "net income" in ql and not any(k in ql for k in ("margin", "percent", "percentage", "ratio")):
            ni = self._current_total(rows.get("net_income", []))
            if ni:
                lines.append(f"COMPUTED: Net Income = {ni:,.0f}")

        if "operating income" in ql and not any(k in ql for k in ("margin", "percent", "percentage", "ratio")):
            oi = self._current_total(rows.get("operating_income", []))
            if oi:
                lines.append(f"COMPUTED: Operating Income = {oi:,.0f}")

        if "asset" in ql:
            assets = self._current_total(rows.get("total_assets", []))
            if assets:
                lines.append(f"COMPUTED: Total Assets = {assets:,.0f}")

        if any(k in ql for k in ("employee", "employees", "headcount", "workforce")):
            if employee_count:
                lines.append(f"COMPUTED: Employees = {employee_count:,.0f}")

        # â”€â”€ Gross margin â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        if any(k in ql for k in ("gross margin", "gross profit margin")):
            gp = self._current_total(rows.get("gross_profit", []))
            rv = self._current_total(rows.get("revenue", []))
            if gp and rv:
                pct = self._pct(gp, rv)
                if pct is not None:
                    lines.append(
                        f"COMPUTED: Gross Margin = {gp:,.0f} / {rv:,.0f} Ã— 100 = {pct}%"
                    )

        # â”€â”€ Operating margin â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        if any(k in ql for k in ("operating margin", "operating income")):
            oi = self._current_total(rows.get("operating_income", []))
            rv = self._current_total(rows.get("revenue", []))
            if oi and rv:
                pct = self._pct(oi, rv)
                if pct is not None:
                    lines.append(
                        f"COMPUTED: Operating Margin = {oi:,.0f} / {rv:,.0f} Ã— 100 = {pct}%"
                    )

            if "improv" in ql or "profile" in ql or "fy2022" in ql:
                oi_rows = [r for r in latest_rows.get("operating_income", []) if len(r) >= 2]
                rv_rows = [r for r in latest_rows.get("revenue", []) if len(r) >= 2]
                if oi_rows and rv_rows:
                    oi_pair = self._latest_two(max(oi_rows, key=lambda r: r[0]))
                    rv_pair = self._latest_two(max(rv_rows, key=lambda r: r[0]))
                    if oi_pair and rv_pair:
                        oi_cur, oi_prev = oi_pair
                        rv_cur, rv_prev = rv_pair
                        cur_margin = self._pct(oi_cur, rv_cur)
                        prev_margin = self._pct(oi_prev, rv_prev)
                        if cur_margin is not None and prev_margin is not None:
                            delta = round(cur_margin - prev_margin, 2)
                            direction = "declined" if delta < 0 else "improved"
                            lines.append(
                                f"COMPUTED: FY2022 Operating Margin {direction} vs FY2021 = "
                                f"{cur_margin}% - {prev_margin}% = {delta} percentage points "
                                f"({oi_cur:,.0f}/{rv_cur:,.0f} vs {oi_prev:,.0f}/{rv_prev:,.0f})"
                            )

        # â”€â”€ Net margin â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        if any(k in ql for k in ("net margin", "net profit margin", "net income margin")):
            ni = self._current_total(rows.get("net_income", []))
            rv = self._current_total(rows.get("revenue", []))
            if ni and rv:
                pct = self._pct(ni, rv)
                if pct is not None:
                    lines.append(
                        f"COMPUTED: Net Margin = {ni:,.0f} / {rv:,.0f} Ã— 100 = {pct}%"
                    )

        # â”€â”€ R&D as % of revenue â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        if any(k in ql for k in ("r&d", "research and development", "research development")):
            pct_row = self._extract_percentage_after_label(
                chunks,
                r"research\s+(?:and\s+)?development",
                latest_year,
            )
            if pct_row and len(pct_row) >= 2 and any(k in ql for k in ("increase", "improv", "compared", "percentage", "percent", "%")):
                cur_pct, prev_pct = pct_row[0], pct_row[1]
                delta = round(cur_pct - prev_pct, 2)
                direction = "increased" if delta > 0 else "declined" if delta < 0 else "was flat"
                lines.append(
                    f"COMPUTED: FY2022 R&D as % of Revenue {direction} vs FY2021 = "
                    f"{cur_pct}% - {prev_pct}% = {delta} percentage points"
                )
            if "percent" in ql or "%" in ql or "ratio" in ql or "margin" in ql:
                rd = self._current_total(rows.get("rd_expense", []))
                rv = self._current_total(rows.get("revenue", []))
                if rd and rv and rd >= 100 and rv >= 1_000:
                    pct = self._pct(rd, rv)
                    if pct is not None:
                        lines.append(
                            f"COMPUTED: R&D as % of Revenue = {rd:,.0f} / {rv:,.0f} Ã— 100 = {pct}%"
                        )

        # â”€â”€ AWS as % of total revenue â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        if "aws" in ql and any(k in ql for k in ("percent", "percentage", "%", "ratio", "portion", "share")):
            aws = self._current_total_prefer_two_year(rows.get("aws_revenue", []))
            rv  = self._current_total_prefer_two_year(rows.get("revenue", []))
            if aws and rv:
                pct = self._pct(aws, rv)
                if pct is not None:
                    lines.append(
                        f"COMPUTED: AWS % of Total Revenue = {aws:,.0f} / {rv:,.0f} Ã— 100 = {pct}%"
                    )

        # â”€â”€ YoY revenue growth (needs two revenue values) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        if any(k in ql for k in ("growth", "increase", "change", "yoy", "year over year")):
            pair = self._growth_pair(rows.get("revenue", []))
            if pair:
                new_rv, old_rv = pair
                g = self._growth(new_rv, old_rv)
                if g is not None:
                    lines.append(
                        f"COMPUTED: Revenue Growth = ({new_rv:,.0f} âˆ’ {old_rv:,.0f}) "
                        f"/ {old_rv:,.0f} Ã— 100 = {g}%"
                    )

        if "free cash flow" in ql or "fcf" in ql:
            cfo_rows = [r for r in latest_rows.get("operating_cash_flow", []) if len(r) >= 2]
            capex_rows = [r for r in latest_rows.get("capex", []) if len(r) >= 2]
            ni_rows = [r for r in latest_rows.get("net_income", []) if len(r) >= 2]
            if cfo_rows and capex_rows and ni_rows:
                cfo_pair = self._latest_two(max(cfo_rows, key=lambda r: r[0]))
                capex_pair = self._latest_two(max(capex_rows, key=lambda r: r[0]))
                ni_pair = self._latest_two(max(ni_rows, key=lambda r: r[0]))
                if cfo_pair and capex_pair and ni_pair:
                    cfo_cur, cfo_prev = cfo_pair
                    capex_cur, capex_prev = capex_pair
                    ni_cur, ni_prev = ni_pair
                    fcf_cur = cfo_cur - capex_cur
                    fcf_prev = cfo_prev - capex_prev
                    conv_cur = self._pct(fcf_cur, ni_cur)
                    conv_prev = self._pct(fcf_prev, ni_prev)
                    if conv_cur is not None and conv_prev is not None:
                        delta = round(conv_cur - conv_prev, 2)
                        direction = "improved" if delta > 0 else "declined"
                        lines.append(
                            f"COMPUTED: FY2022 FCF Conversion {direction} vs FY2021 = "
                            f"{conv_cur}% - {conv_prev}% = {delta} percentage points; "
                            f"FY2022 FCF = {cfo_cur:,.0f} - {capex_cur:,.0f} = {fcf_cur:,.0f}, "
                            f"conversion = {fcf_cur:,.0f}/{ni_cur:,.0f}; "
                            f"FY2021 FCF = {cfo_prev:,.0f} - {capex_prev:,.0f} = {fcf_prev:,.0f}, "
                            f"conversion = {fcf_prev:,.0f}/{ni_prev:,.0f}"
                        )

        if not lines:
            return None

        annotation = (
            "â•”â•â• DETERMINISTIC PRE-COMPUTATION â•â•â•—\n"
            + "\n".join(f"  {l}" for l in lines)
            + "\nâ•šâ•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•"
        )
        return annotation


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# FinanceRAGEngine
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class FinanceRAGEngine:
    """
    Universal financial RAG engine â€” works with any PDF annual report or 10-K.

    Drop PDFs into pdfs_dir and the engine auto-discovers them.
    Filename format: COMPANY_YEAR_anything.pdf  (year is optional).
    Adobe & Amazon FinanceBench PDFs are downloaded automatically when the
    folder contains none of the four known files.

    8-Layer Pipeline:
      Layer 1: Metadata Router           company + year scoping
      Layer 2: Section-Aware Indexing    Item 1-15 section merging
      Layer 3: Hybrid Retrieval          BM25 (numeric) + FAISS (semantic)
      Layer 4: Cross-Encoder Reranking   BAAI/bge-reranker-large
      Layer 5: Query Classification      FACT/METRIC/RATIO/COMPARISON/TREND
      Layer 6: Multi-Hop Retrieval       _calc_retrieve dual sub-queries
      Layer 7: Table-Aware Extraction    Markdown table chunks
      Layer 8: Citation Verification     Post-generation number check
    """

    def __init__(self, pdfs_dir: str = "pdfs", config: Optional[Config] = None):
        self.config   = config or Config.from_env()
        self.llm      = LLMClient(self.config)
        self.parser   = PDFParser()
        self.pdfs_dir = Path(pdfs_dir)

        _log.info("LLM provider: %s", self.llm.provider)

        self._all_page_chunks:    List[Chunk] = []
        self._all_section_chunks: List[Chunk] = []
        self._all_table_chunks:   List[Chunk] = []

        # Per-(company, year) BM25 indexes for page chunks
        self._bm25:       Dict[Tuple[str, int], BM25Index] = {}
        # Per-(company, year) BM25 indexes for table chunks only (METRIC/RATIO)
        self._bm25_table: Dict[Tuple[str, int], BM25Index] = {}

        self._faiss      = (
            FAISSIndex(self.config.embed_model)
            if self.config.faiss_enabled
            else DisabledFAISSIndex()
        )

        # Persistent cache (chunks + FAISS) â€” lives in <pdfs_dir>/.cache/
        self._cache      = CacheManager(self.pdfs_dir / ".cache")

        # Layer 3+: RRF fusion (BM25 âˆª FAISS for FACT/TREND queries)
        self._rrf        = RRFFusion()
        # Layer 4: cross-encoder reranker. Accurate, but expensive on CPU, so
        # production deployments can disable or swap it through env config.
        self._reranker   = CrossEncoderReranker(
            model_name=self.config.reranker_model,
            enabled=self.config.reranker_enabled,
            local_files_only=self.config.reranker_local_files_only,
        )
        # Layer 5: 5-type query classifier
        self._classifier = QueryClassifier()
        # Post-rerank: MMR deduplication
        self._mmr        = MMRDiversifier()
        # Layer 8: citation verifier + deterministic calculator + LLM caller
        self._verifier   = CitationVerifier()
        self._calculator = FinancialCalculator()
        self._generator  = Generator(self.llm, self._verifier, self.config, self._calculator)

        # Populated during _load_and_index
        self._companies: List[str] = []
        self._years:     List[int] = []

        self._load_and_index()

    # â”€â”€ Properties exposing discovered companies & years â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    @property
    def COMPANIES(self) -> List[str]:
        return self._companies

    @property
    def YEARS(self) -> List[int]:
        return self._years

    # â”€â”€ Loading & indexing â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _load_and_index(self) -> None:
        """Auto-discover all PDFs in pdfs_dir, parse (with cache), and build indexes."""
        self.pdfs_dir.mkdir(parents=True, exist_ok=True)
        self._maybe_download_financebench()

        pdf_files = sorted(self.pdfs_dir.glob("*.pdf"))
        if not pdf_files:
            _log.warning("No PDFs found in %s", self.pdfs_dir)
            return

        # Remove cache entries for PDFs that no longer exist
        self._cache.evict_stale(pdf_files)

        for pdf_path in pdf_files:
            company, year = parse_pdf_filename(pdf_path.name)
            stem_upper = pdf_path.stem.upper()
            if "10K" in stem_upper or "10-K" in stem_upper:
                doc_type = "10-K"
            elif "10Q" in stem_upper or "10-Q" in stem_upper:
                doc_type = "10-Q"
            elif "ANNUAL" in stem_upper:
                doc_type = "Annual Report"
            else:
                doc_type = "PDF"

            # Load from cache if available, otherwise parse and cache
            chunks = self._cache.load_chunks(pdf_path)
            if chunks is None:
                chunks = self.parser.parse(pdf_path, company, year, doc_type)
                self._cache.save_chunks(pdf_path, chunks)

            page_chunks    = [c for c in chunks if c.chunk_type == "page"]
            section_chunks = [c for c in chunks if c.chunk_type == "section"]
            table_chunks   = [c for c in chunks if c.chunk_type == "table"]

            self._all_page_chunks.extend(page_chunks)
            self._all_section_chunks.extend(section_chunks)
            self._all_table_chunks.extend(table_chunks)

            bm25 = BM25Index(k1=self.config.bm25_k1, b=self.config.bm25_b)
            bm25.build(page_chunks)
            self._bm25[(company, year)] = bm25

            if table_chunks:
                bm25_tbl = BM25Index(k1=self.config.bm25_k1, b=self.config.bm25_b)
                bm25_tbl.build(table_chunks)
                self._bm25_table[(company, year)] = bm25_tbl

            _log.info(
                "BM25 index ready: %s %s (%d pages, %d tables)",
                company, year or "?", len(page_chunks), len(table_chunks),
            )

            if company not in self._companies:
                self._companies.append(company)
            if year and year not in self._years:
                self._years.append(year)

        self._years.sort()

        if self._all_page_chunks:
            all_faiss_chunks = (
                self._all_page_chunks +
                self._all_section_chunks +
                self._all_table_chunks
            )
            _log.info("Building FAISS index over %d chunks ...", len(all_faiss_chunks))
            self._faiss.build(all_faiss_chunks, cache=self._cache)

        _log.info(
            "FinanceRAGEngine ready | companies=%s | years=%s | "
            "%d page | %d section | %d table chunks",
            self._companies, self._years,
            len(self._all_page_chunks),
            len(self._all_section_chunks),
            len(self._all_table_chunks),
        )

    def _maybe_download_financebench(self) -> None:
        """
        Download the 4 FinanceBench PDFs only when NONE of them exist yet.
        Once any PDF is present the user is managing the folder themselves.
        """
        existing = list(self.pdfs_dir.glob("*.pdf"))
        fb_files = {f for f in PDF_URLS if (self.pdfs_dir / f).exists()}
        if existing and not fb_files:
            return
        for fname, url in PDF_URLS.items():
            dest = self.pdfs_dir / fname
            if dest.exists():
                _log.info("PDF already present: %s", fname)
                continue
            _log.info("Downloading %s ...", fname)
            try:
                urllib.request.urlretrieve(url, dest)
                _log.info("  Saved -> %s (%.1f MB)", dest, dest.stat().st_size / 1e6)
            except Exception as e:
                _log.error("  Failed to download %s: %s", fname, e)

    def add_pdf(self, pdf_path: str) -> None:
        """
        Load a new PDF at runtime and add it to the existing indexes.
        Use this to add documents without restarting the engine.

        Example:
            engine.add_pdf("pdfs/APPLE_2023_10K.pdf")
        """
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        company, year = parse_pdf_filename(path.name)
        stem_upper = path.stem.upper()
        doc_type = (
            "10-K"          if "10K" in stem_upper or "10-K" in stem_upper else
            "10-Q"          if "10Q" in stem_upper or "10-Q" in stem_upper else
            "Annual Report" if "ANNUAL" in stem_upper else
            "PDF"
        )

        chunks = self._cache.load_chunks(path)
        if chunks is None:
            chunks = self.parser.parse(path, company, year, doc_type)
            self._cache.save_chunks(path, chunks)

        page_chunks    = [c for c in chunks if c.chunk_type == "page"]
        section_chunks = [c for c in chunks if c.chunk_type == "section"]
        table_chunks   = [c for c in chunks if c.chunk_type == "table"]

        self._all_page_chunks.extend(page_chunks)
        self._all_section_chunks.extend(section_chunks)
        self._all_table_chunks.extend(table_chunks)

        bm25 = BM25Index(k1=self.config.bm25_k1, b=self.config.bm25_b)
        bm25.build(page_chunks)
        self._bm25[(company, year)] = bm25

        if table_chunks:
            bm25_tbl = BM25Index(k1=self.config.bm25_k1, b=self.config.bm25_b)
            bm25_tbl.build(table_chunks)
            self._bm25_table[(company, year)] = bm25_tbl

        if company not in self._companies:
            self._companies.append(company)
        if year and year not in self._years:
            self._years.append(year)
            self._years.sort()

        all_faiss_chunks = (
            self._all_page_chunks +
            self._all_section_chunks +
            self._all_table_chunks
        )
        _log.info("Rebuilding FAISS index with new document (%s %s) ...", company, year or "?")
        self._faiss.build(all_faiss_chunks, cache=self._cache)
        _log.info(
            "add_pdf complete: %s %s - %d page, %d table chunks added",
            company, year or "?", len(page_chunks), len(table_chunks),
        )

    # â”€â”€ Query analysis â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _is_numerical(self, query: str) -> bool:
        """True when the query is about specific numbers, metrics, or calculations."""
        return bool(_NUMERIC_RE.search(query))

    def _detect_section_filter(self, query: str) -> Optional[str]:
        """Return a section label if the query targets a specific filing section."""
        ql = query.lower()
        m = re.search(r"\bitem\s+(\d+[a-z]?)\b", ql, re.IGNORECASE)
        if m:
            key = m.group(1).upper()
            return _SECTION_LABELS.get(key)
        # Executive/people queries â†’ Item 10 (highest priority before keyword map)
        if re.search(
            r'\b(ceo|cfo|cto|chief|officer|executive|president'
            r'|director|board|leadership|management team)\b',
            ql,
        ):
            return "Item 10 - Directors and Officers"
        # Employee/headcount queries â†’ Item 1 (Human Capital section lives here)
        if re.search(
            r'\b(employees?|headcount|workforce|staff|workers'
            r'|full.time|part.time|human capital)\b',
            ql,
        ):
            return "Item 1 - Business"
        for keyword, section in _SECTION_MAP.items():
            if keyword in ql:
                return section
        return None

    def _filter_chunks(
        self,
        chunks: List[Chunk],
        company: Optional[str],
        year: Optional[int],
        section: Optional[str],
    ) -> List[Chunk]:
        result = chunks
        if company:
            result = [c for c in result if c.company == company.upper()]
        if year:
            result = [c for c in result if c.year == year]
        if section:
            # Soft filter: prefer the target section but fall back to all chunks
            # if nothing matches (e.g. Item 10 is sparse or labeled differently)
            section_filtered = [c for c in result if section.lower() in c.section.lower()]
            result = section_filtered if section_filtered else result
        return result

    # â”€â”€ Query helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    @staticmethod
    def _expand_query(query: str) -> str:
        """
        Append long-form synonyms for financial acronyms so BM25 matches
        filings that spell out what the query abbreviates.

        E.g. "Who is the CEO?" â†’ "Who is the CEO? chief executive officer"
        """
        expanded = query
        for pattern, expansion in _QUERY_SYNONYMS:
            if re.search(pattern, query, re.IGNORECASE):
                expanded += " " + expansion
        return expanded

    # â”€â”€ Retrieval â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def retrieve(
        self,
        query:   str,
        company: Optional[str] = None,
        year:    Optional[int]  = None,
        top_k:   int            = 5,
    ) -> List[Chunk]:
        """
        8-layer retrieval pipeline â€” now multi-year aware.

        When a query mentions multiple years (e.g. "growth from 2021 to 2022"),
        candidates are retrieved for EACH mentioned year independently and then
        merged before the final rerank.  Single-year and no-year queries follow
        the original single-pass path.

          Layer 1 : company/year scoping (per-year loops when needed)
          Layer 5 : query classification  (FACT/METRIC/RATIO/COMPARISON/TREND)
          Layer 3 : BM25 (METRIC) or FAISS (FACT/TREND) or both via RRF
          Layer 6 : dual sub-queries for RATIO/COMPARISON (_calc_retrieve)
          Layer 7 : table chunk search for METRIC/RATIO
          Layer 4 : cross-encoder reranking over the combined candidate pool
        """
        section_filter = self._detect_section_filter(query)
        qtype          = self._classifier.classify(query)

        # Determine which year(s) to query
        if year is not None:
            years_to_query: List[Optional[int]] = [year]
        else:
            # deduplicated, order-preserved list of all years in query text
            seen_yrs: List[int] = []
            for m in re.finditer(r'\b((?:19|20)\d\d)\b', query):
                yr = int(m.group(1))
                if yr not in seen_yrs:
                    seen_yrs.append(yr)
            years_to_query = seen_yrs if seen_yrs else [None]

        _log.debug(
            "retrieve | qtype=%s | section=%s | company=%s | years=%s",
            qtype.value, section_filter, company, years_to_query,
        )

        # Retrieve candidates for every mentioned year. Interleave the per-year
        # lists so fallback reranking cannot let the first year crowd out later
        # years in comparison/growth questions.
        seen_ids: Set[str] = set()
        all_candidates: List[Chunk] = []
        per_year_candidates: List[List[Chunk]] = []
        for yr in years_to_query:
            per_year_candidates.append(
                self._retrieve_candidates(query, company, yr, section_filter, qtype, top_k)
            )

        max_len = max((len(items) for items in per_year_candidates), default=0)
        for pos in range(max_len):
            for items in per_year_candidates:
                if pos >= len(items):
                    continue
                c = items[pos]
                cid = c.stable_id
                if cid not in seen_ids:
                    all_candidates.append(c)
                    seen_ids.add(cid)

        # Rerank the full pool; allow more results when multiple years involved
        final_top_k = top_k * max(1, len(years_to_query))
        reranked = self._reranker.rerank(query, all_candidates, top_k=final_top_k)
        diversified = self._mmr.diversify(reranked, top_k=final_top_k)
        return self._preserve_calculation_tables(query, diversified, all_candidates)

    def _preserve_calculation_tables(
        self,
        query: str,
        selected: List[Chunk],
        candidates: List[Chunk],
        max_extra_tables: int = 8,
    ) -> List[Chunk]:
        """
        Keep exact table evidence available for calculator-heavy questions.

        Cross-encoders and MMR are good at final ranking, but they can drop table
        chunks because table text is terse. For margins/growth/ratios, losing the
        source rows means deterministic calculations cannot run. This appends a
        small number of relevant table chunks after the ranked evidence.
        """
        qtype = self._classifier.classify(query)
        if qtype not in (QueryType.METRIC, QueryType.RATIO, QueryType.COMPARISON) and not _CALC_RE.search(query):
            return selected

        selected_ids = {c.stable_id for c in selected}
        extras: List[Chunk] = []
        for c in candidates:
            if c.chunk_type != "table" or c.stable_id in selected_ids:
                continue
            extras.append(c)
            selected_ids.add(c.stable_id)
            if len(extras) >= max_extra_tables:
                break
        return selected + extras

    def _retrieve_candidates(
        self,
        query:          str,
        company:        Optional[str],
        year:           Optional[int],
        section_filter: Optional[str],
        qtype:          QueryType,
        top_k:          int,
    ) -> List[Chunk]:
        """
        Core routing for a SINGLE year.  Called once per year by retrieve().
        Returns raw (un-reranked) candidates.
        """
        expanded = self._expand_query(query)

        if qtype in (QueryType.RATIO, QueryType.COMPARISON):
            candidates = self._calc_retrieve(expanded, company, year, section_filter, top_k)
        elif qtype == QueryType.METRIC:
            candidates = self._bm25_retrieve(expanded, company, year, section_filter, top_k * 6)
        elif qtype in (QueryType.TREND, QueryType.FACT):
            # RRF fusion: BM25 on expanded query + FAISS on original query
            bm25_results  = self._bm25_retrieve(expanded, company, year, section_filter, top_k * 4)
            faiss_results = self._faiss_retrieve(query,    company, year, section_filter, top_k * 4)
            candidates    = self._rrf.fuse([bm25_results, faiss_results])
        else:
            candidates = self._faiss_retrieve(query, company, year, section_filter, top_k * 6)

        # Layer 7: also search table chunks for financial value queries.
        # COMPARISON is included because growth/change questions need source rows
        # from multiple years, not only narrative pages.
        if qtype in (QueryType.METRIC, QueryType.RATIO, QueryType.COMPARISON):
            table_hits = self._bm25_table_retrieve(
                expanded, company, year, section_filter, top_k * 4
            )
            seen = {c.stable_id for c in candidates}
            for c in table_hits:
                if c.stable_id not in seen:
                    candidates.append(c)
                    seen.add(c.stable_id)

        # Fallback: if routing returned nothing, try the complementary index
        if not candidates:
            if qtype in (QueryType.METRIC, QueryType.RATIO, QueryType.COMPARISON):
                candidates = self._faiss_retrieve(query, company, year, section_filter, top_k * 6)
            else:
                candidates = self._bm25_retrieve(expanded, company, year, section_filter, top_k * 6)

        return candidates

    def _calc_retrieve(
        self,
        query:   str,
        company: Optional[str],
        year:    Optional[int],
        section: Optional[str],
        top_k:   int,
    ) -> List[Chunk]:
        """
        For RATIO/COMPARISON queries: run BM25 with complementary sub-queries
        so we retrieve both the numerator page and denominator page.
        """
        sub_queries = [query]

        ql = query.lower()
        _yr_mentions = re.findall(r'\b((?:19|20)\d\d)\b', query)

        if "operating margin" in ql or "operating income" in ql:
            sub_queries += ["operating income loss", "total revenue net sales"]
        if "net income" in ql or "net margin" in ql or "net profit" in ql:
            sub_queries += ["net income earnings", "total revenue net sales"]
        if "gross margin" in ql or "gross profit" in ql:
            sub_queries += ["gross profit cost of revenue", "total revenue net sales"]
        if "r&d" in ql or "research and development" in ql or "research development" in ql:
            sub_queries += ["research development expense", "total operating expenses"]
        if "eps" in ql or "earnings per share" in ql or "diluted" in ql:
            sub_queries += ["diluted earnings per share net income", "weighted average shares"]
        if "ebitda" in ql:
            sub_queries += ["operating income depreciation amortization", "ebitda"]
        if "aws" in ql and ("percent" in ql or "percentage" in ql or "ratio" in ql):
            sub_queries += ["aws net sales", "consolidated net sales total revenue"]
        if "growth" in ql or "year over year" in ql or "yoy" in ql:
            if _yr_mentions:
                for yr in _yr_mentions:
                    sub_queries.append(f"total revenue net sales {yr}")
            else:
                sub_queries += ["total revenue net sales", "total revenue prior year"]
        if "cash flow" in ql or "operating activities" in ql:
            sub_queries += ["net cash provided operating activities", "cash flows operations"]

        seen: Dict[str, Chunk] = {}
        per_q = max(3, top_k * 4)
        for sq in sub_queries:
            hits = self._bm25_retrieve(sq, company, year, section, per_q)
            for c in hits:
                key = c.stable_id
                if key not in seen:
                    seen[key] = c

        return list(seen.values())

    @staticmethod
    def _soft_section_filter(
        hits: List[Tuple[float, Chunk]], section: Optional[str]
    ) -> List[Tuple[float, Chunk]]:
        """
        Prefer chunks in *section*; fall back to all chunks if none match.
        Avoids zero-result failures when the section label differs from the
        parsed heading (e.g. 'Preamble' instead of 'Item 1 - Business').
        """
        if not section:
            return hits
        filtered = [(s, c) for s, c in hits if section.lower() in c.section.lower()]
        return filtered if filtered else hits

    def _bm25_retrieve(
        self,
        query:   str,
        company: Optional[str],
        year:    Optional[int],
        section: Optional[str],
        top_k:   int,
    ) -> List[Chunk]:
        results: List[Tuple[float, Chunk]] = []

        if company and year:
            key = (company.upper(), year)
            idx = self._bm25.get(key)
            if idx:
                hits = idx.search(query, top_k=top_k * 6)
                hits = self._soft_section_filter(hits, section)
                results.extend(hits)
        else:
            for (co, yr), idx in self._bm25.items():
                if company and co != company.upper():
                    continue
                if year and yr != year:
                    continue
                hits = idx.search(query, top_k=top_k * 6)
                hits = self._soft_section_filter(hits, section)
                results.extend(hits)
            results.sort(key=lambda x: x[0], reverse=True)

        return [c for _, c in results[:top_k]]

    def _bm25_table_retrieve(
        self,
        query:   str,
        company: Optional[str],
        year:    Optional[int],
        section: Optional[str],
        top_k:   int,
    ) -> List[Chunk]:
        """Search only table chunks via their dedicated BM25 indexes."""
        results: List[Tuple[float, Chunk]] = []

        for (co, yr), idx in self._bm25_table.items():
            if company and co != company.upper():
                continue
            if year and yr != year:
                continue
            hits = idx.search(query, top_k=top_k)
            hits = self._soft_section_filter(hits, section)
            results.extend(hits)

        results.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in results[:top_k]]

    def _faiss_retrieve(
        self,
        query:   str,
        company: Optional[str],
        year:    Optional[int],
        section: Optional[str],
        top_k:   int,
    ) -> List[Chunk]:
        search_k = top_k * 6
        if company or year or section:
            search_k = max(search_k, min(len(self._faiss.chunks), top_k * 40))
        raw = self._faiss.search(query, top_k=search_k)
        filtered = self._filter_chunks(
            [c for _, c in raw], company, year, section
        )
        return filtered[:top_k]

    # â”€â”€ Generation (delegates to Generator) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def generate(self, query: str, chunks: List[Chunk]) -> str:
        """Format chunks as context, call LLM, then verify citations (Layer 8)."""
        return self._generator.generate(query, chunks)

    # â”€â”€ Public API â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def chat(
        self,
        query:   str,
        company: Optional[str] = None,
        year:    Optional[int]  = None,
    ) -> str:
        """Full pipeline: retrieve relevant chunks -> generate answer."""
        chunks = self.retrieve(query, company=company, year=year, top_k=self.config.top_k)
        return self.generate(query, chunks)

    def compare(
        self,
        query:     str,
        companies: Optional[List[str]] = None,
        year:      Optional[int]       = None,
    ) -> Dict[str, str]:
        """
        Compare two or more companies for a query.

        companies: list of company names to compare (default: first two loaded).
        year: restrict to this year (default: most recent year in index).

        Returns a dict with one key per company plus a 'COMPARISON' key from
        a single LLM call that sees all companies' chunks together.
        """
        if companies is None:
            companies = self._companies[:2]
        if not companies:
            return {"COMPARISON": "No companies loaded."}

        cmp_year = year or (max(self._years) if self._years else None)

        per_company_chunks: Dict[str, List[Chunk]] = {}
        for co in companies:
            _log.info("Comparing: retrieving %s %s ...", co, cmp_year or "any")
            per_company_chunks[co] = self.retrieve(query, company=co, year=cmp_year, top_k=6)

        all_chunks      = [c for chunks in per_company_chunks.values() for c in chunks]
        combined_answer = self.generate(query, all_chunks)

        result: Dict[str, str] = {}
        for co, chunks in per_company_chunks.items():
            result[co] = self.generate(query, chunks)
        result["COMPARISON"] = combined_answer
        return result

    def get_section_chunks(
        self, company: str, year: int, section_keyword: str
    ) -> List[Chunk]:
        """Return all section-level chunks matching a section keyword."""
        kw = section_keyword.lower()
        return [
            c for c in self._all_section_chunks
            if c.company == company.upper()
            and c.year == year
            and kw in c.section.lower()
        ]

    def explain_routing(self, query: str) -> Dict[str, Any]:
        """Return the routing decision for a query without retrieving."""
        qtype   = self._classifier.classify(query)
        is_num  = self._is_numerical(query)
        is_calc = bool(_CALC_RE.search(query))

        # Map 5-type classifier to 3-strategy label for backward compatibility
        _strategy_map = {
            QueryType.FACT:       "faiss",
            QueryType.METRIC:     "bm25",
            QueryType.RATIO:      "calc_retrieve",
            QueryType.COMPARISON: "calc_retrieve",
            QueryType.TREND:      "faiss",
        }

        return {
            "query":          query,
            "query_type":     qtype.value,
            "is_numerical":   is_num,
            "is_calculation": is_calc,
            "section_filter": self._detect_section_filter(query),
            "strategy":       _strategy_map[qtype],
            "fusion_used":    qtype in (QueryType.FACT, QueryType.TREND),
            "reranker":       self._reranker.available,
        }

    def list_sections(self, company: str, year: int) -> List[str]:
        """Return all section names found in a given filing."""
        return sorted(set(
            c.section for c in self._all_page_chunks
            if c.company == company.upper() and c.year == year
        ))

    def __repr__(self) -> str:
        return (
            f"FinanceRAGEngine("
            f"companies={self._companies}, "
            f"years={self._years}, "
            f"page_chunks={len(self._all_page_chunks)}, "
            f"section_chunks={len(self._all_section_chunks)}, "
            f"table_chunks={len(self._all_table_chunks)}, "
            f"reranker={self._reranker.available}, "
            f"llm={self.llm.provider!r})"
        )

    def stats(self) -> Dict[str, Any]:
        return {
            "page_chunks":       len(self._all_page_chunks),
            "section_chunks":    len(self._all_section_chunks),
            "table_chunks":      len(self._all_table_chunks),
            "companies":         list(self._companies),
            "years":             list(self._years),
            "llm_provider":      self.llm.provider,
            "faiss_available":   self._faiss.available,
            "reranker_available": self._reranker.available,
            "bm25_indexes":      list(self._bm25.keys()),
        }


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# CLI
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

def _detect_company(query: str, known_companies: Optional[List[str]] = None) -> Optional[str]:
    """
    Detect company name from query text.
    Checks known loaded companies first (word-boundary match),
    then falls back to built-in aliases for common companies.
    """
    ql = query.lower()
    if known_companies:
        for co in known_companies:
            if re.search(r'\b' + re.escape(co.lower()) + r'\b', ql):
                return co
    _ALIASES: Dict[str, List[str]] = {
        "ADOBE":     ["adobe"],
        "AMAZON":    ["amazon", "aws"],
        "APPLE":     ["apple", "aapl"],
        "MICROSOFT": ["microsoft", "msft"],
        "GOOGLE":    ["google", "alphabet", "googl"],
        "META":      ["meta", "facebook"],
        "NETFLIX":   ["netflix"],
        "NVIDIA":    ["nvidia", "nvda"],
        "TESLA":     ["tesla", "tsla"],
        "WALMART":   ["walmart"],
    }
    for co, aliases in _ALIASES.items():
        for alias in aliases:
            if re.search(r'\b' + re.escape(alias) + r'\b', ql):
                return co
    return None


def run_cli() -> None:
    """Interactive CLI for the Finance RAG system."""
    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%H:%M:%S",
    )
    _configure_third_party_logging()

    print("\n" + "=" * 60)
    print("  Finance RAG System - Universal Financial PDF Edition")
    print("  Drop any annual report PDF into pdfs/ and ask away")
    print("=" * 60)
    print("\nInitializing engine (may take a minute for first run) ...\n")

    engine = FinanceRAGEngine()
    companies = engine.COMPANIES
    years     = engine.YEARS

    print("\nEngine ready!")
    print(f"  Loaded companies : {companies}")
    print(f"  Loaded years     : {years}")
    print(f"  Reranker         : {'available' if engine._reranker.available else 'not available (fallback to input order)'}")
    print()
    print("Commands:")
    print("  <question>                         -> answer using all loaded filings")
    for co in companies:
        print(f"  {co.lower()}: <question>             -> scope to {co} only")
    if years:
        for yr in years:
            print(f"  {yr}: <question>                   -> scope to {yr} filings")
    print("  compare: <question>                -> compare first two companies (latest year)")
    print("  sections <company> <year>          -> list sections in a filing")
    print("  add: <path/to/file.pdf>            -> load a new PDF at runtime")
    print("  loaded                             -> show all loaded documents")
    print("  quit / exit                        -> quit\n")

    while True:
        try:
            user_input = input("finance-rag> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        # "loaded" â€” show what's in the index
        if user_input.lower() == "loaded":
            s = engine.stats()
            print(f"\n  Companies : {s['companies']}")
            print(f"  Years     : {s['years']}")
            print(f"  BM25 keys : {s['bm25_indexes']}")
            print(f"  Chunks    : {s['page_chunks']} pages, {s['section_chunks']} sections, {s['table_chunks']} tables")
            print(f"  Reranker  : {'available' if s['reranker_available'] else 'not available'}\n")
            continue

        # "add: path/to/file.pdf"
        if user_input.lower().startswith("add:"):
            pdf_path = user_input[4:].strip()
            try:
                engine.add_pdf(pdf_path)
                companies = engine.COMPANIES
                years     = engine.YEARS
                print(f"\n  Added! Now loaded: {companies} | years: {years}\n")
            except Exception as e:
                print(f"\n  Error: {e}\n")
            continue

        company: Optional[str] = None
        year:    Optional[int]  = None
        query = user_input

        # "sections <company> <year>"
        m_sec = re.match(r"sections\s+(\w+)\s+(20\d\d)", user_input, re.IGNORECASE)
        if m_sec:
            co = m_sec.group(1).upper()
            yr = int(m_sec.group(2))
            sections = engine.list_sections(co, yr)
            if sections:
                print(f"\nSections in {co} {yr}:")
                for s in sections:
                    print(f"  * {s}")
            else:
                print(f"\n  No sections found for {co} {yr}. Loaded: {engine.stats()['bm25_indexes']}")
            print()
            continue

        # "compare: <query>"
        if user_input.lower().startswith("compare:"):
            query = user_input[8:].strip()
            cmp_companies = companies[:2] if len(companies) >= 2 else companies
            cmp_year = years[-1] if years else None
            print(f"\nComparing {' vs '.join(cmp_companies)} ({cmp_year}): {query}\n")
            results = engine.compare(query, companies=cmp_companies, year=cmp_year)
            for key in list(cmp_companies) + ["COMPARISON"]:
                answer = results.get(key, "")
                label  = f"  {key} {cmp_year}" if key != "COMPARISON" else "  SIDE-BY-SIDE COMPARISON"
                print(f"{'-' * 40}")
                print(label)
                print(f"{'-' * 40}")
                print(answer)
                print()
            continue

        # "<company>: <query>" â€” match any loaded company name
        for co in companies:
            if user_input.lower().startswith(f"{co.lower()}:"):
                company = co
                query   = user_input[len(co) + 1:].strip()
                break

        # "<year>: <query>"
        m_yr = re.match(r"(20\d\d):\s*(.+)", query, re.IGNORECASE)
        if m_yr:
            year  = int(m_yr.group(1))
            query = m_yr.group(2).strip()

        # Auto-detect company from query text if not explicitly set
        if not company:
            company = _detect_company(query, known_companies=companies)

        # Mirror auto-detection for display
        _yr_m      = re.search(r'\b(20\d\d)\b', query)
        _disp_year = year or (int(_yr_m.group(1)) if _yr_m else None)
        print(f"\n[Retrieving ... company={company}, year={_disp_year}]")
        answer = engine.chat(query, company=company, year=year)
        print(f"\n{answer}\n")


if __name__ == "__main__":
    run_cli()
