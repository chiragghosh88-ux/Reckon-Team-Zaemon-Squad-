"""Centralized configuration, rate cards, and thresholds for RECKON (with .env overrides)."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
STATIC_DIR = ROOT_DIR / "static"
POLICIES_PATH = Path(os.getenv("RECKON_POLICIES_PATH", str(DATA_DIR / "policies.md")))
_DEFAULT_DB_PATH = "/tmp/reckon.db" if os.getenv("VERCEL") else str(DATA_DIR / "reckon.db")
DB_PATH = Path(os.getenv("RECKON_DB_PATH", _DEFAULT_DB_PATH))

load_dotenv(ROOT_DIR / ".env")


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    return float(raw) if raw else default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    return int(raw) if raw else default


def _env_str(name: str, default: str) -> str:
    raw = os.getenv(name, "").strip()
    return raw if raw else default


def ordered_keys(mode="optimized"):
    # config loads .env before the first request. Keep the original secondary alias.
    primary = os.getenv("GEMINI_API_KEY", "")
    baseline = os.getenv("BASELINE_GEMINI_API_KEY", "")
    backups = (os.getenv("GEMINI_API_KEY_2", ""), os.getenv("GEMINI_API_KEY_SECONDARY", ""),
               *os.getenv("GEMINI_API_KEYS", "").split(","))
    keys = (baseline, primary, *backups) if mode == "baseline" else (primary, *backups, baseline)
    return tuple(dict.fromkeys(k.strip() for k in keys if k.strip()))


# API Keys (loaded from .env / environment; never commit real keys)
ADMIN_API_KEY = _env_str("ADMIN_API_KEY", "")
GEMINI_API_KEY = next(iter(ordered_keys()), "")  # Health/benchmark checks accept any configured slot.
GEMINI_API_KEY_SECONDARY = _env_str("GEMINI_API_KEY_SECONDARY", "")

# Models & Embeddings
EMBEDDING_MODEL = _env_str("RECKON_EMBEDDING_MODEL", "gemini-embedding-001")
EMBEDDING_DIM = _env_int("RECKON_EMBEDDING_DIM", 256)
# Dual Race keeps a fixed pair even when standalone routing is customized.
DUAL_BASELINE_MODEL = "gemini-3.8-flash"
DUAL_BACKUP_MODEL = "gemini-3.6-flash"
# Last standard Flash route when both stable Flash models are unavailable.
RESERVE_FLASH = "gemini-3-flash-preview"
DUAL_OPTIMIZED_MODEL = "gemini-3.5-flash-lite"
LITE_MODEL = _env_str("RECKON_FAST_MODEL", DUAL_OPTIMIZED_MODEL)
STRONG_MODEL = _env_str("RECKON_REASONING_MODEL", DUAL_BASELINE_MODEL)
BASELINE_MODEL = _env_str("RECKON_BASELINE_MODEL", STRONG_MODEL)
FAST_MODEL = LITE_MODEL
REASONING_MODEL = STRONG_MODEL

# Retrieval & Semantic Cache Thresholds
RRF_K = _env_int("RECKON_RRF_K", 60)
TOPIC_CONTINUITY_BOOST = _env_float("RECKON_TOPIC_BOOST", 0.002)
CACHE_SIMILARITY_THRESHOLD = _env_float("RECKON_CACHE_SIM_THRESHOLD", 0.88)
OPTIMIZED_FAST_TOP_K = _env_int("RECKON_FAST_TOP_K", 3)
OPTIMIZED_REASONING_TOP_K = _env_int("RECKON_REASONING_TOP_K", 4)
BASELINE_TOP_K = _env_int("RECKON_BASELINE_TOP_K", 5)

# Retry & Resilience
LLM_MAX_RETRIES = _env_int("RECKON_LLM_MAX_RETRIES", 2)
REASONING_MAX_RETRIES = _env_int("RECKON_REASONING_MAX_RETRIES", 1)
LLM_BASE_DELAY_SEC = _env_float("RECKON_LLM_BASE_DELAY_SEC", 0.8)
LLM_JITTER_MAX_SEC = _env_float("RECKON_LLM_JITTER_MAX_SEC", 0.25)
LLM_TIMEOUT_MS = _env_int("RECKON_LLM_TIMEOUT_MS", 25000)

# Leave room for two independent Flash calls and bounded backoff on transient outages.
# Avoid speculative billable requests by default. Explicit hedging is still supported.
FLASH_BUDGET_MS = _env_int("RECKON_FLASH_BUDGET_MS", 16000)
FLASH_ATTEMPT_MS = _env_int("RECKON_FLASH_ATTEMPT_MS", 10000)
DUAL_HEDGE_MS = _env_int("RECKON_DUAL_HEDGE_MS", FLASH_BUDGET_MS)
DUAL_ATTEMPT_MS = _env_int("RECKON_DUAL_ATTEMPT_MS", 5000)
DUAL_BUDGET_MS = _env_int("RECKON_DUAL_BUDGET_MS", 15000)

# Published Production Rate Card (INR, 1 USD = ₹92.94)
USD_TO_INR = _env_float("RECKON_USD_TO_INR", 92.94)

# Standard text prices per million tokens, including billed thinking tokens.
# https://ai.google.dev/gemini-api/docs/pricing
# 3.8 and 3.6 Flash introductory rates end December 31, 2026.
_flash_input, _flash_output = ((0.75, 3.75) if datetime.now(timezone.utc).year <= 2026
                               else (1.50, 7.50))
# Both paths use local SQLite and the same embedding model.
BASELINE_INPUT_PER_1M = _env_float("RECKON_BASELINE_INPUT_PER_1M", _flash_input * USD_TO_INR)
BASELINE_OUTPUT_PER_1M = _env_float("RECKON_BASELINE_OUTPUT_PER_1M", _flash_output * USD_TO_INR)
BACKUP_INPUT_PER_1M = _env_float("RECKON_BACKUP_INPUT_PER_1M", _flash_input * USD_TO_INR)
BACKUP_OUTPUT_PER_1M = _env_float("RECKON_BACKUP_OUTPUT_PER_1M", _flash_output * USD_TO_INR)

# Google Gemini 3 Flash Preview standard text rates per million tokens.
RESERVE_INPUT_PER_1M = 0.50 * USD_TO_INR
RESERVE_OUTPUT_PER_1M = 3.00 * USD_TO_INR

# Optimized tiers (gemini-3.5-flash-lite / gemini-3.8-flash + local SQLite RRF + DO 4GB VM)
FAST_INPUT_PER_1M = _env_float("RECKON_FAST_INPUT_PER_1M", 0.30 * USD_TO_INR)
FAST_OUTPUT_PER_1M = _env_float("RECKON_FAST_OUTPUT_PER_1M", 2.50 * USD_TO_INR)
REASONING_INPUT_PER_1M = _env_float("RECKON_REASONING_INPUT_PER_1M", _flash_input * USD_TO_INR)
REASONING_OUTPUT_PER_1M = _env_float("RECKON_REASONING_OUTPUT_PER_1M", _flash_output * USD_TO_INR)
OPTIMIZED_EMBED_PER_1M = _env_float("RECKON_OPTIMIZED_EMBED_PER_1M", 1.86)
INFRA_PER_TURN = _env_float("RECKON_INFRA_PER_TURN", 0.02231)

# Amortized Stage 01 (KB Ingestion) & Stage 06 (Context State/Assembly) rates (INR)
KB_EST_TOKENS = _env_int("RECKON_KB_EST_TOKENS", 1200)
KB_AMORTIZED_MONTHLY_QUERIES = _env_int("RECKON_KB_AMORTIZED_MONTHLY_QUERIES", 10_000)
STAGE_04_LOCAL_RETRIEVAL_PER_QUERY = _env_float("RECKON_LOCAL_RETRIEVAL_PER_QUERY", 0.00012)
BASELINE_CONTEXT_PER_1K_TOKENS = _env_float("RECKON_BASELINE_CONTEXT_PER_1K_TOKENS", 0.0035)
OPTIMIZED_CONTEXT_PER_1K_TOKENS = _env_float("RECKON_OPTIMIZED_CONTEXT_PER_1K_TOKENS", 0.0008)

# RECKON domestic travel bands use the eight X-class centres and Delhi NCR.
METRO_CITIES = ("ahmedabad", "bengaluru", "chennai", "delhi", "hyderabad", "kolkata", "mumbai", "pune")
NCR_CITIES = ("ncr", "gurugram", "faridabad", "ghaziabad", "noida", "greater noida")
TIER2_CITIES = tuple("""
agra ajmer aligarh amravati amritsar asansol aurangabad bareilly belagavi bhavnagar
bhilai bhiwandi bhopal bhubaneswar bikaner bokaro chandigarh coimbatore cuttack
dehradun dhanbad dharwad durg durgapur erode firozabad gorakhpur guntur guwahati
gwalior hubballi indore jabalpur jaipur jalandhar jammu jamnagar jamshedpur jhansi
jodhpur kalaburagi kannur kanpur kochi kolhapur kollam kota kozhikode lucknow
ludhiana madurai malappuram malegaon mangaluru meerut moradabad mysuru nagpur
nanded nashik nellore patna prayagraj puducherry raipur rajkot ranchi rourkela
saharanpur salem sangli siliguri solapur srinagar surat thiruvananthapuram thrissur
tiruchirappalli tiruppur udaipur ujjain vadodara varanasi vasai vijayawada
virar visakhapatnam warangal
""".split())
CITY_ALIASES = {
    "new delhi": "delhi", "delhi ncr": "delhi", "gurgaon": "gurugram",
    "bangalore": "bengaluru", "banglore": "bengaluru", "bengalore": "bengaluru",
    "kolkatta": "kolkata", "kalkatta": "kolkata", "calcutta": "kolkata", "kolkotta": "kolkata",
    "madras": "chennai", "chenai": "chennai", "chennaii": "chennai",
    "bombay": "mumbai", "poona": "pune", "ahmadabad": "ahmedabad", "ahemdabad": "ahmedabad",
    "hydrabad": "hyderabad", "hyderbad": "hyderabad", "secunderabad": "hyderabad",
    "cochin": "kochi", "vizag": "visakhapatnam", "mysore": "mysuru", "mangalore": "mangaluru",
    "trivandrum": "thiruvananthapuram", "trichy": "tiruchirappalli", "calicut": "kozhikode",
    "baroda": "vadodara", "pondicherry": "puducherry", "allahabad": "prayagraj",
    "nasik": "nashik", "belgaum": "belagavi", "hubli": "hubballi", "gulbarga": "kalaburagi",
    "banaras": "varanasi", "raurkela": "rourkela", "chhatrapati sambhajinagar": "aurangabad",
}
