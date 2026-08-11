"""
stretch_multilingual_ner.py
Multilingual NER Comparison: English vs Arabic
Module 6 Week A — Stretch Assignment S2

Compares Named Entity Recognition across English and Arabic texts
using two multilingual models:
  1. spaCy  xx_ent_wiki_sm   (PER / LOC / ORG / MISC)
  2. Hugging Face  Davlan/xlm-roberta-base-ner-hf   (PER / LOC / ORG / MISC)

Label mapping applied (Option B):
  PER  -> PERSON
  LOC  -> GPE
  ORG  -> ORG
  MISC -> MISC  (retained for completeness, excluded from cross-model counts)

Output:
  - Console summary table
  - stretch_ner_results.csv   (per-text, per-model entity details)
  - stretch_comparison.md     (formatted comparison table for PR)
"""

import csv
import json
import re
import sys
import textwrap
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

# ──────────────────────────────────────────────
# 0.  DEPENDENCIES CHECK
# ──────────────────────────────────────────────


def check_dependencies():
    missing = []
    try:
        import spacy  # noqa: F401
    except ImportError:
        missing.append("spacy  →  pip install spacy")
    try:
        import transformers  # noqa: F401
    except ImportError:
        missing.append("transformers  →  pip install transformers")
    try:
        import pandas  # noqa: F401
    except ImportError:
        missing.append("pandas  →  pip install pandas")
    if missing:
        print("Missing dependencies:\n" + "\n".join(f"  {m}" for m in missing))
        print("\nInstall them and re-run.")
        sys.exit(1)


check_dependencies()

import pandas as pd
import spacy
from transformers import pipeline

# ──────────────────────────────────────────────
# 1.  CONFIGURATION
# ──────────────────────────────────────────────

DATA_PATH = Path("data/climate_articles.csv")
SPACY_MODEL = "xx_ent_wiki_sm"
HF_MODEL = "Davlan/xlm-roberta-base-wikiann-ner"
MIN_TEXTS = 20  # minimum per language
MAX_TEXTS = 50  # cap to keep runtime reasonable
RESULTS_CSV = Path("stretch_ner_results.csv")
COMPARISON_MD = Path("stretch_comparison.md")

# Label mapping  (Option B — documented in report)
LABEL_MAP = {
    "PER": "PERSON",
    "LOC": "GPE",
    "ORG": "ORG",
    "MISC": "MISC",
}

LABEL_ORDER = ["PERSON", "ORG", "GPE", "MISC"]

# ──────────────────────────────────────────────
# 2.  HELPERS
# ──────────────────────────────────────────────


def word_count(text: str) -> int:
    """Rough word count (splits on whitespace)."""
    return max(len(text.split()), 1)


def entity_density(n_entities: int, n_words: int) -> float:
    """Entities per 100 words."""
    return round(n_entities / n_words * 100, 2)


def map_label(raw_label: str) -> str:
    """Normalise multilingual labels to the English schema."""
    return LABEL_MAP.get(raw_label.upper(), raw_label.upper())


def detect_language(text: str) -> str:
    """
    Heuristic: if >20 % of characters are in the Arabic Unicode block
    (U+0600–U+06FF) treat as Arabic, else English.
    """
    arabic_chars = sum(1 for c in text if "\u0600" <= c <= "\u06ff")
    return "ar" if arabic_chars / max(len(text), 1) > 0.20 else "en"


def safe_preview(text: str, max_chars: int = 80) -> str:
    return text[:max_chars].replace("\n", " ").strip() + (
        "…" if len(text) > max_chars else ""
    )


# ──────────────────────────────────────────────
# 3.  DATA LOADING
# ──────────────────────────────────────────────


def load_dataset(path: Path, min_texts: int, max_texts: int):
    """
    Load CSV and split into English / Arabic buckets.
    Expects a column named 'text' (or falls back to the first column).
    """
    if not path.exists():
        print(f"[ERROR] Dataset not found at {path.resolve()}")
        print("Make sure you are running this script from the repo root.")
        sys.exit(1)

    df = pd.read_csv(path)

    # Identify text column
    text_col = "text" if "text" in df.columns else df.columns[0]
    lang_col = "language" if "language" in df.columns else None

    texts_en, texts_ar = [], []

    for _, row in df.iterrows():
        txt = str(row[text_col]).strip()
        if not txt or txt.lower() == "nan":
            continue

        if lang_col:
            lang = str(row[lang_col]).strip().lower()
        else:
            lang = detect_language(txt)

        if lang in ("en", "english"):
            texts_en.append(txt)
        elif lang in ("ar", "arabic"):
            texts_ar.append(txt)

    # Validate minimums
    for bucket, name in [(texts_en, "English"), (texts_ar, "Arabic")]:
        if len(bucket) < min_texts:
            print(
                f"[WARNING] Only {len(bucket)} {name} texts found "
                f"(minimum required: {min_texts}). "
                "Proceeding with what is available."
            )

    return texts_en[:max_texts], texts_ar[:max_texts]


# ──────────────────────────────────────────────
# 4.  SPACY MODEL
# ──────────────────────────────────────────────


def load_spacy_model(model_name: str):
    try:
        nlp = spacy.load(model_name)
        print(f"[spaCy]  Loaded model: {model_name}")
        return nlp
    except OSError:
        print(f"[spaCy]  Model '{model_name}' not found.")
        print(f"         Run:  python -m spacy download {model_name}")
        sys.exit(1)


def run_spacy(nlp, texts: list[str]) -> list[dict]:
    """
    Returns a list of result dicts, one per text.
    Each dict: {text, word_count, entities: [{text, label, mapped_label}]}
    """
    results = []
    for txt in texts:
        doc = nlp(txt)
        entities = [
            {
                "text": ent.text.strip(),
                "label": ent.label_,
                "mapped_label": map_label(ent.label_),
            }
            for ent in doc.ents
            if ent.text.strip()
        ]
        results.append(
            {
                "text": txt,
                "word_count": word_count(txt),
                "entities": entities,
            }
        )
    return results


# ──────────────────────────────────────────────
# 5.  HUGGING FACE MODEL
# ──────────────────────────────────────────────


def load_hf_model(model_name: str):
    try:
        ner = pipeline(
            "ner",
            model=model_name,
            aggregation_strategy="simple",  # merge sub-word tokens
            device=-1,  # CPU; change to 0 for GPU
        )
        print(f"[HF]     Loaded model: {model_name}")
        return ner
    except Exception as exc:
        print(f"[HF]  Could not load '{model_name}': {exc}")
        sys.exit(1)


def run_hf(ner_pipeline, texts: list[str]) -> list[dict]:
    """Same output schema as run_spacy."""
    results = []
    for txt in texts:
        try:
            raw = ner_pipeline(txt[:512])  # XLM-R max token limit safety
        except Exception as exc:
            print(f"  [HF] Error on text snippet: {exc}")
            raw = []

        entities = [
            {
                "text": item["word"].strip(),
                "label": item["entity_group"],
                "mapped_label": map_label(item["entity_group"]),
            }
            for item in raw
            if item["word"].strip()
        ]
        results.append(
            {
                "text": txt,
                "word_count": word_count(txt),
                "entities": entities,
            }
        )
    return results


# ──────────────────────────────────────────────
# 6.  AGGREGATION
# ──────────────────────────────────────────────


def aggregate(results: list[dict]) -> dict:
    """
    Compute aggregate statistics from a list of per-text result dicts.
    Returns a summary dict with counts, densities, and example entities.
    """
    total_texts = len(results)
    total_words = sum(r["word_count"] for r in results)
    all_entities = [e for r in results for e in r["entities"]]
    total_entities = len(all_entities)
    no_entity_texts = sum(1 for r in results if not r["entities"])

    # Counts per mapped label
    label_counts: Counter = Counter(e["mapped_label"] for e in all_entities)

    # Density
    density = entity_density(total_entities, total_words)

    # 3 example entities per label (deduplicated, longest first for quality)
    examples: dict[str, list[str]] = defaultdict(list)
    seen: set[str] = set()
    for e in sorted(all_entities, key=lambda x: -len(x["text"])):
        key = (e["mapped_label"], e["text"].lower())
        if key not in seen:
            seen.add(key)
            examples[e["mapped_label"]].append(e["text"])

    top_examples = {lbl: v[:3] for lbl, v in examples.items()}

    return {
        "total_texts": total_texts,
        "total_words": total_words,
        "total_entities": total_entities,
        "no_entity_texts": no_entity_texts,
        "label_counts": dict(label_counts),
        "density": density,
        "examples": top_examples,
    }


# ──────────────────────────────────────────────
# 7.  RESULTS CSV
# ──────────────────────────────────────────────


def save_results_csv(
    path: Path,
    spacy_en: list[dict],
    spacy_ar: list[dict],
    hf_en: list[dict],
    hf_ar: list[dict],
):
    rows = []
    for lang, model, results in [
        ("en", "spacy", spacy_en),
        ("ar", "spacy", spacy_ar),
        ("en", "hf", hf_en),
        ("ar", "hf", hf_ar),
    ]:
        for r in results:
            for e in r["entities"]:
                rows.append(
                    {
                        "language": lang,
                        "model": model,
                        "text_preview": safe_preview(r["text"]),
                        "entity_text": e["text"],
                        "raw_label": e["label"],
                        "mapped_label": e["mapped_label"],
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(
        path, index=False, encoding="utf-8-sig"
    )  # utf-8-sig for Excel Arabic support
    print(f"\n[Output] Entity details saved to {path}")


# ──────────────────────────────────────────────
# 8.  COMPARISON TABLE (Markdown)
# ──────────────────────────────────────────────


def format_examples(examples: dict[str, list[str]], label: str) -> str:
    """Return up to 3 example entity strings for a label, or '—' if none."""
    items = examples.get(label, [])
    if not items:
        return "—"
    # Truncate individual examples to avoid wrapping
    return "; ".join(e[:40] for e in items[:3])


def build_comparison_table(
    spacy_en_agg: dict,
    spacy_ar_agg: dict,
    hf_en_agg: dict,
    hf_ar_agg: dict,
) -> str:
    """Generate a rich Markdown comparison table."""

    def row(label: str) -> str:
        def cnt(agg: dict) -> str:
            return str(agg["label_counts"].get(label, 0))

        return (
            f"| {label:<8} "
            f"| {cnt(spacy_en_agg):>6} "
            f"| {cnt(spacy_ar_agg):>6} "
            f"| {cnt(hf_en_agg):>6} "
            f"| {cnt(hf_ar_agg):>6} |"
        )

    def example_row(label: str) -> str:
        def ex(agg: dict) -> str:
            return format_examples(agg["examples"], label)[:50]

        return (
            f"| {label:<8} "
            f"| {ex(spacy_en_agg):<50} "
            f"| {ex(spacy_ar_agg):<50} "
            f"| {ex(hf_en_agg):<50} "
            f"| {ex(hf_ar_agg):<50} |"
        )

    header_counts = (
        "| Label    | spaCy EN | spaCy AR |   HF EN  |   HF AR  |\n"
        "|----------|----------|----------|----------|----------|\n"
    )
    header_examples = (
        "| Label    | spaCy EN (examples)                               "
        "| spaCy AR (examples)                               "
        "| HF EN (examples)                                  "
        "| HF AR (examples)                                  |\n"
        "|----------|---------------------------------------------------|"
        "---------------------------------------------------|"
        "---------------------------------------------------|"
        "---------------------------------------------------|\n"
    )

    count_rows = "\n".join(row(lbl) for lbl in LABEL_ORDER)
    example_rows = "\n".join(example_row(lbl) for lbl in LABEL_ORDER)

    # Summary stats rows
    def stat_row(name: str, key: str) -> str:
        def v(agg: dict) -> str:
            return str(agg.get(key, "—"))

        return f"| {name:<22} | {v(spacy_en_agg):>9} | {v(spacy_ar_agg):>9} | {v(hf_en_agg):>9} | {v(hf_ar_agg):>9} |"

    summary_header = (
        "| Metric                 |  spaCy EN |  spaCy AR |    HF EN  |    HF AR  |\n"
        "|------------------------|-----------|-----------|-----------|------------|\n"
    )
    summary_rows = "\n".join(
        [
            stat_row("Texts processed", "total_texts"),
            stat_row("Total words", "total_words"),
            stat_row("Total entities", "total_entities"),
            stat_row("No-entity texts", "no_entity_texts"),
            stat_row("Density (ent/100w)", "density"),
        ]
    )

    md = textwrap.dedent(f"""\
    # Multilingual NER Comparison — Climate Articles Dataset

    **Label Mapping (Option B)**  
    | Multilingual Label | Mapped Label | Notes |
    |--------------------|--------------|-------|
    | PER  | PERSON | Direct equivalent |
    | LOC  | GPE    | xx_ent_wiki_sm does not distinguish geopolitical entities; mapped to GPE |
    | ORG  | ORG    | Direct equivalent |
    | MISC | MISC   | No clean English equivalent; retained for completeness |

    ---

    ## Summary Statistics

    {summary_header}{summary_rows}

    ---

    ## Entity Counts by Type

    {header_counts}{count_rows}

    ---

    ## Entity Examples by Type (up to 3 per cell)

    {header_examples}{example_rows}

    ---

    *Generated by `stretch_multilingual_ner.py`.*
    """)
    return md


# ──────────────────────────────────────────────
# 9.  CONSOLE PRINT HELPERS
# ──────────────────────────────────────────────


def print_section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def print_agg(name: str, agg: dict):
    print(f"\n  [{name}]")
    print(f"    Texts processed : {agg['total_texts']}")
    print(f"    Total entities  : {agg['total_entities']}")
    print(f"    Density (e/100w): {agg['density']}")
    print(f"    No-entity texts : {agg['no_entity_texts']}")
    for lbl in LABEL_ORDER:
        cnt = agg["label_counts"].get(lbl, 0)
        exs = "; ".join(agg["examples"].get(lbl, [])[:3])
        if cnt > 0:
            print(f"    {lbl:<8}: {cnt:>4}  e.g. {exs[:70]}")


# ──────────────────────────────────────────────
# 10. MAIN
# ──────────────────────────────────────────────


def main():
    print("\n" + "=" * 60)
    print("  Multilingual NER Comparison  |  Module 6A Stretch S2")
    print("=" * 60)

    # ── Load data ──────────────────────────────────
    print_section("1 / 4  Loading dataset")
    texts_en, texts_ar = load_dataset(DATA_PATH, MIN_TEXTS, MAX_TEXTS)
    print(f"  English texts : {len(texts_en)}")
    print(f"  Arabic texts  : {len(texts_ar)}")

    # ── Load models ────────────────────────────────
    print_section("2 / 4  Loading models (may take a minute first run)")
    nlp = load_spacy_model(SPACY_MODEL)
    ner = load_hf_model(HF_MODEL)

    # ── Run NER ────────────────────────────────────
    print_section("3 / 4  Running NER")

    print("  spaCy  → English …", end=" ", flush=True)
    t0 = time.time()
    spacy_en_results = run_spacy(nlp, texts_en)
    print(f"done ({time.time()-t0:.1f}s)")

    print("  spaCy  → Arabic  …", end=" ", flush=True)
    t0 = time.time()
    spacy_ar_results = run_spacy(nlp, texts_ar)
    print(f"done ({time.time()-t0:.1f}s)")

    print("  HF XLM-R → English …", end=" ", flush=True)
    t0 = time.time()
    hf_en_results = run_hf(ner, texts_en)
    print(f"done ({time.time()-t0:.1f}s)")

    print("  HF XLM-R → Arabic  …", end=" ", flush=True)
    t0 = time.time()
    hf_ar_results = run_hf(ner, texts_ar)
    print(f"done ({time.time()-t0:.1f}s)")

    # ── Aggregate ──────────────────────────────────
    print_section("4 / 4  Results")

    spacy_en_agg = aggregate(spacy_en_results)
    spacy_ar_agg = aggregate(spacy_ar_results)
    hf_en_agg = aggregate(hf_en_results)
    hf_ar_agg = aggregate(hf_ar_results)

    for label, agg in [
        ("spaCy   — English", spacy_en_agg),
        ("spaCy   — Arabic", spacy_ar_agg),
        ("HF XLM-R — English", hf_en_agg),
        ("HF XLM-R — Arabic", hf_ar_agg),
    ]:
        print_agg(label, agg)

    # ── Save outputs ───────────────────────────────
    save_results_csv(
        RESULTS_CSV,
        spacy_en_results,
        spacy_ar_results,
        hf_en_results,
        hf_ar_results,
    )

    md = build_comparison_table(spacy_en_agg, spacy_ar_agg, hf_en_agg, hf_ar_agg)
    COMPARISON_MD.write_text(md, encoding="utf-8")
    print(f"[Output] Comparison table saved to {COMPARISON_MD}")

    print("\n✓  All done.\n")


if __name__ == "__main__":
    main()
