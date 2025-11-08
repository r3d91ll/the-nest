"""
Data generators for BDH multi-domain pedagogical curriculum.

Reusable across all BDH experiments regardless of model size.
"""

from pathlib import Path

__all__ = [
    'extract_wiktionary_cache',
    'generate_phase2_content',
    'generate_phase3_language',
    'generate_phase3_math',
    'generate_cs_content',
    'generate_phase4_5_language',
    'generate_phase4_5_math',
    'extract_pdf_to_text',
]

# Base paths for content sources
CONTENT_SOURCES_DIR = Path(__file__).parent.parent.parent.parent / "training-datasets" / "pedagogies" / "sources"
LITERATURE_DIR = CONTENT_SOURCES_DIR / "literature"
PHILOSOPHY_DIR = CONTENT_SOURCES_DIR / "philosophy"
SCIENCE_DIR = CONTENT_SOURCES_DIR / "science"
WIKTIONARY_DIR = Path(__file__).parent.parent.parent.parent / "training-datasets" / "wiktionary"
