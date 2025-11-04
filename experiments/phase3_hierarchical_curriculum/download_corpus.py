#!/usr/bin/env python3
"""
Download corpus materials for Phase 3 Hierarchical Curriculum using Gutendex API.

This script:
1. Queries Gutendex API for book metadata
2. Downloads plain text files from Project Gutenberg
3. Organizes materials by corpus type (base, specializations)
4. Creates manifest of downloaded materials
5. Respects rate limiting (2 second delays)

Usage:
    python download_corpus.py [--base-only] [--specialization SPEC]

Options:
    --base-only: Only download base corpus materials
    --specialization: Download only specified specialization (logic, math, etc.)

Created: 2025-11-04
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import quote

import requests


# ============================================================================
# Configuration
# ============================================================================

GUTENDEX_API = "https://gutendex.com/books"
RATE_LIMIT_SECONDS = 2.0  # Polite delay between requests
DATA_DIR = Path(__file__).parent / "data"
MANIFEST_FILE = DATA_DIR / "CORPUS_MANIFEST.json"

# Download targets by corpus type
CORPUS_BOOKS = {
    "base_corpus": [
        # Classic Literature (foundational language)
        {"title": "Pride and Prejudice", "author": "Jane Austen"},
        {"title": "The Adventures of Sherlock Holmes", "author": "Arthur Conan Doyle"},
        {"title": "Frankenstein", "author": "Mary Wollstonecraft Shelley"},
        {"title": "A Tale of Two Cities", "author": "Charles Dickens"},
        {"title": "Moby Dick", "author": "Herman Melville"},
        {"title": "The Great Gatsby", "author": "F. Scott Fitzgerald"},
        {"title": "Alice's Adventures in Wonderland", "author": "Lewis Carroll"},
        {"title": "The Picture of Dorian Gray", "author": "Oscar Wilde"},

        # Philosophy & Reason (foundational concepts)
        {"title": "The Republic", "author": "Plato"},
        {"title": "Meditations", "author": "Marcus Aurelius"},
        {"title": "Beyond Good and Evil", "author": "Friedrich Nietzsche"},
        {"title": "The Prince", "author": "Niccolò Machiavelli"},

        # Science (foundational understanding)
        {"title": "On the Origin of Species", "author": "Charles Darwin"},
        {"title": "The Problems of Philosophy", "author": "Bertrand Russell"},
        {"title": "Relativity: The Special and General Theory", "author": "Albert Einstein"},

        # History & Civics (social context)
        {"title": "The Federalist Papers", "author": "Alexander Hamilton"},
        {"title": "Democracy in America", "author": "Alexis de Tocqueville"},
        {"title": "Common Sense", "author": "Thomas Paine"},

        # Language & Grammar (linguistic structure)
        {"title": "The Elements of Style", "author": "William Strunk Jr."},
        {"title": "A Short History of Nearly Everything", "author": "Bill Bryson"},
    ],

    "logic": [
        # Formal Logic & Proof Systems
        {"title": "A System of Logic", "author": "John Stuart Mill"},
        {"title": "Principles of Logic", "author": "F. H. Bradley"},
        {"title": "An Investigation of the Laws of Thought", "author": "George Boole"},
        {"title": "The Art of Logical Thinking", "author": "William Walker Atkinson"},
    ],

    "mathematics": [
        # Mathematical Foundations
        {"title": "Euclid's Elements", "author": "Euclid"},
        {"title": "The Number System", "author": "H. A. Thurston"},
        {"title": "A History of Mathematics", "author": "Florian Cajori"},
        {"title": "Introduction to Mathematical Philosophy", "author": "Bertrand Russell"},
        {"title": "The Teaching of Geometry", "author": "David Eugene Smith"},
        # Additional Mathematics Books
        {"title": "Calculus Made Easy", "author": "Silvanus P. Thompson"},
        {"title": "A Course of Pure Mathematics", "author": "G. H. Hardy"},
        {"title": "The First Six Books of the Elements of Euclid", "author": "Euclid"},
        {"title": "Philosophiae Naturalis Principia Mathematica", "author": "Isaac Newton"},
        {"title": "Amusements in Mathematics", "author": "Henry Ernest Dudeney"},
    ],

    "reason": [
        # Critical Thinking & Argumentation
        {"title": "How We Think", "author": "John Dewey"},
        {"title": "The Art of Controversy", "author": "Arthur Schopenhauer"},
        {"title": "A System of Logic", "author": "John Stuart Mill"},
        {"title": "An Introduction to the Study of Philosophy", "author": "William Turner"},
        # Additional Reasoning/Philosophy Books
        {"title": "On Liberty", "author": "John Stuart Mill"},
        {"title": "Leviathan", "author": "Thomas Hobbes"},
        {"title": "Second Treatise of Government", "author": "John Locke"},
        {"title": "The Ethics of Aristotle", "author": "Aristotle"},
        {"title": "Tractatus Logico-Philosophicus", "author": "Ludwig Wittgenstein"},
    ],

    "ethics": [
        # Moral Philosophy & Values
        {"title": "Nicomachean Ethics", "author": "Aristotle"},
        {"title": "Groundwork of the Metaphysic of Morals", "author": "Immanuel Kant"},
        {"title": "Utilitarianism", "author": "John Stuart Mill"},
        {"title": "The Theory of Moral Sentiments", "author": "Adam Smith"},
    ],

    "civics": [
        # Governance & Social Contracts
        {"title": "The Social Contract", "author": "Jean-Jacques Rousseau"},
        {"title": "Two Treatises of Government", "author": "John Locke"},
        {"title": "The Federalist Papers", "author": "Alexander Hamilton"},
        {"title": "On Liberty", "author": "John Stuart Mill"},
        {"title": "Democracy in America", "author": "Alexis de Tocqueville"},
    ],

    "programming": [
        # Note: Project Gutenberg has limited programming content
        # We'll supplement with public domain materials later
        {"title": "The Art of Computer Programming", "author": "Donald Knuth", "note": "May not be available"},
    ],
}


# ============================================================================
# Gutendex API Functions
# ============================================================================

def search_gutendex(title: str, author: Optional[str] = None) -> Optional[Dict]:
    """
    Search Gutendex API for a book.

    Returns:
        Book metadata dict with 'id', 'title', 'authors', 'formats', etc.
        None if not found or error.
    """
    # Build search query
    search_query = quote(title)
    url = f"{GUTENDEX_API}/?search={search_query}"

    try:
        print(f"  Searching Gutendex: {title}...")
        response = requests.get(url, timeout=10)
        response.raise_for_status()

        data = response.json()
        results = data.get("results", [])

        if not results:
            print(f"    ✗ No results found for '{title}'")
            return None

        # If author specified, try to find matching book
        if author:
            for book in results:
                book_authors = [a.get("name", "") for a in book.get("authors", [])]
                if any(author.lower() in ba.lower() for ba in book_authors):
                    print(f"    ✓ Found: {book['title']} (ID: {book['id']})")
                    return book

        # Otherwise, return first result
        book = results[0]
        print(f"    ✓ Found: {book['title']} (ID: {book['id']})")
        return book

    except requests.RequestException as e:
        print(f"    ✗ Error searching Gutendex: {e}")
        return None


def download_plain_text(book: Dict, output_path: Path) -> bool:
    """
    Download plain text version of a book from Project Gutenberg.

    Args:
        book: Book metadata dict from Gutendex
        output_path: Where to save the text file

    Returns:
        True if successful, False otherwise
    """
    formats = book.get("formats", {})

    # Try various plain text format keys
    text_url = None
    format_keys = [
        "text/plain; charset=utf-8",
        "text/plain; charset=us-ascii",
        "text/plain",
    ]

    for key in format_keys:
        text_url = formats.get(key)
        if text_url:
            break

    if not text_url:
        print(f"    ✗ No plain text format available for '{book['title']}'")
        print(f"      Available formats: {', '.join(formats.keys())}")
        return False

    try:
        print(f"  Downloading: {text_url}")
        response = requests.get(text_url, timeout=30)
        response.raise_for_status()

        # Save to file
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(response.text, encoding="utf-8")

        file_size_kb = len(response.text) / 1024
        print(f"    ✓ Saved: {output_path} ({file_size_kb:.1f} KB)")
        return True

    except requests.RequestException as e:
        print(f"    ✗ Error downloading: {e}")
        return False


# ============================================================================
# Corpus Downloading
# ============================================================================

def download_corpus_section(
    section_name: str,
    book_list: List[Dict],
    base_dir: Path,
    manifest: Dict
) -> int:
    """
    Download all books for a corpus section.

    Args:
        section_name: Name of section (e.g., "base_corpus", "logic")
        book_list: List of book dicts with 'title' and 'author'
        base_dir: Base directory for this section
        manifest: Manifest dict to update

    Returns:
        Number of books successfully downloaded
    """
    print(f"\n{'='*60}")
    print(f"Downloading: {section_name} ({len(book_list)} books)")
    print('='*60)

    base_dir.mkdir(parents=True, exist_ok=True)

    downloaded_count = 0
    section_manifest = []

    for i, book_spec in enumerate(book_list, 1):
        title = book_spec["title"]
        author = book_spec.get("author")

        print(f"\n[{i}/{len(book_list)}] {title}")
        if author:
            print(f"  Author: {author}")

        # Search Gutendex
        book = search_gutendex(title, author)
        if not book:
            section_manifest.append({
                "title": title,
                "author": author,
                "status": "not_found",
                "note": book_spec.get("note", "")
            })
            time.sleep(RATE_LIMIT_SECONDS)
            continue

        # Generate filename
        safe_title = "".join(c if c.isalnum() or c in (' ', '-') else '_' for c in title)
        safe_title = safe_title.replace(' ', '_')
        filename = f"{safe_title}_{book['id']}.txt"
        output_path = base_dir / filename

        # Skip if already downloaded
        if output_path.exists():
            print(f"  ⊙ Already exists: {output_path}")
            section_manifest.append({
                "title": book["title"],
                "author": ", ".join(a["name"] for a in book.get("authors", [])),
                "gutenberg_id": book["id"],
                "filename": filename,
                "status": "already_exists"
            })
            downloaded_count += 1
            time.sleep(RATE_LIMIT_SECONDS)
            continue

        # Download
        if download_plain_text(book, output_path):
            section_manifest.append({
                "title": book["title"],
                "author": ", ".join(a["name"] for a in book.get("authors", [])),
                "gutenberg_id": book["id"],
                "filename": filename,
                "status": "downloaded",
                "url": book.get("formats", {}).get("text/plain; charset=utf-8")
            })
            downloaded_count += 1
        else:
            section_manifest.append({
                "title": title,
                "author": author,
                "gutenberg_id": book.get("id"),
                "status": "download_failed"
            })

        # Rate limiting
        time.sleep(RATE_LIMIT_SECONDS)

    # Update manifest
    manifest[section_name] = {
        "total_requested": len(book_list),
        "successfully_downloaded": downloaded_count,
        "books": section_manifest
    }

    print(f"\n{'='*60}")
    print(f"Section '{section_name}' complete: {downloaded_count}/{len(book_list)} downloaded")
    print('='*60)

    return downloaded_count


def download_all_corpus(base_only: bool = False, specialization: Optional[str] = None) -> None:
    """
    Download all corpus materials.

    Args:
        base_only: If True, only download base corpus
        specialization: If specified, only download this specialization
    """
    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gutendex_api": GUTENDEX_API,
        "rate_limit_seconds": RATE_LIMIT_SECONDS,
        "sections": {}
    }

    total_downloaded = 0

    # Determine what to download
    if specialization:
        # Single specialization
        if specialization not in CORPUS_BOOKS:
            print(f"Error: Unknown specialization '{specialization}'")
            print(f"Available: {', '.join(k for k in CORPUS_BOOKS.keys() if k != 'base_corpus')}")
            return

        sections_to_download = {specialization: CORPUS_BOOKS[specialization]}
        base_dir = DATA_DIR / "specializations" / specialization

    elif base_only:
        # Base corpus only
        sections_to_download = {"base_corpus": CORPUS_BOOKS["base_corpus"]}
        base_dir = DATA_DIR / "base_corpus" / "books"

    else:
        # Everything
        sections_to_download = CORPUS_BOOKS.copy()

    # Download each section
    for section_name, book_list in sections_to_download.items():
        if section_name == "base_corpus":
            section_dir = DATA_DIR / "base_corpus" / "books"
        else:
            section_dir = DATA_DIR / "specializations" / section_name

        count = download_corpus_section(section_name, book_list, section_dir, manifest["sections"])
        total_downloaded += count

    # Save manifest
    MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_FILE, 'w') as f:
        json.dump(manifest, f, indent=2)

    print(f"\n{'='*60}")
    print(f"DOWNLOAD COMPLETE")
    print('='*60)
    print(f"Total books downloaded: {total_downloaded}")
    print(f"Manifest saved: {MANIFEST_FILE}")
    print(f"\nNext steps:")
    print(f"  1. Review manifest: {MANIFEST_FILE}")
    print(f"  2. Add Wikipedia articles (separate script)")
    print(f"  3. Add programming docs (GitHub, documentation sites)")
    print(f"  4. Build iteration constructor")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Download corpus materials using Gutendex API"
    )
    parser.add_argument(
        "--base-only",
        action="store_true",
        help="Only download base corpus materials"
    )
    parser.add_argument(
        "--specialization",
        type=str,
        choices=["logic", "mathematics", "reason", "ethics", "civics", "programming"],
        help="Download only specified specialization"
    )
    args = parser.parse_args()

    print("="*60)
    print("Phase 3 Corpus Downloader (Gutendex API)")
    print("="*60)
    print(f"Data directory: {DATA_DIR}")
    print(f"Rate limit: {RATE_LIMIT_SECONDS} seconds between requests")
    print("="*60)

    try:
        download_all_corpus(
            base_only=args.base_only,
            specialization=args.specialization
        )

    except KeyboardInterrupt:
        print("\n\nDownload interrupted by user")
        print(f"Partial manifest (if any): {MANIFEST_FILE}")

    except Exception as e:
        print(f"\n\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
