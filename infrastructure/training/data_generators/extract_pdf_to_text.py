#!/usr/bin/env python3
"""
Simple PDF to text extractor for programming books.
Uses PyMuPDF (fitz) for fast, simple text extraction.
"""

from pathlib import Path
import sys

try:
    import fitz  # PyMuPDF
except ImportError:
    print("ERROR: PyMuPDF not installed. Install with: pip install PyMuPDF")
    sys.exit(1)


def extract_pdf_to_text(pdf_path: Path, output_path: Path = None) -> str:
    """
    Extract text from PDF using PyMuPDF.

    Args:
        pdf_path: Path to PDF file
        output_path: Optional path to save text file

    Returns:
        Extracted text as string
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    print(f"Extracting text from: {pdf_path.name}")

    doc = fitz.open(str(pdf_path))
    text_parts = []

    try:
        total_pages = len(doc)
        print(f"  Pages: {total_pages}")

        for page_num in range(total_pages):
            page = doc[page_num]
            text = page.get_text()

            if text.strip():
                text_parts.append(text)

            if (page_num + 1) % 10 == 0:
                print(f"  Extracted {page_num + 1} / {total_pages} pages...")

        full_text = "\n\n".join(text_parts)

        # Save to file if output path provided
        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(full_text, encoding='utf-8')
            size_kb = len(full_text.encode('utf-8')) / 1024
            print(f"  ✓ Saved to: {output_path} ({size_kb:.1f} KB)")

        return full_text

    finally:
        doc.close()


def main():
    """Extract the programming books to text format."""
    base_dir = Path("/home/todd/olympus/models/BDH")
    output_dir = Path(__file__).parent.parent.parent.parent / "training-datasets/pedagogies/sources/programming"

    # Books to extract
    books = [
        ("Tiny Introduction to JavaScript [2nd ed].pdf", "JavaScript_Intro.txt"),
        ("Python for Kids_ A Playful Introduction to Programming [Briggs 2012-12-22].pdf", "Python_for_Kids.txt"),
    ]

    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PDF to Text Extraction")
    print("=" * 70)
    print()

    for pdf_name, txt_name in books:
        pdf_path = base_dir / pdf_name
        output_path = output_dir / txt_name

        if not pdf_path.exists():
            print(f"⚠ Not found: {pdf_path}")
            print()
            continue

        try:
            extract_pdf_to_text(pdf_path, output_path)
            print()
        except Exception as e:
            print(f"  ✗ Error: {e}")
            print()

    print("=" * 70)
    print("✓ Extraction complete")
    print("=" * 70)
    print(f"Output directory: {output_dir}/")


if __name__ == "__main__":
    main()
