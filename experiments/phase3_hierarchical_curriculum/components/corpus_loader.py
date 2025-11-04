"""
Component 1: Corpus Loader

Load corpus files (books, code) into Document primitives.

Created: 2025-11-04
"""

from pathlib import Path
from typing import List, Optional
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from primitives.data_structures import Document


class CorpusLoader:
    """
    Load corpus files into Document primitives.

    Responsibility: Read files from disk and create Document primitives.
    No processing - just load raw bytes and metadata.
    """

    def __init__(self, data_dir: Path):
        """
        Initialize corpus loader.

        Args:
            data_dir: Root data directory (contains base_corpus/, specializations/)
        """
        self.data_dir = data_dir
        self.base_corpus_dir = data_dir / "base_corpus" / "books"
        self.specializations_dir = data_dir / "specializations"

    def load_file(self, path: Path, specialization: Optional[str] = None) -> Document:
        """
        Load single file into Document primitive.

        Args:
            path: Path to file
            specialization: Optional specialization name

        Returns:
            Document primitive with raw content
        """
        content = path.read_bytes()
        title = path.stem  # Filename without extension

        return Document(
            title=title,
            source_path=path,
            specialization=specialization,
            content=content
        )

    def load_base_corpus(self) -> List[Document]:
        """
        Load all files from base corpus.

        Returns:
            List of Document primitives (no specialization)
        """
        documents = []

        if not self.base_corpus_dir.exists():
            print(f"Warning: Base corpus directory not found: {self.base_corpus_dir}")
            return documents

        # Load all .txt files from base corpus
        for txt_file in sorted(self.base_corpus_dir.glob("*.txt")):
            doc = self.load_file(txt_file, specialization=None)
            documents.append(doc)
            print(f"  Loaded: {doc.title} ({len(doc.content)} bytes)")

        return documents

    def load_specialization(self, name: str) -> List[Document]:
        """
        Load all files for a specialization.

        Args:
            name: Specialization name (logic, mathematics, reason, ethics, civics, programming)

        Returns:
            List of Document primitives with specialization set
        """
        spec_dir = self.specializations_dir / name
        documents = []

        if not spec_dir.exists():
            print(f"Warning: Specialization directory not found: {spec_dir}")
            return documents

        # Load all .txt files from specialization directory
        for txt_file in sorted(spec_dir.glob("*.txt")):
            doc = self.load_file(txt_file, specialization=name)
            documents.append(doc)
            print(f"  Loaded: {doc.title} ({len(doc.content)} bytes) [{name}]")

        # For programming specialization, also load code files
        if name == "programming":
            # Python files
            python_dir = spec_dir / "python"
            if python_dir.exists():
                for py_file in sorted(python_dir.glob("*.py")):
                    doc = self.load_file(py_file, specialization=name)
                    documents.append(doc)
                    print(f"  Loaded: {doc.title} ({len(doc.content)} bytes) [programming/python]")

            # C++ files
            cpp_dir = spec_dir / "cpp"
            if cpp_dir.exists():
                for cpp_file in sorted(cpp_dir.glob("*.cpp")):
                    doc = self.load_file(cpp_file, specialization=name)
                    documents.append(doc)
                    print(f"  Loaded: {doc.title} ({len(doc.content)} bytes) [programming/cpp]")

        return documents

    def load_all(self) -> List[Document]:
        """
        Load entire corpus (base + all specializations).

        Returns:
            List of all Document primitives
        """
        documents = []

        print("\n=== Loading Base Corpus ===")
        documents.extend(self.load_base_corpus())

        print(f"\n=== Loading Specializations ===")
        specializations = ["logic", "mathematics", "reason", "ethics", "civics", "programming"]

        for spec in specializations:
            print(f"\n{spec.upper()}:")
            documents.extend(self.load_specialization(spec))

        print(f"\n=== Corpus Loading Complete ===")
        print(f"Total documents loaded: {len(documents)}")
        print(f"Total bytes: {sum(len(d.content) for d in documents):,}")

        return documents


if __name__ == "__main__":
    # Test corpus loader
    data_dir = Path(__file__).parent.parent / "data"
    loader = CorpusLoader(data_dir)

    print("Testing Corpus Loader...")
    documents = loader.load_all()

    # Summary by specialization
    print("\n=== Summary by Specialization ===")
    from collections import defaultdict
    by_spec = defaultdict(list)

    for doc in documents:
        by_spec[doc.specialization or "base"].append(doc)

    for spec, docs in sorted(by_spec.items()):
        total_bytes = sum(len(d.content) for d in docs)
        print(f"{spec:15s}: {len(docs):3d} documents, {total_bytes:10,} bytes")
