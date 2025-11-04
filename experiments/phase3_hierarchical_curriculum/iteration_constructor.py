"""
Main Orchestrator: Iteration Constructor

Composes all 8 components to generate 10,000 iterations and populate PostgreSQL.

Algorithm:
    1. Load corpus (base + specializations)
    2. Segment all documents into ~512-byte chunks
    3. Generate 10,000 iterations (cycling through segments)
    4. For each iteration:
        - Build Iteration composite (all primitives)
        - Populate PostgreSQL (all tables)
    5. Track progress and validate

Created: 2025-11-04
"""

from pathlib import Path
from typing import List, Optional
import sys
import psycopg2
import time
from dataclasses import asdict

sys.path.insert(0, str(Path(__file__).parent))

from primitives.data_structures import TextSegment, Iteration, Document
from components.corpus_loader import CorpusLoader
from components.text_segmenter import TextSegmenter
from components.character_extractor import CharacterExtractor
from components.vocabulary_extractor import VocabularyExtractor
from components.syllable_extractor import SyllableExtractor
from components.arithmetic_generator import ArithmeticGenerator
from components.iteration_builder import IterationBuilder
from components.iteration_populator import IterationPopulator


class IterationConstructor:
    """
    Main orchestrator - composes all 8 components.

    Responsibility: Generate 10,000 iterations and populate PostgreSQL.
    """

    def __init__(self, data_dir: Path, db_config: dict):
        """
        Initialize with all components (dependency injection).

        Args:
            data_dir: Path to data directory (contains corpus)
            db_config: PostgreSQL connection config
        """
        self.data_dir = data_dir
        self.db_config = db_config

        # Initialize all 8 components
        print("Initializing components...")

        # Component 1: Corpus Loader
        self.corpus_loader = CorpusLoader(data_dir)

        # Component 2: Text Segmenter
        self.text_segmenter = TextSegmenter(target_size=512)

        # Component 3: Character Extractor
        self.char_extractor = CharacterExtractor()

        # Component 4: Vocabulary Extractor
        self.vocab_extractor = VocabularyExtractor()

        # Component 5: Syllable Extractor
        self.syllable_extractor = SyllableExtractor()

        # Component 6: Arithmetic Generator
        self.arithmetic_generator = ArithmeticGenerator(initial_N=1, overflow_threshold=10000)

        # Component 7: Iteration Builder
        self.iteration_builder = IterationBuilder(
            char_extractor=self.char_extractor,
            vocab_extractor=self.vocab_extractor,
            syllable_extractor=self.syllable_extractor,
            arithmetic_generator=self.arithmetic_generator
        )

        # Component 8: PostgreSQL Populator
        self.populator = IterationPopulator(db_config)

        print("✓ All components initialized")

    def load_and_segment_corpus(self) -> tuple[List[TextSegment], List[Document]]:
        """
        Load corpus and segment into ~512-byte chunks.

        Returns:
            (segments, documents) tuple
        """
        print("\n=== Loading Corpus ===")
        documents = self.corpus_loader.load_all()
        print(f"Loaded {len(documents)} documents")

        # Calculate total size
        total_bytes = sum(len(doc.content) for doc in documents)
        print(f"Total corpus size: {total_bytes:,} bytes ({total_bytes / 1024 / 1024:.2f} MB)")

        print("\n=== Segmenting Documents ===")
        all_segments = []
        for doc in documents:
            segments = self.text_segmenter.segment(doc)
            all_segments.extend(segments)
            print(f"  {doc.title[:50]:50s} → {len(segments):4d} segments")

        print(f"\n✓ Total segments: {len(all_segments):,}")
        return all_segments, documents

    def construct_all(self, max_iterations: int = 10000):
        """
        Main entry point: Generate all 10,000 iterations.

        Algorithm:
            1. Load and segment corpus
            2. Create segment → document mapping
            3. For each iteration (1 to 10,000):
                - Select next segment (cycle if needed)
                - Build Iteration composite
                - Populate PostgreSQL
                - Track progress

        Args:
            max_iterations: Number of iterations to generate (default: 10,000)
        """
        print(f"\n{'='*70}")
        print(f"ITERATION CONSTRUCTOR - Generating {max_iterations:,} Iterations")
        print(f"{'='*70}")

        # 1. Load and segment corpus
        segments, documents = self.load_and_segment_corpus()

        # 2. Create segment → document mapping
        print("\n=== Creating Segment → Document Mapping ===")
        segment_to_doc = {}
        for doc in documents:
            doc_segments = self.text_segmenter.segment(doc)
            for seg in doc_segments:
                segment_to_doc[id(seg)] = doc

        # Map to actual segments from all_segments
        segment_doc_pairs = []
        for seg in segments:
            # Find matching document by source path and offset
            matching_doc = next(
                (doc for doc in documents if doc.source_path == seg.source_file),
                None
            )
            if matching_doc:
                segment_doc_pairs.append((seg, matching_doc))

        print(f"✓ Mapped {len(segment_doc_pairs)} segment-document pairs")

        # 3. Connect to database
        print("\n=== Connecting to PostgreSQL ===")
        self.populator.connect()
        print("✓ Connected to database")

        # 4. Generate iterations
        print(f"\n=== Generating {max_iterations:,} Iterations ===")
        print(f"{'Iter':<8} {'Op':<8} {'Char':<6} {'N→':<8} {'Cnt':<5} {'N':<8} {'Segment':<40} {'DB ID':<8} {'Time':<8}")
        print("-" * 110)

        start_time = time.time()
        last_report_time = start_time

        for iteration_num in range(1, max_iterations + 1):
            iter_start = time.time()

            # Cycle through segments (wrap around if more iterations than segments)
            segment_index = (iteration_num - 1) % len(segment_doc_pairs)
            segment, document = segment_doc_pairs[segment_index]

            # Determine specialization_id (if document has specialization)
            specialization_id = None
            if document.specialization:
                # Map specialization name to ID (1-6)
                spec_map = {
                    'mathematics': 1,
                    'reasoning': 2,
                    'os_and_code': 3,
                    'music': 4,
                    'audio': 5,
                    'visual_arts': 6
                }
                specialization_id = spec_map.get(document.specialization)

            # Build Iteration composite (Component 7)
            iteration = self.iteration_builder.build(
                iteration_number=iteration_num,
                segment=segment,
                document=document,
                specialization_id=specialization_id
            )

            # Populate PostgreSQL (Component 8)
            iteration_id = self.populator.populate(iteration)

            iter_time = time.time() - iter_start

            # Print progress (every iteration for first 20, then every 100)
            if iteration_num <= 20 or iteration_num % 100 == 0:
                arith = iteration.arithmetic
                char_repr = chr(arith.tracked_char_byte) if 32 <= arith.tracked_char_byte < 127 else f"\\x{arith.tracked_char_byte:02x}"

                segment_info = f"{document.title[:35]}:{segment.char_offset}"

                print(f"{iteration_num:<8} {arith.operation_type[:7]:<8} {char_repr:<6} "
                      f"{arith.accumulated_count:<8} {arith.char_occurrence_count:<5} "
                      f"{arith.operation_result:<8} {segment_info:<40} {iteration_id:<8} {iter_time*1000:.1f}ms")

            # Progress report every 1000 iterations
            if iteration_num % 1000 == 0:
                elapsed = time.time() - start_time
                avg_time = elapsed / iteration_num
                remaining = (max_iterations - iteration_num) * avg_time

                print(f"\n{'─'*110}")
                print(f"Progress: {iteration_num:,}/{max_iterations:,} ({iteration_num/max_iterations*100:.1f}%) | "
                      f"Elapsed: {elapsed:.1f}s | "
                      f"Avg: {avg_time*1000:.1f}ms/iter | "
                      f"ETA: {remaining:.1f}s")
                print(f"{'─'*110}\n")
                print(f"{'Iter':<8} {'Op':<8} {'Char':<6} {'N→':<8} {'Cnt':<5} {'N':<8} {'Segment':<40} {'DB ID':<8} {'Time':<8}")
                print("-" * 110)

        # 5. Finalize
        total_time = time.time() - start_time
        self.populator.close()

        print(f"\n{'='*70}")
        print(f"✓ COMPLETE: Generated {max_iterations:,} iterations")
        print(f"{'='*70}")
        print(f"Total time:    {total_time:.2f}s")
        print(f"Avg per iter:  {total_time/max_iterations*1000:.2f}ms")
        print(f"Throughput:    {max_iterations/total_time:.1f} iter/s")
        print(f"\nDatabase: {self.db_config['database']}")
        print(f"Host:     {self.db_config['host']}")

    def validate_dataset(self) -> dict:
        """
        Validate generated dataset.

        Checks:
            - Total iteration count
            - Operation distribution (should be 25% each)
            - Specialization distribution
            - Character tracking coverage
            - Arithmetic primitive statistics

        Returns:
            Validation report dict
        """
        print(f"\n{'='*70}")
        print("DATASET VALIDATION")
        print(f"{'='*70}")

        self.populator.connect()
        cursor = self.populator.conn.cursor()

        # 1. Total iteration count
        cursor.execute("SELECT COUNT(*) FROM iterations")
        total_count = cursor.fetchone()[0]
        print(f"\n1. Total iterations: {total_count:,}")

        # 2. Operation distribution
        cursor.execute("""
            SELECT operation_type, COUNT(*) as count
            FROM iterations
            GROUP BY operation_type
            ORDER BY operation_type
        """)
        print("\n2. Operation distribution:")
        for op_type, count in cursor.fetchall():
            pct = count / total_count * 100
            print(f"   {op_type:10s}: {count:5d} ({pct:5.1f}%)")

        # 3. Specialization distribution
        cursor.execute("""
            SELECT
                CASE
                    WHEN specialization_id IS NULL THEN 'base_corpus'
                    WHEN specialization_id = 1 THEN 'mathematics'
                    WHEN specialization_id = 2 THEN 'reasoning'
                    WHEN specialization_id = 3 THEN 'os_and_code'
                    WHEN specialization_id = 4 THEN 'music'
                    WHEN specialization_id = 5 THEN 'audio'
                    WHEN specialization_id = 6 THEN 'visual_arts'
                END as spec,
                COUNT(*) as count
            FROM iterations
            GROUP BY specialization_id
            ORDER BY count DESC
        """)
        print("\n3. Specialization distribution:")
        for spec, count in cursor.fetchall():
            pct = count / total_count * 100
            print(f"   {spec:15s}: {count:5d} ({pct:5.1f}%)")

        # 4. Character tracking coverage
        cursor.execute("""
            SELECT COUNT(DISTINCT tracked_char_byte) as unique_chars
            FROM iterations
        """)
        unique_chars = cursor.fetchone()[0]
        print(f"\n4. Character tracking coverage: {unique_chars} unique bytes tracked")

        # 5. Arithmetic statistics
        cursor.execute("""
            SELECT
                MIN(accumulated_count) as min_n,
                MAX(accumulated_count) as max_n,
                AVG(accumulated_count) as avg_n,
                MIN(operation_result) as min_result,
                MAX(operation_result) as max_result,
                AVG(operation_result) as avg_result,
                SUM(CASE WHEN had_overflow THEN 1 ELSE 0 END) as overflow_count,
                SUM(CASE WHEN went_negative THEN 1 ELSE 0 END) as negative_count
            FROM iterations
        """)
        stats = cursor.fetchone()
        print("\n5. Arithmetic statistics:")
        print(f"   N (accumulated): min={stats[0]}, max={stats[1]}, avg={stats[2]:.1f}")
        print(f"   Result:          min={stats[3]}, max={stats[4]}, avg={stats[5]:.1f}")
        print(f"   Overflows:       {stats[6]} ({stats[6]/total_count*100:.1f}%)")
        print(f"   Negatives:       {stats[7]} ({stats[7]/total_count*100:.1f}%)")

        # 6. Syllable counts
        cursor.execute("""
            SELECT
                COUNT(*) as total_syllables,
                SUM(CASE WHEN is_operation_marker THEN 1 ELSE 0 END) as operation_markers
            FROM iteration_syllables
        """)
        syl_total, syl_markers = cursor.fetchone()
        print(f"\n6. Syllable statistics:")
        print(f"   Total syllables:      {syl_total:,}")
        print(f"   Operation markers:    {syl_markers:,} (1 per iteration)")
        print(f"   Vocabulary syllables: {syl_total - syl_markers:,}")

        # 7. Word counts
        cursor.execute("SELECT COUNT(*) FROM iteration_words")
        word_count = cursor.fetchone()[0]
        print(f"\n7. Total words: {word_count:,}")

        self.populator.close()

        print(f"\n{'='*70}")
        print("✓ Validation complete")
        print(f"{'='*70}\n")

        return {
            'total_iterations': total_count,
            'unique_chars_tracked': unique_chars,
            'total_syllables': syl_total,
            'total_words': word_count,
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Iteration Constructor - Generate 10,000 iterations")
    parser.add_argument('--max-iters', type=int, default=10000,
                        help='Maximum iterations to generate (default: 10,000)')
    parser.add_argument('--validate-only', action='store_true',
                        help='Only run validation (skip generation)')
    parser.add_argument('--db-host', type=str, default='localhost',
                        help='PostgreSQL host (default: localhost)')
    parser.add_argument('--db-port', type=int, default=5432,
                        help='PostgreSQL port (default: 5432)')
    parser.add_argument('--db-name', type=str, default='phase3_curriculum',
                        help='Database name (default: phase3_curriculum)')
    parser.add_argument('--db-user', type=str, default='todd',
                        help='Database user (default: todd)')
    parser.add_argument('--db-password', type=str, default='',
                        help='Database password (default: empty)')

    args = parser.parse_args()

    # Database config
    db_config = {
        'host': args.db_host,
        'port': args.db_port,
        'database': args.db_name,
        'user': args.db_user,
        'password': args.db_password
    }

    # Data directory
    data_dir = Path(__file__).parent / "data"

    # Create constructor
    constructor = IterationConstructor(data_dir, db_config)

    if args.validate_only:
        # Validation only
        constructor.validate_dataset()
    else:
        # Generate iterations
        constructor.construct_all(max_iterations=args.max_iters)

        # Then validate
        print("\n")
        constructor.validate_dataset()

    print("✓ All operations complete")
