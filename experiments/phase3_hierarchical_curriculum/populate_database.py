#!/usr/bin/env python3
"""
Populate PostgreSQL Database with 10,000 Iterations
Schema-Adapted Version - Maps component outputs to database requirements

Created: 2025-11-04
Updated: 2025-11-04 (Schema alignment)
"""

import sys
import time
from pathlib import Path
import psycopg2

sys.path.insert(0, str(Path(__file__).parent))

from components.corpus_loader import CorpusLoader
from components.text_segmenter import TextSegmenter
from components.character_extractor import CharacterExtractor
from components.vocabulary_extractor import VocabularyExtractor
from components.syllable_extractor import SyllableExtractor
from components.arithmetic_generator import ArithmeticGenerator
from components.iteration_builder import IterationBuilder


# ============================================================================
# Field Mapping Functions
# ============================================================================

def map_pos_to_grammar_group(pos_tag: str) -> int:
    """
    Map NLTK POS tag to grammar group (1-10).
    
    Groups:
        1: Nouns (NN, NNS, NNP, NNPS)
        2: Verbs (VB, VBD, VBG, VBN, VBP, VBZ)
        3: Adjectives (JJ, JJR, JJS)
        4: Adverbs (RB, RBR, RBS)
        5: Pronouns (PRP, PRP$, WP, WP$)
        6: Prepositions (IN, TO)
        7: Conjunctions (CC)
        8: Determiners (DT, WDT, PDT)
        9: Modals (MD)
       10: Other (UH, FW, SYM, LS, etc.)
    """
    if pos_tag.startswith('NN'):
        return 1
    elif pos_tag.startswith('VB'):
        return 2
    elif pos_tag.startswith('JJ'):
        return 3
    elif pos_tag.startswith('RB'):
        return 4
    elif pos_tag in ('PRP', 'PRP$', 'WP', 'WP$'):
        return 5
    elif pos_tag in ('IN', 'TO'):
        return 6
    elif pos_tag == 'CC':
        return 7
    elif pos_tag in ('DT', 'WDT', 'PDT'):
        return 8
    elif pos_tag == 'MD':
        return 9
    else:
        return 10


def determine_grammar_focus(words) -> int:
    """Determine primary grammar focus for sentence (1-10)."""
    if not words:
        return 1
    
    # Use most common grammar group
    from collections import Counter
    groups = [map_pos_to_grammar_group(w.grammar_tag) for w in words]
    most_common = Counter(groups).most_common(1)[0][0]
    return most_common


def determine_abstraction_level(iteration_num: int) -> int:
    """
    Determine abstraction level (1-5) based on iteration progress.
    
    Levels:
        1: Concrete/basic (iterations 1-2000)
        2: Elementary (iterations 2001-4000)
        3: Intermediate (iterations 4001-6000)
        4: Advanced (iterations 6001-8000)
        5: Abstract/expert (iterations 8001-10000)
    """
    if iteration_num <= 2000:
        return 1
    elif iteration_num <= 4000:
        return 2
    elif iteration_num <= 6000:
        return 3
    elif iteration_num <= 8000:
        return 4
    else:
        return 5


def determine_mastery_level(iteration_num: int, specialization_id: int = None) -> int:
    """
    Determine mastery level (1-6) based on iteration progress.
    
    Levels:
        1: Novice (iterations 1-1667)
        2: Beginner (iterations 1668-3333)
        3: Intermediate (iterations 3334-5000)
        4: Advanced (iterations 5001-6667)
        5: Expert (iterations 6668-8333)
        6: Master (iterations 8334-10000)
    """
    if iteration_num <= 1667:
        return 1
    elif iteration_num <= 3333:
        return 2
    elif iteration_num <= 5000:
        return 3
    elif iteration_num <= 6667:
        return 4
    elif iteration_num <= 8333:
        return 5
    else:
        return 6


class DatabasePopulator:
    """Populate database with schema-adapted iteration data."""

    def __init__(self, db_name='bdh_phase3_pretraining', db_user='todd'):
        self.db_name = db_name
        self.db_user = db_user
        self.conn = None

    def connect(self):
        if not self.conn or self.conn.closed:
            self.conn = psycopg2.connect(
                dbname=self.db_name,
                user=self.db_user,
                host='/var/run/postgresql'
            )

    def close(self):
        if self.conn and not self.conn.closed:
            self.conn.close()

    def populate_iteration(self, iteration, cursor, source_corpus: str):
        """Insert iteration with proper schema mapping."""
        
        # Determine specialization
        spec_map = {
            'logic': 1,
            'mathematics': 2,
            'reason': 3,
            'ethics': 4,
            'civics': 5,
            'programming': 6
        }
        
        specialization_id = None
        is_base_corpus = True
        
        if source_corpus != "base":
            specialization_id = spec_map.get(source_corpus)
            is_base_corpus = False

        # Insert iterations table
        cursor.execute("""
            INSERT INTO iterations (
                iteration_number, operation_type, tracked_char_byte,
                accumulated_count, char_occurrence_count, operation_result,
                had_overflow, went_negative, division_floor, recovery_action,
                char_start_offset, repetition_count,
                specialization_id, is_base_corpus, curriculum_level
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING iteration_id
        """, (
            iteration.iteration_number,
            iteration.arithmetic.operation_type,
            iteration.arithmetic.tracked_char_byte,
            iteration.arithmetic.accumulated_count,
            iteration.arithmetic.char_occurrence_count,
            iteration.arithmetic.operation_result,
            iteration.arithmetic.had_overflow,
            iteration.arithmetic.went_negative,
            iteration.arithmetic.division_floor,
            iteration.arithmetic.recovery_action,
            iteration.char_start_offset % 10,  # Constrain to 0-9
            iteration.iteration_number,  # repetition_count = iteration_number
            specialization_id,
            is_base_corpus,
            0  # Single curriculum level for Phase 3
        ))

        iteration_id = cursor.fetchone()[0]

        # Insert iteration_characters (256 rows)
        for char in iteration.characters:
            cursor.execute("""
                INSERT INTO iteration_characters (
                    iteration_id, char_byte, char_position, repetition_index
                ) VALUES (%s, %s, %s, %s)
            """, (
                iteration_id,
                char.byte_value,
                char.position % 256,  # Constrain to 0-255
                max(1, char.count_in_segment)  # >= 1
            ))

        # Insert iteration_syllables
        for syl in iteration.syllables:
            cursor.execute("""
                INSERT INTO iteration_syllables (
                    iteration_id, syllable, syllable_position,
                    is_operation_marker, from_word
                ) VALUES (%s, %s, %s, %s, %s)
            """, (
                iteration_id,
                syl.text if len(syl.text) > 0 else "x",  # Min length 1
                syl.position,
                syl.is_operation_marker,
                syl.from_word
            ))

        # Insert iteration_words
        for word in iteration.words:
            grammar_group = map_pos_to_grammar_group(word.grammar_tag)
            cursor.execute("""
                INSERT INTO iteration_words (
                    iteration_id, word, word_position,
                    grammar_group, is_oov, source_corpus
                ) VALUES (%s, %s, %s, %s, %s, %s)
            """, (
                iteration_id,
                word.text if len(word.text) > 0 else "x",  # Min length 1
                word.position,
                grammar_group,
                False,  # Assume not out-of-vocabulary
                source_corpus
            ))

        # Insert iteration_sentences
        grammar_focus = determine_grammar_focus(iteration.words)
        for sent in iteration.sentences:
            token_count = len(iteration.words)
            cursor.execute("""
                INSERT INTO iteration_sentences (
                    iteration_id, sentence, sentence_position,
                    grammar_focus, source_corpus, token_count
                ) VALUES (%s, %s, %s, %s, %s, %s)
            """, (
                iteration_id,
                sent.text if len(sent.text) > 0 else "x",  # Min length 1
                sent.position,
                grammar_focus,
                source_corpus,
                token_count
            ))

        # Insert iteration_paragraphs
        abstraction_level = determine_abstraction_level(iteration.iteration_number)
        for para in iteration.paragraphs:
            token_count = len(iteration.words)
            cursor.execute("""
                INSERT INTO iteration_paragraphs (
                    iteration_id, paragraph, paragraph_position,
                    abstraction_level, source_corpus, source_title, token_count
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)
            """, (
                iteration_id,
                para.text if len(para.text) > 0 else "x",  # Min length 1
                para.position,
                abstraction_level,
                source_corpus,
                iteration.documents[0].title if iteration.documents else "Unknown",
                token_count
            ))

        # Insert iteration_documents
        mastery_level = determine_mastery_level(iteration.iteration_number, specialization_id)
        for doc in iteration.documents:
            # Ensure minimum 100 characters
            doc_text = doc.content.decode('utf-8', errors='replace')
            if len(doc_text) < 100:
                doc_text = doc_text + " " * (100 - len(doc_text))
            
            cursor.execute("""
                INSERT INTO iteration_documents (
                    iteration_id, document_text, document_position,
                    document_type, source_title, source_author,
                    mastery_level, source_corpus, token_count
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, (
                iteration_id,
                doc_text[:1000],  # Limit for performance
                0,
                "book" if source_corpus == "base" else "specialized",
                doc.title,
                "Various",  # Default author
                mastery_level,
                source_corpus,
                len(iteration.words)
            ))

        return iteration_id

    def run(self, max_iterations=10000):
        """Main population loop."""
        print(f"\n{'='*70}")
        print(f"DATABASE POPULATION - {max_iterations:,} Iterations")
        print(f"{'='*70}")

        # Initialize components
        print("\nInitializing components...")
        data_dir = Path(__file__).parent / "data"
        corpus_loader = CorpusLoader(data_dir)
        text_segmenter = TextSegmenter(target_size=512)
        char_extractor = CharacterExtractor()
        vocab_extractor = VocabularyExtractor()
        syllable_extractor = SyllableExtractor()
        arithmetic_generator = ArithmeticGenerator(initial_N=1, overflow_threshold=10000)

        iteration_builder = IterationBuilder(
            char_extractor=char_extractor,
            vocab_extractor=vocab_extractor,
            syllable_extractor=syllable_extractor,
            arithmetic_generator=arithmetic_generator
        )

        # Load corpus
        print("\nLoading corpus...")
        documents = corpus_loader.load_all()
        print(f"  Loaded: {len(documents)} documents")

        # Segment
        print("\nSegmenting documents...")
        all_segments = []
        segment_to_doc = {}
        for doc in documents:
            segments = text_segmenter.segment(doc)
            for seg in segments:
                all_segments.append(seg)
                segment_to_doc[id(seg)] = doc

        print(f"  Total segments: {len(all_segments):,}")

        # Connect
        print("\nConnecting to database...")
        self.connect()

        # Generate iterations
        print(f"\n{'='*70}")
        print("GENERATING ITERATIONS")
        print(f"{'='*70}")
        print(f"{'Iter':<8} {'Op':<8} {'Char':<6} {'N→':<8} {'Cnt':<5} {'N':<8} {'Time':<8}")
        print("-" * 70)

        start_time = time.time()
        cursor = self.conn.cursor()

        try:
            for iteration_num in range(1, max_iterations + 1):
                iter_start = time.time()

                # Cycle through segments
                segment_index = (iteration_num - 1) % len(all_segments)
                segment = all_segments[segment_index]
                document = segment_to_doc[id(segment)]

                # Determine source corpus
                if document.specialization:
                    source_corpus = document.specialization
                else:
                    source_corpus = "base"

                # Build iteration
                iteration = iteration_builder.build(
                    iteration_number=iteration_num,
                    segment=segment,
                    document=document,
                    specialization_id=None
                )

                # Populate database
                iteration_id = self.populate_iteration(iteration, cursor, source_corpus)

                # Commit every 100 iterations
                if iteration_num % 100 == 0:
                    self.conn.commit()

                iter_time = time.time() - iter_start

                # Print progress
                if iteration_num <= 20 or iteration_num % 100 == 0:
                    arith = iteration.arithmetic
                    char_repr = chr(arith.tracked_char_byte) if 32 <= arith.tracked_char_byte < 127 else f"\\x{arith.tracked_char_byte:02x}"

                    print(f"{iteration_num:<8} {arith.operation_type[:7]:<8} {char_repr:<6} "
                          f"{arith.accumulated_count:<8} {arith.char_occurrence_count:<5} "
                          f"{arith.operation_result:<8} {iter_time*1000:.1f}ms")

                # Progress report
                if iteration_num % 1000 == 0:
                    elapsed = time.time() - start_time
                    avg_time = elapsed / iteration_num
                    remaining = (max_iterations - iteration_num) * avg_time

                    print(f"\n{'─'*70}")
                    print(f"Progress: {iteration_num:,}/{max_iterations:,} ({iteration_num/max_iterations*100:.1f}%) | "
                          f"Elapsed: {elapsed/60:.1f}min | "
                          f"ETA: {remaining/60:.1f}min")
                    print(f"{'─'*70}\n")
                    print(f"{'Iter':<8} {'Op':<8} {'Char':<6} {'N→':<8} {'Cnt':<5} {'N':<8} {'Time':<8}")
                    print("-" * 70)

            # Final commit
            self.conn.commit()

        except Exception as e:
            print(f"\n✗ Error: {e}")
            import traceback
            traceback.print_exc()
            self.conn.rollback()
            raise

        finally:
            cursor.close()

        total_time = time.time() - start_time

        print(f"\n{'='*70}")
        print(f"✓ COMPLETE: {max_iterations:,} iterations")
        print(f"{'='*70}")
        print(f"Total time:    {total_time/60:.2f}min")
        print(f"Avg per iter:  {total_time/max_iterations*1000:.2f}ms")
        print(f"Throughput:    {max_iterations/total_time:.1f} iter/s")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--max-iters', type=int, default=10000)
    args = parser.parse_args()

    populator = DatabasePopulator()

    try:
        populator.run(max_iterations=args.max_iters)
    finally:
        populator.close()

    print("\n✓ Population complete")
