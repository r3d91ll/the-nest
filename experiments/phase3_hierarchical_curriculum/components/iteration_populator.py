"""
Component 8: PostgreSQL Populator

Populate PostgreSQL from Iteration composite.

Created: 2025-11-04
"""

from pathlib import Path
from typing import Optional
import sys
import psycopg2

sys.path.insert(0, str(Path(__file__).parent.parent))

from primitives.data_structures import Iteration


class IterationPopulator:
    """
    Populate PostgreSQL from Iteration composite.

    Responsibility: Write Iteration to all PostgreSQL tables.
    """

    def __init__(self, db_config: dict):
        """
        Initialize with database config.

        Args:
            db_config: Database connection parameters
        """
        self.db_config = db_config
        self.conn = None

    def connect(self):
        """Establish database connection."""
        if not self.conn or self.conn.closed:
            self.conn = psycopg2.connect(**self.db_config)

    def close(self):
        """Close database connection."""
        if self.conn and not self.conn.closed:
            self.conn.close()

    def populate(self, iteration: Iteration) -> int:
        """
        Write Iteration to PostgreSQL.

        Algorithm:
            1. INSERT INTO iterations (main row) → get iteration_id
            2. INSERT INTO iteration_characters (256 rows)
            3. INSERT INTO iteration_syllables (operation marker + vocabulary)
            4. INSERT INTO iteration_words
            5. INSERT INTO iteration_sentences
            6. INSERT INTO iteration_paragraphs
            7. INSERT INTO iteration_documents
            8. COMMIT transaction

        Args:
            iteration: Iteration composite to write

        Returns:
            iteration_id (primary key)
        """
        self.connect()
        cursor = self.conn.cursor()

        try:
            # 1. INSERT iterations (main row)
            cursor.execute("""
                INSERT INTO iterations (
                    iteration_number,
                    specialization_id,
                    operation_type,
                    tracked_char_byte,
                    accumulated_count,
                    char_occurrence_count,
                    operation_result,
                    had_overflow,
                    went_negative,
                    division_floor,
                    recovery_action,
                    char_start_offset,
                    repetition_count
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING iteration_id
            """, (
                iteration.iteration_number,
                iteration.specialization_id,
                iteration.arithmetic.operation_type,
                iteration.arithmetic.tracked_char_byte,
                iteration.arithmetic.accumulated_count,
                iteration.arithmetic.char_occurrence_count,
                iteration.arithmetic.operation_result,
                iteration.arithmetic.had_overflow,
                iteration.arithmetic.went_negative,
                iteration.arithmetic.division_floor,
                iteration.arithmetic.recovery_action,
                iteration.char_start_offset,
                iteration.repetition_count
            ))

            iteration_id = cursor.fetchone()[0]

            # 2. INSERT iteration_characters (256 rows)
            for char in iteration.characters:
                cursor.execute("""
                    INSERT INTO iteration_characters (
                        iteration_id,
                        byte_value,
                        first_position,
                        count_in_iteration
                    ) VALUES (%s, %s, %s, %s)
                """, (
                    iteration_id,
                    char.byte_value,
                    char.position,
                    char.count_in_segment
                ))

            # 3. INSERT iteration_syllables
            for syl in iteration.syllables:
                cursor.execute("""
                    INSERT INTO iteration_syllables (
                        iteration_id,
                        syllable,
                        syllable_position,
                        is_operation_marker,
                        from_word
                    ) VALUES (%s, %s, %s, %s, %s)
                """, (
                    iteration_id,
                    syl.text,
                    syl.position,
                    syl.is_operation_marker,
                    syl.from_word
                ))

            # 4. INSERT iteration_words
            for word in iteration.words:
                cursor.execute("""
                    INSERT INTO iteration_words (
                        iteration_id,
                        word,
                        grammar_tag,
                        word_position
                    ) VALUES (%s, %s, %s, %s)
                """, (
                    iteration_id,
                    word.text,
                    word.grammar_tag,
                    word.position
                ))

            # 5. INSERT iteration_sentences
            for sent in iteration.sentences:
                cursor.execute("""
                    INSERT INTO iteration_sentences (
                        iteration_id,
                        sentence,
                        sentence_position
                    ) VALUES (%s, %s, %s)
                """, (
                    iteration_id,
                    sent.text,
                    sent.position
                ))

            # 6. INSERT iteration_paragraphs
            for para in iteration.paragraphs:
                cursor.execute("""
                    INSERT INTO iteration_paragraphs (
                        iteration_id,
                        paragraph,
                        paragraph_position
                    ) VALUES (%s, %s, %s)
                """, (
                    iteration_id,
                    para.text,
                    para.position
                ))

            # 7. INSERT iteration_documents
            for doc in iteration.documents:
                cursor.execute("""
                    INSERT INTO iteration_documents (
                        iteration_id,
                        document_title,
                        source_path
                    ) VALUES (%s, %s, %s)
                """, (
                    iteration_id,
                    doc.title,
                    str(doc.source_path)
                ))

            # 8. COMMIT
            self.conn.commit()
            cursor.close()

            return iteration_id

        except Exception as e:
            # Rollback on error
            self.conn.rollback()
            cursor.close()
            raise e


if __name__ == "__main__":
    print("PostgreSQL Populator - Test Mode")
    print("\nThis component requires a live PostgreSQL database.")
    print("Run init_database.py first to create the schema.")
    print("\nTo test population:")
    print("  1. Ensure PostgreSQL is running")
    print("  2. Run: python init_database.py")
    print("  3. Create test iterations with iteration_builder.py")
    print("  4. Use this populator to write to database")
