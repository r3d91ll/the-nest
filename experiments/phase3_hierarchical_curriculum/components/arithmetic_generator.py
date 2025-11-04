"""
Component 6: Arithmetic Generator

Generate ArithmeticPrimitive with operation cycling and occurrence counting.

This is the heart of the biomimetic arithmetic primitive - teaching counting
the way animals learn it, through pattern recognition of occurrences.

Created: 2025-11-04
"""

from pathlib import Path
from typing import Optional
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from primitives.data_structures import ArithmeticPrimitive


class ArithmeticGenerator:
    """
    Generate ArithmeticPrimitive for iteration.

    Responsibility: Implement the biomimetic arithmetic primitive:
    - Operation cycling (×, -, +, ÷ every 4 iterations)
    - Character occurrence counting
    - Persistent accumulated count N
    - Edge case handling
    """

    def __init__(self, initial_N: int = 1, overflow_threshold: int = 10000):
        """
        Initialize arithmetic generator.

        Args:
            initial_N: Starting value for accumulated count (default: 1)
            overflow_threshold: Cap for multiplication overflow (default: 10,000)
        """
        self.current_N = initial_N
        self.overflow_threshold = overflow_threshold

        # Common characters to track (in order of frequency in English)
        self.common_chars = [ord(c) for c in 'etaoinshrdlcumwfgypbvkjxqz']

    def select_tracked_char(self, iteration_number: int) -> int:
        """
        Select which character to track for this iteration.

        Rotates through common characters.

        Args:
            iteration_number: Current iteration (1-10,000)

        Returns:
            Byte value to track (0-255)
        """
        index = (iteration_number - 1) % len(self.common_chars)
        return self.common_chars[index]

    def generate(self,
                 iteration_number: int,
                 text: bytes) -> ArithmeticPrimitive:
        """
        Generate arithmetic primitive for this iteration.

        Algorithm:
            1. Determine operation (cycles every 4: ×, -, +, ÷)
            2. Select character to track (rotate through common chars)
            3. Count occurrences in text
            4. Apply operation: N_new = N_old OP occurrence_count
            5. Handle edge cases (negative, overflow, div-by-zero)
            6. Update self.current_N for next iteration

        Args:
            iteration_number: Current iteration (1-10,000)
            text: Text content to analyze

        Returns:
            ArithmeticPrimitive with all fields set
        """
        # 1. Determine operation (cycles every 4)
        operations = ['multiply', 'subtract', 'add', 'divide']
        operation_type = operations[(iteration_number - 1) % 4]

        # 2. Select character to track
        tracked_char_byte = self.select_tracked_char(iteration_number)

        # 3. Count occurrences
        char_occurrence_count = text.count(tracked_char_byte)

        # 4. Apply operation
        accumulated_count = self.current_N  # N at START
        had_overflow = False
        went_negative = False
        division_floor = None
        recovery_action = None

        if operation_type == 'multiply':
            operation_result = accumulated_count * char_occurrence_count

            # Check for overflow
            if operation_result > self.overflow_threshold:
                had_overflow = True
                operation_result = self.overflow_threshold
                recovery_action = f"capped at {self.overflow_threshold} (overflow)"

        elif operation_type == 'subtract':
            operation_result = accumulated_count - char_occurrence_count

            # Check for negative
            if operation_result < 0:
                went_negative = True
                # Allow negatives - part of the learning!

        elif operation_type == 'add':
            operation_result = accumulated_count + char_occurrence_count

        elif operation_type == 'divide':
            # Handle division by zero
            if char_occurrence_count == 0:
                # Recovery: use 1 instead of 0
                char_occurrence_count = 1
                recovery_action = "changed divisor from 0 to 1 (div-by-zero prevention)"
                operation_result = accumulated_count // char_occurrence_count
                division_floor = operation_result
            else:
                # Integer division
                operation_result = accumulated_count // char_occurrence_count
                division_floor = operation_result

        else:
            raise ValueError(f"Invalid operation_type: {operation_type}")

        # 5. Update current_N for next iteration
        self.current_N = operation_result

        # 6. Create ArithmeticPrimitive
        return ArithmeticPrimitive(
            operation_type=operation_type,
            tracked_char_byte=tracked_char_byte,
            accumulated_count=accumulated_count,
            char_occurrence_count=char_occurrence_count,
            operation_result=operation_result,
            had_overflow=had_overflow,
            went_negative=went_negative,
            division_floor=division_floor,
            recovery_action=recovery_action
        )


if __name__ == "__main__":
    # Test arithmetic generator
    generator = ArithmeticGenerator(initial_N=1)

    print("Testing Arithmetic Generator...")
    print(f"Starting N: {generator.current_N}\n")

    # Test text
    test_text = b"""The quick brown fox jumps over the lazy dog. This sentence
    contains every letter of the alphabet. Mathematical reasoning requires
    careful attention to detail."""

    print(f"Test text: {len(test_text)} bytes\n")

    # Generate arithmetic primitives for 20 iterations
    print("=== First 20 Iterations ===\n")
    print(f"{'Iter':<5} {'Op':<8} {'Char':<6} {'N_before':<9} {'Count':<6} {'N_after':<9} {'Notes':<30}")
    print("-" * 85)

    for iteration in range(1, 21):
        primitive = generator.generate(iteration, test_text)

        char_repr = repr(chr(primitive.tracked_char_byte)) if 32 <= primitive.tracked_char_byte < 127 else f"\\x{primitive.tracked_char_byte:02x}"

        notes = []
        if primitive.had_overflow:
            notes.append("OVERFLOW")
        if primitive.went_negative:
            notes.append("NEGATIVE")
        if primitive.recovery_action:
            notes.append(primitive.recovery_action[:25])

        print(f"{iteration:<5} {primitive.operation_type:<8} {char_repr:<6} {primitive.accumulated_count:<9} {primitive.char_occurrence_count:<6} {primitive.operation_result:<9} {' | '.join(notes)}")

    # Verify operation cycling
    print("\n=== Operation Cycling Verification ===")
    ops_seen = []
    for i in range(1, 17):
        primitive = generator.generate(i, test_text)
        ops_seen.append(primitive.operation_type)

    print("First 16 operations:", ", ".join(ops_seen))
    print("Expected pattern: multiply, subtract, add, divide (repeating)")

    # Check if pattern is correct
    expected = ['multiply', 'subtract', 'add', 'divide'] * 4
    if ops_seen == expected:
        print("✓ Operation cycling correct!")
    else:
        print("✗ Operation cycling incorrect!")

    print(f"\n✓ Arithmetic generation complete")
    print(f"Final N: {generator.current_N}")
