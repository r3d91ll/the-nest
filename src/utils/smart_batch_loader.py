#!/usr/bin/env python3
"""
Smart Batch Loader with SQLite-based Entry Tracking

Builds training batches by:
1. Indexing all dataset entries with sizes
2. Filling batches optimally using database queries
3. Tracking entry usage to ensure even distribution
4. Maintaining clean instruction boundaries
"""

import sqlite3
import hashlib
from pathlib import Path
from typing import List, Tuple, Optional
import torch


class SmartBatchLoader:
    """
    Intelligent batch loader that uses SQLite to optimize batch composition.

    Key features:
    - Indexes all entries with sizes
    - Fills batches to target size with complete instructions
    - Tracks usage to ensure fair sampling
    - Clean instruction boundaries guaranteed
    """

    def __init__(
        self,
        data_path: Path,
        block_size: int,
        device: str,
        db_path: Optional[Path] = None,
        min_fill_size: int = 200,
        max_usage_imbalance: int = 2  # Max times an entry can be used more than others
    ):
        self.data_path = Path(data_path)
        self.block_size = block_size
        self.device = device
        self.min_fill_size = min_fill_size
        self.max_usage_imbalance = max_usage_imbalance

        # Database path
        if db_path is None:
            db_path = self.data_path.parent / f"{self.data_path.stem}_batch_index.db"
        self.db_path = db_path

        # Load full dataset
        with open(self.data_path) as f:
            self.text = f.read()

        # Connection will be created per-thread (for training)
        self.conn = None
        self.current_position = 0
        self.batch_count = 0

        # Build index if needed
        if not self.db_path.exists():
            print(f"Building batch index database: {self.db_path}")
            self._build_index()
        else:
            print(f"Using existing batch index: {self.db_path}")
            self._connect()

    def _connect(self):
        """Create database connection with timeout for concurrent access."""
        # 30 second timeout for WAL mode with multiple readers
        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row

    def _build_index(self):
        """Parse dataset and build SQLite index of all entries."""
        self._connect()

        # Create schema
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS dataset_entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_category TEXT NOT NULL,
                entry_index INTEGER NOT NULL,
                size_bytes INTEGER NOT NULL,
                content_hash TEXT UNIQUE,
                first_50_chars TEXT,
                UNIQUE(dataset_category, entry_index)
            );

            CREATE INDEX IF NOT EXISTS idx_size ON dataset_entries(size_bytes);
            CREATE INDEX IF NOT EXISTS idx_category ON dataset_entries(dataset_category);

            CREATE TABLE IF NOT EXISTS batch_composition (
                batch_id INTEGER PRIMARY KEY AUTOINCREMENT,
                iteration INTEGER NOT NULL,
                target_size INTEGER NOT NULL,
                actual_size INTEGER NOT NULL,
                num_entries INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS batch_entries (
                batch_id INTEGER NOT NULL,
                entry_id INTEGER NOT NULL,
                position_in_batch INTEGER NOT NULL,
                FOREIGN KEY (batch_id) REFERENCES batch_composition(id),
                FOREIGN KEY (entry_id) REFERENCES dataset_entries(id)
            );

            CREATE INDEX IF NOT EXISTS idx_batch_entries ON batch_entries(batch_id);
            CREATE INDEX IF NOT EXISTS idx_entry_usage ON batch_entries(entry_id);
        """)

        # Parse dataset entries
        entries = self.text.split("---\n")
        print(f"Found {len(entries)} entries in dataset")

        # Detect categories from content (simple heuristic)
        # You can improve this based on your unified format
        for idx, entry in enumerate(entries):
            if not entry.strip():
                continue

            # Add delimiter back for accurate size
            full_entry = entry + "---\n"
            size_bytes = len(full_entry.encode('utf-8'))

            # Simple category detection (you can improve this)
            category = self._detect_category(entry)

            # Hash for deduplication
            content_hash = hashlib.sha256(full_entry.encode('utf-8')).hexdigest()[:16]

            # Preview
            preview = entry[:50].replace('\n', ' ')

            try:
                self.conn.execute("""
                    INSERT OR IGNORE INTO dataset_entries
                    (dataset_category, entry_index, size_bytes, content_hash, first_50_chars)
                    VALUES (?, ?, ?, ?, ?)
                """, (category, idx, size_bytes, content_hash, preview))
            except sqlite3.IntegrityError:
                # Duplicate hash, skip
                pass

            if idx % 10000 == 0:
                print(f"  Indexed {idx:,} entries...")

        self.conn.commit()

        # Statistics
        stats = self.conn.execute("""
            SELECT
                COUNT(*) as total,
                MIN(size_bytes) as min_size,
                MAX(size_bytes) as max_size,
                AVG(size_bytes) as avg_size
            FROM dataset_entries
        """).fetchone()

        print(f"Index complete:")
        print(f"  Total entries: {stats['total']:,}")
        print(f"  Size range: {stats['min_size']:,} - {stats['max_size']:,} bytes")
        print(f"  Average size: {stats['avg_size']:.0f} bytes")

    def _detect_category(self, entry: str) -> str:
        """Simple category detection from content."""
        entry_lower = entry.lower()

        # Simple keyword matching (improve as needed)
        if 'story' in entry_lower or 'once upon' in entry_lower:
            return 'stories'
        elif any(word in entry_lower for word in ['calculate', 'equation', 'solve', '+', '-', '*', '/']):
            return 'math'
        elif any(word in entry_lower for word in ['def ', 'class ', 'import ', 'function']):
            return 'code'
        elif any(word in entry_lower for word in ['commonsense', 'logical', 'reasoning']):
            return 'logic'
        elif 'instruction' in entry_lower:
            return 'instructions'
        elif any(word in entry_lower for word in ['ethical', 'moral', 'right', 'wrong']):
            return 'ethics'
        else:
            return 'commonsense'  # Default

    def get_batch_optimized(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get next training batch with optimal filling.

        Returns:
            (x, y): Input and target tensors
        """
        if self.conn is None:
            self._connect()

        # Get primary entry (sequential iteration)
        primary_entry = self._get_next_entry()

        batch_text = primary_entry['content']
        current_size = primary_entry['size']
        entry_ids = [primary_entry['id']]

        # Try to fill remaining space
        remaining = self.block_size - current_size

        if remaining >= self.min_fill_size:
            # Find best filler entries
            fillers = self._find_filler_entries(remaining, exclude_ids=entry_ids)

            for filler in fillers:
                batch_text += filler['content']
                current_size += filler['size']
                entry_ids.append(filler['id'])

                remaining = self.block_size - current_size
                if remaining < self.min_fill_size:
                    break

        # Record batch composition
        self.batch_count += 1
        cursor = self.conn.execute("""
            INSERT INTO batch_composition (iteration, target_size, actual_size, num_entries)
            VALUES (?, ?, ?, ?)
        """, (self.batch_count, self.block_size, current_size, len(entry_ids)))
        batch_id = cursor.lastrowid

        # Record which entries were used
        for position, entry_id in enumerate(entry_ids):
            self.conn.execute("""
                INSERT INTO batch_entries (batch_id, entry_id, position_in_batch)
                VALUES (?, ?, ?)
            """, (batch_id, entry_id, position))

        self.conn.commit()

        # Convert to tensors
        data = torch.tensor([ord(c) % 256 for c in batch_text], dtype=torch.long, device=self.device)

        # Create input/target pairs
        x = data[:-1].unsqueeze(0)  # Shape: (1, seq_len)
        y = data[1:].unsqueeze(0)

        return x, y

    def _get_next_entry(self) -> dict:
        """Get next entry in sequential order."""
        # Get entry at current position
        row = self.conn.execute("""
            SELECT id, entry_index, size_bytes, dataset_category
            FROM dataset_entries
            WHERE entry_index = ?
        """, (self.current_position,)).fetchone()

        if row is None:
            # Wrap around to beginning
            self.current_position = 0
            row = self.conn.execute("""
                SELECT id, entry_index, size_bytes, dataset_category
                FROM dataset_entries
                WHERE entry_index = ?
            """, (self.current_position,)).fetchone()

        self.current_position += 1

        # Get actual content from text
        entries = self.text.split("---\n")
        content = entries[row['entry_index']] + "---\n"

        return {
            'id': row['id'],
            'index': row['entry_index'],
            'size': row['size_bytes'],
            'category': row['dataset_category'],
            'content': content
        }

    def _find_filler_entries(self, max_size: int, exclude_ids: List[int]) -> List[dict]:
        """
        Find best entries to fill remaining batch space.

        Strategy:
        1. Find entries that fit (size <= max_size)
        2. Prefer underused entries (fair sampling)
        3. Try to maximize batch fullness
        """
        # Get usage counts
        usage_query = """
            SELECT
                e.id,
                e.size_bytes,
                e.dataset_category,
                e.entry_index,
                COALESCE(COUNT(be.entry_id), 0) as times_used
            FROM dataset_entries e
            LEFT JOIN batch_entries be ON e.id = be.entry_id
            WHERE e.size_bytes <= ?
                AND e.id NOT IN ({})
            GROUP BY e.id
            ORDER BY times_used ASC, e.size_bytes DESC
            LIMIT 10
        """.format(','.join('?' * len(exclude_ids)))

        params = [max_size] + exclude_ids
        candidates = self.conn.execute(usage_query, params).fetchall()

        if not candidates:
            return []

        # Pick best candidates (greedy knapsack)
        selected = []
        remaining = max_size

        for candidate in candidates:
            if candidate['size_bytes'] <= remaining:
                # Get content
                entries = self.text.split("---\n")
                content = entries[candidate['entry_index']] + "---\n"

                selected.append({
                    'id': candidate['id'],
                    'index': candidate['entry_index'],
                    'size': candidate['size_bytes'],
                    'category': candidate['dataset_category'],
                    'content': content
                })

                remaining -= candidate['size_bytes']

                if remaining < self.min_fill_size:
                    break

        return selected

    def get_progress(self) -> tuple[int, int, float]:
        """
        Get dataset iteration progress.

        Returns:
            (current_position, total_entries, percent_complete)
        """
        if self.conn is None:
            self._connect()

        total = self.conn.execute("SELECT COUNT(*) FROM dataset_entries").fetchone()[0]
        percent = (self.current_position / total * 100) if total > 0 else 0.0

        return (self.current_position, total, percent)

    def get_stats(self) -> dict:
        """Get loader statistics."""
        if self.conn is None:
            self._connect()

        stats = {}

        # Overall stats
        overall = self.conn.execute("""
            SELECT
                COUNT(*) as total_entries,
                MIN(size_bytes) as min_size,
                MAX(size_bytes) as max_size,
                AVG(size_bytes) as avg_size
            FROM dataset_entries
        """).fetchone()
        stats['overall'] = dict(overall)

        # Category breakdown
        categories = self.conn.execute("""
            SELECT
                dataset_category,
                COUNT(*) as count,
                AVG(size_bytes) as avg_size
            FROM dataset_entries
            GROUP BY dataset_category
            ORDER BY count DESC
        """).fetchall()
        stats['categories'] = [dict(row) for row in categories]

        # Batch stats (if any batches created)
        batch_stats = self.conn.execute("""
            SELECT
                COUNT(*) as total_batches,
                AVG(actual_size) as avg_batch_size,
                MIN(actual_size) as min_batch_size,
                MAX(actual_size) as max_batch_size,
                AVG(num_entries) as avg_entries_per_batch
            FROM batch_composition
        """).fetchone()

        if batch_stats and batch_stats['total_batches'] > 0:
            stats['batches'] = dict(batch_stats)

        # Usage distribution
        usage_dist = self.conn.execute("""
            SELECT
                times_used,
                COUNT(*) as num_entries
            FROM (
                SELECT
                    e.id,
                    COALESCE(COUNT(be.entry_id), 0) as times_used
                FROM dataset_entries e
                LEFT JOIN batch_entries be ON e.id = be.entry_id
                GROUP BY e.id
            )
            GROUP BY times_used
            ORDER BY times_used
        """).fetchall()
        stats['usage_distribution'] = [dict(row) for row in usage_dist]

        return stats


def main():
    """Test the smart batch loader."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--block-size', type=int, default=2048)
    parser.add_argument('--rebuild', action='store_true', help='Rebuild index even if exists')
    args = parser.parse_args()

    if args.rebuild:
        db_path = args.dataset.parent / f"{args.dataset.stem}_batch_index.db"
        if db_path.exists():
            db_path.unlink()
            print(f"Removed existing index: {db_path}")

    loader = SmartBatchLoader(
        data_path=args.dataset,
        block_size=args.block_size,
        device='cpu'
    )

    print("\nLoader Statistics:")
    print("=" * 60)
    stats = loader.get_stats()

    print(f"\nDataset: {stats['overall']['total_entries']:,} entries")
    print(f"  Size range: {stats['overall']['min_size']:,} - {stats['overall']['max_size']:,} bytes")
    print(f"  Average: {stats['overall']['avg_size']:.0f} bytes")

    print(f"\nCategories:")
    for cat in stats['categories']:
        print(f"  {cat['dataset_category']:15s}: {cat['count']:6,} entries (avg {cat['avg_size']:.0f} bytes)")

    if 'batches' in stats:
        print(f"\nBatches created: {stats['batches']['total_batches']:,}")
        print(f"  Average size: {stats['batches']['avg_batch_size']:.0f} bytes ({stats['batches']['avg_batch_size']/args.block_size*100:.1f}%)")
        print(f"  Range: {stats['batches']['min_batch_size']:.0f} - {stats['batches']['max_batch_size']:.0f} bytes")
        print(f"  Avg entries/batch: {stats['batches']['avg_entries_per_batch']:.2f}")

    print("\nGenerating 10 test batches...")
    for i in range(10):
        x, y = loader.get_batch_optimized()
        print(f"  Batch {i+1}: {x.shape[1]:,} tokens")

    # Show updated stats
    stats = loader.get_stats()
    print(f"\nAfter 10 batches:")
    print(f"  Average batch size: {stats['batches']['avg_batch_size']:.0f} bytes ({stats['batches']['avg_batch_size']/args.block_size*100:.1f}%)")

    print("\nUsage distribution:")
    for row in stats['usage_distribution'][:5]:
        print(f"  Used {row['times_used']}x: {row['num_entries']:,} entries")


if __name__ == '__main__':
    main()
