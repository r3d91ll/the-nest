#!/usr/bin/env python3
"""
Initialize PostgreSQL database for Phase 3 Hierarchical Sparse Curriculum.

This script:
1. Creates the 'bdh_phase3_pretraining' database (if needed)
2. Loads and executes schema.sql
3. Verifies table creation
4. Shows summary statistics

Usage:
    python init_database.py [--recreate]

Options:
    --recreate: Drop and recreate database (WARNING: destroys all data)

Database Configuration:
    - Name: bdh_phase3_pretraining
    - Connection: Unix socket (fast, in-RAM)
    - Size: ~50-60 GB when populated with 10,000 iterations

Created: 2025-11-04
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT


# ============================================================================
# Configuration
# ============================================================================

DB_NAME = "bdh_phase3_pretraining"
DB_USER = "todd"  # Current user
SCHEMA_FILE = Path(__file__).parent / "schema.sql"


# ============================================================================
# Database Utilities
# ============================================================================

def connect_postgres(database: Optional[str] = None) -> psycopg2.extensions.connection:
    """Connect to PostgreSQL (defaults to 'postgres' db for admin tasks)."""
    conn = psycopg2.connect(
        dbname=database or "postgres",
        user=DB_USER,
        host="/var/run/postgresql",  # Unix socket for speed
    )
    return conn


def database_exists(db_name: str) -> bool:
    """Check if database exists."""
    conn = connect_postgres()
    conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
    cur = conn.cursor()

    cur.execute(
        "SELECT 1 FROM pg_database WHERE datname = %s",
        (db_name,)
    )
    exists = cur.fetchone() is not None

    cur.close()
    conn.close()
    return exists


def create_database(db_name: str) -> None:
    """Create database if it doesn't exist."""
    if database_exists(db_name):
        print(f"✓ Database '{db_name}' already exists")
        return

    print(f"Creating database '{db_name}'...")
    conn = connect_postgres()
    conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
    cur = conn.cursor()

    cur.execute(f"CREATE DATABASE {db_name}")
    print(f"✓ Database '{db_name}' created")

    cur.close()
    conn.close()


def drop_database(db_name: str) -> None:
    """Drop database (WARNING: destroys all data)."""
    if not database_exists(db_name):
        print(f"Database '{db_name}' does not exist (nothing to drop)")
        return

    print(f"⚠️  Dropping database '{db_name}'...")
    conn = connect_postgres()
    conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
    cur = conn.cursor()

    # Terminate existing connections
    cur.execute(f"""
        SELECT pg_terminate_backend(pg_stat_activity.pid)
        FROM pg_stat_activity
        WHERE pg_stat_activity.datname = '{db_name}'
          AND pid <> pg_backend_pid()
    """)

    cur.execute(f"DROP DATABASE {db_name}")
    print(f"✓ Database '{db_name}' dropped")

    cur.close()
    conn.close()


def load_schema(db_name: str, schema_file: Path) -> None:
    """Load and execute schema.sql."""
    if not schema_file.exists():
        raise FileNotFoundError(f"Schema file not found: {schema_file}")

    print(f"Loading schema from {schema_file}...")
    schema_sql = schema_file.read_text()

    conn = connect_postgres(database=db_name)
    cur = conn.cursor()

    # Execute schema (may contain multiple statements)
    cur.execute(schema_sql)
    conn.commit()

    print("✓ Schema loaded successfully")

    cur.close()
    conn.close()


def verify_tables(db_name: str) -> None:
    """Verify all expected tables exist."""
    expected_tables = [
        'pedagogy_metadata',
        'specializations',
        'iterations',
        'iteration_characters',
        'iteration_syllables',
        'iteration_words',
        'iteration_sentences',
        'iteration_paragraphs',
        'iteration_documents',
    ]

    conn = connect_postgres(database=db_name)
    cur = conn.cursor()

    print("\nVerifying tables:")
    for table in expected_tables:
        cur.execute("""
            SELECT COUNT(*)
            FROM information_schema.tables
            WHERE table_name = %s
        """, (table,))
        exists = cur.fetchone()[0] > 0

        if exists:
            # Get row count
            cur.execute(f"SELECT COUNT(*) FROM {table}")
            row_count = cur.fetchone()[0]
            print(f"  ✓ {table:30s} ({row_count:,} rows)")
        else:
            print(f"  ✗ {table:30s} MISSING!")

    cur.close()
    conn.close()


def show_statistics(db_name: str) -> None:
    """Show database statistics."""
    conn = connect_postgres(database=db_name)
    cur = conn.cursor()

    print("\n" + "=" * 60)
    print("DATABASE STATISTICS")
    print("=" * 60)

    # Database size
    cur.execute(f"""
        SELECT pg_size_pretty(pg_database_size('{db_name}'))
    """)
    db_size = cur.fetchone()[0]
    print(f"Database size: {db_size}")

    # Pedagogy info
    cur.execute("SELECT name, description FROM pedagogy_metadata LIMIT 1")
    result = cur.fetchone()
    if result:
        print(f"\nPedagogy: {result[0]}")
        print(f"  {result[1]}")

    # Specializations
    cur.execute("SELECT COUNT(*) FROM specializations")
    spec_count = cur.fetchone()[0]
    print(f"\nSpecializations: {spec_count}")

    if spec_count > 0:
        cur.execute("""
            SELECT name, target_iterations, order_index
            FROM specializations
            ORDER BY order_index
        """)
        for row in cur.fetchall():
            print(f"  {row[2]}. {row[0]:30s} ({row[1]:,} iterations)")

    # Iteration summary
    cur.execute("SELECT COUNT(*) FROM iterations")
    iter_count = cur.fetchone()[0]
    print(f"\nIterations: {iter_count:,} / 10,000")

    if iter_count > 0:
        cur.execute("""
            SELECT
                COUNT(*) FILTER (WHERE is_base_corpus = TRUE) as base_count,
                COUNT(*) FILTER (WHERE is_base_corpus = FALSE) as spec_count
            FROM iterations
        """)
        base_count, spec_count = cur.fetchone()
        print(f"  Base corpus: {base_count:,}")
        print(f"  Specializations: {spec_count:,}")

    # Table sizes
    print("\nTable sizes:")
    table_names = [
        'iterations',
        'iteration_characters',
        'iteration_syllables',
        'iteration_words',
        'iteration_sentences',
        'iteration_paragraphs',
        'iteration_documents',
    ]

    for table in table_names:
        cur.execute(f"""
            SELECT
                COUNT(*),
                pg_size_pretty(pg_total_relation_size('{table}'))
            FROM {table}
        """)
        row_count, size = cur.fetchone()
        if row_count > 0:
            print(f"  {table:30s} {row_count:>10,} rows  {size:>10s}")

    print("=" * 60)

    cur.close()
    conn.close()


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Initialize Phase 3 pre-training database"
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Drop and recreate database (WARNING: destroys all data)"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Phase 3 Database Initialization")
    print("=" * 60)
    print(f"Database: {DB_NAME}")
    print(f"Schema: {SCHEMA_FILE}")
    print("=" * 60 + "\n")

    try:
        # Recreate if requested
        if args.recreate:
            response = input(
                f"⚠️  This will DELETE ALL DATA in '{DB_NAME}'. Continue? [yes/NO]: "
            )
            if response.lower() != "yes":
                print("Aborted.")
                sys.exit(0)

            drop_database(DB_NAME)

        # Create database
        create_database(DB_NAME)

        # Load schema
        load_schema(DB_NAME, SCHEMA_FILE)

        # Verify tables
        verify_tables(DB_NAME)

        # Show statistics
        show_statistics(DB_NAME)

        print("\n✅ Database initialization complete!")
        print(f"\nConnect with: psql {DB_NAME}")
        print(f"Or in Python:")
        print(f"  import psycopg2")
        print(f"  conn = psycopg2.connect(dbname='{DB_NAME}', user='{DB_USER}', host='/var/run/postgresql')")

    except Exception as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
