#!/usr/bin/env python3
"""
BDH Experiment Dashboard - Standalone Server

Monitors and displays all experiment results automatically.
Run this independently of any training/validation processes.

Usage:
    python dashboard.py                    # Default port 8051
    python dashboard.py --port 8080        # Custom port
    python dashboard.py --auto-refresh     # Enable auto-refresh
"""

import sys
import os
sys.path.insert(0, '../../..')
sys.path.insert(0, '.')

# Import the dashboard app from experiment_dashboard.py
from experiment_dashboard import app, experiments

def main():
    import argparse

    parser = argparse.ArgumentParser(description="BDH Experiment Dashboard")
    parser.add_argument('--port', type=int, default=8051, help='Port (default: 8051)')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host (default: 0.0.0.0)')
    parser.add_argument('--auto-refresh', action='store_true', help='Auto-refresh every 30s')
    parser.add_argument('--debug', action='store_true', help='Debug mode')

    args = parser.parse_args()

    print("=" * 70)
    print("🧪 BDH EXPERIMENT DASHBOARD")
    print("=" * 70)
    print(f"\n✓ Found {len(experiments)} experiment runs:")
    for exp_name in list(experiments.keys())[:5]:
        print(f"  - {exp_name}")
    if len(experiments) > 5:
        print(f"  ... and {len(experiments) - 5} more")

    print(f"\n🌐 Dashboard running at:")
    print(f"   http://localhost:{args.port}")
    print(f"   http://192.168.0.203:{args.port} (if on LAN)")

    print(f"\n📊 Features:")
    print(f"  - Training history charts")
    print(f"  - Fine-tuning improvements")
    print(f"  - Validation results")
    print(f"  - Analysis reports (markdown)")
    print(f"  - Generated visualizations")

    if args.auto_refresh:
        print(f"\n🔄 Auto-refresh: enabled (30s)")

    print(f"\n⌨️  Press Ctrl+C to stop\n")
    print("=" * 70)

    try:
        app.run(host=args.host, port=args.port, debug=args.debug)
    except KeyboardInterrupt:
        print("\n\n✓ Dashboard stopped")

if __name__ == "__main__":
    main()
