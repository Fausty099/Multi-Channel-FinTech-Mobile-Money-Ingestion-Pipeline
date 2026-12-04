"""
Multi-Channel FinTech & Mobile Money Ingestion Pipeline — Orchestrator.

Runs Stages 2 through 6 end-to-end:
  Extract -> Harmonize & Enrich -> Validate -> Export (Parquet + Excel + Quarantine)

Usage:
  python main.py               # Run pipeline on existing data/raw files
  python main.py --regenerate  # Regenerate synthetic raw data first, then run ETL
"""

import argparse
import logging
from pathlib import Path
import sys
import time

from src.extract import DEFAULT_RAW_DIR, extract_all
from src.generate_data import main as generate_raw_data
from src.load import load_all
from src.transform import transform_all
from src.validate import DataValidationError, validate_all

logger = logging.getLogger("fintech_pipeline")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Multi-Channel FinTech & Mobile Money Ingestion Pipeline."
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate synthetic raw datasets in data/raw/ before running ETL.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory containing raw input files (default: data/raw).",
    )
    return parser.parse_args()


def run_pipeline(raw_dir: Path = DEFAULT_RAW_DIR, regenerate: bool = False) -> None:
    start_time = time.perf_counter()

    if regenerate or not (raw_dir / "api_logs.json").exists():
        logger.info("Stage 1: Generating synthetic Ghanaian FinTech raw datasets...")
        generate_raw_data()

    logger.info("Stage 2: Extracting all four raw sources from %s...", raw_dir)
    raw_bundle = extract_all(raw_dir=raw_dir)

    logger.info("Stages 3-4: Harmonizing channels, enriching KYC/fees, computing revenue...")
    transform_result = transform_all(raw_bundle)

    logger.info("Stage 5: Running automated data quality & financial reconciliation gate...")
    validation_report = validate_all(transform_result, strict=True)

    logger.info("Stage 6: Exporting ML Parquet, Quarantine CSV, and Executive Excel Report...")
    artifacts = load_all(transform_result, validation_report)

    elapsed = time.perf_counter() - start_time
    metrics = transform_result.audit_metrics

    print("\n" + "=" * 68)
    print(f"  PIPELINE EXECUTION COMPLETE — ALL {len(validation_report.checks)} RECONCILIATION CHECKS PASSED")
    print("=" * 68)
    print(f"  Elapsed Time            : {elapsed:.2f}s")
    print(f"  Raw Records Ingested    : {metrics['raw_total_rows']:,} ({metrics['total_duplicates_removed']:,} duplicates removed)")
    print(f"  Valid Ledger Rows       : {metrics['valid_ledger_rows']:,} ({metrics['settled_transactions']:,} settled)")
    print(f"  Quarantined Rows        : {metrics['quarantined_rows']:,}")
    print(f"  Total Settled GTV       : GHS {metrics['total_settled_gtv_ghs']:,.2f}")
    print(f"  Total Net Revenue       : GHS {metrics['total_net_revenue_ghs']:,.2f}")
    print("-" * 68)
    print(f"  ML Parquet              : {artifacts.parquet_path}")
    print(f"  Quarantine Audit CSV    : {artifacts.quarantine_path}")
    print(f"  Executive Excel Report  : {artifacts.excel_path}")
    print("=" * 68 + "\n")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-5s | %(message)s",
    )
    args = parse_args()

    try:
        run_pipeline(raw_dir=args.raw_dir, regenerate=args.regenerate)
    except DataValidationError as exc:
        logger.critical("Pipeline aborted due to validation failure: %s", exc)
        sys.exit(1)
    except Exception as exc:
        logger.exception("Unexpected pipeline failure: %s", exc)
        sys.exit(1)