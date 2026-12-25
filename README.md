=== Multi-Channel FinTech & Mobile Money Ingestion Pipeline ===
Contributors: your-username
Tags: fintech, mobile-money, etl, reconciliation, python, ghana, parquet, data-engineering
Requires at least: Python 3.10
Tested up to: Python 3.12
Stable tag: 1.0.0

== Description ==

An automated, modular Python ETL and financial reconciliation pipeline modeled after a Ghanaian payment aggregator. It ingests daily transaction and reference data from four heterogeneous systems, reconciles net platform revenue to the pesewa, and exports dual-purpose outputs for machine learning and executive reporting.

== Architecture & Data Sources ==

= api_logs.json (Nested JSON — Fact: Mobile Money) =
* Handles nested API payloads, missing optional latency keys, millisecond UNIX timestamps, and duplicate webhook retries.

= pos_transactions.csv (Plain-Text CSV — Fact: Card Terminals) =
* Handles out-of-order rows, 3 mixed timestamp formats, leading zeros on `terminal_id`, and batch duplicates.

= merchant_fees.xlsx (Multi-Tab Excel — Dimension: Pricing) =
* Handles multi-sheet ingestion (`merchants` + `fee_schedule`), whitespace/casing noise, tiered rates, and GHS fee caps.

= users.db (SQLite Database — Dimension: KYC) =
* Preserves orphaned/guest user IDs via `LEFT JOIN` and flags them rather than dropping records; excludes PII from ML output.

== Verified Benchmark Run ==

Executed end-to-end via `python main.py` on deterministic synthetic Ghanaian fintech data (`SEED = 42`):

* End-to-End Runtime: 0.43s
* Raw Records Ingested: 5,000 (3,000 Mobile Money + 2,000 POS)
* Duplicates Removed: 150 (90 MoMo + 60 POS)
* Valid Reconciled Ledger: 4,739 rows (2,847 Mobile Money, 1,892 POS Card; 4,170 settled)
* Audit & Preservation: 200 guest/orphan KYC rows preserved & flagged (`kyc_tier = "UNKNOWN"`); 111 unmapped merchant rows isolated to quarantine
* Settled Gross Transaction Volume (GTV): GHS 951,524.39
* Net Platform Revenue: GHS 9,540.61
* Automated Reconciliation Gate: 13 / 13 checks passed (0.000000 GHS portfolio accounting drift)

== Outputs Generated ==

1. ML-Ready Parquet (`data/processed/fintech_transactions.parquet`) - 4,739 rows x 37 columns, Snappy-compressed (282.4 KB on disk / 1.2 MB in RAM) with dictionary-encoded `category` types, UTC timestamps, revenue columns, and leakage-free features (`user_txn_seq_num`, `effective_take_rate_pct`, `is_fee_capped`, `is_high_value_txn`).
2. Executive Excel Report (`reports/executive_summary.xlsx`) - 4 styled tabs (`Executive_Overview`, `Channel_Tier_Breakdown`, `Daily_Trend`, `Data_Quality_Audit`) with GHS formatting and the Stage 5 validation scorecard.
3. Quarantine Audit Log (`data/quarantine/unmatched_records.csv`) - Unmapped merchant transactions routed with explicit `quarantine_reason` codes so no transaction is silently lost.

== Installation ==

1. Install dependencies via `pip install -r requirements.txt`.
2. Run the end-to-end pipeline via `python main.py`.
3. Inspect outputs in `data/processed/`, `data/quarantine/`, and `reports/`.

== Project Structure ==

    ├── data/
    │   ├── raw/                  # Synthetic source files (gitignored, generated on demand)
    │   ├── processed/            # fintech_transactions.parquet
    │   └── quarantine/           # unmatched_records.csv
    ├── reports/
    │   └── executive_summary.xlsx
    ├── src/
    │   ├── generate_data.py      # Stage 1: deterministic messy Ghanaian fintech data generator
    │   ├── extract.py            # Stage 2: isolated JSON, CSV, Excel, and SQLite connectors
    │   ├── transform.py          # Stages 3-4: canonical schema, UTC sorting, joins, revenue & ML features
    │   ├── validate.py           # Stage 5: 13-check data quality & financial reconciliation gate
    │   └── load.py               # Stage 6: PyArrow Parquet, Quarantine CSV & OpenPyXL report writer
    ├── main.py                   # CLI orchestrator
    └── requirements.txt
