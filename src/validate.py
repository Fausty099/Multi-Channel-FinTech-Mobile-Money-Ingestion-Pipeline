"""
Stage 5: Automated Data Quality & Financial Reconciliation Gate.

Validates the TransformResult produced by Stages 3-4 before Stage 6 writes
any Parquet or Excel deliverables. Collects all check outcomes into a
ValidationReport so Stage 6 can embed the audit scorecard in Excel.
"""

from dataclasses import dataclass, field
import logging

import numpy as np
import pandas as pd

from src.extract import extract_all
from src.transform import TransformResult, transform_all

logger = logging.getLogger(__name__)

REQUIRED_LEDGER_COLUMNS = {
    "transaction_id",
    "user_id",
    "merchant_id",
    "channel",
    "provider",
    "gross_amount_ghs",
    "currency",
    "status",
    "timestamp_utc",
    "kyc_tier",
    "merchant_tier",
    "gross_fee_ghs",
    "processor_cost_ghs",
    "net_revenue_ghs",
    "merchant_payout_ghs",
    "effective_take_rate_pct",
    "user_txn_seq_num",
}

CRITICAL_NON_NULL_COLUMNS = (
    "transaction_id",
    "user_id",
    "merchant_id",
    "channel",
    "provider",
    "gross_amount_ghs",
    "currency",
    "status",
    "timestamp_utc",
    "kyc_tier",
    "merchant_tier",
    "gross_fee_ghs",
    "net_revenue_ghs",
    "merchant_payout_ghs",
)

ALLOWED_CHANNELS = {"MOBILE_MONEY", "POS_CARD"}
ALLOWED_STATUSES = {"SUCCESS", "FAILED", "REVERSED"}
ALLOWED_CURRENCIES = {"GHS"}
PESEWA_TOLERANCE = 0.01


class DataValidationError(RuntimeError):
    """Raised when one or more strict financial or data-quality checks fail."""


@dataclass
class CheckResult:
    """Single validation check outcome."""
    name: str
    passed: bool
    detail: str


@dataclass
class ValidationReport:
    """Aggregated scorecard returned by Stage 5 and forwarded to Stage 6."""
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def failed_checks(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([
            {
                "check_name": c.name,
                "status": "PASS" if c.passed else "FAIL",
                "detail": c.detail,
            }
            for c in self.checks
        ])


def validate_all(result: TransformResult, strict: bool = True) -> ValidationReport:
    """Run all reconciliation and data-quality gates against TransformResult."""
    ledger = result.ledger
    quarantine = result.quarantine
    metrics = result.audit_metrics
    report = ValidationReport()

    def record(name: str, condition: bool, detail: str) -> None:
        report.checks.append(CheckResult(name=name, passed=bool(condition), detail=detail))

    # --- Gate 1: Row Conservation & Partition Disjointness ---
    expected_unique = metrics["raw_total_rows"] - metrics["total_duplicates_removed"]
    actual_unique = metrics["unique_transactions_post_dedup"]
    partition_sum = len(ledger) + len(quarantine)
    overlap_ids = set(ledger["transaction_id"]).intersection(set(quarantine["transaction_id"]))

    record(
        "Row Conservation (Dedup)",
        expected_unique == actual_unique,
        f"raw ({metrics['raw_total_rows']}) - dupes ({metrics['total_duplicates_removed']}) "
        f"= {expected_unique}; post-dedup = {actual_unique}",
    )
    record(
        "Row Conservation (Ledger + Quarantine)",
        partition_sum == actual_unique and len(overlap_ids) == 0,
        f"valid ({len(ledger)}) + quarantined ({len(quarantine)}) = {partition_sum}; "
        f"overlapping IDs = {len(overlap_ids)}",
    )

    # --- Gate 2: Schema, Nulls, Primary Key Uniqueness & Chronological Order ---
    missing_cols = sorted(REQUIRED_LEDGER_COLUMNS - set(ledger.columns))
    record(
        "Required Schema Columns",
        len(missing_cols) == 0,
        "All required columns present" if not missing_cols else f"Missing: {missing_cols}",
    )

    null_counts = {
        col: int(ledger[col].isna().sum())
        for col in CRITICAL_NON_NULL_COLUMNS
        if col in ledger.columns and ledger[col].isna().any()
    }
    record(
        "Zero Nulls in Critical Columns",
        len(null_counts) == 0,
        "0 nulls across critical columns" if not null_counts else f"Nulls found: {null_counts}",
    )

    dup_txn_ids = int(ledger["transaction_id"].duplicated().sum())
    record(
        "Primary Key Uniqueness (transaction_id)",
        dup_txn_ids == 0,
        f"{len(ledger):,} unique transaction IDs ({dup_txn_ids} duplicates)",
    )

    is_sorted = bool(ledger["timestamp_utc"].is_monotonic_increasing)
    record(
        "Chronological Timestamp Ordering",
        is_sorted,
        "UTC timestamps are monotonically non-decreasing"
        if is_sorted
        else "Ledger timestamps are out of order",
    )

    # --- Gate 3: Domain Values, Positive Amounts & Fee Cap Enforcement ---
    bad_channels = set(ledger["channel"].unique()) - ALLOWED_CHANNELS
    bad_statuses = set(ledger["status"].unique()) - ALLOWED_STATUSES
    bad_currencies = set(ledger["currency"].unique()) - ALLOWED_CURRENCIES
    record(
        "Valid Categorical Domains",
        not (bad_channels or bad_statuses or bad_currencies),
        f"channels={sorted(ledger['channel'].unique())}, "
        f"statuses={sorted(ledger['status'].unique())}, "
        f"currencies={sorted(ledger['currency'].unique())}",
    )

    non_positive_amounts = int((ledger["gross_amount_ghs"] <= 0).sum())
    record(
        "Strictly Positive Transaction Amounts",
        non_positive_amounts == 0,
        f"{non_positive_amounts} rows with gross_amount_ghs <= 0",
    )

    cap_breaches = int((ledger["gross_fee_ghs"] > ledger["fee_cap_ghs"] + 1e-9).sum())
    record(
        "Fee Cap Ceiling Enforced",
        cap_breaches == 0,
        f"{cap_breaches} rows exceeded their contractual fee cap",
    )

    # --- Gate 4: Settled Financial Accounting Identities ---
    settled = ledger.loc[ledger["status"] == "SUCCESS"]

    payout_diff = np.abs(
        settled["gross_amount_ghs"] - (settled["merchant_payout_ghs"] + settled["gross_fee_ghs"])
    )
    max_payout_diff = float(payout_diff.max()) if len(settled) else 0.0
    record(
        "Row-Level Identity: GTV = Payout + Gross Fee",
        max_payout_diff < PESEWA_TOLERANCE,
        f"Max absolute discrepancy across {len(settled):,} settled rows = GHS {max_payout_diff:.6f}",
    )

    rev_diff = np.abs(
        settled["net_revenue_ghs"] - (settled["gross_fee_ghs"] - settled["processor_cost_ghs"])
    )
    max_rev_diff = float(rev_diff.max()) if len(settled) else 0.0
    record(
        "Row-Level Identity: Net Revenue = Gross Fee - Cost",
        max_rev_diff < PESEWA_TOLERANCE,
        f"Max absolute discrepancy across {len(settled):,} settled rows = GHS {max_rev_diff:.6f}",
    )

    agg_gtv = float(settled["gross_amount_ghs"].sum())
    agg_payout = float(settled["merchant_payout_ghs"].sum())
    agg_fees = float(settled["gross_fee_ghs"].sum())
    agg_diff = abs(agg_gtv - (agg_payout + agg_fees))
    record(
        "Portfolio-Level GTV Reconciliation",
        agg_diff < PESEWA_TOLERANCE,
        f"GTV GHS {agg_gtv:,.2f} vs Payout+Fees GHS {agg_payout + agg_fees:,.2f} "
        f"(diff = GHS {agg_diff:.6f})",
    )

    # --- Gate 5: Zero Fee Recognition on Failed & Reversed Rows ---
    non_settled = ledger.loc[ledger["status"] != "SUCCESS"]
    non_zero_cols = [
        "gross_fee_ghs",
        "processor_cost_ghs",
        "net_revenue_ghs",
        "merchant_payout_ghs",
    ]
    leaked_non_settled = int((non_settled[non_zero_cols].abs() > 1e-9).any(axis=1).sum())
    record(
        "Zero Revenue on Failed/Reversed Transactions",
        leaked_non_settled == 0,
        f"{leaked_non_settled} of {len(non_settled):,} non-settled rows had non-zero fee/payout",
    )

    if report.passed:
        logger.info("Validation PASSED (%d/%d checks green).", len(report.checks), len(report.checks))
    else:
        summary = "; ".join(f"{c.name}: {c.detail}" for c in report.failed_checks)
        logger.error(
            "Validation FAILED (%d/%d checks failed): %s",
            len(report.failed_checks),
            len(report.checks),
            summary,
        )
        if strict:
            raise DataValidationError(f"Pipeline halted by Stage 5 validation gate: {summary}")

    return report


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    bundle = extract_all()
    transform_result = transform_all(bundle)
    validation_report = validate_all(transform_result, strict=True)

    print("\n--- Stage 5 Validation & Reconciliation Scorecard ---")
    print(validation_report.to_dataframe().to_string(index=False))