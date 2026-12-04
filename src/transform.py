"""
Stages 3 & 4: Schema Harmonization, Dimension Enrichment, Revenue Math & ML Features.

Takes a RawDataBundle from Stage 2 and produces a TransformResult containing:
  1. ledger        - Clean, deduplicated, chronologically sorted, ML-ready DataFrame
  2. quarantine    - Transactions with unmapped merchant IDs routed for finance audit
  3. audit_metrics - Structured reconciliation and data-quality metrics
"""

from dataclasses import dataclass
import logging

import numpy as np
import pandas as pd

from src.extract import RawDataBundle, extract_all

logger = logging.getLogger(__name__)


@dataclass
class TransformResult:
    """Output contract passed from Stages 3-4 into Stage 5 validation."""
    ledger: pd.DataFrame
    quarantine: pd.DataFrame
    audit_metrics: dict


def _parse_pos_timestamps(series: pd.Series) -> pd.Series:
    """Parse mixed legacy POS timestamp strings explicitly into UTC."""
    cleaned = series.astype("string").str.strip()
    formats = (
        "%Y-%m-%d %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
        "%Y-%m-%dT%H:%M:%SZ",
    )

    parsed = pd.to_datetime(cleaned, format=formats[0], errors="coerce", utc=True)
    for fmt in formats[1:]:
        parsed = parsed.fillna(pd.to_datetime(cleaned, format=fmt, errors="coerce", utc=True))

    unparsed = int(parsed.isna().sum())
    if unparsed > 0:
        raise ValueError(f"Failed to parse {unparsed} POS timestamps with expected formats.")

    return parsed.astype("datetime64[ns, UTC]")


def harmonize_momo(momo_raw: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Normalize flattened Mobile Money logs to the canonical transaction schema."""
    df = pd.DataFrame({
        "transaction_id": momo_raw["event_id"].astype("string").str.strip(),
        "user_id": momo_raw["customer_user_id"].astype("string").str.strip(),
        "merchant_id": momo_raw["merchant_merchant_id"].astype("string").str.strip(),
        "channel": pd.Series("MOBILE_MONEY", index=momo_raw.index, dtype="string"),
        "provider": momo_raw["customer_wallet_provider"].astype("string").str.strip(),
        "gross_amount_ghs": pd.to_numeric(momo_raw["payment_amount"], errors="raise").round(2),
        "currency": momo_raw["payment_currency"].astype("string").str.strip().str.upper(),
        "status": momo_raw["status"].astype("string").str.strip().str.upper(),
        "timestamp_utc": pd.to_datetime(
            momo_raw["timestamp_ms"], unit="ms", utc=True
        ).astype("datetime64[ns, UTC]"),
        "terminal_id": pd.Series(pd.NA, index=momo_raw.index, dtype="string"),
        "gateway_ref": momo_raw["telco_meta_gateway_ref"].astype("string").str.strip(),
        "network_latency_ms": pd.to_numeric(
            momo_raw.get("telco_meta_network_latency_ms"), errors="coerce"
        ),
    })

    before = len(df)
    df = df.drop_duplicates(subset=["transaction_id"], keep="first").reset_index(drop=True)
    dupes_removed = before - len(df)

    logger.info("Harmonized MoMo logs: %d unique rows (%d duplicates removed)", len(df), dupes_removed)
    return df, dupes_removed


def harmonize_pos(pos_raw: pd.DataFrame) -> tuple[pd.DataFrame, int, bool]:
    """Normalize out-of-order POS CSV rows to the canonical transaction schema."""
    timestamps = _parse_pos_timestamps(pos_raw["txn_timestamp"])
    was_out_of_order = not timestamps.is_monotonic_increasing

    df = pd.DataFrame({
        "transaction_id": pos_raw["txn_ref"].astype("string").str.strip(),
        "user_id": pos_raw["cust_id"].astype("string").str.strip(),
        "merchant_id": pos_raw["merch_id"].astype("string").str.strip(),
        "channel": pd.Series("POS_CARD", index=pos_raw.index, dtype="string"),
        "provider": pos_raw["card_scheme"].astype("string").str.strip(),
        "gross_amount_ghs": pd.to_numeric(pos_raw["txn_amount"], errors="raise").round(2),
        "currency": pos_raw["currency"].astype("string").str.strip().str.upper(),
        "status": pos_raw["txn_status"].astype("string").str.strip().str.upper(),
        "timestamp_utc": timestamps,
        "terminal_id": pos_raw["terminal_id"].astype("string").str.strip(),
        "gateway_ref": pd.Series(pd.NA, index=pos_raw.index, dtype="string"),
        "network_latency_ms": np.nan,
    })

    before = len(df)
    df = df.drop_duplicates(subset=["transaction_id"], keep="first").reset_index(drop=True)
    dupes_removed = before - len(df)

    logger.info(
        "Harmonized POS rows: %d unique rows (%d duplicates removed, out_of_order=%s)",
        len(df),
        dupes_removed,
        was_out_of_order,
    )
    return df, dupes_removed, was_out_of_order


def clean_dimensions(
    merchants_raw: pd.DataFrame,
    fee_schedule_raw: pd.DataFrame,
    users_raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Standardize keys, casing, and whitespace across dimension tables."""
    merchants = merchants_raw.copy()
    merchants["merchant_id"] = merchants["merchant_id"].astype("string").str.strip()
    merchants["merchant_name"] = merchants["merchant_name"].astype("string").str.strip()
    merchants["business_category"] = merchants["business_category"].astype("string").str.strip()
    merchants["merchant_tier"] = merchants["merchant_tier"].astype("string").str.strip().str.title()

    fee_schedule = fee_schedule_raw.copy()
    fee_schedule["merchant_tier"] = fee_schedule["merchant_tier"].astype("string").str.strip().str.title()
    fee_schedule["channel"] = fee_schedule["channel"].astype("string").str.strip().str.upper()

    # Retain only ML-safe KYC attributes (exclude raw PII: full_name, phone_number)
    users = users_raw[["user_id", "kyc_tier", "region", "account_age_days", "is_verified"]].copy()
    users["user_id"] = users["user_id"].astype("string").str.strip()
    users["kyc_tier"] = users["kyc_tier"].astype("string").str.strip()
    users["region"] = users["region"].astype("string").str.strip()
    users["account_age_days"] = pd.to_numeric(users["account_age_days"], errors="coerce").astype("float64")

    return merchants, fee_schedule, users


def compute_revenue_and_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply vectorized revenue math and engineer ML-ready features."""
    out = df.copy()
    is_success = out["status"].eq("SUCCESS").to_numpy()

    amount = out["gross_amount_ghs"].to_numpy(dtype=float)
    fee_rate = out["fee_rate_pct"].to_numpy(dtype=float) / 100.0
    flat_fee = out["flat_fee_ghs"].to_numpy(dtype=float)
    fee_cap = out["fee_cap_ghs"].to_numpy(dtype=float)
    proc_rate = out["processor_cost_pct"].to_numpy(dtype=float) / 100.0

    # Financial calculations (only recognized on settled SUCCESS transactions)
    raw_fee = (amount * fee_rate) + flat_fee
    capped_fee = np.round(np.minimum(raw_fee, fee_cap), 2)
    proc_cost = np.round(amount * proc_rate, 2)

    out["gross_fee_ghs"] = np.where(is_success, capped_fee, 0.0)
    out["processor_cost_ghs"] = np.where(is_success, proc_cost, 0.0)
    out["net_revenue_ghs"] = np.round(out["gross_fee_ghs"] - out["processor_cost_ghs"], 2)
    out["merchant_payout_ghs"] = np.where(
        is_success, np.round(amount - out["gross_fee_ghs"].to_numpy(), 2), 0.0
    )

    # ML-ready temporal, financial, and behavioral features (zero future leakage)
    out["txn_date"] = out["timestamp_utc"].dt.date.astype("string")
    out["txn_hour"] = out["timestamp_utc"].dt.hour.astype("int16")
    out["txn_day_of_week"] = out["timestamp_utc"].dt.dayofweek.astype("int16")
    out["is_weekend"] = out["txn_day_of_week"].isin([5, 6])
    out["is_fee_capped"] = is_success & (raw_fee > fee_cap)
    out["is_high_value_txn"] = out["gross_amount_ghs"] >= 1000.0
    out["effective_take_rate_pct"] = np.where(
        is_success & (amount > 0),
        np.round((out["gross_fee_ghs"].to_numpy() / amount) * 100.0, 4),
        0.0,
    )
    # Chronological transaction sequence number per user (requires pre-sorted ledger)
    out["user_txn_seq_num"] = (out.groupby("user_id").cumcount() + 1).astype("int32")

    return out


def transform_all(bundle: RawDataBundle) -> TransformResult:
    """Execute Stages 3 & 4 end-to-end on the extracted RawDataBundle."""
    # Stage 3: Harmonize facts, deduplicate, stack vertically, and sort chronologically
    momo_clean, momo_dupes = harmonize_momo(bundle.momo_logs)
    pos_clean, pos_dupes, pos_was_unsorted = harmonize_pos(bundle.pos_transactions)

    unified = pd.concat([momo_clean, pos_clean], ignore_index=True)
    unified = unified.sort_values(
        by=["timestamp_utc", "transaction_id"], ascending=[True, True]
    ).reset_index(drop=True)

    # Stage 4: Clean dimensions & left-join customer KYC + merchant fee rules
    merchants, fee_schedule, users = clean_dimensions(
        bundle.merchants, bundle.fee_schedule, bundle.users
    )

    enriched = unified.merge(users, on="user_id", how="left", validate="many_to_one")
    enriched["is_kyc_matched"] = enriched["kyc_tier"].notna()
    enriched["kyc_tier"] = enriched["kyc_tier"].fillna("UNKNOWN")
    enriched["region"] = enriched["region"].fillna("UNKNOWN")
    enriched["is_verified"] = enriched["is_verified"].fillna(0).astype(int).astype(bool)

    enriched = enriched.merge(merchants, on="merchant_id", how="left", validate="many_to_one")
    enriched = enriched.merge(
        fee_schedule, on=["merchant_tier", "channel"], how="left", validate="many_to_one"
    )

    # Separate unmapped merchants into quarantine instead of silently dropping or guessing fees
    unmapped_mask = enriched["merchant_tier"].isna() | enriched["fee_rate_pct"].isna()
    quarantine = enriched.loc[unmapped_mask].copy().reset_index(drop=True)
    quarantine["quarantine_reason"] = np.where(
        quarantine["merchant_tier"].isna(),
        "UNMAPPED_MERCHANT_ID",
        "MISSING_FEE_SCHEDULE_RULE",
    )

    valid = enriched.loc[~unmapped_mask].copy().reset_index(drop=True)
    ledger = compute_revenue_and_features(valid)

    settled = ledger.loc[ledger["status"] == "SUCCESS"]
    audit_metrics = {
        "raw_momo_rows": len(bundle.momo_logs),
        "raw_pos_rows": len(bundle.pos_transactions),
        "raw_total_rows": len(bundle.momo_logs) + len(bundle.pos_transactions),
        "momo_duplicates_removed": momo_dupes,
        "pos_duplicates_removed": pos_dupes,
        "total_duplicates_removed": momo_dupes + pos_dupes,
        "unique_transactions_post_dedup": len(unified),
        "pos_was_out_of_order": pos_was_unsorted,
        "unverified_or_orphan_kyc_rows": int((~unified["user_id"].isin(users["user_id"])).sum()),
        "quarantined_rows": len(quarantine),
        "valid_ledger_rows": len(ledger),
        "settled_transactions": len(settled),
        "total_settled_gtv_ghs": round(float(settled["gross_amount_ghs"].sum()), 2),
        "total_gross_fees_ghs": round(float(settled["gross_fee_ghs"].sum()), 2),
        "total_processor_cost_ghs": round(float(settled["processor_cost_ghs"].sum()), 2),
        "total_net_revenue_ghs": round(float(settled["net_revenue_ghs"].sum()), 2),
    }

    logger.info(
        "Transform complete: %d valid ledger rows, %d quarantined, Net Revenue = GHS %,.2f",
        len(ledger),
        len(quarantine),
        audit_metrics["total_net_revenue_ghs"],
    )
    return TransformResult(ledger=ledger, quarantine=quarantine, audit_metrics=audit_metrics)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    raw_bundle = extract_all()
    result = transform_all(raw_bundle)

    print("\n--- Stages 3 & 4 Transformation Summary ---")
    for key, val in result.audit_metrics.items():
        print(f"{key:34s}: {val}")

    print("\nSample enriched ledger rows:")
    cols = [
        "transaction_id", "channel", "status", "merchant_tier", "kyc_tier",
        "gross_amount_ghs", "gross_fee_ghs", "net_revenue_ghs", "merchant_payout_ghs",
    ]
    print(result.ledger[cols].head(8).to_string(index=False))