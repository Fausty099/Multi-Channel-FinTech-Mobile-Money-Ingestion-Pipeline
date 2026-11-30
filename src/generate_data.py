"""
Stage 1: Synthetic Ghanaian FinTech Multi-Channel Data Generator.

Generates four realistic, intentionally messy raw data sources in data/raw/:
  1. users.db             (SQLite: verified customer KYC profiles)
  2. merchant_fees.xlsx   (Multi-tab Excel: merchants & tiered fee schedule)
  3. api_logs.json        (Nested JSON: Mobile Money API event logs)
  4. pos_transactions.csv (Out-of-order CSV: legacy card terminal dumps)
"""

import json
import random
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# --- Configuration & Reproducibility ---
SEED = 42
random.seed(SEED)
rng = np.random.default_rng(SEED)

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

N_USERS = 500
N_MERCHANTS = 40
N_MOMO_UNIQUE = 2910
N_MOMO_DUPES = 90       # 3,000 total raw MoMo events
N_POS_UNIQUE = 1940
N_POS_DUPES = 60        # 2,000 total raw POS rows

START_DATE = datetime(2026, 10, 1, 0, 0, 0, tzinfo=timezone.utc)
DAYS_SPAN = 30

# --- Domain Lookup Pools ---
FIRST_NAMES = [
    "Kwame", "Ama", "Kojo", "Abena", "Yaw", "Akosua", "Kofi", "Afua",
    "Kwabena", "Esi", "Nana", "Efua", "Fiifi", "Adjoa", "Selorm", "Mawuli"
]
LAST_NAMES = [
    "Mensah", "Boateng", "Owusu", "Appiah", "Osei", "Asante", "Acheampong",
    "Adjei", "Darko", "Tetteh", "Quaye", "Addo", "Amponsah", "Boadu"
]
REGIONS = [
    "Greater Accra", "Ashanti", "Western", "Central",
    "Eastern", "Northern", "Volta"
]
REGION_WEIGHTS = [0.38, 0.22, 0.11, 0.09, 0.08, 0.07, 0.05]

GHANA_PREFIXES = ["024", "054", "055", "020", "050", "027", "057"]
MOMO_PROVIDERS = ["MTN MoMo", "Telecel Cash", "AT Money"]
MOMO_WEIGHTS = [0.68, 0.22, 0.10]

CARD_SCHEMES = ["Visa", "Mastercard", "Gh-Link"]
CARD_WEIGHTS = [0.50, 0.35, 0.15]

MERCHANT_CATEGORIES = [
    "Retail", "Food & Beverage", "Utilities",
    "E-Commerce", "Pharmacy", "Logistics"
]
TIERS = ["Starter", "Growth", "Enterprise"]
TIER_WEIGHTS = [0.45, 0.35, 0.20]

STATUSES = ["SUCCESS", "FAILED", "REVERSED"]
STATUS_WEIGHTS = [0.88, 0.09, 0.03]


def random_timestamp() -> datetime:
    """Return a random UTC datetime within the 30-day window."""
    offset_seconds = int(rng.integers(0, DAYS_SPAN * 86400))
    return START_DATE + timedelta(seconds=offset_seconds)


def random_ghs_amount(min_amt: float = 5.0, max_amt: float = 15000.0) -> float:
    """Generate right-skewed GHS transaction amounts typical of retail payments."""
    amt = float(rng.lognormal(mean=4.8, sigma=1.1))
    amt = max(min_amt, min(amt, max_amt))
    return round(amt, 2)


def build_users_db() -> list[dict]:
    """Generate SQLite database (users.db) containing verified KYC profiles."""
    db_path = RAW_DIR / "users.db"
    users = []

    for i in range(1, N_USERS + 1):
        user_id = f"USR_{i:04d}"
        name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
        phone = f"{random.choice(GHANA_PREFIXES)}{rng.integers(1000000, 9999999)}"
        kyc_tier = random.choices(["Tier 1", "Tier 2", "Tier 3"], weights=[0.25, 0.45, 0.30])[0]
        region = random.choices(REGIONS, weights=REGION_WEIGHTS)[0]
        account_age_days = int(rng.integers(15, 1500))
        is_verified = 1 if kyc_tier in ("Tier 2", "Tier 3") else int(rng.choice([0, 1], p=[0.20, 0.80]))

        users.append({
            "user_id": user_id,
            "full_name": name,
            "phone_number": phone,
            "kyc_tier": kyc_tier,
            "region": region,
            "account_age_days": account_age_days,
            "is_verified": is_verified,
        })

    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP TABLE IF EXISTS users")
        conn.execute("""
            CREATE TABLE users (
                user_id TEXT PRIMARY KEY,
                full_name TEXT NOT NULL,
                phone_number TEXT NOT NULL,
                kyc_tier TEXT NOT NULL,
                region TEXT NOT NULL,
                account_age_days INTEGER NOT NULL,
                is_verified INTEGER NOT NULL
            )
        """)
        conn.executemany("""
            INSERT INTO users (
                user_id, full_name, phone_number, kyc_tier,
                region, account_age_days, is_verified
            ) VALUES (
                :user_id, :full_name, :phone_number, :kyc_tier,
                :region, :account_age_days, :is_verified
            )
        """, users)
        conn.commit()

    return users


def build_merchant_fees_excel() -> list[str]:
    """Generate multi-tab Excel workbook (merchant_fees.xlsx) with subtle finance-team noise."""
    xlsx_path = RAW_DIR / "merchant_fees.xlsx"
    merchants = []

    for i in range(1, N_MERCHANTS + 1):
        merchant_id = f"MCH_{i:03d}"
        category = random.choice(MERCHANT_CATEGORIES)
        tier = random.choices(TIERS, weights=TIER_WEIGHTS)[0]

        # Inject realistic manual-entry whitespace/casing noise on ~15% of rows
        if rng.random() < 0.15:
            tier = random.choice([f" {tier.lower()} ", tier.upper(), f"{tier}  "])

        merchants.append({
            "merchant_id": merchant_id,
            "merchant_name": f"Ghana {category.split()[0]} Hub {i:02d}",
            "business_category": category,
            "merchant_tier": tier,
            "settlement_cycle_days": 1 if "enterprise" in tier.lower() else 2,
        })

    fee_schedule = [
        {"merchant_tier": "Starter",    "channel": "MOBILE_MONEY",   "fee_rate_pct": 1.95, "flat_fee_ghs": 0.00, "fee_cap_ghs": 150.00, "processor_cost_pct": 0.75},
        {"merchant_tier": "Growth",     "channel": " mobile_money ", "fee_rate_pct": 1.50, "flat_fee_ghs": 0.00, "fee_cap_ghs": 120.00, "processor_cost_pct": 0.70},
        {"merchant_tier": "Enterprise", "channel": "MOBILE_MONEY",   "fee_rate_pct": 1.15, "flat_fee_ghs": 0.00, "fee_cap_ghs": 100.00, "processor_cost_pct": 0.60},
        {"merchant_tier": "Starter",    "channel": "POS_CARD",       "fee_rate_pct": 2.25, "flat_fee_ghs": 0.50, "fee_cap_ghs": 250.00, "processor_cost_pct": 1.10},
        {"merchant_tier": "Growth",     "channel": "POS_CARD",       "fee_rate_pct": 1.85, "flat_fee_ghs": 0.25, "fee_cap_ghs": 200.00, "processor_cost_pct": 1.00},
        {"merchant_tier": "Enterprise", "channel": "pos_card",       "fee_rate_pct": 1.45, "flat_fee_ghs": 0.00, "fee_cap_ghs": 175.00, "processor_cost_pct": 0.85},
    ]

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        pd.DataFrame(merchants).to_excel(writer, sheet_name="merchants", index=False)
        pd.DataFrame(fee_schedule).to_excel(writer, sheet_name="fee_schedule", index=False)

    return [m["merchant_id"] for m in merchants]


def build_api_logs_json(users: list[dict], merchant_ids: list[str]) -> dict:
    """Generate nested Mobile Money API JSON logs (api_logs.json)."""
    json_path = RAW_DIR / "api_logs.json"
    events = []
    orphan_users = 0
    unmapped_merchants = 0

    for i in range(1, N_MOMO_UNIQUE + 1):
        ts = random_timestamp()
        status = random.choices(STATUSES, weights=STATUS_WEIGHTS)[0]

        # 4% orphaned guest users not present in users.db
        if rng.random() < 0.04:
            user_id = f"USR_99{rng.integers(10, 99)}"
            phone = f"{random.choice(GHANA_PREFIXES)}{rng.integers(1000000, 9999999)}"
            orphan_users += 1
        else:
            u = random.choice(users)
            user_id = u["user_id"]
            phone = u["phone_number"]

        # 2% unmapped merchants not present in merchant_fees.xlsx
        if rng.random() < 0.02:
            merchant_id = f"MCH_9{rng.integers(10, 99)}"
            unmapped_merchants += 1
        else:
            merchant_id = random.choice(merchant_ids)

        telco_meta = {"gateway_ref": f"GW-{rng.integers(100000, 999999)}"}
        # Occasionally omit optional nested key to test defensive flattening
        if rng.random() > 0.12:
            telco_meta["network_latency_ms"] = int(rng.integers(90, 1450))

        events.append({
            "event_id": f"MOMO_202610_{i:05d}",
            "timestamp_ms": int(ts.timestamp() * 1000),
            "status": status.lower() if rng.random() < 0.08 else status,
            "customer": {
                "user_id": user_id,
                "wallet_provider": random.choices(MOMO_PROVIDERS, weights=MOMO_WEIGHTS)[0],
                "msisdn": phone,
            },
            "merchant": {
                "merchant_id": merchant_id,
            },
            "payment": {
                "amount": random_ghs_amount(),
                "currency": "GHS",
            },
            "telco_meta": telco_meta,
        })

    # Inject duplicate webhook retries
    duplicates = random.sample(events, k=N_MOMO_DUPES)
    events.extend(duplicates)
    random.shuffle(events)

    payload = {
        "source": "momo_api_gateway_v2",
        "exported_at_utc": datetime(2026, 11, 1, 2, 0, 0, tzinfo=timezone.utc).isoformat(),
        "record_count": len(events),
        "transactions": events,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return {
        "total_rows": len(events),
        "duplicates": N_MOMO_DUPES,
        "orphan_users": orphan_users,
        "unmapped_merchants": unmapped_merchants,
    }


def build_pos_transactions_csv(users: list[dict], merchant_ids: list[str]) -> dict:
    """Generate out-of-order legacy POS CSV dump (pos_transactions.csv)."""
    csv_path = RAW_DIR / "pos_transactions.csv"
    rows = []
    orphan_users = 0
    unmapped_merchants = 0

    # Pool of 60 physical terminals with leading zeros (e.g., "004192")
    terminal_pool = [f"{rng.integers(100, 9999):06d}" for _ in range(60)]
    date_formats = [
        "%Y-%m-%d %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
        "%Y-%m-%dT%H:%M:%SZ",
    ]

    for i in range(1, N_POS_UNIQUE + 1):
        ts = random_timestamp()
        fmt = random.choice(date_formats)
        status = random.choices(STATUSES, weights=STATUS_WEIGHTS)[0]

        if rng.random() < 0.04:
            user_id = f"USR_98{rng.integers(10, 99)}"
            orphan_users += 1
        else:
            user_id = random.choice(users)["user_id"]

        if rng.random() < 0.02:
            merchant_id = f"MCH_8{rng.integers(10, 99)}"
            unmapped_merchants += 1
        else:
            merchant_id = random.choice(merchant_ids)

        rows.append({
            "txn_ref": f"POS_202610_{i:05d}",
            "terminal_id": random.choice(terminal_pool),
            "cust_id": f" {user_id} " if rng.random() < 0.05 else user_id,
            "merch_id": merchant_id,
            "card_scheme": random.choices(CARD_SCHEMES, weights=CARD_WEIGHTS)[0],
            "txn_amount": random_ghs_amount(min_amt=15.0, max_amt=15000.0),
            "currency": "GHS",
            "txn_status": f"{status} " if rng.random() < 0.06 else status,
            "txn_timestamp": ts.strftime(fmt),
        })

    # Inject duplicate terminal batch retries and shuffle completely out of order
    duplicates = random.sample(rows, k=N_POS_DUPES)
    rows.extend(duplicates)
    random.shuffle(rows)

    pd.DataFrame(rows).to_csv(csv_path, index=False)

    return {
        "total_rows": len(rows),
        "duplicates": N_POS_DUPES,
        "orphan_users": orphan_users,
        "unmapped_merchants": unmapped_merchants,
    }


def main() -> None:
    print("Generating synthetic Ghanaian FinTech raw datasets...")
    users = build_users_db()
    merchant_ids = build_merchant_fees_excel()
    momo_stats = build_api_logs_json(users, merchant_ids)
    pos_stats = build_pos_transactions_csv(users, merchant_ids)

    print("\n--- Stage 1 Generation Summary ---")
    print(f"1. users.db             -> {len(users):,} customer KYC rows")
    print(f"2. merchant_fees.xlsx   -> {len(merchant_ids):,} merchants | 6 fee schedule rules")
    print(
        f"3. api_logs.json        -> {momo_stats['total_rows']:,} raw events "
        f"({momo_stats['duplicates']} dupes, {momo_stats['orphan_users']} orphan users, "
        f"{momo_stats['unmapped_merchants']} unmapped merchants)"
    )
    print(
        f"4. pos_transactions.csv -> {pos_stats['total_rows']:,} raw rows "
        f"({pos_stats['duplicates']} dupes, {pos_stats['orphan_users']} orphan users, "
        f"{pos_stats['unmapped_merchants']} unmapped merchants)"
    )
    print(f"\nAll raw files written to: {RAW_DIR.resolve()}")


if __name__ == "__main__":
    main()