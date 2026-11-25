"""
Stage 2: Multi-Source Extraction Layer.

Reads the four heterogeneous raw sources from data/raw/ into a typed
RawDataBundle without mutating source files or applying business rules:
  - api_logs.json        -> flattened Mobile Money events DataFrame
  - pos_transactions.csv -> strictly typed legacy POS DataFrame
  - merchant_fees.xlsx   -> merchants & fee_schedule DataFrames
  - users.db             -> customer KYC profiles DataFrame
"""

from contextlib import closing
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import sqlite3

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_RAW_DIR = Path("data/raw")
REQUIRED_EXCEL_SHEETS = {"merchants", "fee_schedule"}


@dataclass
class RawDataBundle:
    """Container holding all raw extracted DataFrames and source diagnostics."""
    momo_logs: pd.DataFrame
    pos_transactions: pd.DataFrame
    merchants: pd.DataFrame
    fee_schedule: pd.DataFrame
    users: pd.DataFrame


def _require_file(path: Path) -> None:
    """Fail fast with a clear message if an expected raw file is missing."""
    if not path.exists():
        raise FileNotFoundError(
            f"Required raw file not found: {path.resolve()}. "
            "Run 'python src/generate_data.py' first."
        )


def extract_api_logs(json_path: Path) -> pd.DataFrame:
    """Extract and flatten nested Mobile Money API logs from JSON."""
    _require_file(json_path)

    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if "transactions" not in payload or not isinstance(payload["transactions"], list):
        raise ValueError(f"Expected a 'transactions' list inside {json_path.name}.")

    df = pd.json_normalize(payload["transactions"], sep="_")

    # Enforce string dtype on identifiers and MSISDN (Ghana phone numbers)
    str_cols = [
        "event_id",
        "customer_user_id",
        "customer_msisdn",
        "merchant_merchant_id",
        "telco_meta_gateway_ref",
    ]
    for col in str_cols:
        if col in df.columns:
            df[col] = df[col].astype("string")

    logger.info(
        "Extracted api_logs.json: %d rows, %d flattened columns (source=%s)",
        len(df),
        len(df.columns),
        payload.get("source", "unknown"),
    )
    return df


def extract_pos_transactions(csv_path: Path) -> pd.DataFrame:
    """Extract legacy POS CSV while preserving leading zeros on terminal/ID fields."""
    _require_file(csv_path)

    dtype_map = {
        "txn_ref": "string",
        "terminal_id": "string",
        "cust_id": "string",
        "merch_id": "string",
        "card_scheme": "string",
        "currency": "string",
        "txn_status": "string",
        "txn_timestamp": "string",
    }
    df = pd.read_csv(csv_path, dtype=dtype_map)

    logger.info(
        "Extracted pos_transactions.csv: %d rows, %d columns",
        len(df),
        len(df.columns),
    )
    return df


def extract_merchant_fees(xlsx_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract both tabs ('merchants' and 'fee_schedule') from the finance workbook."""
    _require_file(xlsx_path)

    sheets: dict[str, pd.DataFrame] = pd.read_excel(
        xlsx_path,
        sheet_name=None,
        engine="openpyxl",
        dtype={"merchant_id": "string"},
    )

    missing_sheets = REQUIRED_EXCEL_SHEETS - set(sheets.keys())
    if missing_sheets:
        raise ValueError(
            f"Workbook {xlsx_path.name} is missing required tabs: {sorted(missing_sheets)}"
        )

    merchants_df = sheets["merchants"]
    fee_schedule_df = sheets["fee_schedule"]

    logger.info(
        "Extracted merchant_fees.xlsx: merchants=%d rows, fee_schedule=%d rows",
        len(merchants_df),
        len(fee_schedule_df),
    )
    return merchants_df, fee_schedule_df


def extract_users_db(db_path: Path) -> pd.DataFrame:
    """Extract verified customer KYC profiles from SQLite safely."""
    _require_file(db_path)

    query = """
        SELECT
            user_id,
            full_name,
            phone_number,
            kyc_tier,
            region,
            account_age_days,
            is_verified
        FROM users
    """
    with closing(sqlite3.connect(db_path)) as conn:
        df = pd.read_sql_query(query, conn)

    for col in ("user_id", "full_name", "phone_number", "kyc_tier", "region"):
        df[col] = df[col].astype("string")

    logger.info("Extracted users.db: %d KYC rows", len(df))
    return df


def extract_all(raw_dir: Path = DEFAULT_RAW_DIR) -> RawDataBundle:
    """Run all four extraction connectors and return a RawDataBundle."""
    momo_df = extract_api_logs(raw_dir / "api_logs.json")
    pos_df = extract_pos_transactions(raw_dir / "pos_transactions.csv")
    merchants_df, fee_schedule_df = extract_merchant_fees(raw_dir / "merchant_fees.xlsx")
    users_df = extract_users_db(raw_dir / "users.db")

    return RawDataBundle(
        momo_logs=momo_df,
        pos_transactions=pos_df,
        merchants=merchants_df,
        fee_schedule=fee_schedule_df,
        users=users_df,
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    bundle = extract_all()

    print("\n--- Stage 2 Extraction Verification ---")
    print(f"MoMo logs shape      : {bundle.momo_logs.shape}")
    print(f"MoMo columns         : {list(bundle.momo_logs.columns)}")
    print(f"POS CSV shape        : {bundle.pos_transactions.shape}")
    print(f"Sample terminal IDs  : {bundle.pos_transactions['terminal_id'].head(5).tolist()}")
    print(f"Merchants shape      : {bundle.merchants.shape}")
    print(f"Fee schedule shape   : {bundle.fee_schedule.shape}")
    print(f"Users KYC shape      : {bundle.users.shape}")
    print(f"Sample phone numbers : {bundle.users['phone_number'].head(5).tolist()}")