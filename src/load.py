"""
Stage 6: Dual-Purpose Export Layer (ML-Ready Parquet + Executive Excel + Quarantine CSV).

Consumes the validated TransformResult and ValidationReport from Stages 3-5
and writes three isolated, consumer-optimized deliverables:
  1. data/processed/fintech_transactions.parquet
  2. data/quarantine/unmatched_records.csv
  3. reports/executive_summary.xlsx
"""

from dataclasses import dataclass
import logging
from pathlib import Path

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd

from src.transform import TransformResult
from src.validate import ValidationReport

logger = logging.getLogger(__name__)

PROCESSED_DIR = Path("data/processed")
QUARANTINE_DIR = Path("data/quarantine")
REPORTS_DIR = Path("reports")

CATEGORICAL_COLUMNS = (
    "channel",
    "provider",
    "currency",
    "status",
    "kyc_tier",
    "region",
    "business_category",
    "merchant_tier",
)

# Excel styling palette (clean corporate navy/slate theme)
HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
SUBHEADER_FILL = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
PASS_FILL = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
FAIL_FILL = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")

HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
SECTION_FONT = Font(name="Calibri", size=12, bold=True, color="1F4E78")
BOLD_FONT = Font(name="Calibri", size=11, bold=True)
BODY_FONT = Font(name="Calibri", size=11)

THIN_BORDER = Border(
    left=Side(style="thin", color="D9D9D9"),
    right=Side(style="thin", color="D9D9D9"),
    top=Side(style="thin", color="D9D9D9"),
    bottom=Side(style="thin", color="D9D9D9"),
)

GHS_FORMAT = '"GHS "#,##0.00'
INT_FORMAT = "#,##0"
PCT_FORMAT = "0.00%"


@dataclass
class LoadArtifacts:
    """Paths and sizes of all exported Stage 6 files."""
    parquet_path: Path
    quarantine_path: Path
    excel_path: Path


def export_ml_parquet(ledger: pd.DataFrame, output_path: Path) -> Path:
    """Write strictly typed, Snappy-compressed Parquet file ready for ML."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ml_df = ledger.copy()

    for col in CATEGORICAL_COLUMNS:
        if col in ml_df.columns:
            ml_df[col] = ml_df[col].astype("category")

    ml_df.to_parquet(
        output_path,
        engine="pyarrow",
        compression="snappy",
        index=False,
    )

    size_kb = output_path.stat().st_size / 1024.0
    logger.info(
        "Exported ML Parquet: %s (%d rows, %d cols, %.1f KB)",
        output_path,
        len(ml_df),
        len(ml_df.columns),
        size_kb,
    )
    return output_path


def export_quarantine_csv(quarantine: pd.DataFrame, output_path: Path) -> Path:
    """Write unmapped/anomalous transactions to an auditable CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    quarantine.to_csv(output_path, index=False)
    logger.info("Exported Quarantine CSV: %s (%d rows)", output_path, len(quarantine))
    return output_path


def _add_settlement_helpers(ledger: pd.DataFrame) -> pd.DataFrame:
    """Create temporary numeric helper columns for clean vectorized aggregations."""
    df = ledger.copy()
    is_settled = df["status"].eq("SUCCESS")
    df["_is_settled"] = is_settled.astype("int64")
    df["_settled_gtv_ghs"] = np.where(is_settled, df["gross_amount_ghs"], 0.0)
    return df


def _build_channel_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate KPIs by payment channel (Mobile Money vs. POS Card)."""
    summary = (
        df.groupby("channel", as_index=False, observed=True)
        .agg(
            total_txns=("transaction_id", "count"),
            settled_txns=("_is_settled", "sum"),
            settled_gtv_ghs=("_settled_gtv_ghs", "sum"),
            gross_fees_ghs=("gross_fee_ghs", "sum"),
            processor_cost_ghs=("processor_cost_ghs", "sum"),
            net_revenue_ghs=("net_revenue_ghs", "sum"),
            merchant_payout_ghs=("merchant_payout_ghs", "sum"),
        )
        .sort_values("settled_gtv_ghs", ascending=False)
    )
    summary["success_rate"] = summary["settled_txns"] / summary["total_txns"]
    summary["effective_take_rate"] = np.where(
        summary["settled_gtv_ghs"] > 0,
        summary["gross_fees_ghs"] / summary["settled_gtv_ghs"],
        0.0,
    )
    summary["avg_ticket_ghs"] = np.where(
        summary["settled_txns"] > 0,
        summary["settled_gtv_ghs"] / summary["settled_txns"],
        0.0,
    )
    return summary[
        [
            "channel",
            "total_txns",
            "settled_txns",
            "success_rate",
            "settled_gtv_ghs",
            "gross_fees_ghs",
            "processor_cost_ghs",
            "net_revenue_ghs",
            "merchant_payout_ghs",
            "effective_take_rate",
            "avg_ticket_ghs",
        ]
    ]


def _build_tier_provider_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate KPIs by channel, merchant tier, and provider."""
    grouped = (
        df.groupby(["channel", "merchant_tier", "provider"], as_index=False, observed=True)
        .agg(
            total_txns=("transaction_id", "count"),
            settled_txns=("_is_settled", "sum"),
            settled_gtv_ghs=("_settled_gtv_ghs", "sum"),
            gross_fees_ghs=("gross_fee_ghs", "sum"),
            processor_cost_ghs=("processor_cost_ghs", "sum"),
            net_revenue_ghs=("net_revenue_ghs", "sum"),
        )
        .sort_values(["channel", "net_revenue_ghs"], ascending=[True, False])
    )
    grouped["success_rate"] = grouped["settled_txns"] / grouped["total_txns"]
    grouped["avg_ticket_ghs"] = np.where(
        grouped["settled_txns"] > 0,
        grouped["settled_gtv_ghs"] / grouped["settled_txns"],
        0.0,
    )
    return grouped[
        [
            "channel",
            "merchant_tier",
            "provider",
            "total_txns",
            "settled_txns",
            "success_rate",
            "settled_gtv_ghs",
            "gross_fees_ghs",
            "processor_cost_ghs",
            "net_revenue_ghs",
            "avg_ticket_ghs",
        ]
    ]


def _build_daily_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily volume, settled GTV, and net revenue."""
    daily = (
        df.groupby("txn_date", as_index=False, observed=True)
        .agg(
            total_txns=("transaction_id", "count"),
            settled_txns=("_is_settled", "sum"),
            settled_gtv_ghs=("_settled_gtv_ghs", "sum"),
            gross_fees_ghs=("gross_fee_ghs", "sum"),
            net_revenue_ghs=("net_revenue_ghs", "sum"),
        )
        .sort_values("txn_date", ascending=True)
    )
    daily["success_rate"] = daily["settled_txns"] / daily["total_txns"]
    return daily[
        [
            "txn_date",
            "total_txns",
            "settled_txns",
            "success_rate",
            "settled_gtv_ghs",
            "gross_fees_ghs",
            "net_revenue_ghs",
        ]
    ]


def _write_styled_table(
    ws: openpyxl.worksheet.worksheet.Worksheet,
    df: pd.DataFrame,
    start_row: int,
    col_formats: dict[str, str],
    header_labels: dict[str, str] | None = None,
) -> int:
    """Write a DataFrame to an openpyxl worksheet with headers, borders, and formats."""
    headers = [header_labels.get(c, c) if header_labels else c for c in df.columns]

    for col_idx, text in enumerate(headers, start=1):
        cell = ws.cell(row=start_row, column=col_idx, value=text)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = THIN_BORDER
    ws.row_dimensions[start_row].height = 22

    for row_offset, row_values in enumerate(df.itertuples(index=False), start=1):
        excel_row = start_row + row_offset
        for col_idx, (col_name, val) in enumerate(zip(df.columns, row_values), start=1):
            clean_val = val.item() if hasattr(val, "item") else val
            cell = ws.cell(row=excel_row, column=col_idx, value=clean_val)
            cell.font = BODY_FONT
            cell.border = THIN_BORDER
            if col_name in col_formats:
                cell.number_format = col_formats[col_name]
                cell.alignment = Alignment(horizontal="right", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center")

    return start_row + len(df) + 1


def _autofit_columns(ws: openpyxl.worksheet.worksheet.Worksheet, max_width: int = 48) -> None:
    """Adjust column widths based on cell content lengths."""
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        longest = 0
        for cell in col:
            val_str = "" if cell.value is None else str(cell.value)
            longest = max(longest, len(val_str))
        ws.column_dimensions[col_letter].width = min(max(longest + 4, 14), max_width)


def export_executive_excel(
    result: TransformResult,
    validation_report: ValidationReport,
    output_path: Path,
) -> Path:
    """Build a formatted 4-tab executive summary workbook in Excel."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = _add_settlement_helpers(result.ledger)
    metrics = result.audit_metrics

    channel_summary = _build_channel_summary(df)
    tier_breakdown = _build_tier_provider_breakdown(df)
    daily_trend = _build_daily_trend(df)

    total_valid = len(df)
    settled_txns = int(df["_is_settled"].sum())
    settled_gtv = float(df["_settled_gtv_ghs"].sum())
    gross_fees = float(df["gross_fee_ghs"].sum())
    proc_cost = float(df["processor_cost_ghs"].sum())
    net_revenue = float(df["net_revenue_ghs"].sum())
    merchant_payout = float(df["merchant_payout_ghs"].sum())
    success_rate = settled_txns / total_valid if total_valid else 0.0
    take_rate = gross_fees / settled_gtv if settled_gtv else 0.0
    net_margin = net_revenue / gross_fees if gross_fees else 0.0

    wb = openpyxl.Workbook()

    # --- Tab 1: Executive_Overview ---
    ws_exec = wb.active
    ws_exec.title = "Executive_Overview"
    ws_exec["A1"] = "Ghanaian FinTech Multi-Channel Executive Summary"
    ws_exec["A1"].font = Font(name="Calibri", size=15, bold=True, color="1F4E78")
    ws_exec["A2"] = "Settled Revenue, Volume & Channel Performance (Currency: GHS)"
    ws_exec["A2"].font = Font(name="Calibri", size=10, italic=True, color="595959")

    kpi_rows = [
        ("Total Valid Transactions Processed", total_valid, INT_FORMAT),
        ("Settled Transactions (SUCCESS)", settled_txns, INT_FORMAT),
        ("Overall Transaction Success Rate", success_rate, PCT_FORMAT),
        ("Total Settled Gross Transaction Volume (GTV)", settled_gtv, GHS_FORMAT),
        ("Total Gross Fees Earned", gross_fees, GHS_FORMAT),
        ("Total Direct Telco / Processor Cost", proc_cost, GHS_FORMAT),
        ("Total Net Platform Revenue", net_revenue, GHS_FORMAT),
        ("Total Merchant Payouts", merchant_payout, GHS_FORMAT),
        ("Effective Gross Take Rate", take_rate, PCT_FORMAT),
        ("Net Revenue Margin (% of Gross Fees)", net_margin, PCT_FORMAT),
    ]

    ws_exec["A4"] = "Key Performance Indicator"
    ws_exec["B4"] = "Value"
    for cell in (ws_exec["A4"], ws_exec["B4"]):
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = THIN_BORDER
    ws_exec.row_dimensions[4].height = 22

    for idx, (label, val, num_fmt) in enumerate(kpi_rows, start=5):
        c_lbl = ws_exec.cell(row=idx, column=1, value=label)
        c_val = ws_exec.cell(row=idx, column=2, value=val)
        c_lbl.font = BOLD_FONT if "Net Platform Revenue" in label else BODY_FONT
        c_val.font = BOLD_FONT if "Net Platform Revenue" in label else BODY_FONT
        c_val.number_format = num_fmt
        c_val.alignment = Alignment(horizontal="right", vertical="center")
        c_lbl.border = THIN_BORDER
        c_val.border = THIN_BORDER

    channel_start = 5 + len(kpi_rows) + 2
    ws_exec.cell(row=channel_start - 1, column=1, value="Channel Split Summary").font = SECTION_FONT

    shared_headers = {
        "channel": "Channel",
        "merchant_tier": "Merchant Tier",
        "provider": "Provider / Scheme",
        "txn_date": "Date (UTC)",
        "total_txns": "Total Txns",
        "settled_txns": "Settled Txns",
        "success_rate": "Success Rate",
        "settled_gtv_ghs": "Settled GTV",
        "gross_fees_ghs": "Gross Fees",
        "processor_cost_ghs": "Processor Cost",
        "net_revenue_ghs": "Net Revenue",
        "merchant_payout_ghs": "Merchant Payout",
        "effective_take_rate": "Take Rate",
        "avg_ticket_ghs": "Avg Ticket",
    }
    shared_formats = {
        "total_txns": INT_FORMAT,
        "settled_txns": INT_FORMAT,
        "success_rate": PCT_FORMAT,
        "settled_gtv_ghs": GHS_FORMAT,
        "gross_fees_ghs": GHS_FORMAT,
        "processor_cost_ghs": GHS_FORMAT,
        "net_revenue_ghs": GHS_FORMAT,
        "merchant_payout_ghs": GHS_FORMAT,
        "effective_take_rate": PCT_FORMAT,
        "avg_ticket_ghs": GHS_FORMAT,
    }

    _write_styled_table(ws_exec, channel_summary, channel_start, shared_formats, shared_headers)
    ws_exec.freeze_panes = "A5"
    _autofit_columns(ws_exec)

    # --- Tab 2: Channel_Tier_Breakdown ---
    ws_tier = wb.create_sheet("Channel_Tier_Breakdown")
    ws_tier["A1"] = "Performance by Channel, Merchant Tier & Payment Provider"
    ws_tier["A1"].font = SECTION_FONT
    _write_styled_table(ws_tier, tier_breakdown, 3, shared_formats, shared_headers)
    ws_tier.freeze_panes = "A4"
    _autofit_columns(ws_tier)

    # --- Tab 3: Daily_Trend ---
    ws_daily = wb.create_sheet("Daily_Trend")
    ws_daily["A1"] = "Daily Settled Volume & Net Revenue Trend (UTC)"
    ws_daily["A1"].font = SECTION_FONT
    _write_styled_table(ws_daily, daily_trend, 3, shared_formats, shared_headers)
    ws_daily.freeze_panes = "A4"
    _autofit_columns(ws_daily)

    # --- Tab 4: Data_Quality_Audit ---
    ws_audit = wb.create_sheet("Data_Quality_Audit")
    ws_audit["A1"] = "Ingestion Reconciliation & Data Quality Audit"
    ws_audit["A1"].font = SECTION_FONT

    audit_df = pd.DataFrame([
        {"audit_metric": k.replace("_", " ").title(), "recorded_value": str(v)}
        for k, v in metrics.items()
    ])
    next_row = _write_styled_table(
        ws_audit,
        audit_df,
        3,
        col_formats={},
        header_labels={"audit_metric": "Pipeline Metric", "recorded_value": "Recorded Value"},
    )

    ws_audit.cell(row=next_row + 1, column=1, value="Stage 5 Automated Validation Scorecard").font = SECTION_FONT
    scorecard_df = validation_report.to_dataframe()
    scorecard_start = next_row + 2
    _write_styled_table(
        ws_audit,
        scorecard_df,
        scorecard_start,
        col_formats={},
        header_labels={"check_name": "Validation Gate", "status": "Status", "detail": "Audit Detail"},
    )

    # Highlight PASS / FAIL cells in column B of the scorecard
    for r in range(scorecard_start + 1, scorecard_start + 1 + len(scorecard_df)):
        status_cell = ws_audit.cell(row=r, column=2)
        status_cell.alignment = Alignment(horizontal="center", vertical="center")
        status_cell.font = BOLD_FONT
        status_cell.fill = PASS_FILL if status_cell.value == "PASS" else FAIL_FILL

    ws_audit.freeze_panes = "A4"
    _autofit_columns(ws_audit, max_width=72)

    wb.save(output_path)
    logger.info("Exported Executive Excel Report: %s (4 tabs)", output_path)
    return output_path


def load_all(
    result: TransformResult,
    validation_report: ValidationReport,
    processed_dir: Path = PROCESSED_DIR,
    quarantine_dir: Path = QUARANTINE_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> LoadArtifacts:
    """Execute Stage 6 exports after Stage 5 validation succeeds."""
    parquet_path = export_ml_parquet(
        result.ledger, processed_dir / "fintech_transactions.parquet"
    )
    quarantine_path = export_quarantine_csv(
        result.quarantine, quarantine_dir / "unmatched_records.csv"
    )
    excel_path = export_executive_excel(
        result, validation_report, reports_dir / "executive_summary.xlsx"
    )
    return LoadArtifacts(
        parquet_path=parquet_path,
        quarantine_path=quarantine_path,
        excel_path=excel_path,
    )
