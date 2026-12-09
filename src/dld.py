"""Clean DLD data and publish precomputed area-quarter metrics."""

from __future__ import annotations

import json
import os
import uuid
from datetime import date
from pathlib import Path
from typing import Any

import duckdb

DATASETS = {
    "transactions": "Real Estate Transactions.csv",
    "rental_contracts": "Rental Contracts.csv",
}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_ROOT = PROJECT_ROOT / "data" / "raw"
DEFAULT_RAW_DIR = DEFAULT_RAW_ROOT / "csv DLD"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "dld"


START_DATE = date(2022, 1, 1)
SALE_GROUP = "Sales"
RESIDENTIAL_USAGE = "Residential"
EXISTING_REGISTRATION = "Existing Properties"
OFF_PLAN_REGISTRATION = "Off-Plan Properties"
_MIN_YIELD_RENTAL_CONTRACTS = 4
_MIN_YIELD_SALE_TRANSACTIONS = 4
_MIN_PUBLISHABLE_YIELD_PERCENT = 2.0
_MAX_PUBLISHABLE_YIELD_PERCENT = 15.0
INCLUDED_RENTAL_PROPERTY_TYPES = (
    "Flat",
    "Arabian House",
    "Villa",
    "Penthouse",
    "Complex Villas",
    "Villa addendum",
)
AREA_UNIT = "sqm (confirmed by project owner)"

# retaining only relavant fields
_TRANSACTION_FIELDS = (
    "actual_worth",
    "area_id",
    "area_name_en",
    "instance_date",
    "meter_sale_price",
    "procedure_area",
    "property_type_en",
    "property_usage_en",
    "reg_type_en",
    "transaction_id",
    "trans_group_en",
)
_RENTAL_FIELDS = (
    "actual_area",
    "annual_amount",
    "area_id",
    "area_name_en",
    "contract_id",
    "contract_reg_type_en",
    "contract_start_date",
    "ejari_property_type_en",
    "property_usage_en",
)


def _quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _quote_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _text(column: str) -> str:
    quoted = _quote_identifier(column)
    return f"NULLIF(TRIM({quoted}), '')"


def _number(column: str) -> str:
    return f"TRY_CAST({_text(column)} AS DOUBLE)"


def _require_columns(columns: list[str], required: tuple[str, ...], source: Path) -> None:
    missing = [column for column in required if column not in columns]
    if missing:
        raise ValueError(f"{source.name} is missing required columns: {missing}")


def _validate_output_path(path: Path) -> None:
    try:
        path.resolve().relative_to(DEFAULT_RAW_ROOT.resolve())
    except ValueError:
        return
    raise ValueError("Generated outputs must be written outside data/raw/.")


def _atomic_copy(
    connection: duckdb.DuckDBPyConnection,
    query: str,
    output_path: Path,
    *,
    overwrite: bool,
) -> None:
    _validate_output_path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. Pass overwrite=True to replace it."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(
        f".{output_path.stem}.{uuid.uuid4().hex}.tmp.parquet"
    )
    try:
        connection.execute(
            f"COPY ({query}) TO {_quote_literal(str(temporary_path.resolve()))} "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        if not temporary_path.is_file():
            raise RuntimeError(f"DuckDB did not create the expected output: {temporary_path}")
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _write_json(
    output_path: Path,
    payload: dict[str, Any],
    *,
    overwrite: bool,
) -> None:
    _validate_output_path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. Pass overwrite=True to replace it."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(
        f".{output_path.stem}.{uuid.uuid4().hex}.tmp"
    )
    try:
        temporary_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _count_parquet(connection: duckdb.DuckDBPyConnection, path: Path) -> int:
    count = connection.execute(
        "SELECT COUNT(*) FROM read_parquet(?)", [str(path.resolve())]
    ).fetchone()
    if count is None:
        raise RuntimeError(f"Could not count rows in {path}")
    return int(count[0])


def read_csv_relation(
    connection: duckdb.DuckDBPyConnection,
    path: Path,
) -> duckdb.DuckDBPyRelation:
    """Read a DLD CSV as text"""
    # Read as text so the profile can report bad values instead of silently coercing them.
    return connection.read_csv(
        str(path),
        header=True,
        delimiter=",",
        all_varchar=True,
        sample_size=20_000,
    )

def clean_transactions(
    source_path: Path | None = None,
    output_path: Path | None = None,
    *,
    as_of: date | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Keep dated residential sales from 2022 onward with metric-relevant fields."""
    source_path = Path(source_path or DEFAULT_RAW_DIR / DATASETS["transactions"])
    output_path = Path(output_path or DEFAULT_OUTPUT_DIR / "cleaned_transactions.parquet")
    as_of = as_of or date.today()
    if not source_path.is_file():
        raise FileNotFoundError(f"Transaction CSV not found: {source_path}")
    if as_of < START_DATE:
        raise ValueError(f"as_of must be on or after {START_DATE.isoformat()}")

    with duckdb.connect() as connection:
        relation = read_csv_relation(connection, source_path)
        columns = list(relation.columns)
        _require_columns(columns, _TRANSACTION_FIELDS, source_path)
        relation.create_view("raw_transactions", replace=True)
        dropped_ar = [column for column in columns if column.endswith("_ar")]
        query = f"""
            SELECT
                {_text("area_id")} AS area_id,
                {_text("area_name_en")} AS area_name_en,
                TRY_CAST({_text("instance_date")} AS DATE) AS instance_date,
                {_text("transaction_id")} AS transaction_id,
                {_text("reg_type_en")} AS registration_type,
                {_text("property_type_en")} AS property_type,
                {_number("actual_worth")} AS actual_worth_aed,
                {_number("procedure_area")} AS procedure_area,
                {_number("actual_worth")} / NULLIF({_number("procedure_area")}, 0)
                    AS sale_price_per_sqm,
                {_number("meter_sale_price")} AS source_meter_sale_price
            FROM raw_transactions
            WHERE LOWER({_text("trans_group_en")}) = LOWER({_quote_literal(SALE_GROUP)})
              AND LOWER({_text("property_usage_en")}) LIKE '%residential%'
              AND LOWER({_text("property_type_en")}) IN ('unit', 'villa')
              AND LOWER({_text("reg_type_en")}) IN (
                    LOWER({_quote_literal(EXISTING_REGISTRATION)}),
                    LOWER({_quote_literal(OFF_PLAN_REGISTRATION)})
                  )
              AND TRY_CAST({_text("instance_date")} AS DATE)
                    BETWEEN DATE '{START_DATE.isoformat()}' AND DATE '{as_of.isoformat()}'
              AND {_text("area_id")} IS NOT NULL
              AND {_number("actual_worth")} > 0
              AND {_number("procedure_area")} > 0
        """
        _atomic_copy(connection, query, output_path, overwrite=overwrite)
        row_count = _count_parquet(connection, output_path)

    if row_count == 0:
        raise ValueError("No residential sale rows remain after the configured date and value filters.")
    return {
        "input_path": str(source_path.resolve()),
        "output_path": str(output_path.resolve()),
        "row_count": row_count,
        "dropped_ar_columns": dropped_ar,
        "date_start": START_DATE.isoformat(),
        "date_end": as_of.isoformat(),
        "filters": {
            "transaction_group": SALE_GROUP,
            "property_usage_contains": RESIDENTIAL_USAGE,
            "property_types": ["Unit", "Villa"],
            "registration_types": [
                EXISTING_REGISTRATION,
                OFF_PLAN_REGISTRATION,
            ],
            "positive_worth_and_area": True,
            "area_unit": AREA_UNIT,
        },
    }


def clean_rentals(
    source_path: Path | None = None,
    output_path: Path | None = None,
    *,
    as_of: date | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Keep residential rental contracts from 2022 onward with usable rent and area."""
    source_path = Path(source_path or DEFAULT_RAW_DIR / DATASETS["rental_contracts"])
    output_path = Path(output_path or DEFAULT_OUTPUT_DIR / "cleaned_rentals.parquet")
    as_of = as_of or date.today()
    if not source_path.is_file():
        raise FileNotFoundError(f"Rental CSV not found: {source_path}")
    if as_of < START_DATE:
        raise ValueError(f"as_of must be on or after {START_DATE.isoformat()}")

    with duckdb.connect() as connection:
        relation = read_csv_relation(connection, source_path)
        columns = list(relation.columns)
        _require_columns(columns, _RENTAL_FIELDS, source_path)
        relation.create_view("raw_rentals", replace=True)
        dropped_ar = [column for column in columns if column.endswith("_ar")]
        included_rental_types = ", ".join(
            _quote_literal(value.casefold()) for value in INCLUDED_RENTAL_PROPERTY_TYPES
        )
        query = f"""
            SELECT
                {_text("area_id")} AS area_id,
                {_text("area_name_en")} AS area_name_en,
                TRY_CAST({_text("contract_start_date")} AS DATE) AS contract_start_date,
                {_text("contract_id")} AS contract_id,
                {_text("contract_reg_type_en")} AS contract_registration_type,
                {_text("ejari_property_type_en")} AS rental_property_type,
                {_number("annual_amount")} AS annual_amount_aed,
                {_number("actual_area")} AS actual_area,
                {_number("annual_amount")} / NULLIF({_number("actual_area")}, 0)
                    AS annual_rent_per_sqm
            FROM raw_rentals
            WHERE LOWER({_text("property_usage_en")}) LIKE '%residential%'
              AND LOWER({_text("ejari_property_type_en")}) IN ({included_rental_types})
              AND TRY_CAST({_text("contract_start_date")} AS DATE)
                    BETWEEN DATE '{START_DATE.isoformat()}' AND DATE '{as_of.isoformat()}'
              AND {_text("area_id")} IS NOT NULL
              AND {_number("annual_amount")} > 0
              AND {_number("actual_area")} > 0
        """
        _atomic_copy(connection, query, output_path, overwrite=overwrite)
        row_count = _count_parquet(connection, output_path)

    if row_count == 0:
        raise ValueError("No residential rental rows remain after the configured date and value filters.")
    return {
        "input_path": str(source_path.resolve()),
        "output_path": str(output_path.resolve()),
        "row_count": row_count,
        "dropped_ar_columns": dropped_ar,
        "date_start": START_DATE.isoformat(),
        "date_end": as_of.isoformat(),
        "filters": {
            "property_usage_contains": RESIDENTIAL_USAGE,
            "included_rental_property_types": list(INCLUDED_RENTAL_PROPERTY_TYPES),
            "positive_annual_amount_and_area": True,
            "area_unit": AREA_UNIT,
            "rent_observations": "New and Renew contracts, each weighted once",
        },
    }


def build_area_quarter_tables(
    transactions_path: Path,
    rentals_path: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    overwrite: bool = False,
) -> dict[str, str]:
    """Write sales, rent, crosswalk, and final area-quarter Parquet tables."""
    transactions_path = Path(transactions_path)
    rentals_path = Path(rentals_path)
    output_dir = Path(output_dir)
    for path in (transactions_path, rentals_path):
        if not path.is_file():
            raise FileNotFoundError(f"Cleaned Parquet file not found: {path}")

    outputs = {
        "sales": output_dir / "area_quarter_sales.parquet",
        "rentals": output_dir / "area_quarter_rentals.parquet",
        "crosswalk": output_dir / "area_crosswalk.parquet",
        "metrics": output_dir / "area_quarter_metrics.parquet",
    }
    for path in outputs.values():
        _validate_output_path(path)
        if path.exists() and not overwrite:
            raise FileExistsError(
                f"Output already exists: {path}. Pass overwrite=True to replace it."
            )
    with duckdb.connect() as connection:
        transaction_literal = _quote_literal(str(transactions_path.resolve()))
        rental_literal = _quote_literal(str(rentals_path.resolve()))
        connection.execute(
            f"CREATE VIEW transactions AS SELECT * FROM read_parquet({transaction_literal})"
        )
        connection.execute(
            f"CREATE VIEW rentals AS SELECT * FROM read_parquet({rental_literal})"
        )
        existing_sales = connection.execute(
            "SELECT COUNT(*) FROM transactions WHERE LOWER(registration_type) = LOWER(?)",
            [EXISTING_REGISTRATION],
        ).fetchone()
        if existing_sales is None or int(existing_sales[0]) == 0:
            raise ValueError(
                f"No sale rows use registration type {EXISTING_REGISTRATION!r}; "
                "verify the DLD registration labels before calculating yield."
            )

        _atomic_copy(
            connection,
            """
            SELECT
                area_id,
                MAX(area_name_en) AS area_name_en,
                DATE_TRUNC('quarter', instance_date)::DATE AS quarter_start,
                registration_type,
                COUNT(*) AS sale_record_count,
                COUNT(DISTINCT transaction_id) AS transaction_volume,
                COUNT(*) FILTER (WHERE transaction_id IS NULL) AS missing_transaction_id_count,
                QUANTILE_CONT(sale_price_per_sqm, 0.25) AS sale_price_q1_aed_per_sqm,
                QUANTILE_CONT(sale_price_per_sqm, 0.50) AS sale_price_median_aed_per_sqm,
                QUANTILE_CONT(sale_price_per_sqm, 0.75) AS sale_price_q3_aed_per_sqm,
                AVG(sale_price_per_sqm) AS sale_price_mean_aed_per_sqm,
                COUNT(*) FILTER (WHERE source_meter_sale_price IS NOT NULL
                    AND ABS(source_meter_sale_price - sale_price_per_sqm)
                        > GREATEST(0.01, ABS(sale_price_per_sqm) * 0.01))
                    AS reported_price_mismatch_count
            FROM transactions
            GROUP BY area_id, quarter_start, registration_type
            """,
            outputs["sales"],
            overwrite=overwrite,
        )
        _atomic_copy(
            connection,
            """
            SELECT
                area_id,
                MAX(area_name_en) AS area_name_en,
                DATE_TRUNC('quarter', contract_start_date)::DATE AS quarter_start,
                COUNT(*) AS rental_record_count,
                COUNT(DISTINCT contract_id) AS rental_contract_count,
                COUNT(*) FILTER (WHERE LOWER(contract_registration_type) = 'new')
                    AS new_contract_count,
                COUNT(*) FILTER (WHERE LOWER(contract_registration_type) = 'renew')
                    AS renewal_contract_count,
                QUANTILE_CONT(annual_rent_per_sqm, 0.25) AS annual_rent_q1_aed_per_sqm,
                QUANTILE_CONT(annual_rent_per_sqm, 0.50) AS annual_rent_median_aed_per_sqm,
                QUANTILE_CONT(annual_rent_per_sqm, 0.75) AS annual_rent_q3_aed_per_sqm,
                AVG(annual_rent_per_sqm) AS annual_rent_mean_aed_per_sqm
            FROM rentals
            GROUP BY area_id, quarter_start
            """,
            outputs["rentals"],
            overwrite=overwrite,
        )
        _atomic_copy(
            connection,
            f"""
            WITH sales AS (
                SELECT area_id, MAX(area_name_en) AS sale_area_name_en,
                    COUNT(DISTINCT area_name_en) AS sale_name_count
                FROM transactions GROUP BY area_id
            ),
            rents AS (
                SELECT area_id, MAX(area_name_en) AS rent_area_name_en,
                    COUNT(DISTINCT area_name_en) AS rent_name_count
                FROM rentals GROUP BY area_id
            )
            SELECT
                COALESCE(sales.area_id, rents.area_id) AS area_id,
                sales.sale_area_name_en,
                rents.rent_area_name_en,
                COALESCE(sales.sale_name_count, 0) AS sale_name_count,
                COALESCE(rents.rent_name_count, 0) AS rent_name_count,
                (sales.area_id IS NOT NULL AND rents.area_id IS NOT NULL
                    AND LOWER(TRIM(sales.sale_area_name_en))
                        <> LOWER(TRIM(rents.rent_area_name_en))) AS cross_source_name_mismatch
            FROM sales FULL OUTER JOIN rents USING (area_id)
            """,
            outputs["crosswalk"],
            overwrite=overwrite,
        )
        _atomic_copy(
            connection,
            f"""
            WITH existing_sales AS (
                SELECT * FROM read_parquet({_quote_literal(str(outputs["sales"].resolve()))})
                WHERE LOWER(registration_type) = LOWER({_quote_literal(EXISTING_REGISTRATION)})
            ),
            off_plan_sales AS (
                SELECT * FROM read_parquet({_quote_literal(str(outputs["sales"].resolve()))})
                WHERE LOWER(registration_type) = LOWER({_quote_literal(OFF_PLAN_REGISTRATION)})
            ),
            rents AS (
                SELECT * FROM read_parquet({_quote_literal(str(outputs["rentals"].resolve()))})
            ),
            crosswalk AS (
                SELECT * FROM read_parquet({_quote_literal(str(outputs["crosswalk"].resolve()))})
            ),
            quarters AS (
                SELECT area_id, quarter_start FROM existing_sales
                UNION
                SELECT area_id, quarter_start FROM off_plan_sales
                UNION
                SELECT area_id, quarter_start FROM rents
            )
            SELECT
                quarters.area_id AS area_id,
                COALESCE(crosswalk.sale_area_name_en, crosswalk.rent_area_name_en)
                    AS area_name_en,
                quarters.quarter_start AS quarter_start,
                existing_sales.transaction_volume,
                existing_sales.sale_record_count,
                existing_sales.sale_price_q1_aed_per_sqm,
                existing_sales.sale_price_median_aed_per_sqm,
                existing_sales.sale_price_q3_aed_per_sqm,
                existing_sales.sale_price_mean_aed_per_sqm,
                off_plan_sales.transaction_volume AS off_plan_transaction_volume,
                off_plan_sales.sale_record_count AS off_plan_sale_record_count,
                off_plan_sales.sale_price_q1_aed_per_sqm AS off_plan_sale_price_q1_aed_per_sqm,
                off_plan_sales.sale_price_median_aed_per_sqm AS off_plan_sale_price_median_aed_per_sqm,
                off_plan_sales.sale_price_q3_aed_per_sqm AS off_plan_sale_price_q3_aed_per_sqm,
                off_plan_sales.sale_price_mean_aed_per_sqm AS off_plan_sale_price_mean_aed_per_sqm,
                CASE
                    WHEN COALESCE(existing_sales.transaction_volume, 0)
                       + COALESCE(off_plan_sales.transaction_volume, 0) > 0
                    THEN 100.0 * COALESCE(off_plan_sales.transaction_volume, 0)
                        / (COALESCE(existing_sales.transaction_volume, 0)
                           + COALESCE(off_plan_sales.transaction_volume, 0))
                    ELSE NULL
                END AS off_plan_share_of_sales_percent,
                rents.rental_record_count,
                rents.rental_contract_count,
                rents.new_contract_count,
                rents.renewal_contract_count,
                rents.annual_rent_q1_aed_per_sqm,
                rents.annual_rent_median_aed_per_sqm,
                rents.annual_rent_q3_aed_per_sqm,
                rents.annual_rent_mean_aed_per_sqm,
                CASE
                    WHEN rents.rental_contract_count >= {_MIN_YIELD_RENTAL_CONTRACTS}
                     AND existing_sales.transaction_volume >= {_MIN_YIELD_SALE_TRANSACTIONS}
                     AND (
                         100.0 * rents.annual_rent_median_aed_per_sqm
                         / NULLIF(existing_sales.sale_price_median_aed_per_sqm, 0)
                     ) BETWEEN {_MIN_PUBLISHABLE_YIELD_PERCENT}
                         AND {_MAX_PUBLISHABLE_YIELD_PERCENT}
                    THEN 100.0 * rents.annual_rent_median_aed_per_sqm
                         / NULLIF(existing_sales.sale_price_median_aed_per_sqm, 0)
                    ELSE NULL
                END AS implied_gross_yield_percent,
                crosswalk.cross_source_name_mismatch
            FROM quarters
            LEFT JOIN existing_sales
                ON quarters.area_id = existing_sales.area_id
                AND quarters.quarter_start = existing_sales.quarter_start
            LEFT JOIN off_plan_sales
                ON quarters.area_id = off_plan_sales.area_id
                AND quarters.quarter_start = off_plan_sales.quarter_start
            LEFT JOIN rents
                ON quarters.area_id = rents.area_id
                AND quarters.quarter_start = rents.quarter_start
            LEFT JOIN crosswalk
                ON quarters.area_id = crosswalk.area_id
            """,
            outputs["metrics"],
            overwrite=overwrite,
        )

    for key, path in outputs.items():
        if not path.is_file():
            raise RuntimeError(f"Expected output table was not written: {path}")
    return {key: str(path.resolve()) for key, path in outputs.items()}


def build_supply_status(
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_path: Path | None = None,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Record whether separate project/building sources are available to map supply."""
    raw_dir = Path(raw_dir)
    output_path = Path(output_path or DEFAULT_OUTPUT_DIR / "supply_pipeline_status.json")
    candidates = sorted(
        path
        for path in raw_dir.glob("*.csv")
        if any(token in path.stem.casefold() for token in ("project", "building"))
        and path.name.casefold()
        not in {filename.casefold() for filename in DATASETS.values()}
    )
    status = {
        "status": "source_not_available" if not candidates else "source_found_needs_schema_review",
        "source_files": [str(path.resolve()) for path in candidates],
        "metrics_computed": False,
        "reason": (
            "No separate Projects or Buildings CSV is present; transaction project/building names "
            "are not a reliable future-supply pipeline."
            if not candidates
            else "A candidate source exists, but its schema and lifecycle fields must be reviewed "
            "before supply metrics can be defined."
        ),
    }
    _write_json(output_path, status, overwrite=overwrite)
    return status


def run_pipeline(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    *,
    as_of: date | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run cleaning, aggregation, crosswalk, and supply-source status publication."""
    output_dir = Path(output_dir)
    raw_dir = Path(raw_dir)
    as_of = as_of or date.today()
    transactions_path = output_dir / "cleaned_transactions.parquet"
    rentals_path = output_dir / "cleaned_rentals.parquet"
    expected_outputs = [
        transactions_path,
        rentals_path,
        output_dir / "area_quarter_sales.parquet",
        output_dir / "area_quarter_rentals.parquet",
        output_dir / "area_crosswalk.parquet",
        output_dir / "area_quarter_metrics.parquet",
        output_dir / "supply_pipeline_status.json",
        output_dir / "quality_report.json",
    ]
    for path in expected_outputs:
        _validate_output_path(path)
        if path.exists() and not overwrite:
            raise FileExistsError(
                f"Output already exists: {path}. Pass overwrite=True to replace it."
            )

    transaction_result = clean_transactions(
        raw_dir / DATASETS["transactions"],
        transactions_path,
        as_of=as_of,
        overwrite=overwrite,
    )
    rental_result = clean_rentals(
        raw_dir / DATASETS["rental_contracts"],
        rentals_path,
        as_of=as_of,
        overwrite=overwrite,
    )
    table_paths = build_area_quarter_tables(
        transactions_path,
        rentals_path,
        output_dir=output_dir,
        overwrite=overwrite,
    )
    supply_status = build_supply_status(
        raw_dir,
        output_dir / "supply_pipeline_status.json",
        overwrite=overwrite,
    )
    relative_table_paths = {
        key: Path(path).relative_to(output_dir.resolve()).as_posix()
        for key, path in table_paths.items()
    }
    quality_report = {
        "as_of": as_of.isoformat(),
        "period_start": START_DATE.isoformat(),
        "aggregation_grain": "calendar quarter",
        "sale_price_definition": "actual_worth / procedure_area",
        "off_plan_sale_metrics": (
            "Off-plan sales are retained separately by area-quarter: "
            "transaction_volume, record count, median/quantile/mean AED per sqm, "
            "and share of distinct sale transactions."
        ),
        "annual_rent_definition": "annual_amount / actual_area",
        "gross_yield_definition": (
            "100 * area-quarter median annual rent per sqm / "
            "area-quarter median existing-property sale price per sqm"
        ),
        "yield_publication_rule": (
            "Published only when the area-quarter has at least 15 distinct rental "
            "contracts, at least 15 distinct ready-home sales, and an implied gross "
            "yield from 2.0% through 15.0%, inclusive; otherwise NULL."
        ),
        "yield_caveat": (
            "Area-level implied gross yield; sale and rent observations are not property-matched. "
            "Excludes operating costs, vacancy, financing, and transaction costs. "
            "Values outside the publication corridor are suppressed as likely population mismatches."
        ),
        "outlier_policy": (
            "No statistical trimming or winsorization. Non-positive values are excluded; "
            "valid extremes remain in the quartiles, medians, and means."
        ),
        "area_join_key": "area_id only; no fuzzy name matching",
        "area_unit": AREA_UNIT,
        "sale_rows_retained": transaction_result["row_count"],
        "rental_rows_retained": rental_result["row_count"],
        "sale_filters": transaction_result["filters"],
        "rental_filters": rental_result["filters"],
        "model_input_table": relative_table_paths["metrics"],
        "table_paths_relative_to": "quality_report.json directory",
        "model_rule": (
            "The model consumes these precomputed metric columns as supplied and must not "
            "recalculate or modify them."
        ),
        "supply_pipeline": supply_status["status"],
        "tables": relative_table_paths,
    }
    _write_json(output_dir / "quality_report.json", quality_report, overwrite=overwrite)
    return {
        "transactions": transaction_result,
        "rentals": rental_result,
        "tables": table_paths,
        "supply_status": supply_status,
        "quality_report": str((output_dir / "quality_report.json").resolve()),
    }


__all__ = [
    "AREA_UNIT",
    "EXISTING_REGISTRATION",
    "OFF_PLAN_REGISTRATION",
    "INCLUDED_RENTAL_PROPERTY_TYPES",
    "START_DATE",
    "build_area_quarter_tables",
    "build_supply_status",
    "clean_rentals",
    "clean_transactions",
    "run_pipeline",
]
