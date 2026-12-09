"""Bounded read-only tools for Nemotron market analysis."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

from .pdf_rag import (
    DEFAULT_INDEX_DIR,
    DEFAULT_MODEL,
    build_area_name_mapping,
    search_area_with_fallback,
)


METRIC_COLUMNS = (
    "area_id",
    "area_name_en",
    "quarter_start",
    "transaction_volume",
    "sale_record_count",
    "sale_price_q1_aed_per_sqm",
    "sale_price_median_aed_per_sqm",
    "sale_price_q3_aed_per_sqm",
    "sale_price_mean_aed_per_sqm",
    "off_plan_transaction_volume",
    "off_plan_sale_record_count",
    "off_plan_sale_price_q1_aed_per_sqm",
    "off_plan_sale_price_median_aed_per_sqm",
    "off_plan_sale_price_q3_aed_per_sqm",
    "off_plan_sale_price_mean_aed_per_sqm",
    "off_plan_share_of_sales_percent",
    "rental_record_count",
    "rental_contract_count",
    "new_contract_count",
    "renewal_contract_count",
    "annual_rent_q1_aed_per_sqm",
    "annual_rent_median_aed_per_sqm",
    "annual_rent_q3_aed_per_sqm",
    "annual_rent_mean_aed_per_sqm",
    "implied_gross_yield_percent",
    "cross_source_name_mismatch",
)

_DISCOVERY_METRIC_COLUMNS = (
    "transaction_volume",
    "sale_price_median_aed_per_sqm",
    "rental_contract_count",
    "annual_rent_median_aed_per_sqm",
    "implied_gross_yield_percent",
    "off_plan_transaction_volume",
    "off_plan_sale_price_median_aed_per_sqm",
    "off_plan_share_of_sales_percent",
)
ANNUAL_DISCOVERY_METRIC_COLUMNS = (
    "sale_price_median_aed_per_sqm_2026",
    "sale_record_count_2026",
    "latest_2026_transaction_date",
)
_MAX_AREAS = 250
_MAX_QUARTERS = 12
MAX_REPORT_RESULTS = 3
MAX_SHORTLIST_AREAS = 10
REPORT_SEARCH_QUERY = (
    "Residential market evidence ; mid-market project; sales "
    "activity, off-plan sales, project launches and price levels or trends; "
    "rental demand, rents and yields; residential supply, completions and "
    "future 2027 delivery; transport, connectivity and amenities; and"
    "area-specific risks."
)

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "list_all_areas_latest_metrics",
            "description": (
                "Return a compact latest-quarter snapshot for every area ID, plus each "
                "area's median residential sale price across all available 2026 "
                "transactions. Use the history tool for quarterly history."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_area_quarter_metrics",
            "description": (
                f"Return up to {_MAX_QUARTERS} latest existing area-quarter rows for "
                f"1-{MAX_SHORTLIST_AREAS} area IDs. "
                "All metric values are read unchanged from the canonical Parquet table."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "area_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": MAX_SHORTLIST_AREAS,
                    },
                    "quarters_per_area": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": _MAX_QUARTERS,
                    },
                },
                "required": ["area_ids", "quarters_per_area"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_reports",
            "description": (
                f"Search the local PDF index for evidence about exactly "
                f"{MAX_SHORTLIST_AREAS} exact area names in one call. "
                f"Use the fixed balanced query: {REPORT_SEARCH_QUERY} "
                "For each area, first search its general name plus subdistrict; "
                "if that returns no passages, search the general name only. "
                f"up to {MAX_REPORT_RESULTS} per area, with evidence IDs, PDF filenames, "
                "pages, matched phrase, scope, and text. A general-name fallback may "
                "be broader than the selected subdistrict. "
                "If neither search finds passages, that area's result is empty. Do not cite "
                "general-market passages as area-specific evidence."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "area_names": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 150,
                        },
                        "minItems": MAX_SHORTLIST_AREAS,
                        "maxItems": MAX_SHORTLIST_AREAS,
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_REPORT_RESULTS,
                    },
                },
                "required": ["area_names", "top_k"],
                "additionalProperties": False,
            },
        },
    },
]


class MarketDataTools:
    """Expose only fixed, parameterized reads over metrics and the PDF index."""

    def __init__(
        self,
        metrics_path: Path,
        *,
        transactions_path: Path | None = None,
        index_dir: Path = DEFAULT_INDEX_DIR,
        embedding_model: str = DEFAULT_MODEL,
    ) -> None:
        self.metrics_path = Path(metrics_path)
        self.transactions_path = Path(
            transactions_path
            if transactions_path is not None
            else self.metrics_path.with_name("cleaned_transactions.parquet")
        )
        self.index_dir = Path(index_dir)
        self.embedding_model = embedding_model

    def execute(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        if name == "list_all_areas_latest_metrics":
            return self._list_all_areas_latest_metrics()
        if name == "get_area_quarter_metrics":
            return self._get_area_quarter_metrics(arguments)
        if name == "search_reports":
            return self._search_reports(arguments)
        raise ValueError(f"Unknown Nemotron tool: {name!r}.")

    def _require_metrics(self) -> None:
        if not self.metrics_path.is_file():
            raise FileNotFoundError(f"Metrics Parquet not found: {self.metrics_path}")

    def _require_transactions(self) -> None:
        if not self.transactions_path.is_file():
            raise FileNotFoundError(
                f"Cleaned transactions Parquet not found: {self.transactions_path}"
            )

    def _list_all_areas_latest_metrics(self) -> dict[str, Any]:
        import duckdb

        self._require_metrics()
        self._require_transactions()
        metric_values = ", ".join(_DISCOVERY_METRIC_COLUMNS)
        discovery_values = ", ".join(
            f"ranked.{column}" for column in _DISCOVERY_METRIC_COLUMNS
        )
        annual_values = ", ".join(
            f"annual_2026.{column}" for column in ANNUAL_DISCOVERY_METRIC_COLUMNS
        )
        query = f"""
            WITH ranked AS (
                SELECT
                    area_id,
                    area_name_en,
                    quarter_start,
                    MIN(quarter_start) OVER (PARTITION BY area_id) AS first_quarter,
                    COUNT(*) OVER (PARTITION BY area_id) AS available_quarters,
                    {metric_values},
                    ROW_NUMBER() OVER (
                        PARTITION BY area_id ORDER BY quarter_start DESC
                    ) AS latest_row
                FROM read_parquet(?)
            ),
            annual_2026 AS (
                SELECT
                    area_id,
                    QUANTILE_CONT(sale_price_per_sqm, 0.50)
                        AS sale_price_median_aed_per_sqm_2026,
                    COUNT(*) AS sale_record_count_2026,
                    MAX(instance_date) AS latest_2026_transaction_date
                FROM read_parquet(?)
                WHERE instance_date >= DATE '2026-01-01'
                  AND instance_date < DATE '2027-01-01'
                GROUP BY area_id
            )
            SELECT
                ranked.area_id,
                ranked.area_name_en,
                ranked.first_quarter,
                ranked.quarter_start AS latest_quarter,
                ranked.available_quarters,
                {discovery_values},
                {annual_values}
            FROM ranked
            LEFT JOIN annual_2026 USING (area_id)
            WHERE latest_row = 1
            ORDER BY ranked.area_id
        """
        with duckdb.connect() as connection:
            rows = connection.execute(
                query,
                [str(self.metrics_path), str(self.transactions_path)],
            ).fetchall()
        if len(rows) > _MAX_AREAS:
            raise ValueError(
                f"Area catalog has {len(rows)} rows; maximum supported is {_MAX_AREAS}."
            )
        columns = (
            "area_id",
            "area_name_en",
            "first_quarter",
            "latest_quarter",
            "available_quarters",
            *_DISCOVERY_METRIC_COLUMNS,
            *ANNUAL_DISCOVERY_METRIC_COLUMNS,
        )
        return {
            "area_count": len(rows),
            "areas": [dict(zip(columns, row)) for row in rows],
            "note": (
                "All area IDs are included. Each row is a compact snapshot of "
                "precomputed metrics from that area's latest quarter, plus its exact "
                "median residential sale price across all available 2026 transactions. "
                "The 2026 data is year-to-date and may not cover the full calendar year; "
                "the latest quarter may be partial. Request detailed history before "
                "comparing trends."
            ),
        }

    def _get_area_quarter_metrics(
        self,
        arguments: Mapping[str, Any],
    ) -> dict[str, Any]:
        import duckdb

        raw_area_ids = arguments.get("area_ids")
        quarters_per_area = arguments.get("quarters_per_area")
        if not isinstance(raw_area_ids, list) or not raw_area_ids:
            raise ValueError("area_ids must be a non-empty list.")
        if len(raw_area_ids) > MAX_SHORTLIST_AREAS:
            raise ValueError(
                f"Request no more than {MAX_SHORTLIST_AREAS} area IDs at a time."
            )
        if not all(isinstance(area_id, str) and area_id.strip() for area_id in raw_area_ids):
            raise ValueError("Every area ID must be a non-empty string.")
        if (
            not isinstance(quarters_per_area, int)
            or isinstance(quarters_per_area, bool)
            or not 1 <= quarters_per_area <= _MAX_QUARTERS
        ):
            raise ValueError(f"quarters_per_area must be between 1 and {_MAX_QUARTERS}.")

        self._require_metrics()
        columns = ", ".join(METRIC_COLUMNS)
        placeholders = ", ".join("?" for _ in raw_area_ids)
        query = f"""
            SELECT {columns}
            FROM (
                SELECT
                    {columns},
                    ROW_NUMBER() OVER (
                        PARTITION BY area_id ORDER BY quarter_start DESC
                    ) AS quarter_rank
                FROM read_parquet(?)
                WHERE area_id IN ({placeholders})
            )
            WHERE quarter_rank <= ?
            ORDER BY area_id, quarter_start
        """
        parameters = [str(self.metrics_path), *raw_area_ids, quarters_per_area]
        with duckdb.connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return {
            "row_count": len(rows),
            "area_ids": raw_area_ids,
            "quarters_per_area": quarters_per_area,
            "metrics": [dict(zip(METRIC_COLUMNS, row)) for row in rows],
        }

    def _search_reports(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        area_names = arguments.get("area_names")
        top_k = arguments.get("top_k")
        if not isinstance(area_names, list) or len(area_names) != MAX_SHORTLIST_AREAS:
            raise ValueError(f"area_names must contain exactly {MAX_SHORTLIST_AREAS} names.")
        if not all(
            isinstance(area_name, str)
            and 1 <= len(area_name.strip()) <= 150
            for area_name in area_names
        ):
            raise ValueError("Every area name must contain between 1 and 150 characters.")
        if len(set(area_names)) != MAX_SHORTLIST_AREAS:
            raise ValueError(
                f"area_names must contain {MAX_SHORTLIST_AREAS} unique names."
            )
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= MAX_REPORT_RESULTS:
            raise ValueError(f"top_k must be between 1 and {MAX_REPORT_RESULTS}.")

        area_results = []
        area_mapping = build_area_name_mapping(area_names)
        for raw_area_name in area_names:
            area_name = " ".join(raw_area_name.split())
            results = search_area_with_fallback(
                area_name,
                area_mapping,
                REPORT_SEARCH_QUERY,
                index_dir=self.index_dir,
                model_name=self.embedding_model,
                top_k=top_k,
            )
            passages = [
                {
                    "evidence_id": hashlib.sha256(
                        f"{area_name}\0{result['match_scope']}\0{result['matched_phrase']}\0"
                        f"{result['source']}\0{result['page']}\0{result['text']}".encode("utf-8")
                    ).hexdigest()[:16],
                    "source": result["source"],
                    "page": result["page"],
                    "matched_phrase": result["matched_phrase"],
                    "match_scope": result["match_scope"],
                    "text": result["text"],
                }
                for result in results
            ]
            area_results.append({
                "area_name": area_name,
                "passage_count": len(passages),
                "passages": passages,
            })

        return {
            "query": REPORT_SEARCH_QUERY,
            "areas": area_results,
        }


__all__ = [
    "MAX_SHORTLIST_AREAS",
    "MAX_REPORT_RESULTS",
    "METRIC_COLUMNS",
    "ANNUAL_DISCOVERY_METRIC_COLUMNS",
    "REPORT_SEARCH_QUERY",
    "TOOL_DEFINITIONS",
    "MarketDataTools",
]
