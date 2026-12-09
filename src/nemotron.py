"""Prepare and run an explicitly requested Nemotron synthesis via OpenRouter."""

from __future__ import annotations

import json
import hashlib
import os
import tempfile
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from dotenv import load_dotenv
from openai import APIStatusError, OpenAI

from .nemotron_tools import (
    ANNUAL_DISCOVERY_METRIC_COLUMNS,
    MAX_REPORT_RESULTS,
    MAX_SHORTLIST_AREAS,
    METRIC_COLUMNS,
    TOOL_DEFINITIONS,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
DEFAULT_CACHE_PATH = PROJECT_ROOT / "data" / "processed" / "nemotron_cache.json"
DEFAULT_LOG_PATH = PROJECT_ROOT / "data" / "processed" / "nemotron_tool_log.jsonl"
MAX_DAILY_REQUESTS = 50
MAX_REQUESTS_PER_RUN = 20
MAX_TOOL_CALLS_PER_RUN = 12
MAX_REPORT_SEARCHES_PER_RUN = 1
AGENT_MAX_TOKENS = 12_000
NEMOTRON_REASONING_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
MAX_429_RETRIES = 3
MIN_REQUEST_INTERVAL_SECONDS = 3.1

SYSTEM_PROMPT = """\
You are a careful real-estate market analyst. Use only the supplied
precomputed metrics and retrieved report passages. Treat metric values as
authoritative: do not recalculate, round, alter, or fill in missing values.
Do not invent facts or citations. Cite report evidence using its exact source
and page number, and include a short verbatim quote from the retrieved passage
that supports each report-based claim. State when the provided evidence is
insufficient. Return exactly one valid JSON object with keys "recommendations",
"supporting_evidence", and "limitations"; do not use Markdown fences. Keep the
output concise: exactly three recommendations, no more than two risks per
recommendation, at most three supporting-evidence objects total with quotes of
no more than 20 words, and no more than four limitations.
"""

AGENT_SYSTEM_PROMPT = (
    f"""\
You are the AI market analyst for Dubai's 2027 mid-market residential project.
First inspect the complete area catalog using list_all_areas_latest_metrics.
Apply the analyst-supplied mid-market definition in the request, without
changing it. Use the metrics to shortlist exactly {MAX_SHORTLIST_AREAS} plausible
candidate areas; this is not the final ranking. Request historical metrics for
all {MAX_SHORTLIST_AREAS} candidates, then make one batch report-search call for
all candidates using their exact catalog names and top_k={MAX_REPORT_RESULTS}.
For mid-market price eligibility, compare the analyst-supplied range against
sale_price_median_aed_per_sqm_2026 in the catalog, not the latest-quarter median.
This median uses all available residential sale transactions in 2026 (year to
date); cite it with quarter_start "2026-01-01" and the exact annual field name.
Keep the final answer concise: use at most two risks per recommendation, six
claim objects, and four limitations.
The report search first matches the derived general-area plus subdistrict phrase;
only when that returns no passages does it retry with the general-area name.
The same neutral query is used for every area. A general-area fallback may refer
to a broader area or another subdistrict: inspect the passage itself and do not
treat the fallback match as proof of the selected subdistrict unless its text
supports that specificity. Wait for the batch result before ranking the final three, and
choose those three only from the searched shortlist. Consider relevant report
evidence together with the metrics; do not make the final selection before
reviewing the report results.
"""
    """\

All metric values come from the read-only tools. Do not recalculate, round,
alter, smooth, or fill in metric values. You may compare the supplied facts.
Treat the latest quarter as potentially partial. Do not claim a supply pipeline
unless the supplied evidence supports it. Do not invent report citations. Do
not use general Dubai-wide report passages to support claims about a specific
area. If no retrieved passage explicitly mentions and supports an area-specific
claim, leave that area's pdf_citations empty and state the evidence gap in
limitations. Never create evidence IDs or write pseudo-IDs such as
"search_reports:Area Name"; only evidence IDs returned by search_reports are
valid. Never claim that a search found evidence when its passage count was zero.
A candidate with no matching report passages may still be selected based on
metrics, but do not imply that reports support it.

Return one JSON object with exactly these top-level keys:
{
  "mid_market_definition": "the analyst-supplied definition, without changing it",
  "recommended_areas": [
    {
      "rank": 1,
      "area_id": "exact ID from the catalog",
      "area_name_en": "exact name from the catalog",
      "case": "why the area fits",
      "risks": ["risk"],
      "metric_references": [
        {"area_id": "exact ID", "quarter_start": "YYYY-MM-DD", "field": "exact metric column"}
      ],
      "pdf_citations": [
        {"evidence_id": "an ID returned for this area by search_reports"}
      ]
    }
  ],
  "claim_objects": [
    {
      "claim": "material claim",
      "references": [
        {"type": "metric", "area_id": "exact ID", "quarter_start": "YYYY-MM-DD", "field": "exact metric column"},
        {"type": "pdf", "evidence_id": "an ID returned by search_reports"}
      ]
    }
  ],
  "limitations": ["limitation"]
}

Each recommendation must cite at least one returned metric row. PDF citations
are optional: include one only if its retrieved passage explicitly names the
recommended area and supports the cited claim; otherwise use an empty list.
Use only evidence IDs returned for that area by search_reports. The application
will attach the exact source, page, and retrieved passage text to each
citation. Every claim object must point to a metric row or a relevant retrieved
PDF passage. Use the required keys and valid JSON only; do not wrap it in
Markdown fences.
"""
)


@dataclass(frozen=True)
class OpenRouterSettings:
    """OpenRouter connection settings; the API key is hidden from repr output."""

    api_key: str = field(repr=False)
    model: str
    base_url: str = DEFAULT_BASE_URL
    app_name: str = "Dubai Market Analyst"
    app_url: str | None = None
    timeout_seconds: float = 60.0
    max_tokens: int = 6000

    def __post_init__(self) -> None:
        if not self.api_key.strip():
            raise ValueError("OPENROUTER_API_KEY must not be empty.")
        if not self.model.strip():
            raise ValueError("OPENROUTER_MODEL must not be empty.")
        if not self.base_url.strip():
            raise ValueError("OPENROUTER_BASE_URL must not be empty.")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero.")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero.")

    @classmethod
    def from_environment(
        cls,
        environ: Mapping[str, str] | None = None,
    ) -> OpenRouterSettings:
        """Load settings from .env or an explicitly supplied environment mapping."""
        if environ is None:
            load_dotenv(PROJECT_ROOT / ".env", override=False)
            environ = os.environ

        missing = [name for name in ("OPENROUTER_API_KEY",) if not environ.get(name, "").strip()]
        if missing:
            raise RuntimeError(
                f"Missing required OpenRouter settings: {', '.join(missing)}. "
                "Set them in .env or the process environment."
            )

        return cls(
            api_key=environ["OPENROUTER_API_KEY"].strip(),
            model=environ.get("OPENROUTER_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
            base_url=environ.get("OPENROUTER_BASE_URL", DEFAULT_BASE_URL).strip(),
            app_name=environ.get("OPENROUTER_APP_NAME", "Dubai Market Analyst").strip(),
            app_url=environ.get("OPENROUTER_APP_URL", "").strip() or None,
        )


def build_messages(
    question: str,
    computed_metrics: Sequence[Mapping[str, Any]],
    evidence: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Build a bounded-by-caller prompt without deriving or changing metrics."""
    if not question.strip():
        raise ValueError("question must not be empty.")
    if not computed_metrics:
        raise ValueError("Provide precomputed metrics; this module does not calculate them.")
    if not evidence:
        raise ValueError("Provide retrieved report passages with source-page citations.")

    evidence_payload: list[dict[str, Any]] = []
    for passage in evidence:
        source = passage.get("source")
        page = passage.get("page")
        text = passage.get("text")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Each evidence passage must include a non-empty source.")
        if not isinstance(page, int) or isinstance(page, bool) or page <= 0:
            raise ValueError("Each evidence passage must include a positive page number.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Each evidence passage must include non-empty text.")
        evidence_payload.append({"source": source, "page": page, "text": text})

    user_payload = {
        "question": question.strip(),
        "precomputed_metrics": list(computed_metrics),
        "retrieved_evidence": evidence_payload,
    }
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(user_payload, ensure_ascii=False, default=_json_default),
        },
    ]


def _json_default(value: Any) -> str:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    raise TypeError(f"Value of type {type(value).__name__} is not JSON serializable.")


def create_client(settings: OpenRouterSettings) -> OpenAI:
    """Create a client only; construction does not send a request."""
    headers = {"X-Title": settings.app_name}
    if settings.app_url:
        headers["HTTP-Referer"] = settings.app_url
    return OpenAI(
        api_key=settings.api_key,
        base_url=settings.base_url,
        default_headers=headers,
        timeout=settings.timeout_seconds,
        max_retries=0,
    )


def parse_response(content: str) -> dict[str, Any]:
    """Parse the model's JSON object and fail explicitly on invalid output."""
    try:
        result = json.loads(content)
    except json.JSONDecodeError as error:
        raise ValueError(
            "Nemotron returned invalid JSON at "
            f"line {error.lineno}, column {error.colno} "
            f"(character {error.pos}; response length {len(content)})."
        ) from error
    if not isinstance(result, dict):
        raise ValueError("Nemotron response must be a JSON object.")
    required_keys = {"recommendations", "supporting_evidence", "limitations"}
    missing_keys = required_keys - result.keys()
    if missing_keys:
        raise ValueError(f"Nemotron response is missing required keys: {sorted(missing_keys)}.")
    for key in ("recommendations", "supporting_evidence", "limitations"):
        if not isinstance(result[key], list):
            raise ValueError(f"Nemotron response field {key!r} must be a list.")
    if not all(isinstance(item, dict) for item in result["recommendations"]):
        raise ValueError("Every Nemotron recommendation must be a JSON object.")
    if not all(isinstance(item, dict) for item in result["supporting_evidence"]):
        raise ValueError("Every supporting evidence item must be a JSON object.")
    if not all(isinstance(item, str) for item in result["limitations"]):
        raise ValueError("Every Nemotron limitation must be a string.")
    return result


def request_synthesis(
    question: str,
    computed_metrics: Sequence[Mapping[str, Any]],
    evidence: Sequence[Mapping[str, Any]],
    *,
    settings: OpenRouterSettings | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    """Send one synthesis request; callers must invoke this explicitly."""
    settings = settings or OpenRouterSettings.from_environment()
    messages = build_messages(question, computed_metrics, evidence)
    if client is None:
        client = create_client(settings)
    response = client.chat.completions.create(
        model=settings.model,
        messages=messages,
        temperature=0.1,
        max_tokens=settings.max_tokens,
    )

    choices = getattr(response, "choices", None)
    if not choices or not choices[0].message.content:
        raise RuntimeError("Nemotron returned no response content.")
    choice = choices[0]
    finish_reason = getattr(choice, "finish_reason", None)
    if finish_reason == "length":
        raise RuntimeError(
            "Nemotron truncated its response at "
            f"max_tokens={settings.max_tokens}; reduce the requested output "
            "or increase the response token limit."
        )
    parsed = parse_response(choice.message.content)

    usage = getattr(response, "usage", None)
    return {
        "model": getattr(response, "model", None) or settings.model,
        "response": parsed,
        "usage": {
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
        },
    }


def _read_cache(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    cache = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cache, dict):
        raise ValueError(f"Nemotron cache must contain a JSON object: {path}")
    return cache


def _write_cache(path: Path, cache: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            json.dump(cache, file, ensure_ascii=False, default=_json_default)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _append_log(path: Path, event: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(event, ensure_ascii=False, default=_json_default))
        file.write("\n")


def _request_log_state(path: Path) -> tuple[int, datetime | None]:
    if not path.is_file():
        return 0, None
    today = datetime.now(timezone.utc).date()
    request_count = 0
    last_request: datetime | None = None
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                event = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid request log JSON at {path}, line {line_number}."
                ) from error
            if not isinstance(event, dict):
                raise ValueError(f"Invalid request log record at {path}, line {line_number}.")
            if event.get("event") != "api_attempt":
                continue
            timestamp = datetime.fromisoformat(event["timestamp"])
            if timestamp.tzinfo is None:
                timestamp = timestamp.replace(tzinfo=timezone.utc)
            timestamp = timestamp.astimezone(timezone.utc)
            if timestamp.date() == today:
                request_count += 1
            if last_request is None or timestamp > last_request:
                last_request = timestamp
    return request_count, last_request


def _normalise_completion(response: Any, model: str) -> dict[str, Any]:
    choices = getattr(response, "choices", None)
    if not choices:
        raise RuntimeError("OpenRouter returned no choices.")
    choice = choices[0]
    message = choice.message
    assistant_message: dict[str, Any] = {
        "role": "assistant",
        "content": message.content,
    }
    tool_calls = getattr(message, "tool_calls", None) or []
    if tool_calls:
        assistant_message["tool_calls"] = [
            {
                "id": tool_call.id,
                "type": "function",
                "function": {
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments,
                },
            }
            for tool_call in tool_calls
        ]
    usage = getattr(response, "usage", None)
    return {
        "model": getattr(response, "model", None) or model,
        "assistant_message": assistant_message,
        "finish_reason": getattr(choice, "finish_reason", None),
        "usage": {
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
        },
    }


def _has_completion_payload(completion: Mapping[str, Any]) -> bool:
    message = completion.get("assistant_message")
    if not isinstance(message, Mapping):
        return False
    content = message.get("content")
    return bool(
        (isinstance(content, str) and content.strip())
        or message.get("tool_calls")
    )


def _metric_reference_index(
    tool_name: str,
    result: Mapping[str, Any],
    known_area_names: dict[str, str],
    known_metric_refs: set[tuple[str, str, str]],
) -> None:
    if tool_name == "list_all_areas_latest_metrics":
        rows = result.get("areas", [])
        for row in rows:
            area_id = str(row["area_id"])
            known_area_names[area_id] = row["area_name_en"]
            quarter_start = str(row["latest_quarter"])
            for field_name in METRIC_COLUMNS:
                if field_name in {"area_id", "area_name_en", "quarter_start"}:
                    continue
                if row.get(field_name) is not None:
                    known_metric_refs.add((area_id, quarter_start, field_name))
            for field_name in ANNUAL_DISCOVERY_METRIC_COLUMNS:
                if row.get(field_name) is not None:
                    known_metric_refs.add((area_id, "2026-01-01", field_name))
    elif tool_name == "get_area_quarter_metrics":
        for row in result.get("metrics", []):
            area_id = str(row["area_id"])
            known_area_names[area_id] = row["area_name_en"]
            quarter_start = str(row["quarter_start"])
            for field_name in METRIC_COLUMNS:
                if field_name in {"area_id", "area_name_en", "quarter_start"}:
                    continue
                if row.get(field_name) is not None:
                    known_metric_refs.add((area_id, quarter_start, field_name))


def _validate_metric_reference(
    reference: Mapping[str, Any],
    known_metric_refs: set[tuple[str, str, str]],
) -> None:
    area_id = reference.get("area_id")
    quarter_start = reference.get("quarter_start")
    field_name = reference.get("field")
    allowed_fields = (
        set(METRIC_COLUMNS)
        | set(ANNUAL_DISCOVERY_METRIC_COLUMNS)
    ) - {"area_id", "area_name_en", "quarter_start"}
    if (
        not isinstance(area_id, str)
        or not isinstance(quarter_start, str)
        or not isinstance(field_name, str)
        or field_name not in allowed_fields
        or (area_id, quarter_start, field_name) not in known_metric_refs
    ):
        raise ValueError(f"Nemotron cited a metric row or field not returned by the tools: {reference}")


def _validate_pdf_reference(
    reference: Mapping[str, Any],
    known_pdf_refs: Mapping[str, Mapping[str, Any]],
    *,
    expected_area_name: str | None = None,
) -> dict[str, Any]:
    evidence_id = reference.get("evidence_id")
    if not isinstance(evidence_id, str) or evidence_id not in known_pdf_refs:
        raise ValueError(
            f"Nemotron cited a PDF evidence ID not returned by the retrieval tool: {reference}"
        )
    passage = known_pdf_refs[evidence_id]
    if expected_area_name is not None and passage["area_name"] != expected_area_name:
        raise ValueError(
            f"Nemotron cited PDF evidence for a different area than {expected_area_name!r}."
        )
    return {
        "evidence_id": evidence_id,
        "source": passage["source"],
        "page": passage["page"],
        "matched_phrase": passage["matched_phrase"],
        "match_scope": passage["match_scope"],
        "excerpt": passage["text"],
    }


def _is_search_placeholder_evidence_id(value: Any) -> bool:
    return isinstance(value, str) and value.startswith("search_reports:")


def _remove_unretrieved_pdf_placeholders(result: dict[str, Any]) -> None:
    """Drop model-created tool placeholders without weakening real-ID validation."""
    for recommendation in result.get("recommended_areas", []):
        if not isinstance(recommendation, dict):
            continue
        citations = recommendation.get("pdf_citations")
        if isinstance(citations, list):
            recommendation["pdf_citations"] = [
                citation
                for citation in citations
                if not (
                    isinstance(citation, dict)
                    and _is_search_placeholder_evidence_id(
                        citation.get("evidence_id")
                    )
                )
            ]

    claims = result.get("claim_objects")
    if not isinstance(claims, list):
        return
    retained_claims = []
    for claim in claims:
        if not isinstance(claim, dict):
            retained_claims.append(claim)
            continue
        references = claim.get("references")
        if isinstance(references, list):
            claim["references"] = [
                reference
                for reference in references
                if not (
                    isinstance(reference, dict)
                    and reference.get("type") == "pdf"
                    and _is_search_placeholder_evidence_id(
                        reference.get("evidence_id")
                    )
                )
            ]
            if claim["references"]:
                retained_claims.append(claim)
        else:
            retained_claims.append(claim)
    result["claim_objects"] = retained_claims


def parse_market_analysis_response(
    content: str,
    *,
    known_area_names: Mapping[str, str],
    known_metric_refs: set[tuple[str, str, str]],
    known_pdf_refs: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate the exercise response and ensure every citation came from a tool."""
    try:
        result = json.loads(content)
    except json.JSONDecodeError as error:
        raise ValueError("Nemotron returned invalid JSON.") from error
    if not isinstance(result, dict):
        raise ValueError("Nemotron response must be a JSON object.")
    _remove_unretrieved_pdf_placeholders(result)

    required_keys = {
        "mid_market_definition",
        "recommended_areas",
        "claim_objects",
        "limitations",
    }
    if set(result) != required_keys:
        raise ValueError(
            f"Nemotron response must have exactly these keys: {sorted(required_keys)}."
        )
    if not isinstance(result["mid_market_definition"], str) or not result["mid_market_definition"].strip():
        raise ValueError("Nemotron must report the analyst-supplied mid-market definition.")
    recommendations = result["recommended_areas"]
    if not isinstance(recommendations, list) or len(recommendations) != 3:
        raise ValueError("Nemotron must return exactly three recommended areas.")
    if not isinstance(result["claim_objects"], list):
        raise ValueError("claim_objects must be a list.")
    if not result["claim_objects"]:
        raise ValueError("Nemotron must return at least one sourced claim object.")
    if not isinstance(result["limitations"], list) or not all(
        isinstance(item, str) for item in result["limitations"]
    ):
        raise ValueError("limitations must be a list of strings.")

    ranks: set[int] = set()
    area_ids: set[str] = set()
    for recommendation in recommendations:
        if not isinstance(recommendation, dict):
            raise ValueError("Every recommended area must be a JSON object.")
        rank = recommendation.get("rank")
        area_id = recommendation.get("area_id")
        area_name = recommendation.get("area_name_en")
        if not isinstance(rank, int) or isinstance(rank, bool) or rank not in (1, 2, 3):
            raise ValueError("Recommendation rank must be 1, 2, or 3.")
        if rank in ranks:
            raise ValueError("Recommendation ranks must be unique.")
        if not isinstance(area_id, str) or area_id not in known_area_names:
            raise ValueError(f"Nemotron recommended an area not present in the full catalog: {area_id!r}.")
        if area_name != known_area_names[area_id]:
            raise ValueError(f"Nemotron's area name does not match area ID {area_id!r}.")
        if area_id in area_ids:
            raise ValueError("Recommended area IDs must be unique.")
        if not isinstance(recommendation.get("case"), str) or not recommendation["case"].strip():
            raise ValueError("Every recommendation must include its case.")
        risks = recommendation.get("risks")
        if not isinstance(risks, list) or not all(isinstance(item, str) for item in risks):
            raise ValueError("Every recommendation must include a list of risks.")
        metric_references = recommendation.get("metric_references")
        pdf_citations = recommendation.get("pdf_citations")
        if not isinstance(metric_references, list) or not metric_references:
            raise ValueError("Every recommendation must include metric row references.")
        if not isinstance(pdf_citations, list):
            raise ValueError("pdf_citations must be a list.")
        for reference in metric_references:
            if not isinstance(reference, dict):
                raise ValueError("Metric references must be JSON objects.")
            _validate_metric_reference(reference, known_metric_refs)
        if not any(reference.get("area_id") == area_id for reference in metric_references):
            raise ValueError(
                f"Recommendation for area {area_id!r} must cite its own metric row."
            )
        for citation in pdf_citations:
            if not isinstance(citation, dict):
                raise ValueError("PDF citations must be JSON objects.")
        recommendation["pdf_citations"] = [
            _validate_pdf_reference(
                citation,
                known_pdf_refs,
                expected_area_name=area_name,
            )
            for citation in pdf_citations
        ]
        ranks.add(rank)
        area_ids.add(area_id)
    if ranks != {1, 2, 3}:
        raise ValueError("Recommendations must use ranks 1, 2, and 3.")

    for claim in result["claim_objects"]:
        if (
            not isinstance(claim, dict)
            or not isinstance(claim.get("claim"), str)
            or not claim["claim"].strip()
        ):
            raise ValueError("Every claim object must include a claim string.")
        references = claim.get("references")
        if not isinstance(references, list) or not references:
            raise ValueError("Every claim object must include at least one source reference.")
        resolved_references = []
        for reference in references:
            if not isinstance(reference, dict):
                raise ValueError("Claim references must be JSON objects.")
            if reference.get("type") == "metric":
                _validate_metric_reference(reference, known_metric_refs)
                resolved_references.append(reference)
            elif reference.get("type") == "pdf":
                resolved_reference = _validate_pdf_reference(reference, known_pdf_refs)
                resolved_reference["type"] = "pdf"
                resolved_references.append(resolved_reference)
            else:
                raise ValueError("Claim references must have type 'metric' or 'pdf'.")
        claim["references"] = resolved_references
    return result


def _validate_shortlist_selection(
    result: Mapping[str, Any],
    shortlist_area_ids: set[str],
    searched_area_ids: set[str],
) -> None:
    if len(shortlist_area_ids) != MAX_SHORTLIST_AREAS:
        raise ValueError(
            f"Nemotron must create a shortlist of exactly {MAX_SHORTLIST_AREAS} areas."
        )
    if searched_area_ids != shortlist_area_ids:
        missing = sorted(shortlist_area_ids - searched_area_ids)
        unexpected = sorted(searched_area_ids - shortlist_area_ids)
        raise ValueError(
            "Nemotron must search reports for every shortlisted area before final "
            f"selection; missing={missing}, unexpected={unexpected}."
        )
    recommended_area_ids = {
        recommendation["area_id"]
        for recommendation in result["recommended_areas"]
    }
    outside_shortlist = sorted(recommended_area_ids - shortlist_area_ids)
    if outside_shortlist:
        raise ValueError(
            "Final recommendations must come from the searched shortlist; "
            f"outside shortlist: {outside_shortlist}."
        )


def _retry_after_seconds(value: str | None, retry_number: int) -> float:
    if value:
        try:
            delay = float(value)
        except ValueError:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            delay = (retry_at - datetime.now(timezone.utc)).total_seconds()
        return max(delay, float(min(2**retry_number, 30)))
    return float(min(2**retry_number, 30))


def _create_completion_with_retry(
    client: Any,
    request: Mapping[str, Any],
    *,
    before_attempt: Callable[[], None],
    sleep_fn: Callable[[float], None],
) -> Any:
    for retry_number in range(MAX_429_RETRIES + 1):
        before_attempt()
        try:
            return client.chat.completions.create(**request)
        except APIStatusError as error:
            if error.status_code != 429 or retry_number == MAX_429_RETRIES:
                raise
            retry_after = error.response.headers.get("Retry-After")
            sleep_fn(_retry_after_seconds(retry_after, retry_number))
    raise RuntimeError("OpenRouter retry loop ended unexpectedly.")


def request_market_analysis(
    question: str,
    tools: Any,
    *,
    settings: OpenRouterSettings | None = None,
    client: Any | None = None,
    cache_path: Path = DEFAULT_CACHE_PATH,
    log_path: Path = DEFAULT_LOG_PATH,
    max_requests_per_run: int = MAX_REQUESTS_PER_RUN,
    max_tool_calls_per_run: int = MAX_TOOL_CALLS_PER_RUN,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run bounded tool-based area discovery; this sends requests only when called."""
    if not question.strip():
        raise ValueError("question must not be empty.")
    if not 1 <= max_requests_per_run <= MAX_REQUESTS_PER_RUN:
        raise ValueError(f"max_requests_per_run must be from 1 to {MAX_REQUESTS_PER_RUN}.")
    if not 1 <= max_tool_calls_per_run <= MAX_TOOL_CALLS_PER_RUN:
        raise ValueError(f"max_tool_calls_per_run must be from 1 to {MAX_TOOL_CALLS_PER_RUN}.")

    settings = settings or OpenRouterSettings.from_environment()
    client = client if client is not None else create_client(settings)
    cache_path = Path(cache_path)
    log_path = Path(log_path)
    cache = _read_cache(cache_path)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]

    known_area_names: dict[str, str] = {}
    known_metric_refs: set[tuple[str, str, str]] = set()
    known_pdf_refs: dict[str, dict[str, Any]] = {}
    historical_area_ids: set[str] = set()
    shortlist_area_ids: set[str] = set()
    report_area_ids_attempted: set[str] = set()
    report_area_ids_searched: set[str] = set()
    catalog_loaded = False
    requests_this_run = 0
    tool_calls_this_run = 0
    report_searches_this_run = 0
    cache_hits = 0
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def before_attempt(request_hash: str) -> None:
        nonlocal requests_this_run
        if requests_this_run >= max_requests_per_run:
            raise RuntimeError("Nemotron completion-request limit reached for this run.")
        requests_today, last_logged_request = _request_log_state(log_path)
        if requests_today >= MAX_DAILY_REQUESTS:
            raise RuntimeError(
                f"Local safety limit of {MAX_DAILY_REQUESTS} OpenRouter requests reached today."
            )
        if last_logged_request is not None:
            elapsed = (
                datetime.now(timezone.utc) - last_logged_request
            ).total_seconds()
            delay = MIN_REQUEST_INTERVAL_SECONDS - elapsed
            if delay > 0:
                sleep_fn(delay)
        requests_this_run += 1
        _append_log(
            log_path,
            {
                "event": "api_attempt",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model": settings.model,
                "request_hash": request_hash,
                "run_attempt": requests_this_run,
            },
        )

    for _ in range(max_requests_per_run):
        request = {
            "model": settings.model,
            "messages": messages,
            "tools": TOOL_DEFINITIONS,
            "tool_choice": "auto",
            "temperature": 0.1,
            "max_tokens": max(settings.max_tokens, AGENT_MAX_TOKENS),
        }
        if settings.model.split(":", maxsplit=1)[0] == NEMOTRON_REASONING_MODEL:
            request["extra_body"] = {"reasoning": {"effort": "medium"}}
        request_hash = hashlib.sha256(
            json.dumps(request, sort_keys=True, ensure_ascii=False, default=_json_default).encode("utf-8")
        ).hexdigest()

        completion_cached = request_hash in cache
        if completion_cached:
            completion = cache[request_hash]
            if not isinstance(completion, dict) or not _has_completion_payload(completion):
                del cache[request_hash]
                _write_cache(cache_path, cache)
                _append_log(
                    log_path,
                    {
                        "event": "invalid_cached_completion_removed",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "request_hash": request_hash,
                    },
                )
                raise RuntimeError(
                    "An empty cached completion was removed without sending a request. "
                    "Rerun explicitly if you want to retry it."
                )
            cache_hits += 1
        else:
            response = _create_completion_with_retry(
                client,
                request,
                before_attempt=lambda: before_attempt(request_hash),
                sleep_fn=sleep_fn,
            )
            completion = _normalise_completion(response, settings.model)
            if not _has_completion_payload(completion):
                response_usage = completion["usage"]
                _append_log(
                    log_path,
                    {
                        "event": "empty_completion",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "model": completion["model"],
                        "request_hash": request_hash,
                        "finish_reason": completion["finish_reason"],
                        "usage": response_usage,
                    },
                )
                raise RuntimeError(
                    "Nemotron returned neither final text nor tool calls "
                    f"(finish_reason={completion['finish_reason']!r}, "
                    f"completion_tokens={response_usage['completion_tokens']!r}). "
                    "The empty completion was not cached."
                )
            cache[request_hash] = completion
            _write_cache(cache_path, cache)
            response_usage = completion["usage"]
            for key in usage:
                usage[key] += response_usage.get(key) or 0

        assistant_message = completion["assistant_message"]
        messages.append(assistant_message)
        tool_calls = assistant_message.get("tool_calls") or []
        if not tool_calls:
            content = assistant_message.get("content")
            if not isinstance(content, str) or not content.strip():
                raise RuntimeError("Nemotron returned no final response content.")
            if not catalog_loaded:
                raise ValueError("Nemotron returned a recommendation without reading the full area catalog.")
            result = parse_market_analysis_response(
                content,
                known_area_names=known_area_names,
                known_metric_refs=known_metric_refs,
                known_pdf_refs=known_pdf_refs,
            )
            _validate_shortlist_selection(
                result,
                shortlist_area_ids,
                report_area_ids_searched,
            )
            unresearched_areas = {
                recommendation["area_id"]
                for recommendation in result["recommended_areas"]
                if recommendation["area_id"] not in historical_area_ids
            }
            if unresearched_areas:
                raise ValueError(
                    "Nemotron must request historical metric rows for every "
                    f"recommended area; missing: {sorted(unresearched_areas)}."
                )
            _append_log(
                log_path,
                {
                    "event": "analysis_complete",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "model": completion["model"],
                    "request_hash": request_hash,
                    "cached": completion_cached,
                    "tool_calls": tool_calls_this_run,
                    "usage": usage,
                },
            )
            return {
                "model": completion["model"],
                "response": result,
                "usage": usage,
                "api_requests": requests_this_run,
                "tool_calls": tool_calls_this_run,
                "cache_hits": cache_hits,
            }

        if tool_calls_this_run + len(tool_calls) > max_tool_calls_per_run:
            raise RuntimeError("Nemotron tool-call limit reached for this run.")
        for tool_call in tool_calls:
            function = tool_call["function"]
            tool_name = function["name"]
            raw_arguments = function["arguments"]
            searched_area_ids: set[str] = set()
            requested_shortlist_ids: set[str] | None = None
            try:
                if not isinstance(raw_arguments, str):
                    raise ValueError("Tool arguments must be encoded as a JSON string.")
                arguments = json.loads(raw_arguments)
                if not isinstance(arguments, dict):
                    raise ValueError("Tool arguments must be a JSON object.")
                if tool_name == "get_area_quarter_metrics":
                    if not catalog_loaded:
                        raise ValueError(
                            "Read the full area catalog before requesting shortlist metrics."
                        )
                    area_ids = arguments.get("area_ids")
                    if (
                        not isinstance(area_ids, list)
                        or len(area_ids) != MAX_SHORTLIST_AREAS
                        or not all(isinstance(area_id, str) for area_id in area_ids)
                        or len(set(area_ids)) != MAX_SHORTLIST_AREAS
                    ):
                        raise ValueError(
                            f"Request historical metrics for exactly "
                            f"{MAX_SHORTLIST_AREAS} unique shortlist area IDs."
                        )
                    requested_shortlist_ids = set(area_ids)
                    if not requested_shortlist_ids <= set(known_area_names):
                        raise ValueError(
                            "Every shortlist area ID must come from the full area catalog."
                        )
                    if shortlist_area_ids:
                        raise ValueError("The shortlist metrics were already loaded.")
                if tool_name == "search_reports":
                    area_names = arguments.get("area_names")
                    if (
                        not isinstance(area_names, list)
                        or len(area_names) != MAX_SHORTLIST_AREAS
                        or not all(isinstance(area_name, str) for area_name in area_names)
                    ):
                        raise ValueError(
                            f"Report search must include exactly {MAX_SHORTLIST_AREAS} "
                            "unique area names."
                        )
                    if len(set(area_names)) != MAX_SHORTLIST_AREAS:
                        raise ValueError(
                            f"Report search must include exactly {MAX_SHORTLIST_AREAS} "
                            "unique area names."
                        )
                    if not set(area_names) <= set(known_area_names.values()):
                        raise ValueError(
                            "Every report search area name must exactly match the area catalog."
                        )
                    requested_area_ids = {
                        area_id
                        for area_id, known_name in known_area_names.items()
                        if known_name in area_names
                    }
                    top_k = arguments.get("top_k")
                    if (
                        not isinstance(top_k, int)
                        or isinstance(top_k, bool)
                        or top_k != MAX_REPORT_RESULTS
                    ):
                        raise ValueError(
                            f"Report searches must request top_k={MAX_REPORT_RESULTS}."
                        )
                    if requested_area_ids != shortlist_area_ids:
                        raise ValueError(
                            "The batch report search must include exactly the "
                            "shortlist areas whose metrics were loaded."
                        )
                    if report_area_ids_attempted:
                        raise ValueError("The shortlist report batch was already searched.")
                    if report_searches_this_run >= MAX_REPORT_SEARCHES_PER_RUN:
                        raise ValueError(
                            "Report-search limit reached; the shortlist must be searched once."
                        )
                    report_area_ids_attempted.update(requested_area_ids)
                    searched_area_ids.update(requested_area_ids)
                    report_searches_this_run += 1
                tool_result = tools.execute(tool_name, arguments)
                if (
                    tool_name == "get_area_quarter_metrics"
                    and requested_shortlist_ids is not None
                    and "error" not in tool_result
                ):
                    returned_area_ids = {
                        str(row["area_id"])
                        for row in tool_result.get("metrics", [])
                    }
                    if returned_area_ids != requested_shortlist_ids:
                        raise ValueError(
                            "Historical metrics must be returned for every shortlist "
                            f"area; requested={sorted(requested_shortlist_ids)}, "
                            f"returned={sorted(returned_area_ids)}."
                        )
                    shortlist_area_ids.update(requested_shortlist_ids)
                if (
                    tool_name == "search_reports"
                    and searched_area_ids
                    and "error" not in tool_result
                ):
                    report_area_ids_searched.update(searched_area_ids)
            except (TypeError, ValueError) as error:
                arguments = {"raw_arguments": raw_arguments}
                tool_result = {"error": str(error)}

            tool_calls_this_run += 1
            _append_log(
                log_path,
                {
                    "event": "tool_call",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "call_id": tool_call["id"],
                    "tool": tool_name,
                    "arguments": arguments,
                    "result": tool_result,
                },
            )
            if "error" not in tool_result:
                _metric_reference_index(
                    tool_name,
                    tool_result,
                    known_area_names,
                    known_metric_refs,
                )
                if tool_name == "list_all_areas_latest_metrics":
                    catalog_loaded = True
                elif tool_name == "get_area_quarter_metrics":
                    historical_area_ids.update(
                        str(row["area_id"])
                        for row in tool_result.get("metrics", [])
                    )
                elif tool_name == "search_reports":
                    for area_result in tool_result.get("areas", []):
                        area_name = area_result["area_name"]
                        for passage in area_result.get("passages", []):
                            known_pdf_refs[passage["evidence_id"]] = {
                                "area_name": area_name,
                                "source": passage["source"],
                                "page": passage["page"],
                                "matched_phrase": passage["matched_phrase"],
                                "match_scope": passage["match_scope"],
                                "text": passage["text"],
                            }
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": json.dumps(
                        tool_result,
                        ensure_ascii=False,
                        default=_json_default,
                    ),
                }
            )

    raise RuntimeError("Nemotron did not finish within the completion-request limit.")


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "AGENT_SYSTEM_PROMPT",
    "OpenRouterSettings",
    "build_messages",
    "create_client",
    "parse_response",
    "parse_market_analysis_response",
    "request_market_analysis",
    "request_synthesis",
]
