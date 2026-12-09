# Dubai Market Analyst

## Purpose & Scope

This is an AI market analyst pipeline that recommends and ranks three Dubai areas for a new mid-market residential project with a 2027 delivery horizon, then writes a two-page decision brief a non-technical reader can act on alone.

It combines two kinds of evidence:

- **Official transaction data** from the Dubai Land Department (DLD), queried with **DuckDB** (millions of rows — never loaded fully into memory).
- **A corpus of 9 public PDFs** (brokerage market reports, the Dubai 2040 Master Plan, planning notes) retrieved via **RAG with page-level citations**.

The synthesis step uses **NVIDIA Nemotron models on OpenRouter** (free tier). The LLM is deliberately kept on a short leash: it explains, compares, and drafts prose only, **it never produces a statistic**. Every number in the brief is either computed in code from the source data or quoted from a cited PDF page.

See sample output: [Sample Output - Recommendation brief.md](Sample%20Output%20-%20Recommendation%20brief.md)

## Files and folders

```text
.
├── data/
│   ├── raw/
│   │   ├── csv DLD/                   # Two source CSVs
│   │   └── pdfs reports/              # Nine PDFs listed in data/source_ledger.csv
│   ├── source_ledger.csv              # PDF titles and source metadata
│   └── processed/                     # Generated, Git-ignored files
│       ├── dld/                       # Cleaned Parquet tables and quality reports
│       ├── pdf_index_cache/                 # Local Chroma index
│       ├── nemotron_cache.json        # Cached model completions
│       └── nemotron_tool_log.jsonl    # Request and tool-call audit log
├── src/
│   ├── __init__.py
│   ├── dld.py                         # DLD cleaning and area-quarter metrics
│   ├── nemotron.py                    # OpenRouter request, cache, and validation logic
│   ├── nemotron_tools.py              # Read-only metric and PDF tools
│   └── pdf_rag.py                     # PDF extraction, chunking, indexing, and search
├── workflow.ipynb                     # Local retrieval, DLD preview, IQR, and Nemotron workflow
├── requirements.txt
└── README.md
```

> **Note on `data/raw/`:** The DLD source CSVs are ~6.3 GB combined and are
> **not committed** to this repository (Git hosting limits). They are public
> files; download them from the sources listed in
> [Data sources and source tracking](#data-sources-and-source-tracking) and
> place them in `data/raw/csv DLD/` before running the pipeline. The PDF
> reports in `data/raw/pdfs reports/` are committed.

The source ledger lists the nine report PDFs, and every filename stem matches
its ledger title. DLD source download dates and exact versions still need to be
recorded; do not treat the files' presence as confirmation that they are the
latest releases.

## Set up the environment (Windows)

Open a terminal in the project folder. If you do not already have a `.venv`
folder, create one:

```powershell
py -m venv .venv
```

Activate it and install the project dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Rebuild and run from source

Create a project-local `.env` file for Nemotron synthesis:

```dotenv
OPENROUTER_API_KEY=your-key
# Optional overrides:
OPENROUTER_MODEL=nvidia/nemotron-3-ultra-550b-a55b:free
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_APP_NAME=Dubai Market Analyst
OPENROUTER_APP_URL=
```

The key must not be committed. The pipeline does not send an OpenRouter request
until `RUN_NEMOTRON_ANALYSIS = True` is set in the final notebook cell.

In VS Code, open `workflow.ipynb` and select the project's `.venv` Python
kernel. The notebook guides through the project flow from ingesting data to final output - ranking three Dubai areas for a new mid-market residential project.

## DLD profiling and cleaning rules

`src/dld.py` applies these metric filters:

- **Cleaning DLD data:** `Sales` and `rental` transactions are recorded for only `Residential` (including
  `Residential / Commercial`) for properties like `Unit`, `Villa` and `Penthouse` where the area represents flat price per square meter.
  property type; both `Existing Properties` and `Off-Plan Properties`
  registration types.
  We consider transactions after
  2022-01-01 for non-empty area ID; positive
  transaction value and procedure area. Sale price per square metre is
  `actual_worth / procedure_area` and annual rent per
  square metre is `annual_amount / actual_area`.The supplied meter-sale price is retained
  for mismatch checks, not used as the calculated price.
- **Cleaned DLD data with Quarterly metrics:** continuous Q1, median, Q3, and mean are calculated by
  area and quarter separately for existing and off-plan sales, stored in `area_quarter_metrics.parquet`. The combined
  model-input table retains existing-property and off-plan transaction volumes,
  record counts, price statistics, and off-plan share of sales. It uses
  `Existing Properties` sales for ready-home sale-price metrics and implied
  gross yield. The yield is
  `100 * annual median rent per sqm / median sale price per sqm`, published only with at least 15 distinct
  rental contracts, 15 distinct ready-home sales, and an implied yield from
  2.0% through 15.0% as recommended by [Data Dubai Methodology](https://datadubai.ae/methodology/).

## PDF search pipeline

The pipeline uses:

- **PyMuPDF** to read text from each PDF page.
- **`sentence-transformers/all-MiniLM-L6-v2`** to create embeddings on the
  local computer.
- **Chroma** to store and search the embedded chunks locally.

The flow:

- NVIDIA Nemotron shortlists candidate residential areas based on the DLD market metrics.
- Evidence retrieval for shortlisted areas from property market reports using a Retrieval-Augmented Generation (RAG) pipeline.
- Residential area-specific searching, with a broader locality fallback when exact area matches are unavailable.
- Ranks retrieved passages by semantic similarity and supplies relevant evidence to Nemotron for the final selection and recommendation.
- Validates model-generated passage references and links citations to the original source, including filename and page number.

## Data sources and source tracking

The source ledger at `data/source_ledger.csv` currently lists nine PDF reports;
the filename stems match all nine ledger titles exactly. The RAG pipeline reads
PDFs from `data/raw/pdfs reports/` and indexes every PDF in that folder.

Furthur public sources include (Dubai public data has migrated from Dubai Pulse to Data.Dubai):

- [Dubai DLD transactions](https://data.dubai/en/l/470061)
- [Dubai DLD rental contracts](https://data.dubai/en/l/468586)

## Nemotron Analysis

The model receives read-only tools for the full area catalog,
historical metric rows, and area-specific PDF search. It is instructed to:

1. Inspect the complete area catalog with latest (2026) metrics.
2. Shortlist exactly 10 areas from precomputed metrics.
3. Request historical metrics for those areas.
4. Search reports for all shortlisted areas.
5. Rank exactly three areas only from the searched shortlist.
6. Return a analysed result as JSON object.

Review [Hallucination log.md](Hallucination%20log.md) for the saved Nemotron
output's checked claims, unsupported inferences, and citation weaknesses.

## Cost - Development and Runtime

- **Nemotron model:** The configured
  `nvidia/nemotron-3-ultra-550b-a55b:free` model is hosted through OpenRouter's
  free tier, so the model call has no direct cost when its free-tier limits
  remain available.
- **OpenRouter usage:** Requests stay within the provider's free-tier and
  account limits. Provider pricing or limits can change, so usage should be
  checked against the OpenRouter dashboard before a repeat run.
- **API efficiency:** The notebook uses local data processing and local PDF
  retrieval, and Nemotron only handles the final synthesis. Internal metric and
  RAG tools are optimised to minimise API calls: the candidate and historical
  metrics are retrieved through bounded tool calls, and PDF evidence for all
  shortlisted areas is requested in one batch call. Cached completions also
  avoid repeated requests, keeping calls and token use within practical limits.

## Scale

The pipeline processes 2 DLD CSV files and 9 report PDFs.

| Input                    | Files |                   Size |
| ------------------------ | ----: | ---------------------: |
| DLD transactions CSV     |     1 |            1,114.17 MB |
| DLD rental contracts CSV |     1 |            5,159.81 MB |
| Market and planning PDFs |     9 |               72.47 MB |
| Raw inputs read          |    11 | 6,346.45 MB (6.20 GiB) |

The processed DLD output includes 0.48 MB of Parquet metric and crosswalk
tables. The local PDF index is approximately 10.90 MB,
plus 0.16 MB of Chroma index metadata. Nemotron cache and audit outputs add
4.01 MB. These figures may change after rebuilding or refreshing generated
outputs.

## Further work

1. Add more PDF reports to expand the evidence corpus. The current corpus does
   not contain enough source evidence to support every area-specific conclusion
   requested from the LLM analysis.

2. Add a prediction layer for predicting metrics of 2027 first quarter.

## AI assistance disclosure

Copilot was used to help draft the PDF RAG code, tests, notebook, and project
documentation.
