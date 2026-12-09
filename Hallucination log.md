# Hallucination Log

### 1. Duplicate currency text in the mid-market definition

- **Output:** “25th and 75th percentile cut-offs are [AED AED 6,381] and [AED 15,002]”
- **Classification:** Prompt/presentation defect
- **Evidence:** The notebook's `MARKET_QUESTION` text already contains `[AED AED 6,381]`.
- **Resolution:** Corrected the prompt to “[AED 6,381]”

### 2. Risk of Mandatory pdf citation

- **Output:** Every region ranked in the output returns a pdf citation, even when the paragraphs are irrelavant.
- **Classification:** Unsupported inference
- **Risk:** Cited pages have no fact supporting the claim.
- **Resolution:** Screening the relavance of paragraph and citing only when used to make sane claims.

### 2. Al Warsan First “strongest transaction activity among mid-market areas”

- **Output:** 173 latest-quarter sales, described as the strongest transaction activity among mid-market areas.
- **Classification:** Supported within the five-candidate shortlist
- **Evidence:** The shortlist metrics show 173 sales for Al Warsan First versus 127 for Al Hebiah Fourth, 17 for Mirdif, 5 for Nad Al Hamar, and 12 for Dubai Investment Park Second.
- **Risk:** “Among mid-market areas” could be read as a claim about all 182 areas. The validated comparison is only across the five retrieved candidates.
- **Resolution:** Increased the candidate list to 10 to make sure more areas a reviewed to support the claim.

### 3. Mirdif low off-plan share means limited supply pressure

- **Output:** Mirdif's 10.5% off-plan share is said to suggest “limited new supply pressure.”
- **Classification:** Unsupported inference
- **Evidence:** The 10.53% latest-quarter share is supported.
- **Limitation:** A low off-plan share does not establish total future supply, it might be due to the current middle east conflict.

### 4. Mirdif PDF evidence is described as substantive price-trend support

- **Output:** “A market report explicitly references Mirdif in the context of price trends across mainstream Dubai communities.”
- **Classification:** Citation weakness
- **Evidence:** `Dubai Residential Market Review Q4 2025.pdf`, page 2, evidence ID `b8c0bcd08694da91`, is a chart containing Mirdif's name.
- **Limitation:** The retrieved excerpt is chart text and does not provide explanatory, area-specific demand, supply, or risk analysis.
- **Resolution:** `pdf_citations` left empty unless the retrieved text supports a material claim.

### 5. Historical price and trend wording

- **Output:** Al Warsan First rose from approximately AED 5,555/sqm in early 2024 to AED 7,191/sqm in late 2026; Al Hebiah Fourth rose from approximately AED 8,908/sqm to AED 10,362/sqm.
- **Classification:** Supported
- **Evidence:** Direct 2024-Q1 and 2026-Q4 area-quarter metrics match the approximations:
  - Al Warsan First: AED 5,555.56 to AED 7,191.01 per sqm
  - Al Hebiah Fourth: AED 8,908.05 to AED 10,361.71 per sqm
- **Correct wording:** “Approximate” and “observed median” should be retained. Do not describe these values as forecasts or continuous appreciation if intervening quarters fluctuate.

### 6. Dubai Investment Park Second rental outlier and yield

- **Output:** The model notes an annual-rent Q3 outlier of AED 69,598/sqm and says the 9.96% yield may be unreliable.
- **Classification:** Supported metric/quality warning
- **Evidence:** The latest-quarter yield and extreme rental quantile are present in the retrieved metrics.
- **Limitation:** This is a data-quality warning, not evidence that the outlier is categorically erroneous.
- **Resolution:** Keep the warning and flag it for reproducible outlier or source-data review.

## What passed code validation

The saved response passed the application's structural citation checks:

- It used valid metric references.
- PDF citations for areas without retrieved passages remained empty.
- After fetching area level reports, the excerpt relavance is jusdged before providing it as a citation.
- The response returned exactly three ranked areas.

Code validation does not prove that every narrative statement is supported. “Claim objects” should therefore cover only statements that can be traced to the referenced metric or PDF excerpt.
