# Results Log — Job Salary Prediction, Phase II

Running record of every result and decision. The report is written only from this log plus figures/ and tables/.
Each entry: numbers found, decision taken, justification, records affected.

---

## Step 1 — Review of Phase I
- Status: done.
- Phase I numbers (old dataset version, to be recomputed): ~151,445 rows, 11 columns, 2020–2025, 422 job titles, ~89.5% US, salary_in_usd min 15,000 / median ~146,100 / max 800,000.
- Report fixes required: convert to ACM sigconf; add dataset links; remove misplaced duplicated "In conclusion" paragraph in literature review; replace target/frequency encoding of job_title with one-hot.

---

## Step 2 — Dataset inspection — COMPLETED
Source: notebooks/01_audit.ipynb (cell 1). Table saved: tables/column_overview.csv / .tex.

### Snapshot
- File: `data/raw/salaries_snapshot_2026-10-04.csv`
- SHA-256: `ceea75a58f85f2a8ecb805648b693c9fc541a80a6c3bf7121b53f9ecf6198f03`
- Downloaded from: https://raw.githubusercontent.com/foorilla/ai-jobs-net-salaries/refs/heads/main/salaries.csv
- Read with `keep_default_na=False, na_values=[""]` so the ISO code "NA" (Namibia) is not treated as missing. Count of "NA" codes: employee_residence 0, company_location 0.

### Shape
- 151,445 rows × 11 columns.

### Dtypes and unique counts
| Column | Dtype | Unique values |
|---|---|---|
| work_year | int64 | 6 |
| experience_level | object | 4 |
| employment_type | object | 4 |
| job_title | object | 422 |
| salary | int64 | 12,308 |
| salary_currency | object | 26 |
| salary_in_usd | int64 | 13,580 |
| employee_residence | object | 104 |
| remote_ratio | int64 | 3 |
| company_location | object | 97 |
| company_size | object | 3 |

### Missing and blank values
- Missing (NaN): 0 in every column.
- Blank / whitespace-only strings: 0 in every text column.
- Records affected: 0. No imputation needed.

### Exact duplicates
- Found: 79,532 exact duplicate rows (52.52% of 151,445), counted with `df.duplicated()` (all 11 columns identical to an earlier row).
- Decision: no rows removed at this stage.
- Justification: the dataset has no respondent ID, and the columns are few and mostly low-cardinality, so identical rows can come from different respondents with the same title, level, country and salary. Removing them automatically could delete real observations. This will be revisited in Step 5 with further evidence.
- Records affected: 0.

### Rows per work_year
| work_year | Rows |
|---|---|
| 2020 | 75 |
| 2021 | 218 |
| 2022 | 1,661 |
| 2023 | 8,524 |
| 2024 | 62,241 |
| 2025 | 78,726 |

- Year range: 2020–2025.
- No 2026 rows exist in this snapshot, so the Phase I split (train 2020–2024, test 2025) applies unchanged.

### Target: salary_in_usd
| Statistic | Value |
|---|---|
| count | 151,445 |
| mean | 157,527.46 |
| std | 74,150.77 |
| min | 15,000 |
| 1% | 36,842 |
| 5% | 60,000 |
| 25% | 105,800 |
| 50% (median) | 146,100 |
| 75% | 198,000 |
| 95% | 290,180 |
| 99% | 385,000 |
| max | 800,000 |

### Phase I comparison facts
- Distinct job titles: 422.
- US share of company_location: 89.52%.
- US share of employee_residence: 89.48%.
- The frozen snapshot matches the Phase I reported summary statistics for shape (151,445 × 11), year range (2020–2025), title count (422), US share (~89.5%), and salary min/median/max (15,000 / 146,100 / 800,000).

### Decisions
- All Phase II numbers are computed from `salaries_snapshot_2026-10-04.csv` only.
- No rows removed, no values changed in this step.

---

## Step 3 — Full audit — COMPLETED
Source: notebooks/02_full_audit.ipynb, run on `salaries_snapshot_2026-10-04.csv` (checksum re-verified).
Tables: tables/audit_*.csv (+ .tex). Figures: figures/audit_duplicates.png, figures/audit_rows_per_currency.png.

### 3.1 Numeric and domain validity
- Missing, non-numeric, empty/whitespace, leading/trailing/double spaces, non-ASCII: 0 rows in every column.
- work_year 2020–2025 (0 outside 2020–2026). salary 14,000–30,400,000 (local currency); salary_in_usd 15,000–800,000. Non-positive salary / salary_in_usd: 0.
- Values outside expected domains: experience_level (EN/MI/SE/EX) 0, employment_type (FT/PT/CT/FL) 0, remote_ratio (0/50/100) 0, company_size (S/M/L) 0.
- Country codes: all 2 uppercase letters. Only non-ISO code: `XK` (Kosovo, user-assigned code), 2 rows in employee_residence and 2 in company_location. It is a valid country → kept. Records affected: 0.
- job_title spelling variants (equal after lowercasing / removing punctuation): "BI & Data Analyst" (1) vs "BI Data Analyst" (19); "Data & Analytics Specialist" (2) vs "Data Analytics Specialist" (88). 3 rows involved. Decision: pending — not changed in Step 3; the mapping will be handled and the 3 affected rows documented in the later job-title preprocessing/encoding step. Records affected in Step 3: 0.
- Imbalanced but valid categories: employment_type FT 99.40% (FL 16 rows); company_size M 97.26% (S 217 rows); remote_ratio 50 = 329 rows. job_title: 259 of 422 titles have <30 rows (1,978 rows total). Generic titles: "Engineer" 11,004, "Manager" 7,811, "Analyst" 5,396, "Associate" 2,379. Handling is deferred to encoding (Steps 9–10).

### 3.2 Salary / currency consistency and leakage
- salary_in_usd: int64, populated for all 151,445 rows.
- USD rows 143,173 (94.54%); non-USD 8,272 (5.46%) across 25 other currencies (GBP 4,040, EUR 3,053, CAD 667, rest ≤151).
- USD rows with salary != salary_in_usd: 0. Non-USD rows with salary == salary_in_usd: 0.
- The implied rate salary_in_usd / salary is constant within each of the 86 (currency, year) pairs (max/min ≤ 1.00006). 0 rows deviate >5% from their pair's median. No inconsistent conversions.
- Leakage evidence (salary vs salary_in_usd): Pearson 0.3204 / Spearman 0.9852 (all rows); 1.0000 / 1.0000 (USD rows); 0.0186 / 0.7982 (non-USD rows). salary equals the target exactly in 94.54% of rows.
- Decision: salary and salary_currency are excluded from features as target leakage (formal removal in Step 7). Pearson alone (0.32) understates the leakage because of local-currency scale, so the justification uses the exact-equality share and the fixed conversion rate. Rows affected: 0.

### 3.3 Exact duplicates
- 79,532 extra copies (52.52%) = 151,445 rows − 71,913 distinct patterns.
- 22,843 patterns occur more than once, covering 102,375 rows (67.60%); 49,070 patterns occur once.
- Group size: median 3, max 195. Groups of size 2: 11,246; 3: 4,061; 4: 2,218; 5: 1,288; 6–10: 2,459; 11–20: 1,035; 21–50: 465; >50: 71.
- Share of rows in a duplicate group by year: 2020 0.00%, 2021 3.67%, 2022 47.80%, 2023 62.46%, 2024 70.69%, 2025 66.37%.
- Largest groups are all SE / FT / US / M / USD (e.g. 2025 Data Scientist, 100% remote, 160,000: 195 copies; 110,000: 187 copies).
- Only 1,910 extra copies (2.40%) sit directly after an identical row.
- The 8 non-salary columns form only 5,639 distinct combinations (26.9 rows per combination). 62.54% of duplicated rows have a salary_in_usd that is a multiple of 1,000, vs 34.15% of unique rows.
- Interpretation: the coarse feature space and round salaries make identical rows from distinct respondents plausible, while the very large groups and the jump after 2021 could also reflect repeated submissions. Without a respondent ID this cannot be resolved.
- Decision: **retain all duplicates.** Removing them would be an unverifiable assumption and could delete real observations. Since work_year is part of each row, no exact duplicate spans train (2020–2024) and test (2025). Records affected: 0.

### 3.4 Cross-column consistency (not errors by definition)
| check | rows | % |
|---|---|---|
| employee_residence != company_location | 157 | 0.10 |
| remote_ratio == 0 and residence != location | 9 | 0.01 |
| employment_type != FT | 904 | 0.60 |
| salary_currency != USD, company_location == US | 149 | 0.10 |
| salary_currency == USD, company_location != US | 7,753 | 5.12 |

- None of these is impossible (e.g. relocation, cross-border work, USD-paid contracts abroad), so nothing is flagged as invalid. Records affected: 0.
- same_country would be almost constant (only 157 rows differ). This is noted for Step 9.
- Drift: remote_ratio 0 grows from 18/75 rows (2020) to 62,712/78,726 (2025), and remote_ratio 50 falls from 73/218 (2021) to 40/78,726 (2025). Non-FT rows: 294 in 2024 and 563 in 2025, vs ≤17 per year before.

### Step 3 cleaning decisions
- No invalid values found; rows removed: 0; values modified: 0.
- Duplicates retained (79,532 extra copies).
- XK kept as a valid country code.
- salary and salary_currency to be excluded as leakage (Step 7).
- Pending: job_title "&" spelling variants (3 rows) — left unchanged in Step 3; to be handled and documented in the later job-title preprocessing/encoding step.

---

## Step 4 — Per-feature analysis — COMPLETED
Source: notebooks/03_feature_analysis.ipynb, run on the frozen snapshot (checksum re-verified). Analysis only: no feature was removed, encoded, scaled or transformed. salary and salary_currency are not analysed (excluded as leakage, Step 3).
Train = work_year 2020–2024, test = 2025 (descriptive split only). Box plots hide outlier points (whiskers = 1.5 IQR).
Figures: figures/feat_target_distribution.png, feat_lowcard_boxplots.png, feat_job_title_top15_boxplot.png, feat_countries_and_coverage.png.
Tables: tables/feat_target_shape, feat_target_by_split, feat_work_year, feat_{experience_level, company_size, employment_type, remote_ratio}, feat_job_title_top20 (+ _all.csv), feat_job_title_coverage, feat_{employee_residence, company_location}_top15 (+ _all.csv), feat_{employee_residence, company_location}_coverage.

### Split sizes
- Train 72,719 rows; test 78,726 rows. The test year is larger than all training years combined (51.98% of rows).

### 4.0 Target: salary_in_usd
| | salary_in_usd | log(salary_in_usd) |
|---|---|---|
| mean | 157,527.46 | 11.8569 |
| median | 146,100 | 11.8920 |
| std | 74,150.77 | 0.4867 |
| skewness | 1.3467 | −0.5023 |
| excess kurtosis | 4.6859 | 0.7680 |

- Train vs test: median 147,500 vs 145,100; mean 158,077.94 vs 157,018.98; 5%–95% range 60,400–288,030 vs 60,000–293,000. The target distribution is stable across the split.
- Finding: the raw target is right-skewed with a long upper tail (max 800,000). The log reduces skewness from 1.35 to −0.50 and excess kurtosis from 4.69 to 0.77. This supports the planned log-transformed regression target (applied in the pipeline, not here). The log scale overcorrects slightly into a left tail (low salaries), which is relevant to Step 5 outliers.

### 4.1 work_year
| year | n | % | median | mean |
|---|---|---|---|---|
| 2020 | 75 | 0.05 | 79,833 | 102,251 |
| 2021 | 218 | 0.14 | 83,872 | 99,922 |
| 2022 | 1,661 | 1.10 | 131,300 | 134,146 |
| 2023 | 8,524 | 5.63 | 145,000 | 153,682 |
| 2024 | 62,241 | 41.10 | 148,945 | 159,590 |
| 2025 | 78,726 | 51.98 | 145,100 | 157,019 |

- The median rises strongly from 2020–2021 to 2023 and is flat from 2023 to 2025. 2020–2021 together have only 293 rows (0.19%).
- Within train, work_year only takes values 2020–2024, while every test row has 2025, a value never seen in training. Its handling as a feature is decided in Steps 7/10.

### 4.2 Low-cardinality features (median salary_in_usd; train % / test %)
| feature | category | n | train % | test % | median |
|---|---|---|---|---|---|
| experience_level | EN | 13,663 | 9.40 | 8.67 | 86,600 |
| | MI | 46,128 | 29.88 | 30.99 | 130,000 |
| | SE | 87,491 | 58.67 | 56.94 | 161,000 |
| | EX | 4,163 | 2.05 | 3.39 | 189,370 |
| company_size | S | 217 | 0.28 | 0.01 | 75,000 |
| | M | 147,302 | 96.42 | 98.05 | 146,400 |
| | L | 3,926 | 3.30 | 1.94 | 149,800 |
| employment_type | FT | 150,541 | 99.53 | 99.28 | 147,000 |
| | PT | 421 | 0.24 | 0.31 | 60,000 |
| | CT | 467 | 0.20 | 0.40 | 107,712 |
| | FL | 16 | 0.02 | 0.00 | 50,000 |
| remote_ratio | 0 | 119,570 | 78.19 | 79.66 | 147,000 |
| | 50 | 329 | 0.40 | 0.05 | 69,999 |
| | 100 | 31,546 | 21.41 | 20.29 | 145,000 |

- experience_level: medians increase EN < MI < SE < EX in the full data and in both splits (train 89,760 / 130,900 / 162,459 / 192,018.5; test 85,000 / 129,300 / 160,000 / 188,200). This supports the planned ordinal encoding.
- company_size: medians S < M < L overall, but L vs M flips between splits (train M 148,000 > L 138,200; test L 151,300 > M 145,000). The S category almost disappears in test (0.01%). Ordinal order is supported mainly by S vs M/L; M and L are close.
- employment_type: FT dominates (99.40%). Non-FT types have much lower medians. FL has 16 rows in total and none in test. This supports merging rare types (Step 10).
- remote_ratio: the relationship is **not monotonic**: 0 → 147,000, 50 → 69,999, 100 → 145,000. A numeric encoding would impose a linear order that the data does not show, which favours one-hot (decision in Step 10). The 50 category is rare (329 rows) and shrinks from 0.40% (train) to 0.05% (test).

### 4.3 job_title
- 422 titles in total; 289 appear in train, 316 in test.
- 163 titles have ≥ 30 rows and cover 149,467 rows (98.69%). Their median salaries range from 47,500 (Research Assistant) to 240,000 (Engineering Manager), so job_title separates salaries strongly.
- Top titles (median): Data Scientist 150,000; Software Engineer 180,000; Data Engineer 140,000; Data Analyst 99,000; Engineer 159,000; Machine Learning Engineer 189,000; Manager 155,500; Analyst 105,000.
- Title mix shifts between train and test: Data Scientist 15.67% → 9.35%, Machine Learning Engineer 7.97% → 3.93%, Engineer 5.53% → 8.87%, Manager 3.37% → 6.81%, Analyst 1.91% → 5.09%. The generic titles grow in 2025.
- Top-N coverage (top-N fixed from train):

| N | train coverage % | test coverage % |
|---|---|---|
| 5 | 57.21 | 42.06 |
| 10 | 73.35 | 65.32 |
| 20 | 84.46 | 76.81 |
| 30 | 89.32 | 81.59 |
| 50 | 93.75 | 87.51 |
| 75 | 96.20 | 91.39 |
| 100 | 97.68 | 93.70 |
| 150 | 99.19 | 94.93 |
| 200 | 99.76 | 95.64 |

- Unseen titles: 133 test titles never appear in train, covering 2,861 test rows (3.63%). The largest is "Director" (792 rows), then Account Executive 205, Researcher 162, Data Management 122. Whatever N is chosen, these rows fall into "Other".
- Title length and vocabulary: unique titles have mean 2.64 words (median 3, max 4); row-weighted mean is 1.93 words (median 2). There are only 200 distinct lower-cased words across all 422 titles, and 94 of them appear in a single title. This is evidence for the one-hot vs Word2Vec/Doc2Vec discussion (decided in Step 10).

### 4.4 employee_residence and company_location
- US median: 151,270 (residence, n = 135,506) and 151,200 (location, n = 135,569). Non-US median: 89,085 (residence, n = 15,939) and 89,246 (location, n = 15,876).
- US share: residence 90.20% train / 88.81% test; location 90.28% train / 88.81% test.
- Top-10 medians (company_location): US 151,200; CA 120,000; GB 75,600; AU 117,363; NL 72,000; DE 87,769; FR 56,842; LT 54,357.5; AT 50,866; ES 48,585.
- Top-K coverage (from train), company_location: K=1 90.28 / 88.81; K=3 96.64 / 96.14; K=5 97.28 / 96.88; K=10 98.32 / 98.25; K=20 99.17 / 99.29 (train % / test %). employee_residence is almost identical (K=10: 98.25 / 98.24).
- Unseen values in test: 11 residence values (56 test rows) and 11 location values (59 test rows).
- The two country columns have almost the same distribution and salary profile (consistent with only 157 rows differing, Step 3). Their redundancy is measured in Step 6.

### Step 4 summary
- Rows removed / modified: 0. Features removed / encoded / scaled: none.
- Findings that feed later steps (no decisions taken yet):
  1. Log target is justified by the shape statistics (skewness 1.35 → −0.50).
  2. experience_level shows a monotonic salary order in both splits (supports ordinal). company_size is monotonic overall, but M and L swap between splits.
  3. remote_ratio is non-monotonic (50 is lowest), which favours one-hot over numeric.
  4. employment_type and remote_ratio=50 have very small categories (FL 16, PT 421, CT 467, remote 50 329).
  5. job_title: top-N coverage table, 133 unseen test titles (3.63% of test rows), and a short-title / small-vocabulary profile (mean 2.64 words, 200 words).
  6. Countries: US dominates (~89–90%), top-10 covers ~98% in both splits, and residence and location are nearly identical.
  7. work_year in test (2025) lies outside the training range (2020–2024).

---

## Step 5 — Missing values, invalid values, outliers, duplicates — COMPLETED
Source: notebooks/04_outliers_duplicates.ipynb, run on the frozen snapshot (checksum re-verified). Builds on Step 3; no row or value was removed or changed.
Outlier fences are fitted on train (2020–2024) only and applied to both splits.
Figure: figures/clean_salary_outliers.png.
Tables: tables/clean_invalid_checks, clean_iqr_outliers, clean_high_tail_values, clean_outlier_profile, clean_dedup_sensitivity (.csv + .tex), clean_nonUS_high_rows.csv.

### 5.1 Missing and invalid values
- Re-checked: missing 0; blank/whitespace 0; salary_in_usd ≤ 0: 0; salary ≤ 0: 0; work_year outside 2020–2026: 0; values outside the expected domain for experience_level, employment_type, remote_ratio, company_size: 0 each.
- Decision: no imputation or correction needed. Records affected: 0.

### 5.2 Outliers in salary_in_usd
**(a) Global IQR fences (fitted on train)**
| scale | k | lower fence | upper fence | train low / high | test low / high | % flagged train / test |
|---|---|---|---|---|---|---|
| raw | 1.5 | −32,050 | 338,750 | 0 / 1,366 | 0 / 1,802 | 1.88 / 2.29 |
| raw | 3.0 | −171,100 | 477,800 | 0 / 168 | 0 / 286 | 0.23 / 0.36 |
| log | 1.5 | 41,965 | 509,178 | 978 / 119 | 1,353 / 197 | 1.51 / 1.97 |
| log | 3.0 | 16,459 | 1,298,258 | 24 / 0 | 41 / 0 | 0.03 / 0.05 |

- On the raw scale the lower fence is negative, so only high values can be flagged. This is an artefact of the right skew. The log scale (the scale of the planned regression target) gives two-sided fences. Reference fences used below: log scale, k = 1.5 → low < 41,965, high > 509,178. In total 2,647 rows are flagged (2,331 low, 316 high; 1.75% of rows).

**(b) Tails**
- min 15,000 (4 rows), max 800,000 (3 rows). Rows < 20,000: 174; < 25,000: 404; < 30,000: 722. Rows > 400,000: 1,258; > 500,000: 319; > 600,000: 160; > 700,000: 119.
- There are only a few rows at the exact min and max, so there is no sign of values piled up at a cap.
- Heaped values above 500,000: 319 rows share only 68 distinct values. 720,000 appears 82 times, against 44 rows for all other values in [650,000, 790,000] combined. The next most frequent values are 560,000 (42), 530,000 (36) and 750,000 (29).
- 720,000 appears 82 times across 12 job titles/levels, with 60 in duplicate groups.
- Interpretation: the concentration on a single value across many titles and levels, including MI and EN, is unusual. It may reflect a reporting/rounding pattern or repeated submissions. It cannot be verified as an error, since 720,000 is a possible US tech compensation.

**(c) Plausibility by context (log fences, k = 1.5)**
| group | rows | non-US location % | non-FT % | EN % | SE or EX % | non-USD % | in duplicate group % |
|---|---|---|---|---|---|---|---|
| all rows | 151,445 | 10.48 | 0.60 | 9.02 | 60.52 | 5.46 | 67.60 |
| low (< 41,965) | 2,331 | 74.39 | 9.35 | 48.78 | 17.89 | 60.96 | 48.18 |
| high (> 509,178) | 316 | 9.81 | 0.00 | 3.16 | 54.43 | 7.91 | 55.06 |

- Low outliers are explained largely by context. 74.39% are outside the US (vs 10.48% overall), led by GB 360, SK 193, IN 140, ES 104, FR 90. 48.78% are entry level (vs 9.02%), and 9.35% are non-FT (vs 0.60%). Of the 597 low US rows, 343 are EN and 171 MI. Low salaries in lower-income countries and for juniors and part-timers are expected, so they are plausible observations.
- High outliers are mostly US (90.19%), all FT, and concentrated in high-paying titles (Software Engineer 52, Research Engineer 38, Machine Learning Engineer 26, Data Scientist 24, Research Scientist 23, Analytics Engineer 23, Engineering Manager 18). However, 134 of the 316 are MI and 10 are EN, which is less expected.

**(d) Within-group robust z-score** (modified z = 0.6745·(log x − median)/MAD, |z| > 3.5; groups = job_title × experience_level × US/non-US company with ≥ 30 train rows; medians/MADs from train)
- 184 groups cover 137,188 rows (90.59%; train 67,891, test 69,297).
- Flagged: 487 rows (0.32% of all rows): 288 low, 199 high; train 212, test 275. Of these, 374 are also global log-IQR outliers.
- 1,556 global outliers are normal within their own group. They are extreme only globally, which supports the view that most global outliers are contextual rather than errors.
- Most extreme within-group cases: a US EX "Head of Data" at 25,000 (group median 240,000, z = −8.37); a US EX "Engineer" at 20,538 (z = −6.81); US SE Analytics Engineer / ML Engineer rows at 25,000 (z ≈ −6.2 to −6.4); US MI Analytics Engineer rows at 720,000–750,000 (group median 135,000, z ≈ 5.5–5.7); 2 AT EN Data Engineer rows at 793,136 (group median 51,554, z = 6.39).

**(e) Non-US rows above the upper fence: 31 rows**
- By country: GB 22, CA 4, AT 2, MX 2, NL 1. By currency: GBP 22, USD 6, EUR 3.
- The GB/GBP rows (410,000–575,000 GBP) are consistently converted. They are mostly Research Engineer/Scientist, Software Engineer and Manager roles, which is plausible for London AI labs.
- Individually doubtful rows (cannot be verified):
  - MX Data Analyst, EN, 774,000 USD (1 row)
  - MX Data Scientist, MI, 680,000 USD (1 row)
  - AT Data Engineer, EN, 753,480 EUR → 793,136 USD (2 identical rows)
- For the MX rows, a plausible explanation is a local-currency amount (MXN) recorded as USD. This is a hypothesis only.

### 5.3 Other numeric columns
- work_year and remote_ratio are discrete with a fixed set of valid values (0 invalid, Step 3), so distance-based outlier rules do not apply. The early years 2020–2021 are sparse (293 rows, 0.19%) but valid.

### 5.4 Duplicates revisited (decision from Step 3 unchanged: retained)
| | all rows (retained) | deduplicated |
|---|---|---|
| rows | 151,445 | 71,913 |
| train / test rows | 72,719 / 78,726 | 33,631 / 38,282 |
| median salary_in_usd | 146,100 | 138,750 |
| mean | 157,527.46 | 151,161.25 |
| std of log target | 0.4867 | 0.5226 |
| skewness of log target | −0.5023 | −0.4295 |
| train / test median | 147,500 / 145,100 | 139,400 / 138,000 |

- Deduplication would remove 52.52% of rows and lower the median by 7,350 (146,100 → 138,750), because duplicated rows are concentrated in US/USD and round, mid-to-high salaries (Step 3). The train/test median gap stays small in both versions.
- Outlier share: 1.75% with all rows, 2.51% after deduplication. 1,297 of the 2,647 global outliers belong to a duplicate group.
- Decision: keep the Step 3 decision (retain). Deduplication changes the target distribution materially and rests on an unverifiable assumption. A Phase III sensitivity run on the deduplicated data is recommended to show the effect on model metrics.

### Step 5 decisions
- Missing / invalid values: none found. Records affected: 0.
- Outliers: **all retained.** Justification:
  1. Every value lies in the valid range 15,000–800,000 with no pile-up at either bound.
  2. Global outliers are mostly explained by context: low values by non-US, entry-level and non-FT rows; high values by US senior roles in high-paying titles. 1,556 of the 2,647 are normal within their own group.
  3. Only 487 rows (0.32%) are extreme within their group, and none can be proven wrong.
  4. The planned log transformation reduces the influence of extreme salary values.
  5. For classification, extremes only fall into the top or bottom class.
  Records affected: 0.
- Flagged but retained:
  - the 720,000 heap (82 rows)
  - the 4 individually doubtful non-US high rows (2 MX, 2 AT)
  - the within-group extremes (487 rows)
  These are documented as a known limitation.
- Duplicates: retained (79,532 extra copies). A Phase III sensitivity check is recommended.
- Rows removed in Step 5: 0. Values modified: 0.

---

## Step 6 — Feature–label and feature–feature association — COMPLETED
Source: notebooks/05_association_analysis.ipynb. Snapshot checksum re-verified (`ceea75a5…6198f03`).
**Data:** development data only (work_year 2020–2024, 72,719 rows). The 78,726 rows from 2025 (final test) were not used for any association, choice or decision. No separate validation set is created in Phase II; validation/model selection happens in Phase III on the 2020–2024 data.
**Target treatment:** primary target = log(salary_in_usd) (the planned regression target). Raw salary_in_usd is reported for comparison. Spearman is the same for both.
**Measures:** numeric/ordinal vs target and numeric vs numeric: Pearson + Spearman; nominal vs target and nominal vs numeric: correlation ratio η; nominal vs nominal: bias-corrected Cramér's V (Bergsma 2013). Ordinal codes (EN=0…EX=3, S=0…L=2) were used only inside the notebook to compute correlations; no encoding was saved.
Figures: figures/assoc_feature_label_eta.png, figures/assoc_feature_feature_matrix.png.
Tables: tables/assoc_feature_label, assoc_eta_cardinality_check, assoc_job_title_topN_eta, assoc_leakage_salary, assoc_numeric_pearson, assoc_numeric_spearman, assoc_cramers_v, assoc_eta_nominal_numeric, assoc_mixed_matrix, assoc_feature_pairs_ranked, assoc_residence_vs_location (.csv + .tex).
Association is kept separate from model feature importance (Phase III).

### 6.1 Feature–label association (development data)
| feature | type | categories | Pearson (log) | Spearman | Pearson (raw) | η (log) | η (raw) | adj. η² (log) |
|---|---|---|---|---|---|---|---|---|
| job_title | nominal | 289 | – | – | – | 0.4733 | 0.4417 | 0.2210 |
| employee_residence | nominal | 93 | – | – | – | 0.3979 | 0.2741 | 0.1572 |
| company_location | nominal | 86 | – | – | – | 0.3933 | 0.2716 | 0.1537 |
| experience_level | ordinal | 4 | 0.3779 | 0.3481 | 0.3182 | 0.3836 | 0.3199 | 0.1472 |
| remote_ratio | numeric | 3 | −0.0591 | −0.0606 | −0.0708 | 0.1143 | 0.0950 | 0.0130 |
| work_year | numeric | 5 | 0.0773 | 0.0438 | 0.0692 | 0.0961 | 0.0763 | 0.0092 |
| employment_type | nominal | 4 | – | – | – | 0.0960 | 0.0671 | 0.0092 |
| company_size | ordinal | 3 | 0.0052 | 0.0130 | 0.0042 | 0.0780 | 0.0530 | 0.0061 |

- Strongest: job_title (η 0.4733), then the two country columns (≈ 0.39–0.40) and experience_level (η 0.3836; Pearson on log 0.3779).
- Weak: remote_ratio, work_year, employment_type, company_size (η 0.078–0.114). Weak marginal association alone is not a reason to drop a feature: these may still help in combination, which Phase III models will show.
- remote_ratio: η 0.1143 is about twice |Pearson| (0.0591). The effect is non-monotonic (consistent with Step 4: 50% remote lowest), so a linear/numeric treatment captures little of it.
- company_size: Pearson 0.0052 vs η 0.0780. As an ordinal code it is almost uncorrelated with log salary, consistent with M and L having similar medians (Step 4).
- η is higher on the log target than on raw salary for every feature (e.g. residence 0.3979 vs 0.2741), because log salary reduces the influence of the high tail.

**High-cardinality check for η**
| feature | k | η² (log) | null E[η²] = (k−1)/(n−1) | permutation mean / max η² (20 shuffles) | adjusted η² |
|---|---|---|---|---|---|
| job_title | 289 | 0.22404 | 0.00396 | 0.00396 / 0.00468 | 0.22096 |
| employee_residence | 93 | 0.15830 | 0.00127 | 0.00125 / 0.00170 | 0.15724 |
| company_location | 86 | 0.15471 | 0.00117 | 0.00123 / 0.00155 | 0.15372 |

- With 72,719 rows the inflation from cardinality is small: about 0.004 of η² for job_title and about 0.001 for the countries. The associations are therefore real and not an artefact of the number of categories.
- job_title grouped to top-N training titles + "Other":

| N | rows in Other | η (log) | adj. η² |
|---|---|---|---|
| 10 | 19,377 | 0.3694 | 0.1363 |
| 20 | 11,299 | 0.3971 | 0.1574 |
| 30 | 7,768 | 0.4252 | 0.1804 |
| 50 | 4,547 | 0.4407 | 0.1936 |
| 100 | 1,685 | 0.4555 | 0.2064 |
| 289 (all) | 0 | 0.4733 | 0.2210 |

- Most of the title association is kept with a moderate N (N = 50 keeps η 0.4407 of 0.4733). This is input for choosing N in Step 10.

### 6.2 Leakage check (≥ 0.85 rule)
- Candidate features with any feature–label association ≥ 0.85: **none** (highest is job_title η = 0.4733). No candidate feature is dropped under the leakage rule.
- salary and salary_currency, re-measured on development data:

| | Pearson (raw) | Pearson (log–log) | Spearman | η (log) | exact equality |
|---|---|---|---|---|---|
| salary | 0.3359 | **0.9335** | **0.9872** | – | 94.90% of rows |
| salary_currency | – | – | – | 0.3734 | – |
| salary_currency + salary + work_year (combined) | – | – | – | **1.0000** | – |

- On the scale of the actual target (log), salary has Pearson 0.9335 and Spearman 0.9872, both ≥ 0.85, so it meets the professor's leakage rule directly. The raw Pearson (0.3359) understates this because of local-currency amounts.
- salary_currency alone has η 0.3734 (< 0.85). Together with salary and year, it determines the target exactly (η = 1.0000), so it is leakage through the conversion.
- Decision (confirms Step 3): salary and salary_currency are dropped as leakage. The formal removal is recorded in Step 7.

### 6.3 Feature–feature association
- Numeric/ordinal pairs (Pearson / Spearman): all |r| ≤ 0.18. Largest: work_year–remote_ratio −0.1729 / −0.1599 (remote work declines over time, Step 3). Others: work_year–company_size −0.0978 / −0.0792, work_year–experience −0.0711 / −0.0993, experience–remote 0.0805 / 0.0824.
- Bias-corrected Cramér's V (all 8 as categories): the only strong pair is **employee_residence–company_location V = 0.9229**. Next highest: job_title–experience_level 0.3580, job_title–company_size 0.3580, job_title–remote_ratio 0.3095, employment_type–employee_residence 0.2888. All other pairs are < 0.29.
- η nominal vs numeric/ordinal: job_title–company_size 0.3994, job_title–experience 0.3632, job_title–work_year 0.3537, residence–work_year 0.2246, job_title–remote 0.2139. All others < 0.21.
- Ranked pairs (type-appropriate measure): only one pair exceeds 0.40 (residence–location 0.9229). The rest are ≤ 0.3994, i.e. moderate at most.
- job_title is moderately associated with several features (level, size, year), but none of these comes close to redundancy.

### 6.4 Redundancy: employee_residence vs company_location
- Same value in 72,572 of 72,719 development rows (99.7979%); 147 rows differ. Most frequent mismatches: IN→US 10; CA→US, ES→US, DE→US, PT→US, FR→US, AR→US, IN→AS 3 each.
- Bias-corrected Cramér's V = 0.9229. US indicators agree in 99.9024% of rows (Pearson 0.9945).
- Label association: residence η 0.3979, location η 0.3933, joint (residence|location, 190 combinations) η 0.4005. Using both adds only +0.0026 η over residence alone.
- Interpretation: the two columns carry almost the same information. Keeping both would mostly duplicate one-hot columns.
- Not a leakage case (the 0.85 rule is for feature–label association). This is a redundancy candidate for Step 7.

### Step 6 decisions and candidates for Step 7
- Rows removed: 0. Features encoded/scaled: none.
- Leakage rule: no candidate feature reaches ≥ 0.85 with the label. salary (log-scale Pearson 0.9335, Spearman 0.9872) and salary_currency (combined η = 1.0) are confirmed as leakage → to be dropped in Step 7.
- Candidates for Step 7:
  1. Redundancy: employee_residence vs company_location (V 0.9229, 99.80% identical, joint η gain +0.0026). Keep one of the two, or keep one plus a small mismatch indicator (same_country, 147 differing development rows).
  2. Weak marginal association: company_size (η 0.0780), employment_type (0.0960), work_year (0.0961), remote_ratio (0.1143). These are not leakage and not redundant. The decision should also consider Step 4 (company_size M/L swap; remote_ratio non-monotonic; work_year 2025 outside the training range).
  3. job_title: strongest feature (η 0.4733). Top-N grouping keeps most of the association (N = 50: 0.4407). N is chosen in Step 10.

---

## Step 7 — Feature removal decisions — COMPLETED
Source: notebooks/06_feature_selection.ipynb. Snapshot checksum re-verified. Development data only (2020–2024, 72,719 rows); 2025 was not used for any decision. Where a "past → future" check was needed, it was done inside the development data (categories from 2020–2023, checked on 2024). No model feature importance was used (no models trained). Rows removed: 0. Nothing encoded or scaled.
Tables: tables/select_final_features, select_country_topK, select_country_temporal_coverage, select_country_mismatch (.csv + .tex).

### 7.1 Leakage: salary and salary_currency — DROPPED
- salary equals salary_in_usd in 94.90% of development rows. Pearson log(salary) vs log(target) = 0.9335 and Spearman = 0.9872, both ≥ 0.85, so it meets the professor's leakage rule.
- salary_currency: η = 0.3734 alone, but (salary_currency, salary, work_year) determines the target exactly (η = 1.0000). Step 3 showed one fixed conversion rate per (currency, year).
- Decision: both columns removed from the feature set. Neither would be available, independently of the target, when predicting a new salary.

### 7.2 Country redundancy — keep employee_residence, DROP company_location
Starting point (Step 6): Cramér's V 0.9229; 99.80% identical; joint η only +0.0026 over residence alone. Keeping both would duplicate almost the same one-hot columns.

| comparison (development data) | employee_residence | company_location |
|---|---|---|
| η (log), all categories | 0.3979 | 0.3933 |
| η (log), top-5 / 10 / 15 / 20 + Other | 0.3810 / 0.3834 / 0.3870 / 0.3874 | 0.3769 / 0.3792 / 0.3829 / 0.3842 |
| coverage top-10 / top-20 (dev) | 98.25% / 99.11% | 98.32% / 99.17% |
| categories in 2020–2023 / in 2024 | 87 / 66 | 76 / 66 |
| 2024 values unseen in 2020–2023 (rows) | 6 (90 rows) | 10 (112 rows) |
| 2024 coverage of top-10 / top-20 from 2020–2023 | 98.34% / 98.80% | 98.34% / 98.76% |

- Mismatched rows: 147 (0.20% of dev). remote_ratio 100: 113, 50: 26, 0: 8. Median salary 60,000 vs 147,950 for matched rows.
- Which column explains the mismatched rows better? For the 123 mismatched rows where both countries have a median among matched rows, the residence-country median is closer: mean |log error| 0.5110 vs 0.7379 for the location median. 80 rows are closer to residence and 43 to location. Mismatched workers (mostly remote, e.g. IN → US) are paid closer to their residence-country level.
- Decision: keep **employee_residence**, drop **company_location**. Residence has slightly higher η at every top-K, fewer unseen categories in the within-dev temporal check (6 vs 10 values; 90 vs 112 rows), and better explains the mismatched rows. Coverage is practically equal.
- same_country indicator: adds very little. η residence 0.3979 → 0.3992 with same_country (+0.0013). same_country alone η 0.0780, with only 0.2021% of rows "different", so it would be a nearly constant column. Decision: **not created**. This closes the same_country candidate from the plan (Step 9 does not need to revisit it).

### 7.3 Other features — all KEPT
Weak marginal association alone was not treated as a reason to drop. No kept feature is constant, leaking or redundant (highest feature–feature association among kept features: job_title–company_size η 0.3994, Step 6).
- work_year: η 0.0961. Dev medians rise from 79,833 (2020) to 148,945 (2024). It carries the salary-level trend, which matters for a time-based test year. Kept as numeric: as a category, 2025 would be unseen and get no information. Limitation: 2025 is outside the training range (extrapolation).
- remote_ratio: η 0.1143 vs |Pearson| 0.0591. Dev medians: 0 → 149,300; 50 → 66,970 (289 rows); 100 → 144,300. The non-monotonic effect is real, so the feature is kept and treated as categorical.
- employment_type: η 0.0960. FT 72,378 (99.53%); PT 176 (median 60,300); CT 149 (105,000); FL 16 (50,000). The non-FT types earn clearly less, so it is kept. Rare types are to be merged in Step 10.
- company_size: η 0.0780. Dev medians S 75,648 (207 rows), M 148,000 (70,113), L 138,200 (2,399). S is clearly lower, so it is kept. The L < M order in dev means the planned ordinal coding must be confirmed against one-hot in Step 10.
- experience_level: η 0.3836, monotonic. Kept.
- job_title: η 0.4733, the strongest feature, and required to be represented (professor's rule). Kept.

### 7.4 Final feature table
| feature | keep/drop | reason | evidence | later treatment (planned, not applied) |
|---|---|---|---|---|
| work_year | keep | salary-level trend over time | η 0.0961; medians 79,833 → 148,945 (2020→2024) | numeric, scaled (fit on train, Step 11) |
| experience_level | keep | clear monotonic order | η 0.3836; Pearson (log) 0.3779 | ordinal EN<MI<SE<EX, scaled (Step 11) |
| employment_type | keep | non-FT earn clearly less | η 0.0960; FT 99.53% | one-hot; rare types merged (Step 10) |
| job_title | keep | strongest feature; text must be represented | η 0.4733; top-50 + Other η 0.4407 | top-N (train) + Other, one-hot; '&' variants handled in Step 10 |
| employee_residence | keep | single country feature | η 0.3979 > 0.3933; fewer unseen; better on mismatches | top-K (train) + Other, one-hot |
| company_location | **drop** | redundant with residence | V 0.9229; 99.80% identical; +0.0026 η | – |
| remote_ratio | keep | non-monotonic real effect | η 0.1143 vs abs. Pearson 0.0591 | one-hot (0/50/100) |
| company_size | keep | weak but S clearly lower | η 0.0780; S 75,648, M 148,000, L 138,200 | planned ordinal; confirm vs one-hot (Step 10) |
| salary | **drop** | leakage | 94.90% equal; Pearson (log) 0.9335; Spearman 0.9872 | – |
| salary_currency | **drop** | leakage (conversion key) | combined η 1.0000 | – |
| salary_in_usd | target | – | – | log for regression; salary classes for classification (Step 8) |

### Step 7 summary
- Features entering Step 8 (7): work_year, experience_level, employment_type, job_title, employee_residence, remote_ratio, company_size. Target: salary_in_usd.
- Dropped (3): salary, salary_currency (leakage); company_location (redundant with employee_residence).
- Not created: same_country.
- Rows removed: 0. Encoding/scaling: not started.

---

## Step 8 — Classification target / salary bucketing — COMPLETED
Source: notebooks/07_salary_bucketing.ipynb. Snapshot checksum re-verified. All bin edges were learned on development data only (2020–2024, 72,719 rows), and the scheme was selected before looking at 2025. 2025 (78,726 rows) was then labelled with the same edges, without recalculation, only to document drift. Only salary_in_usd is used (no salary / salary_currency). The regression target stays continuous (log in the pipeline); the class label is a separate derived variable, and continuous salary is not a feature. Rows modified: 0. No encoding, scaling or model training.
Interval rule for all schemes: left-closed [a, b); outer edges −∞ / +∞, so any future value gets a class.
Figures: figures/bucket_edges_dev.png, figures/bucket_class_shares_dev_vs_2025.png.
Tables: tables/bucket_k_comparison, bucket_edges, bucket_dev_distribution, bucket_selection_criteria, bucket_selected_scheme, bucket_dev_vs_2025, bucket_drift_2025 (.csv + .tex).

### 8.1 Number of classes (development data)
| strategy | k | inner edges | smallest class (rows / %) | largest class % |
|---|---|---|---|---|
| equal-width | 3 | 276,667, 538,333 | 87 / 0.12 | 93.73 |
| equal-width | 4 | 211,250, 407,500, 603,750 | 64 / 0.09 | 80.06 |
| equal-width | 5 | 172,000, 329,000, 486,000, 643,000 | 56 / 0.08 | 63.19 |
| quantile | 3 | 120,000, 178,250 | 23,547 / 32.38 | 34.26 |
| quantile | 4 | 107,000, 147,500, 199,700 | 18,142 / 24.95 | 25.04 |
| quantile | 5 | 97,200, 132,370, 165,500, 211,000 | 14,521 / 19.97 | 20.03 |

- Equal-width produces a near-empty top class for every k (≤ 0.12%) because of the long right tail (dev range 15,000–800,000).
- k = 4 was used for the main comparison: quartile-sized classes (~25%) are large enough for every planned model and give a finer split than 3 classes. Equal-width on the log scale was also checked as a variant: edges 40,536 / 109,545 / 296,033 give 1.25 / 24.73 / 69.77 / 4.25%, which is still unbalanced.

### 8.2 The three strategies, k = 4 (development data)
Domain-based edges 100,000 / 150,000 / 200,000 USD. Justification: round annual thresholds commonly used to describe pay (the "six-figure" mark, then 50k steps). They separate the typical pay of the experience levels: dev medians EN 89,760 (< 100k), MI 130,900 (100–150k), SE 162,459 and EX 192,018.5 (150–200k). They also lie close to the dev quartiles (107,000 / 147,500 / 199,700), so no class is small.

| strategy | class 0 | class 1 | class 2 | class 3 |
|---|---|---|---|---|
| equal-width | < 211,250: 58,222 (80.06%) | 211,250–407,500: 14,050 (19.32%) | 407,500–603,750: 383 (0.53%) | ≥ 603,750: 64 (0.09%) |
| quantile | < 107,000: 18,174 (24.99%) | 107,000–147,500: 18,142 (24.95%) | 147,500–199,700: 18,192 (25.02%) | ≥ 199,700: 18,211 (25.04%) |
| domain | < 100,000: 15,229 (20.94%) | 100,000–150,000: 21,832 (30.02%) | 150,000–200,000: 17,524 (24.10%) | ≥ 200,000: 18,134 (24.94%) |

Selection criteria (development only):
| strategy | smallest class | normalised entropy | η(class, log salary) | TVD 2020–23 vs 2024 | rows exactly on an edge | round edges |
|---|---|---|---|---|---|---|
| equal-width | 64 (0.09%) | 0.3819 | 0.6507 | 0.0537 | 0 | no |
| quantile | 18,142 (24.95%) | 1.0000 | 0.9153 | 0.0518 | 142 | no |
| domain | 15,229 (20.94%) | 0.9939 | 0.9225 | 0.0507 | 2,984 | yes |

- Within-development stability (class shares 2020–2023 → 2024): equal-width 84.66/15.20/0.08/0.06 → 79.29/20.01/0.60/0.09; quantile 26.88/26.74/25.77/20.61 → 24.67/24.65/24.89/25.79; domain 21.99/32.30/25.12/20.60 → 20.77/29.64/23.93/25.67.
- Equal-width: impractical. Its top class has 64 rows (0.09%) and the third has 383 (0.53%), so a classifier would effectively see a 2-class problem dominated by one class (80.06%). Entropy is 0.3819, and it keeps the least salary information (η 0.6507).
- Quantile: perfectly balanced (entropy 1.0000), but the edges (107,000 / 147,500 / 199,700) are sample-specific numbers that are harder to interpret and would move with every data refresh.
- Domain: almost as balanced (entropy 0.9939; smallest class 20.94%), keeps slightly **more** salary information than quantile (η 0.9225 vs 0.9153), is the most stable inside the development period (TVD 0.0507), and has fixed, meaningful edges.
- Caveat for domain: salaries are heaped on round values, so 2,984 dev rows (4.10%) lie exactly on 100k/150k/200k. Under [a, b) they always go to the upper class. This is deterministic, but it means the class boundary falls on popular reported values, which is noted as a limitation.

### 8.3 Decision (made on development data only)
- **Selected classification scheme: domain-based, 4 classes, learned/fixed on 2020–2024:**

| class_id | name | range (USD) |
|---|---|---|
| 0 | Low | salary_in_usd < 100,000 |
| 1 | Lower-middle | 100,000 ≤ salary_in_usd < 150,000 |
| 2 | Upper-middle | 150,000 ≤ salary_in_usd < 200,000 |
| 3 | High | salary_in_usd ≥ 200,000 |

- Inner edges: [100000, 150000, 200000]; intervals [a, b); outer edges −∞ / +∞.
- Reasons: every class ≥ 20.94% of dev rows (15,229+); near-perfect balance (0.9939); highest η with log salary (0.9225); most stable within dev (TVD 0.0507); interpretable round edges tied to experience-level pay. Equal-width was rejected (64-row top class); quantile was rejected only on interpretability and stability of the edges, since it performs similarly on the other criteria.
- The classes are ordered, so they can be stored as integers 0–3. Models in Phase III treat them as nominal classes unless an ordinal method is chosen.

### 8.4 Fixed development edges applied to 2025 (documentation only, not used for the choice)
| strategy | class | dev % | 2025 rows | 2025 % | diff (pp) |
|---|---|---|---|---|---|
| domain | < 100k | 20.94 | 17,235 | 21.89 | +0.95 |
| domain | 100k–150k | 30.02 | 23,577 | 29.95 | −0.07 |
| domain | 150k–200k | 24.10 | 18,895 | 24.00 | −0.10 |
| domain | ≥ 200k | 24.94 | 19,019 | 24.16 | −0.78 |
| quantile | < 107k / 107k–147.5k / 147.5k–199.7k / ≥ 199.7k | 24.99 / 24.95 / 25.02 / 25.04 | 20,541 / 19,550 / 19,581 / 19,054 | 26.09 / 24.83 / 24.87 / 24.20 | +1.10 / −0.12 / −0.14 / −0.84 |
| equal-width | < 211.25k / … / ≥ 603.75k | 80.06 / 19.32 / 0.53 / 0.09 | 63,149 / 14,904 / 582 / 91 | 80.21 / 18.93 / 0.74 / 0.12 | +0.15 / −0.39 / +0.21 / +0.03 |

| strategy | TVD dev vs 2025 | max abs. diff (pp) | smallest 2025 class |
|---|---|---|---|
| domain | 0.0095 | 0.95 | 17,235 |
| quantile | 0.0110 | 1.10 | 19,054 |
| equal-width | 0.0039 | 0.39 | 91 |

- The class distribution does **not** change substantially between development and 2025 for any scheme (TVD ≤ 0.011; no class moves more than 1.10 pp). For the selected domain scheme, the largest change is +0.95 pp in the Low class and −0.78 pp in the High class, consistent with the slightly lower 2025 median (Step 4). The low TVD of equal-width is not a strength: almost all rows stay in one class.
- The 2025 check is consistent with the development-based choice; nothing was changed after seeing it.

### Step 8 summary
- Classification target: `salary_class` (to be created in the pipeline), domain-based 4 classes with edges 100,000 / 150,000 / 200,000 USD, [a, b), learned on 2020–2024.
- Regression target: salary_in_usd, continuous (log-transformed in the pipeline).
- Rows modified: 0. No encoding, scaling or training.

---

## Step 9 — Feature engineering — COMPLETED (no new features added)
Source: notebooks/08_feature_engineering.ipynb. Snapshot checksum re-verified. Development data only (2020–2024, 72,719 rows); the target was used only to measure association (η on log salary), never to build a feature. Nothing encoded, scaled or written to the data.
Tables: tables/fe_job_family_gain, fe_candidates_summary (.csv + .tex).
Acceptance rule for a new feature: (1) no target information, (2) adds information not already carried by the 7 selected features and their planned encoding, (3) the gain cannot be obtained more simply.

### Candidates evaluated
- **same_country:** already rejected in Step 7 (η gain over residence +0.0013; 0.20% of dev rows differ).
- **company_in_us / residence_in_us:** US is the most frequent residence (65,592 dev rows, 90.20%), so it will be one of the top-K residence categories. Its one-hot column *is* this indicator. company_in_us agrees with the residence US indicator in 99.9024% of rows (company_location was dropped in Step 7). The indicator alone has η 0.3327, less than the full residence feature (0.3979). → rejected (redundant).
- **Seniority keyword flag** (head/director/lead/principal/staff/chief/vp in job_title): 945 dev rows (1.30%), 47 titles, η 0.0249. Flagged rows are already mostly SE/EX (75.03% / 21.16% vs 58.45% / 1.80% unflagged). Adding it to experience_level raises η only from 0.3836 to 0.3847. → rejected (tiny, overlaps experience_level).
- **job_family** (transparent keyword rule, 6 families: ds_ml_ai 25,158; software_eng 14,384; analytics_bi 12,981; data_eng_arch 11,986; management 5,554; other 2,656). η 0.3624 alone vs 0.4733 for job_title. Measured where it could add value, i.e. splitting the "Other" bucket of top-N titles by family:

| top-N | rows in Other | η top-N + Other | η with Other split by family | gain |
|---|---|---|---|---|
| 20 | 11,299 (15.54%) | 0.3971 | 0.4278 | +0.0307 |
| 50 | 4,547 (6.25%) | 0.4407 | 0.4483 | +0.0077 |
| 100 | 1,685 (2.32%) | 0.4555 | 0.4600 | +0.0045 |

  At the N values likely to be used (≥ 50), the gain is ≤ 0.0077. Simply raising N from 50 to 100 gives +0.0149 with no hand-made, order-dependent keyword rules. The family only matters for a small N (20: +0.0307), which Step 10 is unlikely to choose. → rejected. It is noted as a possible Phase III extension for handling unseen titles.

### Related finding (not a feature, recorded for Phase III)
- Title vocabulary changes inside the development period: 23,208 of the 2024 rows (37.29%) have a title that never appears in 2020–2023 (164 titles, e.g. Software Engineer 7,757, Engineer 4,018, Manager 2,452). This affects any time-ordered validation inside 2020–2024 in Phase III (titles in the validation year may be unseen). It does not change the final split (Step 4: 3.63% of 2025 rows have a title unseen in 2020–2024).

### Decision
- **No additional engineered features.** The 7 features from Step 7 are kept unchanged: work_year, experience_level, employment_type, job_title, employee_residence, remote_ratio, company_size.
- Transformations already planned are not new features and stay in their steps: log(salary_in_usd) regression target (pipeline), salary_class classification target (Step 8 edges), and top-N/top-K grouping, rare-category merging and the 3 "&" title variants (Step 10).
- Rows removed or modified: 0. Columns added: 0.

---

## Step 10 — Encoding — COMPLETED
Implementation: `src/preprocess.py` (final pipeline: load + checksum → row-level cleaning → year split → fit category lists on development data → encode dev and 2025 with the same lists → export). Verification and evidence: notebooks/09_encoding.ipynb (imports src/preprocess.py).
All category lists and thresholds were learned on development data only (2020–2024, 72,719 rows) and applied unchanged to 2025 (78,726 rows). No scaling, no models. Rows removed: 0.
Outputs: data/processed/artifacts/encoding_spec.json (fitted category lists, mappings, column order), data/processed/encoded_dev_unscaled.csv, data/processed/encoded_test_unscaled.csv (encoded features + salary_in_usd, not scaled). Tables: tables/enc_threshold_dev, enc_summary (.csv + .tex).

### Row-level cleaning: the 3 "&" job-title variants (pending since Step 3)
- Fixed spelling map applied to all rows (not learned from data, so leakage-safe): "BI & Data Analyst" → "BI Data Analyst"; "Data & Analytics Specialist" → "Data Analytics Specialist".
- Rows changed: 3, all in 2025 (BI & Data Analyst 1, Data & Analytics Specialist 2); 0 in development data. Distinct titles: 422 → 420.
- After encoding: "Data Analytics Specialist" (52 dev rows) has its own column, so the 2 rows land there. "BI Data Analyst" (19 dev rows) is below the threshold, so that 1 row goes to job_title "Other", the same column it would have reached without the fix.

### Rare / unseen categories: one rule for all learned one-hot features
- Rule: keep a category if it has ≥ 30 development rows; every other value, including categories never seen in development, maps to "Other". This is the leakage-safe way to handle 2025 values without refitting.
- Threshold choice (development data only):

| feature | m | categories kept | dev rows → Other | η (log), grouped | η all categories |
|---|---|---|---|---|---|
| job_title | 20 / **30** / 50 / 100 | 123 / **114** / 79 / 48 | 1,006 / **1,220** / 2,557 / 4,744 | 0.4592 / **0.4574** / 0.4510 / 0.4402 | 0.4733 |
| employee_residence | 20 / **30** / 50 / 100 | 30 / **26** / 17 / 11 | 328 / **425** / 781 / 1,166 | 0.3922 / **0.3907** / 0.3871 / 0.3834 | 0.3979 |
| employment_type | 20–100 | 3 | 16 | 0.0960 | 0.0960 |

- m = 30 keeps 96.6% of job_title's η (0.4574 of 0.4733) and 98.2% of residence's (0.3907 of 0.3979), with "Other" holding 1.68% (titles) and 0.58% (countries) of dev rows. Every one-hot column is backed by at least 30 development rows, which keeps the dimension moderate for the distance-based models (KNN, SVR) and the MLP. Lower m adds columns for very small gains (m = 20: +9 title columns for +0.0018 η).

### Encoding per feature
| feature | encoding | rationale | categories → columns |
|---|---|---|---|
| work_year | numeric, unchanged | trend over time; one-hot would leave 2025 as an unseen category (Step 7) | 1 → 1 |
| experience_level | ordinal EN=0, MI=1, SE=2, EX=3 | dev medians 89,760 < 130,900 < 162,459 < 192,018.5 (monotonic, also in both splits, Step 4); Pearson(code, log y) 0.3779 ≈ η 0.3836, so a single ordered column captures almost all of the association | 4 → 1 |
| employment_type | one-hot, learned list + Other | nominal; CT 149, PT 176 dev rows kept; FL (16 dev rows, 0.02%) → Other | 4 → 4 (CT, FT, PT, Other) |
| job_title | **one-hot**, learned list + Other | see below | 289 dev titles → 115 (114 + Other) |
| employee_residence | one-hot, learned list + Other | nominal; 26 countries kept (AR, AT, AU, BR, CA, CH, CO, DE, EG, ES, FI, FR, GB, IE, IN, IT, LT, LV, MX, NL, PH, PL, PT, SK, US, ZA) | 93 dev countries → 27 |
| remote_ratio | one-hot, fixed {0, 50, 100} | non-monotonic: dev medians 0 → 149,300, 50 → 66,970, 100 → 144,300; Pearson −0.0591 vs η 0.1143, so a numeric column would miss most of the effect | 3 → 3 |
| company_size | **one-hot**, fixed {S, M, L} (changed from the planned ordinal) | dev medians S 75,648, M 148,000, L 138,200: not monotonic; Pearson(code, log y) 0.0052 vs η 0.0780, so the ordinal code would lose almost all of the association | 3 → 3 |

- job_title, one-hot rather than Word2Vec/Doc2Vec: dev titles are short (mean 2.70 words, max 4) with a tiny vocabulary (143 distinct words, 72 used in only one title; all 422 titles: 2.64 words, 200 words, Step 4). That is far too little text to train meaningful embeddings on our own titles. One-hot keeps 96.6% of the title association with 115 interpretable columns and stays the main encoding. Limitation: titles unseen in development cannot share information with similar seen titles (they go to Other). A pretrained sentence embedding does not need training text and handles unseen titles, so it is provided as an alternative title encoding in Step 14.
- All one-hot groups keep every category (no dropped reference column), so each group sums to 1. Trees, KNN, SVR and the MLP are unaffected. For plain Linear Regression the full one-hot set is collinear with the intercept; predictions are still well defined (least squares), but individual coefficients are not unique. Ridge/Lasso are not affected.

### Results after encoding
- Dimensions: 7 features before → **154 columns** after (work_year 1 + experience_level 1 + employment_type 4 + job_title 115 + employee_residence 27 + remote_ratio 3 + company_size 3). Development 72,719 × 154; 2025 78,726 × 154; same columns in the same order.
- Checks: 0 missing values; every one-hot group has exactly one 1 per row in both sets; no constant column in development data.
- Rows mapped to "Other" (from the fitted lists, nothing refitted):

| feature | dev rows in Other | 2025 rows in Other |
|---|---|---|
| job_title | 1,220 (1.68%) | 4,429 (5.63%) |
| employee_residence | 425 (0.58%) | 323 (0.41%) |
| employment_type | 16 (0.02%) | 0 |

- The larger 2025 title "Other" share (5.63% vs 1.68%) comes from 2025 titles that are unseen or rare in development (Step 4: 3.63% of 2025 rows have a title never seen in 2020–2024). It was not used for any choice and is noted as a limitation.
- Done in later steps: scaling (Step 11), log target and salary_class labels plus final datasets (Step 12).

---

## Step 11 — Scaling — COMPLETED (revised: min-max instead of StandardScaler)
Implementation: `src/preprocess.py` (`SCALE_COLUMNS`, `fit_scaler`, `apply_scaler`, called from `main()`). Verification: notebooks/10_scaling.ipynb. Fitted parameters: data/processed/artifacts/scaler_params.json. Tables: tables/scale_distributions, scale_zscore_vs_minmax, scale_before_after (.csv + .tex).
The scaler was fitted on development data only (2020–2024, 72,719 rows) and applied unchanged to 2025 (78,726 rows). No re-encoding, no models.

**Revision note.** The first version of this step used StandardScaler on the two ordered columns. After the class guidance that the scaling should be chosen from the distribution of each feature, the choice was reviewed and changed to min-max. Only the values of `work_year` and `experience_level` in the four final files changed; the unscaled encoded files are byte-identical to the first version.

### Choice of scaler from the distributions (development data)
| column | distinct values | range | skewness | share of rows per value (%) |
|---|---|---|---|---|
| work_year | 5 | 2020–2024 | −3.12 | 2020: 0.1, 2021: 0.3, 2022: 2.3, 2023: 11.7, 2024: 85.6 |
| experience_level | 4 | 0–3 | −0.79 | EN 9.4, MI 29.9, SE 58.7, EX 2.1 |

- Options from the course: standard (Z) scaling for roughly bell-shaped columns, min-max for columns with a fixed range, log for very large values / long tails.
- Neither column is bell-shaped. Both take a few values inside a fixed range, and work_year is dominated by 2024. Z-scaling would be driven by the dominant value (2020 → −8.13). → **min-max** for both.
- One-hot columns (152): already 0/1; min-max would leave them unchanged. Z-scaling would turn the "1" of a rare category into a very large value (0.07 for employment_type__FT up to 67.41 for employment_type__Other), so rare categories would dominate distances.
- Target: continuous, large values, long right tail (skewness 1.35 → −0.50 after log, Step 4) → **log** (applied in Step 12). The classification label is categorical and not scaled.

| column | value | dev rows | z-score (not used) | min-max (used) |
|---|---|---|---|---|
| work_year | 2020 | 75 | −8.13 | 0.00 |
| | 2021 | 218 | −6.01 | 0.25 |
| | 2022 | 1,661 | −3.88 | 0.50 |
| | 2023 | 8,524 | −1.75 | 0.75 |
| | 2024 | 62,241 | 0.37 | 1.00 |
| | 2025 (test) | 0 | 2.50 | 1.25 |
| experience_level | EN (0) | 6,835 | −2.22 | 0.00 |
| | MI (1) | 21,728 | −0.77 | 0.33 |
| | SE (2) | 42,664 | 0.67 | 0.67 |
| | EX (3) | 1,492 | 2.12 | 1.00 |

### Fitted parameters (development data only)
| column | min | max | rows seen |
|---|---|---|---|
| work_year | 2020 | 2024 | 72,719 |
| experience_level | 0 | 3 | 72,719 |

Scaler: `sklearn.preprocessing.MinMaxScaler`, x' = (x − min) / (max − min).

### Before / after statistics
| data | column | mean before | std before | min / max before | mean after | std after | min / max after |
|---|---|---|---|---|---|---|---|
| development | work_year | 2023.8240 | 0.4702 | 2020 / 2024 | 0.9560 | 0.1175 | 0 / 1 |
| development | experience_level | 1.5337 | 0.6913 | 0 / 3 | 0.5112 | 0.2304 | 0 / 1 |
| 2025 | work_year | 2025.0000 | 0.0000 | 2025 / 2025 | 1.2500 | 0.0000 | 1.25 / 1.25 |
| 2025 | experience_level | 1.5505 | 0.6991 | 0 / 3 | 0.5168 | 0.2330 | 0 / 1 |

- After scaling, all 154 feature columns of the development data lie in [0, 1], so no column has more weight than the others because of its range (relevant for KNN, SVM, MLP and Ridge/Lasso penalties; trees are not affected).
- 2025 maps to 1.25, outside the development range (the extrapolation limitation from Steps 4/7). This is left as is.

### Verification that 2025 uses the development-fitted parameters
- The parameters equal those of a MinMaxScaler fitted on the 72,719 development rows (n_samples_seen = 72,719).
- The 2025 scaled values equal `MinMaxScaler(fitted on development).transform(2025)` exactly (np.allclose check passed).
- A fit on 2025 would have given work_year min = max = 2025 (undefined scaling). This was **not** used; the development values 2020 / 2024 and 0 / 3 were.
- One-hot columns are identical before and after scaling. Shapes are unchanged (72,719 × 154 and 78,726 × 154), the column order is the same, and there are no missing values.
- Minor limitation: in Phase III cross-validation inside 2020–2024, the scaler fitted on all development rows has also seen the validation folds. Because min-max only uses the smallest and largest value of two columns, this has practically no effect.

### Step 11 summary
- 2 columns rescaled with min-max (work_year, experience_level); 152 one-hot columns unchanged; scaler fitted on development only and saved in scaler_params.json.
- Rows removed: 0. Final regression/classification datasets: Step 12.

---

## Step 12 — Final datasets — COMPLETED
Produced by `python src/preprocess.py` (`main()`: snapshot + checksum → title spelling map → year split → encoding fitted on development → min-max scaler fitted on development → targets → export). Checked by notebooks/11_final_datasets.ipynb, which reads the exported files and does not regenerate them. No model trained; no feature decision changed.
Tables: tables/final_dimensions, final_target_stats, final_class_distribution (.csv + .tex).

### Exported files (data/processed/)
| file | rows | columns | content |
|---|---|---|---|
| regression_dev.csv | 72,719 | 156 | 154 scaled features + `log_salary_in_usd` (target) + `salary_in_usd` (reporting only, not a feature) |
| regression_test.csv | 78,726 | 156 | same, 2025 |
| classification_dev.csv | 72,719 | 156 | 154 scaled features + `salary_class_id` (0–3) + `salary_class` (name) |
| classification_test.csv | 78,726 | 156 | same, 2025 |
| encoded_dev_unscaled.csv | 72,719 | 155 | 154 encoded, unscaled features + `salary_in_usd` |
| encoded_test_unscaled.csv | 78,726 | 155 | same, 2025 |

Artifacts (data/processed/artifacts/): encoding_spec.json (category lists, spelling map, column order), scaler_params.json (development mean/std), class_bins.json (Step 8 edges), manifest.json (snapshot checksum, feature list, targets, row/column counts and SHA-256 of each final file).
- Development = 2020–2024, final test = 2025. No separate validation set (model selection in Phase III on development data).
- salary_in_usd is kept only in the regression and unscaled files, for evaluating in USD. It is not in the classification files, so continuous salary cannot enter the classifier.

### Final checks
- **Dimensions / schema:** all 6 files have the same 154 feature columns in the same order, equal to `encoding_spec.json`, and placed first. Feature dtypes: 152 int (one-hot 0/1) + 2 float (min-max scaled work_year, experience_level). The SHA-256 of every final file matches manifest.json.
- **Missing values:** 0 in every file.
- **Duplicates** (retained by design, Steps 3/5):

| file | duplicate rows |
|---|---|
| regression_dev / encoded_dev_unscaled | 39,217 (53.93%) |
| regression_test / encoded_test_unscaled | 41,315 (52.48%) |
| classification_dev | 67,405 (92.69%) |
| classification_test | 74,699 (94.88%) |

  - Duplicates are slightly higher than in the raw data (52.52%) because company_location was dropped and rare titles/countries were grouped into "Other", which makes more rows identical. The classification share is high because the label has only 4 values.
  - Distinct feature vectors: 2,818 in development (69,901 duplicated vectors) and 1,917 in 2025 (76,809 duplicated). Many rows share the same inputs but have different salaries, which limits the achievable accuracy of any model (noted for Phase III).
  - Feature vectors present in both development and 2025: 0 (work_year differs).
- **Targets:**

| split | target | mean | std | min | q25 | median | q75 | max |
|---|---|---|---|---|---|---|---|---|
| dev | log_salary_in_usd | 11.8642 | 0.4789 | 9.6158 | 11.5806 | 11.9016 | 12.2046 | 13.5924 |
| dev | salary_in_usd | 158,077.94 | 72,546.82 | 15,000 | 107,000 | 147,500 | 199,700 | 800,000 |
| test | log_salary_in_usd | 11.8502 | 0.4937 | 9.6262 | 11.5606 | 11.8852 | 12.1910 | 13.5924 |
| test | salary_in_usd | 157,018.98 | 75,599.01 | 15,157 | 104,885.25 | 145,100 | 197,000 | 800,000 |

  exp(log_salary_in_usd) = salary_in_usd in both files.
- **Classification classes** (edges 100,000 / 150,000 / 200,000, intervals [a, b)):

| class_id | class | range (USD) | dev rows | dev % | 2025 rows | 2025 % |
|---|---|---|---|---|---|---|
| 0 | Low | < 100,000 | 15,229 | 20.94 | 17,235 | 21.89 |
| 1 | Lower-middle | 100,000 – < 150,000 | 21,832 | 30.02 | 23,577 | 29.95 |
| 2 | Upper-middle | 150,000 – < 200,000 | 17,524 | 24.10 | 18,895 | 24.00 |
| 3 | High | ≥ 200,000 | 18,134 | 24.94 | 19,019 | 24.16 |

  Counts are identical to Step 8. The class ids were re-derived from salary_in_usd with [a, b) and match, and the names match the ids.
- **Leakage:**
  - No feature column contains salary, salary_currency, salary_in_usd, the log target, the class label or company_location.
  - Classification files contain no salary_in_usd or log target; regression files contain no class label.
  - The strongest single feature column vs log_salary_in_usd (dev) is |Pearson| 0.3779 (experience_level), then employee_residence__US 0.3327 and job_title__Data Analyst 0.2644. All are far below 0.85.
- **2025 never used for fitting or thresholds:**
  1. Re-fitting the encoding and scaler after corrupting every 2025 value (titles, countries, employment types prefixed with "ZZZ_", salary set to 1) gives category lists and scaler min/max identical to the saved artifacts.
  2. The scaler saw 72,719 rows (= development rows). The job_title lists account for 71,499 kept + 1,220 Other = 72,719 development rows.
  3. The class edges are the fixed Step 8 values, chosen on development data.
  4. Every artifact records `fitted_on` / `chosen_on` = development data 2020–2024.
- **Consistency:** the final scaled features equal the unscaled encoded features transformed with scaler_params.json, and the regression and classification files have identical feature values.

### Step 12 summary
- Final datasets: regression 72,719 / 78,726 rows × (154 features + log target + salary_in_usd for reporting); classification 72,719 / 78,726 rows × (154 features + class id + class name). Unscaled versions and all fitted parameters are saved.
- Rows removed across Phase II: 0. Columns dropped: salary, salary_currency (leakage), company_location (redundant).

---

## Step 13 — Paired rows and the limit on model fit — COMPLETED
Source: notebooks/12_paired_rows_and_limit.ipynb. Snapshot checksum verified; original row order of the file. Nothing changed in the data; no model trained (13.2 uses only group means and group majorities on the final development files).
Tables: tables/pairs_by_year, fit_limit_dev (.csv + .tex).

### 13.1 Consecutive rows with identical job attributes
- A row and the next row have the same values in all 9 non-salary columns in 56.2% of the positions; in 87.1% of these the first salary is the higher one. After shuffling the rows within each year (5 runs): 1.8% and 48.5%.
- Counted as pairs (same non-salary values, higher salary first): 73,428 pairs = 146,856 of 151,445 rows (97.0%).

| work_year | rows | rows in pairs | % |
|---|---|---|---|
| 2020 | 75 | 0 | 0.0 |
| 2021 | 218 | 10 | 4.6 |
| 2022 | 1,661 | 1,418 | 85.4 |
| 2023 | 8,524 | 8,246 | 96.7 |
| 2024 | 62,241 | 60,180 | 96.7 |
| 2025 | 78,726 | 77,002 | 97.8 |

- Higher / lower salary within a pair: median 1.49 (10%–90%: 1.16–2.05). Example: the first two rows of the file (2025, EX, FT, Head of Data, US, on-site, M) have 348,516 and 232,344 USD.
- The gap inside the pairs is 23.6% of the total variance of log salary.
- Interpretation: the repository describes the data as an anonymous salary survey, so the reason cannot be confirmed, but the pattern is what the upper and lower end of a salary range would look like. It also explains many exact duplicates (the same range appearing more than once).
- Decision: rows kept as they are (Step 5 decision unchanged). The two rows of a pair have identical features, so no model can separate them. Option for Phase III: one row per pair with the midpoint salary.

### 13.2 Upper limit on the development data (final encoded features)
| | value |
|---|---|
| distinct feature vectors (dev) | 2,818 |
| max R² on log salary (best constant per feature vector) | 0.460 |
| max 4-class accuracy (majority class per feature vector) | 0.469 |
| accuracy of always predicting the largest class | 0.300 |

- Phase III results on these features should be read against these limits, not against 100%.

---

## Step 14 — Job-title embeddings (alternative title encoding) — COMPLETED
Implementation: `src/title_embeddings.py` (run after preprocess.py). Check: notebooks/13_title_embeddings.ipynb. Output: data/processed/job_title_embeddings.csv (420 titles × 384 values; copy in cleaned_dataset/). Table: tables/emb_neighbour_check (.csv + .tex).
Reason: the job title is the only text feature; the class guidance allows embedding models for text. One-hot stays the main encoding (Step 10); the embedding is a second version of the title feature to compare in Phase III.

- Model: pretrained sentence-embedding model `sentence-transformers/all-MiniLM-L6-v2` (384 values per title), used as it is. Nothing is fitted on our data, so 2025 cannot leak into it, and unseen titles also get a vector.
- Embedding values: unit-length vectors; values between −0.205 and 0.266, centred near zero (skewness 0.04). Not scaled further.
- Nearest titles (cosine): Machine Learning Engineer → Machine Learning Research Engineer (0.95), AI Machine Learning Engineer (0.92); Data Analyst → Data Management Analyst (0.91); Research Scientist → Researcher (0.85).
- Check on development data only (114 titles with their own one-hot column, each treated in turn as if it were new):

| estimate of the title's median salary | mean abs. log error | typical (median) error | Spearman with true median |
|---|---|---|---|
| nearest title in the embedding | 0.186 | 12.4% | 0.618 |
| median of all other titles (no title information) | 0.239 | 21.5% | – |

  The nearest title is the better estimate for 54% of the titles, so the gain is moderate.
- One-hot "Other" title column: 1.68% of development rows and 5.63% of 2025 rows; with the embedding every row has its own title vector. Closest development title for the largest unseen 2025 titles (titles only, no 2025 salaries used): Director → Director of Engineering (0.62); Account Executive → Enterprise Account Executive (0.88); Researcher → Research Scientist (0.85); Data Management → Data Management Manager (0.87).
- Use: `title_embeddings.load_with_embeddings(task, split)` replaces the 115 one-hot title columns by the 384 embedding columns (154 − 115 + 384 = 423 feature columns).

---

## Notes on the final submission
- No data rebalancing: no rows were over- or under-sampled anywhere in Phase II; class shares are those given by the fixed edges on the original rows.
- Report additions: both problem forms (regression and classification) stated in the introduction; feature-count limitation stated in the dataset section; missing-value column in the column table; distribution table for the low-cardinality features; AI usage disclosure.

