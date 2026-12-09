# EDA Workflow

An AI-powered exploratory data analysis workflow that performs consistent, first-pass analysis of datasets using LangChain and LangGraph. The workflow runs a fixed set of analysis tools, uses an LLM to extract observations after each step, and synthesizes findings into a summary with actionable recommendations.

## How It Works

The workflow follows a sequential process:
1. **Analyze**: Runs a fixed set of predefined analysis tools on the dataset
2. **Observe**: After each tool, the LLM extracts concise observations from the results
3. **Synthesize**: Once all tools have run, the LLM summarizes findings and provides actionable recommendations

This approach combines deterministic pandas-based analysis with LLM-powered interpretation.

The steps run in this order: profile → missingness → aggregates → relationships → time patterns, each followed by its own observation step, then the synthesis. Each observation step sees only its own tool's results; the synthesis sees all observations.

## Analysis Tools

The workflow runs five tools. Profile and missingness come with the course and are extended here; aggregates, relationships and time patterns are our own. All tools are plain pandas: they measure and report, and never change the data. The output carries no explanatory notes, to keep what the LLM reads short, so the meaning of each field is described here.

Thresholds are rules of thumb, set as constants at the top of `eda_workflow/eda_workflow.py`, and can be tweaked:

| Constant | Value | Used for |
|---|---|---|
| `MAX_CATEGORIES` | 20 | most distinct values for a categorical column |
| `NEAR_UNIQUE` | 0.95 | share of distinct values that makes a column ID-like |
| `MIN_DATE_SHARE` | 0.95 | share of values that must parse as dates for a date column |
| `PLACEHOLDERS` | unknown, error, missing, undefined, none, -, ? | text values that stand for a missing value |
| `TOP_GROUPS` | 10 | groups shown per category in aggregates |
| `STRONG` | 0.8 | \|r\| or eta that counts as a strong relationship |
| `SPIKE_RATIO` | 3 | rows of a typical day that make a spike day |
| `TOP_SPIKES` | 5 | spike days listed per date column |
| `MIN_TREND_MONTHS` | 3 | fewest months with data for a trend |
| `TOP_MISSING_DAYS` | 10 | days without data listed per date column |

### 1. Profile (`profile_dataset`)

**Why:** a first look at the size and the columns, and a role for each column so later tools can pick a fitting measure: group tables for categories, sums and means for numeric columns, time patterns for dates. The pandas dtype alone misleads: an ID stored as numbers is not a measurement, and a date read as text is not free text.

Column roles, first match wins:

| Role | Rule |
|---|---|
| constant | at most one distinct value |
| date | text column where at least 95% of values parse as ISO dates (2023-09-08, with or without a time) |
| id | whole numbers or text, at least 95% of non-missing values distinct |
| numeric | numeric dtype |
| categorical | text with 2 to 20 distinct values |
| text | any other text column |

| Field | Meaning |
|---|---|
| `shape` | number of rows and columns |
| `dtypes` | pandas dtype of each column as read from the CSV |
| `column_roles` | role of each column (table above) |
| `numeric_summary` | `describe()` of the numeric-role columns: count, mean, std, min, quartiles, max; rounded to 2 decimals |
| `categorical_summary` | one line per non-numeric column, by role. Categorical: number of distinct values and the most frequent value with its count and share of rows. Date: first and last date. ID, text, constant: number of distinct values and their share of rows. (Key name kept from the course code.) |

### 2. Missingness (`analyze_missingness`)

**Why:** the course version counts empty cells only. Dirty data often marks a missing value with text such as "unknown" or "error", which pandas reads as an ordinary value, and duplicate rows or repeated IDs are other common quality problems. The tool reports them; it does not clean them.

| Field | Meaning |
|---|---|
| `total_rows` | number of rows |
| `missing_count` | empty cells per column (pandas already reads NA, N/A, null and similar as empty) |
| `missing_percentage` | the same as a percentage of rows |
| `high_missing_columns` | columns with more than 20% empty cells |
| `complete_rows`, `complete_rows_pct` | rows without any empty cell |
| `placeholder_values` | per text column, each placeholder found with its count and share of rows. A placeholder must be the whole value; case and surrounding spaces are ignored. |
| `rows_without_missing_or_placeholder` | rows with neither an empty cell nor a placeholder, with their share |
| `duplicates.exact_duplicate_rows` | rows identical to an earlier row |
| `duplicates.unique_per_row_columns` | columns filled and distinct in every row (likely keys) |
| `duplicates.near_unique_columns` | columns with at least 95% distinct values that still repeat some, with the number of rows repeating an earlier value (an ID that should be unique). Columns with decimals are skipped: measurements are often all distinct. |

Left out: numeric sentinels such as -1 or 999, which can't be told from real values without knowing the column.

### 3. Aggregates (`compute_aggregates`)

**Why:** shows how rows and values split across the groups of each category: which groups are large, and whether a group (a placeholder group too) behaves differently from the rest.

`by_category` holds, for each categorical-role column and each numeric-role column, one table as a list of rows separated by `|`:

```
group | rows | <col> sum | <col> mean | <col> missing
```

| Column | Meaning |
|---|---|
| `group` | the category value. The 10 largest groups first, then `other (N groups)` for the rest and `all` for every row. Missing category values form the group `(missing)`. |
| `rows` | rows in the group, with their share of all rows |
| `<col> sum` | sum of the numeric column in the group, with its share of the column's total |
| `<col> mean` | mean of the group's non-missing values |
| `<col> missing` | missing values of the numeric column in the group, with their share of all its missing values; shown only when the column has missing values |

The mean works for prices and amounts alike, and fits the sum next to it (rows × mean); a median would hide an outlier that moves the sum, and with no outlier tool, a mean pulled up by an outlier is itself a finding. The sum shows a group's share of the total, to compare with its share of rows; for a price column the sum is no real total, but without configuration the tool can't tell a price from an amount, so it is shown for every numeric column. Tables instead of nested dictionaries: fewer tokens and easier to read, for the LLM and for a person. The column name is in the header so each table reads on its own.

Left out: median, min, max and std per group; grouping on numeric, date, ID or text columns; crossed categories; concentration (top 1/10/20%); mix over time.

### 4. Relationships (`analyze_relationships`)

**Why:** finds columns that follow each other: a column that repeats or is derived from another (a total from quantity and price), or a category that sets a numeric value (a product with a fixed price). Only strong relationships are reported, to keep the output short. Columns are picked by role, so an ID stored as numbers is not correlated as if it were a measurement.

| Field | Meaning |
|---|---|
| `numeric_pairs_abs_r_at_least_0.8` | pairs of numeric columns with Pearson \|r\| of at least 0.8, as `{columns, pearson_r}`. r measures a linear relationship, from -1 to 1. |
| `category_links_eta_at_least_0.8` | category and numeric column pairs with eta of at least 0.8, as `{category, numeric, eta}`. Eta (the correlation ratio) is the square root of the between-group sum of squares over the total sum of squares: 0 when all group means are equal, 1 when the category fully decides the value. It is on the same 0 to 1 scale as \|r\|; eta squared is the share of variance the groups explain. |

0.8 is a rule of thumb (`STRONG`) and can be tweaked. The threshold is in the key names so that an empty list reads as "none at or above 0.8", not "no relationships".

### 5. Time patterns (`analyze_time_patterns`)

**Why:** for each date-role column, whether the data covers every day and how rows spread over time: gaps, spike days (a double load or an event), busy and quiet months, weekdays and a trend.

Data is expected every day in the range, since business rules such as closed days are not known, so days without rows are reported. Months, weekdays and the trend use rows per day with data, so gaps and partial months don't look like a decline, and spike days are left out of them so one day doesn't move a whole month.

| Field | Meaning |
|---|---|
| `first`, `last` | first and last date |
| `rows_without_valid_date` | rows whose value is empty or not a date, with their share |
| `days_with_data` | days with at least one row, out of all days in the range |
| `days_without_data` | the first 10 days without rows |
| `spike_days` | up to 5 days with at least 3 times the median rows of days with data, largest first: rows that day, share of all rows, and how many times a typical day |
| `busiest_month`, `quietest_month` | the month with the most and the fewest rows per day with data, compared with the average |
| `rows_per_weekday` | Monday first: average rows per day with data and the number of such days, or "no days with data" |
| `trend` | slope of a least-squares line through each month's rows per day with data, as a share of the average, per month; needs at least 3 months |

## Prompts

### Observation extraction (`extract_observations_system.txt`)

Written by us, in the same Role / Task / Instructions / Constraints structure as the course's synthesis prompt.

- **Reader:** someone seeing the dataset for the first time who needs to know whether it can be trusted and what it shows. The prompt also says that a later step combines all observations, since that synthesis step is the direct reader.
- **Steps:** data quality first, then what the data shows (groups, concentrations, relationships, changes over time). Each candidate is judged against the rest of the results (the other groups, the overall value, a typical day) and counts only if it stands out; then the finding that matters most is reported with its evidence.

| Constraint | Why |
|---|---|
| One observation; a second only if it is a separate finding of similar importance | keeps the synthesis input focused on what matters |
| One sentence each, the finding with its evidence | enough for an observation, and short for the synthesis to combine |
| Cite column names and numbers exactly; shares with counts | the reader can check them against the results; a count alone hides how large it is |
| Use only the results, no outside expectations | the model's own assumptions led to claims the data can't support |
| Flag possible causes as checks | the tools measure; they can't tell why |
| No intensifiers | words like "significant" suggest a test that was never run |
| Don't restate the shape, the columns or what the step does | early runs repeated these in every step |
| Report problems, not their absence; never call the data clean | early runs called the data "high integrity" despite placeholders |
| If nothing stands out, say so | gives the model a valid answer other than forcing a finding |

### Synthesis (`synthesize_findings_system.txt`)

The course version with one edit: "actionable recommendations" became "recommended next steps for the data: cleaning, checks or further analysis", and recommendations must be specific, not generic. "Actionable" led the model to business advice (such as pricing strategy) that a first-pass EDA can't support.

### Code over prompt wording

When a run went wrong, we preferred a fix in the tool output over a new prompt line: table headers that name the column, thresholds in key names (so an empty list reads as "none at or above 0.8"), a placeholder check in code instead of asking the model to look for placeholders, and the output field descriptions. A prompt line written for one run tends to fit one dataset; a clearer result helps on any dataset. The prompts stay generic.

## Known Limits

**Tools** (could be improved later):
- A sum of a price column is no real total; telling prices from amounts would need a configuration.
- A numeric column that sums to zero gives `nan%` shares in aggregates.
- Many numeric columns give many aggregate tables (one per category and numeric column).
- Without numeric columns, aggregates and category links are empty, so a category's full mix is shown nowhere.
- The profile gives the most frequent value's share, but not the even-split share to compare it with.
- Time patterns cover all rows only; patterns per category would need a test such as chi-square (scipy, a new dependency).
- Seasonality needs two or more years of data; one year gives the busiest and quietest month only.
- Only ISO dates are detected; other date formats count as text.
- In tables of fewer than about 20 rows, a count column with all-distinct values gets the role ID.
- The LLM receives category values, group statistics and min/max/date ranges, never the values of ID or free-text columns; check a dataset for personal data before running it, since the tools cannot detect it.

**gpt-4o-mini** (final runs on `cafe_sales.csv`):
- The "stands out" and no-intensifier rules are sometimes ignored: juice at 15.4% of rows called a "concentration", the busiest month at +4.9% "notable", a "significant spike".
- "No missing values" is sometimes restated.
- The aggregates step can pick the placeholder groups over a group that differs more, such as cookie (11.2% of rows, 4.3% of Total Spent).

A stronger model was not tried.

## Setup

### Prerequisites

- **Python 3.10 or 3.11**
- **Poetry** (dependency manager)
- **OpenAI API Key**

### Installation Steps

1. **Install Poetry** (if not already installed):
   
   **Windows (PowerShell)**:
   ```powershell
   (Invoke-WebRequest -Uri https://install.python-poetry.org -UseBasicParsing).Content | py -
   ```
   
   **macOS/Linux**:
   ```bash
   curl -sSL https://install.python-poetry.org | python3 -
   ```
   
   After installation, restart your terminal. If `poetry` command is not found:
   - **Windows**: Add `%APPDATA%\Python\Scripts` to your system PATH
   - **macOS/Linux**: Add `export PATH="$HOME/.local/bin:$PATH"` to your `~/.bashrc` or `~/.zshrc`

2. **Install dependencies**:
   ```bash
   poetry install
   ```
   
   This will install all dependencies with the exact versions specified in `poetry.lock`, ensuring consistency across all environments.

3. **Set up your OpenAI API key**:
   
   **Windows**:
   ```powershell
   copy .env.example .env
   ```
   
   **macOS/Linux**:
   ```bash
   cp .env.example .env
   ```
   
   Then edit `.env` and add your OpenAI API key:
   ```
   OPENAI_API_KEY=sk-your-key-here
   ```

### Multiple Python Versions?

If you have multiple Python versions installed and want to use a specific one:

```bash
# Tell Poetry which Python to use
poetry env use python3.11  # or python3.10

# Then install dependencies
poetry install
```

Poetry will create a virtual environment with your chosen Python version.

## Usage

### Python API

```python
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from eda_workflow.eda_workflow import EDAWorkflow

load_dotenv()

# Initialize the workflow with an LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
workflow = EDAWorkflow(model=llm)

# Run analysis on a dataset
workflow.invoke_workflow("data/cafe_sales.csv")

# Retrieve results
summary = workflow.get_summary()              # str
recommendations = workflow.get_recommendations()  # list[str]
observations = workflow.get_observations()    # dict[str, list[str]]
results = workflow.get_results()              # dict
```

### Running the Example

```bash
poetry run python example_usage.py
```

This runs a full analysis on the sample dataset and prints the results for each step. Run it from the repository root. The output of the final run with gpt-4o-mini is in [`docs/sample_run.txt`](docs/sample_run.txt).

### Running the Tests

```bash
poetry run pytest
```

A smoke test: the workflow runs end to end on the sample data without an LLM (`model=None`), and every tool stores its results. It needs no API key.

## Project Structure

```
eda-workflow/
├── data/
│   └── cafe_sales.csv             # Sample dataset
├── docs/
│   └── sample_run.txt             # Output of the final run with gpt-4o-mini
├── eda_workflow/
│   ├── __init__.py
│   ├── eda_workflow.py             # Main workflow class and graph
│   └── prompts/                   # LLM prompt templates
│       ├── extract_observations_system.txt
│       ├── extract_observations_human.txt
│       ├── synthesize_findings_system.txt
│       └── synthesize_findings_human.txt
├── scripts/
│   └── check_credentials.py       # Pre-push check that no API key is committed
├── tests/
│   └── test_workflow.py           # Smoke test
├── .env.example                   # Environment variable template
├── example_usage.py               # Example script
├── pyproject.toml                 # Dependencies configuration
├── poetry.lock                    # Locked dependency versions
└── README.md
```

**Important**: The `poetry.lock` file is committed to ensure all users get identical, tested dependency versions.