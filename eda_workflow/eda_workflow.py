import logging
import os
from itertools import combinations
from typing import Optional, TypedDict

import pandas as pd
from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

logger = logging.getLogger(__name__)
WORKFLOW_NAME = "eda_workflow"
LOG_PATH = os.path.join(os.getcwd(), "logs/")
PROMPTS_DIR = os.path.join(os.path.dirname(__file__), "prompts")


def load_prompt(filename: str) -> str:
    """Load a prompt template from the prompts directory."""
    prompt_path = os.path.join(PROMPTS_DIR, filename)
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()


# Thresholds (rules of thumb) and fixed lists, grouped by where they are used

# Column roles
NEAR_UNIQUE = 0.95      # a column with this share of distinct values is treated as ID-like (also used for duplicates)
MIN_DATE_SHARE = 0.95   # a text column is a date column when this share of its values parse as dates
MAX_CATEGORIES = 20     # most distinct values of a categorical column; a text column with more counts as text

# Missingness
PLACEHOLDERS = {"unknown", "error", "missing", "undefined", "none", "-", "?"}  # compared lowercase, stripped

# Aggregates
TOP_GROUPS = 10         # most groups shown per category, largest first; the rest as "other"

# Relationships
STRONG = 0.8            # |r| or eta at or above this counts as a strong relationship

# Time patterns
SPIKE_RATIO = 3         # a day with 3x the rows of a typical day is a spike
TOP_SPIKES = 5          # most spike days reported per date column, largest first
MIN_TREND_MONTHS = 3    # fewer months with data than this: no trend
TOP_MISSING_DAYS = 10   # most days without data listed per date column, earliest first
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ---------- Column roles ----------

def has_decimals(values: pd.Series) -> bool:
    """True when a column holds numbers with a fraction. Whole numbers with missing values are read as float
    by pandas, so the dtype alone is not enough. Call on values without missing ones (NaN % 1 is NaN,
    which would count as a fraction)."""
    return pd.api.types.is_float_dtype(values) and (values % 1 != 0).any()


def column_role(values: pd.Series) -> str:
    """Rule-based role of a column, first match wins: constant, date, id, numeric, categorical, text."""
    values = values.dropna()
    distinct = values.nunique()
    is_text = not pd.api.types.is_numeric_dtype(values)

    if distinct <= 1:
        return "constant"
    # ISO dates only (2023-09-08, with or without a time); other formats count as text
    if is_text and pd.to_datetime(values, errors="coerce", format="ISO8601").notna().mean() >= MIN_DATE_SHARE:
        return "date"
    if not has_decimals(values) and distinct >= NEAR_UNIQUE * len(values):
        return "id"
    if not is_text:
        return "numeric"
    if distinct <= MAX_CATEGORIES:
        return "categorical"
    return "text"


def columns_with_role(df: pd.DataFrame, role: str) -> list[str]:
    """The columns of df that have the given role, in column order."""
    return [col for col in df.columns if column_role(df[col]) == role]


# ---------- Aggregates ----------

def group_table(df: pd.DataFrame, cat: str, num: str) -> list[str]:
    """Rows, sum and mean of one numeric column for each group of one categorical column, as table
    rows: header first, then the largest groups, the rest as "other" and all rows as "all". The
    missing column (share of the column's missing values) is shown only when the numeric column
    has missing values."""
    show_missing = df[num].isna().any()
    # column name in the header, so a table read on its own still says which column it is
    header = ["group", "rows", f"{num} sum", f"{num} mean"] + ([f"{num} missing"] if show_missing else [])
    lines = [" | ".join(header)]

    def table_row(label, part):
        rows, total = len(part), part[num].sum()
        cells = [
            label,
            f"{rows} ({rows / len(df):.1%})",
            f"{total:.2f} ({total / df[num].sum():.1%})",
            f"{part[num].mean():.2f}",
        ]
        if show_missing:
            missing = part[num].isna().sum()
            cells.append(f"{missing} ({missing / df[num].isna().sum():.1%})")
        return " | ".join(cells)

    groups = df[cat].fillna("(missing)")  # missing values kept as a group of their own
    largest_first = groups.value_counts().index
    for group in largest_first[:TOP_GROUPS]:
        lines.append(table_row(str(group), df[groups == group]))
    rest = largest_first[TOP_GROUPS:]
    if len(rest) > 0:
        lines.append(table_row(f"other ({len(rest)} groups)", df[groups.isin(rest)]))
    lines.append(table_row("all", df))
    return lines


def compute_aggregates(df: pd.DataFrame) -> dict:
    """One table per categorical and numeric column pair (see group_table). Sums are shown for every
    numeric column, though a sum of prices is no real total."""
    categorical = columns_with_role(df, "categorical")
    numeric = columns_with_role(df, "numeric")
    return {"by_category": {cat: {num: group_table(df, cat, num) for num in numeric} for cat in categorical}}


# ---------- Relationships ----------

def eta(df: pd.DataFrame, cat: str, num: str) -> Optional[float]:
    """Correlation ratio: the square root of between-group over total sum of squares, from 0 (all
    group means equal) to 1 (the category decides the value). None when the numeric values do not vary."""
    data = df[[cat, num]].dropna()
    values = data[num]
    if values.nunique() < 2:  # a constant column has no variance to explain
        return None

    grand_mean = values.mean()
    total_ss = ((values - grand_mean) ** 2).sum()
    grouped = data.groupby(cat)[num]
    between_ss = (grouped.count() * (grouped.mean() - grand_mean) ** 2).sum()
    return round(float(between_ss / total_ss) ** 0.5, 3)


def strong_numeric_pairs(df: pd.DataFrame, numeric: list[str]) -> list[dict]:
    """Pairs of numeric columns with a Pearson |r| of at least STRONG."""
    corr = df[numeric].corr()
    pairs = []
    for a, b in combinations(numeric, 2):
        r = round(float(corr.loc[a, b]), 3)  # NaN when a column is constant, never kept
        if abs(r) >= STRONG:
            pairs.append({"columns": [a, b], "pearson_r": r})
    return pairs


def strong_category_links(df: pd.DataFrame, categorical: list[str], numeric: list[str]) -> list[dict]:
    """Category and numeric column pairs with an eta of at least STRONG."""
    links = []
    for cat in categorical:
        for num in numeric:
            value = eta(df, cat, num)
            if value is not None and value >= STRONG:
                links.append({"category": cat, "numeric": num, "eta": value})
    return links


def analyze_relationships(df: pd.DataFrame) -> dict:
    """Strong relationships only: numeric pairs by Pearson r, category by numeric by eta (on the
    same 0 to 1 scale as |r|). Columns by role, so an ID stored as numbers is not a measurement."""
    categorical = columns_with_role(df, "categorical")
    numeric = columns_with_role(df, "numeric")
    return {
        f"numeric_pairs_abs_r_at_least_{STRONG}": strong_numeric_pairs(df, numeric),  # threshold in the key: no note needed
        f"category_links_eta_at_least_{STRONG}": strong_category_links(df, categorical, numeric),
    }


# ---------- Time patterns ----------

def spike_days(spikes: pd.Series, typical_day: float, total_rows: int) -> dict:
    """The largest spike days, as day -> rows that day, share of all rows and multiple of a typical day."""
    days = {}
    for day, count in spikes.head(TOP_SPIKES).items():
        days[str(day.date())] = (f"{count} rows on this single day ({count / total_rows:.1%} of all rows), "
                                 f"{count / typical_day:.0f}x a typical day")
    return days


def month_line(monthly: pd.Series, month, average: float) -> str:
    """One month's rows per day with data, compared with the average."""
    value = monthly[month]
    return f"{month}: {value:.1f} rows per day with data, {value / average - 1:+.1%} vs the average of {average:.1f}"


def rows_per_weekday(normal_days: pd.Series) -> dict:
    """Average rows per day with data for each weekday, Monday first; a weekday without data shows as such."""
    by_weekday = normal_days.groupby(normal_days.index.day_name())
    rows = {}
    for name in WEEKDAYS:
        if name in by_weekday.groups:
            weekday_days = by_weekday.get_group(name)
            rows[name] = f"{weekday_days.mean():.1f} rows per day, {len(weekday_days)} days with data"
        else:
            rows[name] = "no days with data"
    return rows


def trend_line(monthly: pd.Series) -> str:
    """Slope of a least-squares line through the monthly rows per day with data, as a share of their average."""
    if len(monthly) < MIN_TREND_MONTHS:
        return f"not computed: fewer than {MIN_TREND_MONTHS} months with data"
    month_number = pd.Series(range(len(monthly)), index=monthly.index)
    slope = month_number.cov(monthly) / month_number.var()
    return f"{slope / monthly.mean():+.1%} per month in rows per day with data"


def date_column_patterns(values: pd.Series) -> dict:
    """Rows over time for one date column: day coverage, spike days, busiest and quietest month,
    rows per weekday and trend."""
    dates = pd.to_datetime(values, errors="coerce", format="ISO8601")
    days = dates.dropna().dt.normalize()
    first, last = days.min(), days.max()

    # Rows per day, every day in the range (0 = no data that day)
    per_day = days.value_counts().reindex(pd.date_range(first, last), fill_value=0)
    covered = per_day[per_day > 0]
    empty_days = per_day[per_day == 0].index

    typical_day = covered.median()
    spikes = covered[covered >= SPIKE_RATIO * typical_day].sort_values(ascending=False)

    # Months, weekdays and trend: rows per day with data, spike days left out
    normal_days = covered.drop(spikes.index)
    monthly = normal_days.groupby(normal_days.index.to_period("M")).mean()
    average = normal_days.mean()

    return {
        "first": str(first.date()),
        "last": str(last.date()),
        "rows_without_valid_date": f"{dates.isna().sum()} ({dates.isna().mean():.1%})",
        "days_with_data": f"{len(covered)} of {len(per_day)} ({len(covered) / len(per_day):.1%})",
        "days_without_data": [str(day.date()) for day in empty_days[:TOP_MISSING_DAYS]],
        "spike_days": spike_days(spikes, typical_day, len(values)),
        "busiest_month": month_line(monthly, monthly.idxmax(), average),
        "quietest_month": month_line(monthly, monthly.idxmin(), average),
        "rows_per_weekday": rows_per_weekday(normal_days),
        "trend": trend_line(monthly),
    }


def analyze_time_patterns(df: pd.DataFrame) -> dict:
    """Time patterns for each date-role column (see date_column_patterns).

    Data is expected every day in the range, so days without rows are reported (business rules
    such as closed days are not known here). Months, weekdays and trend use rows per day with
    data, so gaps and partial months do not look like a decline; spike days are left out.
    """
    return {"date_columns": {col: date_column_patterns(df[col]) for col in columns_with_role(df, "date")}}


def format_observations(observations: dict) -> str:
    """Format observations per step as an indented list under each step's title."""
    lines = []
    for step_name, step_obs in observations.items():
        lines.append(f"\n{step_name.replace('_', ' ').title()}:")
        for obs in step_obs:
            lines.append(f"  - {obs}")
    return "\n".join(lines)


class EDAWorkflow:
    """
    Exploratory Data Analysis workflow that performs consistent, first-pass analysis of datasets.
    
    Uses a fixed set of predefined analysis tools to produce structured, tabular outputs.
    Operates sequentially and deterministically through baseline EDA steps.
    
    Parameters
    ----------
    model : LLM, optional
        Language model for synthesizing findings.
    log : bool, default=False
        Whether to save analysis results to a file.
    log_path : str, optional
        Directory for log files.
    checkpointer : Checkpointer, optional
        LangGraph checkpointer for saving workflow state.
    
    Attributes
    ----------
    response : dict or None
        Stores the full response after invoke_workflow() is called.
    """
    
    def __init__(
        self,
        model=None,
        log=False,
        log_path=None,
        checkpointer: Optional[object] = None
    ):
        self.model = model
        self.log = log
        self.log_path = log_path
        self.checkpointer = checkpointer
        self.response = None
        self._compiled_graph = make_eda_baseline_workflow(
            model=model,
            log=log,
            log_path=log_path,
            checkpointer=checkpointer
        )
    
    def invoke_workflow(self, filepath: str, **kwargs):
        """
        Run EDA analysis on the provided dataset.
        
        Parameters
        ----------
        filepath : str
            Path to the dataset file.
        **kwargs
            Additional arguments passed to the underlying graph invoke method.
        
        Returns
        -------
        None
            Results are stored in self.response and accessed via getter methods.
        """
        df = pd.read_csv(filepath)
        
        response = self._compiled_graph.invoke({
            "dataframe": df.to_dict(),
            "results": {},
            "observations": {},
            "current_step": "",
            "summary": "",
            "recommendations": [],
        }, **kwargs)
        
        self.response = response
        return None
    
    def get_summary(self):
        """Retrieves the analysis summary."""
        if self.response:
            return self.response.get("summary")
    
    def get_recommendations(self):
        """Retrieves the recommendations."""
        if self.response:
            return self.response.get("recommendations")
    
    def get_results(self):
        """Retrieves the full analysis results."""
        if self.response:
            return self.response.get("results")
    
    def get_observations(self):
        """Retrieves all observations from analysis steps."""
        if self.response:
            return self.response.get("observations")


def make_eda_baseline_workflow(
    model=None,
    log=False,
    log_path=None,
    checkpointer: Optional[object] = None
):
    """
    Factory function that creates a compiled LangGraph workflow for baseline EDA.
    
    Performs automated first-pass analysis with fixed analysis steps.
    
    Parameters
    ----------
    model : LLM, optional
        Language model for synthesizing findings.
    log : bool, default=False
        Whether to save analysis results to a file.
    log_path : str, optional
        Directory for log files.
    checkpointer : Checkpointer, optional
        LangGraph checkpointer for saving workflow state.
    
    Returns
    -------
    CompiledStateGraph
        Compiled LangGraph workflow ready to process EDA requests.
    """
    if log:
        if log_path is None:
            log_path = LOG_PATH
        if not os.path.exists(log_path):
            os.makedirs(log_path)
    
    class EDAState(TypedDict):
        dataframe: dict
        results: dict
        observations: dict[str, list[str]]
        current_step: str
        summary: str
        recommendations: list[str]
    
    def run_tool(state: EDAState, step: str, tool) -> dict:
        """Run one analysis tool on the dataset and store its result under the step's name.
        current_step tells the next extraction node which result to read."""
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})
        results[step] = tool(df)
        return {
            "current_step": step,
            "results": results,
        }

    def profile_dataset_node(state: EDAState):
        """Generate dataset profile with basic statistics."""
        logger.info("Profiling dataset")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})
        
        # The profile describes the columns; the group mix is in aggregates, busy days in time patterns
        roles = {col: column_role(df[col]) for col in df.columns}
        numeric_cols = [col for col, role in roles.items() if role == "numeric"]

        # Every other column in one line, by its role
        other_summary = {}
        for col, role in roles.items():
            if role == "numeric":
                continue
            values = df[col]
            distinct = values.nunique()
            if role == "categorical":
                top = values.value_counts()
                other_summary[col] = (
                    f"{distinct} distinct values, most frequent '{top.index[0]}' "
                    f"{top.iloc[0]} ({top.iloc[0] / len(values):.1%})"
                )
            elif role == "date":
                dates = pd.to_datetime(values, errors="coerce", format="ISO8601")
                other_summary[col] = f"from {dates.min().date()} to {dates.max().date()}"
            else:  # id, text or constant: values themselves say little
                other_summary[col] = f"{distinct} distinct values ({distinct / len(values):.1%} of rows)"

        profile = {
            "shape": {"rows": len(df), "columns": len(df.columns)},
            "dtypes": df.dtypes.astype(str).to_dict(),
            "column_roles": roles,
            "numeric_summary": (
                df[numeric_cols].describe().round(2).to_dict() if numeric_cols else {}
            ),
            "categorical_summary": other_summary,
        }
        
        results["profile_dataset"] = profile
        
        return {
            "current_step": "profile_dataset",
            "results": results,
        }
    
    def analyze_missingness_node(state: EDAState):
        """Analyze missing values, placeholders and duplicates in the dataset."""
        logger.info("Analyzing missingness")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})
        
        missing_count = df.isnull().sum().to_dict()
        missing_pct = (
            (df.isnull().sum() / len(df) * 100).round(2).to_dict()
        )
        
        high_missing = {col: pct for col, pct in missing_pct.items() if pct > 20}

        # Placeholders: text values that stand for a missing value (pandas already reads NA, N/A, null as missing)
        is_placeholder = pd.DataFrame(False, index=df.index, columns=df.columns)
        placeholder_values = {}
        for col in df.select_dtypes(include=["object", "category"]).columns:
            is_placeholder[col] = df[col].astype(str).str.strip().str.lower().isin(PLACEHOLDERS)
            found = df.loc[is_placeholder[col], col].value_counts()
            if len(found) > 0:
                placeholder_values[col] = ", ".join(
                    f"'{value}' {count} ({count / len(df):.1%})" for value, count in found.items()
                )
        usable_rows = int((~(df.isnull() | is_placeholder).any(axis=1)).sum())

        # Duplicates: exact duplicate rows, and ID-like columns (text or whole numbers;
        # columns with decimals are skipped because measurements are often all distinct)
        duplicate_rows = int(df.duplicated().sum())
        unique_per_row = []
        near_unique = {}
        for col in df.columns:
            values = df[col].dropna()
            if has_decimals(values):
                continue
            repeats = int(values.duplicated().sum())
            if values.nunique() == len(df):  # every row filled and distinct
                unique_per_row.append(col)
            elif repeats > 0 and values.nunique() >= NEAR_UNIQUE * len(values):  # among non-missing values
                near_unique[col] = f"rows repeating an earlier value: {repeats}"

        missingness = {
            "total_rows": len(df),
            "missing_count": missing_count,
            "missing_percentage": missing_pct,
            "high_missing_columns": high_missing,
            "complete_rows": int(df.dropna().shape[0]),
            "complete_rows_pct": (
                round(df.dropna().shape[0] / len(df) * 100, 2)
                if len(df) > 0 else 0
            ),
            "placeholder_values": placeholder_values,
            "rows_without_missing_or_placeholder": f"{usable_rows} ({usable_rows / len(df):.1%})",
            "duplicates": {
                "exact_duplicate_rows": f"{duplicate_rows} ({duplicate_rows / len(df):.1%})",
                "unique_per_row_columns": unique_per_row,
                "near_unique_columns": near_unique,
            },
        }

        results["analyze_missingness"] = missingness
        
        return {
            "current_step": "analyze_missingness",
            "results": results,
        }
    
    def compute_aggregates_node(state: EDAState):
        """Compare the groups of each categorical column."""
        logger.info("Computing aggregates")
        return run_tool(state, "compute_aggregates", compute_aggregates)

    def analyze_relationships_node(state: EDAState):
        """Analyze relationships between variables."""
        logger.info("Analyzing relationships")
        return run_tool(state, "analyze_relationships", analyze_relationships)

    def analyze_time_patterns_node(state: EDAState):
        """Rows over time for each date column."""
        logger.info("Analyzing time patterns")
        return run_tool(state, "analyze_time_patterns", analyze_time_patterns)

    def extract_observations_node(state: EDAState):
        """Extract observations from the latest analysis results using LLM."""
        logger.info("Extracting observations")
        
        current_step = state.get("current_step", "")
        results = state.get("results", {})
        observations = state.get("observations", {})
        
        if model is None or not current_step or current_step not in results:
            return {"observations": observations}
        
        step_results = results.get(current_step, {})
        
        class ObservationOutput(BaseModel):
            observations: list[str] = Field(description="One observation, or two if the second is a separate finding; if nothing stands out, one saying so")
        
        observation_prompt = ChatPromptTemplate.from_messages([
            ("system", load_prompt("extract_observations_system.txt")),
            ("human", load_prompt("extract_observations_human.txt")),
        ])
        
        chain = observation_prompt | model.with_structured_output(ObservationOutput)
        response = chain.invoke({
            "step_name": current_step.replace("_", " ").title(),
            "results": str(step_results),
        })
        
        observations[current_step] = response.observations
        
        return {
            "observations": observations,
        }
    
    def synthesize_findings_node(state: EDAState):
        """Synthesize accumulated findings into summary and recommendations."""
        logger.info("Synthesizing findings")
        
        observations = state.get("observations", {})
        
        if model is None:
            return {
                "summary": "No LLM provided for synthesis",
                "recommendations": [],
            }
        
        class SynthesisOutput(BaseModel):
            summary: str = Field(description="A concise 2-3 sentence summary of key findings")
            recommendations: list[str] = Field(description="3-5 recommendations for next steps with the data, each tied to an observation")
        
        observations_text = format_observations(observations)

        synthesis_prompt = ChatPromptTemplate.from_messages([
            ("system", load_prompt("synthesize_findings_system.txt")),
            ("human", load_prompt("synthesize_findings_human.txt")),
        ])
        
        chain = synthesis_prompt | model.with_structured_output(SynthesisOutput)
        response = chain.invoke({"observations": observations_text})
        
        return {
            "summary": response.summary,
            "recommendations": response.recommendations,
        }
    
    workflow = StateGraph(EDAState)
    
    workflow.add_node("profile_dataset", profile_dataset_node)
    workflow.add_node("extract_observations_1", extract_observations_node)
    workflow.add_node("analyze_missingness", analyze_missingness_node)
    workflow.add_node("extract_observations_2", extract_observations_node)
    workflow.add_node("compute_aggregates", compute_aggregates_node)
    workflow.add_node("extract_observations_3", extract_observations_node)
    workflow.add_node("analyze_relationships", analyze_relationships_node)
    workflow.add_node("extract_observations_4", extract_observations_node)
    workflow.add_node("analyze_time_patterns", analyze_time_patterns_node)
    workflow.add_node("extract_observations_5", extract_observations_node)
    workflow.add_node("synthesize_findings", synthesize_findings_node)
    
    workflow.set_entry_point("profile_dataset")
    
    workflow.add_edge("profile_dataset", "extract_observations_1")
    workflow.add_edge("extract_observations_1", "analyze_missingness")
    workflow.add_edge("analyze_missingness", "extract_observations_2")
    workflow.add_edge("extract_observations_2", "compute_aggregates")
    workflow.add_edge("compute_aggregates", "extract_observations_3")
    workflow.add_edge("extract_observations_3", "analyze_relationships")
    workflow.add_edge("analyze_relationships", "extract_observations_4")
    workflow.add_edge("extract_observations_4", "analyze_time_patterns")
    workflow.add_edge("analyze_time_patterns", "extract_observations_5")
    workflow.add_edge("extract_observations_5", "synthesize_findings")
    workflow.add_edge("synthesize_findings", END)
    
    app = workflow.compile(checkpointer=checkpointer, name=WORKFLOW_NAME)
    
    return app
