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


MAX_CATEGORIES = 20  # a categorical column with more distinct values is not grouped on
PLACEHOLDERS = {"unknown", "error", "missing", "undefined", "none", "-", "?"}  # compared lowercase, stripped
STRONG = 0.8        # rule of thumb: |r| or eta at or above this counts as a strong relationship
TOP_GROUPS = 10      # most groups shown per category in aggregates, largest first; the rest as "other"
STANDOUT_RATIO = 5   # rule of thumb, not a test: top value with 5x the rows of the next is reported
NEAR_UNIQUE = 0.95   # rule of thumb: a column with this share of distinct values is treated as ID-like
MIN_DATE_SHARE = 0.95  # a text column is a date column when this share of its values parse as dates
TOP_VALUES = 10      # most frequent values shown per categorical column in the profile
TOP_DATES = 5        # most frequent dates shown per date column in the profile
SPIKE_RATIO = 3      # rule of thumb: a day with 3x the rows of a typical day is a spike
TOP_SPIKES = 5       # most spike days reported per date column, largest first
MIN_TREND_MONTHS = 3  # fewer months with data than this: no trend
TOP_MISSING_DAYS = 10  # most days without data listed per date column, earliest first


def column_role(values: pd.Series) -> str:
    """Rule-based role of a column, first match wins: constant, date, id, numeric, categorical, text."""
    values = values.dropna()
    distinct = values.nunique()
    is_text = not pd.api.types.is_numeric_dtype(values)
    whole_numbers = not (pd.api.types.is_float_dtype(values) and (values % 1 != 0).any())

    if distinct <= 1:
        return "constant"
    # ISO dates only (2023-09-08, with or without a time); other formats count as text
    if is_text and pd.to_datetime(values, errors="coerce", format="ISO8601").notna().mean() >= MIN_DATE_SHARE:
        return "date"
    if whole_numbers and distinct >= NEAR_UNIQUE * len(values):
        return "id"
    if not is_text:
        return "numeric"
    if distinct <= MAX_CATEGORIES:
        return "categorical"
    return "text"


def value_shares(values: pd.Series, top: int) -> dict:
    """Most frequent values as 'count (share of all rows)'."""
    counts = values.value_counts().head(top)
    return {str(value): f"{count} ({count / len(values):.1%})" for value, count in counts.items()}


def low_cardinality_columns(df: pd.DataFrame) -> list[str]:
    """Categorical columns worth grouping on: 2 to MAX_CATEGORIES distinct values."""
    categorical = df.select_dtypes(include=["object", "category"]).columns
    return [col for col in categorical if 2 <= df[col].nunique() <= MAX_CATEGORIES]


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
    
    def profile_dataset_node(state: EDAState):
        """Generate dataset profile with basic statistics."""
        logger.info("Profiling dataset")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})
        
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

        # Each text column summarised by its role, not by dtype alone
        roles = {col: column_role(df[col]) for col in df.columns}
        text_summary = {}
        for col in categorical_cols:
            values = df[col]
            if roles[col] == "categorical":
                text_summary[col] = value_shares(values, TOP_VALUES)
            elif roles[col] == "date":
                dates = pd.to_datetime(values, errors="coerce", format="ISO8601")
                text_summary[col] = {
                    "first": str(dates.min().date()),
                    "last": str(dates.max().date()),
                    "most_frequent": value_shares(values, TOP_DATES),
                }
            else:  # id, text or constant: values themselves say little
                distinct = values.nunique()
                text_summary[col] = f"{distinct} distinct values ({distinct / len(values):.1%} of rows)"

        profile = {
            "shape": {"rows": len(df), "columns": len(df.columns)},
            "columns": df.columns.tolist(),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "column_roles": roles,
            "numeric_columns": numeric_cols,
            "categorical_columns": categorical_cols,
            "numeric_summary": (
                df[numeric_cols].describe().to_dict() if numeric_cols else {}
            ),
            "categorical_summary": text_summary,
        }
        
        results["profile_dataset"] = profile
        
        return {
            "current_step": "profile_dataset",
            "results": results,
        }
    
    def analyze_missingness_node(state: EDAState):
        """Analyze missing values in the dataset."""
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
            "note": "placeholder_values: text values that usually stand for a missing value "
                    f"({', '.join(sorted(PLACEHOLDERS))}), not counted in missing_count",
        }

        results["analyze_missingness"] = missingness
        
        return {
            "current_step": "analyze_missingness",
            "results": results,
        }
    
    def compute_aggregates_node(state: EDAState):
        """Compute group-by aggregates on key columns.

        Per category group: rows, share of all rows, and each numeric
        column's share of that column's total, largest groups first.
        Standout values: a column's most common value far outnumbering the next.
        Duplicates: exact duplicate rows, and ID-like columns with or without repeats.
        """
        logger.info("Computing aggregates")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})

        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        totals = df[numeric_cols].sum()

        by_category = {}
        for cat in low_cardinality_columns(df):
            grouped = df.groupby(cat, dropna=False)  # missing values kept as their own group
            table = grouped[numeric_cols].sum()
            table.insert(0, "rows", grouped.size())
            table = table.sort_values("rows", ascending=False)

            by_group = {}
            for group, row in table.head(TOP_GROUPS).iterrows():
                parts = [f"rows {int(row['rows'])} ({row['rows'] / len(df):.1%})"]
                for num in numeric_cols:
                    parts.append(f"{num} {row[num] / totals[num]:.1%} of sum")
                label = "(missing)" if pd.isna(group) else str(group)
                by_group[label] = ", ".join(parts)

            rest = table.iloc[TOP_GROUPS:]
            if len(rest) > 0:
                rows = int(rest["rows"].sum())
                by_group[f"other ({len(rest)} groups)"] = f"rows {rows} ({rows / len(df):.1%})"

            by_category[cat] = by_group

        # Columns whose most common value far outnumbers the next one
        standout_values = {}
        for col in df.columns:
            counts = df[col].value_counts()  # missing values left out: the missingness step reports them
            if len(counts) < 2:
                continue
            top, next_ = counts.iloc[0], counts.iloc[1]
            ratio = top / next_
            if ratio >= STANDOUT_RATIO:
                standout_values[col] = (
                    f"value {counts.index[0]} rows {top} ({top / len(df):.1%}), "
                    f"next value rows {next_} ({next_ / len(df):.1%}), {ratio:.1f}x"
                )

        # Duplicates: exact duplicate rows, and ID-like columns (text or whole numbers;
        # columns with decimals are skipped because measurements are often all distinct.
        # pandas reads whole numbers with gaps as float, so dtype alone is not enough)
        duplicate_rows = int(df.duplicated().sum())
        unique_per_row = []
        near_unique = {}
        for col in df.columns:
            values = df[col].dropna()
            if pd.api.types.is_float_dtype(values) and (values % 1 != 0).any():
                continue
            repeats = int(values.duplicated().sum())
            if values.nunique() == len(df):  # every row filled and distinct
                unique_per_row.append(col)
            elif repeats > 0 and values.nunique() >= NEAR_UNIQUE * len(values):  # among non-missing values
                near_unique[col] = f"rows repeating an earlier value: {repeats}"

        results["compute_aggregates"] = {
            "by_category": by_category,
            "standout_values": standout_values,
            "duplicates": {
                "exact_duplicate_rows": f"{duplicate_rows} ({duplicate_rows / len(df):.1%})",
                "unique_per_row_columns": unique_per_row,
                "near_unique_columns": near_unique,
            },
            "note": (
                "'% of sum': the group's share of the column's total; "
                "meaningful for amounts and counts, not for prices, rates or ages. "
                f"standout_values: top value has at least {STANDOUT_RATIO}x the rows of the next; "
                "a default or fill value, or a real peak, to check. "
                "unique_per_row_columns: possible IDs; "
                f"near_unique_columns: at least {NEAR_UNIQUE:.0%} distinct, so repeats may be duplicated IDs"
            ),
        }

        return {
            "current_step": "compute_aggregates",
            "results": results,
        }

    def analyze_relationships_node(state: EDAState):
        """Analyze relationships between variables.

        Only strong relationships are kept (STRONG):
        numeric pairs by Pearson correlation r, and category by numeric by
        eta (the correlation ratio, on the same 0 to 1 scale as |r|).
        """
        logger.info("Analyzing relationships")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})

        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

        # Numeric pairs: correlation matrix, keep |r| >= STRONG
        strong_pairs = []
        corr = df[numeric_cols].corr()
        for a, b in combinations(numeric_cols, 2):
            r = round(float(corr.loc[a, b]), 3)  # NaN when a column is constant, never kept
            if abs(r) >= STRONG:
                strong_pairs.append({"columns": [a, b], "pearson_r": r})

        # Category by numeric: eta = sqrt(between-group / total variance), keep eta >= STRONG
        strong_links = []
        for cat in low_cardinality_columns(df):
            for num in numeric_cols:
                data = df[[cat, num]].dropna()
                if data[num].nunique() < 2:  # a constant column has no variance to explain
                    continue

                values = data[num]
                grand_mean = values.mean()
                total_ss = ((values - grand_mean) ** 2).sum()

                grouped = data.groupby(cat)[num]
                between_ss = (grouped.count() * (grouped.mean() - grand_mean) ** 2).sum()
                eta = round(float(between_ss / total_ss) ** 0.5, 3)
                if eta >= STRONG:
                    strong_links.append({"category": cat, "numeric": num, "eta": eta})

        results["analyze_relationships"] = {
            "strong_correlations": strong_pairs,
            "strong_category_links": strong_links,
            "note": f"Only relationships with |r| or eta >= {STRONG} are listed. "
                    "r: Pearson correlation of two numeric columns (-1 to 1). "
                    "eta: how strongly a category determines a numeric column (0 to 1).",
        }

        return {
            "current_step": "analyze_relationships",
            "results": results,
        }

    def analyze_time_patterns_node(state: EDAState):
        """Rows over time for each date column: day coverage, spike days, rows per month, trend.

        Coverage: data is expected every day in the range, so days without rows
        are reported (business rules such as closed days are not known here).
        Trend: rows per day with data, by month, so gaps and partial months do
        not look like a decline; spike days are left out.
        """
        logger.info("Analyzing time patterns")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})

        date_columns = {}
        for col in df.columns:
            if column_role(df[col]) != "date":
                continue
            dates = pd.to_datetime(df[col], errors="coerce", format="ISO8601")
            days = dates.dropna().dt.normalize()
            first, last = days.min(), days.max()

            # Rows per day, every day in the range (0 = no data that day)
            per_day = days.value_counts().reindex(pd.date_range(first, last), fill_value=0)
            covered = per_day[per_day > 0]
            missing = per_day[per_day == 0].index

            typical_day = covered.median()
            spikes = covered[covered >= SPIKE_RATIO * typical_day].sort_values(ascending=False)
            spike_days = {}
            for day, count in spikes.head(TOP_SPIKES).items():
                spike_days[str(day.date())] = f"{count} rows ({count / len(df):.1%}), {count / typical_day:.0f}x a typical day"

            # Per month: rows, and how many of its days have data
            month_of = per_day.index.to_period("M")
            rows_per_month = per_day.groupby(month_of).sum()
            covered_per_month = (per_day > 0).groupby(month_of).sum()
            days_per_month = per_day.groupby(month_of).size()  # first and last month may be partial
            by_month = {}
            for month in rows_per_month.index:
                by_month[str(month)] = (f"{rows_per_month[month]} rows, "
                                        f"{covered_per_month[month]} of {days_per_month[month]} days with data")

            # Trend: rows per day with data, by month, spike days left out
            quiet = covered.drop(spikes.index)
            per_covered_day = quiet.groupby(quiet.index.to_period("M")).mean()
            if len(per_covered_day) >= MIN_TREND_MONTHS:
                month_number = pd.Series(range(len(per_covered_day)), index=per_covered_day.index)
                slope = month_number.cov(per_covered_day) / month_number.var()  # least-squares line
                trend = f"{slope / per_covered_day.mean():+.1%} per month in rows per day with data"
            else:
                trend = f"not computed: fewer than {MIN_TREND_MONTHS} months with data"

            date_columns[col] = {
                "first": str(first.date()),
                "last": str(last.date()),
                "rows_without_valid_date": f"{dates.isna().sum()} ({dates.isna().mean():.1%})",
                "days_with_data": f"{len(covered)} of {len(per_day)} ({len(covered) / len(per_day):.1%})",
                "days_without_data": [str(day.date()) for day in missing[:TOP_MISSING_DAYS]],
                "spike_days": spike_days,
                "rows_per_month": by_month,
                "trend": trend,
            }

        results["analyze_time_patterns"] = {
            "date_columns": date_columns,
            "note": "Data is expected every day between first and last date; "
                    f"days_without_data lists up to {TOP_MISSING_DAYS}. "
                    f"spike day: at least {SPIKE_RATIO}x the median rows of days with data. "
                    "trend: straight-line slope of rows per day with data, by month, spike days left out.",
        }

        return {
            "current_step": "analyze_time_patterns",
            "results": results,
        }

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
            observations: list[str] = Field(description="1-2 concise observations about the data, each with its evidence; a second only if it is a separate finding")
        
        observation_prompt = ChatPromptTemplate.from_messages([
            ("system", load_prompt("extract_observations_system.txt")),
            ("human", load_prompt("extract_observations_human.txt")),
        ])
        
        # Observations from earlier steps of this run, so this step builds on them
        previous = {step: obs for step, obs in observations.items() if step != current_step}

        chain = observation_prompt | model.with_structured_output(ObservationOutput)
        response = chain.invoke({
            "step_name": current_step.replace("_", " ").title(),
            "results": str(step_results),
            "previous_observations": format_observations(previous) or "None yet: this is the first step.",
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
