import pandas as pd
import numpy as np
import re
from typing import Optional, List, Dict, Tuple
from datetime import datetime
from rapidfuzz import fuzz, process
import warnings
import logging

warnings.filterwarnings('ignore')

# ============================================================================
# LOGGING SETUP (Writes to agent_interactions.log)
# ============================================================================
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)

file_handler = logging.FileHandler('agent_interactions.log', encoding='utf-8')
file_handler.setLevel(logging.DEBUG)

formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

# ============================================================================
# STATE MANAGEMENT
# ============================================================================
class SessionState:
    def __init__(self):
        self.df: Optional[pd.DataFrame] = None
        self.original_df: Optional[pd.DataFrame] = None
        self.filename: str = ""
        self.upload_time: str = ""
        self.detected_issues: Dict[str, List[Dict]] = {"critical": [], "high": [], "medium":[], "low":[]}
        self.action_log: List[str] = []
        self.approved_fixes: List[Dict] =[]
        self.date_columns: List[str] =[]
        self.region_columns: List[str] =[]
        self.spend_columns: List[str] =[]
        self.kpi_columns: List[str] =[]
    
    def log_action(self, message: str, level: str = "info"):
        self.action_log.append(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")
        logger.info(f"ACTION: {message}")
    
    def add_issue(self, priority: str, category: str, description: str, details: Dict = None):
        self.detected_issues[priority].append({
            "category": category, "description": description, 
            "details": details or {}, "timestamp": datetime.now().isoformat()
        })
        logger.warning(f"ISSUE DETECTED[{priority.upper()}]: {category} - {description}")
        
    def save_dataframe_snapshot(self):
        if self.df is not None:
            self.original_df = self.df.copy()
            
    def rollback_dataframe(self):
        if self.original_df is not None:
            self.df = self.original_df.copy()

_state = SessionState()

def get_state() -> SessionState:
    return _state

def get_current_df() -> Optional[pd.DataFrame]:
    return get_state().df

# ============================================================================
# CORE DATA TOOLS
# ============================================================================
def load_data(filepath: str) -> str:
    """
    Loads a CSV or Excel file into the session state dataframe.
    This should only be called when a user explicitly uploads a new file.
    """
    state = get_state()
    try:
        state.__init__()
        if filepath.endswith('.csv'):
            state.df = pd.read_csv(filepath)
        elif filepath.endswith(('.xlsx', '.xls')):
            state.df = pd.read_excel(filepath)
        
        state.filename = filepath.split('/')[-1].split('\\')[-1]
        state.upload_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        state.save_dataframe_snapshot()
        
        auto_detect_column_types()
        return f"✅ Data loaded successfully! {state.df.shape[0]} rows × {state.df.shape[1]} columns."
    except Exception as e:
        return f"❌ Error loading file: {str(e)}"

def get_column_names() -> str:
    """
    Returns a list of all available columns and their data types in the loaded dataset.
    Use this to understand what data is available before running analysis.
    """
    state = get_state()
    if state.df is None: return "No data loaded."
    cols =[f"• {col} ({state.df[col].dtype})" for col in state.df.columns]
    return "**Available columns:**\n" + "\n".join(cols)

def auto_detect_column_types() -> str:
    """
    Automatically detects and categorizes columns into dates, regions, spend, and KPIs 
    based on their column names.
    """
    state = get_state()
    if state.df is None: return "No data loaded."
    
    state.date_columns =[c for c in state.df.columns if any(k in c.lower() for k in['date', 'week', 'time', 'day', 'month'])]
    state.region_columns =[c for c in state.df.columns if any(k in c.lower() for k in['region', 'market', 'country', 'geo'])]
    state.spend_columns =[c for c in state.df.columns if any(k in c.lower() for k in['spend', 'cost', 'budget', 'investment'])]
    state.kpi_columns =[c for c in state.df.columns if any(k in c.lower() for k in['sales', 'revenue', 'conversion', 'kpi'])]
    
    return f"Detected: Dates: {state.date_columns}, Regions: {state.region_columns}, Spend: {state.spend_columns}"

# ============================================================================
# MMM SPECIFIC VALIDATION TOOLS
# ============================================================================

def analyze_date_column(column_name: Optional[str] = None) -> str:
    """
    Analyzes dates, checks for mixed formats, detects missing dates (gaps), 
    and verifies the 3-year MMM longevity rule.
    """
    state = get_state()
    if state.df is None: return "No data loaded."
    if column_name is None:
        if not state.date_columns: return "No date column found."
        column_name = state.date_columns[0]

    raw_series = state.df[column_name].dropna().astype(str)
    
    # 1. Check for format inconsistencies BEFORE parsing
    has_letters = raw_series.str.contains('[a-zA-Z]').value_counts()
    has_slashes = raw_series.str.contains('/').value_counts()
    has_dashes = raw_series.str.contains('-').value_counts()
    
    format_issues =[]
    if len(has_letters) > 1: format_issues.append("Mix of text (e.g., 'Dec') and numbers.")
    if len(has_slashes) > 1 or len(has_dashes) > 1: format_issues.append("Mixed separators (slashes vs dashes).")
    
    if format_issues:
        state.add_issue("high", "Inconsistent Date Formats", f"Column '{column_name}' has mixed formats: {', '.join(format_issues)}")
        format_warning = f"⚠️ **WARNING: Inconsistent date formats detected!**\n- {', '.join(format_issues)}\nRecommend using `standardize_date_format` tool."
    else:
        format_warning = "✅ Date formats appear visually consistent."

    # 2. Parse and check gaps & longevity
    parsed_dates = pd.to_datetime(state.df[column_name], errors='coerce')
    sorted_dates = parsed_dates.sort_values().dropna()
    
    if len(sorted_dates) < 2: return "Not enough valid dates to analyze."
    
    diffs = sorted_dates.diff().dropna()
    mode_diff = diffs.mode()[0]
    
    expected_count = int((sorted_dates.max() - sorted_dates.min()) / mode_diff) + 1
    actual_count = len(sorted_dates.unique()) # Unique dates
    has_gaps = expected_count != actual_count
    
    if has_gaps:
        state.add_issue("critical", "Date Gaps", f"Missing {expected_count - actual_count} data points in '{column_name}'")

    # 3. MMM Longevity Check (3 years minimum)
    duration_days = (sorted_dates.max() - sorted_dates.min()).days
    years_of_data = duration_days / 365.25
    longevity_status = "✅ Sufficient"
    
    if years_of_data < 3.0:
        longevity_status = f"❌ INSUFFICIENT ({years_of_data:.1f} years)"
        state.add_issue("critical", "Insufficient Data History", f"MMM requires at least 3 years of data. Found only {years_of_data:.1f} years.")

    return f"""
**Date Analysis: '{column_name}'**
{format_warning}

**Periodicity:** {mode_diff.days} days
**Range:** {sorted_dates.min().date()} to {sorted_dates.max().date()}
**Longevity (3-Year Rule):** {longevity_status}
**Completeness:** {'❌ GAPS DETECTED' if has_gaps else '✅ Complete'}
{f'Missing {expected_count - actual_count} dates. Use `fix_date_gaps` to resolve.' if has_gaps else ''}
"""

def check_panel_balance(date_column: str, region_column: str) -> str:
    """
    Checks if all regions have the exact same number of date entries (Balanced Panel).
    Crucial for MMM panel data validation.
    """
    state = get_state()
    if state.df is None: return "No data loaded."
    if date_column not in state.df.columns or region_column not in state.df.columns:
        return "Invalid columns provided."

    counts = state.df.groupby(region_column)[date_column].nunique()
    min_dates = counts.min()
    max_dates = counts.max()
    
    if min_dates == max_dates:
        return f"✅ **Panel Data is Balanced.** All {len(counts)} regions have exactly {min_dates} unique dates."
    
    imbalanced_regions = counts[counts != max_dates].to_dict()
    state.add_issue("high", "Imbalanced Panel Data", f"Regions do not have the same number of dates. Max: {max_dates}, Min: {min_dates}")
    
    return f"""
⚠️ **WARNING: Imbalanced Panel Data Detected!**
For MMM, panel data should ideally be balanced. 
- Maximum dates in a region: {max_dates}
- Regions with missing dates:
{chr(10).join([f"  • {reg}: {cnt} dates" for reg, cnt in imbalanced_regions.items()])}
"""

def check_and_standardize_currency(column_name: str, action: str = "check") -> str:
    """
    Detects currency symbols ($, €, £) or commas in spend columns.
    Set action='check' to just look for them, or action='standardize' to strip them to pure floats.
    """
    state = get_state()
    if state.df is None or column_name not in state.df.columns: return "Invalid column."
    
    series = state.df[column_name]
    
    if pd.api.types.is_numeric_dtype(series):
        return f"✅ Column '{column_name}' is already purely numeric."
        
    # Check for symbols
    series_str = series.dropna().astype(str)
    has_dollar = series_str.str.contains(r'\$').any()
    has_euro = series_str.str.contains(r'€').any()
    has_pound = series_str.str.contains(r'£').any()
    has_comma = series_str.str.contains(r',').any()
    
    symbols_found =[]
    if has_dollar: symbols_found.append("$")
    if has_euro: symbols_found.append("€")
    if has_pound: symbols_found.append("£")
    
    if action == "check":
        if symbols_found or has_comma:
            state.add_issue("medium", "Currency Formatting", f"Column '{column_name}' contains text/symbols: {', '.join(symbols_found)}")
            return f"⚠️ **Formatting Found in '{column_name}':** Contains symbols ({', '.join(symbols_found)}) or commas. This will break MMM models. Use action='standardize' to clean it."
        return f"Column '{column_name}' appears clean but is stored as text."
        
    elif action == "standardize":
        state.save_dataframe_snapshot()
        try:
            # Strip everything except numbers, decimals, and minus signs
            cleaned = series_str.replace(r'[^\d.-]', '', regex=True)
            state.df[column_name] = pd.to_numeric(cleaned, errors='coerce')
            state.log_action(f"Standardized currency formatting in '{column_name}'")
            return f"✅ Successfully stripped symbols and converted '{column_name}' to numeric float."
        except Exception as e:
            state.rollback_dataframe()
            return f"❌ Failed to standardize currency: {e}"

# ============================================================================
# FIXING TOOLS
# ============================================================================

def standardize_date_format(column_name: str) -> str:
    """
    Standardizes inconsistent date formats in a column to a clean YYYY-MM-DD format.
    """
    state = get_state()
    if state.df is None or column_name not in state.df.columns: return "Invalid column."
    state.save_dataframe_snapshot()
    try:
        parsed = pd.to_datetime(state.df[column_name], errors='coerce')
        state.df[column_name] = parsed.dt.strftime('%Y-%m-%d')
        state.log_action(f"Standardized date format in '{column_name}'")
        return f"✅ Successfully standardized '{column_name}' to YYYY-MM-DD format."
    except Exception as e:
        return f"❌ Failed to standardize dates: {e}"

def fix_date_gaps(column_name: str, frequency: str = 'W') -> str:
    """
    Injects missing rows for date gaps. 
    frequency can be 'D' (Daily), 'W' (Weekly), 'MS' (Monthly).
    """
    state = get_state()
    if state.df is None or column_name not in state.df.columns: return "Invalid column."
    state.save_dataframe_snapshot()
    try:
        state.df[column_name] = pd.to_datetime(state.df[column_name])
        min_date, max_date = state.df[column_name].min(), state.df[column_name].max()
        full_range = pd.date_range(start=min_date, end=max_date, freq=frequency)
        
        state.df.set_index(column_name, inplace=True)
        if state.df.index.duplicated().any():
            state.rollback_dataframe()
            return "❌ Cannot fix gaps automatically because there are duplicate dates (Panel Data). Please fix panel balance first."
            
        state.df = state.df.reindex(full_range)
        state.df.index.name = column_name
        state.df.reset_index(inplace=True)
        
        rows_added = len(state.df) - len(state.original_df)
        state.log_action(f"Fixed date gaps in '{column_name}', added {rows_added} rows.")
        return f"✅ Successfully injected {rows_added} missing date rows. Other columns are now NULL for these rows."
    except Exception as e:
        state.rollback_dataframe()
        return f"❌ Failed to fix date gaps: {e}"

def check_null_values(column_name: Optional[str] = None) -> str:
    """
    Checks for missing (null) values in a specific column or across the entire dataset.
    """
    state = get_state()
    if state.df is None: return "No data loaded."
    nulls = state.df.isnull().sum()
    nulls = nulls[nulls > 0]
    if len(nulls) == 0: return "✅ No null values found."
    return "**Null Values:**\n" + "\n".join([f"• {col}: {count} nulls" for col, count in nulls.items()])

def fix_null_values(column_name: str, strategy: str) -> str:
    """
    Fixes null values in a column using a specified strategy.
    Valid strategies: 'drop', 'forward_fill', 'zero', 'mean'.
    """
    state = get_state()
    if state.df is None or column_name not in state.df.columns: return "Invalid column."
    state.save_dataframe_snapshot()
    
    if strategy == 'drop': state.df.dropna(subset=[column_name], inplace=True)
    elif strategy == 'forward_fill': state.df[column_name].fillna(method='ffill', inplace=True)
    elif strategy == 'zero': state.df[column_name].fillna(0, inplace=True)
    elif strategy == 'mean': state.df[column_name].fillna(state.df[column_name].mean(), inplace=True)
    else: return "Unknown strategy. Use: drop, forward_fill, zero, mean."
    
    state.log_action(f"Fixed nulls in '{column_name}' using {strategy}")
    return f"✅ Fixed nulls in '{column_name}' using {strategy}."

def generate_sign_off_report() -> str:
    """
    Generates a comprehensive markdown report summarizing the data shape, 
    detected issues, action log, and final validation status.
    """
    state = get_state()
    if state.df is None: return "No data loaded."
    
    report =[
        "# 📊 MMM DATA SIGN-OFF REPORT",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**File:** {state.filename}",
        f"**Shape:** {state.df.shape[0]} rows × {state.df.shape[1]} columns",
        "\n## 🔍 Issues Detected"
    ]
    
    for priority in["critical", "high", "medium", "low"]:
        issues = state.detected_issues[priority]
        if issues:
            report.append(f"\n### {priority.upper()} Priority")
            for i, issue in enumerate(issues, 1):
                report.append(f"{i}. **{issue['category']}**: {issue['description']}")
                
    if not any(state.detected_issues.values()):
        report.append("\n✅ No issues detected during validation.")
        
    report.append("\n## 📋 Action Log")
    for log in state.action_log: report.append(f"- {log}")
    
    report.append("\n## ✍️ Status: " + ("❌ NOT READY" if state.detected_issues["critical"] else "⚠️ NEEDS REVIEW" if state.detected_issues["high"] else "✅ VALIDATED & READY"))
    return "\n".join(report)


llm_tools_list = [
    get_column_names, 
    auto_detect_column_types,
    analyze_date_column, 
    check_panel_balance, 
    check_and_standardize_currency, 
    standardize_date_format, 
    fix_date_gaps, 
    check_null_values, 
    fix_null_values, 
    generate_sign_off_report
]

# Tool Registry
tools_list =[
    load_data, get_column_names, auto_detect_column_types,
    analyze_date_column, check_panel_balance, check_and_standardize_currency, 
    standardize_date_format, fix_date_gaps, check_null_values, fix_null_values, 
    generate_sign_off_report
]