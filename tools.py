"""
MMM Data Sign-Off Tools - Fixed Version
- Handles missing columns gracefully
- Better error handling
- Comprehensive logging
"""

import pandas as pd
import numpy as np
import re
from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime
from collections import Counter
from rapidfuzz import fuzz, process
import warnings
import logging

warnings.filterwarnings('ignore')

# ============================================================================
# LOGGING SETUP
# ============================================================================

# Create logger for this module
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# Create console handler with formatting
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)

# Create formatter
formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)
console_handler.setFormatter(formatter)

# Add handler to logger
logger.addHandler(console_handler)


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def safe_parse_dates(series: pd.Series) -> Tuple[pd.Series, int]:
    """Safely parse dates and return parsed series + error count"""
    logger.debug(f"Attempting to parse {len(series)} date values")
    parsed = pd.to_datetime(series, errors='coerce')
    errors = parsed.isnull().sum() - series.isnull().sum()
    logger.debug(f"Date parsing complete: {errors} parse errors found")
    return parsed, errors


def detect_outliers_iqr(series: pd.Series, multiplier: float = 1.5) -> pd.Series:
    """Detect outliers using IQR method"""
    logger.debug(f"Running IQR outlier detection with multiplier={multiplier}")
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    outliers = (series < lower_bound) | (series > upper_bound)
    logger.debug(f"IQR bounds: [{lower_bound:.2f}, {upper_bound:.2f}], found {outliers.sum()} outliers")
    return outliers


def detect_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """Detect outliers using Z-score method"""
    logger.debug(f"Running Z-score outlier detection with threshold={threshold}")
    z_scores = np.abs((series - series.mean()) / series.std())
    outliers = z_scores > threshold
    logger.debug(f"Found {outliers.sum()} outliers using Z-score method")
    return outliers


# ============================================================================
# STATE MANAGEMENT
# ============================================================================

class SessionState:
    """
    EXPLANATION FOR BEGINNERS:
    This class is like a "memory" for our agent. It stores everything about
    the current session:
    - The data (df = dataframe)
    - What issues we found
    - What fixes we applied
    - Which columns are dates, regions, etc.
    
    Think of it like a notebook where we write down everything as we work.
    """
    
    def __init__(self):
        logger.info("Initializing new SessionState")
        
        # The actual data
        self.df: Optional[pd.DataFrame] = None
        self.original_df: Optional[pd.DataFrame] = None
        self.filename: str = ""
        self.upload_time: str = ""
        
        # Analysis Results - organized by priority
        self.detected_issues: Dict[str, List[Dict]] = {
            "critical": [],
            "high": [],
            "medium": [],
            "low": []
        }
        
        # Action Tracking
        self.action_log: List[str] = []
        self.pending_fixes: List[Dict] = []
        self.approved_fixes: List[Dict] = []
        self.rejected_fixes: List[Dict] = []
        
        # Column identification (these may be empty if columns not found!)
        self.date_columns: List[str] = []
        self.region_columns: List[str] = []
        self.spend_columns: List[str] = []
        self.kpi_columns: List[str] = []
        
        logger.info("SessionState initialized successfully")
    
    def log_action(self, message: str, level: str = "info"):
        """
        EXPLANATION:
        This records every action we take. It's like keeping a diary
        of what we did to the data.
        """
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] {message}"
        self.action_log.append(log_entry)
        
        # Also log to console with appropriate level
        if level == "debug":
            logger.debug(message)
        elif level == "warning":
            logger.warning(message)
        elif level == "error":
            logger.error(message)
        else:
            logger.info(message)
    
    def add_issue(self, priority: str, category: str, description: str, details: Dict = None):
        """
        EXPLANATION:
        When we find a problem, we add it here. We organize problems
        by priority: critical (must fix), high (should fix), 
        medium (nice to fix), low (optional).
        """
        issue = {
            "category": category,
            "description": description,
            "details": details or {},
            "timestamp": datetime.now().isoformat()
        }
        self.detected_issues[priority].append(issue)
        logger.info(f"Added {priority} priority issue: {category} - {description}")
    
    def save_dataframe_snapshot(self):
        """Save current dataframe state for potential rollback"""
        if self.df is not None:
            self.original_df = self.df.copy()
            logger.debug("Saved dataframe snapshot for rollback capability")
    
    def rollback_dataframe(self):
        """Restore dataframe to previous state"""
        if self.original_df is not None:
            self.df = self.original_df.copy()
            self.log_action("Rolled back to previous dataframe state", "warning")
            logger.warning("Dataframe rolled back to previous state")
            return "Dataframe rolled back successfully"
        logger.warning("Rollback requested but no previous state available")
        return "No previous state to rollback to"


# Global state instance (in production, this would be session-based)
_state = SessionState()


def get_state() -> SessionState:
    """Get current session state"""
    return _state


# ============================================================================
# CORE DATA TOOLS
# ============================================================================

def load_data(filepath: str) -> str:
    """
    EXPLANATION FOR BEGINNERS:
    This function does the first step: loading your data file.
    
    What it does:
    1. Reads your CSV or Excel file
    2. Stores it in memory
    3. Tries to automatically detect what type each column is
    4. Returns a summary of what it found
    
    Think of it like opening a file in Excel - we're doing the same thing
    but programmatically.
    """
    state = get_state()
    logger.info(f"=" * 60)
    logger.info(f"STARTING DATA LOAD: {filepath}")
    logger.info(f"=" * 60)
    
    try:
        # Reset state for new file
        logger.debug("Resetting session state for new file")
        state.__init__()
        
        # Load file based on extension
        logger.info(f"Reading file: {filepath}")
        if filepath.endswith('.csv'):
            logger.debug("Detected CSV file, using pd.read_csv()")
            state.df = pd.read_csv(filepath)
        elif filepath.endswith(('.xlsx', '.xls')):
            logger.debug("Detected Excel file, using pd.read_excel()")
            state.df = pd.read_excel(filepath)
        else:
            error_msg = f"Unsupported file format: {filepath}"
            logger.error(error_msg)
            return f"Error: {error_msg}. Please upload CSV or Excel file."
        
        # Store metadata
        state.filename = filepath.split('/')[-1].split('\\')[-1]  # Handle both Unix and Windows paths
        state.upload_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        state.save_dataframe_snapshot()
        
        rows, cols = state.df.shape
        logger.info(f"✅ File loaded successfully: {rows} rows × {cols} columns")
        
        # Log column names
        logger.debug(f"Column names: {list(state.df.columns)}")
        
        # Basic info
        state.log_action(f"Loaded {state.filename} with {rows} rows and {cols} columns")
        
        # Auto-detect column types
        logger.info("Starting automatic column type detection...")
        auto_detect_column_types()
        
        result = f"""
✅ **Data loaded successfully!**

**File:** {state.filename}
**Shape:** {rows} rows × {cols} columns
**Upload Time:** {state.upload_time}

**Columns:** {', '.join(state.df.columns.tolist())}

**Auto-detected column types:**
- 📅 Date columns: {', '.join(state.date_columns) if state.date_columns else '❌ None found'}
- 🌍 Region columns: {', '.join(state.region_columns) if state.region_columns else '❌ None found'}
- 💰 Spend columns: {', '.join(state.spend_columns) if state.spend_columns else '❌ None found'}
- 📊 KPI columns: {', '.join(state.kpi_columns) if state.kpi_columns else '❌ None found'}

Ready to analyze! You can ask me:
- "What's the data periodicity?" (if date column exists)
- "What are the regions?" (if region column exists)
- "Check for null values"
- "Show me a summary of the data"
- Or just ask any question about your data!
"""
        logger.info("Data load complete!")
        return result.strip()
        
    except Exception as e:
        error_msg = f"Error loading file: {str(e)}"
        logger.error(error_msg, exc_info=True)
        return f"❌ {error_msg}"


def get_column_names() -> str:
    """
    EXPLANATION:
    This is a simple function that lists all your columns.
    Like looking at the column headers in Excel.
    """
    state = get_state()
    logger.info("Getting column names")
    
    if state.df is None:
        logger.warning("get_column_names called but no data loaded")
        return "No data loaded. Please upload a file first."
    
    cols_info = []
    for col in state.df.columns:
        dtype = str(state.df[col].dtype)
        null_count = state.df[col].isnull().sum()
        null_pct = (null_count / len(state.df)) * 100
        
        cols_info.append(
            f"  • **{col}** ({dtype}) - {null_count} nulls ({null_pct:.1f}%)"
        )
    
    logger.debug(f"Returning info for {len(state.df.columns)} columns")
    return f"**Available columns ({len(state.df.columns)}):**\n" + "\n".join(cols_info)


def get_data_summary() -> str:
    """
    EXPLANATION:
    This gives you an overview of your data - like the summary
    statistics you'd see in Excel's "Describe" function.
    """
    state = get_state()
    logger.info("Generating data summary")
    
    if state.df is None:
        logger.warning("get_data_summary called but no data loaded")
        return "No data loaded."
    
    rows, cols = state.df.shape
    logger.debug(f"Data shape: {rows} rows × {cols} columns")
    
    summary = f"""
**Data Summary:**

**Shape:** {rows} rows × {cols} columns
**Memory Usage:** {state.df.memory_usage(deep=True).sum() / 1024**2:.2f} MB

**Missing Values:**
{state.df.isnull().sum().to_string()}

**Numeric Columns Summary:**
{state.df.describe().to_string()}
"""
    
    logger.info("Data summary generated successfully")
    return summary


# ============================================================================
# AUTO-DETECTION TOOLS
# ============================================================================

def auto_detect_column_types() -> str:
    """
    EXPLANATION FOR BEGINNERS:
    This is like a detective that looks at your column names and tries
    to figure out what type of data each column contains.
    
    It looks for keywords like:
    - "date", "week" → probably a date column
    - "region", "country" → probably a region column
    - "spend", "cost" → probably a spend column
    - "sales", "revenue" → probably a KPI column
    
    It's not perfect, but it gets it right most of the time!
    """
    state = get_state()
    logger.info("🔍 Starting column type auto-detection...")
    
    if state.df is None:
        logger.warning("auto_detect_column_types called but no data loaded")
        return "No data loaded."
    
    # Keyword patterns for each column type
    date_keywords = ['date', 'week', 'period', 'time', 'day', 'month', 'year', 'dt']
    region_keywords = ['region', 'market', 'country', 'geo', 'territory', 'location', 'area']
    spend_keywords = ['spend', 'investment', 'cost', 'budget', 'expense']
    kpi_keywords = ['sales', 'revenue', 'conversion', 'impression', 'click', 'roi', 'roas']
    
    # Reset column lists
    state.date_columns = []
    state.region_columns = []
    state.spend_columns = []
    state.kpi_columns = []
    
    logger.debug(f"Analyzing {len(state.df.columns)} columns...")
    
    for col in state.df.columns:
        col_lower = col.lower()
        logger.debug(f"Analyzing column: '{col}'")
        
        # Check for date columns
        if any(keyword in col_lower for keyword in date_keywords):
            logger.debug(f"  → Matched date keyword in '{col}'")
            # Try to parse as date
            try:
                parsed, errors = safe_parse_dates(state.df[col])
                if errors < len(state.df) * 0.1:  # Less than 10% parse errors
                    state.date_columns.append(col)
                    logger.info(f"  ✅ Identified as DATE column: '{col}'")
                    continue
                else:
                    logger.debug(f"  ❌ Too many parse errors ({errors}) for '{col}'")
            except Exception as e:
                logger.debug(f"  ❌ Failed to parse '{col}' as date: {e}")
        
        # Check for region columns
        if any(keyword in col_lower for keyword in region_keywords):
            logger.debug(f"  → Matched region keyword in '{col}'")
            if state.df[col].dtype == 'object' or state.df[col].nunique() < len(state.df) * 0.5:
                state.region_columns.append(col)
                logger.info(f"  ✅ Identified as REGION column: '{col}'")
                continue
        
        # Check for spend columns
        if any(keyword in col_lower for keyword in spend_keywords):
            logger.debug(f"  → Matched spend keyword in '{col}'")
            if pd.api.types.is_numeric_dtype(state.df[col]):
                state.spend_columns.append(col)
                logger.info(f"  ✅ Identified as SPEND column: '{col}'")
                continue
        
        # Check for KPI columns
        if any(keyword in col_lower for keyword in kpi_keywords):
            logger.debug(f"  → Matched KPI keyword in '{col}'")
            if pd.api.types.is_numeric_dtype(state.df[col]):
                state.kpi_columns.append(col)
                logger.info(f"  ✅ Identified as KPI column: '{col}'")
    
    # Log summary
    logger.info(f"📊 Auto-detection complete:")
    logger.info(f"  - Date columns: {len(state.date_columns)} → {state.date_columns}")
    logger.info(f"  - Region columns: {len(state.region_columns)} → {state.region_columns}")
    logger.info(f"  - Spend columns: {len(state.spend_columns)} → {state.spend_columns}")
    logger.info(f"  - KPI columns: {len(state.kpi_columns)} → {state.kpi_columns}")
    
    state.log_action(f"Auto-detected column types: {len(state.date_columns)} date, "
                    f"{len(state.region_columns)} region, {len(state.spend_columns)} spend, "
                    f"{len(state.kpi_columns)} KPI columns")
    
    return f"""
**Column Type Detection:**
- 📅 Date columns ({len(state.date_columns)}): {', '.join(state.date_columns) or '❌ None found'}
- 🌍 Region columns ({len(state.region_columns)}): {', '.join(state.region_columns) or '❌ None found'}
- 💰 Spend columns ({len(state.spend_columns)}): {', '.join(state.spend_columns) or '❌ None found'}
- 📊 KPI columns ({len(state.kpi_columns)}): {', '.join(state.kpi_columns) or '❌ None found'}
"""


# ============================================================================
# DATE ANALYSIS TOOLS - WITH BETTER ERROR HANDLING
# ============================================================================

def analyze_date_column(column_name: Optional[str] = None) -> str:
    """
    EXPLANATION FOR BEGINNERS:
    This function looks at your date column and figures out:
    1. Is the data daily, weekly, or monthly?
    2. Are there any missing dates (gaps)?
    3. What's the date range?
    
    FIXED: Now works even if no column name is provided!
    It will automatically use the first detected date column.
    """
    state = get_state()
    logger.info(f"🔍 Starting date column analysis (column_name={column_name})")
    
    if state.df is None:
        logger.warning("analyze_date_column called but no data loaded")
        return "No data loaded."
    
    # AUTO-SELECT DATE COLUMN IF NOT PROVIDED
    if column_name is None:
        logger.debug("No column name provided, attempting auto-selection")
        if not state.date_columns:
            logger.warning("No date columns detected in dataset")
            return "❌ No date column found in the dataset. Please specify a column name, or the data may not have a recognizable date column."
        
        column_name = state.date_columns[0]
        logger.info(f"✅ Auto-selected date column: '{column_name}'")
    
    if column_name not in state.df.columns:
        logger.error(f"Column '{column_name}' not found")
        return f"❌ Column '{column_name}' not found. Available columns: {', '.join(state.df.columns)}"
    
    logger.debug(f"Analyzing column '{column_name}' with {len(state.df)} rows")
    
    # Parse dates
    parsed_dates, parse_errors = safe_parse_dates(state.df[column_name])
    
    if parse_errors > 0:
        logger.warning(f"Found {parse_errors} date parsing errors")
        state.add_issue(
            "critical",
            "Date Format",
            f"Column '{column_name}' has {parse_errors} invalid date values",
            {"column": column_name, "error_count": parse_errors}
        )
        return f"❌ CRITICAL: Column '{column_name}' has {parse_errors} values that cannot be parsed as dates. Please fix these first."
    
    # Sort dates
    sorted_dates = parsed_dates.sort_values().dropna()
    logger.debug(f"Sorted {len(sorted_dates)} valid dates")
    
    if len(sorted_dates) < 2:
        logger.warning("Insufficient data points for periodicity analysis")
        return "Insufficient data points for periodicity analysis."
    
    # Calculate differences
    diffs = sorted_dates.diff().dropna()
    logger.debug(f"Calculated {len(diffs)} date differences")
    
    # Detect periodicity
    mode_diff = diffs.mode()[0]
    median_diff = diffs.median()
    logger.debug(f"Mode difference: {mode_diff.days} days, Median: {median_diff.days} days")
    
    # Classify periodicity
    if mode_diff.days == 1:
        periodicity = "Daily"
    elif 6 <= mode_diff.days <= 7:
        periodicity = "Weekly"
    elif 28 <= mode_diff.days <= 31:
        periodicity = "Monthly"
    elif 89 <= mode_diff.days <= 92:
        periodicity = "Quarterly"
    elif 364 <= mode_diff.days <= 366:
        periodicity = "Yearly"
    else:
        periodicity = f"Custom ({mode_diff.days} days)"
    
    logger.info(f"📅 Detected periodicity: {periodicity}")
    
    # Check for gaps
    expected_count = int((sorted_dates.max() - sorted_dates.min()) / mode_diff) + 1
    actual_count = len(sorted_dates)
    has_gaps = expected_count != actual_count
    
    if has_gaps:
        logger.warning(f"Date gaps detected: expected {expected_count}, found {actual_count}")
    else:
        logger.info("✅ Date sequence is complete (no gaps)")
    
    # Date range
    start_date = sorted_dates.min()
    end_date = sorted_dates.max()
    duration_days = (end_date - start_date).days
    
    logger.info(f"Date range: {start_date.date()} to {end_date.date()} ({duration_days} days)")
    
    result = f"""
**Date Column Analysis: '{column_name}'**

✅ All dates parsed successfully

**Periodicity:** {periodicity}
- Mode difference: {mode_diff.days} days
- Median difference: {median_diff.days} days
- Consistency: {'⚠️ IRREGULAR' if abs(mode_diff - median_diff).days > 1 else '✅ Consistent'}

**Date Range:**
- Start: {start_date.date()}
- End: {end_date.date()}
- Duration: {duration_days} days ({duration_days/365:.1f} years)

**Completeness:**
- Expected rows: {expected_count}
- Actual rows: {actual_count}
- Status: {'❌ GAPS DETECTED' if has_gaps else '✅ Complete'}
{f'- Missing: {expected_count - actual_count} data points' if has_gaps else ''}
"""
    
    # Log issues
    if has_gaps:
        state.add_issue(
            "high",
            "Date Gaps",
            f"Column '{column_name}' has {expected_count - actual_count} missing data points",
            {"column": column_name, "expected": expected_count, "actual": actual_count}
        )
    
    state.log_action(f"Analyzed date column '{column_name}': {periodicity}, "
                    f"{'with gaps' if has_gaps else 'complete'}")
    
    logger.info("Date analysis complete!")
    return result.strip()


# ============================================================================
# REGION ANALYSIS TOOLS - WITH BETTER ERROR HANDLING
# ============================================================================

def analyze_region_column(column_name: Optional[str] = None) -> str:
    """
    EXPLANATION FOR BEGINNERS:
    This function looks at your region/location column and checks:
    1. What unique regions do you have?
    2. Are there typos? (like "US" vs "USA")
    3. Is the data balanced? (equal amounts per region)
    
    FIXED: Now works even if no column name is provided!
    """
    state = get_state()
    logger.info(f"🔍 Starting region column analysis (column_name={column_name})")
    
    if state.df is None:
        logger.warning("analyze_region_column called but no data loaded")
        return "No data loaded."
    
    # AUTO-SELECT REGION COLUMN IF NOT PROVIDED
    if column_name is None:
        logger.debug("No column name provided, attempting auto-selection")
        if not state.region_columns:
            logger.warning("No region columns detected in dataset")
            return "❌ No region column found in the dataset. Your data might not have a region/geography column, or you can specify which column to analyze."
        
        column_name = state.region_columns[0]
        logger.info(f"✅ Auto-selected region column: '{column_name}'")
    
    if column_name not in state.df.columns:
        logger.error(f"Column '{column_name}' not found")
        return f"❌ Column '{column_name}' not found."
    
    # Get value counts
    value_counts = state.df[column_name].value_counts()
    unique_count = len(value_counts)
    logger.debug(f"Found {unique_count} unique values in '{column_name}'")
    
    # Check for typos using fuzzy matching
    unique_values = value_counts.index.tolist()
    potential_typos = []
    
    logger.debug("Running fuzzy matching for typo detection...")
    for val in unique_values:
        if pd.isna(val):
            continue
        # Find similar strings
        matches = process.extract(
            str(val),
            [str(v) for v in unique_values if v != val],
            scorer=fuzz.ratio,
            limit=2
        )
        
        for match, score, _ in matches:
            if 80 <= score < 100:  # Similar but not identical
                potential_typos.append(f"  • '{val}' ≈ '{match}' (similarity: {score}%)")
                logger.debug(f"Potential typo found: '{val}' ≈ '{match}' ({score}% similar)")
    
    # Check balance
    min_count = value_counts.min()
    max_count = value_counts.max()
    std_count = value_counts.std()
    mean_count = value_counts.mean()
    
    is_balanced = std_count / mean_count < 0.5 if mean_count > 0 else True
    logger.info(f"Data balance: {'✅ Balanced' if is_balanced else '⚠️ Imbalanced'}")
    
    result = f"""
**Region Column Analysis: '{column_name}'**

**Unique Values:** {unique_count}
{value_counts.head(10).to_string()}
{f'... and {unique_count - 10} more' if unique_count > 10 else ''}

**Data Balance:**
- Min count: {min_count}
- Max count: {max_count}
- Std dev: {std_count:.2f}
- Status: {'✅ Balanced' if is_balanced else '⚠️ IMBALANCED'}
"""
    
    if potential_typos:
        result += f"\n\n**⚠️ Potential Typos Detected:**\n" + "\n".join(set(potential_typos))
        state.add_issue(
            "high",
            "Region Typos",
            f"Column '{column_name}' may have typos or inconsistent naming",
            {"column": column_name, "potential_typos": potential_typos}
        )
        logger.warning(f"Typos detected in '{column_name}': {len(potential_typos)} pairs")
    
    if not is_balanced:
        state.add_issue(
            "medium",
            "Data Imbalance",
            f"Column '{column_name}' has imbalanced distribution",
            {"column": column_name, "min": int(min_count), "max": int(max_count)}
        )
    
    state.log_action(f"Analyzed region column '{column_name}': {unique_count} unique values, "
                    f"{'typos detected' if potential_typos else 'no typos'}")
    
    logger.info("Region analysis complete!")
    return result.strip()


# ============================================================================
# SIMPLE QUESTION-ANSWERING TOOLS
# ============================================================================

def what_is_data_periodicity() -> str:
    """
    EXPLANATION FOR BEGINNERS:
    This is a convenience function that answers the simple question:
    "What is my data's periodicity?"
    
    It just calls analyze_date_column() automatically.
    """
    logger.info("📞 User asked: 'What is the data periodicity?'")
    logger.debug("Redirecting to analyze_date_column()")
    
    state = get_state()
    
    if not state.date_columns:
        logger.warning("No date columns found in dataset")
        return "I cannot determine the periodicity because no date column was detected in your dataset. Could you tell me which column contains the dates?"
    
    logger.info(f"Using date column: '{state.date_columns[0]}'")
    return analyze_date_column(state.date_columns[0])


def what_are_the_regions() -> str:
    """
    EXPLANATION FOR BEGINNERS:
    This answers: "What regions are in my data?"
    """
    logger.info("📞 User asked: 'What are the regions?'")
    
    state = get_state()
    
    if state.df is None:
        return "No data loaded."
    
    if not state.region_columns:
        logger.warning("No region columns found")
        return "I don't see any region columns in your data. Your data might not have regional/geographic information, or I might have missed it. You can tell me which column contains regions."
    
    column_name = state.region_columns[0]
    logger.info(f"Using region column: '{column_name}'")
    
    regions = state.df[column_name].dropna().unique().tolist()
    logger.debug(f"Found {len(regions)} unique regions")
    
    return f"**Regions in your data ({len(regions)} unique):**\n\n" + "\n".join([f"• {r}" for r in regions[:20]]) + \
           (f"\n\n... and {len(regions) - 20} more" if len(regions) > 20 else "")


def how_many_rows_columns() -> str:
    """Simple answer to: How many rows/columns?"""
    logger.info("📞 User asked about data shape")
    state = get_state()
    
    if state.df is None:
        return "No data loaded."
    
    rows, cols = state.df.shape
    return f"Your data has **{rows:,} rows** and **{cols} columns**."


# ============================================================================
# QUALITY CHECK TOOLS
# ============================================================================

def check_null_values(column_name: Optional[str] = None) -> str:
    """
    EXPLANATION FOR BEGINNERS:
    This checks for missing values (like empty cells in Excel).
    You can check one column or all columns.
    """
    state = get_state()
    logger.info(f"🔍 Checking null values (column={column_name})")
    
    if state.df is None:
        return "No data loaded."
    
    if column_name:
        if column_name not in state.df.columns:
            logger.error(f"Column '{column_name}' not found")
            return f"Column '{column_name}' not found."
        
        null_count = state.df[column_name].isnull().sum()
        null_pct = (null_count / len(state.df)) * 100
        
        logger.info(f"Column '{column_name}': {null_count} nulls ({null_pct:.1f}%)")
        
        if null_count == 0:
            return f"✅ Column '{column_name}' has no null values"
        
        # Determine severity
        if null_pct > 20:
            priority = "critical"
        elif null_pct > 5:
            priority = "high"
        else:
            priority = "medium"
        
        state.add_issue(
            priority,
            "Null Values",
            f"Column '{column_name}' has {null_count} null values ({null_pct:.1f}%)",
            {"column": column_name, "count": null_count, "percentage": null_pct}
        )
        
        return f"""
**Null Value Analysis: '{column_name}'**

❌ Found {null_count} null values ({null_pct:.1f}%)

**Severity:** {'🔴 CRITICAL' if priority == 'critical' else '🟡 HIGH' if priority == 'high' else '🟢 MEDIUM'}

**Recommendation:**
{
    "Consider dropping this column or the affected rows" if null_pct > 20 else
    "Fill with appropriate method (mean/median/mode) or forward-fill" if null_pct > 5 else
    "Fill with appropriate method or drop affected rows"
}
"""
    
    else:
        # Check all columns
        logger.debug("Checking all columns for null values")
        null_summary = state.df.isnull().sum()
        null_summary = null_summary[null_summary > 0]
        
        if len(null_summary) == 0:
            logger.info("No null values found in entire dataset")
            return "✅ No null values found in the dataset"
        
        logger.info(f"Found null values in {len(null_summary)} columns")
        
        result = "**Null Values Summary:**\n\n"
        for col, count in null_summary.items():
            pct = (count / len(state.df)) * 100
            result += f"  • {col}: {count} ({pct:.1f}%)\n"
        
        return result


def detect_outliers(column_name: str, method: str = "iqr") -> str:
    """
    EXPLANATION FOR BEGINNERS:
    This finds extreme values that don't fit the pattern.
    
    For example, if most salaries are $40k-$60k, but one is $500k,
    that's an outlier.
    
    Two methods:
    - IQR: Uses quartiles (good for most cases)
    - Z-score: Uses standard deviation (good for normal distributions)
    """
    state = get_state()
    logger.info(f"🔍 Detecting outliers in '{column_name}' using {method}")
    
    if state.df is None:
        return "No data loaded."
    
    if column_name not in state.df.columns:
        logger.error(f"Column '{column_name}' not found")
        return f"Column '{column_name}' not found."
    
    if not pd.api.types.is_numeric_dtype(state.df[column_name]):
        logger.warning(f"Column '{column_name}' is not numeric")
        return f"Column '{column_name}' is not numeric. Outlier detection only works on numeric columns."
    
    series = state.df[column_name].dropna()
    logger.debug(f"Analyzing {len(series)} non-null values")
    
    if method == "iqr":
        outlier_mask = detect_outliers_iqr(series)
    elif method == "zscore":
        outlier_mask = detect_outliers_zscore(series)
    else:
        logger.error(f"Unknown method: {method}")
        return f"Unknown method '{method}'. Use 'iqr' or 'zscore'."
    
    outlier_count = outlier_mask.sum()
    outlier_pct = (outlier_count / len(series)) * 100
    
    logger.info(f"Found {outlier_count} outliers ({outlier_pct:.1f}%)")
    
    if outlier_count == 0:
        return f"✅ No outliers detected in '{column_name}' using {method.upper()} method"
    
    # Get outlier values
    outlier_values = series[outlier_mask]
    
    state.add_issue(
        "high" if outlier_pct > 5 else "medium",
        "Outliers",
        f"Column '{column_name}' has {outlier_count} outliers ({outlier_pct:.1f}%)",
        {
            "column": column_name,
            "count": outlier_count,
            "percentage": outlier_pct,
            "method": method,
            "min_outlier": float(outlier_values.min()),
            "max_outlier": float(outlier_values.max())
        }
    )
    
    result = f"""
**Outlier Detection: '{column_name}'**

Method: {method.upper()}
❌ Found {outlier_count} outliers ({outlier_pct:.1f}%)

**Statistics:**
- Column mean: {series.mean():.2f}
- Column std: {series.std():.2f}
- Outlier range: {outlier_values.min():.2f} to {outlier_values.max():.2f}

**Top 5 outliers:**
{outlier_values.nlargest(5).to_string()}
"""
    
    state.log_action(f"Detected {outlier_count} outliers in '{column_name}' using {method}")
    logger.info("Outlier detection complete!")
    
    return result.strip()


# ============================================================================
# FIXING TOOLS (keeping the same as before)
# ============================================================================

def fix_null_values(column_name: str, strategy: str) -> str:
    """Fixes null values using specified strategy"""
    state = get_state()
    logger.info(f"🔧 Fixing null values in '{column_name}' using {strategy}")
    
    if state.df is None:
        return "No data loaded."
    
    if column_name not in state.df.columns:
        return f"Column '{column_name}' not found."
    
    null_count_before = state.df[column_name].isnull().sum()
    
    if null_count_before == 0:
        logger.info(f"No nulls to fix in '{column_name}'")
        return f"Column '{column_name}' has no null values to fix"
    
    try:
        state.save_dataframe_snapshot()
        rows_before = len(state.df)
        
        if strategy == 'drop':
            state.df = state.df.dropna(subset=[column_name])
            rows_after = len(state.df)
            message = f"Dropped {rows_before - rows_after} rows with null values in '{column_name}'"
            logger.info(message)
        
        elif strategy == 'forward_fill':
            state.df[column_name] = state.df[column_name].fillna(method='ffill')
            message = f"Forward-filled {null_count_before} null values in '{column_name}'"
            logger.info(message)
        
        elif strategy in ['mean', 'median', 'mode']:
            if not pd.api.types.is_numeric_dtype(state.df[column_name]):
                state.rollback_dataframe()
                return f"Cannot use '{strategy}' strategy on non-numeric column"
            
            if strategy == 'mean':
                fill_value = state.df[column_name].mean()
            elif strategy == 'median':
                fill_value = state.df[column_name].median()
            else:  # mode
                fill_value = state.df[column_name].mode()[0]
            
            state.df[column_name] = state.df[column_name].fillna(fill_value)
            message = f"Filled {null_count_before} null values in '{column_name}' with {strategy} ({fill_value:.2f})"
            logger.info(message)
        
        else:
            state.rollback_dataframe()
            logger.error(f"Unknown strategy: {strategy}")
            return f"Unknown strategy '{strategy}'. Use: mean, median, mode, forward_fill, or drop"
        
        state.log_action(message)
        
        state.approved_fixes.append({
            "action": "fix_nulls",
            "column": column_name,
            "strategy": strategy,
            "nulls_fixed": null_count_before
        })
        
        return f"✅ {message}"
        
    except Exception as e:
        state.rollback_dataframe()
        logger.error(f"Error fixing null values: {e}", exc_info=True)
        return f"❌ Error fixing null values: {str(e)}"


def generate_sign_off_report() -> str:
    """
    EXPLANATION FOR BEGINNERS:
    This creates a comprehensive report summarizing everything:
    - What data you have
    - What issues were found
    - What was fixed
    - What still needs attention
    
    Think of it as a final summary document.
    """
    state = get_state()
    logger.info("📄 Generating sign-off report")
    
    if state.df is None:
        return "No data loaded. Cannot generate report."
    
    rows, cols = state.df.shape
    
    report_lines = [
        "# 📊 MMM DATA SIGN-OFF REPORT",
        "",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**File:** {state.filename}",
        f"**Upload Time:** {state.upload_time}",
        "",
        "---",
        "",
        "## 📈 Data Overview",
        "",
        f"- **Shape:** {rows} rows × {cols} columns",
        f"- **Date Range:** {pd.to_datetime(state.df[state.date_columns[0]]).min().date() if state.date_columns else 'N/A'} to {pd.to_datetime(state.df[state.date_columns[0]]).max().date() if state.date_columns else 'N/A'}",
        f"- **Regions:** {state.df[state.region_columns[0]].nunique() if state.region_columns else 'N/A'} unique",
        f"- **Columns:** {', '.join(state.df.columns.tolist())}",
        "",
        "---",
        "",
        "## 🔍 Issues Detected",
        ""
    ]
    
    # Add issues by priority
    for priority in ["critical", "high", "medium", "low"]:
        issues = state.detected_issues[priority]
        if issues:
            icon = "🔴" if priority == "critical" else "🟡" if priority == "high" else "🟠" if priority == "medium" else "🟢"
            report_lines.append(f"### {icon} {priority.upper()} Priority ({len(issues)} issues)")
            report_lines.append("")
            
            for i, issue in enumerate(issues, 1):
                report_lines.append(f"{i}. **{issue['category']}**: {issue['description']}")
            
            report_lines.append("")
    
    if not any(state.detected_issues.values()):
        report_lines.append("✅ No issues detected")
        report_lines.append("")
    
    report_lines.extend([
        "---",
        "",
        "## ✅ Fixes Applied",
        ""
    ])
    
    if state.approved_fixes:
        for i, fix in enumerate(state.approved_fixes, 1):
            action = fix['action']
            if action == 'fix_nulls':
                report_lines.append(f"{i}. Fixed {fix['nulls_fixed']} null values in `{fix['column']}` using {fix['strategy']} strategy")
        report_lines.append("")
    else:
        report_lines.append("No fixes applied yet")
        report_lines.append("")
    
    report_lines.extend([
        "---",
        "",
        "## 📋 Action Log",
        ""
    ])
    
    for log in state.action_log:
        report_lines.append(f"- {log}")
    
    report_lines.extend([
        "",
        "---",
        "",
        "## ✍️ Sign-Off Status",
        ""
    ])
    
    # Determine sign-off status
    critical_count = len(state.detected_issues["critical"])
    high_count = len(state.detected_issues["high"])
    
    if critical_count > 0:
        report_lines.append("**Status:** ❌ **NOT READY** - Critical issues must be resolved")
    elif high_count > 0:
        report_lines.append("**Status:** ⚠️ **NEEDS REVIEW** - High priority issues need attention")
    else:
        report_lines.append("**Status:** ✅ **VALIDATED & READY FOR MODELING**")
    
    report_lines.append("")
    report_lines.append("---")
    
    logger.info("Sign-off report generated successfully")
    return "\n".join(report_lines)


# ============================================================================
# TOOL REGISTRY
# ============================================================================

# Complete list of tools for the agent
tools_list = [
    # Core Data Tools
    load_data,
    get_column_names,
    get_data_summary,
    
    # Auto-Detection
    auto_detect_column_types,
    
    # Date Tools
    analyze_date_column,
    what_is_data_periodicity,  # NEW: Simple question answering
    
    # Region Tools
    analyze_region_column,
    what_are_the_regions,  # NEW: Simple question answering
    
    # Simple Q&A
    how_many_rows_columns,  # NEW: Simple question answering
    
    # Quality Tools
    check_null_values,
    detect_outliers,
    
    # Fixing Tools
    fix_null_values,
    
    # Reporting
    generate_sign_off_report,
]


def get_current_df() -> Optional[pd.DataFrame]:
    """Returns current dataframe for UI display"""
    return get_state().df