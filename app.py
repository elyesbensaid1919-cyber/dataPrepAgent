"""
MMM Data Sign-Off Agent - Streamlit UI
Enhanced version with better session management and UX
"""

import streamlit as st
import pandas as pd
import tempfile
import os
from datetime import datetime
import graph
import tools

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="MMM Data Sign-Off Agent",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .stAlert {
        margin-top: 1rem;
        margin-bottom: 1rem;
    }
    .dataframe-container {
        max-height: 400px;
        overflow-y: auto;
    }
    div[data-testid="stMarkdownContainer"] h1 {
        font-size: 2.5rem;
        color: #1f77b4;
    }
    div[data-testid="stMarkdownContainer"] h2 {
        font-size: 1.8rem;
        color: #2ca02c;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

def initialize_session_state():
    """Initialize all session state variables"""
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "data_loaded" not in st.session_state:
        st.session_state.data_loaded = False
    
    if "loaded_filename" not in st.session_state:
        st.session_state.loaded_filename = None
    
    if "workflow_stage" not in st.session_state:
        st.session_state.workflow_stage = "upload"  # upload, analysis, fixing, reporting
    
    if "show_data_preview" not in st.session_state:
        st.session_state.show_data_preview = True
    
    if "analysis_complete" not in st.session_state:
        st.session_state.analysis_complete = False


initialize_session_state()


# ============================================================================
# SIDEBAR - FILE UPLOAD & CONTROLS
# ============================================================================

with st.sidebar:
    st.image("https://via.placeholder.com/300x80/1f77b4/ffffff?text=MMM+Agent", use_column_width=True)
    
    st.header("📂 Data Upload")
    
    uploaded_file = st.file_uploader(
        "Upload your MMM dataset",
        type=["csv", "xlsx", "xls"],
        help="Upload a CSV or Excel file containing your MMM data"
    )
    
    if uploaded_file:
        # Check if this is a new file
        if st.session_state.loaded_filename != uploaded_file.name:
            
            # Save file to temporary location
            with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded_file.name}") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name
            
            # Load data using the tool
            with st.spinner("Loading data..."):
                load_result = tools.load_data(tmp_path)
            
            # Update session state
            st.session_state.data_loaded = True
            st.session_state.loaded_filename = uploaded_file.name
            st.session_state.workflow_stage = "analysis"
            st.session_state.analysis_complete = False
            
            # Show success message
            st.success(f"✅ Loaded: {uploaded_file.name}")
            
            # Add initial message to trigger analysis
            initial_message = (
                f"I've uploaded a file named '{uploaded_file.name}'. "
                "Please analyze it and tell me what issues you find, "
                "organized by priority (Critical, High, Medium, Low)."
            )
            
            st.session_state.messages.append({
                "role": "user",
                "content": initial_message
            })
            
            # Force rerun to show the message
            st.rerun()
        
        else:
            st.info(f"📄 Current file: {uploaded_file.name}")
    
    st.divider()
    
    # Workflow Progress
    st.header("🔄 Workflow Progress")
    
    stages = {
        "upload": "📤 Upload Data",
        "analysis": "🔍 Analysis",
        "fixing": "🔧 Fixing Issues",
        "reporting": "📊 Reporting"
    }
    
    current_stage = st.session_state.workflow_stage
    
    for stage_key, stage_name in stages.items():
        if stage_key == current_stage:
            st.success(f"**→ {stage_name}**")
        elif list(stages.keys()).index(stage_key) < list(stages.keys()).index(current_stage):
            st.success(f"✅ {stage_name}")
        else:
            st.info(f"⏳ {stage_name}")
    
    st.divider()
    
    # Quick Actions
    st.header("⚡ Quick Actions")
    
    if st.session_state.data_loaded:
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🔄 Refresh Data", width=True):
                state = tools.get_state()
                if state.original_df is not None:
                    state.df = state.original_df.copy()
                    st.success("Data refreshed!")
                    st.rerun()
        
        with col2:
            if st.button("📋 Generate Report", width=True):
                report = tools.generate_sign_off_report()
                st.session_state.messages.append({
                    "role": "user",
                    "content": "Please generate the sign-off report"
                })
                st.rerun()
        
        # Download cleaned data
        if tools.get_current_df() is not None:
            csv = tools.get_current_df().to_csv(index=False)
            st.download_button(
                label="💾 Download Cleaned Data",
                data=csv,
                file_name=f"cleaned_{st.session_state.loaded_filename}",
                mime="text/csv",
                width=True
            )
    
    st.divider()
    
    # Data Preview Toggle
    st.header("👁️ Display Options")
    st.session_state.show_data_preview = st.checkbox(
        "Show data preview",
        value=st.session_state.show_data_preview
    )
    
    # Debug Info (collapsible)
    with st.expander("🔧 Debug Info"):
        state = tools.get_state()
        st.write("**State Info:**")
        st.write(f"- Messages: {len(st.session_state.messages)}")
        st.write(f"- Data loaded: {st.session_state.data_loaded}")
        st.write(f"- Current stage: {st.session_state.workflow_stage}")
        st.write(f"- Issues detected: {sum(len(issues) for issues in state.detected_issues.values())}")
        st.write(f"- Fixes applied: {len(state.approved_fixes)}")


# ============================================================================
# MAIN CONTENT AREA
# ============================================================================

# Header
st.title("📊 MMM Data Sign-Off Agent")
st.markdown(
    """
    Welcome! I'm your MMM Data Quality Analyst. Upload your data and I'll help you:
    - ✅ Detect data quality issues
    - ✅ Standardize formats (dates, regions)
    - ✅ Handle missing values and outliers
    - ✅ Generate a comprehensive sign-off report
    """
)

st.divider()

# ============================================================================
# CHAT INTERFACE
# ============================================================================

# Display chat history
for message in st.session_state.messages:
    if message["role"] in ["user", "assistant"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

# User input
if prompt := st.chat_input("Ask me anything about your data..."):
    
    # Add user message to history
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate agent response
    with st.chat_message("assistant"):
        with st.spinner("Analyzing..."):
            
            # Prepare input for graph
            inputs = {"messages": st.session_state.messages}
            
            # Stream events from the graph
            final_response = ""
            tool_calls_made = []
            
            for event in graph.graph.stream(inputs, stream_mode="values"):
                if "messages" in event:
                    last_msg = event["messages"][-1]
                    
                    # Case 1: Tool calls (don't show to user)
                    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                        # Log tool calls for debugging
                        for tc in last_msg.tool_calls:
                            tool_calls_made.append(tc.get("name"))
                        
                        # Optionally show a status indicator
                        # st.info(f"🔧 Using tool: {last_msg.tool_calls[0]['name']}...")
                        continue
                    
                    # Case 2: AI text response
                    if hasattr(last_msg, "content") and last_msg.content:
                        if last_msg.type == "ai":
                            # Filter out JSON artifacts
                            content = last_msg.content
                            
                            # Skip if it looks like a tool call JSON
                            if "{" in content and ("arguments" in content or "name" in content):
                                continue
                            
                            final_response = content
            
            # Display the final response
            if final_response:
                st.markdown(final_response)
                
                # Add to message history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": final_response
                })
                
                # Update workflow stage based on response
                if "sign-off report" in final_response.lower() or "status:" in final_response.lower():
                    st.session_state.workflow_stage = "reporting"
                elif "found" in final_response.lower() and "issues" in final_response.lower():
                    st.session_state.workflow_stage = "analysis"
                    st.session_state.analysis_complete = True
                elif "fixed" in final_response.lower() or "applied" in final_response.lower():
                    st.session_state.workflow_stage = "fixing"
            
            else:
                st.warning("⚠️ The agent didn't produce a text response. This might be a tool execution issue.")
                
                if tool_calls_made:
                    st.info(f"Tools called: {', '.join(set(tool_calls_made))}")


# ============================================================================
# DATA PREVIEW SECTION
# ============================================================================

if st.session_state.show_data_preview and tools.get_current_df() is not None:
    
    st.divider()
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.header("📊 Current Data Preview")
    
    with col2:
        n_rows = st.number_input(
            "Rows to show:",
            min_value=5,
            max_value=100,
            value=10,
            step=5
        )
    
    # Get current dataframe
    df = tools.get_current_df()
    
    # Show data info
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Rows", f"{len(df):,}")
    
    with col2:
        st.metric("Columns", len(df.columns))
    
    with col3:
        null_count = df.isnull().sum().sum()
        st.metric("Total Nulls", f"{null_count:,}")
    
    with col4:
        memory_mb = df.memory_usage(deep=True).sum() / 1024**2
        st.metric("Memory", f"{memory_mb:.1f} MB")
    
    # Display dataframe
    st.dataframe(
        df.head(n_rows),
        width=True,
        hide_index=False
    )
    
    # Show column info in expander
    with st.expander("📋 Column Details"):
        col_info = []
        for col in df.columns:
            dtype = str(df[col].dtype)
            nulls = df[col].isnull().sum()
            null_pct = (nulls / len(df)) * 100
            unique = df[col].nunique()
            
            col_info.append({
                "Column": col,
                "Type": dtype,
                "Nulls": f"{nulls} ({null_pct:.1f}%)",
                "Unique": unique
            })
        
        st.dataframe(
            pd.DataFrame(col_info),
            width=True,
            hide_index=True
        )


# ============================================================================
# ISSUE SUMMARY (if analysis complete)
# ============================================================================

if st.session_state.analysis_complete:
    
    st.divider()
    
    state = tools.get_state()
    
    if any(state.detected_issues.values()):
        
        st.header("🔍 Issue Summary")
        
        # Create tabs for each priority level
        tab1, tab2, tab3, tab4 = st.tabs([
            f"🔴 Critical ({len(state.detected_issues['critical'])})",
            f"🟡 High ({len(state.detected_issues['high'])})",
            f"🟠 Medium ({len(state.detected_issues['medium'])})",
            f"🟢 Low ({len(state.detected_issues['low'])})"
        ])
        
        for tab, priority in zip([tab1, tab2, tab3, tab4], ["critical", "high", "medium", "low"]):
            with tab:
                issues = state.detected_issues[priority]
                
                if not issues:
                    st.info(f"No {priority} priority issues found ✅")
                else:
                    for i, issue in enumerate(issues, 1):
                        with st.expander(f"Issue {i}: {issue['category']} - {issue['description'][:50]}..."):
                            st.markdown(f"**Category:** {issue['category']}")
                            st.markdown(f"**Description:** {issue['description']}")
                            
                            if issue['details']:
                                st.markdown("**Details:**")
                                st.json(issue['details'])
                            
                            st.markdown(f"**Detected:** {issue['timestamp']}")


# ============================================================================
# FOOTER
# ============================================================================

st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**MMM Data Sign-Off Agent v2.0**")

with col2:
    st.markdown("Powered by LangChain + LangGraph")

with col3:
    if st.session_state.data_loaded:
        st.markdown(f"*Last uploaded: {st.session_state.loaded_filename}*")


# ============================================================================
# TIPS SECTION (collapsible)
# ============================================================================

with st.expander("💡 Tips for Using This Agent"):
    st.markdown("""
    **Getting Started:**
    1. Upload your CSV or Excel file using the sidebar
    2. The agent will automatically analyze your data
    3. Review the findings organized by priority
    
    **Fixing Issues:**
    - The agent will propose fixes for each issue
    - You must approve each fix before it's applied
    - You can always download the cleaned data
    
    **Common Commands:**
    - "Check for null values in [column]"
    - "Detect outliers in [column]"
    - "Analyze the date column"
    - "What are the region names?"
    - "Fix the null values with median"
    - "Generate the sign-off report"
    
    **Keyboard Shortcuts:**
    - `Ctrl/Cmd + Enter` to send message
    - `Ctrl/Cmd + L` to focus on input
    """)