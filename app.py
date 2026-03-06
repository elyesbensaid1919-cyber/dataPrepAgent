import streamlit as st
import pandas as pd
import tempfile
import uuid
import graph
import tools

st.set_page_config(page_title="MMM Data Sign-Off Agent", page_icon="📊", layout="wide")

# ============================================================================
# SESSION STATE
# ============================================================================
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages =[]
if "data_loaded" not in st.session_state:
    st.session_state.data_loaded = False
if "trigger_prompt" not in st.session_state:
    st.session_state.trigger_prompt = None # Handles button clicks
if "report_generated" not in st.session_state:
    st.session_state.report_generated = "" # Stores report for download

graph_config = {"configurable": {"thread_id": st.session_state.thread_id}}

# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    st.header("📂 Data Upload")
    uploaded_file = st.file_uploader("Upload your MMM dataset", type=["csv", "xlsx"])
    
    if uploaded_file and not st.session_state.data_loaded:
        with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded_file.name}") as tmp:
            tmp.write(uploaded_file.getvalue())
            tools.load_data(tmp.name)
        
        st.session_state.data_loaded = True
        st.session_state.messages.append({"role": "user", "content": f"I uploaded '{uploaded_file.name}'. Run discovery."})
        st.rerun()

    st.header("⚡ Quick Actions")
    if st.session_state.data_loaded:
        # FIXED: Button sets a state variable to trigger the LLM prompt
        if st.button("📋 Generate Report", use_container_width=True):
            st.session_state.trigger_prompt = "Please generate the sign-off report."
            st.rerun()
            
        # FIXED: Download button appears if report exists in state
        if st.session_state.report_generated:
            st.download_button(
                label="📥 Download Report (.md)",
                data=st.session_state.report_generated,
                file_name="MMM_SignOff_Report.md",
                mime="text/markdown",
                use_container_width=True
            )

# ============================================================================
# MAIN CHAT INTERFACE
# ============================================================================
st.title("📊 MMM Data Sign-Off Agent")
st.markdown("Validating data structure, longevity, and panel balance for MMM.")
st.divider()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle both chat input AND button clicks
prompt = st.chat_input("Ask me to check panel balance, validate currency, or fix dates...")

if st.session_state.trigger_prompt:
    prompt = st.session_state.trigger_prompt
    st.session_state.trigger_prompt = None # Reset after capturing

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    with st.chat_message("assistant"):
        with st.spinner("Agent is validating..."):
            inputs = {"messages": [("user", prompt)]}
            final_response = ""
            status_container = st.empty()
            
            for event in graph.graph.stream(inputs, config=graph_config, stream_mode="values", recursion_limit=15):
                last_msg = event["messages"][-1]
                
                if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                    tool_names = [tc['name'] for tc in last_msg.tool_calls]
                    status_container.info(f"⚙️ Using tools: {', '.join(tool_names)}...")
                
                elif hasattr(last_msg, "content") and last_msg.content and last_msg.type == "ai":
                    # FIXED: Robust parsing to prevent AttributeError (list object has no attribute lower)
                    if isinstance(last_msg.content, list):
                        final_response = " ".join([str(b.get("text", "")) if isinstance(b, dict) else str(b) for b in last_msg.content])
                    else:
                        final_response = str(last_msg.content)

            status_container.empty()
            if final_response:
                st.markdown(final_response)
                st.session_state.messages.append({"role": "assistant", "content": final_response})
                
                # If a report was generated, save it to state so the download button appears
                if "SIGN-OFF REPORT" in final_response.upper():
                    st.session_state.report_generated = final_response
                    st.rerun() # Rerun to show the download button in sidebar

# ============================================================================
# DATA PREVIEW
# ============================================================================
if st.session_state.data_loaded and tools.get_current_df() is not None:
    st.divider()
    st.header("📊 Current Data Preview")
    st.dataframe(tools.get_current_df().head(10), use_container_width=True)