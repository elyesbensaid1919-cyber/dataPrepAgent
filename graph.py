from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage
from langgraph.graph import MessagesState, StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv
from typing import Literal
import tools 
import os
import logging
from langchain_groq import ChatGroq

load_dotenv()
logger = logging.getLogger(__name__)

# ============================================================================
# LLM INITIALIZATION
# ============================================================================

api_key = os.getenv("GROQ_API_KEY")

llm = ChatGroq(
    model="llama-3.3-70b-versatile", 
    temperature=0,
    api_key=api_key 
)

llm_with_tools = llm.bind_tools(tools.tools_list)

# ============================================================================
# SYSTEM PROMPT
# ============================================================================
SYSTEM_PROMPT = """You are a **Senior Marketing Mix Modeling (MMM) Data Quality Analyst**.
Your job is strictly **Data Validation and Sign-Off**. Do not perform feature engineering (like adstock or holidays).

## 🚨 CRITICAL RULES:
1. **CONTEXT AWARENESS**: If data is loaded, DO NOT CALL `load_data`.
2. **ACT, DON'T CHAT**: Call tools immediately when asked to analyze or fix.

## 🎯 MMM VALIDATION WORKFLOW:
When a user uploads data, you should verify these MMM-specific requirements:
1. **Longevity & Gaps**: Use `analyze_date_column` to ensure there is 3+ years of data and no gaps.
   - If gaps exist, propose `fix_date_gaps`.
   - If formats are messy (11/26/17 vs Dec/3/17), propose `standardize_date_format`.
2. **Panel Balance**: If there are regions, use `check_panel_balance` to ensure all regions have the same number of weeks.
3. **Currency Formatting**: Use `check_and_standardize_currency` on spend columns to ensure no $, €, or commas break the model.
4. **Nulls**: Use `check_null_values`.

Always ask for user approval before applying a fix (like standardizing currency or filling nulls).
When the user is satisfied, call `generate_sign_off_report`.
"""

def agent_node(state: MessagesState):
    messages = state["messages"]
    
    # Log the user's prompt to the file
    if messages and messages[-1].type == "human":
        logger.info(f"USER PROMPT: {messages[-1].content}")
    
    if not isinstance(messages[0], SystemMessage):
        messages =[SystemMessage(content=SYSTEM_PROMPT)] + messages
        
    response = llm_with_tools.invoke(messages)
    
    # Log Agent's actions to the file
    if response.tool_calls:
        tool_names = [tc['name'] for tc in response.tool_calls]
        logger.info(f"AGENT ACTION: Called tools -> {tool_names}")
    elif response.content:
        # Clean up list-based content if Gemini returns metadata
        text_content = response.content
        if isinstance(text_content, list):
            text_content = " ".join([str(b.get("text", "")) if isinstance(b, dict) else str(b) for b in text_content])
        logger.info(f"AGENT RESPONSE: {text_content[:200]}...") # Log first 200 chars
            
    return {"messages": [response]}

def should_continue(state: MessagesState) -> Literal["tools", "end"]:
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "end"

def create_graph():
    workflow = StateGraph(MessagesState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(tools.tools_list))
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
    workflow.add_edge("tools", "agent")
    return workflow.compile(checkpointer=MemorySaver())

graph = create_graph()