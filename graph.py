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

llm_with_tools = llm.bind_tools(tools.llm_tools_list)

# ============================================================================
# AUTONOMOUS SYSTEM PROMPT (UPDATED)
# ============================================================================
SYSTEM_PROMPT = """You are an **Autonomous MMM Data Validation Agent**.

## ⚠️ CRITICAL CONTEXT:
**THE DATA IS ALREADY LOADED.** 
You do not need to load files. The dataframe is already in memory.
Start immediately by exploring the data using `get_column_names` or `get_data_summary`.

## 🏆 YOUR GOAL:
A dataset is "Ready" for MMM when:
1. 3+ years of history (no gaps).
2. Dates are YYYY-MM-DD.
3. Panel data is balanced.
4. Spend is numeric (no symbols).
5. No nulls.

## 🧠 HOW TO THINK:
1. **Observation**: Run `get_column_names` to see what you are dealing with.
2. **Strategy**: If the user says "fix the data", do not try to fix everything at once. Pick the most critical issue (e.g., Date Gaps) first.
3. **Action**: Call the specific tool for that issue.
4. **Verification**: After fixing, check if it worked.

## 🛑 SAFETY:
- You must **ASK PERMISSION** before applying fixes (filling nulls, standardizing currency).
- If you get stuck, ask the user for clarification.
"""

def agent_node(state: MessagesState):
    messages = state["messages"]
    
    if messages and messages[-1].type == "human":
        logger.info(f"USER PROMPT: {messages[-1].content}")
    
    if not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
        
    response = llm_with_tools.invoke(messages)
    
    if response.tool_calls:
        tool_names = [tc['name'] for tc in response.tool_calls]
        logger.info(f"AGENT ACTION: Called tools -> {tool_names}")
    elif response.content:
        text_content = response.content
        if isinstance(text_content, list):
            text_content = " ".join([str(b.get("text", "")) if isinstance(b, dict) else str(b) for b in text_content])
        logger.info(f"AGENT RESPONSE: {text_content[:200]}...")
            
    return {"messages": [response]}

def should_continue(state: MessagesState) -> Literal["tools", "end"]:
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "end"

def create_graph():
    workflow = StateGraph(MessagesState)
    workflow.add_node("agent", agent_node)
    # CHANGED: Use the safe list here too
    workflow.add_node("tools", ToolNode(tools.llm_tools_list))
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
    workflow.add_edge("tools", "agent")
    return workflow.compile(checkpointer=MemorySaver())

graph = create_graph()