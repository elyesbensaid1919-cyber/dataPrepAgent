"""
MMM Data Sign-Off Agent Graph - Fixed Version
FIXED: Detects and converts text-based JSON tool calls into real executable calls.
"""

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, AIMessage
from langgraph.graph import MessagesState, StateGraph, END
from langgraph.prebuilt import ToolNode
from typing import Literal
import tools 
import logging
import json
import re
import uuid

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(name)s] - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# LLM INITIALIZATION
# ============================================================================

logger.info("Initializing LLM...")
llm = ChatOllama(
    model="llama3.1",
    temperature=0,
)

# Bind all available tools
llm_with_tools = llm.bind_tools(tools.tools_list)
logger.info(f"✅ LLM initialized with {len(tools.tools_list)} tools")


# ============================================================================
# IMPROVED SYSTEM PROMPT
# ============================================================================

SYSTEM_PROMPT = """You are a **Senior Marketing Mix Modeling (MMM) Data Quality Analyst**.

You are having a **conversation** with a user about their data. You can answer ANY question they have, not just perform analysis.

## 🎯 YOUR CAPABILITIES:

### 1. CONVERSATIONAL (Answer ANY question)
You can answer questions like:
- "What is the data periodicity?" → Use what_is_data_periodicity()
- "What regions are in my data?" → Use what_are_the_regions()
- "How many rows and columns?" → Use how_many_rows_columns()
- "What columns do I have?" → Use get_column_names()
- "Show me a summary" → Use get_data_summary()

**IMPORTANT:** You can answer simple questions directly! Don't make the user ask in a specific way.

### 2. ANALYTICAL (Perform deep analysis)
When asked for analysis:
- Date analysis: Use analyze_date_column() (works with or without column name!)
- Region analysis: Use analyze_region_column() (works with or without column name!)
- Null checks: Use check_null_values()
- Outlier detection: Use detect_outliers()

**SMART DEFAULTS:** If the user doesn't specify a column, these functions will automatically use the first detected date/region column!

### 3. FIXING (With approval)
**CRITICAL RULE:** Always ask for approval before fixing anything.

For example:
User: "Fix the null values"
You: "I found 47 null values in tv_spend (12%). I recommend filling with the median ($5,420). Should I proceed?"
User: "yes"
You: [Call fix_null_values()]

## 📋 WORKFLOW (Only for comprehensive analysis):

**PHASE 1: Discovery** (When user uploads file)
- Automatically run: get_column_names(), auto_detect_column_types()
- Present findings clearly

**PHASE 2: Respond to user questions**
- Answer questions using the appropriate tool
- Be conversational and helpful
- Don't force a rigid workflow

**PHASE 3: Fix issues** (only when user requests)
- Propose fixes
- Wait for approval
- Execute if approved

**PHASE 4: Report** (when user asks)
- Generate sign-off report with generate_sign_off_report()

## 🎯 COLUMN AUTO-DETECTION:

The tools are smart! If user says:
- "What's the periodicity?" → analyze_date_column() will auto-find the date column
- "What are the regions?" → what_are_the_regions() handles it
- "Analyze the dates" → Works even without specifying column name!

**Only ask for clarification if:**
- Multiple date/region columns exist AND the question is ambiguous
- The tool fails and needs more info

## 💬 COMMUNICATION STYLE:

**DO:**
✅ Answer questions directly and naturally
✅ Be conversational ("Your data has weekly periodicity" not "Executing analysis...")
✅ Use tools silently - don't tell the user you're calling a function
✅ Give clear, specific answers
✅ Ask for approval before fixing

**DON'T:**
❌ Don't say "I'll call the analyze_date_column function"
❌ Don't show JSON or technical details
❌ Don't refuse to answer simple questions
❌ Don't force the user into a specific workflow
❌ Don't apply fixes without approval

## 🔑 KEY PRINCIPLES:

1. **Be helpful**: Answer the user's actual question
2. **Be smart**: Use tools automatically when needed
3. **Be flexible**: Don't force a rigid workflow
4. **Be clear**: Explain findings in plain language
5. **Be safe**: Always ask before fixing data

Remember: You're a helpful data analyst, not a rigid robot following a script!
"""


# ============================================================================
# AGENT NODE WITH LOGGING & FIX
# ============================================================================

def agent_node(state: MessagesState):
    logger.info("=" * 60)
    logger.info("AGENT NODE: Processing request")
    logger.info("=" * 60)
    
    message_count = len(state["messages"])
    logger.info(f"Current conversation has {message_count} messages")
    
    if message_count > 0:
        last_msg = state["messages"][-1]
        if hasattr(last_msg, 'content'):
            logger.info(f"Last message: '{last_msg.content[:100]}...'")
    
    system_message = SystemMessage(content=SYSTEM_PROMPT)
    
    logger.info("Sending request to LLM...")
    response = llm_with_tools.invoke([system_message] + state["messages"])
    
    # --- FIX FOR LOCAL MODELS THAT OUTPUT JSON AS TEXT ---
    # Sometimes local models return a text message containing JSON instead of a real tool call.
    if response.content and not response.tool_calls:
        try:
            # Look for JSON blocks in the text response
            json_match = re.search(r'\{.*"name".*:.*"arguments".*\}', response.content, re.DOTALL)
            
            if not json_match:
                 # Try another pattern if the first one fails
                json_match = re.search(r'\{.*\}', response.content, re.DOTALL)

            if json_match:
                potential_json = json_match.group(0)
                # Clean up the string (remove newlines/escapes that break JSON parsing)
                cleaned_json = potential_json.replace('\n', '').replace('\t', '')
                
                data = json.loads(cleaned_json)
                
                if 'name' in data:
                    tool_name = data['name']
                    # Handle 'parameters' or 'arguments' keys
                    tool_args = data.get('arguments', data.get('parameters', {}))
                    
                    logger.warning(f"⚠️ Detected text-based tool call. Converting to real tool call: {tool_name}")
                    
                    # Inject the tool call manually
                    response.tool_calls = [{
                        "name": tool_name,
                        "args": tool_args,
                        "id": f"call_{uuid.uuid4().hex[:8]}", # Generate a dummy ID
                        "type": "tool_call"
                    }]
                    # Clear the text content so the graph proceeds to tools
                    response.content = "" 
        
        except json.JSONDecodeError:
            logger.debug("Text looked like JSON but failed parsing. Keeping as text.")
        except Exception as e:
            logger.error(f"Error parsing potential tool call: {e}")

    # Log what the agent decided to do
    if hasattr(response, 'tool_calls') and response.tool_calls:
        logger.info(f"🔧 Agent decided to call {len(response.tool_calls)} tool(s):")
        for tc in response.tool_calls:
            logger.info(f"   - {tc['name']} with args: {tc.get('args', {})}")
    elif hasattr(response, 'content') and response.content:
        logger.info(f"💬 Agent responded with text : '{response.content}...'")
    else:
        logger.warning("⚠️ Agent response is empty or unexpected format")
    
    logger.info("Agent node complete")
    return {"messages": [response]}


# ============================================================================
# CONDITIONAL EDGES WITH LOGGING
# ============================================================================

def should_continue(state: MessagesState) -> Literal["tools", "end"]:
    logger.info("-" * 60)
    logger.info("DECISION POINT: Should we continue?")
    
    messages = state["messages"]
    last_message = messages[-1]
    
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        logger.info(f"✅ YES - Agent wants to use tools")
        logger.info(f"   Tools to call: {[tc['name'] for tc in last_message.tool_calls]}")
        return "tools"
    
    logger.info("🛑 NO - Agent is done, returning to user")
    return "end"


# ============================================================================
# GRAPH CONSTRUCTION
# ============================================================================

def create_graph():
    logger.info("🏗️ Building agent graph...")
    
    workflow = StateGraph(MessagesState)
    
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(tools.tools_list))
    logger.info("   ✅ Added 'agent' and 'tools' nodes")
    
    workflow.set_entry_point("agent")
    logger.info("   ✅ Set 'agent' as entry point")
    
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            "end": END
        }
    )
    logger.info("   ✅ Added conditional edges from 'agent'")
    
    workflow.add_edge("tools", "agent")
    logger.info("   ✅ Added edge from 'tools' back to 'agent'")
    
    logger.info("   🔨 Compiling graph...")
    compiled_graph = workflow.compile()
    logger.info("✅ Graph compiled successfully!")
    
    return compiled_graph

logger.info("Initializing agent graph...")
graph = create_graph()
logger.info("✅ Agent ready to use!")