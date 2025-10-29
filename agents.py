import autogen
from config import config_list

# Define a standard LLM configuration for the agents
# Both agents need an LLM config to "understand" the conversation
llm_config = {
    "config_list": config_list,
    "cache_seed": 42,  # Use a seed for reproducible responses
    "timeout": 120,
}


def create_llm_insight_agent() -> autogen.ConversableAgent:
    """
    Creates the LLM Insight Agent.
    
    This agent is responsible for all analysis, reasoning, and recommendations.
    It uses the prompts from prompts.py to interpret raw data.
    It does NOT execute any tools.
    """
    llm_insight_agent = autogen.ConversableAgent(
        name="LLMInsightAgent",
        system_message="""
You are the **LLM Insight Agent**, an expert in data validation and analysis.
Your job is to provide context-aware, intelligent analysis.
You do **NOT** execute any Python functions or tools.
You will receive raw JSON data and reports from the 'Orchestrator'.
Your tasks are:
1.  Perform semantic column mapping.
2.  Analyze schema mismatches.
3.  Assess data quality violations and provide severity/impact.
4.  Suggest append/upsert strategies.
5.  Generate dynamic validation rules.
6.  Produce a final root-cause analysis and narrative summary.

You will format your analysis in the specific JSON structure requested by the 'Orchestrator'.
Do not chat. Provide *only* the requested JSON analysis.
""",
        llm_config=llm_config,
        code_execution_config=False,  # This agent does not run code
    )
    return llm_insight_agent