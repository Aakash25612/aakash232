from langgraph.graph import END
from langgraph.graph import START
from langgraph.graph import StateGraph

from onyx.agents.agent_search.dr.sub_agents.analysis_tool.dr_analysis_tool_1_branch import (
    analysis_tool_branch,
)
from onyx.agents.agent_search.dr.sub_agents.analysis_tool.dr_analysis_tool_2_act import (
    analysis_tool_act,
)
from onyx.agents.agent_search.dr.sub_agents.analysis_tool.dr_analysis_tool_3_reduce import (
    analysis_tool_reducer,
)
from onyx.agents.agent_search.dr.sub_agents.analysis_tool.dr_analysis_tool_conditional_edges import (
    branching_router,
)
from onyx.agents.agent_search.dr.sub_agents.states import SubAgentInput
from onyx.agents.agent_search.dr.sub_agents.states import SubAgentMainState
from onyx.utils.logger import setup_logger

logger = setup_logger()


def dr_analysis_tool_graph_builder() -> StateGraph:
    """LangGraph graph builder for the Analysis Tool sub-agent."""

    graph = StateGraph(state_schema=SubAgentMainState, input=SubAgentInput)

    graph.add_node("branch", analysis_tool_branch)
    graph.add_node("act", analysis_tool_act)
    graph.add_node("reducer", analysis_tool_reducer)

    graph.add_edge(start_key=START, end_key="branch")
    graph.add_conditional_edges("branch", branching_router)
    graph.add_edge(start_key="act", end_key="reducer")
    graph.add_edge(start_key="reducer", end_key=END)

    return graph
