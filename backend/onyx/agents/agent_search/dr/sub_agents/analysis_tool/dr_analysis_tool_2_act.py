import json
from datetime import datetime
from typing import Any
from typing import cast

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import StreamWriter

from onyx.agents.agent_search.dr.sub_agents.states import BranchInput
from onyx.agents.agent_search.dr.sub_agents.states import BranchUpdate
from onyx.agents.agent_search.dr.sub_agents.states import IterationAnswer
from onyx.agents.agent_search.models import GraphConfig
from onyx.agents.agent_search.shared_graph_utils.utils import (
    get_langgraph_node_log_string,
)
from onyx.configs.agent_configs import TF_DR_TIMEOUT_SHORT
from onyx.prompts.dr_prompts import CUSTOM_TOOL_PREP_PROMPT
from onyx.prompts.dr_prompts import CUSTOM_TOOL_USE_PROMPT
from onyx.tools.tool_implementations.analysis.analysis_tool import AnalysisTool
from onyx.tools.tool_implementations.analysis.analysis_tool import AnalysisToolResult
from onyx.utils.logger import setup_logger

logger = setup_logger()


def analysis_tool_act(
    state: BranchInput,
    config: RunnableConfig,
    writer: StreamWriter = lambda _: None,
) -> BranchUpdate:
    """Execute the Analysis Tool with any files supplied by the user."""

    node_start_time = datetime.now()
    iteration_nr = state.iteration_nr
    parallelization_nr = state.parallelization_nr

    if not state.available_tools:
        raise ValueError("available_tools is not set")

    tool_key = state.tools_used[-1]
    analysis_tool_info = state.available_tools[tool_key]
    analysis_tool = cast(AnalysisTool | None, analysis_tool_info.tool_object)

    if analysis_tool is None:
        raise ValueError("analysis_tool is not set")

    branch_query = state.branch_question
    if not branch_query:
        raise ValueError("branch_query is not set")

    graph_config = cast(GraphConfig, config["metadata"]["config"])
    base_question = graph_config.inputs.prompt_builder.raw_user_query

    logger.debug(
        "Tool call start for %s %s.%s at %s",
        analysis_tool.llm_name,
        iteration_nr,
        parallelization_nr,
        datetime.now(),
    )

    tool_args: dict[str, Any] | None = None
    if graph_config.tooling.using_tool_calling_llm:
        tool_use_prompt = CUSTOM_TOOL_PREP_PROMPT.build(
            query=branch_query,
            base_question=base_question,
            tool_description=analysis_tool_info.description,
        )
        tool_calling_msg = graph_config.tooling.primary_llm.invoke(
            tool_use_prompt,
            tools=[analysis_tool.tool_definition()],
            tool_choice="required",
            timeout_override=TF_DR_TIMEOUT_SHORT,
        )

        if isinstance(tool_calling_msg, AIMessage) and tool_calling_msg.tool_calls:
            tool_args = tool_calling_msg.tool_calls[0].get("args")
        else:
            logger.warning(
                "Tool-calling LLM did not emit a tool call for Analysis Tool"
            )

    if tool_args is None:
        tool_args = analysis_tool.get_args_for_non_tool_calling_llm(
            query=branch_query,
            history=[],
            llm=graph_config.tooling.primary_llm,
            force_run=True,
        )

    if tool_args is None:
        raise ValueError("Failed to obtain tool arguments from LLM")

    if "files" in tool_args:
        tool_args = {key: value for key, value in tool_args.items() if key != "files"}

    override_kwargs = {"files": graph_config.inputs.files or []}

    tool_responses = list(
        analysis_tool.run(override_kwargs=override_kwargs, **tool_args)
    )

    analysis_result_obj: AnalysisToolResult | None = None
    for response in tool_responses:
        if isinstance(response.response, AnalysisToolResult):
            analysis_result_obj = response.response
            break

    if analysis_result_obj is None:
        raise ValueError("Analysis tool did not return a valid result")

    final_result = analysis_tool.final_result(*tool_responses)
    tool_result_str = json.dumps(final_result, ensure_ascii=False)

    tool_str = (
        f"Tool used: {analysis_tool.display_name}\n"
        f"Description: {analysis_tool_info.description}\n"
        f"Result: {tool_result_str}"
    )

    tool_summary_prompt = CUSTOM_TOOL_USE_PROMPT.build(
        query=branch_query,
        base_question=base_question,
        tool_response=tool_str,
    )
    answer_string = str(
        graph_config.tooling.primary_llm.invoke(
            tool_summary_prompt,
            timeout_override=TF_DR_TIMEOUT_SHORT,
        ).content
    ).strip()

    artifact_file_ids = [
        artifact.file_id
        for artifact in analysis_result_obj.artifacts
        if artifact.file_id
    ]

    logger.debug(
        "Tool call end for %s %s.%s at %s",
        analysis_tool.llm_name,
        iteration_nr,
        parallelization_nr,
        datetime.now(),
    )

    return BranchUpdate(
        branch_iteration_responses=[
            IterationAnswer(
                tool=analysis_tool.llm_name,
                tool_id=analysis_tool_info.tool_id,
                iteration_nr=iteration_nr,
                parallelization_nr=parallelization_nr,
                question=branch_query,
                answer=answer_string,
                claims=[],
                cited_documents={},
                reasoning="",
                additional_data=None,
                response_type="json",
                data=final_result,
                file_ids=artifact_file_ids or None,
            )
        ],
        log_messages=[
            get_langgraph_node_log_string(
                graph_component="analysis_tool",
                node_name="tool_calling",
                node_start_time=node_start_time,
            )
        ],
    )
