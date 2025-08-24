import logging
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from agents.simulator_agent.state import SimulatorAgentState
from agents.simulator_agent.llm import get_llm
from agents.templates.langgraph.prompts import build_text_message_part

logger = logging.getLogger(__file__)


class ControllerDecision(BaseModel):
    next_node: str = Field(description="The name of the next node to execute.")
    reason: str = Field(description="Reason for choosing this node.")

NODE_NAMES = [
    "analyze_frame_delta_llm",
    "build_game_state_hypothesis_llm",
    "rectify_falsified_rules",
    "update_rules",
    "update_rules_on_unexpected",
    "refine_new_rule_consistency",
    "planner",
    "explorator",
    "simulation",
    "executor",
    "act",
    "THINK"
]

def agent_controller(state: SimulatorAgentState) -> str:
    """
    Uses LLM to reason about the current state and context, then selects the next node to execute.
    Optionally updates state["context"] for short-term memory.
    Returns the name of the next node.
    """
    logger.info(f"[agent_controller] Input state: {state}")
    from langchain_core.messages import ToolMessage
    from agents.templates.langgraph.tools import all_tools
    llm = get_llm().with_structured_output(ControllerDecision)
    # Only allow tool calls for think, observe, delete_observation
    allowed_tools = {"think", "observe", "delete_observation"}
    controller_action = state.get("controller_action")
    tool_call = None
    tool_args = None
    if controller_action == "THINK":
        tool_call = "think"
        tool_args = {"thought": f"Controller reflecting on context: {state.get('context', [])}"}
    elif controller_action == "OBSERVE":
        tool_call = "observe"
        tool_args = {"observation": f"Controller observed: {state.get('context', [])}"}
    elif controller_action == "DELETE_OBSERVATION":
        obs_id = state.get("observation_id")
        if obs_id:
            tool_call = "delete_observation"
            tool_args = {"id": obs_id}
    # Use LangChain tool calling pattern as in act
    if tool_call and tool_call in allowed_tools:
        tool = next((t for t in all_tools if t.name == tool_call), None)
        if tool:
            # Simulate a tool call id
            tool_call_id = f"controller-{tool_call}"
            result = tool.invoke(tool_args)
            state["context"] = state.get("context", []) + [
                ToolMessage(content=str(result), tool_call_id=tool_call_id)
            ]
    # Summarize context if it gets too long
    context = state.get("context", [])
    MAX_CONTEXT_LENGTH = 10
    if len(context) > MAX_CONTEXT_LENGTH:
        # Use LLM to summarize context
        summary_prompt = "Summarize the following agent context in 2-3 sentences for short-term memory."
        context_text = "\n".join([str(c) for c in context])
        messages = [
            SystemMessage(content=summary_prompt),
            HumanMessage(content=context_text)
        ]
        summary = get_llm().invoke(messages)
        # Replace context with summary
        state["context"] = [f"CONTEXT_SUMMARY: {summary}"]
        logger.info(f"[agent_controller] Context summarized: {summary}")
    node_descriptions = {
        "analyze_frame_delta_llm": "Analyze the latest frame and detect changes, anomalies, or new information.",
        "build_game_state_hypothesis_llm": "Build or update the agent's hypothesis about the current game state using LLM reasoning.",
        "rectify_falsified_rules": "Remove or rectify any rules that have been falsified by recent observations.",
        "update_rules": "Propose new or updated rules for the game based on recent evidence.",
        "update_rules_on_unexpected": "Handle unexpected events by updating or proposing new rules.",
        "refine_new_rule_consistency": "Validate the latest rule for consistency against the game history and remove if inconsistent.",
        "planner": "Create a plan to solve the game using the current rules and state.",
        "explorator": "Propose a plan to explore the game and discover new rules or entities.",
        "simulation": "Simulate the execution of a plan and predict the resulting game state.",
        "executor": "Execute the next action in the current plan.",
        "act": "Select and perform an action based on the current state.",
        "THINK": "Pause and reflect. Use LLM to reason about the situation, update context, and decide next steps."
    }
    system_prompt = (
        "You are an autonomous agent controller. Based on the current state, context, and available nodes, "
        "select the most appropriate next node to execute. "
        "Available nodes and their descriptions:\n" +
        "\n".join([f"- {name}: {desc}" for name, desc in node_descriptions.items()]) +
        "\nIf you need to pause and reflect, choose 'THINK'. Reply ONLY with the node name and a reason for your choice."
    )
    state_summary = str(state)
    context_text = "\n".join([str(c) for c in state.get("context", [])])
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=[
            build_text_message_part(f"State summary:\n{state_summary}"),
            build_text_message_part(f"Context:\n{context_text}"),
        ])
    ]
    response = llm.invoke(messages)
    next_node = response.next_node.strip()
    reason = response.reason.strip()
    logger.info(f"[agent_controller] Selected next node: {next_node} | Reason: {reason}")
    # Feedback loop: if THINK, update context and re-enter controller
    if next_node == "THINK":
        state["context"] = state.get("context", []) + [f"THINK: {reason}"]
        logger.info(f"[agent_controller] THINK: Updated context with reflection.")
        return "controller"
    # For all other nodes, append the reason to context
    state["context"] = state.get("context", []) + [f"ROUTE: {next_node} | {reason}"]
    return next_node
