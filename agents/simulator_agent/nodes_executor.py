import logging

from agents.simulator_agent.state import SimulatorAgentState
from agents.templates.langgraph.tools import getAction

logger = logging.getLogger(__file__)


def executor_node(state: SimulatorAgentState) -> SimulatorAgentState:
    logger.info(f"[executor_node] Input state: {state}")
    plan = state.get("gamePlan")
    if plan and plan.actions:
        action = plan.actions[0]
        logger.info(f"[executor_node] Executing action: {action}")
        state["action"] = getAction(action)
        state["gamePlan"].actions = state["gamePlan"].actions[1:]
        # Update context for controller
        state["context"] = state.get("context", []) + [f"EXECUTOR: Executed action {action}"]

    logger.info(f"[executor_node] Output state: {state}")
    return state
