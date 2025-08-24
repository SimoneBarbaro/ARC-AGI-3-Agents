import logging

from agents.simulator_agent.simulator_toolset import SimulatorToolset
from agents.simulator_agent.state import SimulatorAgentState

logger = logging.getLogger(__name__)


def rectify_falsified_rules(state: SimulatorAgentState) -> SimulatorAgentState:
    logger.info(f"[rectify_falsified_rules] Input state: {state}")
    if not state.get("deltaAnalysis", None):
        return state
    state["gameDefinition"] = SimulatorToolset.rectify_rules.invoke(
        input={
            "game_def": state["gameDefinition"],
            "delta": state["deltaAnalysis"]
        }
    )
    return state
