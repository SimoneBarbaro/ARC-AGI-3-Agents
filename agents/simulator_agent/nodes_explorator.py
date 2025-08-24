import logging

from agents.simulator_agent.simulator_toolset import SimulatorToolset
from agents.simulator_agent.state import SimulatorAgentState

logger = logging.getLogger(__name__)


def explorator_node(state: SimulatorAgentState) -> SimulatorAgentState:
    state["plan_source"] = SimulatorToolset.explorator_plan.invoke(
        input={
            "game_def": state["gameDefinition"]
        }
    )
    return state
