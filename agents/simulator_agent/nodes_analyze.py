from agents.simulator_agent.simulator_toolset import SimulatorToolset
from agents.simulator_agent.state import SimulatorAgentState


def analyze_frame(state: SimulatorAgentState) -> SimulatorAgentState:
    state["frameAnalysis"] =  SimulatorToolset.frame_analysis.invoke(
        input={
            "latest_frame": state["latest_frame"],
            "previous_analysis": state.get("frameAnalysis", None)
        }
    )
    return state


def analyze_frame_delta_llm(state: SimulatorAgentState) -> SimulatorAgentState:
    state["deltaAnalysis"] = SimulatorToolset.frame_delta_analysis.invoke(
        input={
            "latest_frame": state["latest_frame"],
            "previous_frame": state["previous_frame"],
            "previous_action": state["action"].name if state["action"] else None,
            "game_hypothesis": state.get("gameDefinition", None),
            "previous_analysis": state.get("deltaAnalysis", None)
        }
    )
    return state

def analysis_summary(state: SimulatorAgentState) -> SimulatorAgentState:
    state["rollingAnalysis"] = SimulatorToolset.rolling_analysis.invoke(
        input={
            "frame_analysis": state["frameAnalysis"],
            "delta_analysis": state.get("deltaAnalysis", None),
            "game_hypothesis": state.get("gameDefinition", None),
            "previous_rolling_analysis": state.get("rollingAnalysis", None)
        }
    )
    return state