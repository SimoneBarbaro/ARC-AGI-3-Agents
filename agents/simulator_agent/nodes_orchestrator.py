from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agents.simulator_agent.state import SimulatorAgentState
from agents.simulator_agent.llm import get_llm
from agents.templates.langgraph.prompts import build_text_message_part


class OrchestratorChoice(BaseModel):
    reason: str = Field(
        description="Why we should explore or we should instead plan a solution"
    )


class OrchestratorChoiceExplore(OrchestratorChoice):
    """We choose to explore because we are missing information on how the game works"""

    pass


class OrchestratorChoicePlan(OrchestratorChoice):
    """We choose to plan a solution because we think we have all necessary information on how the game works"""

    pass


def orchestrator_decision(state: SimulatorAgentState) -> str:
    game_def = state["gameDefinition"]
    llm = get_llm().with_structured_output(
        OrchestratorChoiceExplore | OrchestratorChoicePlan
    )
    # Build prompt for LLM to decide solvability
    system_prompt = (
        "You are an expert agent. Given the current game state and rules, decide if the game is solvable. "
        "If solvable, reply 'PLANNER'. If not, reply 'EXPLORATOR'."
    )
    rules_text = "\n".join(
        [
            str(r)
            for r in game_def.rules
        ]
    )
    state_text = str(game_def.currentState)
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=[
                build_text_message_part(f"Game state:\n{state_text}"),
                build_text_message_part(f"Game rules:\n{rules_text}"),
            ]
        ),
    ]
    response = llm.invoke(messages)
    if isinstance(response, OrchestratorChoicePlan):
        state["context"] = state.get("context", []) + [f"ORCHESTRATOR: Chose planner. Reason: {response.reason}"]
        return "planner"
    else:
        state["context"] = state.get("context", []) + [f"ORCHESTRATOR: Chose explorator. Reason: {response.reason}"]
        return "explorator"
