import logging

from langchain_core.messages import HumanMessage, SystemMessage

from agents.simulator_agent.state import GamePlan, SimulatorAgentState
from agents.templates.langgraph.llm import get_llm
from agents.templates.langgraph.prompts import build_text_message_part

logger = logging.getLogger(__name__)


def planner_node(state: SimulatorAgentState) -> SimulatorAgentState:
    logger.info(f"[planner_node] Input state: {state}")
    game_def = state["gameDefinition"]
    llm = get_llm(state["llm"]).with_structured_output(GamePlan)
    system_prompt = "You are a planner agent. Read the rules of the game and provide a new plan to solve the game. Respond with a GamePlan structure."
    rules_text = "\n".join(
        [
            f"Rule {r.id}: {r.conditions} | {r.trigger} => {r.effect}"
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
    response = llm.with_structured_output(GamePlan).invoke(messages)
    logger.info(f"[planner_node] Generated plan: {response}")
    state["gamePlan"] = response
    logger.info(f"[planner_node] Output state: {state}")
    state["plan_source"] = "planner"
    return state
