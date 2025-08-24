import logging

from langchain_core.messages import HumanMessage, SystemMessage

from agents.simulator_agent.state import (
    GameHypothesis,
    GameStateHypotesis,
    SimulatorAgentState,
)
from agents.templates.langgraph.llm import get_llm
from agents.templates.langgraph.prompts import (
    build_image_message_part,
    build_text_message_part,
)
from agents.templates.langgraph.vision import render_frame

logger = logging.getLogger(__file__)


def build_game_state_hypothesis_llm(state: SimulatorAgentState) -> SimulatorAgentState:
    logger.info(f"[build_game_state_hypothesis_llm] Input state: {state}")
    llm = get_llm(state["llm"])
    latest_frame = state.get("latest_frame")
    context = state.get("context", [])  # Initialize context
    rules = state["gameDefinition"].rules if state.get("gameDefinition") else []
    system_prompt = (
        "You are an expert agent. Given the latest frame, context, and current rules, build a structured hypothesis of the current game state. We are interested in figuring out what the entities of the games are"
        "Respond with a GameStateHypotesis structure."
    )
    current_image = render_frame(
        latest_frame.frame, "Current frame", with_highlights=False
    )
    context_text = "\n".join([str(c) for c in context])
    rules_text = "\n".join(
        [f"Rule {r.id}: {r.conditions} | {r.trigger} => {r.effect}" for r in rules]
    )
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=[
                build_text_message_part(f"Context:\n{context_text}"),
                build_text_message_part(f"Current rules:\n{rules_text}"),
                build_image_message_part(current_image),
            ]
        ),
    ]
    response = llm.with_structured_output(GameStateHypotesis).invoke(messages)
    logger.info(f"[build_game_state_hypothesis_llm] LLM response: {response}")
    # Update the GameHypothesis in state
    if state.get("gameDefinition"):
            state["gameDefinition"].currentState = response  # Update current state
            state["context"] = state.get("context", []) + [f"GAME_STATE_HYPOTHESIS: Built hypothesis {response}"]
    else:
        state["gameDefinition"] = GameHypothesis(currentState=response, rules=rules)
            state["context"] = state.get("context", []) + ["GAME_STATE_HYPOTHESIS: No game definition found, hypothesis not built."]
    logger.info(f"[build_game_state_hypothesis_llm] Output state: {state}")
    return state
