import logging
from typing import List

from langchain_core.messages import HumanMessage, SystemMessage

from agents.simulator_agent.state import GameRule, SimulatorAgentState
from agents.templates.langgraph.llm import get_llm
from agents.templates.langgraph.prompts import (
    build_image_message_part,
    build_text_message_part,
)
from agents.templates.langgraph.vision import render_frame

logger = logging.getLogger(__name__)


def update_rules(state: SimulatorAgentState) -> SimulatorAgentState:
    logger.info(f"[update_rules] Input state: {state}")
    delta = state["deltaAnalysis"]
    game_def = state["gameDefinition"]
    llm = get_llm(state["llm"])
    system_prompt = "You are an expert agent. Try to figure out the rules of the game given the past few observations"
    rules_text = "\n".join(
        [
            f"Rule {r.id}: {r.conditions} | {r.trigger} => {r.effect}"
            for r in game_def.rules
        ]
    )
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=[
                build_text_message_part(f"Current rules:\n{rules_text}"),
                build_image_message_part(
                    render_frame(
                        state["latest_frame"].frame,
                        "Current frame",
                        with_highlights=False,
                    )
                ),
            ]
        ),
    ]
    response = llm.with_structured_output(GameRule).invoke(messages)
    logger.info(f"[update_rules] Proposed new rules: {response}")
    game_def.rules.append(response)
    state["gameDefinition"] = game_def
    state["context"] = state.get("context", []) + [f"UPDATE_RULES: Proposed new rule {response}"]
    logger.info(f"[update_rules] Output state: {state}")
    return state


def update_rules_on_unexpected(state: SimulatorAgentState) -> SimulatorAgentState:
    logger.info(f"[update_rules_on_unexpected] Input state: {state}")
    delta = state["deltaAnalysis"]
    game_def = state["gameDefinition"]
    if not delta or not delta.is_unexpected:
        logger.info("[update_rules_on_unexpected] No unexpected event detected.")
        return state
    llm = get_llm(state["llm"])
    system_prompt = (
        "You are an expert agent. The game has produced an unexpected event. "
        "Given the current rules and the unexpected event, propose a new or updated rule that explains the event. "
        "Respond with a single rule in structured format (id, involvedEntities, conditions, trigger, effect, is_verified)."
    )
    rules_text = "\n".join(
        [
            f"Rule {r.id}: {r.conditions} | {r.trigger} => {r.effect}"
            for r in game_def.rules
        ]
    )
    event_text = delta.unexpectedEvents or delta.description
    logger.info(f"[update_rules_on_unexpected] Unexpected event: {event_text}")
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=[
                build_text_message_part(f"Current rules:\n{rules_text}"),
                build_text_message_part(f"Unexpected event:\n{event_text}"),
            ]
        ),
    ]
    response = llm.with_structured_output(GameRule).invoke(messages)
    logger.info(f"[update_rules_on_unexpected] Proposed new rule: {response}")
    game_def.rules.append(response)
    state["gameDefinition"] = game_def
    logger.info(f"[update_rules_on_unexpected] Output state: {state}")
    return state
