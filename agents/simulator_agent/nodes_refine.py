import logging

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agents.simulator_agent.state import RuleRefinement, SimulatorAgentState
from agents.templates.langgraph.llm import get_llm
from agents.templates.langgraph.prompts import build_text_message_part

logger = logging.getLogger(__name__)


class RuleValidation(BaseModel):
    """Validation object for a new rule we propose to add to the game hypothesis"""

    keep_rule: bool = Field(description="Should we keep the rule?")
    reason: str = Field(description="Describe why")


def refine_new_rule_consistency(state: SimulatorAgentState) -> SimulatorAgentState:
    logger.info(f"[refine_new_rule_consistency] Input state: {state}")
    game_def = state["gameDefinition"]
    history = state.get("frames", [])
    if not game_def.rules or not history:
        logger.info(
            "[refine_new_rule_consistency] No new rule or no history to validate."
        )
        return state
    new_rule = game_def.rules[-1]
    llm = get_llm(state["llm"]).with_structured_output(RuleValidation)
    # Build prompt for LLM to validate rule against history
    system_prompt = (
        "You are an expert agent. Validate the latest rule against the game history. "
        "If the rule is inconsistent with any observed frame or event, reply 'INCONSISTENT' and explain why. "
        "Otherwise, reply 'CONSISTENT'."
    )
    frames_text = "\n".join([str(f) for f in history])
    rule_text = f"Rule {new_rule.id}: {new_rule.conditions} | {new_rule.trigger} => {new_rule.effect}"
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=[
                build_text_message_part(f"Game history:\n{frames_text}"),
                build_text_message_part(f"Rule to validate:\n{rule_text}"),
            ]
        ),
    ]
    response = llm.invoke(messages)
    logger.info(f"[refine_new_rule_consistency] Validation response: {response}")
        if response.keep_rule:
            state["context"] = state.get("context", []) + [f"REFINE: Rule kept. Reason: {response.reason}"]
        else:
            state["context"] = state.get("context", []) + [f"REFINE: Rule rejected. Reason: {response.reason}"]
            logger.info("[refine_new_rule_consistency] Rule is inconsistent.")
            state["ruleRefinement"] = None
            game_def.rules.pop()
            state["gameDefinition"] = game_def
            state["ruleRefinement"] = RuleRefinement()
            state["ruleRefinement"].ruleId = new_rule.id
            state["ruleRefinement"].reason = response.reason
    logger.info(f"[refine_new_rule_consistency] Output state: {state}")
    return state
