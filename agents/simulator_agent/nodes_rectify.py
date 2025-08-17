import logging

from agents.simulator_agent.state import SimulatorAgentState

logger = logging.getLogger(__name__)


def rectify_falsified_rules(state: SimulatorAgentState) -> SimulatorAgentState:
    logger.info(f"[rectify_falsified_rules] Input state: {state}")
    delta = state["deltaAnalysis"]
    game_def = state["gameDefinition"]
    if not delta or not delta.falsifiedRules:
        logger.info("[rectify_falsified_rules] No falsified rules detected.")
        return state
    falsified_ids = {f.ruleId for f in delta.falsifiedRules}
    logger.info(f"[rectify_falsified_rules] Falsified rule IDs: {falsified_ids}")
    # Remove falsified rules
    new_rules = [r for r in game_def.rules if r.id not in falsified_ids]
    game_def.rules = new_rules
    state["gameDefinition"] = game_def
    logger.info(f"[rectify_falsified_rules] Output state: {state}")
    return state
