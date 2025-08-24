import logging

from langchain_core.messages import HumanMessage, SystemMessage

from agents.simulator_agent.state import GameStateHypotesis, SimulatorAgentState
from agents.templates.langgraph.llm import get_llm
from agents.templates.langgraph.prompts import build_text_message_part

logger = logging.getLogger(__name__)


def simulation_node(state: SimulatorAgentState) -> str:
    logger.info(f"[simulation_node] Input state: {state}")
    plan = state.get("gamePlan")
    game_def = state.get("gameDefinition")
    llm = get_llm(state["llm"])
    if not plan or not plan.actions:
        logger.info(
            "[simulation_node] No plan or actions found, returning to plan source."
        )
        return state.get("plan_source", "explorator")
    current_state = game_def.currentState
    expected_end_state = plan.expectedEndState
    simulation_results = []
    # Simulate each action step by step
    for idx, action in enumerate(plan.actions):
        system_prompt = "You are a simulation agent. Given the current state, rules, and an action, predict the next state of the game. Respond with a GameStateHypotesis structure."
        rules_text = "\n".join(
            [
                f"Rule {r.id}: {r.conditions} | {r.trigger} => {r.effect}"
                for r in game_def.rules
            ]
        )
        state_text = current_state.model_dump(mode="json")
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=[
                    build_text_message_part(f"Current state:\n{state_text}"),
                    build_text_message_part(f"Game rules:\n{rules_text}"),
                    build_text_message_part(f"Action to simulate: {action}"),
                ]
            ),
        ]
        logger.info(
            f"[simulation_node] Simulating step {idx + 1}/{len(plan.actions)}: {action}"
        )
        response = llm.with_structured_output(GameStateHypotesis).invoke(messages)
        logger.info(f"[simulation_node] Predicted state: {response}")
        simulation_results.append(f"SIMULATION: Step {idx+1} Action {action} -> State {response}")
        current_state = response
    # After simulating all actions, check if we reached the expected end state
    state["context"] = state.get("context", []) + simulation_results
    if current_state == expected_end_state:
        logger.info("[simulation_node] Plan succeeded, proceeding to executor.")
        return "executor"
    else:
        logger.info("[simulation_node] Plan failed, returning to plan source.")
        return state.get("plan_source", "explorator")
