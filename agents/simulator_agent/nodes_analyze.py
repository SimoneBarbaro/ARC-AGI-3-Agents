from langchain_core.messages import HumanMessage, SystemMessage

from agents.simulator_agent.state import DeltaAnalysis, SimulatorAgentState
from agents.templates.langgraph.llm import get_llm
from agents.templates.langgraph.prompts import (
    build_image_message_part,
    build_text_message_part,
)
from agents.templates.langgraph.vision import render_frame


def analyze_frame_delta_llm(state: SimulatorAgentState) -> SimulatorAgentState:
    latest_frame = state["latest_frame"]
    previous_frame = state["previous_frame"]
    previous_action = None if not state["action"] else state["action"].name

    # We won't have anything to analyze on the first frame of the game
    if not previous_action or not previous_frame:
        return state

    game_hypothesis = state["gameDefinition"]
    previous_action = state["action"].name if state["action"] else None
    llm = get_llm(state["llm"]).with_structured_output(schema=DeltaAnalysis)

    # If no previous frame or action, nothing to analyze
    if not previous_frame or not previous_action:
        return state

    current_image = render_frame(
        latest_frame.frame, "Current frame", with_highlights=False
    )
    previous_image = render_frame(
        previous_frame.frame, "Previous frame", with_highlights=False
    )

    # Build prompt for LLM with vision
    system_prompt = (
        "You are an expert agent analyzing a game. "
        "You will receive two frames (before and after an action), and the current game rules as predicted by an intelligent Agent. "
        "Your job is to analyze the delta between the frames, using the rules provided, and fill the DeltaAnalysis structure. "
        "If any rule is falsified, explain why. If something unexpected happens, describe it. "
        "Use the GameHypothesis to reason about the changes."
        """
        General information:
        ## ACTIONS
        - ACTION1: Move up
        - ACTION2: Move down
        - ACTION3: Move left
        - ACTION4: Move right

        ## COLOR CODES
        0: (0, 0, 0),        # Black
        2: (255, 0, 0),      # Red
        4: (0, 255, 0),      # Green
        6: (0, 0, 255),      # Blue
        7: (255, 255, 0),    # Yellow
        8: (255, 165, 0),    # Orange
        9: (128, 0, 128),    # Purple
        10: (255, 255, 255), # White
        11: (128, 128, 128)  # Gray
        
        
        """
    )
    rules_text = "\n".join(
        [
            f"Rule {r.id}: {r.conditions} | {r.trigger} => {r.effect}"
            for r in game_hypothesis.rules
        ]
    )
    game_state_text = game_hypothesis.currentState.model_dump(mode="json")
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=[
                build_text_message_part(f"Game rules:\n{rules_text}"),
                build_text_message_part(f"Game state:\n{game_state_text}"),
                build_text_message_part(
                    "Now you will receive the current frame of the game followed by the previous one:"
                ),
                build_image_message_part(current_image),
                build_image_message_part(previous_image),
            ]
        ),
    ]

    response = llm.invoke(messages)
    # Parse response to DeltaAnalysis (assume response is structured or parseable)
    state.deltaAnalysis = response
    return state
