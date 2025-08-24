"""
SimulatorToolset: A collection of static methods for multi-agent game simulation, analysis, planning, and rule management.

This module provides tools for:
- Adding and rectifying game rules
- Simulating game plans and state hypotheses
- Planning and exploring game solutions
- Analyzing frame deltas and rolling game progress
- Visual frame analysis using LLMs and vision models

Each method is designed to interact with a modular multi-agent system, leveraging LLMs for reasoning and structured outputs.
"""
from typing import Optional, Annotated, Any

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedStore

from agents.simulator_agent.llm import get_llm
from agents.simulator_agent.state import FrameAnalysis, GameHypothesis, DeltaAnalysis, RollingAnalysis, GameRule, \
    GamePlan, GameStateHypotesis
from agents.structs import FrameData
from agents.templates.langgraph.prompts import build_text_message_part, build_image_message_part
from agents.templates.langgraph.vision import render_frame


class SimulatorToolset:
    @staticmethod
    @tool
    def save_game_definition(game_def: GameHypothesis,
                             store: Annotated[Any, InjectedStore()]):
        """
        Save the current game definition to the injected store.

        Parameters:
            game_def (GameHypothesis): The game definition object to store.
            store (InjectedStore): The injected store instance for persistence.

        Returns:
            str: Confirmation message with the saved game definition in JSON format.
        """
        store.put(("game",), "game_def", game_def)
        return f"Saved {game_def.model_dump(mode='json')}"
    @staticmethod
    @tool
    def load_game_definition(store: Annotated[Any, InjectedStore()]):
        """
        Load the current game definition from the injected store.

        Parameters:
            store (InjectedStore): The injected store instance for persistence.

        Returns:
            GameHypothesis or str: The loaded game definition object, or 'Not found' if missing.
        """
        result = store.get(("game",), "game_def")
        return result.value if result else "Not found"
    @staticmethod
    @tool
    def save_game_plan(plan: GamePlan,
                             store: Annotated[Any, InjectedStore()]):
        """
        Save the current game plan to the injected store.

        Parameters:
            plan (GamePlan): The game plan object to store.
            store (InjectedStore): The injected store instance for persistence.

        Returns:
            str: Confirmation message with the saved game plan in JSON format.
        """
        store.put(("game",), "game_plan", plan)
        return f"Saved {plan.model_dump(mode='json')}"
    @staticmethod
    @tool
    def load_game_plan(store: Annotated[Any, InjectedStore()]):
        """
        Load the current game plan from the injected store.

        Parameters:
            store (InjectedStore): The injected store instance for persistence.

        Returns:
            GamePlan or str: The loaded game plan object, or 'Not found' if missing.
        """
        result = store.get(("game",), "game_plan")
        return result.value if result else "Not found"

    @staticmethod
    @tool
    def add_rule(game_def: GameHypothesis,
                 rule_description: str) -> GameHypothesis:
        """
        Add a new rule to the game definition using a natural language description.

        Parameters:
            game_def (GameHypothesis): The current game hypothesis object, containing the state and rules of the game.
            rule_description (str): A natural language description of the rule to be added.

        Returns:
            GameHypothesis: The updated game hypothesis object with the new rule appended to its rules list.
        """
        llm = get_llm()
        system_prompt = (
            "You are an expert logical agent collaborating in a multi-agent  system. "
            "The orchestrator agent has analyzed the current game definition and determined that a new rule is needed. "
            "You will receive this rule in natural language. Your task is to translate it into a precise logical structure, strictly following the schema and conventions of the game. "
            "Carefully validate the new rule for consistency, avoid duplication, and ensure it integrates smoothly with existing rules. "
            "If the rule is ambiguous, make reasonable assumptions and document them in the output. "
            "Output only the structured rule object, no explanations."
        )
        rules_text = "\n".join([str(r) for r in game_def.rules])
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=[
                    build_text_message_part(f"Game definition: {game_def.currentState.model_dump(mode="json")}"),
                    build_text_message_part(f"Current rules:\n{rules_text}"),
                    build_text_message_part(f"New rule to add: {rule_description}")
                ]
            ),
        ]
        response = llm.with_structured_output(GameRule).invoke(messages)
        game_def.rules.append(response)
        return game_def

    @staticmethod
    @tool
    def rectify_rules(game_def: GameHypothesis, delta: DeltaAnalysis) -> GameHypothesis:
        """
        Remove falsified rules from the game definition based on delta analysis.

        Parameters:
            game_def (GameHypothesis): The current game hypothesis object, containing the state and rules of the game.
            delta (DeltaAnalysis): The delta analysis object containing information about falsified rules.

        Returns:
            GameHypothesis: The updated game hypothesis object with falsified rules removed.
        """

        if not delta or not delta.falsifiedRules:
            return game_def
        falsified_ids = {f.ruleId for f in delta.falsifiedRules}
        new_rules = [r for r in game_def.rules if r.id not in falsified_ids]
        game_def.rules = new_rules
        return game_def

    @staticmethod
    @tool
    def simulation(game_def: GameHypothesis, plan: GamePlan) -> GameStateHypotesis:
        """
        Simulate the execution of a plan on the current game definition.

        Parameters:
            game_def (GameHypothesis): The current game hypothesis object, containing the state and rules of the game.
            plan (GamePlan): The plan object containing a sequence of actions to simulate.

        Returns:
            GameStateHypotesis: The final simulated game state hypothesis after executing the plan.
        """
        llm = get_llm()
        current_state = game_def.currentState
        for idx, action in enumerate(plan.actions):
            system_prompt = (
                "You are a simulation agent in a modular  system. "
                "Given the current state, the full set of rules, and a specific action, your job is to predict the next state of the game. "
                "Use all available information, reason step-by-step, and strictly follow the rules. "
                "If the action is ambiguous or not covered by the rules, make a best-effort prediction and note any assumptions in the output. "
                "Return only the GameStateHypotesis structure, with all relevant fields populated."
            )
            rules_text = "\n".join([str(r) for r in game_def.rules])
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
            current_state = llm.with_structured_output(GameStateHypotesis).invoke(messages)
        return current_state

    @staticmethod
    @tool
    def game_state_hypothesis(game_def: GameHypothesis,
                 game_state_analysis: str) -> GameHypothesis:
        """
        Build a structured hypothesis of the current game state using the game definition and agent analysis.

        Parameters:
            game_def (GameHypothesis): The current game hypothesis object, containing the state and rules of the game.
            game_state_analysis (str): A natural language analysis of the current game state from an agent.

        Returns:
            GameHypothesis: The updated game hypothesis object with a revised current state.
        """
        llm = get_llm()
        system_prompt = (
            "You are an expert observer agent in a multi-agent  system. "
            "A previous agent has determined that the current game state hypothesis is incomplete or inaccurate. "
            "Your job is to analyze the provided game definition, rules, and agent analysis, then rebuild the game state object to better reflect reality. "
            "Identify missing elements, inconsistencies, or ambiguities, and resolve them in your output. "
            "Return only the updated GameStateHypotesis structure, with all corrections applied."
        )
        rules_text = "\n".join([str(r) for r in game_def.rules])
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=[
                    build_text_message_part(f"Game definition: {game_def.currentState.model_dump(mode="json")}"),
                    build_text_message_part(f"Current rules:\n{rules_text}"),
                    build_text_message_part(f"Analysis from agent: {game_state_analysis}")
                ]
            ),
        ]
        response = llm.with_structured_output(GameStateHypotesis).invoke(messages)
        game_def.currentState = response
        return game_def

    @staticmethod
    @tool
    def planner_plan(game_def: GameHypothesis) -> GamePlan:
        """
        Generate a plan to solve the game using the current game definition.

        Parameters:
            game_def (GameHypothesis): The current game hypothesis object, containing the state and rules of the game.

        Returns:
            GamePlan: A plan object containing a sequence of actions to solve the game.
        """
        llm = get_llm()
        system_prompt = (
            "You are a planner agent in a modular  system. "
            "Your task is to read the current game rules and state, then generate a new plan to solve the game. "
            "The plan should be logical, step-by-step, and maximize the probability of success. "
            "If the rules are incomplete or ambiguous, make reasonable assumptions and document them in the plan. "
            "Return only the GamePlan structure, with all required fields filled."
        )
        rules_text = "\n".join([str(r) for r in game_def.rules])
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
        return response
    @staticmethod
    @tool
    def explorator_plan(game_def: GameHypothesis) -> GamePlan:
        """
        Propose a plan of actions to discover new game rules using the current game definition.

        Parameters:
            game_def (GameHypothesis): The current game hypothesis object, containing the state and rules of the game.

        Returns:
            GamePlan: A plan object containing a sequence of actions to discover new rules.
        """
        llm = get_llm()
        system_prompt = (
            "You are an explorator agent in a multi-agent  system. "
            "Your job is to propose a plan of actions that will allow the agent to discover new game rules with high probability. "
            "Base your plan on the current game state and rules, and include reasoning for each action. "
            "If the environment is ambiguous, include exploratory actions and document your hypotheses. "
            "Return only the GamePlan structure, with clear expected outcomes for each action."
        )
        rules_text = "\n".join([str(r) for r in game_def.rules])
        state_text = game_def.currentState.model_dump(mode="json")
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
        return response

    @staticmethod
    @tool
    def frame_delta_analysis(
            latest_frame: FrameData, previous_frame: FrameData,
            game_hypothesis: Optional[GameHypothesis]=None) -> DeltaAnalysis:
        """
        Analyze the delta between two frames using the current game hypothesis.

        Parameters:
            latest_frame (FrameData): The most recent frame data object.
            previous_frame (FrameData): The previous frame data object.
            game_hypothesis (Optional[GameHypothesis]): The current game hypothesis object, if available.

        Returns:
            DeltaAnalysis: An object describing the changes and rule violations between frames.
        """
        llm = get_llm()
        current_image = render_frame(
            latest_frame.frame, "Current frame", with_highlights=False
        )
        previous_image = render_frame(
            previous_frame.frame, "Previous frame", with_highlights=False
        )
        rules_text = "\n".join(
            [
                f"Rule {r.id}: {r.conditions} | {r.trigger} => {r.effect}"
                for r in getattr(game_hypothesis, "rules", [])
            ]
        ) if game_hypothesis else "No rules found so far"
        game_state_text = game_hypothesis.currentState.model_dump(mode="json") if game_hypothesis else "No game state hypotesis was formulated yet"
        system_prompt = (
            "You are an expert agent specializing in frame analysis for . "
            "You will receive two frames (before and after an action), along with the current game rules and hypothesis. "
            "Your job is to analyze the delta between the frames, identify any rule violations, unexpected changes, or falsified rules, and fill out the DeltaAnalysis structure. "
            "Provide clear reasoning for each detected change, and document any uncertainties or edge cases. "
            "Return only the DeltaAnalysis structure, with all relevant fields completed."
        )
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=[
                    build_text_message_part(f"Game rules:\n{rules_text}"),
                    build_text_message_part(f"Game state:\n{game_state_text}"),
                    build_text_message_part("Now you will receive the current frame of the game followed by the previous one:"),
                    build_image_message_part(current_image),
                    build_image_message_part(previous_image),
                ]
            ),
        ]
        return llm.with_structured_output(DeltaAnalysis).invoke(messages)

    @staticmethod
    @tool
    def rolling_analysis(
            frame_analysis: FrameAnalysis,
            delta_analysis: Optional[DeltaAnalysis]=None,
            game_hypothesis: Optional[GameHypothesis]=None,
            previous_rolling_analysis: Optional[RollingAnalysis]=None) -> RollingAnalysis:
        """
        Summarize the rolling analysis of the game so far, including frame and delta analysis.

        Parameters:
            frame_analysis (FrameAnalysis): The analysis object for the current frame.
            delta_analysis (Optional[DeltaAnalysis]): The delta analysis object, if available.
            game_hypothesis (Optional[GameHypothesis]): The current game hypothesis object, if available.
            previous_rolling_analysis (Optional[RollingAnalysis]): The previous rolling analysis object, if available.

        Returns:
            RollingAnalysis: An object summarizing the rolling analysis of the game so far.
        """
        llm = get_llm()
        rules_text = "\n".join(
            [str(r) for r in getattr(game_hypothesis, "rules", [])]
        ) if game_hypothesis else "No rules found so far"
        game_state_text = game_hypothesis.currentState.model_dump(mode="json") if game_hypothesis else "No game state hypothesis was formulated yet"
        rolling_analysis_text = previous_rolling_analysis.model_dump(mode="json") if previous_rolling_analysis else "No Analysis"
        delta_analysis_text = delta_analysis.model_dump(mode="json") if delta_analysis else "No previous analysis"
        system_prompt = (
            "You are a rolling analysis agent in a modular  system. "
            "Your job is to summarize the progress of the game so far, integrating frame analysis, delta analysis, and the current hypothesis. "
            "Highlight key discoveries, rule changes, and any unresolved ambiguities. "
            "If previous analyses exist, compare and contrast them for trends or anomalies. "
            "Return only the RollingAnalysis structure, with a clear summary and all required fields."
        )
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=[
                    build_text_message_part(f"Game rules:\n{rules_text}"),
                    build_text_message_part(f"Game state:\n{game_state_text}"),
                    build_text_message_part(f"Our analysis so far: {rolling_analysis_text}"),
                    build_text_message_part(f"Current frame analysis: {getattr(frame_analysis, 'model_dump', lambda mode=None: str(frame_analysis))(mode='json')}"),
                    build_text_message_part(f"Diff from previous frame analysis: {delta_analysis_text}"),
                ]
            ),
        ]
        return llm.with_structured_output(RollingAnalysis).invoke(messages)

    @staticmethod
    @tool
    def frame_analysis(latest_frame: FrameData, previous_analysis: Optional[FrameAnalysis] = None):
        """
        Perform a detailed visual analysis of the latest game frame using an LLM with vision capabilities.

        Parameters:
            latest_frame (FrameData): The most recent frame data object to analyze.
            previous_analysis (Optional[FrameAnalysis]): The previous frame's analysis, used for stylistic consistency.

        Returns:
            FrameAnalysis: An object containing a thorough description and reasoning about the current frame.
        """
        if previous_analysis is not None:
            previous_analysis_text = previous_analysis.description
        else:
            previous_analysis_text = ""
        llm = get_llm()

        current_image = render_frame(
            latest_frame.frame, "Current frame", with_highlights=False
        )
        # Build prompt for LLM with vision
        system_prompt = (
            "You are an expert visual analysis agent in a modular  system. "
            "You will receive a frame from a game for which you do not know the rules. "
            "Describe the frame in great detail, identifying objects, their positions, colors, and any patterns or anomalies. "
            "Highlight your reasoning, including any assumptions, hypotheses, and how they could be falsified. "
            "Reference the provided color codes and possible actions. "
            "If the frame is ambiguous, document your uncertainty and propose possible interpretations. "
            "Return only the FrameAnalysis structure, with a thorough and consistent description. "
            "General information: The game is an IQ puzzle; rules are not given but can be discovered by exploration and logical reasoning. Shapes generally map to objects, and colors have distinct meanings. "
            "Actions available: keyboard arrows, spacebar, grid clicks. Color codes: 0=Black, 2=Red, 4=Green, 6=Blue, 7=Yellow, 8=Orange, 9=Purple, 10=White, 11=Gray."
        )
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=[
                    build_text_message_part(f"This is your previous analysis (of the previous frame), please keep your new analysis VERY consistent with the style of the previous analysis. Previous analysis: {previous_analysis_text}"),
                    build_image_message_part(current_image),
                ]
            ),
        ]
        return llm.with_structured_output(FrameAnalysis).invoke(messages)