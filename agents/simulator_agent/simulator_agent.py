import os
import sqlite3
from typing import Any, cast

from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.prebuilt import create_react_agent
from langgraph.store.sqlite import SqliteStore

from agents.simulator_agent.llm import get_llm
from agents.simulator_agent.nodes_analyze import analyze_frame_delta_llm, analyze_frame, analysis_summary
from agents.simulator_agent.nodes_controller import agent_controller
from agents.simulator_agent.nodes_executor import executor_node
from agents.simulator_agent.simulator_toolset import SimulatorToolset
from agents.simulator_agent.state import SimulatorAgentState, GamePlan
from agents.structs import FrameData, GameAction
from agents.templates.langgraph import LangGraph
from agents.templates.langgraph.nodes import init


class SimulatorLangGraphAgent(LangGraph):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(llm=os.environ.get("REASONING_MODEL"), *args, **kwargs)

    def _build_analysis_workflow(self):
        # Build the graph
        workflow = StateGraph(
            SimulatorAgentState,
            input_schema=SimulatorAgentState,
            output_schema=SimulatorAgentState,
        )
        # Workflow NODES

        workflow.add_node("analyze_frame", analyze_frame)
        workflow.add_node("analyze_frame_delta_llm", analyze_frame_delta_llm)
        workflow.add_node("analysis_summary", analysis_summary)
        workflow.add_edge(START, "analyze_frame")
        workflow.add_edge(START, "analyze_frame_delta_llm")
        workflow.add_edge("analyze_frame", END)
        workflow.add_edge("analyze_frame_delta_llm", END)
        return workflow.compile()


    def _build_static_workflow(self) -> StateGraph:
        # Build the graph
        workflow = StateGraph(
            SimulatorAgentState,
            input_schema=SimulatorAgentState,
            output_schema=SimulatorAgentState,
        )
        # Workflow NODES
        workflow.add_node("init", init)

        workflow.add_node("controller", create_react_agent(
            get_llm(),
            response_format=SimulatorAgentState
        ))
        workflow.add_node("analysis", self._build_analysis_workflow())
        workflow.add_node("hypothesis", self._build_hypothesis_workflow())
        workflow.add_node("planner", self._build_planner_workflow())
        workflow.add_node("explorer", self._build_explorer_workflow())
        workflow.add_node("simulation", self._build_simulation_workflow())
        workflow.add_node("executor", executor_node)

        # Workflow EDGES
        workflow.add_edge(START, "analysis")
        workflow.add_edge("analysis", "hypothesis")
        workflow.add_edge("hypothesis", "controller")

        # Controller decides next node
        workflow.add_conditional_edges("controller", agent_controller, {
            "hypothesis": "hypothesis",
            "planner": "planner",
            "explorer": "explorer",
            "simulation": "simulation",
            "executor": "executor"
        })
        # After each node, return to controller
        for node in [
            "hypothesis",
            "planner",
            "explorer",
            "simulation"
        ]:
            workflow.add_edge(node, "controller")
        workflow.add_edge("executor", END)

        return workflow.compile(
            store=SqliteStore(
                sqlite3.connect(
                    "memory.db",
                    check_same_thread=False,
                    isolation_level=None,  # autocommit mode
                )
            )
        )

    def _build_react_workflow(self):
        return create_react_agent(
            get_llm(),
            response_format=GamePlan,
            store=SqliteStore(
                sqlite3.connect(
                    "memory.db",
                    check_same_thread=False,
                    isolation_level=None,  # autocommit mode
                )
            ),
        tools=[SimulatorToolset.explorator_plan, SimulatorToolset.planner_plan,
                   SimulatorToolset.simulation, SimulatorToolset.frame_analysis,
                   SimulatorToolset.rolling_analysis, SimulatorToolset.frame_delta_analysis,
                   SimulatorToolset.add_rule, SimulatorToolset.game_state_hypothesis, SimulatorToolset.rectify_rules,
                   SimulatorToolset.save_game_definition, SimulatorToolset.load_game_definition,
                   SimulatorToolset.save_game_plan, SimulatorToolset.load_game_plan],
            prompt="""
            You are playing a video game.
            
            Your ultimate goal is to understand the rules of the game and explain them to your colleagues.
            
            The game is complex, and may look like an IQ test.
            
            You need to determine how the game works on your own.
            
            To do so, we will provide you with a view of the game corresponding to the bird-eye view of the game, along with the raw grid data.
            
            General information:
            The game will be some sort of IQ puzzle, no rules are given but they can be discovered by exploration and using logical reasoning.
            It will be simple for a human, so shapes generally map to objects and colors have different meanings to each other.
            You are not meant to understand it at the first try, so always keep track of what assumptions you make about the game and how you can falsify them 
            ## ACTIONS
            All or usually only some of these actions will be available

            - ACTION1: keyboard arrow up
            - ACTION2: keyboard arrow down
            - ACTION3: keyboard arrow left
            - ACTION4: keyboard arrow right
            - ACTION5: spacebar
            - ACTION6: click on grid at (x, y)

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

            Use the tools available to you to create and keep updated your knowledge of the game rules and entities, 
            then proceed to build a plan of actions and use the simulator tool validate your plan against the rules of the game you are building.
            Finally, pass control to the executor which will execute the first step of your plan into the real game.
            """
        )

    def _build_workflow(self) -> StateGraph:
        return self._build_static_workflow()

    def choose_action(
        self, frames: list[FrameData], latest_frame: FrameData
    ) -> GameAction:
        """Choose action using LangGraph workflow."""

        # Prepare state for the graph
        self.agent_state = {
            **self.agent_state,
            "context": [],
            "frames": frames,
            "latest_frame": latest_frame,
            "previous_frame": self.agent_state["latest_frame"],
            "deltaAnalysis": None,
            "ruleRefinement": None,
            "plan_source": None
        }

        # Execute the workflow
        output: SimulatorAgentState = self.workflow.invoke(self.agent_state)

        self.agent_state = output

        # Return the selected action
        return cast(GameAction, output["action"])
