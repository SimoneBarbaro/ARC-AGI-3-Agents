import os
import sqlite3
from typing import Any, cast

from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.store.sqlite import SqliteStore

from agents.simulator_agent.nodes_analyze import analyze_frame_delta_llm
from agents.simulator_agent.nodes_executor import executor_node
from agents.simulator_agent.nodes_explorator import explorator_node
from agents.simulator_agent.nodes_game_state_hypothesis import (
    build_game_state_hypothesis_llm,
)
from agents.simulator_agent.nodes_orchestrator import orchestrator_decision
from agents.simulator_agent.nodes_planner import planner_node
from agents.simulator_agent.nodes_rectify import rectify_falsified_rules
from agents.simulator_agent.nodes_refine import refine_new_rule_consistency
from agents.simulator_agent.nodes_simulation import simulation_node
from agents.simulator_agent.nodes_update_rules import (
    update_rules,
    update_rules_on_unexpected,
)
from agents.simulator_agent.state import SimulatorAgentState
from agents.structs import FrameData, GameAction
from agents.templates.langgraph import LangGraph
from agents.templates.langgraph.nodes import act, init


class SimulatorLangGraphAgent(LangGraph):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(llm=os.environ.get("REASONING_MODEL"), *args, **kwargs)

    def _build_workflow(self) -> StateGraph:
        # Build the graph
        workflow = StateGraph(
            SimulatorAgentState,
            input_schema=SimulatorAgentState,
            output_schema=SimulatorAgentState,
        )
        # Workflow NODES
        workflow.add_node("init", init)

        workflow.add_node("analyze_frame_delta_llm", analyze_frame_delta_llm)
        workflow.add_node(
            "build_game_state_hypothesis_llm", build_game_state_hypothesis_llm
        )
        workflow.add_node("rectify_falsified_rules", rectify_falsified_rules)

        workflow.add_node("explorator", explorator_node)
        workflow.add_node("planner", planner_node)
        workflow.add_node("simulation", simulation_node)
        workflow.add_node("executor", executor_node)
        workflow.add_node("orchestrator_decision", orchestrator_decision)
        workflow.add_node("refine_new_rule_consistency", refine_new_rule_consistency)
        workflow.add_node("update_rules_on_unexpected", update_rules_on_unexpected)
        workflow.add_node("update_rules", update_rules)
        workflow.add_node("act", act)

        # Workflow EDGES
        workflow.add_edge(START, "init")

        workflow.add_conditional_edges(
            "init",
            lambda state: state["action"] is GameAction.RESET,
            {True: END, False: "analyze_frame_delta_llm"},
        )
        workflow.add_conditional_edges(
            "analyze_frame_delta_llm",
            lambda state: state.get("deltaAnalysis") is not None,
            {True: "rectify_falsified_rules", False: "build_game_state_hypothesis_llm"},
        )
        # TODO THIS MAKES NO SENSE
        workflow.add_edge("rectify_falsified_rules", "build_game_state_hypothesis_llm")
        workflow.add_edge("build_game_state_hypothesis_llm", "update_rules")
        # If there is a current plan and no rules were falsified, skip planning and continue to execute the next step of the plan
        workflow.add_conditional_edges(
            "rectify_falsified_rules",
            lambda state: state.get("gamePlan")
            and len(state.get("gamePlan")) > 0
            and not state["deltaAnalysis"].is_unexpected,
            {True: "executor", False: "update_rules_on_unexpected"},
        )
        workflow.add_edge("update_rules_on_unexpected", "refine_new_rule_consistency")
        # Add feedback loop to update rules if refinement did not succeed
        workflow.add_conditional_edges(
            "refine_new_rule_consistency",
            lambda state: state.get("ruleRefinement"),
            {True: "update_rules_on_unexpected", False: "orchestrator_decision"},
        )
        workflow.add_conditional_edges(
            "orchestrator_decision",
            orchestrator_decision,
            {"planner": "planner", "explorator": "explorator"},
        )
        workflow.add_edge("explorator", "simulation")
        workflow.add_edge("planner", "simulation")
        workflow.add_edge("simulation", "executor")
        workflow.add_edge("executor", END)
        workflow.add_edge("act", END)

        return workflow.compile(
            store=SqliteStore(
                sqlite3.connect(
                    "memory.db",
                    check_same_thread=False,
                    isolation_level=None,  # autocommit mode
                )
            )
        )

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
            "plan_source": None,
        }

        # Execute the workflow
        output: SimulatorAgentState = self.workflow.invoke(self.agent_state)

        self.agent_state = output

        # Return the selected action
        return cast(GameAction, output["action"])
