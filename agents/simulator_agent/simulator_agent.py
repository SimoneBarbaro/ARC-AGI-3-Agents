import sqlite3
from typing import List, Optional

from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.store.sqlite import SqliteStore
from pydantic import BaseModel, Field

from agents.structs import GameAction
from agents.templates.langgraph import LangGraph
from agents.templates.langgraph.nodes import act, init
from agents.templates.langgraph.schema import AgentState


class GameEntityType(BaseModel):
    """A class describing a specific type of entity found inside the game"""

    id: str = Field(
        description="Unique Id to help keep track of this specific entity type"
    )
    short_description: str = Field(
        description="Brief description of the entity", min_length=5, max_length=500
    )
    role: str = Field(
        description="What is the role of this entity in the game",
        min_length=5,
        max_length=500,
    )


class GameEntity(BaseModel):
    """A specific type of entity inside the game"""

    id: str = Field(description="Unique Id to help keep track of this specific entity")
    entityType: str = Field(description="The identifier of the entity type")


class GameRule(BaseModel):
    """A discovered rule about the game. A rule must be
    - Simple: it describes a single interaction in the game, involving very few entities and conditions
    - Atomic: it does not depend on many other conditions to apply
    - Universal: it is always true, not time dependent
    - Predictable: given a starting condition and an action, it will always have a deterministic, predictable outcome, not random and the effects are not hidden
    - General: the rule affects all entities of the given entity type that are involved in the rule, there are no exceptions
    - Falsifiable: there must be a way to falsify the rule with an action or a sequence of actions
    """

    id: str = Field(description="Unique Id to help keep track of this specific rule")
    involvedEntities: List[str] = Field(
        description="The list of all the entities affected by this rule, identified by their unique type",
        min_length=1,
    )
    conditions: str = Field(
        description="What is the state of the game such that the rule applies"
    )
    trigger: str = Field(description="What must happen so that the rule applies")
    effect: str = Field(
        description="In what way will the rule affect the entities involved"
    )
    is_verified: bool = Field(
        default=False,
        description="Did we run a successful experiment in the game that verified this rule (we failed to falsify it)",
    )


class GameStateHypotesis(BaseModel):
    """Describes in structured form the current state of the game as it is understood by the agent"""

    entityTipes: List[GameEntityType] = Field(
        description="What are all the entity types present in this game?"
    )
    entities: List[GameEntity] = Field(
        description="What are all the actual entities of this game?"
    )


class GameHypothesis(BaseModel):
    """Container of the state of the game and the rules as it is understood by the agent"""

    currentState: GameStateHypotesis = Field(description="The state of the game")
    rules: List[GameRule] = Field(description="What are the rules of the game")


class GamePlan(BaseModel):
    """A plan detailing how to solve the game given the rules so far"""

    currentState: GameStateHypotesis = Field(
        description="The state of the game from which we start the plan"
    )
    expectedEndState: GameStateHypotesis = Field(
        description="The state of the game we except to find after we execute the plan"
    )
    detail: str = Field(
        description="Detailed description of the plan, with reasoning",
        min_length=10,
        max_length=2000,
    )
    actions: List[GameAction] = Field(
        description="The planned actions to take step by step", min_length=1
    )


class RuleFailure(BaseModel):
    ruleId: str = Field(description="The identifier of the rule that failed")
    failureExplanation: str = Field(
        description="A brief explanation of what was supposed to happen according to this rule and what happened instead"
    )


class DeltaAnalysis(BaseModel):
    """Analysis of a delta between the current frame and the previous fram, based on an action taken and the rules understanding of the game so far"""

    description: str = Field(description="Text description of what changed in the game")
    triggeredRules: List[str] = Field(
        description="Set of rules that triggered as expected during this delta"
    )
    falsifiedRules: List[RuleFailure] = Field(
        description="Set of rules that did not work as expected and so need to be revised",
        default=[],
        min_length=0,
    )
    currentState: GameStateHypotesis = Field(
        description="The current state of the game as it is understood in the current frame analyzed"
    )
    is_unexpected: bool = Field(
        default=False,
        description="Did something unexpected happen that was not predicted by the rules hypothesis?",
    )
    unexpectedEvents: Optional[str] = Field(
        default=None,
        description="What happened that was not expected to happen by the rules hypothesis",
    )


class SimulatorAgentState(AgentState):
    gameDefinition: GameHypothesis
    gamePlan: Optional[GamePlan]
    deltaAnalysis: Optional[DeltaAnalysis]


class SimulatorLangGraphAgent(LangGraph):
    def _build_workflow(self) -> StateGraph:
        # Build the graph
        workflow = StateGraph(
            SimulatorAgentState,
            input_schema=SimulatorAgentState,
            output_schema=SimulatorAgentState,
        )

        workflow.add_node("init", init)
        # TODO add a node that analyzes the current frame and the previous frame + the current game and fills the deltaAnalisis field, it will be based on a LLM with vision capabilities that will receive the two frames as base64 converted images in a way similar to the analyze_frame_delta class but the game rules will be based on the GameHypothesis rathar than being hardcoded by hand
        # TODO add a node that, if the delta analysis contains falsified rules, will find those rules in the gameDefinition field and remove them or rectify them
        # TODO add a node that, given the delta analysis where is_unexpected is true, will work on updating the rules of the game
        # TODO a refinement node that check back on the history of the game so far to validate that the new added rule is consistent, if not it will feed back to the previous node for refinement
        # TODO add a orchestrator that must decide if the current state of the game is solvable with the known rules, if yes it will pass control to the planner, if not it will pass control to the explorator
        # TODO add a explorator node, it will propose a plan of actions that will allow the agent to, with high probability, discover a new game rule, then the plan is given to the simulator node
        # TODO add a planning node, it will read the rules of the game and provide a new plan to solve the game
        # TODO add a simulation node, it will simulate the plan step by step until completion, check if the plan reaches a the desired goal, then pass it on to the execution node. If not, the workflow will go back to the source of the plan (explorator of planner depending on who called this node of the two)
        # TODO add executor node, it will propose the first action of the plan to the action field in the AgentState, then close the workflow
        # workflow.add_node("analyze_frame_delta", analyze_frame_delta)
        # workflow.add_node("check_key", check_key)
        workflow.add_node("act", act)

        workflow.add_edge(START, "init")

        workflow.add_conditional_edges(
            "init",
            lambda state: state["action"] is GameAction.RESET,
            {True: END, False: "check_key"},
        )
        workflow.add_edge("check_key", "analyze_frame_delta")

        # Act after analysis
        workflow.add_edge("analyze_frame_delta", "act")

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
