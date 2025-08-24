from typing import List, Optional, Any

from pydantic import BaseModel, Field

from agents.templates.langgraph.schema import AgentState
from agents.templates.langgraph.tools import GameActionComplex, GameActionSimple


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
    x: Optional[int] = Field(
        description="Position of the entity in the X-axis. Only for entities that appear in the game map"
    )
    y: Optional[int] = Field(
        description="Position of the entity in the Y-axis. Only for entities that appear in the game map"
    )
    attributes: dict[str, Any] = Field(description="Any other attribute relevant for that entity")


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
    def __str__(self):
        return f"Rule {self.id}: {self.conditions} | {self.trigger} => {self.effect}"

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

    expectedEndState: GameStateHypotesis = Field(
        description="The state of the game we except to find after we execute the plan"
    )
    detail: str = Field(
        description="Detailed description of the plan, with reasoning",
        min_length=10,
        max_length=2000,
    )
    actions: List[GameActionSimple | GameActionComplex] = Field(
        description="The planned actions to take step by step", min_length=1
    )


class RuleFailure(BaseModel):
    ruleId: str = Field(description="The identifier of the rule that failed")
    failureExplanation: str = Field(
        description="A brief explanation of what was supposed to happen according to this rule and what happened instead"
    )


class FrameAnalysis(BaseModel):
    """Analysis of a frame of the game"""
    thoughts: str = Field(description="Add your thoughts here about your process in building the description")
    description: str = Field(description="Text description of what we can see in the game")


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


class RollingAnalysis(BaseModel):
    """Contains our current analysis with history for previous analysis for consistency"""
    short_term_memory: List[FrameAnalysis] = Field(description="Previous analysis, short term")
    long_term_summary: str = Field(description="Keep here a detailed summary of what happened so far, remember that only a few analysis are kept in short_term_memory so this field should help you remember everything else.")


class RuleRefinement:
    """A class representing the need to refine a rule"""

    ruleId: str = Field(description="Id of the rule we need to refine")
    reason: str = Field(description="Why we need to refine this rule")


class SimulatorAgentState(AgentState):
    gameDefinition: GameHypothesis
    gamePlan: Optional[GamePlan]
    plan_source: Optional[str]
    frameAnalysis: Optional[FrameAnalysis]
    deltaAnalysis: Optional[DeltaAnalysis]
    rollingAnalysis: Optional[RollingAnalysis]
    ruleRefinement: Optional[RuleRefinement]
