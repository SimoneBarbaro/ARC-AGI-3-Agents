"""
Unit tests for SimulatorAgent and Simulator.
"""

import unittest

from agents.simulator_agent import SimulatorAgent
from agents.simulator_agent.simulator import Simulator
from agents.structs import FrameData, GameAction, GameState


class DummyVisionLLM:
    def interpret(self, frame):
        return "interpreted"


class SimulatorAgentTest(unittest.TestCase):
    def setUp(self):
        self.vision_llm = DummyVisionLLM()
        self.simulator = Simulator()
        self.agent = SimulatorAgent(
            card_id="test_card",
            game_id="test_game",
            agent_name="test_agent",
            ROOT_URL="http://localhost",
            record=False,
            vision_llm=self.vision_llm,
            simulator=self.simulator,
            memory_size=3,
        )
        self.frame = FrameData(
            game_id="test", frame=[], state=GameState.NOT_PLAYED, score=0
        )

    def test_choose_action_returns_gameaction(self):
        action = self.agent.choose_action([self.frame], self.frame)
        self.assertIsInstance(action, GameAction)

    def test_is_done_false(self):
        self.assertFalse(self.agent.is_done([self.frame], self.frame))

    def test_simulator_update(self):
        self.simulator.update(self.frame, GameAction.RESET)
        self.assertEqual(self.simulator.simulation_state, self.frame)

    def test_simulator_propose_plan(self):
        plan = self.simulator.propose_plan(self.frame)
        self.assertIsInstance(plan, list)
        self.assertTrue(all(isinstance(a, GameAction) for a in plan))

    def test_simulator_suggest_exploration(self):
        action = self.simulator.suggest_exploration(self.frame)
        self.assertIsInstance(action, GameAction)


if __name__ == "__main__":
    unittest.main()
