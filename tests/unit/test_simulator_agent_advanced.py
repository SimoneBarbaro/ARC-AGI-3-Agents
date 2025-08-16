"""
Advanced tests for SimulatorAgent and Simulator integration with realistic game input and vision model output.
"""

import unittest
from typing import Any, Dict

from agents.simulator_agent import SimulatorAgent
from agents.simulator_agent.simulator import Simulator
from agents.structs import GameAction


class DummyVisionLLM:
    def interpret(self, raw_input: Any) -> Dict[str, Any]:
        # Simulate vision model returning structured state
        return {
            "state": "PLAYING",
            "score": 42,
            "objects": ["key", "door"],
            "player_position": [1, 2],
        }


class AdvancedSimulatorAgentTest(unittest.TestCase):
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
        self.game_input = {
            "image": "dummy-image-data",
            "metadata": {
                "level": 2,
                "player_position": [3, 4],
                "objects": ["key", "door", "enemy"],
            },
        }

    def test_choose_action_with_structured_state(self):
        action = self.agent.choose_action([], self.game_input)
        self.assertIsInstance(action, GameAction)

    def test_memory_update(self):
        self.agent.observe(self.game_input, GameAction.ACTION1)
        self.assertEqual(len(self.agent.memory), 1)
        self.agent.observe(self.game_input, GameAction.ACTION2)
        self.agent.observe(self.game_input, GameAction.ACTION3)
        self.agent.observe(self.game_input, GameAction.ACTION4)
        self.assertEqual(len(self.agent.memory), 3)  # memory_size=3

    def test_simulator_update_and_plan(self):
        structured_state = self.vision_llm.interpret(self.game_input)
        self.simulator.update(structured_state, GameAction.ACTION1)
        plan = self.simulator.propose_plan(structured_state)
        self.assertIsInstance(plan, list)

    # All actions in plan should be GameAction

    def test_simulator_exploration(self):
        structured_state = self.vision_llm.interpret(self.game_input)
        action = self.simulator.suggest_exploration(structured_state)
        self.assertIsInstance(action, GameAction)

    def test_is_done_false(self):
        self.assertFalse(self.agent.is_done([], self.game_input))


if __name__ == "__main__":
    unittest.main()
