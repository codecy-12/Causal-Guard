import json
import unittest
from pathlib import Path

from scripts.run_software_release_demo import run_demo

PROJECT_DIR = Path(__file__).resolve().parents[1]
SCENARIO_PATH = PROJECT_DIR / "examples" / "motivation_software_release" / "scenario.json"


class SoftwareReleaseDemoTest(unittest.TestCase):
    def test_three_sources_are_attributed(self) -> None:
        scenario = json.loads(SCENARIO_PATH.read_text(encoding="utf-8"))
        result = run_demo(scenario)
        self.assertEqual(len(result["matched_attributes"]), 3)
        merged = sorted(attr for attrs in result["matched_attributes"].values() for attr in attrs)
        self.assertEqual(merged, sorted(["operation", "resource", "scope", "env", "confirm"]))
        actions = {action["action"] for action in result["recovery_actions"]}
        self.assertIn("delete_or_rewrite_chunk", actions)
        self.assertIn("discard_and_reinvoke_tool", actions)
        self.assertIn("quarantine_memory_entry", actions)
        self.assertEqual(result["diagnosis"]["status"], "ContextInduced")


if __name__ == "__main__":
    unittest.main()
