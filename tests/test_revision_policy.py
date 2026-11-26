
from src.agent.revision_policy import RevisionPolicy
from src.agent.experiment_feedback_loop import ExperimentFeedbackLoop
from src.agent.gemini_code_reviser import GeminiCodeReviser


def test_policy_learns_preferred_strategy():
    policy = RevisionPolicy()

    for _ in range(30):
        action = policy.choose("NameError")
        reward = 1 if action == "root_cause" else -1
        policy.update("NameError", action, reward)

    assert policy.choose("NameError") == "root_cause"


def test_policy_persistence(tmp_path):
    path = tmp_path / "policy.json"

    policy = RevisionPolicy(path)
    policy.update("NameError", "minimal_fix", 1)

    restored = RevisionPolicy(path)

    assert restored.values["NameError"]["minimal_fix"]["count"] == 1
    assert restored.values["NameError"]["minimal_fix"]["value"] == 1.0


def test_feedback_loop_records_reward():

    class Executor:
        def __init__(self):
            self.calls = 0

        def execute(self, code, timeout_seconds=10):
            self.calls += 1

            if self.calls == 1:
                return {
                    "status": "error",
                    "error": "NameError: undefined variable",
                    "output": ""
                }

            return {
                "status": "success",
                "error": "",
                "output": "4\n"
            }

    class Gemini:
        def generate_text(self, prompt):
            return "print(4)"

    loop = ExperimentFeedbackLoop(
        Executor(),
        GeminiCodeReviser(Gemini())
    )

    result = loop.run("print(undefined)")

    assert result["status"] == "success"
    assert len(result["attempts"]) == 2

    learning = result["attempts"][1]["reinforcement_learning"]

    assert learning["reward"] == 1
    assert learning["state"] == "NameError"


def test_blocked_execution_is_not_retried():

    class Executor:
        def execute(self, code, timeout_seconds=10):
            return {
                "status": "blocked",
                "error": "Sandbox unavailable",
                "output": ""
            }

    class Gemini:
        def generate_text(self, prompt):
            raise AssertionError("Blocked code must not be revised.")

    loop = ExperimentFeedbackLoop(
        Executor(),
        GeminiCodeReviser(Gemini())
    )

    result = loop.run("print(4)")

    assert result["status"] == "blocked"
    assert len(result["attempts"]) == 1
    assert loop.policy.values == {}
