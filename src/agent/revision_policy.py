
import json
import math
import re
from pathlib import Path

STRATEGIES = {
    "minimal_fix": "Make the smallest possible correction.",
    "root_cause": "Repair the underlying cause while preserving computation.",
    "defensive_validation": "Validate inputs without hiding errors or fabricating results."
}


class RevisionPolicy:

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.values = {}

        if self.path and self.path.exists():
            try:
                self.values = json.loads(
                    self.path.read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                self.values = {}

    @staticmethod
    def state(error):
        matches = re.findall(
            r"\b([A-Za-z]+Error|[A-Za-z]+Exception)\b",
            str(error)
        )
        return matches[-1] if matches else "UnknownError"

    def records(self, state):
        group = self.values.setdefault(state, {})

        for action in STRATEGIES:
            group.setdefault(
                action, {"count": 0, "value": 0.0}
            )

        return group

    def choose(self, state):
        group = self.records(state)

        for action in STRATEGIES:
            if group[action]["count"] == 0:
                return action

        total = sum(x["count"] for x in group.values())

        return max(
            STRATEGIES,
            key=lambda a: group[a]["value"] + math.sqrt(
                2 * math.log(total) / group[a]["count"]
            )
        )

    def update(self, state, action, reward):
        if action not in STRATEGIES or reward not in (-1, 1):
            raise ValueError("Invalid learning action or reward.")

        record = self.records(state)[action]
        record["count"] += 1
        record["value"] += (
            reward - record["value"]
        ) / record["count"]

        self.save()

        return dict(record)

    def save(self):
        if self.path is None:
            return

        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(self.values, indent=2),
                encoding="utf-8"
            )
            temporary.replace(self.path)
        except OSError as error:
            print("Policy persistence failed:", error)
