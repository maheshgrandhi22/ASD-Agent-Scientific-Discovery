"""One-writer research recovery. Reverify evidence on every invocation."""
import os
from pathlib import Path
import hashlib
from src.agent.research_checkpoints import ResearchCheckpoints, digest, bounded_research_context


class _UncachedStage(Exception):
    def __init__(self, output):
        self.output = output


def configuration_fingerprint(agent):
    # Hash source and relevant non-secret configuration, never API keys.
    root = Path(__file__).resolve().parents[2]
    paths = sorted((root / "src/agent").glob("*.py"))
    paths += sorted((root / "scripts").glob("train_*.py"))
    paths += [root / "requirements.txt", root / "input_validator.py"]
    sources = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in paths if p.is_file()}
    gemini = agent.hypothesis_generator.gemini_client
    sandbox = agent.code_executor.sandbox
    return {"sources": sources, "backend": os.getenv("ASD_VECTOR_BACKEND", "chroma"),
            "auto_experiments": os.getenv("ASD_AUTO_EXPERIMENTS", "0"),
            "model": getattr(gemini, "model", None),
            "sandbox_type": type(sandbox).__module__ + "." + type(sandbox).__qualname__,
            "feedback_enabled": agent.feedback_loop is not None}


class WorkflowRecovery:
    def __init__(self, memory, sid, question, dataset, configuration):
        self.memory = memory
        self.sid = sid
        session = memory.get_session(sid)
        if not session or session["research_question"] != question.strip():
            raise ValueError("Resume requires the original research question.")
        if session.get("status") == "completed":
            raise ValueError("Completed session: restore its report instead.")
        self.checkpoints = ResearchCheckpoints(memory, sid)
        self.inputs = {"question": question.strip(), "dataset": dataset,
                       "configuration": configuration}
        self.checkpoints.run_stage("inputs", self.inputs, lambda: {"accepted": True})
        self.memory.update_session(sid, {"status": "in_progress", "workflow_stage": "resuming_or_running"})

    def stage(self, name, state, execute, *, completed=lambda output: True):
        def compute():
            output = execute()
            if not completed(output):
                raise _UncachedStage(output)
            return output
        try:
            output, reused = self.checkpoints.run_stage(name, {"run": self.inputs, "stage": state}, compute)
        except _UncachedStage as exc:
            self.memory.add_event(self.sid, "Stage not checkpointed", {"stage": name})
            return exc.output
        self.memory.add_event(self.sid, "Checkpoint reused" if reused else "Checkpoint saved", {"stage": name})
        self.memory.update_session(self.sid, {"workflow_stage": name})
        print("Checkpoint", "reused:" if reused else "saved:", name)
        return output

    def remember_context(self, review):
        context = bounded_research_context(self.inputs["question"], review.get("evidence", []))
        self.memory.update_session(self.sid, {"bounded_context_json": context})
