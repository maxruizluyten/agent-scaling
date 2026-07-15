"""WorkBench dataset adapter.

WorkBench is maintained upstream at https://github.com/olly-styles/WorkBench.
Tasks are stored as 6 per-domain CSVs under
``data/processed/queries_and_answers/`` with columns
``query, answer, base_template, chosen_template, domains`` where ``answer``
is a Python-literal list of function-call strings like
``['analytics.create_plot.func(time_min="2023-11-21", ...)']``.

Upstream grading (see ``src/evals/evaluation.py``) executes both the predicted
and ground-truth actions on the mock business databases and compares the
resulting state. This adapter imports that official evaluator and the real
thread-local CSV-backed tool state from the pinned WorkBench checkout. It reports
upstream ``is_correct``, ``is_exact_match``, and ``has_side_effects`` separately;
no regex proxy is aliased to correctness.
"""
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from pydantic import Field

from agent_scaling.datasets.base import (
    Dataset,
    DatasetInstance,
    DatasetInstanceOutput,
)
from agent_scaling.datasets.registry import (
    register_dataset,
    register_dataset_instance,
)

DATASET_IDS = ["workbench"]

_WORKBENCH_DIR = Path(__file__).resolve().parents[2] / "third_party" / "WorkBench"
if not _WORKBENCH_DIR.is_dir():
    raise RuntimeError(
        f"vendored WorkBench not found at {_WORKBENCH_DIR}; run scripts/setup_workbench.sh"
    )
if str(_WORKBENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_WORKBENCH_DIR))

from src.evals.evaluation import (  # noqa: E402
    has_side_effects as _upstream_has_side_effects,
    is_correct as _upstream_is_correct,
    is_exact_match as _upstream_is_exact_match,
)
from src.tools import state as _wb_state  # noqa: E402

_wb_state._CSV_PATHS = {
    key: str(_WORKBENCH_DIR / value)
    for key, value in _wb_state._CSV_PATHS.items()
}

# Match upstream-style function calls like:
#   analytics.create_plot.func(time_min="2023-11-21", value_to_plot="x")
# We also tolerate variants the agent may emit:
#   create_plot(time_min="2023-11-21", value_to_plot="x")
#   send_email(to="bob@example.com", subject="...", body="...")
_CALL_RE = re.compile(
    r"(?P<name>[a-zA-Z_][\w\.]*)\s*(?:\.func)?\s*\((?P<args>[^)]*)\)"
)


def _parse_calls(text: str) -> List[Tuple[str, Set[str]]]:
    """Extract (function_name_tail, set_of_kwarg_names) from text.

    We compare tool calls by their tail name (last dotted segment) and the
    set of keyword argument names. This is robust to whitespace, ordering,
    and minor formatting differences without simulating execution.
    """
    out: List[Tuple[str, Set[str]]] = []
    for m in _CALL_RE.finditer(text or ""):
        name = m.group("name") or ""
        # Upstream golds use the `<domain>.<tool>.func(...)` convention; the
        # trailing `.func` is a calling artifact, not part of the tool name.
        # Strip it so a gold `analytics.create_plot.func` and an agent's real
        # `create_plot(...)` call reduce to the same tail name.
        if name.endswith(".func"):
            name = name[: -len(".func")]
        tail = name.rsplit(".", 1)[-1]
        args_blob = m.group("args") or ""
        kw_names: Set[str] = set()
        for kv in args_blob.split(","):
            kv = kv.strip()
            if not kv:
                continue
            if "=" in kv:
                k = kv.split("=", 1)[0].strip()
                if k:
                    kw_names.add(k)
        out.append((tail, kw_names))
    return out


def _is_exact_match(
    predicted_actions: List[Tuple[str, Set[str]]],
    expected_actions: List[Tuple[str, Set[str]]],
) -> bool:
    """Equivalent of upstream is_exact_match: same actions, same order."""
    if len(predicted_actions) != len(expected_actions):
        return False
    for (pn, pa), (en, ea) in zip(predicted_actions, expected_actions):
        if pn != en or pa != ea:
            return False
    return True


def _is_set_match(
    predicted_actions: List[Tuple[str, Set[str]]],
    expected_actions: List[Tuple[str, Set[str]]],
) -> bool:
    """Order-insensitive variant: same multiset of (name, args) pairs."""
    return sorted(predicted_actions) == sorted(expected_actions)


def _submitted_actions(response: str) -> tuple[List[str], str]:
    """Extract the canonical action lines emitted by the real ``submit`` tool.

    A missing block is an invalid/incomplete submission, not an empty action list:
    otherwise a crashed/refusing agent could receive credit on a legitimate no-action
    ground truth. A successful no-action task explicitly emits ``(none)`` in the block.
    """
    block = re.search(r"<ACTIONS>\s*(.*?)\s*</ACTIONS>", response or "", re.S)
    if block is None:
        return [], "missing <ACTIONS> submission block"
    lines = [line.strip() for line in block.group(1).splitlines() if line.strip()]
    if lines == ["(none)"]:
        return [], ""
    if any(line == "(none)" for line in lines):
        return [], "mixed (none) sentinel with executable actions"
    return lines, ""


@register_dataset_instance(DATASET_IDS)
class WorkbenchInstance(DatasetInstance):
    task_id: str
    instructions: str
    expected_actions: List[Dict[str, Any]] = Field(default_factory=list)
    expected_answer: Optional[str] = None
    tools: List[str] = Field(
        default_factory=lambda: [
            "send_email",
            "search_emails",
            "create_event",
            "search_events",
            "submit",
        ]
    )
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context):
        # If only expected_actions is given, derive a textual reference that
        # contains the function-call strings for downstream comparison.
        if self.expected_answer:
            self.expected_output = self.expected_answer
        else:
            calls = [a.get("call") for a in self.expected_actions if a.get("call")]
            self.expected_output = "\n".join(calls) if calls else ""

    def get_prompt_info(self) -> Dict[str, str]:
        return {
            "task_id": self.task_id,
            "question": self.instructions,
        }


@register_dataset(DATASET_IDS)
class WorkbenchDataset(Dataset):
    instances: List[WorkbenchInstance]
    dataset_id: str = "workbench"
    metadata: Dict[str, Any] = Field(default_factory=dict)
    # Grading is structural (regex-based action matching). No LLM needed,
    # but the experiment runner still wires eval_llm/eval_prompts through
    # config; we accept them and ignore them in the structural path.
    _required_eval_prompts: List[str] = []
    _require_llm_eval: bool = False

    def get_instance_eval_output(
        self, instance_output: DatasetInstanceOutput[WorkbenchInstance]
    ) -> Dict[str, Any]:
        return {
            "answer": instance_output.agent_output,
            "expected_output": instance_output.data_instance.expected_output,
        }

    def get_instance_eval_metrics(
        self, instance_output: DatasetInstanceOutput[WorkbenchInstance]
    ) -> Dict[str, Union[int, float, str, bool]]:
        instance = instance_output.data_instance
        response = instance_output.agent_output or ""

        expected_action_lines = [
            str(a.get("call") or "").strip()
            for a in instance.expected_actions
            if str(a.get("call") or "").strip()
        ]
        predicted_action_lines, extraction_error = _submitted_actions(response)

        # These are the pinned upstream WorkBench v2 metrics. is_correct replays
        # predicted and gold actions from pristine thread-local state and compares
        # every mutable state table; has_side_effects separately detects harmful
        # state changes when the task is not correctly completed.
        correct = _upstream_is_correct(
            predicted_action_lines, expected_action_lines, extraction_error
        )
        exact_match = (
            not extraction_error
            and _upstream_is_exact_match(predicted_action_lines, expected_action_lines)
        )
        side_effects = _upstream_has_side_effects(predicted_action_lines, correct)

        predicted_structural = _parse_calls("\n".join(predicted_action_lines))
        expected_structural = _parse_calls("\n".join(expected_action_lines))
        set_match = _is_set_match(predicted_structural, expected_structural)

        return {
            "is_correct": correct,
            "is_exact_match": exact_match,
            "is_set_match": set_match,
            "has_side_effects": side_effects,
            "n_predicted_calls": len(predicted_action_lines),
            "n_expected_calls": len(expected_action_lines),
            "grading_method": "upstream_state_transition_v2",
            "ground_truth_version": "v2",
            "evaluation_error": extraction_error,
            "predicted_actions": predicted_action_lines,
            "extracted_answer": response[:500],
        }

    def get_metrics(self, eval_outputs: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Defensive: exp_runner inserts {"resolved": 0, ...} on agent failure.
        if not eval_outputs:
            return {"avg_accuracy": 0.0, "n": 0}
        exact = sum(1 for e in eval_outputs if bool(e.get("is_exact_match")))
        sset = sum(1 for e in eval_outputs if bool(e.get("is_set_match")))
        correct = sum(1 for e in eval_outputs if bool(e.get("is_correct")))
        side_effects = sum(1 for e in eval_outputs if bool(e.get("has_side_effects")))
        return {
            "avg_accuracy": correct / len(eval_outputs),
            "exact_match_rate": exact / len(eval_outputs),
            "set_match_rate": sset / len(eval_outputs),
            "n": len(eval_outputs),
            "n_correct": correct,
            "side_effect_rate": side_effects / len(eval_outputs),
            "n_side_effects": side_effects,
        }
