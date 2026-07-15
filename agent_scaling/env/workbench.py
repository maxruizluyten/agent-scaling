"""WorkBench environment.

The upstream WorkBench benchmark (https://github.com/olly-styles/WorkBench)
provides 27 mock business tools across five domains (email, calendar,
analytics, project-management, customer-relationship-manager) plus a
company-directory lookup, backed by five mock CSV databases. Tasks are graded
by replaying predicted and ground-truth actions from pristine state and comparing
the resulting mutable database tables.

This environment wraps the **real upstream tools** (vendored under
``third_party/WorkBench``) so the agent operates on the genuine mock data:
search tools return real records, and side-effect tools validate their
arguments against that data. Every executed call is logged to
``self.action_log`` (tagged ``side_effect``); the ``submit`` tool then emits
the ordered side-effect calls inside an ``<ACTIONS>`` block in canonical
``domain.tool(arg=value, ...)`` form. The dataset passes those exact calls to
upstream WorkBench's state-transition ``is_correct`` and ``has_side_effects``
evaluators (no LLM grader is used).

Why wrap the real tools rather than stubs: with stub tools that return "0
results", a capable agent correctly concludes the task is impossible and gives
up — making *every* instance unwinnable regardless of model. The real tools
let the agent look up the records it needs and perform the genuine business
action, so the state-transition grade reflects agent capability, not a missing
tool surface. Read/search tools are executed for the agent's benefit but are
NOT part of the graded action list (upstream grades only state-changing
actions); counting them would break the exact-match against the golds.

The adapter uses the pinned upstream tool functions, pristine CSV snapshots,
ground-truth actions, state normalization, correctness metric, and side-effect
metric. The only adaptation is the surrounding multi-agent routing/submit loop.
"""
import inspect
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.tools import StructuredTool
from pydantic import create_model

from agent_scaling.env.base import AgentEnvironmentTools

from .registry import register_env
from .tools import cls_tool

# --- locate + load the vendored upstream WorkBench package -------------------
_WORKBENCH_DIR = Path(__file__).resolve().parents[2] / "third_party" / "WorkBench"
if not _WORKBENCH_DIR.is_dir():
    raise RuntimeError(
        f"vendored WorkBench not found at {_WORKBENCH_DIR}; the submodule under "
        f"third_party/WorkBench must be checked out for the workbench env to run"
    )
if str(_WORKBENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_WORKBENCH_DIR))

from src.tools import state as _wb_state  # noqa: E402
from src.tools.toolkits import all_tools as _WB_ALL_TOOLS  # noqa: E402
from src.tools.toolkits import (  # noqa: E402
    tools_with_side_effects as _WB_SIDE_EFFECT_TOOLS,
)

# The upstream CSV paths are cwd-relative; absolutize them once so loading works
# from any working directory (the harness runs from the submodule root, not the
# WorkBench dir). We rewrite the module's path table rather than editing the
# vendored file, keeping third_party pristine.
_wb_state._CSV_PATHS = {
    k: str(_WORKBENCH_DIR / v) for k, v in _wb_state._CSV_PATHS.items()
}

_SIDE_EFFECT_NAMES = {t.name for t in _WB_SIDE_EFFECT_TOOLS}


@register_env("workbench")
class WorkbenchEnvironment(AgentEnvironmentTools):
    """WorkBench environment exposing the 27 real upstream tools + ``submit``."""

    def __init__(self, *args, **kwargs):
        self.action_log: List[Dict[str, Any]] = []
        # Reset the mock databases to their pristine state for THIS instance so
        # side effects from a prior instance never leak across the eval.
        _wb_state.reset_state()
        wrapped = {t.name.split(".")[-1]: self._wrap(t) for t in _WB_ALL_TOOLS}
        # caller-supplied additional tools win over our wrapped ones on a name
        # clash (none expected; tails are unique across the upstream toolkit).
        additional = {**wrapped, **(kwargs.pop("additional_env_tools", None) or {})}
        super().__init__(*args, additional_env_tools=additional, **kwargs)
        self.is_done: bool = False
        self.success: bool = False
        self.num_steps: int = 0
        self.final_answer: Optional[str] = None

    def _wrap(self, upstream_tool) -> StructuredTool:
        """Wrap one upstream ``Tool`` as a langchain StructuredTool that runs the
        real function on the mock data and records the call."""
        tail = upstream_tool.name.split(".")[-1]
        fn = upstream_tool.func
        side_effect = upstream_tool.name in _SIDE_EFFECT_NAMES
        params = list(inspect.signature(fn).parameters)
        # all WorkBench tool args are optional strings; mirror that so the agent
        # can omit irrelevant ones, and we record only the keys it actually sets.
        fields = {p: (Optional[str], None) for p in params}
        schema = create_model(f"{tail}_Args", **fields)

        full_name = upstream_tool.name

        def _call(**kwargs) -> str:
            provided = {k: v for k, v in kwargs.items() if v is not None}
            self.action_log.append(
                {
                    "tool": full_name,
                    "tool_tail": tail,
                    "args": provided,
                    "side_effect": side_effect,
                }
            )
            try:
                return str(fn(**provided))
            except Exception as exc:  # surface the real tool error to the agent
                return f"Error executing {tail}: {exc}"

        # OpenAI/vLLM function names cannot contain dots, so the tool is
        # registered under its bare tail name. Render the description with that
        # SAME bare name (and rewrite any dotted references in the upstream
        # docstring) so the model calls `create_plot`, not `analytics.create_plot`
        # — calling the dotted name would miss the registered tool.
        bare_sig = f"{tail}({', '.join(params)})"
        desc = f"{bare_sig}\n{upstream_tool.description}".replace(
            upstream_tool.name, tail
        )
        return StructuredTool.from_function(
            func=_call,
            name=tail,
            description=desc.strip(),
            args_schema=schema,
        )

    @cls_tool
    def submit(self, reasoning: str) -> str:
        """Submit the final answer once the required business actions are done.

        Args:
            reasoning: A short natural-language summary of what was accomplished.

        Returns:
            The formatted final-answer string consumed by the structural grader.
            The grader reads the ``<ACTIONS>`` block (the ordered state-changing
            calls you executed); read/search calls are excluded.
        """
        self.final_answer = reasoning
        self.is_done = True
        self.success = True
        action_lines = [
            f"{e['tool']}("
            + ", ".join(
                f"{k}={json.dumps(str(v), ensure_ascii=False)}"
                for k, v in e["args"].items()
            )
            + ")"
            for e in self.action_log
            if e.get("side_effect")
        ]
        actions_block = "\n".join(action_lines) if action_lines else "(none)"
        return f"Final Answer: {reasoning}\n<ACTIONS>\n{actions_block}\n</ACTIONS>"

    def env_done(self) -> bool:
        return self.is_done
