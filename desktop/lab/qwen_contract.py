"""Expected picker and wire contracts shared by Voice Lab release checks."""
import os


PICKER = "Qwen/Qwen4-35B-A3B"
V3_ENGINE = "qwen4-h200-v3"
V3 = os.environ.get("RT_QWEN_ENGINE") == V3_ENGINE


def wire_model(picker):
    return PICKER + "-FP8" if V3 and picker == PICKER else picker


def wire_effort(effort):
    return "off" if V3 and effort == "none" else effort


def check_ready(ready):
    if V3:
        assert ready["qwen_engine"] == V3_ENGINE
        assert ready["model"] == PICKER and PICKER in ready["models"]
        cfg = ready["tuning"]
        assert not cfg["qwen_low_reasoning"]
        assert cfg["temperature"] == 0 and cfg["repeat_penalty"] == 1
        assert cfg["top_p"] == 1 and cfg["top_k"] == 0


def client_calls(response):
    """Compare lab receipts with raw v3 responses without changing the trace."""
    calls = response.get("tool_calls") or []
    if not V3 or not calls:
        return calls
    # Native IDs restart on every completion. The history must retain each
    # call's name and arguments, replacing only the ID with its unique alias.
    ids = response["client_tool_call_ids"]
    assert len(calls) == len(ids) == len(set(ids))
    assert all(isinstance(alias, str) and alias and alias != call["id"]
               for call, alias in zip(calls, ids))
    return [dict(call, id=alias) for call, alias in zip(calls, ids)]
