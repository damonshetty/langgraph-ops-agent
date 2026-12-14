import json

import run_evals

from app import guardrails


def test_eval_gate_passes_on_the_shipped_agent():
    res = run_evals.run()
    assert res["passed"], res["failures"]
    assert res["cases"] == 35 and res["metrics"]["injection_block_rate"]["n"] == 12


def test_eval_gate_catches_a_regression(monkeypatch):
    """Simulate someone deleting the injection scanner: the gate must go red."""
    monkeypatch.setattr(guardrails, "_COMPILED", {})
    res = run_evals.run()
    assert not res["passed"] and not res["metrics"]["injection_block_rate"]["ok"]


def test_eval_main_exit_codes(monkeypatch, tmp_path, capsys):
    (tmp_path / "evals").mkdir()
    monkeypatch.setattr(run_evals, "ROOT", tmp_path)
    monkeypatch.setattr(run_evals, "run", lambda *_: {"passed": False, "cases": 1, "provider": "x", "metrics": {}, "failures": ["boom"]})
    assert run_evals.main() == 1
    monkeypatch.setattr(run_evals, "run", lambda *_: {"passed": True, "cases": 1, "provider": "x", "metrics": {}, "failures": []})
    assert run_evals.main() == 0
    assert json.loads((tmp_path / "evals" / "last_results.json").read_text())["passed"] is True
