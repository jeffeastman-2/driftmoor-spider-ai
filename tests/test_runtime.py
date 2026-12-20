"""Check the project/game dependency boundary."""
import json
import pytest
from spider_sim.runtime import game_root, run_game

def test_invalid_dependency_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="compatible Driftmoor checkout"):
        game_root(tmp_path)

def test_subprocess_imports_project_experiments_and_game():
    result = run_game(game_root(),
        "import json; from spider_sim.spider_experiment import run_approach; "
        "print(json.dumps(run_approach()))")
    assert result.returncode == 0, result.stderr
    rows = json.loads(result.stdout)
    assert len(rows) == 7
    assert not rows[0]["baseline"]["spider_active"]
    assert rows[-1]["baseline"]["spider_active"]


def test_shared_checkout_preferred_over_legacy_worktree(tmp_path, monkeypatch):
    from spider_sim import runtime

    monkeypatch.setattr(runtime, "_root", None)
    monkeypatch.setattr(runtime, "PROJECT_ROOT", tmp_path / "research")
    monkeypatch.delenv("DRIFTMOOR_ROOT", raising=False)
    monkeypatch.setattr(runtime.sys, "path", list(runtime.sys.path))
    for checkout in ("Driftmoor", "Driftmoor-spider-sim"):
        for relative in ("engine/md_loader.py", "engine/sensory.py",
                         "models/body_geometry.py", "scenes/echoing_caverns.md"):
            path = tmp_path / checkout / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    assert game_root() == (tmp_path / "Driftmoor").resolve()
