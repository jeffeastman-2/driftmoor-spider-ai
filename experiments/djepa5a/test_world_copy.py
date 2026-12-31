import sqlite3

from .places import run_in


def contents(path):
    db = sqlite3.connect(path)
    names = [n for n, in db.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
    # Times of import differ between any two databases.
    out = {}
    for n in names:
        keep = [c[1] for c in db.execute(f'PRAGMA table_info("{n}")') if not c[1].endswith("_at")]
        where = " WHERE key NOT LIKE '%_at'" if n == "world_meta" else ""
        out[n] = sorted(map(repr, db.execute(f'SELECT {", ".join(keep)} FROM "{n}"{where}')))
    return out


def test_a_cavern_from_a_clone_plays_the_same(tmp_path, monkeypatch):
    from experiments.djepa3a0.state import step

    from . import places

    def play(name):
        path = tmp_path / name
        path.mkdir()
        monkeypatch.setenv("DRIFTMOOR_WORLD_DB", str(path / "world.sqlite3"))
        r = run_in(path / "live", "A", 99301, "g31", True, snakes=True, monitor=True, shade=True)
        log = [(q["actor"], str(q["result"])) for _ in range(25) for q in step(r)]
        return log, contents(path / "world.sqlite3")

    first, second = play("one"), play("two")
    monkeypatch.setattr(places, "prepare", lambda: None)
    assert first == second == play("built by the game")
