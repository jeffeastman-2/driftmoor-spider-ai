import pytest


def test_first_hatch_fork_and_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIFTMOOR_WORLD_DB", str(tmp_path / "world.sqlite3"))
    from .benchmark import capture
    from .state import first_hatch, fork, resample, restore, start, step
    from .verify import check

    run = start(tmp_path / "live", "B", 691)
    path = tmp_path / "hatch.bin"
    assert first_hatch(run, path) == 88
    data = path.read_bytes()
    with pytest.raises(ValueError):
        restore(data[:-1])
    r, _ = restore(data)
    check(run, r)
    saved, original = capture(r)
    assert step(run) == original
    a, rows = fork(saved["blob"], draw=None)
    assert original == rows
    check(r, a)
    same, other = [restore(saved["blob"])[0] for _ in range(2)]
    cid = saved["actor"]

    def streams(b):
        w = b.world
        return [
            rng.getstate()
            for rng in (
                w.random,
                w.spawn_random,
                w.treatment.rng,
                w.treatment.sex_rng,
                b.policies[cid].hunter.locomotion.random,
                b.policies["cave_rat_1"].random,
            )
        ]

    initial = streams(same)
    resample(same, 1, cid)
    resample(other, 1, cid)
    assert streams(same) == streams(other)
    assert all(x != y for x, y in zip(initial, streams(same), strict=True))
    resample(other, 2, cid)
    assert streams(same) != streams(other)
    left, base = fork(saved["blob"], draw=1)
    right, alt = fork(saved["blob"], draw=1, alternative=saved["alternative"])
    idx = next(i for i, v in enumerate(base) if v["actor"] == cid)
    assert base[:idx] == alt[:idx] and base[idx]["command"] != alt[idx]["command"]
    assert base[idx]["observation"] == alt[idx]["observation"]
    again, copy = fork(saved["blob"], draw=1)
    assert base == copy
    for _ in range(5):
        assert step(left) == step(again)
        step(right)
        assert step(run) == step(a) == step(r)
        check(run, r)
    assert data == path.read_bytes()


def test_no_hatch(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIFTMOOR_WORLD_DB", str(tmp_path / "world.sqlite3"))
    from .state import first_hatch, start

    path = tmp_path / "empty.bin"
    assert first_hatch(start(tmp_path / "new", "C", 691), path, limit=2) is None
    assert not path.exists()
