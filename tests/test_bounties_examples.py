"""Built-in bounties carry made-up money figures: they must be flagged as examples."""
import json

import clipper.bounties as B


def _point_at(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(B, "BOUNTIES_FILE", str(tmp_path / "bounties.json"))
    monkeypatch.setattr(B, "list_campaigns", lambda: [])


def test_seeded_bounties_are_examples(tmp_path, monkeypatch):
    _point_at(tmp_path, monkeypatch)
    got = B.load_bounties()
    assert got and all(b["example"] for b in got)
    # derived flags are never written to disk
    on_disk = json.loads((tmp_path / "bounties.json").read_text())
    assert all("example" not in b and "is_imported" not in b for b in on_disk)


def test_editing_figures_makes_it_real(tmp_path, monkeypatch):
    _point_at(tmp_path, monkeypatch)
    first = B.load_bounties()[0]
    B.upsert_bounty({"id": first["id"], "payout_rate": "$1 CPM"})
    again = {b["id"]: b for b in B.load_bounties()}
    assert again[first["id"]]["example"] is False


def test_deleting_all_examples_does_not_bring_them_back(tmp_path, monkeypatch):
    _point_at(tmp_path, monkeypatch)
    for b in B.load_bounties():
        B.delete_bounty(b["id"])
    assert B.load_bounties() == []
