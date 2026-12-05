"""No made-up bounties: nothing is seeded, and the ones older versions added are removed."""
import json
import os

import clipper.bounties as B


def _point_at(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(B, "ROOT_DIR", str(tmp_path))
    monkeypatch.setattr(B, "BOUNTIES_FILE", str(tmp_path / "bounties.json"))
    monkeypatch.setattr(B, "list_campaigns", lambda: [])


def test_first_run_has_no_bounties(tmp_path, monkeypatch):
    _point_at(tmp_path, monkeypatch)
    assert B.load_bounties() == []


def test_old_examples_and_their_campaigns_are_removed(tmp_path, monkeypatch):
    _point_at(tmp_path, monkeypatch)
    old = [{"id": "discord_kai_cenat", "title": "Kai", "payout_rate": "$10,000 Pool"},
           {"id": "vyro_gta_streamers", "title": "GTA", "verified": True, "payout_rate": "$2 CPM"},
           {"id": "bounty_1", "title": "Mine", "payout_rate": "$1 CPM"}]
    (tmp_path / "bounties.json").write_text(json.dumps(old))
    camps = tmp_path / "campaigns"
    camps.mkdir()
    (camps / "discord_kai_cenat.yaml").write_text("name: Kai\n")
    (camps / "my_own.yaml").write_text("name: Mine\n")
    got = [b["id"] for b in B.load_bounties()]
    assert got == ["vyro_gta_streamers", "bounty_1"]  # one the user filled in stays
    assert not (camps / "discord_kai_cenat.yaml").exists()
    assert (camps / "my_own.yaml").exists()
    on_disk = json.loads((tmp_path / "bounties.json").read_text())
    assert [b["id"] for b in on_disk] == got


def test_new_bounty_has_no_made_up_payout(tmp_path, monkeypatch):
    _point_at(tmp_path, monkeypatch)
    bid = B.upsert_bounty({"title": "Real pool"})
    assert not B.get_bounty(bid).get("payout_rate")
