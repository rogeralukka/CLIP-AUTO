"""clipper/bounties.py - Directory of active clipping bounties, reward pools, and account linking."""
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

from .campaigns import list_campaigns, load_campaign, save_campaign

logger = logging.getLogger("clipper.bounties")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(ROOT_DIR, "config")
BOUNTIES_FILE = os.path.join(CONFIG_DIR, "bounties.json")

# No built-in bounties: every bounty here is one the user added from a real page.
DEFAULT_BOUNTIES: List[Dict[str, Any]] = []

# Ids of made-up entries older versions shipped with. They are removed on load unless the user
# filled in real figures themselves (verified).
_OLD_EXAMPLE_IDS = {
    "vyro_creator_network", "vyro_gta_streamers", "discord_kai_cenat", "discord_adin_ross",
    "whop_kick_clippers", "cliptech_subathon", "discord_ishowspeed",
}



def load_bounties() -> List[Dict[str, Any]]:
    """Load bounties from disk and annotate with local campaign import status."""
    os.makedirs(CONFIG_DIR, exist_ok=True)
    bounties: List[Dict[str, Any]] = []
    had_file = os.path.isfile(BOUNTIES_FILE)

    if had_file:
        try:
            with open(BOUNTIES_FILE, "r", encoding="utf-8") as f:
                bounties = json.load(f) or []
        except Exception as e:
            logger.warning(f"Error loading {BOUNTIES_FILE}: {e}")

    real = [b for b in bounties if not (b.get("id") in _OLD_EXAMPLE_IDS and not b.get("verified"))]
    if len(real) != len(bounties):
        bounties = real
        save_bounties(bounties)
    _remove_example_campaigns({b.get("id") for b in bounties})

    # Check imported campaigns
    local_campaigns = {c["id"]: c for c in list_campaigns()}
    for b in bounties:
        bid = b.get("id")
        camp = local_campaigns.get(bid)
        if camp:
            b["is_imported"] = True
            b["campaign_id"] = bid
            if not b.get("assigned_account_id") and camp.get("assigned_account_id"):
                b["assigned_account_id"] = camp.get("assigned_account_id")
        else:
            b["is_imported"] = False
            b["campaign_id"] = None

    return bounties


def _remove_example_campaigns(kept_ids: set) -> None:
    """Campaigns that were made from the old made-up bounties go too."""
    camp_dir = os.path.join(ROOT_DIR, "campaigns")
    for cid in _OLD_EXAMPLE_IDS - kept_ids:
        for ext in (".yaml", ".yml"):
            path = os.path.join(camp_dir, cid + ext)
            if os.path.isfile(path):
                try:
                    os.remove(path)
                    logger.info(f"Removed example campaign {cid}")
                except OSError as e:
                    logger.warning(f"Could not remove example campaign {cid}: {e}")


def save_bounties(bounties: List[Dict[str, Any]]) -> None:
    """Save bounties list to disk."""
    os.makedirs(CONFIG_DIR, exist_ok=True)
    derived = ("example", "is_imported", "campaign_id")
    clean = [{k: v for k, v in b.items() if k not in derived} for b in bounties]
    with open(BOUNTIES_FILE, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2)


def get_bounty(bounty_id: str) -> Optional[Dict[str, Any]]:
    """Get a single bounty by ID."""
    bounties = load_bounties()
    for b in bounties:
        if b.get("id") == bounty_id:
            return b
    return None


def upsert_bounty(bounty_data: Dict[str, Any]) -> str:
    """Add or update a bounty in the registry."""
    bounties = load_bounties()
    bid = bounty_data.get("id") or f"bounty_{int(time.time())}"

    existing_idx = next((i for i, b in enumerate(bounties) if b.get("id") == bid), -1)
    entry = dict(bounty_data)
    entry["id"] = bid
    entry.setdefault("source", "custom")
    entry.setdefault("source_name", "Custom / Discord")
    entry.setdefault("status", "ACTIVE")
    entry.pop("example", None)
    if any(bounty_data.get(k) for k in ("payout_rate", "pool_size", "budget_remaining")):
        entry["verified"] = True

    if existing_idx >= 0:
        bounties[existing_idx].update(entry)
    else:
        bounties.insert(0, entry)

    save_bounties(bounties)
    return bid


def delete_bounty(bounty_id: str) -> bool:
    """Delete a bounty from the registry."""
    bounties = load_bounties()
    orig_len = len(bounties)
    bounties = [b for b in bounties if b.get("id") != bounty_id]
    if len(bounties) != orig_len:
        save_bounties(bounties)
        return True
    return False


def link_bounty_account(bounty_id: str, account_id: Optional[str]) -> bool:
    """Link a specific creator account group to a bounty (and its campaign)."""
    bounties = load_bounties()
    updated = False
    for b in bounties:
        if b.get("id") == bounty_id:
            b["assigned_account_id"] = account_id or None
            updated = True
            break

    if updated:
        save_bounties(bounties)

    # Also update campaign file if already imported
    try:
        camp = load_campaign(bounty_id)
        if camp:
            camp["assigned_account_id"] = account_id or None
            save_campaign(camp, bounty_id)
    except FileNotFoundError:
        pass

    return updated


def import_bounty_as_campaign(bounty_id: str, account_id: Optional[str] = None) -> Dict[str, Any]:
    """Import a bounty directly as a local Campaign preset in CLIP AUTO."""
    bounty = get_bounty(bounty_id)
    if not bounty:
        raise ValueError(f"Bounty '{bounty_id}' not found.")

    chosen_account = account_id or bounty.get("assigned_account_id")

    camp_data = {
        "name": bounty.get("title", ""),
        "streamer": bounty.get("streamer", ""),
        "platform": bounty.get("platform", "twitch"),
        "min_clip_length": bounty.get("min_clip_length", 15),
        "max_clip_length": bounty.get("max_clip_length", 180),
        "preset": "classic_yellow",
        "required_hashtags": bounty.get("required_hashtags", []),
        "required_disclosure": bounty.get("required_disclosure", ""),
        "allowed_upload_platforms": bounty.get("allowed_platforms", []),
        "rules_note": f"Bounty: {bounty.get('title')} ({bounty.get('source_name')})\nPayout: {bounty.get('payout_rate')}\nLink: {bounty.get('url')}\n\n{bounty.get('rules_note', '')}",
        "assigned_account_id": chosen_account,
        "bounty_url": bounty.get("url", ""),
        "payout": bounty.get("payout_rate", ""),
        "bounty_source": bounty.get("source", ""),
    }

    cid = save_campaign(camp_data, campaign_id=bounty_id)
    link_bounty_account(bounty_id, chosen_account)

    return load_campaign(cid)
