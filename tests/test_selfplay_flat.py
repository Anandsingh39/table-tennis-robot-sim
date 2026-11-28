"""The flat self-play config must simulate exactly the flat rally that was evaluated (config/rally_flat.yaml)."""

from tt.config import REPO, load_config

FLAT_SECTIONS = ("paddle", "workspace_scan", "ready_pose", "hit", "coop", "launcher", "robot", "opponent", "table",
                 "ball", "aero", "contact", "physics")


def test_flat_selfplay_geometry_matches_rally_flat():
    flat = load_config(REPO / "config" / "rally_flat.yaml")
    selfplay = load_config(REPO / "config" / "selfplay_flat.yaml")
    for name in FLAT_SECTIONS:
        assert selfplay[name] == flat[name], f"section '{name}' differs from rally_flat.yaml"
    assert selfplay["strategy"]["coop_z"] == flat["strategy"]["coop_z"]
    assert selfplay["strategy"]["coop_d"] == flat["strategy"]["coop_d"]


def test_flat_selfplay_drops_the_lob_cem_policy():
    cfg = load_config(REPO / "config" / "selfplay_flat.yaml")
    assert cfg["collect"]["mix"].get("explore_cem", 0.0) == 0.0
    assert cfg["ppo"]["league"]["cem"] == 0.0
    lo, hi = cfg["strategy"]["z_range"]
    assert lo < cfg["strategy"]["coop_z"] < hi        # the cooperative action lies inside the action box
    lo, hi = cfg["strategy"]["d_range"]
    assert lo < cfg["strategy"]["coop_d"] < hi
