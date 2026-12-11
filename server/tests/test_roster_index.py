"""AgentRoster name index: O(1) lookups that always agree with the ordered roster list and the file."""
import json
import random

from server.services.execution.roster import ACTIVE, ARCHIVED, AgentRoster


def linear_status(roster, name):
    """The lookup before the index: first entry with that name."""
    return next((a["status"] for a in roster._agents if a["name"] == name), None)


def linear_description(roster, name):
    return next((a.get("description", "") for a in roster._agents if a["name"] == name), "")


def assert_consistent(roster):
    first = {}
    for agent in roster._agents:
        first.setdefault(agent["name"], agent)
    assert roster._index.keys() == first.keys()
    assert all(roster._index[name] is first[name] for name in first)  # same objects, not copies
    for name in list(first) + ["Unknown Agent"]:
        assert roster.get_status(name) == linear_status(roster, name)
        assert roster.get_description(name) == linear_description(roster, name)


def test_create_archive_reactivate_keep_index_order_and_file(tmp_path):
    path = tmp_path / "roster.json"
    roster = AgentRoster(path)
    for name in ["B agent", "A agent", "C agent"]:
        roster.add_agent(name, f"about {name}")
    roster.archive("A agent")
    assert_consistent(roster)
    assert roster.get_agents(include_archived=True) == ["B agent", "A agent", "C agent"]  # creation order
    assert roster.get_agents() == ["B agent", "C agent"]
    assert roster.get_status("A agent") == ARCHIVED

    roster.add_agent("A agent", "new description")  # already present (archived): no change
    assert roster.get_description("A agent") == "about A agent" and roster.is_archived("A agent")
    assert roster.reactivate("A agent") and not roster.reactivate("A agent")
    assert roster.get_status("A agent") == ACTIVE
    assert_consistent(roster)

    saved = json.loads(path.read_text())
    assert [a["name"] for a in saved] == ["B agent", "A agent", "C agent"]
    reloaded = AgentRoster(path)
    assert reloaded._agents == roster._agents
    assert_consistent(reloaded)


def test_unknown_agent(tmp_path):
    roster = AgentRoster(tmp_path / "roster.json")
    assert roster.get_status("Nobody") is None and roster.get_description("Nobody") == ""
    assert roster.archive("Nobody") is False and roster.reactivate("Nobody") is False
    assert roster._agents == []


def test_legacy_file_loads_and_is_indexed(tmp_path):
    path = tmp_path / "roster.json"
    path.write_text(json.dumps(["Email to Sarah", {"name": "Acme", "description": "contract"}]))
    roster = AgentRoster(path)
    assert roster.get_status("Email to Sarah") == ACTIVE and roster.get_description("Email to Sarah") == ""
    assert roster.get_status("Acme") == ACTIVE and roster.get_description("Acme") == "contract"
    assert_consistent(roster)


def test_load_picks_up_changes_written_by_another_instance(tmp_path):
    path = tmp_path / "roster.json"
    first, second = AgentRoster(path), AgentRoster(path)
    first.add_agent("Acme")
    first.archive("Acme")
    assert second.get_status("Acme") is None  # stale until load(), as before
    second.load()
    assert second.get_status("Acme") == ARCHIVED
    assert_consistent(second)


def test_duplicate_names_in_a_hand_edited_file_first_entry_wins(tmp_path):
    path = tmp_path / "roster.json"
    path.write_text(json.dumps([
        {"name": "Acme", "description": "first", "status": "archived"},
        {"name": "Acme", "description": "second", "status": "active"},
    ]))
    roster = AgentRoster(path)
    assert roster.get_status("Acme") == ARCHIVED and roster.get_description("Acme") == "first"
    assert_consistent(roster)


def test_clear_empties_index(tmp_path):
    roster = AgentRoster(tmp_path / "roster.json")
    roster.add_agent("Acme")
    roster.clear()
    assert roster._index == {} and roster.get_status("Acme") is None
    roster.add_agent("Acme")
    assert roster.get_status("Acme") == ACTIVE
    assert_consistent(roster)


def test_random_operations_match_linear_lookups(tmp_path):
    path = tmp_path / "roster.json"
    roster = AgentRoster(path)
    rng = random.Random(3)
    names = [f"Agent {i}" for i in range(30)]
    for _ in range(500):
        op, name = rng.choice(["add", "archive", "reactivate", "load", "clear"]), rng.choice(names)
        if op == "add":
            roster.add_agent(name, f"desc {rng.randrange(5)}")
        elif op == "archive":
            roster.archive(name)
        elif op == "reactivate":
            roster.reactivate(name)
        elif op == "load":
            roster.load()
        elif rng.random() < 0.05:
            roster.clear()
        assert_consistent(roster)
    assert json.loads(path.read_text()) == roster._agents or not path.exists()
