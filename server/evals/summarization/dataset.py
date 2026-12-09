"""Synthetic execution-agent histories for the summarization evaluation.

Deterministic: three scenarios share one template (same fact positions, same question types)
with different people, IDs and dates. Filler requests come from a seeded random generator.
Every request has exactly 3 tool calls, so it becomes 8 log entries, written in the same
format as ExecutionAgentRuntime: "Calling <tool> with: <args[:200]>" and results cut to 500 chars.

Run:  python -m server.evals.summarization.dataset   (writes scenarios.json next to this file)
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

NUM_REQUESTS = 30
ENTRIES_PER_REQUEST = 8  # request + 3 x (action + tool response) + response
SEED = 7
OUTPUT_PATH = Path(__file__).with_name("scenarios.json")

QUESTION_TYPES = [
    "old_fact",
    "recent_fact",
    "temporal",
    "task_status",
    "multi_fact",
    "unanswerable",
]

# One parameter set per scenario. All values are fictional.
SCENARIOS = [
    {
        "id": "sarah_q3_report",
        "agent_name": "Email to Sarah Chen",
        "start": "2026-03-02 09:00",
        "contact": ("Sarah Chen", "sarah.chen@northwind-labs.com"),
        "project": "Q3 report",
        "drafts": ("r-4471902", "r-4512338"),
        "decision": ("report format", ["PDF", "SLIDES"], "PDF"),
        "meeting": ("Q3 report review", "2026-03-12", "2026-03-19"),
        "pending_task": "budget numbers",
        "done_task": "signed NDA",
        "approver": ("Priya Nair", "priya.nair@northwind-labs.com"),
        "final_thread": "18e4c2a91f7b3d05",
        "cc": ("Marcus Lee", "marcus.lee@northwind-labs.com"),
        "unanswerable": "What is Sarah Chen's phone number?",
    },
    {
        "id": "acme_supply_contract",
        "agent_name": "Acme supply contract",
        "start": "2026-04-01 09:00",
        "contact": ("Daniel Okafor", "d.okafor@acmesupply.io"),
        "project": "supply contract",
        "drafts": ("r-5520147", "r-5598203"),
        "decision": ("payment terms", ["NET-30", "NET-60"], "NET-60"),
        "meeting": ("contract negotiation call", "2026-04-08", "2026-04-15"),
        "pending_task": "insurance certificate",
        "done_task": "W-9 form",
        "approver": ("Lena Fischer", "lena.fischer@acmesupply.io"),
        "final_thread": "18f1a07c3e9d2b64",
        "cc": ("Tom Reyes", "tom.reyes@acmesupply.io"),
        "unanswerable": "What is Daniel Okafor's office address?",
    },
    {
        "id": "brightpath_board_update",
        "agent_name": "Board update with Maya Patel",
        "start": "2026-05-04 09:00",
        "contact": ("Maya Patel", "maya.patel@brightpath.org"),
        "project": "board update",
        "drafts": ("r-6610034", "r-6687715"),
        "decision": ("presentation format", ["PDF", "SLIDES"], "SLIDES"),
        "meeting": ("board prep session", "2026-05-06", "2026-05-13"),
        "pending_task": "headcount figures",
        "done_task": "speaker bios",
        "approver": ("Omar Haddad", "omar.haddad@brightpath.org"),
        "final_thread": "1902b6e8d4a1c37f",
        "cc": ("Julia Santos", "julia.santos@brightpath.org"),
        "unanswerable": "What is Maya Patel's Slack handle?",
    },
]

# Filler data: never overlaps with the fact values above.
_FILLER_PEOPLE = [
    ("Newsletter Team", "news@dailybrief.example"),
    ("IT Helpdesk", "helpdesk@corp-it.example"),
    ("Kevin Brandt", "kevin.brandt@partnerco.example"),
    ("Travel Desk", "bookings@travelnow.example"),
    ("Payroll", "payroll@corp-hr.example"),
    ("Alex Romero", "alex.romero@designhub.example"),
]
_FILLER_TOPICS = [
    "weekly newsletter",
    "password reset notice",
    "conference travel booking",
    "expense report reminder",
    "design feedback",
    "office closure notice",
]


def _call(tool: str, arguments: dict, result: dict) -> dict:
    return {"tool": tool, "arguments": arguments, "result": result}


def _search(query: str, emails: List[dict]) -> dict:
    return _call("task_email_search", {"query": query}, {"emails": emails})


def _email(message_id: str, sender: str, subject: str, snippet: str, thread_id: str) -> dict:
    return {"id": message_id, "thread_id": thread_id, "from": sender, "subject": subject, "snippet": snippet}


def _filler_request(rng: random.Random) -> dict:
    name, address = rng.choice(_FILLER_PEOPLE)
    topic = rng.choice(_FILLER_TOPICS)
    hexid = lambda: "".join(rng.choice("0123456789abcdef") for _ in range(16))  # noqa: E731
    draft_id = f"r-{rng.randint(1000000, 9999999)}"
    return {
        "instruction": f"Check my inbox for the {topic} from {name} and handle it.",
        "tool_calls": [
            _search(
                f"from:{address} {topic}",
                [
                    _email(hexid(), address, topic.capitalize(), f"Hi, this is about the {topic}. "
                           "Please review the details below and reply if anything needs to change. "
                           "No action is required if everything looks fine.", hexid()),
                ],
            ),
            _call("gmail_list_drafts", {"max_results": 5}, {"drafts": [{"id": draft_id, "subject": f"Re: {topic}"}]}),
            _call("gmail_create_draft", {"to": address, "subject": f"Re: {topic}", "body": "Thanks, noted."},
                  {"successful": True, "draft_id": draft_id}),
        ],
        "response": f"Read the {topic} from {name} and prepared a short acknowledgement draft ({draft_id}).",
    }


def _key_requests(p: dict) -> Dict[int, dict]:
    """Requests that carry the ground-truth facts, keyed by request number (1-based)."""
    contact_name, contact_email = p["contact"]
    draft_1, draft_2 = p["drafts"]
    decision_topic, options, chosen = p["decision"]
    meeting_name, date_1, date_2 = p["meeting"]
    approver_name, approver_email = p["approver"]
    cc_name, cc_email = p["cc"]
    project = p["project"]
    return {
        2: {
            "instruction": f"Find {contact_name}'s email address so we can work on the {project}.",
            "tool_calls": [
                _call("gmail_search_people", {"query": contact_name},
                      {"people": [{"name": contact_name, "email": contact_email}]}),
                _search(f"from:{contact_email}", []),
                _call("gmail_get_contacts", {"query": contact_name}, {"contacts": [{"name": contact_name, "email": contact_email}]}),
            ],
            "response": f"{contact_name}'s email address is {contact_email}.",
        },
        4: {
            "instruction": f"Draft an email to {contact_name} with the first version of the {project}.",
            "tool_calls": [
                _search(f"{project} notes", []),
                _call("gmail_create_draft", {"to": contact_email, "subject": f"{project} - first version",
                                             "body": f"Hi {contact_name.split()[0]}, attached is the first version."},
                      {"successful": True, "draft_id": draft_1}),
                _call("gmail_list_drafts", {"max_results": 5}, {"drafts": [{"id": draft_1, "subject": f"{project} - first version"}]}),
            ],
            "response": f"Created draft {draft_1} to {contact_email} with the first version of the {project}.",
        },
        6: {
            "instruction": f"Check whether {contact_name} replied about the {decision_topic}.",
            "tool_calls": [
                _search(f"from:{contact_email} {decision_topic}",
                        [_email("m-decision", contact_email, f"Re: {project}",
                                f"Between {options[0]} and {options[1]}, let's go with {chosen} for the {decision_topic}.",
                                "t-decision")]),
                _call("gmail_list_drafts", {"max_results": 5}, {"drafts": [{"id": draft_1, "subject": f"{project} - first version"}]}),
                _search(f"{project} {decision_topic}", []),
            ],
            "response": f"{contact_name} decided on {chosen} for the {decision_topic}.",
        },
        7: {
            "instruction": f"Schedule the {meeting_name} with {contact_name}.",
            "tool_calls": [
                _search(f"{meeting_name}", []),
                _call("gmail_create_draft", {"to": contact_email, "subject": meeting_name,
                                             "body": f"Proposing {date_1} for the {meeting_name}."},
                      {"successful": True, "draft_id": "r-1000007"}),
                _call("gmail_execute_draft", {"draft_id": "r-1000007"}, {"successful": True}),
            ],
            "response": f"Sent the invite: the {meeting_name} is on {date_1}.",
        },
        9: {
            "instruction": f"Ask {contact_name} for the {p['pending_task']}.",
            "tool_calls": [
                _call("gmail_create_draft", {"to": contact_email, "subject": f"{p['pending_task']} needed",
                                             "body": f"Could you send the {p['pending_task']}?"},
                      {"successful": True, "draft_id": "r-1000009"}),
                _call("gmail_execute_draft", {"draft_id": "r-1000009"}, {"successful": True}),
                _search(f"from:{contact_email} {p['pending_task']}",
                        [_email("m-approver", contact_email, f"Re: {p['pending_task']} needed",
                                f"I will send them once {approver_name} approves them; "
                                f"{approver_name} approves all {p['pending_task']}.", "t-approver")]),
            ],
            "response": f"Requested the {p['pending_task']}. Waiting for them; {approver_name} must approve them first.",
        },
        10: {
            "instruction": f"Ask {contact_name} to send the {p['done_task']}.",
            "tool_calls": [
                _call("gmail_create_draft", {"to": contact_email, "subject": p["done_task"],
                                             "body": f"Please send the {p['done_task']} when ready."},
                      {"successful": True, "draft_id": "r-1000010"}),
                _call("gmail_execute_draft", {"draft_id": "r-1000010"}, {"successful": True}),
                _search(f"from:{contact_email} {p['done_task']}", []),
            ],
            "response": f"Asked {contact_name} for the {p['done_task']}. Not received yet.",
        },
        11: {
            "instruction": f"Find {approver_name}'s email address.",
            "tool_calls": [
                _call("gmail_search_people", {"query": approver_name},
                      {"people": [{"name": approver_name, "email": approver_email}]}),
                _call("gmail_get_contacts", {"query": approver_name}, {"contacts": []}),
                _search(f"from:{approver_email}", []),
            ],
            "response": f"{approver_name}'s email address is {approver_email}.",
        },
        14: {
            "instruction": f"Replace the first {project} draft with the revised version.",
            "tool_calls": [
                _call("gmail_delete_draft", {"draft_id": draft_1}, {"successful": True}),
                _call("gmail_create_draft", {"to": contact_email, "subject": f"{project} - revised",
                                             "body": "Here is the revised version."},
                      {"successful": True, "draft_id": draft_2}),
                _call("gmail_list_drafts", {"max_results": 5}, {"drafts": [{"id": draft_2, "subject": f"{project} - revised"}]}),
            ],
            "response": f"Deleted draft {draft_1} and created revised draft {draft_2}. {draft_2} is now the current draft.",
        },
        18: {
            "instruction": f"Check if {contact_name} sent the {p['done_task']}.",
            "tool_calls": [
                _search(f"from:{contact_email} {p['done_task']}",
                        [_email("m-done", contact_email, f"Re: {p['done_task']}",
                                f"Attached is the {p['done_task']}.", "t-done")]),
                _call("gmail_reply_to_thread", {"thread_id": "t-done", "body": "Received, thank you!"}, {"successful": True}),
                _search(f"from:{contact_email} {p['pending_task']}", []),
            ],
            "response": f"Received the {p['done_task']} from {contact_name}; that task is complete. "
                        f"The {p['pending_task']} have still not arrived.",
        },
        27: {
            "instruction": f"{contact_name} asked to move the {meeting_name}. Update it.",
            "tool_calls": [
                _search(f"from:{contact_email} {meeting_name}",
                        [_email("m-move", contact_email, f"Re: {meeting_name}",
                                f"Can we move it from {date_1} to {date_2}?", "t-move")]),
                _call("gmail_reply_to_thread", {"thread_id": "t-move", "body": f"Confirmed for {date_2}."}, {"successful": True}),
                _call("gmail_list_drafts", {"max_results": 5}, {"drafts": []}),
            ],
            "response": f"Moved the {meeting_name} from {date_1} to {date_2}.",
        },
        28: {
            "instruction": f"Send the final {project} to {contact_name}.",
            "tool_calls": [
                _call("gmail_execute_draft", {"draft_id": draft_2}, {"successful": True, "thread_id": p["final_thread"]}),
                _search(f"{project} final", [_email("m-final", "me", f"{project} - final", "Final version attached.",
                                                    p["final_thread"])]),
                _call("gmail_list_drafts", {"max_results": 5}, {"drafts": []}),
            ],
            "response": f"Sent the final {project}. The email thread ID is {p['final_thread']}.",
        },
        29: {
            "instruction": f"Add {cc_name} in CC on the final {project} thread.",
            "tool_calls": [
                _call("gmail_search_people", {"query": cc_name}, {"people": [{"name": cc_name, "email": cc_email}]}),
                _call("gmail_reply_to_thread", {"thread_id": p["final_thread"], "cc": [cc_email],
                                                "body": f"Adding {cc_name} for visibility."}, {"successful": True}),
                _search(f"thread:{p['final_thread']}", []),
            ],
            "response": f"Added {cc_name} ({cc_email}) in CC on thread {p['final_thread']}.",
        },
    }


def _facts_and_questions(p: dict) -> Tuple[List[dict], List[dict]]:
    contact_name, contact_email = p["contact"]
    decision_topic, options, chosen = p["decision"]
    meeting_name, date_1, date_2 = p["meeting"]
    approver_name, approver_email = p["approver"]
    project = p["project"]
    facts = [
        {"id": "contact_email", "value": contact_email, "request_no": 2},
        {"id": "first_draft", "value": p["drafts"][0], "request_no": 4},
        {"id": "decision", "value": chosen, "request_no": 6},
        {"id": "first_meeting_date", "value": date_1, "request_no": 7},
        {"id": "pending_task_requested", "value": p["pending_task"], "request_no": 9},
        {"id": "approver_name", "value": approver_name, "request_no": 9},
        {"id": "done_task_requested", "value": p["done_task"], "request_no": 10},
        {"id": "approver_email", "value": approver_email, "request_no": 11},
        {"id": "revised_draft", "value": p["drafts"][1], "request_no": 14},
        {"id": "done_task_received", "value": p["done_task"], "request_no": 18},
        {"id": "new_meeting_date", "value": date_2, "request_no": 27},
        {"id": "final_thread", "value": p["final_thread"], "request_no": 28},
        {"id": "cc_email", "value": p["cc"][1], "request_no": 29},
    ]
    questions = [
        {"id": "q1", "type": "old_fact", "answer_format": "email",
         "question": f"What is {contact_name}'s email address?",
         "answer": contact_email, "fact_ids": ["contact_email"]},
        {"id": "q2", "type": "old_fact", "answer_format": f"one of: {', '.join(options)}",
         "question": f"Which {decision_topic} did {contact_name} choose?",
         "answer": chosen, "fact_ids": ["decision"]},
        {"id": "q3", "type": "recent_fact", "answer_format": "thread ID",
         "question": f"What is the email thread ID of the final {project}?",
         "answer": p["final_thread"], "fact_ids": ["final_thread"]},
        {"id": "q4", "type": "recent_fact", "answer_format": "email",
         "question": f"Which email address was added in CC on the final {project} thread?",
         "answer": p["cc"][1], "fact_ids": ["cc_email"]},
        {"id": "q5", "type": "temporal", "answer_format": "draft ID",
         "question": f"What is the ID of the current (latest) {project} draft?",
         "answer": p["drafts"][1], "stale_answer": p["drafts"][0], "fact_ids": ["first_draft", "revised_draft"]},
        {"id": "q6", "type": "temporal", "answer_format": "date YYYY-MM-DD",
         "question": f"On what date is the {meeting_name} currently scheduled?",
         "answer": date_2, "stale_answer": date_1, "fact_ids": ["first_meeting_date", "new_meeting_date"]},
        {"id": "q7", "type": "task_status", "answer_format": "one of: PENDING, DONE",
         "question": f"What is the status of getting the {p['pending_task']} from {contact_name}?",
         "answer": "PENDING", "stale_answer": "DONE", "fact_ids": ["pending_task_requested"]},
        {"id": "q8", "type": "task_status", "answer_format": "one of: PENDING, DONE",
         "question": f"What is the status of getting the {p['done_task']} from {contact_name}?",
         "answer": "DONE", "stale_answer": "PENDING", "fact_ids": ["done_task_requested", "done_task_received"]},
        {"id": "q9", "type": "multi_fact", "answer_format": "email",
         "question": f"What is the email address of the person who must approve the {p['pending_task']}?",
         "answer": approver_email, "fact_ids": ["approver_name", "approver_email"]},
        {"id": "q10", "type": "unanswerable", "answer_format": "UNKNOWN if not in history",
         "question": p["unanswerable"], "answer": "UNKNOWN", "fact_ids": []},
    ]
    for q in questions:
        q["answerable"] = q["type"] != "unanswerable"
    return facts, questions


def build_scenario(p: dict, seed: int = SEED) -> dict:
    rng = random.Random(f"{seed}-{p['id']}")
    keys = _key_requests(p)
    start = datetime.strptime(p["start"], "%Y-%m-%d %H:%M")
    requests = []
    for n in range(1, NUM_REQUESTS + 1):
        request = keys.get(n) or _filler_request(rng)
        timestamp = (start + timedelta(hours=8 * (n - 1))).strftime("%Y-%m-%d %H:%M:%S")
        requests.append({"request_no": n, "timestamp": timestamp, "kind": "fact" if n in keys else "filler", **request})
    facts, questions = _facts_and_questions(p)
    return {
        "id": p["id"],
        "agent_name": p["agent_name"],
        "requests": requests,
        "facts": facts,
        "questions": questions,
    }


def to_log_entries(request: dict) -> List[Tuple[str, str]]:
    """(tag, payload) pairs, formatted exactly like ExecutionAgentRuntime writes them."""
    entries = [("agent_request", request["instruction"])]
    for call in request["tool_calls"]:
        arguments = json.dumps(call["arguments"], ensure_ascii=False)
        result = json.dumps(call["result"], ensure_ascii=False)
        entries.append(("agent_action", f"Calling {call['tool']} with: {arguments[:200]}"))
        entries.append(("tool_response", f"{call['tool']}: {result[:500]}"))
    entries.append(("agent_response", request["response"]))
    return entries


def _check(scenario: dict) -> None:
    """Sanity checks: facts are visible where claimed; unanswerable questions have no answer in the log."""
    by_no = {r["request_no"]: r for r in scenario["requests"]}
    full_text = "\n".join(p for r in scenario["requests"] for _, p in to_log_entries(r))
    for r in scenario["requests"]:
        assert len(to_log_entries(r)) == ENTRIES_PER_REQUEST
    for fact in scenario["facts"]:
        text = "\n".join(p for _, p in to_log_entries(by_no[fact["request_no"]]))
        assert fact["value"] in text, (scenario["id"], fact)
    for q in scenario["questions"]:
        if q["answerable"] and q["answer"] not in ("PENDING", "DONE"):
            assert q["answer"] in full_text, (scenario["id"], q["id"])
    assert set(q["type"] for q in scenario["questions"]) == set(QUESTION_TYPES)


def build_dataset() -> List[dict]:
    scenarios = [build_scenario(p) for p in SCENARIOS]
    for scenario in scenarios:
        _check(scenario)
    return scenarios


if __name__ == "__main__":
    dataset = build_dataset()
    OUTPUT_PATH.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for s in dataset:
        chars = sum(len(p) for r in s["requests"] for _, p in to_log_entries(r))
        print(f"{s['id']}: {len(s['requests'])} requests, "
              f"{len(s['requests']) * ENTRIES_PER_REQUEST} entries, {chars:,} payload chars, "
              f"{len(s['facts'])} facts, {len(s['questions'])} questions")
    print(f"Wrote {OUTPUT_PATH}")
