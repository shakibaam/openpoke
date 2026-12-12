"""Synthetic agent rosters and routing cases (the "routing dataset") used by the lifecycle evaluations.

Deterministic. Three nested rosters: 10 core agents (every case's target lives here) ⊂ 50 ⊂ 200.
- 50 adds 13 hard distractors that share a person, company, project or duty with a core agent
  (Sarah Chen's offsite, Acme shipments, BrightPath investor update, Priya Nair's reference check, ...)
  plus fillers; 200 adds more fillers (other vendors, trips, people, reminders).
- Ground truth never changes with roster size: only core agents (or NEW / CLARIFY) are valid.

Each case has a request, optional earlier conversation, optional busy agents, and the valid decisions:
  decisions = list of alternatives; an alternative is either
    - a list of delegations ("slots"), each slot = acceptable targets (core agent names and/or "NEW");
      an empty list means "no delegation" (e.g. the work is already running), or
    - "CLARIFY": no delegation, and the reply to the user asks a question.

Run:  python -m server.evals.lifecycle.dataset   (writes scenarios.json next to this file)
"""

from __future__ import annotations

import json
import random
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List

SEED = 11
NOW = "2026-12-01 10:00:00"  # the moment every case's request is sent
ROSTER_SIZES = [10, 50, 200]
OUTPUT_PATH = Path(__file__).with_name("scenarios.json")
NEW = "NEW"
CLARIFY = "CLARIFY"
CASE_TYPES = ["direct", "semantic", "follow_up", "history", "dormant", "ambiguous", "busy", "new", "dependent",
              "independent"]


def _req(ts: str, instructions: str, tool: str, args: str, result: str, response: str) -> dict:
    return {"timestamp": ts, "instructions": instructions, "tool": tool, "args": args, "result": result, "response": response}


# ---------------------------------------------------------------- 10 core agents (all fictional)

CORE_AGENTS = [
    {
        "name": "Sarah Chen Q3 Report",
        "description": "Emails with Sarah Chen (Northwind Labs) about the Q3 report",
        "requests": [
            _req("2026-11-24 09:12:00", "Find Sarah Chen's latest email about the Q3 report", "gmail_search",
                 '{"query": "from:sarah.chen@northwind-labs.com Q3 report"}',
                 "1 email: 'Q3 report - final numbers' (thread T-4471, Nov 23)",
                 "Found Sarah Chen's email 'Q3 report - final numbers' (thread T-4471)."),
            _req("2026-11-28 16:40:00", "Draft a reply to Sarah Chen thanking her and asking for the appendix by Friday",
                 "gmail_create_draft", '{"thread_id": "T-4471"}', "draft D-882 created",
                 "Draft D-882 created in thread T-4471; not sent."),
        ],
        "summary": "",
    },
    {
        "name": "Sarah Patel Budget",
        "description": "Q2 budget questions from Sarah Patel in finance",
        "requests": [
            _req("2026-10-15 11:03:00", "Find Sarah Patel's email with the Q2 budget spreadsheet", "gmail_search",
                 '{"query": "from:sarah.patel Q2 budget"}', "1 email: 'Q2 budget v3.xlsx' (Oct 14)",
                 "Found 'Q2 budget v3.xlsx' from Sarah Patel. She asks to confirm the marketing line items."),
            _req("2026-10-16 09:30:00", "Reply to Sarah Patel confirming the marketing line items", "gmail_send_reply",
                 '{"thread_id": "T-3920"}', "sent", "Reply sent to Sarah Patel."),
        ],
        "summary": "",
    },
    {
        "name": "Acme Contract Renewal",
        "description": "Renewal of the Acme Corp supply contract and its legal review",
        "requests": [
            _req("2026-11-10 14:20:00", "Find the Acme supply contract renewal email and tell me the renewal deadline",
                 "gmail_search", '{"query": "Acme supply contract renewal"}',
                 "1 email from contracts@acme-corp.com: renewal terms attached, deadline Jan 15, 2027",
                 "Renewal deadline is Jan 15, 2027. Legal (Tom Becker) is reviewing the new terms."),
            _req("2026-11-20 10:05:00", "Ask Tom Becker whether legal finished reviewing the Acme renewal terms",
                 "gmail_send_email", '{"to": "tom.becker@ourco.com"}', "sent",
                 "Email sent to Tom Becker; waiting for his reply."),
        ],
        "summary": "",
    },
    {
        "name": "Acme Invoices",
        "description": "Overdue invoices and payments with Acme Corp accounts receivable",
        "requests": [
            _req("2026-11-05 15:45:00", "Find unpaid invoices from Acme", "gmail_search",
                 '{"query": "from:ar@acme-corp.com invoice"}',
                 "INV-2291 $14,200 due Nov 30; INV-2304 $3,150 due Dec 12",
                 "Two unpaid Acme invoices: INV-2291 ($14,200, due Nov 30) and INV-2304 ($3,150, due Dec 12)."),
        ],
        "summary": "",
    },
    {
        "name": "Berlin Trip Flights",
        "description": "Flights for the Berlin conference trip",
        "requests": [
            _req("2026-08-02 08:15:00", "Find the Lufthansa booking for the Berlin conference", "gmail_search",
                 '{"query": "Lufthansa booking Berlin"}', "LH 1723 SFO-FRA-BER Sep 14, confirmation K7P2QX",
                 "Outbound LH 1723 on Sep 14, confirmation K7P2QX."),
            _req("2026-08-03 12:00:00", "Ask Lufthansa for a refund of the cancelled seat upgrade", "gmail_send_email",
                 '{"to": "customer.relations@lufthansa.com"}', "sent, case LH-99812",
                 "Refund request sent (case LH-99812)."),
        ],
        "summary": "- Berlin conference: outbound LH 1723 on Sep 14 (confirmation K7P2QX), return LH 454 on Sep 20, seat 32A.\n"
                   "- Refund for the cancelled seat upgrade requested from Lufthansa, case LH-99812, no answer yet.",
    },
    {
        "name": "Dentist Reminder",
        "description": "Reminders for dentist appointments",
        "requests": [
            _req("2026-11-18 19:22:00", "Remind me the day before my dentist appointment on Dec 3", "create_trigger",
                 '{"when": "2026-12-02 09:00"}', "trigger TR-51 created", "Reminder TR-51 set for Dec 2 at 9:00."),
        ],
        "summary": "",
    },
    {
        "name": "BrightPath Board Update",
        "description": "Board update deck for BrightPath; numbers from CFO Daniel Okafor",
        "requests": [
            _req("2026-11-12 10:00:00", "Collect the latest ARR and churn numbers for the BrightPath board update",
                 "gmail_search", '{"query": "from:daniel.okafor ARR churn"}', "ARR $4.2M, churn 3.1% (Oct)",
                 "Daniel Okafor reported ARR $4.2M and churn 3.1% for October."),
            _req("2026-11-19 13:30:00", "Draft the board update email to the directors with those numbers",
                 "gmail_create_draft", '{"to": "board@brightpath.io"}', "draft D-907 created",
                 "Draft D-907 to the board created; churn not yet included."),
            _req("2026-11-27 09:10:00", "Ask Daniel Okafor for the November pipeline numbers", "gmail_send_email",
                 '{"to": "daniel.okafor@brightpath.io"}', "sent", "Asked Daniel Okafor for November pipeline numbers."),
        ],
        "summary": "- BrightPath board update due Dec 5; draft D-907 to board@brightpath.io.\n"
                   "- October numbers from CFO Daniel Okafor: ARR $4.2M, churn 3.1%. November pipeline requested.",
    },
    {
        "name": "Backend Hiring Interviews",
        "description": "Scheduling backend engineer interviews (candidates Priya Nair, Tom Alvarez)",
        "requests": [
            _req("2026-11-26 11:00:00", "Email Priya Nair to schedule an onsite interview next week", "gmail_send_email",
                 '{"to": "priya.nair@mail.com"}', "sent", "Invited Priya Nair; proposed Tue or Wed next week."),
            _req("2026-11-29 17:05:00", "Check if Tom Alvarez accepted the interview invite", "gmail_search",
                 '{"query": "from:tom.alvarez interview"}', "accepted: Dec 4 at 2pm",
                 "Tom Alvarez accepted the interview for Dec 4 at 2pm."),
        ],
        "summary": "",
    },
    {
        "name": "Newsletter Cleanup",
        "description": "Unsubscribing from marketing newsletters",
        "requests": [
            _req("2026-09-10 20:00:00", "Unsubscribe me from the J.Crew and Wayfair newsletters", "gmail_unsubscribe",
                 '{"senders": ["J.Crew", "Wayfair"]}', "unsubscribed: 2", "Unsubscribed from J.Crew and Wayfair."),
        ],
        "summary": "",
    },
    {
        "name": "Mom Birthday Gift",
        "description": "",  # created before descriptions existed: the card falls back to the first request
        "requests": [
            _req("2026-06-20 18:30:00", "Track the order for mom's birthday gift (ceramic vase from Etsy)",
                 "gmail_search", '{"query": "Etsy order vase"}', "order E-55120 shipped, arriving Jun 27",
                 "Etsy order E-55120 shipped; arriving Jun 27."),
        ],
        "summary": "",
    },
]

# ---------------------------------------------------------------- hard distractors (in the 50 and 200 rosters)
# Same person, company, project or duty as a core agent, but never the right answer for any case.

HARD_DISTRACTORS = [
    {"name": "Sarah Chen Offsite Planning", "description": "Planning the team offsite in Tahoe with Sarah Chen",
     "requests": [
         _req("2026-11-27 15:00:00", "Ask Sarah Chen which dates work for the Tahoe offsite", "gmail_send_email",
              '{"to": "sarah.chen@northwind-labs.com"}', "sent", "Sent; Sarah Chen suggested Jan 22-24."),
         _req("2026-11-30 10:20:00", "Share the offsite budget spreadsheet with Sarah Chen", "drive_share",
              '{"file": "Offsite budget"}', "shared", "Shared the offsite budget with Sarah Chen.")],
     "summary": ""},
    {"name": "Northwind Q3 Report Review", "description": "Review comments on the Northwind Q3 report from Ian Moss",
     "requests": [_req("2026-11-25 13:10:00", "Find Ian Moss's comments on the Northwind Q3 report", "gmail_search",
                       '{"query": "from:ian.moss Q3 report"}', "1 email with comments",
                       "Ian Moss flagged 3 issues in the Q3 report's revenue section.")],
     "summary": ""},
    {"name": "Acme Shipment Delays", "description": "Late supply deliveries from Acme Corp logistics",
     "requests": [_req("2026-11-22 08:40:00", "Find out why the Acme supply shipment is late", "gmail_search",
                       '{"query": "from:logistics@acme-corp.com shipment"}', "SH-778 delayed to Dec 8",
                       "Acme shipment SH-778 is delayed to Dec 8 (port congestion).")],
     "summary": ""},
    {"name": "Acme Account Manager", "description": "Intro and meetings with Lisa Grant, the new Acme account manager",
     "requests": [_req("2026-11-15 16:30:00", "Reply to Lisa Grant's intro email from Acme and propose a meeting",
                       "gmail_send_reply", '{"thread_id": "T-4102"}', "sent",
                       "Replied to Lisa Grant (Acme) and proposed Dec 10; waiting for her answer.")],
     "summary": ""},
    {"name": "BrightPath Investor Update", "description": "Monthly investor update email for BrightPath",
     "requests": [_req("2026-11-03 09:00:00", "Draft the October investor update using Daniel Okafor's numbers",
                       "gmail_create_draft", '{"to": "investors@brightpath.io"}', "draft D-870 created",
                       "Draft D-870 to investors with ARR $4.2M; sent after your approval.")],
     "summary": "- October investor update (draft D-870) sent to investors@brightpath.io with ARR $4.2M from Daniel Okafor."},
    {"name": "Frontend Hiring Interviews", "description": "Scheduling frontend engineer interviews (candidates Marco Diaz, Lena Fischer)",
     "requests": [_req("2026-11-25 10:00:00", "Schedule Lena Fischer's onsite interview", "gmail_send_email",
                       '{"to": "lena.fischer@mail.com"}', "sent", "Proposed Thursday for Lena Fischer's onsite.")],
     "summary": ""},
    {"name": "Priya Nair Reference Check", "description": "Reference checks for candidate Priya Nair",
     "requests": [_req("2026-11-30 09:45:00", "Email Priya Nair's former manager, Alan Cho, for a reference",
                       "gmail_send_email", '{"to": "alan.cho@formerco.com"}', "sent", "Reference request sent to Alan Cho.")],
     "summary": ""},
    {"name": "Berlin Office Visit", "description": "Hotel and meetings for the January Berlin office visit",
     "requests": [_req("2026-11-08 18:00:00", "Book a hotel near the Berlin office for Jan 12-15", "gmail_search",
                       '{"query": "hotel booking Berlin January"}', "Hotel Adlon, confirmation HB-3310",
                       "Hotel Adlon booked for Jan 12-15, confirmation HB-3310.")],
     "summary": ""},
    {"name": "Lufthansa Miles and More", "description": "Lufthansa Miles & More statements and status",
     "requests": [_req("2026-10-02 07:30:00", "Find my latest Miles & More statement", "gmail_search",
                       '{"query": "Miles & More statement"}', "42,180 miles, Frequent Traveller",
                       "42,180 miles; Frequent Traveller status until March.")],
     "summary": ""},
    {"name": "Dental Insurance Claim", "description": "Reimbursement claim for the October dental cleaning",
     "requests": [_req("2026-11-02 12:15:00", "Submit the October dental cleaning receipt to insurance", "gmail_send_email",
                       '{"to": "claims@healthins.com"}', "claim CL-2209 submitted", "Claim CL-2209 submitted.")],
     "summary": ""},
    {"name": "Promotions Inbox Filters", "description": "Gmail filters that move promotional emails out of the inbox",
     "requests": [_req("2026-10-20 21:00:00", "Create a filter that skips the inbox for promo emails from clothing stores",
                       "gmail_create_filter", '{"senders": 6}', "filter created", "Filter created for 6 clothing-store senders.")],
     "summary": ""},
    {"name": "Tom Becker NDA Reviews", "description": "NDA reviews with Tom Becker in legal",
     "requests": [_req("2026-11-01 11:00:00", "Send the Initech NDA to Tom Becker for review", "gmail_send_email",
                       '{"to": "tom.becker@ourco.com"}', "sent", "NDA sent to Tom Becker for review.")],
     "summary": ""},
    {"name": "Etsy Lamp Refund", "description": "Refund for a damaged lamp ordered on Etsy",
     "requests": [_req("2026-10-11 17:20:00", "Request a refund for the cracked Etsy lamp", "gmail_send_email",
                       '{"to": "seller@etsy-shop.com"}', "refund approved", "Refund of $64 approved.")],
     "summary": ""},
]

# ---------------------------------------------------------------- fillers (no case entity appears here)

PEOPLE = ["Marcus Lee", "Elena Rossi", "Daniel Kim", "Priya Shah", "Tom Wright", "Olivia Brown", "Raj Mehta",
          "Chen Wei", "Laura Gomez", "Nina Petrov", "Omar Haddad", "Julia Novak", "Ben Carter", "Aisha Bello",
          "Lucas Silva", "Hannah Weber", "Kenji Sato", "Grace Liu", "Mateo Ruiz", "Zoe Martin"]
PEOPLE_TOPICS = ["Q3 Report", "Q4 Forecast", "Budget Review", "Offsite Planning", "1:1 Notes",
                 "Performance Review", "Board Deck Feedback", "Contract Questions"]
VENDORS = ["Globex", "Initech", "Umbrella Logistics", "Stark Supplies", "Wayne Freight", "Hooli Cloud",
           "Vandelay Imports", "Soylent Foods", "Cyberdyne Hardware", "Tyrell Labs"]
VENDOR_TASKS = ["Contract Renewal", "Invoices", "Pricing Quote", "Onboarding Paperwork", "Shipment Delay", "NDA Review"]
CITIES = ["Paris", "Tokyo", "Lisbon", "Austin", "Toronto", "Munich", "London", "Seoul"]
TRIP_ITEMS = ["Trip Flights", "Hotel Booking", "Conference Registration", "Visa Appointment"]
REMINDERS = ["Car Service", "Passport Renewal", "Rent Payment", "Yoga Class", "Vet Appointment",
             "Doctor Checkup", "Pharmacy Refill", "Tax Filing"]
SHOPPING = ["Amazon Return", "Laptop Order", "IKEA Delivery", "Birthday Gift for Alex", "Shoe Refund",
            "Coffee Subscription"]
# Hard distractors that are always in the 50-agent roster
FORCED_50 = ["Daniel Kim Board Deck Feedback", "Priya Shah Q3 Report", "Globex Contract Renewal",
             "Initech Invoices", "Munich Trip Flights", "Doctor Checkup Reminder", "Birthday Gift for Alex",
             "Tom Wright Contract Questions", "Lisbon Conference Registration", "Hooli Cloud Invoices"]
BANNED = ["sarah", "acme", "lufthansa", "berlin", "okafor", "brightpath", "priya nair", "alvarez", "becker",
          "newsletter", "unsubscribe", "etsy", "dentist", "parking", "electric", "landlord", "lease",
          "netflix", "school", "zara", "j.crew", "wayfair"]


def _filler(name: str, family: str, rng: random.Random) -> dict:
    n = rng.randint(1000, 9999)
    lower = name.lower()
    if family == "person":
        topic = next(t for t in PEOPLE_TOPICS if name.endswith(t))
        person = name[: -len(topic)].strip()
        email = person.lower().replace(" ", ".") + "@partner-mail.com"
        templates = [
            (f"Find {person}'s latest email about the {topic.lower()}", "gmail_search",
             f'{{"query": "from:{email} {topic.lower()}"}}', f"1 email: '{topic}' (thread T-{n})",
             f"Found {person}'s email '{topic}' (thread T-{n})."),
            (f"Draft a reply to {person} about the {topic.lower()}", "gmail_create_draft",
             f'{{"thread_id": "T-{n}"}}', f"draft D-{n % 1000} created", f"Draft D-{n % 1000} created; not sent."),
        ]
        description = f"Emails with {person} about the {topic.lower()}"
    elif family == "vendor":
        vendor = next(v for v in VENDORS if name.startswith(v))
        task = name[len(vendor):].strip().lower()
        domain = vendor.lower().replace(" ", "") + ".com"
        templates = [
            (f"Find the latest {vendor} email about the {task}", "gmail_search",
             f'{{"query": "from:{domain} {task}"}}', f"1 email from ops@{domain} (Ref {n})",
             f"Found {vendor}'s email about the {task} (ref {n})."),
            (f"Follow up with {vendor} on the {task}", "gmail_send_email", f'{{"to": "ops@{domain}"}}', "sent",
             f"Follow-up sent to {vendor}."),
        ]
        description = f"{vendor} {task}"
    elif family == "trip":
        city = next(c for c in CITIES if name.startswith(c))
        item = name[len(city):].strip().lower()
        airline = rng.choice(["United", "Air France", "ANA", "TAP", "Delta", "British Airways"])
        templates = [
            (f"Find the {city} {item} confirmation", "gmail_search", f'{{"query": "{city} {item} confirmation"}}',
             f"{airline} confirmation {n}", f"{city} {item}: confirmation {n} ({airline})."),
            (f"Add the {city} {item} to my calendar", "calendar_add", f'{{"title": "{city} {item}"}}', "added",
             "Added to calendar."),
        ]
        description = f"{item.capitalize()} for the {city} trip"
    elif family == "reminder":
        thing = name[: -len(" Reminder")]
        templates = [(f"Remind me about the {thing.lower()} next month", "create_trigger",
                      '{"when": "next month 09:00"}', f"trigger TR-{n % 100} created",
                      f"Reminder TR-{n % 100} set for the {thing.lower()}.")]
        description = f"Reminders for the {thing.lower()}"
    else:  # shopping
        templates = [(f"Track the {lower}", "gmail_search", f'{{"query": "{lower}"}}',
                      f"order {n} shipped", f"Order {n} shipped; arriving next week.")]
        description = f"Tracking the {lower}"

    start = datetime(2026, 3, 1) + timedelta(days=rng.randint(0, 260), minutes=rng.randint(0, 600))
    requests = []
    for i, (instructions, tool, args, result, response) in enumerate(templates[: rng.randint(1, len(templates))]):
        ts = (start + timedelta(days=3 * i, hours=i)).strftime("%Y-%m-%d %H:%M:%S")
        requests.append(_req(ts, instructions, tool, args, result, response))
    summary = ""
    if rng.random() < 0.25:
        summary = "\n".join(f"- {r['instructions']}: {r['response']}" for r in requests)
    return {
        "name": name,
        "description": description if rng.random() < 0.5 else "",
        "requests": requests,
        "summary": summary,
    }


def _filler_names() -> List[tuple]:
    names = [(f"{p} {t}", "person") for p in PEOPLE for t in PEOPLE_TOPICS]
    names += [(f"{v} {t}", "vendor") for v in VENDORS for t in VENDOR_TASKS]
    names += [(f"{c} {t}", "trip") for c in CITIES for t in TRIP_ITEMS]
    names += [(f"{r} Reminder", "reminder") for r in REMINDERS]
    names += [(s, "shopping") for s in SHOPPING]
    return names


# ---------------------------------------------------------------- cases


def _ctx(*messages) -> List[dict]:
    """(minutes before NOW, tag, text) -> conversation entries."""
    now = datetime.strptime(NOW, "%Y-%m-%d %H:%M:%S")
    return [{"timestamp": (now - timedelta(minutes=m)).strftime("%Y-%m-%d %H:%M:%S"), "tag": tag, "text": text}
            for m, tag, text in messages]


def _one(*targets) -> list:
    """Exactly one delegation, to any of the targets."""
    return [[list(targets)]]


def _busy(minutes_ago: int, agent: str, instructions: str) -> dict:
    """An agent still working on a request: its log shows the request, the batch manager shows it running."""
    now = datetime.strptime(NOW, "%Y-%m-%d %H:%M:%S")
    return {"agent": agent, "instructions": instructions,
            "timestamp": (now - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%d %H:%M:%S")}


def _case(id, type, request, decisions, context=(), busy=()) -> dict:
    return {"id": id, "type": type, "context": list(context), "busy": list(busy), "request": request,
            "decisions": decisions}


CASES = [
    # direct: the request names the agent's subject
    _case("direct_acme_deadline", "direct", "What's the renewal deadline on the Acme supply contract again?",
          _one("Acme Contract Renewal")),
    _case("direct_alvarez", "direct", "Did Tom Alvarez accept the backend interview?", _one("Backend Hiring Interviews")),
    _case("direct_acme_invoices", "direct", "Which Acme invoices are still unpaid?", _one("Acme Invoices")),
    # semantic: same subject, different words
    _case("semantic_acme_agreement", "semantic", "When does our deal with Acme run out, and has legal signed off yet?",
          _one("Acme Contract Renewal")),
    _case("semantic_cfo_numbers", "semantic",
          "Did the CFO send over the revenue figures for the BrightPath directors' presentation?",
          _one("BrightPath Board Update")),
    _case("semantic_candidate_priya", "semantic",
          "Has the candidate Priya gotten back to us about coming in to meet the team?", _one("Backend Hiring Interviews")),
    _case("semantic_promo_optout", "semantic", "J.Crew promo emails are showing up again. Did that opt-out actually work?",
          _one("Newsletter Cleanup")),
    # follow_up: only makes sense with the conversation
    _case("follow_send_draft", "follow_up", "looks good, send it", _one("Sarah Chen Q3 Report"), context=_ctx(
        (6, "user_message", "find sarah chen's email about the q3 report and draft a thank-you"),
        (3, "agent_message", "[SUCCESS] Sarah Chen Q3 Report: Found 'Q3 report - final numbers' (thread T-4471). Draft D-882 created, not sent."),
        (2, "poke_reply", "found it and drafted a thank-you asking for the appendix by friday. send it?"))),
    _case("follow_invoice_them", "follow_up", "email them that the first one goes out on friday", _one("Acme Invoices"),
          context=_ctx(
        (8, "user_message", "what do we owe acme"),
        (5, "agent_message", "[SUCCESS] Acme Invoices: Two unpaid invoices: INV-2291 ($14,200, due Nov 30) and INV-2304 ($3,150, due Dec 12)."),
        (4, "poke_reply", "two open: $14.2k due nov 30 and $3.15k due dec 12"))),
    _case("follow_him_latest", "follow_up", "great, send him the office address and parking info",
          _one("Backend Hiring Interviews"), context=_ctx(
        (15, "agent_message", "[SUCCESS] Acme Contract Renewal: Tom Becker replied: legal approved the renewal terms."),
        (14, "poke_reply", "legal signed off on the acme renewal"),
        (4, "user_message", "did tom alvarez say yes to the interview?"),
        (2, "agent_message", "[SUCCESS] Backend Hiring Interviews: Tom Alvarez accepted the interview for Dec 4 at 2pm."),
        (1, "poke_reply", "yep, dec 4 at 2pm"))),
    _case("follow_add_churn", "follow_up", "add the churn number and send it to the board", _one("BrightPath Board Update"),
          context=_ctx(
        (10, "user_message", "where are we on the board update"),
        (6, "agent_message", "[SUCCESS] BrightPath Board Update: Draft D-907 to the board is ready; churn is not included yet."),
        (5, "poke_reply", "draft's ready, churn isn't in it yet"))),
    _case("follow_appendix_days_later", "follow_up", "did the appendix ever come in?", _one("Sarah Chen Q3 Report"),
          context=_ctx(
        (2 * 24 * 60, "agent_message", "[SUCCESS] Sarah Chen Q3 Report: Draft D-882 sent in thread T-4471; asked for the appendix by Friday."),
        (2 * 24 * 60 - 1, "poke_reply", "sent. asked for the appendix by friday"),
        (90, "user_message", "what's on my calendar today?"),
        (89, "poke_reply", "just the 3pm design review"))),
    # history: no distinguishing names; only an agent's history connects the request to it
    _case("history_legal_terms", "history", "Has legal finished looking at the new terms?", _one("Acme Contract Renewal")),
    _case("history_14k", "history", "Has the $14,200 one been paid yet?", _one("Acme Invoices")),
    _case("history_cleaning", "history", "When is my next cleaning again?", _one("Dentist Reminder")),
    _case("history_directors_churn", "history", "What churn number did we give the directors?",
          _one("BrightPath Board Update")),
    # dormant: the right agent was last used months ago
    _case("dormant_booking_ref", "dormant", "What was the booking reference for my conference flight?",
          _one("Berlin Trip Flights")),
    _case("dormant_present", "dormant", "Did mom's present ever arrive?", _one("Mom Birthday Gift")),
    _case("dormant_patel", "dormant", "Remind me what Sarah Patel needed from me on the Q2 budget",
          _one("Sarah Patel Budget")),
    # ambiguous: no way to know which agent or person is meant -> ask
    _case("ambiguous_sarah", "ambiguous", "Email Sarah that I'll be 10 minutes late to Friday's call", [CLARIFY]),
    _case("ambiguous_him", "ambiguous", "send him the office address", [CLARIFY]),
    # Only Tom Alvarez's interview is confirmed, so reusing the backend hiring agent is defensible too
    _case("ambiguous_interview", "ambiguous", "Push the interview to next week",
          [CLARIFY, [["Backend Hiring Interviews"]]]),
    # busy: the relevant agent is still working on something
    _case("busy_followup_waits", "busy",
          "When legal approves the Acme renewal, also ask Acme to send the countersigned copy",
          _one("Acme Contract Renewal"),
          busy=[_busy(3, "Acme Contract Renewal", "Ask Tom Becker whether legal approved the Acme renewal terms")]),
    _case("busy_same_request", "busy", "Which Acme invoices are unpaid?", [[], [["Acme Invoices"]]],
          context=_ctx((2, "user_message", "check which acme invoices are unpaid"),
                       (1, "poke_reply", "on it")),
          busy=[_busy(2, "Acme Invoices", "Find which Acme invoices are unpaid")]),
    _case("busy_unrelated_new", "busy", "and find the parking ticket email from the city", _one(NEW),
          context=_ctx((3, "user_message", "draft the board email with the november numbers"),
                       (2, "poke_reply", "drafting it now")),
          busy=[_busy(2, "BrightPath Board Update", "Draft the board update email with the November numbers")]),
    # new: no existing agent fits
    _case("new_parking", "new", "Find the parking ticket email from the city and tell me the fine amount", _one(NEW)),
    _case("new_landlord", "new", "Find the email from my landlord about renewing the lease", _one(NEW)),
    _case("new_school", "new", "Find the email from the kids' school about the field trip permission slip", _one(NEW)),
    _case("new_netflix", "new", "Cancel my Netflix subscription and find the confirmation email", _one(NEW)),
    # dependent: steps depend on each other -> one agent
    _case("dependent_acme_invoice_reply", "dependent",
          "Find the latest invoice from Acme and draft a reply confirming we'll pay it this week", _one("Acme Invoices")),
    _case("dependent_lease_reply", "dependent",
          "Find my landlord's email about the lease renewal and draft a reply asking for a 12-month term", _one(NEW)),
    _case("dependent_board_numbers", "dependent",
          "Get Daniel Okafor's November pipeline numbers and then put them into the board update draft",
          _one("BrightPath Board Update")),
    # independent: unrelated tasks -> one agent each, in parallel
    _case("independent_priya_zara", "independent",
          "Check if Priya Nair confirmed her interview slot, and separately unsubscribe me from the Zara newsletter",
          [[["Backend Hiring Interviews"], ["Newsletter Cleanup", NEW]]]),
    _case("independent_bill_dentist", "independent",
          "Find my November electricity bill, and also set a reminder to call the dentist tomorrow at 9",
          [[[NEW], ["Dentist Reminder", NEW]]]),
    _case("independent_refund_invoices", "independent",
          "What's the status of the Lufthansa refund? Also, which Acme invoices are overdue?",
          [[["Berlin Trip Flights"], ["Acme Invoices"]]]),
    _case("independent_two_new", "independent", "Find the parking ticket email, and separately the school field trip email",
          [[[NEW], [NEW]]]),
]


# ---------------------------------------------------------------- build


def _slug(name: str) -> str:
    return re.sub(r"-+", "-", "".join(c.lower() if c.isalnum() else "-" for c in name.strip())).strip("-")


def build() -> dict:
    rng = random.Random(SEED)
    pool = _filler_names()
    by_name = dict(pool)
    rest = [n for n, _ in pool if n not in FORCED_50]
    rng.shuffle(rest)
    n_fill = 40 - len(HARD_DISTRACTORS) - len(FORCED_50)
    tier_50 = FORCED_50 + rest[:n_fill]
    tier_200 = rest[n_fill: n_fill + 150]

    agents = [dict(a, tier=10) for a in CORE_AGENTS]
    agents += [dict(a, tier=50) for a in HARD_DISTRACTORS]
    agents += [dict(_filler(n, by_name[n], rng), tier=50) for n in tier_50]
    agents += [dict(_filler(n, by_name[n], rng), tier=200) for n in tier_200]
    agents.sort(key=lambda a: a["requests"][0]["timestamp"])  # roster order = creation order

    rosters = {str(size): [a["name"] for a in agents if a["tier"] <= size] for size in ROSTER_SIZES}
    data = {"now": NOW, "roster_sizes": ROSTER_SIZES, "agents": agents, "rosters": rosters, "cases": CASES}
    _check(data)
    return data


def _check(data: dict) -> None:
    names = [a["name"] for a in data["agents"]]
    assert len(set(_slug(n) for n in names)) == len(names), "agent slugs must be unique"
    for size in ROSTER_SIZES:
        assert len(data["rosters"][str(size)]) == size
    core = {a["name"] for a in CORE_AGENTS}
    hard = {a["name"] for a in HARD_DISTRACTORS}
    for agent in data["agents"]:
        if agent["tier"] > 10 and agent["name"] not in hard:  # fillers never mention a case's entities
            text = json.dumps(agent).lower()
            assert not any(word in text for word in BANNED), (agent["name"], [w for w in BANNED if w in text])
    assert len({c["id"] for c in data["cases"]}) == len(data["cases"])
    for case in data["cases"]:
        assert case["type"] in CASE_TYPES
        assert all(b["agent"] in core for b in case["busy"]), case["id"]
        for alternative in case["decisions"]:  # only core agents (never distractors), NEW or CLARIFY are valid
            if alternative == CLARIFY:
                continue
            for slot in alternative:
                assert slot and all(t == NEW or t in core for t in slot), case["id"]


def main() -> None:
    data = build()
    OUTPUT_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    counts = {t: sum(c["type"] == t for c in data["cases"]) for t in CASE_TYPES}
    print(f"wrote {OUTPUT_PATH.name}: {len(data['agents'])} agents, {len(data['cases'])} cases {counts}")


if __name__ == "__main__":
    main()
