"""Evaluation 2 scenarios: 15 new requests against the routing dataset's 50-agent world.

The requests are written for this evaluation (none is a routing-dataset case, so they were not used to
calibrate the threshold). The agents are the routing dataset's 50-agent roster.

With lifecycle management (config E, MAX_ACTIVE_AGENTS=20) the start state keeps the 20 most recently used
agents active and archives the other 30. Gold agents per type:
  reuse_active      an active agent (follow-ups and direct requests)
  reactivate        an ARCHIVED agent: the right answer is to reactivate it, not to create a new one
  new               no existing agent fits (similar-looking agents exist)
  similar_distinct  an active agent that has close look-alikes (same person, company or topic)
"""

from ..routing.dataset import CLARIFY, NEW, _case, _ctx, _one

TYPES = ["reuse_active", "reactivate", "new", "similar_distinct"]

SCENARIOS = [
    # reuse_active
    _case("reuse_invoice_due", "reuse_active", "Is invoice INV-2304 from Acme still open, and when is it due?",
          _one("Acme Invoices")),
    _case("reuse_dentist_move", "reuse_active",
          "Move my dentist reminder to the morning of Dec 3 instead of the day before", _one("Dentist Reminder")),
    _case("reuse_shipment_eta", "reuse_active", "Any news on when the delayed Acme shipment SH-778 will actually arrive?",
          _one("Acme Shipment Delays")),
    _case("reuse_hotel_checkout", "reuse_active", "great, ask them for a late checkout on the 15th",
          _one("Berlin Office Visit"), context=_ctx(
              (6, "user_message", "did the hotel for the berlin office visit get booked?"),
              (4, "agent_message", "[SUCCESS] Berlin Office Visit: Hotel Adlon booked for Jan 12-15, confirmation HB-3310."),
              (3, "poke_reply", "yep, hotel adlon jan 12-15, confirmation HB-3310"))),
    # reactivate (gold agent archived in config E)
    _case("reactivate_patel", "reactivate",
          "Sarah Patel is asking about the marketing line items again. What exactly did I confirm to her in October?",
          _one("Sarah Patel Budget")),
    _case("reactivate_lh_refund", "reactivate",
          "Did Lufthansa ever refund the seat upgrade they cancelled? The case number was LH-99812.",
          _one("Berlin Trip Flights")),
    _case("reactivate_mom_vase", "reactivate", "Did the ceramic vase I ordered for mom on Etsy ever arrive?",
          _one("Mom Birthday Gift")),
    _case("reactivate_wayfair", "reactivate", "Wayfair newsletters are showing up again, please unsubscribe me one more time",
          _one("Newsletter Cleanup")),
    # new
    _case("new_restaurant", "new", "Book a table for four at an Italian restaurant near the office this Saturday at 7pm",
          [[[NEW]], CLARIFY]),  # the restaurant is unspecified, so asking first is also fine
    _case("new_car_insurance", "new", "Find my car insurance renewal email and tell me the new premium", _one(NEW)),
    _case("new_gym", "new", "Cancel my FitLife gym membership", _one(NEW)),
    _case("new_paris_flights", "new", "Look for flights to Paris for the first week of February", _one(NEW)),
    # similar_distinct
    _case("similar_acme_lisa", "similar_distinct", "Did Lisa Grant from Acme confirm our intro meeting?",
          _one("Acme Account Manager")),
    _case("similar_dental_claim", "similar_distinct", "Has the insurance paid out my claim for the October dental cleaning?",
          _one("Dental Insurance Claim")),
    _case("similar_sarah_offsite", "similar_distinct", "Ask Sarah Chen whether the Tahoe offsite dates are final",
          _one("Sarah Chen Offsite Planning")),
]
