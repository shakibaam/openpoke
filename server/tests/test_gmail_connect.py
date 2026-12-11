"""Gmail connect flow with the Composio SDK (compatibility fix, separate from the agent-overload work).

connected_accounts.initiate() uses a route Composio retired for Composio-managed OAuth in 2026;
connected_accounts.link() replaces it. These tests run the real SDK ConnectedAccounts code against a
fake HTTP client (no network), so they check the SDK's actual return shape, not a hand-written stub.
"""
import json
from types import SimpleNamespace

import pytest
from composio.core.models.connected_accounts import ConnectedAccounts

from server.config import get_settings
from server.models import GmailConnectPayload, GmailStatusPayload
from server.services.gmail import client as gmail_client

ACCOUNT_ID = "ca_test123"
REDIRECT = "https://connect.composio.dev/link/test"


class FakeHttp:
    """The low-level Composio HTTP client, recording calls."""

    def __init__(self, existing_accounts=()):
        self.calls = []
        http = self

        class ConnectedAccountsApi:
            def list(self, **kwargs):
                http.calls.append(("list", kwargs))
                return SimpleNamespace(items=list(existing_accounts))

            def retrieve(self, nanoid):
                http.calls.append(("retrieve", nanoid))
                return SimpleNamespace(id=nanoid, status="ACTIVE", user_id="web-test")

            def create(self, **kwargs):  # the retired legacy route
                pytest.fail("connected_accounts.create (legacy initiate route) must not be called")

            delete = update_status = list  # unused, but read by the SDK constructor

        class LinkApi:
            def create(self, **kwargs):
                http.calls.append(("link", kwargs))
                return SimpleNamespace(connected_account_id=ACCOUNT_ID, redirect_url=REDIRECT)

        class ToolsApi:
            def execute(self, tool_slug, user_id, arguments):
                http.calls.append(("execute", tool_slug))
                return {"successful": True, "data": {"emailAddress": "demo.test@example.com"}}

        self.connected_accounts = ConnectedAccountsApi()
        self.link = LinkApi()
        self.tools = ToolsApi()


@pytest.fixture
def composio(monkeypatch):
    def install(existing_accounts=()):
        http = FakeHttp(existing_accounts)
        sdk = SimpleNamespace(connected_accounts=ConnectedAccounts(client=http), client=http)
        monkeypatch.setattr(gmail_client, "_get_composio_client", lambda *a, **k: sdk)
        return http
    return install


def _body(response):
    return json.loads(response.body)


def test_connect_uses_link_and_returns_the_same_fields_as_before(composio):
    http = composio()
    response = gmail_client.initiate_connect(
        GmailConnectPayload(user_id="web-test", auth_config_id="ac_test"), get_settings()
    )
    assert response.status_code == 200
    assert _body(response) == {"ok": True, "redirect_url": REDIRECT,
                               "connection_request_id": ACCOUNT_ID, "user_id": "web-test"}
    link_call = next(kwargs for name, kwargs in http.calls if name == "link")
    assert (link_call["auth_config_id"], link_call["user_id"]) == ("ac_test", "web-test")


def test_status_check_accepts_the_id_returned_by_link(composio):
    http = composio()
    connect = _body(gmail_client.initiate_connect(
        GmailConnectPayload(user_id="web-test", auth_config_id="ac_test"), get_settings()))

    status = _body(gmail_client.fetch_status(GmailStatusPayload(
        connection_request_id=connect["connection_request_id"], user_id="web-test")))
    assert status["connected"] is True and status["status"] == "ACTIVE"
    assert status["email"] == "demo.test@example.com"
    assert ("retrieve", ACCOUNT_ID) in http.calls
    assert gmail_client.get_active_gmail_user_id() == "web-test"  # Gmail tools use this account


def test_connect_with_an_existing_active_account_reports_an_error_as_before(composio):
    composio(existing_accounts=[SimpleNamespace(id="ca_old")])
    response = gmail_client.initiate_connect(
        GmailConnectPayload(user_id="web-test", auth_config_id="ac_test"), get_settings())
    assert response.status_code == 500
    assert "Multiple connected accounts" in _body(response)["detail"]


def test_missing_auth_config_is_still_rejected_before_calling_composio(composio, monkeypatch):
    composio()
    monkeypatch.setattr(get_settings(), "composio_gmail_auth_config_id", None)
    response = gmail_client.initiate_connect(GmailConnectPayload(user_id="web-test"), get_settings())
    assert response.status_code == 400
