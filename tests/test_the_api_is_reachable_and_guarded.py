"""The REST API: that nginx can reach it, and that it is guarded.

Two defects met here, and each hid the other.

**It was unreachable.** `entrypoint.sh` starts gunicorn on 5000 beside
Streamlit and nginx's `location /api/` proxies to `127.0.0.1:5000`, but
`deploy/deploy-apps-server.sh` published only 8501 -- and had done since
it was written on 2026-08-20. So every `/api/*` path on cognisom.com
answered 502 for the life of that script while the API was healthy
inside the container. The container's own health check polls 5000 from
within, where it always worked, so it reported green throughout.

**It was also one route away from being too reachable.** `POST
/api/auth/register` was the only unguarded mutating route, and a
registered user gets `UserRole.RESEARCHER`, which carries
`simulation:run` and `simulation:export` over a single module-level
engine shared by every caller. Publishing the port without noticing
that would have put anonymous account creation on the public internet.

This file had no predecessor: the API had no tests at all.
"""

from __future__ import annotations

import ast
import pathlib
import re

import pytest

from cognisom.api.rest_server import app, _AUTH_ENABLED
from cognisom.auth.models import ROLE_PERMISSIONS, UserRole

REPO = pathlib.Path(__file__).resolve().parents[1]
SERVER = REPO / "cognisom" / "api" / "rest_server.py"
DEPLOY = REPO / "deploy" / "deploy-apps-server.sh"

#: Routes that must stay open, and why each one has to be.
PUBLIC = {
    "/": "the endpoint index",
    "/api/health": "nginx and the container health check poll it unauthenticated",
    "/api/scenarios": "the scenario list is catalogue data, not patient data",
    "/api/auth/login": "you cannot authenticate to obtain authentication",
}

MUTATING = ("POST", "PUT", "DELETE", "PATCH")


def _routes():
    """(rule, methods, guards) for every Flask route, read from source.

    From source rather than from ``app.url_map`` because the decorator
    is what this file is about: ``url_map`` records the rule and would
    look identical whether or not a guard wraps the view.
    """
    out = []
    for node in ast.walk(ast.parse(SERVER.read_text())):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        rule, methods, guards = None, None, []
        for d in node.decorator_list:
            if isinstance(d, ast.Call):
                name = getattr(d.func, "attr", None) or getattr(d.func, "id", "") or ""
                if name == "route":
                    rule = ast.literal_eval(d.args[0])
                    for kw in d.keywords:
                        if kw.arg == "methods":
                            methods = ast.literal_eval(kw.value)
                elif name == "_require_permission":
                    guards.append(f"perm:{ast.literal_eval(d.args[0])}")
            else:
                if (getattr(d, "id", "") or getattr(d, "attr", "")) == "_require_auth":
                    guards.append("auth")
        if rule:
            out.append((rule, tuple(methods or ["GET"]), tuple(guards)))
    return out


# ── the invariant ───────────────────────────────────────────────────


def test_every_mutating_route_is_guarded():
    """A new POST/PUT/DELETE without a decorator fails here.

    `/api/auth/register` was the one that slipped: open, mutating, and
    writing to the auth store on the mounted volume.
    """
    unguarded = sorted(
        (rule, methods) for rule, methods, guards in _routes()
        if not guards and any(m in MUTATING for m in methods)
    )
    assert unguarded == [("/api/auth/login", ("POST",))], (
        f"unguarded mutating route(s): {unguarded}")


def test_only_the_named_routes_are_public():
    """Every unguarded route has to be one we decided to leave open."""
    open_rules = {rule for rule, _, guards in _routes() if not guards}
    assert open_rules == set(PUBLIC), (
        f"unexpected public: {open_rules - set(PUBLIC)}; "
        f"no longer public: {set(PUBLIC) - open_rules}")


def test_the_whole_api_is_not_accidentally_public():
    """Guards the shape of the result, not just the diff.

    If `_require_auth` were renamed, or the scan stopped recognising the
    decorator, every assertion above would still pass while reporting
    that nothing is guarded. So: most of this API is not public.
    """
    routes = _routes()
    guarded = [r for r in routes if r[2]]
    assert len(routes) >= 20, f"only {len(routes)} routes found -- did the scan break?"
    assert len(guarded) >= 0.7 * len(routes), (
        f"only {len(guarded)} of {len(routes)} routes are guarded")


# ── registration is an administrative act ───────────────────────────


def test_a_researcher_cannot_create_accounts():
    """The self-serve role must not be able to mint more accounts."""
    assert "admin:users" in ROLE_PERMISSIONS[UserRole.ADMIN]
    assert "admin:users" in ROLE_PERMISSIONS[UserRole.ORG_ADMIN]
    assert "admin:users" not in ROLE_PERMISSIONS[UserRole.RESEARCHER]
    assert "admin:users" not in ROLE_PERMISSIONS[UserRole.VIEWER]


def test_registration_is_gated_on_that_permission():
    rule_guards = {rule: guards for rule, _, guards in _routes()}
    assert rule_guards["/api/auth/register"] == ("perm:admin:users",)


# ── what an unauthenticated caller actually gets ────────────────────


@pytest.fixture()
def client():
    return app.test_client()


def test_health_answers_without_credentials(client):
    """nginx and Docker both poll this; it must not need a key."""
    assert client.get("/api/health").status_code == 200


@pytest.mark.parametrize("method,path", [
    ("post", "/api/auth/register"),
    ("post", "/api/simulation/start"),
    ("post", "/api/simulation/stop"),
    ("post", "/api/simulation/reset"),
    ("post", "/api/simulation/parameter"),
    ("get", "/api/simulation/export"),
    ("get", "/api/entities"),
    ("post", "/api/entities"),
    ("delete", "/api/entities/anything"),
])
def test_an_anonymous_caller_is_refused(client, method, path):
    """The behavioural half: the decorator scan says a guard is spelled,
    this says the guard fires. 401 (no credentials) or 403 (wrong
    permission) are both refusals; 2xx is the failure."""
    if not _AUTH_ENABLED:
        pytest.skip("auth backend unavailable in this environment")
    status = getattr(client, method)(path, json={}).status_code
    assert status in (401, 403), f"{method.upper()} {path} returned {status}"


def test_registration_refuses_a_plausible_payload(client):
    """A well-formed request, not an empty one: an endpoint can 400 on
    junk and still have created the account for a valid body."""
    if not _AUTH_ENABLED:
        pytest.skip("auth backend unavailable in this environment")
    r = client.post("/api/auth/register", json={
        "username": "guard_probe", "email": "guard_probe@example.org",
        "password": "N0t-A-Real-Pass!", "display_name": "probe"})
    assert r.status_code in (401, 403), r.status_code


# ── the deploy has to publish the port nginx proxies to ─────────────


def test_the_deploy_publishes_the_api_port():
    """The 502's actual cause: nginx proxies to 5000, deploy published 8501."""
    text = DEPLOY.read_text()
    assert re.search(r"-p\s+127\.0\.0\.1:5000:5000", text), (
        "deploy no longer publishes 5000 -- nginx's /api/ will 502")
    assert re.search(r"-p\s+8501:8501", text), "deploy no longer publishes 8501"


def test_the_api_is_bound_to_localhost_only():
    """5000 must not be world-reachable: nginx terminates TLS and proxies
    from the host, so the API needs no public listener of its own."""
    text = DEPLOY.read_text()
    assert not re.search(r"-p\s+5000:5000", text), (
        "5000 is published on all interfaces; bind it to 127.0.0.1")
    assert not re.search(r"-p\s+0\.0\.0\.0:5000", text)


def test_the_deploy_checks_the_api_from_the_host():
    """The in-container health check polled 5000 from within and passed
    for months while nginx got 502. Only a host-side check sees that."""
    text = DEPLOY.read_text()
    assert "127.0.0.1:5000/api/health" in text, (
        "the deploy does not verify /api/health from the host")
    probe = text.index("127.0.0.1:5000/api/health")
    assert "exit 1" in text[probe:probe + 600], (
        "the host-side API check does not fail the deploy")
