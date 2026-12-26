"""Unit tests for the Read the Docs API v3 version management helper."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any
from urllib.error import HTTPError

import pytest


def _load_rtd_versions():
    path = Path(__file__).resolve().parents[1] / "docs/manual/rtd_versions.py"
    spec = importlib.util.spec_from_file_location("rtd_versions", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rtd_versions = _load_rtd_versions()


def _json_response(payload: dict[str, Any], status: int = 200):
    return rtd_versions.HttpResponse(
        status=status,
        body=json.dumps(payload).encode("utf-8"),
        content_type="application/json",
    )


def test_list_versions_follows_pagination() -> None:
    calls: list[tuple[str, str]] = []

    def fake_transport(method, url, headers, body, timeout):
        calls.append((method, url))
        assert "User-Agent" in headers
        if "offset=2" not in url:
            return _json_response(
                {
                    "next": "https://app.readthedocs.org/api/v3/projects/pypbasex/versions/?offset=2",
                    "results": [{"slug": "latest", "active": True}],
                }
            )
        return _json_response(
            {
                "next": None,
                "results": [{"slug": "v3.0.0", "active": True}],
            }
        )

    client = rtd_versions.ReadTheDocsClient(transport=fake_transport)
    versions = client.list_versions("pypbasex")

    assert [v["slug"] for v in versions] == ["latest", "v3.0.0"]
    assert len(calls) == 2


def test_publish_requires_token_unless_dry_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("READTHEDOCS_TOKEN", raising=False)

    assert (
        rtd_versions.main(
            ["--project", "pypbasex", "publish", "--dry-run", "v3.0.0"],
            transport=lambda *args: pytest.fail("dry-run must not send HTTP requests"),
        )
        == 0
    )

    with pytest.raises(ValueError, match="API token is required"):
        rtd_versions.main(
            ["--project", "pypbasex", "publish", "v3.0.0"],
            transport=lambda *args: pytest.fail("missing token must fail before HTTP"),
        )


def test_publish_patches_all_projects_with_official_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("READTHEDOCS_TOKEN", "secret-token")
    recorded: list[tuple[str, str, dict[str, str], dict[str, Any]]] = []

    def fake_transport(method, url, headers, body, timeout):
        recorded.append((method, url, headers, json.loads(body.decode("utf-8"))))
        return rtd_versions.HttpResponse(status=204, body=b"")

    exit_code = rtd_versions.main(
        [
            "--project",
            "pypbasex",
            "--project",
            "pypbasex-zh",
            "publish",
            "v1.0.2",
            "v3.0.0",
        ],
        transport=fake_transport,
    )

    assert exit_code == 0
    assert [(m, u, p) for m, u, _, p in recorded] == [
        (
            "PATCH",
            "https://app.readthedocs.org/api/v3/projects/pypbasex/versions/v1.0.2/",
            {"active": True, "hidden": False},
        ),
        (
            "PATCH",
            "https://app.readthedocs.org/api/v3/projects/pypbasex/versions/v3.0.0/",
            {"active": True, "hidden": False},
        ),
        (
            "PATCH",
            "https://app.readthedocs.org/api/v3/projects/pypbasex-zh/versions/v1.0.2/",
            {"active": True, "hidden": False},
        ),
        (
            "PATCH",
            "https://app.readthedocs.org/api/v3/projects/pypbasex-zh/versions/v3.0.0/",
            {"active": True, "hidden": False},
        ),
    ]
    assert all(h["Authorization"] == "Token secret-token" for _, _, h, _ in recorded)


def test_verify_flyout_checks_versions_and_downloads() -> None:
    addons_payload = {
        "addons": {"flyout": {"enabled": True}},
        "versions": {
            "active": [
                {
                    "slug": "v3.0.0",
                    "built": True,
                    "hidden": False,
                    "downloads": {
                        "pdf": "https://pypbasex.readthedocs.io/_/downloads/en/v3.0.0/pdf/"
                    },
                    "urls": {
                        "documentation": "https://pypbasex.readthedocs.io/en/v3.0.0/"
                    },
                }
            ]
        },
    }

    def fake_transport(method, url, headers, body, timeout):
        if "/_/addons/" in url:
            assert "url=https%3A%2F%2Fpypbasex.readthedocs.io%2Fen%2Fstable%2F" in url
            return _json_response(addons_payload)
        if url.endswith("/pdf/"):
            if method == "HEAD":
                raise HTTPError(url, 405, "Method Not Allowed", {}, None)
            return rtd_versions.HttpResponse(
                status=200, body=b"%PDF-1.5", content_type="application/pdf"
            )
        return rtd_versions.HttpResponse(
            status=200, body=b"", content_type="text/html; charset=utf-8"
        )

    client = rtd_versions.ReadTheDocsClient(transport=fake_transport)
    assert (
        rtd_versions.verify_flyout(
            client,
            ["pypbasex"],
            ["v3.0.0"],
            check_downloads=True,
        )
        == []
    )
    failures = rtd_versions.verify_flyout(
        client,
        ["pypbasex"],
        ["v3.0.0", "v2.0.1"],
    )
    assert failures == ["pypbasex/v2.0.1: missing from flyout active list"]


def test_probe_url_retries_on_http_429() -> None:
    attempts = 0
    sleeps: list[float] = []

    def fake_transport(method, url, headers, body, timeout):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise HTTPError(url, 429, "Too Many Requests", {"Retry-After": "1"}, None)
        return rtd_versions.HttpResponse(
            status=200, body=b"", content_type="application/pdf"
        )

    client = rtd_versions.ReadTheDocsClient(
        transport=fake_transport,
        sleep=sleeps.append,
    )
    assert client.probe_url("https://example.invalid/pdf/") == (200, "application/pdf")
    assert sleeps == [1.0]
