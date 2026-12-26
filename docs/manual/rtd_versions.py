"""Manage and verify pypBasex versions via the official Read the Docs API v3."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

API_BASE = "https://app.readthedocs.org/api/v3"
ADDONS_URL = "https://pypbasex.readthedocs.io/_/addons/"
DOCS_BASE_URL = "https://pypbasex.readthedocs.io"
PROJECT_LANGUAGES = {
    "pypbasex": "en",
    "pypbasex-zh": "zh-cn",
    "pypbasex-ja": "ja",
}
DEFAULT_PROJECTS = tuple(PROJECT_LANGUAGES)
DEFAULT_TOKEN_ENV = "READTHEDOCS_TOKEN"
USER_AGENT = "pypBasex-rtd-versions/1.0"


@dataclass(frozen=True)
class HttpResponse:
    """Minimal HTTP response returned by the pluggable transport."""

    status: int
    body: bytes
    content_type: str = ""
    retry_after: float | None = None


Transport = Callable[
    [str, str, dict[str, str], bytes | None, float],
    HttpResponse,
]


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        delay = float(value.strip())
    except ValueError:
        return None
    return max(0.0, delay)


def default_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
) -> HttpResponse:
    """Execute an HTTP request using the Python standard library."""
    request = Request(url, data=body, headers=headers, method=method)
    with urlopen(request, timeout=timeout) as response:
        payload = b"" if method == "HEAD" else response.read()
        return HttpResponse(
            status=int(response.status),
            body=payload,
            content_type=str(response.headers.get("Content-Type", "")),
            retry_after=_parse_retry_after(response.headers.get("Retry-After")),
        )


class ReadTheDocsClient:
    """Thin client for the official Read the Docs API v3 and Addons flyout API."""

    def __init__(
        self,
        *,
        token: str | None = None,
        api_base: str = API_BASE,
        addons_url: str = ADDONS_URL,
        timeout: float = 30.0,
        transport: Transport = default_transport,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.token = token
        self.api_base = api_base.rstrip("/")
        self.addons_url = addons_url
        self.timeout = timeout
        self._transport = transport
        self._sleep = sleep

    def _headers(
        self,
        *,
        require_auth: bool = False,
        json_body: bool = False,
    ) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }
        if json_body:
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["Authorization"] = f"Token {self.token}"
        elif require_auth:
            raise ValueError(
                "A Read the Docs API token is required for write operations. "
                f"Set {DEFAULT_TOKEN_ENV} or pass --token-env."
            )
        return headers

    def _request_json(
        self,
        method: str,
        url: str,
        *,
        payload: dict[str, Any] | None = None,
        require_auth: bool = False,
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        response = self._transport(
            method,
            url,
            self._headers(
                require_auth=require_auth,
                json_body=payload is not None,
            ),
            body,
            self.timeout,
        )
        if response.status == 204 or not response.body.strip():
            return {}
        return json.loads(response.body.decode("utf-8"))

    def list_versions(self, project: str) -> list[dict[str, Any]]:
        """List all synced versions for a Read the Docs project."""
        versions: list[dict[str, Any]] = []
        next_url: str | None = (
            f"{self.api_base}/projects/{quote(project, safe='')}/versions/?limit=100"
        )
        while next_url is not None:
            page = self._request_json("GET", next_url)
            versions.extend(page.get("results", []))
            next_url = page.get("next")
        return versions

    def sync_versions(self, project: str) -> dict[str, Any]:
        """Trigger a remote repository version sync on Read the Docs."""
        url = f"{self.api_base}/projects/{quote(project, safe='')}/sync-versions/"
        return self._request_json("POST", url, require_auth=True)

    def update_version(
        self,
        project: str,
        version: str,
        *,
        active: bool,
        hidden: bool = False,
    ) -> None:
        """Update a version's active and hidden flags via API v3 PATCH."""
        url = (
            f"{self.api_base}/projects/{quote(project, safe='')}/"
            f"versions/{quote(version, safe='')}/"
        )
        self._request_json(
            "PATCH",
            url,
            payload={"active": active, "hidden": hidden},
            require_auth=True,
        )

    def trigger_build(self, project: str, version: str) -> dict[str, Any]:
        """Trigger a new Read the Docs build for an active version."""
        url = (
            f"{self.api_base}/projects/{quote(project, safe='')}/"
            f"versions/{quote(version, safe='')}/builds/"
        )
        return self._request_json("POST", url, require_auth=True)

    def get_flyout_addons(
        self,
        project: str,
        *,
        version: str = "stable",
    ) -> dict[str, Any]:
        """Fetch the live Read the Docs Addons flyout payload."""
        language = PROJECT_LANGUAGES.get(project)
        if language is not None:
            doc_url = f"{DOCS_BASE_URL}/{language}/{quote(version, safe='')}/"
            params = {"api-version": "1", "url": doc_url}
        else:
            params = {
                "api-version": "1",
                "project-slug": project,
                "version-slug": version,
            }
        return self._request_json("GET", f"{self.addons_url}?{urlencode(params)}")

    def probe_url(self, url: str, *, max_retries: int = 1) -> tuple[int, str]:
        """Check HTTP status and content type for a documentation or PDF URL."""
        for attempt in range(max_retries + 1):
            for method in ("HEAD", "GET"):
                headers = {"User-Agent": USER_AGENT}
                if method == "GET":
                    headers["Range"] = "bytes=0-0"
                try:
                    response = self._transport(method, url, headers, None, self.timeout)
                    status = response.status
                    content_type = response.content_type
                    retry_after = response.retry_after
                except HTTPError as exc:
                    status = int(exc.code)
                    content_type = str(exc.headers.get("Content-Type", ""))
                    retry_after = _parse_retry_after(exc.headers.get("Retry-After"))
                if method == "HEAD" and status == 405:
                    continue
                if status == 429 and attempt < max_retries:
                    delay = (
                        retry_after
                        if retry_after is not None
                        else float(2 ** (attempt + 1))
                    )
                    self._sleep(min(delay, 5.0))
                    break
                return status, content_type
        return 429, ""


def verify_flyout(
    client: ReadTheDocsClient,
    projects: Sequence[str],
    versions: Sequence[str],
    *,
    probe_version: str = "stable",
    check_downloads: bool = False,
) -> list[str]:
    """Verify that requested versions and PDFs appear in the Addons flyout.

    Return a list of human-readable failure messages (empty when all checks pass).
    """
    failures: list[str] = []
    for project in projects:
        addons = client.get_flyout_addons(project, version=probe_version)
        flyout_cfg = addons.get("addons", {}).get("flyout", {})
        if not flyout_cfg.get("enabled", False):
            failures.append(f"{project}: Addons flyout is disabled")
        active_by_slug = {
            entry["slug"]: entry
            for entry in addons.get("versions", {}).get("active", [])
        }
        for version in versions:
            entry = active_by_slug.get(version)
            if entry is None:
                failures.append(f"{project}/{version}: missing from flyout active list")
                continue
            if entry.get("hidden"):
                failures.append(f"{project}/{version}: marked hidden in flyout")
            if not entry.get("built"):
                failures.append(f"{project}/{version}: not yet marked built")
            pdf_url = entry.get("downloads", {}).get("pdf")
            if not pdf_url:
                failures.append(f"{project}/{version}: missing PDF download in flyout")
            if check_downloads:
                doc_url = entry.get("urls", {}).get("documentation")
                if not doc_url:
                    failures.append(f"{project}/{version}: missing documentation URL")
                else:
                    status, _ = client.probe_url(doc_url)
                    if status not in (200, 206):
                        failures.append(
                            f"{project}/{version}: HTML returned HTTP {status} "
                            f"({doc_url})"
                        )
                if pdf_url:
                    status, content_type = client.probe_url(pdf_url)
                    if status not in (200, 206):
                        failures.append(
                            f"{project}/{version}: PDF returned HTTP {status} "
                            f"({pdf_url})"
                        )
                    elif "pdf" not in content_type.lower():
                        failures.append(
                            f"{project}/{version}: unexpected PDF Content-Type "
                            f"{content_type!r} ({pdf_url})"
                        )
    return failures


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project",
        dest="projects",
        action="append",
        help="Read the Docs project slug (repeatable; defaults to all three editions).",
    )
    parser.add_argument(
        "--token-env",
        default=DEFAULT_TOKEN_ENV,
        help=f"Environment variable holding the RTD API v3 token "
        f"(default: {DEFAULT_TOKEN_ENV}).",
    )
    parser.add_argument(
        "--api-base",
        default=API_BASE,
        help=f"Read the Docs API v3 base URL (default: {API_BASE}).",
    )
    parser.add_argument(
        "--addons-url",
        default=ADDONS_URL,
        help=f"Read the Docs Addons endpoint URL (default: {ADDONS_URL}).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    status_parser = subparsers.add_parser(
        "status", help="List synced versions across the Read the Docs projects."
    )
    status_parser.add_argument(
        "--active-only",
        action="store_true",
        help="Show only active versions.",
    )

    subparsers.add_parser(
        "sync", help="Trigger remote Git version synchronization on Read the Docs."
    )

    publish_parser = subparsers.add_parser(
        "publish",
        help="Activate versions so HTML and PDF enter the bottom-right flyout.",
    )
    publish_parser.add_argument("versions", nargs="+", help="Version slugs to publish.")
    publish_parser.add_argument(
        "--hidden",
        action="store_true",
        help="Mark versions hidden instead of visible in the flyout.",
    )
    publish_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned API calls without mutating Read the Docs.",
    )

    deactivate_parser = subparsers.add_parser(
        "deactivate", help="Deactivate versions on Read the Docs."
    )
    deactivate_parser.add_argument(
        "versions", nargs="+", help="Version slugs to deactivate."
    )
    deactivate_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned API calls without mutating Read the Docs.",
    )

    build_parser_cmd = subparsers.add_parser(
        "build", help="Trigger rebuilds for active versions via API v3."
    )
    build_parser_cmd.add_argument(
        "versions", nargs="+", help="Active version slugs to rebuild."
    )
    build_parser_cmd.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned API calls without mutating Read the Docs.",
    )

    verify_parser = subparsers.add_parser(
        "verify",
        help="Verify that versions and PDFs appear in the live Addons flyout.",
    )
    verify_parser.add_argument(
        "versions", nargs="+", help="Version slugs required in the flyout."
    )
    verify_parser.add_argument(
        "--probe-version",
        default="stable",
        help="Version slug queried on the Addons endpoint (default: stable).",
    )
    verify_parser.add_argument(
        "--check-downloads",
        action="store_true",
        help="Also verify HTTP 200 responses for each version's HTML and PDF URL.",
    )

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    transport: Transport = default_transport,
) -> int:
    """Run the Read the Docs version management CLI."""
    args = build_parser().parse_args(argv)
    projects = tuple(args.projects) if args.projects else DEFAULT_PROJECTS
    token = os.environ.get(args.token_env) or None
    client = ReadTheDocsClient(
        token=token,
        api_base=args.api_base,
        addons_url=args.addons_url,
        transport=transport,
    )

    if args.command == "status":
        for project in projects:
            print(f"[{project}]")
            for entry in client.list_versions(project):
                if args.active_only and not entry.get("active"):
                    continue
                pdf = bool(entry.get("downloads", {}).get("pdf"))
                print(
                    f"  {entry['slug']:<24} type={entry.get('type', '?'):<7} "
                    f"active={str(entry.get('active')):<5} "
                    f"hidden={str(entry.get('hidden')):<5} "
                    f"built={str(entry.get('built')):<5} pdf={pdf}"
                )
        return 0

    if args.command == "sync":
        for project in projects:
            client.sync_versions(project)
            print(f"Synced versions for {project}")
        return 0

    if args.command == "publish":
        for project in projects:
            for version in args.versions:
                if args.dry_run:
                    print(
                        f"DRY-RUN PATCH {project}/{version} "
                        f"active=True hidden={args.hidden}"
                    )
                else:
                    client.update_version(
                        project, version, active=True, hidden=args.hidden
                    )
                    print(
                        f"Published {project}/{version} "
                        f"(active=True, hidden={args.hidden})"
                    )
        return 0

    if args.command == "deactivate":
        for project in projects:
            for version in args.versions:
                if args.dry_run:
                    print(f"DRY-RUN PATCH {project}/{version} active=False")
                else:
                    client.update_version(project, version, active=False, hidden=False)
                    print(f"Deactivated {project}/{version}")
        return 0

    if args.command == "build":
        for project in projects:
            for version in args.versions:
                if args.dry_run:
                    print(f"DRY-RUN POST {project}/{version}/builds/")
                else:
                    result = client.trigger_build(project, version)
                    build_id = result.get("build", {}).get("id", "queued")
                    print(f"Triggered build {project}/{version}: {build_id}")
        return 0

    if args.command == "verify":
        failures = verify_flyout(
            client,
            projects,
            args.versions,
            probe_version=args.probe_version,
            check_downloads=args.check_downloads,
        )
        if failures:
            for message in failures:
                print(f"FAIL: {message}", file=sys.stderr)
            return 1
        print(
            f"OK: verified {len(args.versions)} version(s) across "
            f"{len(projects)} project(s)."
        )
        return 0

    raise ValueError(f"Unsupported command: {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
