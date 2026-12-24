"""Helpers for scoping Gemini web URLs to a signed-in Google account slot."""

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_ACCOUNT_PATH_RE = re.compile(r"^/u/\d+(?=/|$)")


def _account_prefix(authuser: int) -> str:
    return f"/u/{authuser}" if authuser > 0 else ""


def _scoped_path(path: str, authuser: int) -> str:
    normalized = path if path.startswith("/") else f"/{path}"
    if match := _ACCOUNT_PATH_RE.match(normalized):
        normalized = normalized[match.end() :]
    return f"{_account_prefix(authuser)}{normalized}"


def with_authuser(url: str, authuser: int) -> str:
    """Prefix a Gemini web URL path with ``/u/N`` for a non-default account."""
    if authuser <= 0:
        return url
    parsed = urlsplit(url)
    return urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            _scoped_path(parsed.path, authuser),
            parsed.query,
            parsed.fragment,
        )
    )


def with_authuser_path(path: str, authuser: int) -> str:
    """Scope a Gemini web path (for example ``source-path``) to account ``N``."""
    return path if authuser <= 0 else _scoped_path(path, authuser)


def with_authuser_query(url: str, authuser: int) -> str:
    """Set ``authuser=N`` on a Google upload URL, replacing any existing value."""
    if authuser <= 0:
        return url
    parsed = urlsplit(url)
    query = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if key != "authuser"
    ]
    query.append(("authuser", str(authuser)))
    return urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, urlencode(query), parsed.fragment)
    )
