"""Browser-facing replay URL. Configure a trusted gateway, never a request header.

Local default preserves prior behavior. Hosted gateway must proxy /replay/ to
an approved-asset-only replay service, protecting every request incl. media.
"""
import os
import re
from urllib.parse import quote, urlsplit

ENV = "COURTVISION_REPLAY_BASE_URL"
DEFAULT = "http://127.0.0.1:8766/"


def replay_base_url():
    value = os.environ.get(ENV)
    if value is None:
        return DEFAULT
    # Explicit configuration must be a clean origin and the fixed proxy prefix.
    if not value or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError(f"Invalid {ENV}")
    if any(c in value for c in "\\?#%"):
        raise ValueError(f"Invalid {ENV}")
    p = urlsplit(value)
    if not p.hostname or p.username is not None or p.password is not None:
        raise ValueError(f"Invalid {ENV}: credentials or hostname")
    if p.scheme != "https" and not (p.scheme == "http" and p.hostname in ("127.0.0.1", "localhost", "::1")):
        raise ValueError(f"Invalid {ENV}: HTTPS required except loopback testing")
    if p.path not in ("/replay", "/replay/") or p.query or p.fragment:
        raise ValueError(f"Invalid {ENV}: expected /replay/ prefix")
    if p.port is not None and not 1 <= p.port <= 65535:
        raise ValueError(f"Invalid {ENV}: port")
    return f"{p.scheme}://{p.netloc}/replay/"


def browser_replay_url(relative):
    # Use only registry paths. Never join an arbitrary URL or traverse directories.
    if not isinstance(relative, str) or not relative or any(ord(c) < 32 or ord(c) == 127 for c in relative):
        raise ValueError("Invalid replay path")
    if any(c in relative for c in "\\:%?#") or any(x in ("", ".", "..") for x in relative.split("/")):
        raise ValueError("Invalid replay path")
    if not relative.lower().endswith(".html"):
        raise ValueError("Expected replay HTML path")
    return replay_base_url() + quote(relative, safe="/")
