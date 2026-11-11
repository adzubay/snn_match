"""Small shared helpers."""

import atexit
import logging
from urllib.parse import urlparse

from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import URL_MAPPINGS

log = logging.getLogger(__name__)


def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    # The EarthScope SDK's HTTP client logs every request at INFO.
    # ... and eqcorrscan logs several INFO lines per correlation call.
    for name in ("httpx", "httpcore", "eqcorrscan"):
        logging.getLogger(name).setLevel(logging.DEBUG if verbose else logging.WARNING)


# ---------------------------------------------------------------------------
# EarthScope account authentication
# ---------------------------------------------------------------------------
# Requests that carry an EarthScope bearer token count against the user's
# account quota rather than the IP address's (see docs.earthscope.org/user-limits).
# The token comes from the EarthScope SDK, which reads ~/.earthscope/<profile>/
# tokens.json (written by `es login`) and refreshes it from the refresh token
# when it is near expiry.

def is_earthscope(base_url: str) -> bool:
    """True for an https URL on an earthscope.org host (the only place the token is sent)."""
    url = urlparse(base_url)
    host = (url.hostname or "").lower()
    return url.scheme == "https" and (host == "earthscope.org" or host.endswith(".earthscope.org"))


class EarthScopeAuth:
    """Supplies a fresh ``Authorization: Bearer`` header from the EarthScope SDK."""

    def __init__(self):
        from earthscope_sdk import EarthScopeClient

        self._client = EarthScopeClient()
        atexit.register(self._client.close)
        self._flow = self._client.ctx.auth_flow
        self._flow.refresh_if_necessary()  # raises if there are no usable tokens

    def header(self) -> str:
        self._flow.refresh_if_necessary()  # no-op unless within 60 s of expiry
        return f"Bearer {self._flow.access_token}"

    def describe(self) -> str:
        """Who the token belongs to, for the log (never the token itself)."""
        try:
            p = self._client.user.get_profile()
            name = " ".join(x for x in (p.first_name, p.last_name) if x)
            who = f"{name} <{p.primary_email}>" if name else str(p.primary_email)
        except Exception as exc:  # the profile is only informational
            log.debug("Could not read the EarthScope profile: %s", exc)
            who = "your EarthScope account"
        return f"{who}; token valid until {self._flow.expires_at:%Y-%m-%d %H:%M} UTC"


class AuthClient(Client):
    """FDSN client that sends an EarthScope bearer token with every request."""

    def __init__(self, *args, auth: EarthScopeAuth, **kwargs):
        self._es_auth = auth
        super().__init__(*args, **kwargs)

    def _download(self, *args, **kwargs):
        self.request_headers["Authorization"] = self._es_auth.header()
        return super()._download(*args, **kwargs)


_AUTH = None  # one EarthScopeAuth per process


def _earthscope_auth(mode: str):
    """EarthScopeAuth, or None if mode is "auto" and no login is available."""
    global _AUTH
    if _AUTH is not None:
        return _AUTH
    try:
        _AUTH = EarthScopeAuth()
    except ImportError:
        reason = "earthscope-sdk is not installed (pip install earthscope-sdk earthscope-cli)"
    except Exception as exc:
        reason = f"no usable EarthScope login ({exc}); run `es login`"
    else:
        log.info("EarthScope: authenticated as %s", _AUTH.describe())
        return _AUTH
    if mode == "true":
        raise RuntimeError(f"earthscope_auth is true but {reason}")
    log.warning("EarthScope: %s. Requests are anonymous (limited by IP address).", reason)
    return None


# obspy < 1.5 (needed by eqcorrscan 0.5.2) still maps IRIS to the old http://service.iris.edu
# host, so the EarthScope token would never be sent; pin the current EarthScope URL instead.
_URL_OVERRIDES = {"IRIS": "https://service.earthscope.org",
                  "EARTHSCOPE": "https://service.earthscope.org"}


def base_url(client: str) -> str:
    """Base URL for a data-centre name (IRIS, SCEDC, ...) or a URL given as is."""
    key = client.upper()
    return _URL_OVERRIDES.get(key) or URL_MAPPINGS.get(key, client)


def get_client(cfg) -> Client:
    """Create an FDSN client from a data-centre name (e.g. IRIS) or a base URL.

    For EarthScope (``IRIS`` / ``EARTHSCOPE`` or an https://*.earthscope.org URL) the
    client sends your EarthScope bearer token, depending on ``earthscope_auth``:
    ``auto`` (default) uses it if you are logged in, ``true`` requires it, ``false``
    never sends it.
    """
    log.info("Connecting to FDSN client: %s", cfg.client)
    url = base_url(cfg.client)
    if cfg.earthscope_auth != "false" and is_earthscope(url):
        auth = _earthscope_auth(cfg.earthscope_auth)
        if auth is not None:
            return AuthClient(url, timeout=120, auth=auth)
    elif cfg.earthscope_auth == "true":
        log.warning("earthscope_auth is true but %s is not an EarthScope https URL; "
                    "no token is sent", cfg.client)
    return Client(url, timeout=120)
