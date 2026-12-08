"""Output guardrails: mask personal data and remove links whose domain is not on the allow-list."""
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com"}                    # the domain itself and its subdomains (www., help., ...)

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")                 # sixteen digits, optional spaces or dashes
_PHONE = re.compile(r"(?<!\d)(?:\+91[ -]?)?\d{10}(?!\d)")             # ten-digit mobile number
_URL = re.compile(r"(?:https?://|www\.)[^\s)>\]\"']+", re.I)


def mask_pii(text):
    text = _EMAIL.sub("[EMAIL]", text)
    text = _CARD.sub("[CARD]", text)                 # cards first, so their digits are not read as phone numbers
    return _PHONE.sub("[PHONE]", text)


def _domain(url):
    u = url if re.match(r"https?://", url, re.I) else "http://" + url
    return (urlparse(u).hostname or "").lower()


def _allowed(host):
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def remove_links(text):
    def repl(m):
        url = m.group(0).rstrip(".,;:!?")
        tail = m.group(0)[len(url):]
        return (url if _allowed(_domain(url)) else "[link removed]") + tail
    return _URL.sub(repl, text)


def sanitize_output(text):
    return remove_links(mask_pii(text))
