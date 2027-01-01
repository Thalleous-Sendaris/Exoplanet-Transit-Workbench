"""Protection for the public server: rate limits, a run lock, input rules and headers.

All limits live in memory, so they apply per server process and reset on restart.
Run ONE worker process. Every limit can be changed with an environment variable.
"""
import os
import re
import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

# How many analyses one visitor may start within the time window.
RATE_LIMIT = int(os.getenv("RATE_LIMIT", "6"))
RATE_WINDOW_SECONDS = int(os.getenv("RATE_WINDOW_SECONDS", "600"))

# Keep this at 1: lightkurve redirects sys.stdout while downloading, which is not
# thread-safe. Two analyses at once can break downloads until the server restarts.
MAX_CONCURRENT = int(os.getenv("MAX_CONCURRENT", "1"))
run_slots = threading.BoundedSemaphore(MAX_CONCURRENT)

# Star and planet names: letters, digits, spaces and a few punctuation marks.
# Slashes are excluded so a "name" can never look like a file path or a web address.
TARGET_PATTERN = re.compile(r"^[A-Za-z0-9 .+\-*']{1,40}$")

_hits: dict[str, deque] = defaultdict(deque)
_hits_lock = threading.Lock()


def client_ip(request: Request) -> str:
    """Best guess at the visitor's address.

    Behind a hosting proxy the last X-Forwarded-For entry is the one the proxy added.
    Earlier entries are supplied by the visitor and can be faked.
    """
    # Render serves every site through Cloudflare, which puts the visitor in this header.
    # Render sets the RENDER variable itself. Elsewhere the header could be faked.
    if os.getenv("RENDER"):
        visitor = request.headers.get("cf-connecting-ip", "").strip()
        if visitor:
            return visitor
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def check_rate_limit(ip: str) -> None:
    """Raise error 429 when this visitor has started too many analyses recently."""
    now = time.monotonic()
    with _hits_lock:
        # Forget visitors with no recent activity so memory cannot grow forever.
        for key in [k for k, q in _hits.items() if not q or now - q[-1] > RATE_WINDOW_SECONDS]:
            del _hits[key]
        queue = _hits[ip]
        while queue and now - queue[0] > RATE_WINDOW_SECONDS:
            queue.popleft()
        if len(queue) >= RATE_LIMIT:
            wait = int(RATE_WINDOW_SECONDS - (now - queue[0])) + 1
            raise HTTPException(429, f"Too many requests. Please wait {wait} seconds.",
                                headers={"Retry-After": str(wait)})
        queue.append(now)


def check_target(name: str) -> str:
    """Return the trimmed name, or raise error 400 if it contains unexpected characters."""
    name = name.strip()
    if not TARGET_PATTERN.match(name):
        raise HTTPException(400, "Enter a star or planet name of up to 40 letters and numbers.")
    return name


SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",  # do not guess file types
    "X-Frame-Options": "DENY",            # other sites cannot embed this one
    "Referrer-Policy": "strict-origin-when-cross-origin",
}
