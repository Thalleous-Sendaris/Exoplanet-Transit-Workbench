"""Optional result cache in Supabase. The service key must stay on the server."""
from __future__ import annotations
import json
import os
import requests


def _config() -> tuple[str, str] | None:
    """Read the database settings; None means caching is off."""
    url = os.getenv("SUPABASE_URL", "").rstrip("/")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
    if not url or not key:
        print("[supabase_store] Missing SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY")
        return None
    return url, key


def get_cached_run(cache_key: str) -> dict | None:
    """Return a stored result for this request, if any."""
    cfg = _config()
    if not cfg:
        return None
    url, key = cfg
    try:
        resp = requests.get(
            f"{url}/rest/v1/vetting_runs",
            params={"cache_key": f"eq.{cache_key}", "select": "payload", "limit": 1},
            headers={"apikey": key, "Authorization": f"Bearer {key}"},
            timeout=8,
        )
        if not resp.ok:
            print(f"[supabase_store] GET failed {resp.status_code}: {resp.text[:300]}")
            return None
        rows = resp.json()
        if not rows:
            return None
        payload = dict(rows[0]["payload"])
        payload["cached"] = True
        return payload
    except Exception as exc:
        print(f"[supabase_store] GET exception: {exc}")
        return None


def save_cached_run(
    *,
    cache_key: str,
    target: str,
    period_min: float,
    period_max: float,
    include_tpf: bool,
    payload: dict,
) -> None:
    """Store a finished result for later identical requests."""
    cfg = _config()
    if not cfg:
        return
    url, key = cfg
    clean_payload = json.loads(json.dumps(payload, default=str))
    row = {
        "cache_key": cache_key,
        "target": target,
        "period_min": period_min,
        "period_max": period_max,
        "include_tpf": include_tpf,
        "sector_label": clean_payload.get("sector_label"),
        "vetting_score": clean_payload.get("vetting_score"),
        "vetting_disposition": clean_payload.get("vetting_disposition"),
        "payload": clean_payload,
    }
    try:
        resp = requests.post(
            f"{url}/rest/v1/vetting_runs?on_conflict=cache_key",
            json=row,
            headers={
                "apikey": key,
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Prefer": "resolution=merge-duplicates,return=minimal",
            },
            timeout=8,
        )
        if not resp.ok:
            print(f"[supabase_store] SAVE failed {resp.status_code}: {resp.text[:300]}")
        else:
            print(f"[supabase_store] SAVED {cache_key}")
    except Exception as exc:
        print(f"[supabase_store] SAVE exception: {exc}")


def list_recent_runs(limit: int = 20) -> list[dict]:
    """Return summaries of the latest stored runs."""
    cfg = _config()
    if not cfg:
        return []
    url, key = cfg
    try:
        resp = requests.get(
            f"{url}/rest/v1/vetting_runs",
            params={
                "select": "target,period_min,period_max,include_tpf,sector_label,vetting_score,vetting_disposition,created_at",
                "order": "created_at.desc",
                "limit": limit,
            },
            headers={"apikey": key, "Authorization": f"Bearer {key}"},
            timeout=8,
        )
        if not resp.ok:
            print(f"[supabase_store] LIST failed {resp.status_code}: {resp.text[:300]}")
            return []
        return resp.json()
    except Exception as exc:
        print(f"[supabase_store] LIST exception: {exc}")
        return []
