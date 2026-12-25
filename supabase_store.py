from __future__ import annotations
import os
import requests


def _config() -> tuple[str, str] | None:
    url = os.getenv("SUPABASE_URL", "").rstrip("/")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
    if not url or not key:
        return None
    return url, key


def get_cached_run(cache_key: str) -> dict | None:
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
            return None
        rows = resp.json()
        if not rows:
            return None
        payload = dict(rows[0]["payload"])
        payload["cached"] = True
        return payload
    except Exception:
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
    cfg = _config()
    if not cfg:
        return
    url, key = cfg
    row = {
        "cache_key": cache_key,
        "target": target,
        "period_min": period_min,
        "period_max": period_max,
        "include_tpf": include_tpf,
        "sector_label": payload.get("sector_label"),
        "vetting_score": payload.get("vetting_score"),
        "vetting_disposition": payload.get("vetting_disposition"),
        "payload": payload,
    }
    try:
        requests.post(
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
    except Exception:
        pass


def list_recent_runs(limit: int = 20) -> list[dict]:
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
        return resp.json() if resp.ok else []
    except Exception:
        return []
