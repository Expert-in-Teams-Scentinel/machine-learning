import json
import time
import requests
from urllib.parse import urljoin

BASE_URL = "https://api.scentinel.site"
VER = "v2"
API_KEY = "rxsxaiYBRLsq8ijxXdJgYr5fvQZkJtRd"

# Set to None to fetch everything (no time filter)
SINCE = None
UNTIL = None

LIMIT = 100
ORDER = "asc"
OUTFILE = "all_readings.json"

HEADERS = {
    "X-API-Key": API_KEY,   # change if your API uses a different header name
    "Accept": "application/json",
}

def extract_items(payload):
    """
    Your API shape:
      {
        "data": [...],
        "total": ...,
        "limit": ...,
        "offset": ...,
        "has_more": ...
      }
    """
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        return payload["data"]
    if isinstance(payload, list):
        return payload
    raise ValueError(f"Unexpected response JSON shape: {type(payload)}")

def request_with_retries(session, url, *, headers, params, timeout=60, retries=5):
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            resp = session.get(url, headers=headers, params=params, timeout=timeout)

            if 500 <= resp.status_code <= 599:
                print(f"Server error {resp.status_code} attempt {attempt}/{retries}:\n{resp.text[:2000]}\n")
                time.sleep(min(2 ** attempt, 20))
                continue

            if not resp.ok:
                print(f"HTTP {resp.status_code}:\n{resp.text[:4000]}\n")
                resp.raise_for_status()

            return resp

        except requests.RequestException as e:
            last_exc = e
            print(f"Request failed attempt {attempt}/{retries}: {e}")
            time.sleep(min(2 ** attempt, 20))

    raise RuntimeError(f"Failed after {retries} attempts") from last_exc

def main():
    session = requests.Session()
    endpoint = f"/api/{VER}/readings"
    url = urljoin(BASE_URL.rstrip("/") + "/", endpoint.lstrip("/"))

    offset = 0
    all_items = []
    total = None

    while True:
        print(f"Fetching offset={offset}...")

        params = {
            "limit": LIMIT,
            "offset": offset,
            "order": ORDER,
        }
        if SINCE:
            params["since"] = SINCE
        if UNTIL:
            params["until"] = UNTIL

        resp = request_with_retries(session, url, headers=HEADERS, params=params)
        payload = resp.json()

        # capture total if present
        if isinstance(payload, dict) and total is None and "total" in payload:
            total = payload["total"]

        items = extract_items(payload)
        all_items.extend(items)

        # Prefer API-native pagination flag if present
        has_more = payload.get("has_more") if isinstance(payload, dict) else None
        if has_more is False:
            break

        # Fallback stop conditions
        if not items or len(items) < LIMIT:
            break

        offset += LIMIT

        if total is not None:
            print(f"Fetched {len(all_items)}/{total} so far...")
        else:
            print(f"Fetched {len(all_items)} so far...")

    with open(OUTFILE, "w", encoding="utf-8") as f:
        json.dump(all_items, f, ensure_ascii=False, indent=2)

    print(f"Done. Wrote {len(all_items)} readings to {OUTFILE}")

if __name__ == "__main__":
    main()
