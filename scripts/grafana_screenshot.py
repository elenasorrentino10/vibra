"""Screenshot of the live Grafana dashboard, for the README (run by CI).
    pip install playwright && playwright install chromium
    python scripts/grafana_screenshot.py shots/
Writes grafana.png (kiosk view) and grafana-full.png (normal view), and prints
what the page contains, so a blank screenshot can be diagnosed from the CI log.
"""

import json
import sys
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
out.mkdir(parents=True, exist_ok=True)
base = "http://localhost:3000"

with urllib.request.urlopen(f"{base}/api/dashboards/uid/vibra") as r:
    dash = json.load(r)["dashboard"]
print("dashboard panels from API:", [p.get("title") for p in dash.get("panels", [])])

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1600, "height": 1300})
    page.on("console", lambda m: print("console", m.type, m.text[:200]) if m.type in ("error", "warning") else None)
    page.on("pageerror", lambda e: print("pageerror", str(e)[:300]))
    for name, query in (("grafana-full.png", ""), ("grafana.png", "&kiosk")):
        page.goto(f"{base}/d/vibra/vibra?orgId=1&from=now-10m&to=now&theme=light{query}", timeout=90_000)
        page.wait_for_timeout(15_000)
        for _ in range(3):  # scroll so lazily loaded panels render, then back to the top
            page.mouse.wheel(0, 1500)
            page.wait_for_timeout(1500)
        page.mouse.wheel(0, -10_000)
        page.wait_for_timeout(5000)
        n = page.locator(".react-grid-item").count()
        text = page.locator("body").inner_text()[:400].replace("\n", " | ")
        print(f"{name}: {n} grid items; text: {text}")
        page.screenshot(path=str(out / name), full_page=True)
    browser.close()
