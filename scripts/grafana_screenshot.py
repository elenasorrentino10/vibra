"""Screenshot of the live Grafana dashboard, for the README (run by CI).
    pip install playwright && playwright install chromium
    python scripts/grafana_screenshot.py docs/img/grafana.png
"""

import sys

from playwright.sync_api import sync_playwright

out = sys.argv[1] if len(sys.argv) > 1 else "grafana.png"
url = "http://localhost:3000/d/vibra/vibra?orgId=1&kiosk&from=now-10m&to=now&theme=light"
with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1600, "height": 1150})
    page.on("console", lambda m: m.type == "error" and print("console:", m.text))
    page.goto(url, wait_until="networkidle", timeout=90_000)
    page.get_by_text("Machine health", exact=False).first.wait_for(timeout=90_000)
    page.wait_for_timeout(8000)  # let the panels draw their data
    page.screenshot(path=out, full_page=True)
    browser.close()
print(f"saved {out}")
