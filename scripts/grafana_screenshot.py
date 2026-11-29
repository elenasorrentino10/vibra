"""Screenshot of the live Grafana dashboard, for the README (run by CI).
    pip install playwright && playwright install chromium
    python scripts/grafana_screenshot.py docs/img/grafana.png
"""

import sys

from playwright.sync_api import sync_playwright

out = sys.argv[1] if len(sys.argv) > 1 else "grafana.png"
with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1600, "height": 1150}, device_scale_factor=1)
    page.goto("http://localhost:3000/d/vibra?orgId=1&kiosk&from=now-10m&to=now&theme=light")
    page.wait_for_timeout(10000)
    page.screenshot(path=out, full_page=True)
    browser.close()
print(f"saved {out}")
