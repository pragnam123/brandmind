"""Drive the running app in a real browser: load a fact, draft with the live model, approve."""

from __future__ import annotations

import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(os.getenv("OUTPUT_DIR", "live-output"))
GOAL = "Announce our jaggery cardamom cold brew to office workers"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.on("dialog", lambda dialog: dialog.accept())
        page.goto(os.getenv("APP_URL", "http://localhost:8000"))
        page.get_by_role("button", name="Create Workspace").click()
        page.wait_for_function("document.getElementById('apiKey').value.startsWith('bm_')")
        page.get_by_role("button", name="Ingest").click()
        page.wait_for_function(
            "document.getElementById('ingestStatus').textContent.length > 0", timeout=180_000
        )
        page.locator("#goalInput").fill(GOAL)
        with page.expect_response(
            lambda r: r.url.endswith("/runs") and r.request.method == "POST", timeout=600_000
        ) as info:
            page.get_by_role("button", name="Start Run").click()
        run = info.value.json()
        print(info.value.status, json.dumps(run, indent=2, ensure_ascii=False))
        page.wait_for_timeout(3000)
        # The workspace key belongs to a throwaway database, but keep it out of pictures anyway.
        page.evaluate("document.getElementById('apiKey').type = 'password'")
        page.screenshot(path=OUT / "01_draft.png", full_page=True)
        assert info.value.ok, "the run did not produce a draft"

        with page.expect_response(lambda r: "/approvals/" in r.url, timeout=60_000) as decided:
            page.get_by_role("button", name="Approve Draft").click()
        print(decided.value.status, json.dumps(decided.value.json(), indent=2, ensure_ascii=False))
        page.wait_for_timeout(2000)
        page.screenshot(path=OUT / "02_approved.png", full_page=True)
        assert decided.value.ok
        browser.close()


if __name__ == "__main__":
    main()
