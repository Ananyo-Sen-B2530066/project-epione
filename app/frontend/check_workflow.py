"""Browser acceptance check and documentation captures. Use synthetic inputs only."""
import os
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def main():
    destination = Path(__file__).resolve().parents[2] / "docs/screenshots"
    destination.mkdir(parents=True, exist_ok=True)
    url = os.getenv("FEDMED_DASHBOARD_URL", "http://127.0.0.1:8000/workspace")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url)
        expect(page.get_by_text("Model ready", exact=True)).to_be_visible()
        page.screenshot(path=destination / "dashboard.png")
        page.get_by_role("link", name="Patient Prediction", exact=True).click()
        age = page.get_by_role("spinbutton", name="Age band midpoint")
        age.fill("64")
        predict = page.get_by_role("button", name="Predict & explain")
        predict.click()
        assert not age.evaluate("(input) => input.checkValidity()")
        age.fill("75")
        page.get_by_role("spinbutton", name="Prior inpatient visits").fill("3")

        page.route("**/api/shap", lambda route: route.fulfill(status=503, body="Unavailable"))
        predict.click()
        expect(page.get_by_role("alert")).to_contain_text("retry")
        page.unroute("**/api/shap")
        predict.click()
        expect(page.get_by_text("Calibrated probability", exact=True)).to_be_visible()
        expect(page.get_by_text("Percentile:", exact=False).first).to_be_visible()
        page.screenshot(path=destination / "prediction.png")
        page.get_by_role("button", name="Generate explanation").click()
        expect(page.get_by_text("Local LLM ·", exact=False)).to_be_visible(timeout=60000)
        page.get_by_role("link", name="Model Explainability", exact=True).click()
        page.screenshot(path=destination / "explanations.png", full_page=True)
        page.get_by_role("link", name="Federated Learning", exact=True).click()
        page.get_by_label("Protocol").select_option("2")
        page.get_by_label("Round / epoch").select_option("3")
        panel = page.locator("section").filter(has=page.get_by_role("heading", name="Centralized vs federated training"))
        expect(panel).to_contain_text("Aggregated 5 updates")
        panel.screenshot(path=destination / "federated.png")
        page.get_by_role("link", name="Privacy & Security", exact=True).click()
        expect(page.get_by_role("heading", name="Where information travels")).to_be_visible()
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
