"""Prime-only. Verify reloads with synthetic helper credentials and no device calls."""
from pathlib import Path
import secrets
from playwright.sync_api import expect, sync_playwright
from points_check import BASE


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    helper = secrets.token_hex(32)
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        print("Chromium", browser.version)
        context = browser.new_context()
        page = context.new_page()
        page.on("pageerror", lambda _: errors.append("browser"))
        page.goto(BASE + "/#" + token + ".49991." + helper)

        def check():
            page.wait_for_selector("#connection.ready", timeout=6000)
            expect(page.locator("#mic")).to_have_attribute("aria-pressed", "false")
            expect(page.locator("#share")).to_be_visible()
            expect(page.locator("#allowClicks")).not_to_be_checked()
            assert page.evaluate("typeof voiceLabClick === 'function'")
            assert page.url == BASE + "/"
            state = page.evaluate("JSON.stringify([history.state,sessionStorage,localStorage])")
            assert token not in state and helper not in state and not errors

        check()
        print("Private link connected with clean URL")
        picker = page.locator("#chatModel")
        picker.select_option(value="gpt-5.4-nano")
        expect(picker).to_have_value("gpt-5.4-nano")
        page.locator("#endpoint").fill("350")
        expect(page.locator("#sync")).to_have_text("Applied")
        for _ in range(3):
            page.reload()
            check()
            expect(picker).to_have_value("gpt-5.4-nano")
            expect(page.locator("#endpoint")).to_have_value("350")
        print("Three ordinary reloads reconnected, mic, sharing and clicks off")
        with page.expect_navigation():
            page.locator("#update").click()
        check()
        expect(picker).to_have_value("gpt-5.4-nano")
        expect(page.locator("#endpoint")).to_have_value("350")
        print("Lab button reconnected")
        other = context.new_page()
        other.goto(BASE + "/")
        expect(other.locator("#connection")).to_have_text("Open Voice Lab")
        assert other.evaluate("typeof voiceLabClick === 'undefined'")
        other.reload()
        expect(other.locator("#connection")).to_have_text("Open Voice Lab")
        print("Fresh tab and its reload remain unauthenticated")
        browser.close()


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        import traceback
        lines = [f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename.endswith("reload_check.py")]
        print("Reload check failed", type(error).__name__, "at", lines)
        raise SystemExit(1)
