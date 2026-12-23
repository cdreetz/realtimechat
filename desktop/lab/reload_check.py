"""Prime-only. Verify reloads with synthetic helper credentials and no device calls."""
from pathlib import Path
import secrets
from playwright.sync_api import expect, sync_playwright
from points_check import BASE
from qwen_contract import V3


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    helper = secrets.token_hex(32)
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        print("Chromium", browser.version)
        context = browser.new_context()
        page = context.new_page()
        if V3:
            page.add_init_script("""
                const key = "realtime.voice.lab.v1.B";
                if (location.protocol === "http:" && !localStorage.getItem(key)) {
                    localStorage.setItem(key, JSON.stringify({
                        temperature:.7, top_p:.9, top_k:20, repeat_penalty:1.2,
                        interruptionVersion:2, history_turns:4
                    }));
                }
            """)
        page.add_init_script("""
            window.WebSocket = class extends WebSocket {
              constructor(...args) { super(...args); window.disconnectLab = () => this.close(); }
            };
        """)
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
        if V3:
            expect(page.locator("#models")).to_contain_text("H200 v3")
            page.locator("#slotB").click()
            for key, value in (("temperature", "0"), ("top_p","1"), ("top_k","0"),
                               ("repeat_penalty","1"), ("history_turns","4")):
                expect(page.locator("#setting-" + key)).to_have_value(value)
            page.locator("#setting-top_k").evaluate(
                'el => {el.value = 8; el.dispatchEvent(new Event("input"));}')
            expect(page.locator("#sync")).to_have_text("Applied")
            page.locator("#save").click()
            saved = page.evaluate('JSON.parse(localStorage.getItem("realtime.voice.lab.v1.B"))')
            assert saved["nativeSampling"] is True and saved["top_k"] == 8
            page.locator("#slotA").click()
            expect(page.locator("#setting-top_k")).to_have_value("0")
            print("Inactive v2 sampling migrated. V3 saved settings and other tuning retained.")
        expect(page.locator("#endpoint")).to_have_value("350")
        expect(page.locator("#barge")).to_be_checked()
        effort = page.locator("#setting-qwen_low_reasoning")
        expect(effort).to_be_enabled()
        custom = "H200" in page.locator("#models").inner_text()
        expect(effort).to_be_checked(checked=not custom)
        expect(page.locator("#setting-max_completion_tokens")).to_have_value("512")
        effort.evaluate("input => input.click()")
        expect(page.locator("#sync")).to_have_text("Applied")
        expect(effort).to_be_checked(checked=custom)
        picker = page.locator("#chatModel")
        for model in ["gpt-5.4-nano", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6-luna"]:
            picker.select_option(value=model, timeout=4000)
            expect(picker).to_have_value(model)
            expect(page.locator("#models")).to_contain_text(model)
            expect(effort).to_be_disabled()
        print("Selected Nano, Terra, Sol and Luna in one tab")
        page.locator("#endpoint").fill("460")
        page.locator("#barge").uncheck()
        expect(page.locator("#sync")).to_have_text("Applied")
        page.evaluate("disconnectLab()")
        expect(page.locator("#connection")).to_have_text("Disconnected")
        page.locator("#reconnect").click()
        check()
        expect(picker).to_have_value("gpt-6-luna")
        expect(effort).to_be_checked(checked=custom)
        expect(effort).to_be_disabled()
        expect(page.locator("#endpoint")).to_have_value("460")
        expect(page.locator("#barge")).not_to_be_checked()
        print("Same tab reconnected with Luna and settings intact")
        for _ in range(3):
            page.reload()
            check()
            expect(picker).to_have_value("gpt-6-luna")
            expect(effort).to_be_checked(checked=custom)
            expect(page.locator("#endpoint")).to_have_value("460")
            expect(page.locator("#barge")).not_to_be_checked()
        print("Three ordinary reloads reconnected, mic, sharing and clicks off")
        with page.expect_navigation():
            page.locator("#update").click()
        check()
        expect(picker).to_have_value("gpt-6-luna")
        expect(effort).to_be_checked(checked=custom)
        expect(page.locator("#endpoint")).to_have_value("460")
        expect(page.locator("#barge")).not_to_be_checked()
        print("Lab button reconnected")
        other = context.new_page()
        other.goto(BASE + "/")
        expect(other.locator("#connection")).to_have_text("Open Voice Lab")
        assert other.evaluate("typeof voiceLabClick === 'undefined'")
        other.reload()
        expect(other.locator("#connection")).to_have_text("Open Voice Lab")
        print("Fresh tab and its reload remain unauthenticated")
        # A lost worker cannot restore a private launch. A new launcher link
        # must still connect, even with SharedWorker disabled in the browser.
        page.add_init_script("window.SharedWorker = undefined")
        page.reload()
        expect(page.locator("#connection")).to_have_text("Open Voice Lab")
        assert page.evaluate("typeof voiceLabClick === 'undefined'")
        page.goto("about:blank")
        page.goto(BASE + "/#" + token + ".49991." + helper)
        check()
        print("Private launch restored the tab after worker loss")
        browser.close()


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        import traceback
        lines = [f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename.endswith("reload_check.py")]
        print("Reload check failed", type(error).__name__, "at", lines)
        raise SystemExit(1)
