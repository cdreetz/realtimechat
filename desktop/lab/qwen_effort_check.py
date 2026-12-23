"""Prime browser regression for Qwen effort, raw tool events and a disabled share."""
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from chat_check import validate_request
from points_check import BASE, event
from qwen_contract import V3, wire_effort
from trace_check import number


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    questions, requests, results, failures, stamps = [], [], [], [], []

    def receive(raw):
        msg = event(raw)
        kind = msg.get("type")
        if kind == "trace" and msg["kind"] == "request":
            requests.append(msg["data"])
        if kind == "tool_result":
            results.append((msg["tool"], msg["status"]))
        if kind in ("error", "view_window", "click", "show_click"):
            failures.append(kind)
        if kind == "timing" and msg["event"] in ("first_delta", "first_visible", "tool_result", "done"):
            stamps.append((msg["turn"], msg["event"], msg["ms"], msg.get("kind")))

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page()
        page.on("pageerror", lambda _: failures.append("browser"))
        with page.expect_websocket() as opened:
            page.goto(BASE + "/#" + token)
        ws = opened.value
        ws.on("framereceived", receive)
        page.wait_for_selector("#connection.ready", timeout=20000)
        setting = page.locator("#setting-qwen_low_reasoning")
        custom = "H200" in page.locator("#models").inner_text()
        expect(setting).to_be_checked(checked=not custom)
        if custom or V3:
            for key in ["temperature", "top_p", "top_k", "repeat_penalty"]:
                control = page.locator("#setting-" + key)
                if V3:
                    expect(control).to_be_enabled()
                else:
                    expect(control).to_be_disabled()

        for effort, question in [("low", "Take a screenshot now."),
                                 ("none", "What is two plus two? Say just the number.")]:
            before = len(requests)
            if V3 and effort == "none":
                for key, value in (("temperature", 0.25), ("top_p", 0.75), ("top_k", 8), ("repeat_penalty", 1.25)):
                    number(page, key, value)
            if setting.is_checked() != (effort == "low"):
                setting.evaluate("el => el.click()")
            expect(page.locator("#sync")).to_have_text("Applied")
            assert setting.is_checked() == (effort == "low")
            questions.append(question)
            page.locator("#question").fill(question)
            with ws.expect_event("framereceived", predicate=lambda raw:
                                 event(raw).get("type") in ("answer_done", "error"), timeout=95000):
                page.locator("#send").click()
            assert not failures, failures
            assert len(requests) > before
            for body in requests[before:]:
                validate_request(body, questions, requests[0]["tools"])
                assert body["reasoning_effort"] == wire_effort(effort)
                if V3:
                    actual = tuple(body[k] for k in ("temperature", "top_p", "top_k", "repetition_penalty"))
                    assert actual == ((0, 1, 0, 1) if effort == "low" else (0.25, 0.75, 8, 1.25)), actual
                elif custom:
                    assert body["temperature"] == 0
                    assert not {"top_p", "top_k", "repetition_penalty"}.intersection(body)
                assert body["max_completion_tokens"] == 512
            print(effort, "requests", len(requests)-before, "results", results, "timings", stamps)
            assert results == [("view_window", "sharing_not_enabled")]
        assert len(requests) == 3
        assert requests[1]["messages"][-1]["role"] == "tool"
        page.locator("#stop").click()
        browser.close()
        print("Qwen changed effort in one conversation. One native tool call, no browser capture.")


if __name__ == "__main__":
    run()
