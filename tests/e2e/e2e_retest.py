"""Targeted re-checks for the four doubtful results from e2e_all.py."""
import asyncio, json, re, time, uuid
from playwright.async_api import async_playwright

BASE = "http://localhost:3000"
ERRORS = []


async def ask(pg, q):
    await pg.get_by_role("textbox").first.click()
    await pg.keyboard.type(q)
    await pg.keyboard.press("Enter")


async def pick(pg, label):
    await pg.get_by_role("combobox").first.click()
    await pg.get_by_role("option", name=re.compile(re.escape(label))).first.click()
    await pg.wait_for_timeout(300)


async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(viewport={"width": 1280, "height": 1100})
        pg.on("console", lambda m: m.type == "error" and ERRORS.append(m.text[:300]))
        pg.on("pageerror", lambda e: ERRORS.append(str(e)[:300]))
        await pg.goto(BASE, wait_until="networkidle")

        # A8: unknown model with a VALID thread id
        cs = await pg.request.get(f"{BASE}/api/cora/auth/csrf")
        token = (await cs.json())["csrf_token"]
        bad = await pg.request.post(f"{BASE}/api/cora/chat", headers={"content-type": "application/json", "x-csrf-token": token},
                                    data=json.dumps({"message": "hello", "thread_id": str(uuid.uuid4()), "model_id": "not-a-real-model"}))
        print("A8 status:", bad.status, "body:", (await bad.text())[:200])

        # B2a + B4: sample the reveal FIRST, then cancel mid-reveal on a second question
        async def run(q, cancel):
            await ask(pg, q)
            t0 = time.time(); first = ""; caret = False; clicked = False; partials = 0
            while time.time() - t0 < 200:
                st = pg.locator('[data-role="assistant"] [data-slot="streaming-text"]')
                if await st.count():
                    partials += 1
                    txt = " ".join(await st.all_inner_texts())
                    first = first or txt[:100]
                    caret = caret or await pg.locator('[data-role="assistant"] [data-slot="streaming-text"] span[aria-hidden]').count() > 0
                    if cancel and not clicked:
                        btn = pg.get_by_role("button", name="Stop generating")
                        if await btn.count():
                            await btn.first.click(); clicked = True
                elif partials and not await st.count():
                    break
                await pg.wait_for_timeout(60)
            await pg.wait_for_timeout(2500)
            md = pg.locator('[data-role="assistant"] .aui-md').last
            text = await md.inner_text() if await md.count() else ""
            err = await pg.locator(".aui-message-error-root").count()
            send_ok = await pg.get_by_role("button", name="Send message").count() > 0
            hist = await pg.evaluate("Object.entries(localStorage).filter(([k])=>k.includes(':langgraph:')).map(([k,v])=>JSON.parse(v))")
            ai = [m for h in hist for m in h if m.get("type") == "ai"]
            stored_len = max((len(m["content"]) for m in ai), default=0)
            return dict(partials=partials, first=first, caret=caret, clicked=clicked, rendered_len=len(text), stored_max_len=stored_len, error_boxes=err, composer_ready=send_ok, rendered_tail=text[-120:])

        print("B2a:", await run("Tell me about IBM", cancel=False))
        await pg.get_by_role("button", name=re.compile("New thread")).first.click(); await pg.wait_for_timeout(500)
        print("B4:", await run("Give me examples of Change Of Control clauses.", cancel=True))
        await pg.screenshot(path="retest_cancel.png", full_page=True)

        # A5c: attribution line, collapsed vs expanded Critic panel, with Qwen
        await pg.get_by_role("button", name=re.compile("New thread")).first.click(); await pg.wait_for_timeout(500)
        await pick(pg, "Qwen3.8")
        await ask(pg, "What is the governing law of the IBM e-business Hosting Agreement?")
        t0 = time.time()
        while time.time() - t0 < 200:
            tr = pg.locator('[data-slot="cora-reasoning-trail"]').first
            if await tr.count() and (await tr.get_by_role("button").first.inner_text()).startswith("How CORA"):
                break
            await pg.wait_for_timeout(150)
        await pg.wait_for_timeout(3000)
        msg = pg.locator('[data-role="assistant"]').last
        collapsed = await msg.text_content()
        panel_btn = msg.get_by_text("Critic verification").first
        await panel_btn.click(); await pg.wait_for_timeout(600)
        expanded = await msg.inner_text()
        line = re.search(r"Answered by [^.]+\.", expanded)
        print("A5c collapsed has line:", "Answered by" in (collapsed or ""), "| expanded has line:", bool(line), "|", line.group(0) if line else None)
        await pg.screenshot(path="retest_attribution.png", full_page=True)
        print("console errors:", ERRORS or "none")
        await b.close()

asyncio.run(main())
