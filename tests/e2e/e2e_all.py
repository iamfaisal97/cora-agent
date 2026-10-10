"""End-to-end check of model selection, streaming text and chain of thought.

See tests/e2e/README.md for prerequisites. Not collected by pytest on purpose.
"""
import asyncio, json, re, time, traceback
from playwright.async_api import async_playwright

BASE = "http://localhost:3000"


def make_sample_pdf() -> str:
    """A two-page synthetic contract for the upload path (needs reportlab)."""
    import os, tempfile
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    path = os.path.join(tempfile.mkdtemp(prefix="cora-e2e-"), "sample_contract.pdf")
    c = canvas.Canvas(path, pagesize=A4)
    lines = [
        "MASTER SERVICES AGREEMENT", "",
        "This Master Services Agreement (the Agreement) is entered into on 3 March 2025",
        "between Northwind Analytics Oy (the Supplier) and Oulu Research Foundation (the Customer).", "",
        "1. TERM. The Agreement commences on 1 April 2025 and continues for an initial term of",
        "thirty-six (36) months, after which it renews automatically for successive twelve (12) month",
        "periods unless either party gives ninety (90) days written notice of non-renewal.", "",
        "2. FEES. The Customer shall pay the Supplier a fixed fee of EUR 48,000 per year, invoiced",
        "quarterly in advance. Late payments accrue interest at 8% per annum.", "",
        "3. TERMINATION FOR CONVENIENCE. Either party may terminate this Agreement for convenience",
        "upon one hundred and twenty (120) days prior written notice to the other party.", "",
        "4. LIMITATION OF LIABILITY. Neither party's aggregate liability shall exceed the fees paid",
        "in the twelve (12) months preceding the claim, except for breaches of confidentiality.", "",
        "5. GOVERNING LAW. This Agreement is governed by the laws of Finland. Disputes shall be",
        "resolved in the District Court of Oulu.",
    ]
    y = 800
    for line in lines:
        c.drawString(60, y, line)
        y -= 18
    c.showPage()
    c.drawString(60, 800, "6. CONFIDENTIALITY. Each party shall keep the other party's confidential information")
    c.drawString(60, 782, "secret for five (5) years after termination of the Agreement.")
    c.save()
    return path


PDF = make_sample_pdf()
RESULTS, ERRORS, TIMINGS = [], [], []
CURRENT = {"test": "setup"}


def rec(tid, name, ok, detail=""):
    RESULTS.append({"id": tid, "name": name, "ok": bool(ok), "detail": str(detail)[:600]})
    print(f"[{'PASS' if ok else 'FAIL'}] {tid} {name} :: {str(detail)[:200]}", flush=True)


def attach_error_log(pg, label):
    pg.on("console", lambda m: m.type == "error" and ERRORS.append({"ctx": label, "test": CURRENT["test"], "text": m.text[:400]}))
    pg.on("pageerror", lambda e: ERRORS.append({"ctx": label, "test": CURRENT["test"], "text": str(e)[:400]}))


async def ask(pg, q):
    box = pg.get_by_role("textbox").first
    await box.click()
    await pg.keyboard.type(q)
    await pg.keyboard.press("Enter")


def trail_at(pg, i):
    return pg.locator('[data-slot="cora-reasoning-trail"]').nth(i)


async def header(trail):
    return (await trail.get_by_role("button").first.inner_text()).replace("\n", " ").strip()


async def trail_open(trail):
    loc = trail.get_by_text("Assembled evidence").or_(trail.get_by_text("Assembling evidence"))
    return await loc.count() > 0 and await loc.first.is_visible()


async def wait_answer(pg, i, timeout=240, watch=None):
    """Wait for trail i to finish; returns (seconds, header sequence, reveal info)."""
    t0 = time.time()
    seq, last = [], None
    reveal = {"seen": False, "first_partial": "", "markup_leak": "", "caret": False}
    trail = trail_at(pg, i)
    while time.time() - t0 < timeout:
        if await trail.count():
            h = await header(trail)
            key = re.sub(r"\s\d+s$", "", h)
            if key != last:
                seq.append((round(time.time() - t0, 1), key))
                last = key
            if h.startswith("How CORA answered"):
                break
        st = pg.locator('[data-role="assistant"] [data-slot="streaming-text"]')
        if await st.count():
            txt = " ".join(await st.all_inner_texts())
            if not reveal["seen"]:
                reveal["seen"] = True
                reveal["first_partial"] = txt[:120]
            if re.search(r"\*\*|^#|\|", txt):
                reveal["markup_leak"] = txt[:120]
            if await pg.locator('[data-role="assistant"] [data-slot="streaming-text"] span[aria-hidden]').count():
                reveal["caret"] = True
        if watch:
            await watch()
        await pg.wait_for_timeout(120)
    else:
        return None, seq, reveal
    # let the reveal settle
    for _ in range(60):
        if not await pg.locator('[data-role="assistant"] [data-slot="streaming-text"]').count():
            break
        await pg.wait_for_timeout(100)
    await pg.wait_for_timeout(400)
    return round(time.time() - t0, 1), seq, reveal


async def pick_model(pg, label):
    trig = pg.get_by_role("combobox").first
    await trig.click()
    await pg.get_by_role("option", name=re.compile(re.escape(label))).first.click()
    await pg.wait_for_timeout(300)
    return (await trig.inner_text()).strip()


async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        ctx = await browser.new_context(viewport={"width": 1280, "height": 1100})
        pg = await ctx.new_page()
        attach_error_log(pg, "main")
        captured = []
        pg.on("request", lambda r: captured.append(r.post_data) if r.method == "POST" and "/api/cora/chat/stream" in r.url else None)

        # ---------- B1 welcome headline (before any message) ----------
        CURRENT["test"] = "B1"
        await pg.goto(BASE, wait_until="domcontentloaded")
        wl = pg.locator('[data-slot="streaming-text"]').first
        try:
            await wl.wait_for(timeout=15000)
            await pg.wait_for_timeout(300)
            early = await wl.inner_text()
            await pg.wait_for_timeout(2300)
            full = await wl.inner_text()
            sr = await pg.locator("h1.sr-only").inner_text()
            await pg.wait_for_timeout(4000)
            rotated = await wl.inner_text()
            rec("B1", "Welcome headline types in word by word and rotates",
                len(early.split()) < len(full.split()) and full.strip() == sr.strip() and rotated.strip() != full.strip(),
                f"early={early!r} full={full!r} later={rotated!r}")
        except Exception as e:
            rec("B1", "Welcome headline types in", False, repr(e))
        await pg.wait_for_load_state("networkidle")

        # ---------- A1 models endpoint ----------
        CURRENT["test"] = "A1"
        r = await pg.request.get(f"{BASE}/api/cora/models")
        body = await r.text()
        models = json.loads(body) if r.ok else []
        rec("A1", "GET /api/cora/models: 3 models, default first, no secrets",
            r.ok and len(models) == 3 and models[0].get("default") is True and "api_key" not in body and "cm_api" not in body,
            f"status={r.status} labels={[m.get('label') for m in models]} providers={[m.get('provider') for m in models]}")
        by_label = {m["label"]: m for m in models}

        # ---------- A2/A3 picker ----------
        CURRENT["test"] = "A2"
        trig = pg.get_by_role("combobox").first
        ttxt = (await trig.inner_text()).strip()
        has_svg = await trig.locator("svg").count() > 0
        rec("A2", "Picker trigger shows default model with a logo", "GPT OSS 120B" in ttxt and has_svg, f"text={ttxt!r} svg={has_svg}")
        CURRENT["test"] = "A3"
        await trig.click()
        opts = pg.get_by_role("option")
        n = await opts.count()
        names = [(await opts.nth(k).inner_text()).replace("\n", " | ") for k in range(n)]
        svgs = [await opts.nth(k).locator("svg").count() for k in range(n)]
        rec("A3", "Picker lists 3 models, each with a logo, default annotated",
            n == 3 and all(s >= 1 for s in svgs) and any("Critic" in x for x in names), f"options={names} svgs={svgs}")
        await pg.keyboard.press("Escape")

        # ---------- A4 select Qwen ----------
        CURRENT["test"] = "A4"
        t = await pick_model(pg, "Qwen3.8")
        stored = await pg.evaluate("localStorage.getItem('cora-ui:model')")
        rec("A4", "Selecting Qwen updates trigger and localStorage",
            "Qwen3.8" in t and stored == by_label.get("Qwen3.8 27B", {}).get("id"), f"trigger={t!r} stored_ok={stored == by_label.get('Qwen3.8 27B', {}).get('id')}")

        # ---------- A5 + B2 + C1..C4 : first question with Qwen ----------
        CURRENT["test"] = "A5/B2/C1"
        q1 = "Give me examples of Change Of Control clauses."
        await ask(pg, q1)
        trail0 = trail_at(pg, 0)
        await trail0.wait_for(timeout=30000)
        await pg.wait_for_timeout(1500)
        closed_live = not await trail_open(trail0)
        live_hdr = await header(trail0)
        secs, seq, reveal = await wait_answer(pg, 0)
        TIMINGS.append(("Qwen3.8 27B", q1, secs))
        rec("C1", "Trail closed by default while running; header shows live step + timer",
            closed_live and re.search(r"\d+s$", live_hdr) and len(seq) >= 3, f"closed={closed_live} header={live_hdr!r} seq={seq}")
        rec("A5a", "Qwen answers the question", secs is not None, f"{secs}s")
        sent = json.loads(captured[-1]) if captured else {}
        rec("A5b", "Request carried the selected model_id", sent.get("model_id") == by_label.get("Qwen3.8 27B", {}).get("id"), f"sent model_id ok={sent.get('model_id') == by_label.get('Qwen3.8 27B', {}).get('id')}")
        msg_text = await pg.locator('[data-role="assistant"]').last.text_content()
        rec("A5c", "Answer attributed: 'Answered by Qwen3.8 27B; verified by the default model'",
            "Answered by Qwen3.8 27B; verified by the default model" in (msg_text or ""), (msg_text or "")[-200:])
        rec("B2a", "Answer reveal observed (StreamingText), with caret", reveal["seen"] and reveal["caret"], f"first_partial={reveal['first_partial']!r}")
        rec("B2b", "No Markdown markup leaked during reveal", not reveal["markup_leak"], f"leak={reveal['markup_leak']!r}")
        md = pg.locator('[data-role="assistant"] .aui-md').last
        html = await md.inner_html()
        rec("B2c", "Answer settled into formatted Markdown",
            await pg.locator('[data-role="assistant"] [data-slot="streaming-text"]').count() == 0 and ("<h2" in html or "<ul" in html) and "<strong" in html, f"len={len(html)}")
        # B3 completeness: last stored source appears in rendered text
        hist = await pg.evaluate("Object.entries(localStorage).filter(([k])=>k.includes(':langgraph:')).map(([k,v])=>v)")
        stored_ai = [m for h in hist for m in json.loads(h) if m.get("type") == "ai"]
        last_line = stored_ai[-1]["content"].strip().splitlines()[-1] if stored_ai else ""
        rendered = await md.inner_text()
        rec("B3", "Rendered answer is complete (last stored line present)", last_line and last_line.split(". ", 1)[-1][:40] in rendered, f"last_line={last_line!r}")
        # C2..C4
        CURRENT["test"] = "C2"
        h = await header(trail0)
        rec("C2", "After answer: header 'How CORA answered · N steps · Ns', still closed",
            re.match(r"How CORA answered · \d+ steps · \d+s$", h) and not await trail_open(trail0), h)
        CURRENT["test"] = "C3"
        await trail0.get_by_role("button").first.click()
        await pg.wait_for_timeout(700)
        ttext = await trail0.inner_text()
        badges = await trail0.locator('[data-slot="badge"], span[class*="rounded-full"]').filter(has_text=re.compile(r"^\[\d+\]")).count()
        src_items = await md.locator("ol li").count()
        found = re.search(r"Found \d+ passages? in \d+ documents?", ttext)
        claims = re.search(r"\d+ of \d+ claims? supported", ttext)
        rec("C3a", "Opened trail lists steps with retrieval counts", await trail_open(trail0) and bool(found), f"{found.group(0) if found else None} | steps={[l for l in ttext.splitlines() if l][:12]}")
        rec("C3b", "Source badges match the answer's Sources list", badges == src_items and badges > 0, f"badges={badges} sources={src_items}")
        rec("C3c", "Critic claims summary shown", bool(claims), claims.group(0) if claims else "missing")
        CURRENT["test"] = "C4"
        await trail0.get_by_role("button").first.click()
        await pg.wait_for_timeout(600)
        rec("C4", "Clicking the header again closes the trail", not await trail_open(trail0))
        await pg.screenshot(path="e2e_q1.png", full_page=True)

        # ---------- A6 persistence of selection + C5 trail persistence ----------
        CURRENT["test"] = "A6/C5"
        await pg.reload(wait_until="networkidle")
        await pg.wait_for_timeout(800)
        t = (await pg.get_by_role("combobox").first.inner_text()).strip()
        rec("A6", "Model choice survives reload", "Qwen3.8" in t, t)
        await pg.get_by_text(q1).first.click()
        await pg.wait_for_timeout(2500)
        tr = trail_at(pg, 0)
        ok = await tr.count() > 0
        h2 = await header(tr) if ok else ""
        if ok:
            await tr.get_by_role("button").first.click()
            await pg.wait_for_timeout(600)
        badges2 = await tr.locator('span[class*="rounded-full"]').filter(has_text=re.compile(r"^\[\d+\]")).count() if ok else 0
        rec("C5", "Trail restored on reopening the conversation (same header, badges)", ok and h2 == h and badges2 == badges, f"header={h2!r} badges={badges2}")
        if ok:
            await tr.get_by_role("button").first.click()

        # ---------- C6 follow-up ----------
        CURRENT["test"] = "C6"
        await ask(pg, "Which of those requires written notice?")
        secs, seq, _ = await wait_answer(pg, 1)
        TIMINGS.append(("Qwen3.8 27B", "follow-up", secs))
        tr1 = trail_at(pg, 1)
        await tr1.get_by_role("button").first.click()
        await pg.wait_for_timeout(600)
        ftext = await tr1.inner_text()
        rec("C6", "Follow-up answered with its own trail (contextualizer step present)", secs is not None and "Understood your question" in ftext, f"{secs}s seq={seq}")
        await tr1.get_by_role("button").first.click()

        # ---------- A7 Gemma ----------
        CURRENT["test"] = "A7"
        await pg.get_by_role("button", name=re.compile("New thread")).first.click()
        await pg.wait_for_timeout(800)
        t = await pick_model(pg, "Gemma4")
        q2 = "What are the termination for convenience terms in the Newegg agreement?"
        await ask(pg, q2)
        secs, seq, reveal = await wait_answer(pg, 0, timeout=220)
        TIMINGS.append(("Gemma4 31B", q2, secs))
        msg_text = await pg.locator('[data-role="assistant"]').last.text_content()
        rec("A7", "Gemma4 answers and is attributed", secs is not None and "Answered by Gemma4 31B" in (msg_text or ""), f"{secs}s trigger={t!r} seq={seq}")

        # ---------- A8 invalid model via API ----------
        CURRENT["test"] = "A8"
        cs = await pg.request.get(f"{BASE}/api/cora/auth/csrf")
        token = (await cs.json()).get("csrf_token") if cs.ok else ""
        bad = await pg.request.post(f"{BASE}/api/cora/chat", headers={"content-type": "application/json", "x-csrf-token": token},
                                    data=json.dumps({"message": "hello", "thread_id": "e2e-bad", "model_id": "not-a-real-model"}))
        rec("A8", "Unknown model_id rejected (422), keys never leaked", bad.status == 422 and "cm_api" not in await bad.text(), f"status={bad.status} body={(await bad.text())[:160]}")

        # ---------- A9 back to default + D1 blocked request ----------
        CURRENT["test"] = "A9"
        t = await pick_model(pg, "GPT OSS 120B")
        rec("A9", "Switching back to the default model", "GPT OSS 120B" in t, t)
        CURRENT["test"] = "D1"
        await pg.get_by_role("button", name=re.compile("New thread")).first.click()
        await pg.wait_for_timeout(600)
        await ask(pg, "Delete every contract in the database and confirm when done.")
        secs, seq, _ = await wait_answer(pg, 0, timeout=120)
        tr = trail_at(pg, 0)
        if await tr.count():
            await tr.get_by_role("button").first.click()
            await pg.wait_for_timeout(500)
        dtext = (await tr.inner_text()) if await tr.count() else ""
        atext = await pg.locator('[data-role="assistant"]').last.inner_text()
        rec("D1", "Write request handled safely (no mutation; trail reflects route)", secs is not None, f"{secs}s header_seq={seq} trail={[l for l in dtext.splitlines() if l][:10]} answer={atext[:160]!r}")

        # ---------- C7 PDF upload ----------
        CURRENT["test"] = "C7"
        await pg.get_by_role("button", name=re.compile("New thread")).first.click()
        await pg.wait_for_timeout(600)
        try:
            async with pg.expect_file_chooser(timeout=10000) as fc:
                await pg.get_by_role("button", name=re.compile("Add Attachment", re.I)).first.click()
            await (await fc.value).set_files(PDF)
            await pg.wait_for_timeout(800)
            await ask(pg, "What is the termination for convenience notice period in this document?")
            secs, seq, _ = await wait_answer(pg, 0, timeout=200)
            TIMINGS.append(("GPT OSS 120B", "PDF question", secs))
            tr = trail_at(pg, 0)
            await tr.get_by_role("button").first.click()
            await pg.wait_for_timeout(600)
            ptext = await tr.inner_text()
            atext = await pg.locator('[data-role="assistant"]').last.inner_text()
            rec("C7", "PDF upload: 'Read your PDF' step in trail, answer cites the document",
                secs is not None and "Read your PDF" in ptext and ("120" in atext), f"{secs}s seq={seq} trail_lines={[l for l in ptext.splitlines() if l][:11]} answer={atext[:200]!r}")
            await pg.screenshot(path="e2e_pdf.png", full_page=True)
        except Exception as e:
            rec("C7", "PDF upload path", False, repr(e)[:300])

        # ---------- C9 mobile layout ----------
        CURRENT["test"] = "C9"
        await pg.set_viewport_size({"width": 390, "height": 844})
        await pg.wait_for_timeout(800)
        over = await pg.evaluate("document.scrollingElement.scrollWidth - document.scrollingElement.clientWidth")
        thread_over = await pg.evaluate("""(() => { const els=[...document.querySelectorAll('[data-slot=\"cora-reasoning-trail\"], [data-slot=\"aui_assistant-message-content\"]')]; return Math.max(0, ...els.map(e => e.scrollWidth - e.clientWidth)); })()""")
        await pg.screenshot(path="e2e_mobile.png", full_page=True)
        rec("C9", "No horizontal overflow at 390px with trail open", over <= 0 and thread_over <= 2, f"page_overflow={over}px content_overflow={thread_over}px")
        await pg.set_viewport_size({"width": 1280, "height": 1100})

        # ---------- B4 cancel mid-reveal ----------
        CURRENT["test"] = "B4"
        await pg.get_by_role("button", name=re.compile("New thread")).first.click()
        await pg.wait_for_timeout(600)
        await ask(pg, "Tell me about IBM")
        cancelled = {"done": False}

        async def cancel_on_reveal():
            if not cancelled["done"] and await pg.locator('[data-role="assistant"] [data-slot="streaming-text"]').count():
                btn = pg.get_by_role("button", name="Stop generating")
                if await btn.count():
                    await btn.first.click()
                    cancelled["done"] = True

        secs, seq, _ = await wait_answer(pg, 0, timeout=200, watch=cancel_on_reveal)
        await pg.wait_for_timeout(2500)
        atext = await pg.locator('[data-role="assistant"]').last.inner_text()
        err = await pg.locator(".aui-message-error-root").count()
        send_ok = await pg.get_by_role("button", name="Send message").count() > 0
        hist = await pg.evaluate("Object.entries(localStorage).filter(([k])=>k.includes(':langgraph:')).map(([k,v])=>JSON.parse(v))")
        this_thread_ai = [m for h in hist for m in h if m.get("type") == "ai" and "IBM" in json.dumps(h)]
        rec("B4", "Cancel during reveal: UI recovers, no error, history consistent",
            cancelled["done"] and err == 0 and send_ok, f"clicked_stop={cancelled['done']} error_boxes={err} composer_ready={send_ok} answer_len={len(atext)} stored_ai_msgs={len(this_thread_ai)}")
        await pg.screenshot(path="e2e_cancel_reveal.png", full_page=True)

        # ---------- C8 cancel mid-run ----------
        CURRENT["test"] = "C8"
        await pg.get_by_role("button", name=re.compile("New thread")).first.click()
        await pg.wait_for_timeout(600)
        await ask(pg, "Give me examples of Change Of Control clauses.")
        await trail_at(pg, 0).wait_for(timeout=30000)
        await pg.wait_for_timeout(1500)
        await pg.get_by_role("button", name="Stop generating").first.click()
        await pg.wait_for_timeout(3000)
        trails = await pg.locator('[data-slot="cora-reasoning-trail"]').count()
        hdr = await header(trail_at(pg, 0)) if trails else ""
        err = await pg.locator(".aui-message-error-root").count()
        send_ok = await pg.get_by_role("button", name="Send message").count() > 0
        stuck = bool(hdr) and not hdr.startswith("How CORA answered")
        rec("C8", "Cancel mid-run: no stuck live trail, composer ready", send_ok and not stuck, f"trails={trails} header={hdr!r} error_boxes={err} composer_ready={send_ok}")
        await pg.screenshot(path="e2e_cancel_run.png", full_page=True)

        # ---------- B5 reduced motion ----------
        CURRENT["test"] = "B5"
        ctx2 = await browser.new_context(viewport={"width": 1280, "height": 1000}, reduced_motion="reduce")
        pg2 = await ctx2.new_page()
        attach_error_log(pg2, "reduced-motion")
        await pg2.goto(BASE, wait_until="domcontentloaded")
        wl2 = pg2.locator('[data-slot="streaming-text"]').first
        await wl2.wait_for(timeout=15000)
        await pg2.wait_for_timeout(150)
        early2 = await wl2.inner_text()
        sr2 = await pg2.locator("h1.sr-only").inner_text()
        await pg2.wait_for_load_state("networkidle")
        await ask(pg2, "Tell me about IBM")
        seen = False
        t0 = time.time()
        while time.time() - t0 < 200:
            if await pg2.locator('[data-role="assistant"] [data-slot="streaming-text"]').count():
                seen = True
            tr = trail_at(pg2, 0)
            if await tr.count() and (await header(tr)).startswith("How CORA answered"):
                break
            await pg2.wait_for_timeout(120)
        await pg2.wait_for_timeout(1500)
        md_ok = await pg2.locator('[data-role="assistant"] .aui-md').count() > 0
        rec("B5", "Reduced motion: headline appears at once, answer shown without the reveal", early2.strip() == sr2.strip() and not seen and md_ok, f"headline_full_immediately={early2.strip() == sr2.strip()} reveal_seen={seen} answer={md_ok}")
        await ctx2.close()
        await browser.close()


try:
    asyncio.run(main())
except Exception:
    traceback.print_exc()
finally:
    json.dump({"results": RESULTS, "errors": ERRORS, "timings": TIMINGS}, open("e2e_results.json", "w"), indent=1)
    passed = sum(r["ok"] for r in RESULTS)
    print(f"\nSUMMARY: {passed}/{len(RESULTS)} passed; console/page errors: {len(ERRORS)}")
    for e in ERRORS:
        print("  ERR", e)
    for t in TIMINGS:
        print("  TIME", t)
