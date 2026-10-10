import asyncio, json, re, time
from playwright.async_api import async_playwright
BASE="http://localhost:3000"; ERR=[]
async def ask(pg,q):
    await pg.get_by_role("textbox").first.click(); await pg.keyboard.type(q); await pg.keyboard.press("Enter")
async def new_thread(pg):
    await pg.get_by_role("button", name=re.compile("New thread")).first.click(); await pg.wait_for_timeout(500)
async def hdr(pg,i=0):
    t=pg.locator('[data-slot="cora-reasoning-trail"]').nth(i)
    return (await t.get_by_role("button").first.inner_text()).replace("\n"," ") if await t.count() else ""
async def stored_ai(pg, needle):
    hist=await pg.evaluate("Object.entries(localStorage).filter(([k])=>k.includes(':langgraph:')).map(([k,v])=>JSON.parse(v))")
    for h in hist:
        if needle in json.dumps(h):
            return [m for m in h if m.get("type")=="ai"]
    return []
async def run(pg, q, action):
    """action: None | 'skip' | 'stop' ; returns observations"""
    await ask(pg,q); t0=time.time(); obs={"clicked":None,"partials":0}
    while time.time()-t0<200:
        st=pg.locator('[data-role="assistant"] [data-slot="streaming-text"]')
        if await st.count():
            obs["partials"]+=1
            if action=="skip" and obs["clicked"] is None:
                b=pg.get_by_role("button", name="Show the full answer")
                obs["skip_button_present"]=await b.count()>0
                if await b.count(): await b.first.click(); obs["clicked"]=round(time.time()-t0,1)
        if action=="stop" and obs["clicked"] is None and time.time()-t0>1.5:
            b=pg.get_by_role("button", name="Stop generating")
            if await b.count(): await b.first.click(); obs["clicked"]=round(time.time()-t0,1)
        h=await hdr(pg,-1) if await pg.locator('[data-slot="cora-reasoning-trail"]').count() else ""
        if h.startswith("How CORA answered") and not await st.count() and obs["partials"]>0: break
        if action=="stop" and obs["clicked"] and time.time()-t0>obs["clicked"]+3: break
        await pg.wait_for_timeout(50)
    await pg.wait_for_timeout(1500)
    md=pg.locator('[data-role="assistant"] .aui-md').last
    obs["rendered_len"]=len(await md.inner_text()) if await md.count() else 0
    obs["note"]=await pg.get_by_text("Stopped before an answer was produced.").count()
    obs["error_boxes"]=await pg.locator(".aui-message-error-root").count()
    obs["composer_send"]=await pg.get_by_role("button", name="Send message").count()>0
    obs["header"]=await hdr(pg,-1)
    ai=await stored_ai(pg,q); obs["stored_len"]=max((len(m["content"]) for m in ai), default=0)
    return obs
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(); pg=await b.new_page(viewport={"width":1280,"height":1100})
        pg.on("console", lambda m: m.type=="error" and ERR.append(m.text[:300])); pg.on("pageerror", lambda e: ERR.append(str(e)[:300]))
        await pg.goto(BASE, wait_until="networkidle")
        q1="Give me examples of Change Of Control clauses."
        o=await run(pg,q1,"skip"); print("D-1 skip during reveal:", o)
        await pg.screenshot(path="fix_d1.png", full_page=True)
        await pg.reload(wait_until="networkidle"); await pg.wait_for_timeout(800)
        await pg.get_by_text(q1).first.click(); await pg.wait_for_timeout(2500)
        md=pg.locator('[data-role="assistant"] .aui-md').last
        print("D-1 after reload: rendered_len", len(await md.inner_text()) if await md.count() else 0, "| header:", await hdr(pg,0))
        await new_thread(pg)
        o=await run(pg,"Tell me about IBM","stop"); print("D-2 stop mid-run:", o)
        await pg.screenshot(path="fix_d2.png", full_page=True)
        await pg.reload(wait_until="networkidle"); await pg.wait_for_timeout(800)
        await pg.get_by_text("Tell me about IBM").first.click(); await pg.wait_for_timeout(2000)
        print("D-2 after reload: assistant msgs", await pg.locator('[data-role="assistant"]').count(), "note", await pg.get_by_text("Stopped before").count())
        await new_thread(pg)
        await pg.get_by_role("combobox").first.click(); await pg.get_by_role("option", name=re.compile("Qwen3.8")).first.click(); await pg.wait_for_timeout(300)
        o=await run(pg,"What is the governing law of the IBM e-business Hosting Agreement?",None); print("D-3/regression untouched reveal (Qwen):", o)
        msg=pg.locator('[data-role="assistant"]').last
        head=(await msg.get_by_text("Critic verification").first.locator("..").inner_text()).replace("\n"," ")
        print("D-3 collapsed header:", head)
        await msg.get_by_text("Critic verification").first.click(); await pg.wait_for_timeout(500)
        print("D-3 expanded has sentence:", "verified by the default model" in await msg.inner_text())
        await pg.screenshot(path="fix_d3.png", full_page=True)
        print("console errors:", ERR or "none"); await b.close()
asyncio.run(main())
