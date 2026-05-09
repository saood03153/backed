import asyncio
import sys

sys.path.insert(0, ".")

from app.config import GROQ_API_KEY, GOOGLE_API_KEY, TAVILY_API_KEY, MONGODB_URL, DATABASE_NAME


async def test_all():
    results = {}

    # ── 2. MongoDB ────────────────────────────────────────────────────────────
    print("=== MONGODB CONNECTION ===")
    try:
        import re
        import dns.resolver
        from motor.motor_asyncio import AsyncIOMotorClient

        url = MONGODB_URL
        if url.startswith("mongodb+srv://"):
            match = re.match(r"mongodb\+srv://([^@]+)@([^/?]+)([^?]*)(\?.*)?", url)
            if match:
                creds, srv_host, path, query_str = match.groups()
                path = path or ""
                extra_opts = query_str.lstrip("?") if query_str else ""
                print(f"  Resolving SRV records for: {srv_host}")
                srv_answers = dns.resolver.resolve(f"_mongodb._tcp.{srv_host}", "SRV")
                hosts = [f"{str(r.target).rstrip('.')}:{r.port}" for r in srv_answers]
                print(f"  Found {len(hosts)} shard(s): {', '.join(hosts)}")
                txt_opts = ""
                try:
                    txt_answers = dns.resolver.resolve(srv_host, "TXT")
                    txt_opts = "".join(b.decode() for rdata in txt_answers for b in rdata.strings)
                except Exception:
                    pass
                parts = [p for p in [txt_opts, extra_opts, "tls=true"] if p and "tls=" not in p.replace(p, "") or not any("tls=" in x for x in [txt_opts, extra_opts])]
                # Build clean options
                opt_parts = []
                if txt_opts:
                    opt_parts.append(txt_opts)
                if extra_opts:
                    opt_parts.append(extra_opts)
                if not any("tls=" in x or "ssl=" in x for x in opt_parts):
                    opt_parts.append("tls=true")
                url = f"mongodb://{creds}@{','.join(hosts)}{path}?{'&'.join(opt_parts)}"

        client = AsyncIOMotorClient(
            url,
            serverSelectionTimeoutMS=15000,
            connectTimeoutMS=15000,
            socketTimeoutMS=15000,
        )
        await client.admin.command("ping")
        db = client[DATABASE_NAME]
        cols = await db.list_collection_names()
        print(f"[OK] MongoDB Atlas connected — ping successful")
        print(f"     Database   : {DATABASE_NAME}")
        print(f"     Collections: {cols if cols else '(empty - created on first insert)'}")
        client.close()
        results["mongo"] = "OK"
    except Exception as e:
        print(f"[FAIL] MongoDB: {e}")
        results["mongo"] = "FAIL"

    # ── 3. Groq LLM ──────────────────────────────────────────────────────────
    print()
    print("=== GROQ LLM CONNECTION ===")
    try:
        from langchain_groq import ChatGroq
        from langchain_core.messages import HumanMessage
        llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name="llama-3.3-70b-versatile", temperature=0)
        resp = await llm.ainvoke([HumanMessage(content="Reply with just: OK")])
        reply = resp.content.strip()[:80]
        print(f"[OK] Groq llama-3.3-70b-versatile responded: {reply}")
        results["groq"] = "OK"
    except Exception as e:
        print(f"[FAIL] Groq: {e}")
        results["groq"] = "FAIL"

    # ── 4. Google Gemini ──────────────────────────────────────────────────────
    print()
    print("=== GOOGLE GEMINI CONNECTION ===")
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        from langchain_core.messages import HumanMessage
        llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash-lite", google_api_key=GOOGLE_API_KEY, temperature=0)
        # Wrap in wait_for so tenacity retry sleep doesn't block indefinitely
        resp = await asyncio.wait_for(
            llm.ainvoke([HumanMessage(content="Reply with just: OK")]),
            timeout=30,
        )
        reply = resp.content.strip()[:80]
        print(f"[OK] Gemini gemini-2.0-flash-lite responded: {reply}")
        results["gemini"] = "OK"
    except asyncio.TimeoutError:
        print("[FAIL] Gemini: timed out after 30s (likely rate-limit retry loop)")
        results["gemini"] = "FAIL"
    except asyncio.CancelledError:
        print("[FAIL] Gemini: cancelled during retry (quota exhausted on free tier)")
        results["gemini"] = "FAIL"
    except Exception as e:
        err = str(e)
        if "RESOURCE_EXHAUSTED" in err or "quota" in err.lower():
            print(f"[WARN] Gemini: API key is VALID but free-tier quota exhausted: {err[:120]}")
            results["gemini"] = "QUOTA_EXHAUSTED"
        else:
            print(f"[FAIL] Gemini: {err[:200]}")
            results["gemini"] = "FAIL"

    # ── 5. Tavily ─────────────────────────────────────────────────────────────
    print()
    print("=== TAVILY SEARCH CONNECTION ===")
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=TAVILY_API_KEY)
        res = await asyncio.to_thread(client.search, "Python developer jobs Karachi", max_results=1)
        hits = res.get("results", [])
        print(f"[OK] Tavily returned {len(hits)} result(s)")
        if hits:
            print(f"     Sample: {hits[0].get('title', '')}")
        results["tavily"] = "OK"
    except Exception as e:
        print(f"[FAIL] Tavily: {e}")
        results["tavily"] = "FAIL"

    # ── Summary ───────────────────────────────────────────────────────────────
    print()
    print("=" * 40)
    print("SUMMARY")
    print("=" * 40)
    all_ok = True
    for svc, status in results.items():
        if status == "OK":
            icon = "[OK]   "
        elif status == "QUOTA_EXHAUSTED":
            icon = "[WARN] "
        else:
            icon = "[FAIL] "
            all_ok = False
        print(f"  {icon} {svc.upper()}: {status}")
    print()
    if all_ok:
        print("All connections successful. Run: uvicorn main:app --reload")
    else:
        print("Some connections failed. Check API keys / network and retry.")


asyncio.run(test_all())
