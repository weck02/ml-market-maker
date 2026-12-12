import asyncio
import heapq
import json
import os
import re
import time
import urllib.request

import pandas as pd
import websockets

from config import CFG


class Book:
    def __init__(self):
        self.bids, self.asks = {}, {}

    def apply(self, bids, asks, snapshot=False):
        if snapshot:
            self.bids.clear()
            self.asks.clear()
        for side, upd in ((self.bids, bids), (self.asks, asks)):
            for px, sz in upd:
                if float(sz) == 0:
                    side.pop(float(px), None)
                else:
                    side[float(px)] = float(sz)

    def top(self, n):
        b = heapq.nlargest(n, self.bids.items())
        a = heapq.nsmallest(n, self.asks.items())
        return (b, a) if len(b) == n and len(a) == n else None


books = {(v, s): Book() for v in ("binance", "lighter") for s in CFG.symbols}


def resolve_markets():
    with urllib.request.urlopen(CFG.lighter_rest, timeout=15) as r:
        data = json.load(r)
    out = {}
    for ob in data["order_books"]:
        if ob.get("market_type", "perp") == "perp" and ob["symbol"] in CFG.symbols:
            out[int(ob["market_id"])] = ob["symbol"]
    missing = set(CFG.symbols) - set(out.values())
    if missing:
        raise RuntimeError(f"Lighter markets not found: {missing}")
    print("Lighter markets:", out, flush=True)
    return out


async def binance_feed():
    streams = "/".join(f"{s.lower()}usdt@depth20@100ms" for s in CFG.symbols)
    async for ws in websockets.connect(CFG.binance_ws + streams):
        try:
            async for raw in ws:
                m = json.loads(raw)
                sym = m["stream"].split("usdt@")[0].upper()
                d = m["data"]
                books[("binance", sym)].apply(d["b"], d["a"], snapshot=True)
        except websockets.ConnectionClosed:
            continue


async def lighter_feed():
    mk = await asyncio.to_thread(resolve_markets)
    f = lambda x: [(l["price"], l["size"]) for l in x]
    async for ws in websockets.connect(CFG.lighter_ws):
        try:
            for mid in mk:
                await ws.send(json.dumps({"type": "subscribe", "channel": f"order_book/{mid}"}))
            async for raw in ws:
                m = json.loads(raw)
                ob = m.get("order_book")
                if not ob:
                    if m.get("type") == "ping":
                        await ws.send(json.dumps({"type": "pong"}))
                    continue
                try:
                    sym = mk.get(int(re.split(r"[:/]", m.get("channel", ""))[-1]))
                except ValueError:
                    sym = None
                if sym is None:
                    continue
                snap = m.get("type") == "subscribed/order_book"
                books[("lighter", sym)].apply(f(ob.get("bids", [])), f(ob.get("asks", [])), snap)
        except websockets.ConnectionClosed:
            continue


async def sampler():
    rows = {k: [] for k in books}
    os.makedirs(CFG.data_dir, exist_ok=True)
    while True:
        await asyncio.sleep(CFG.snapshot_ms / 1000)
        ts = int(time.time() * 1000)
        for (v, sym), bk in books.items():
            t = bk.top(CFG.levels)
            if not t:
                continue
            b, a = t
            r = {"ts": ts, "mid": (b[0][0] + a[0][0]) / 2}
            for i in range(CFG.levels):
                r[f"bid_px_{i}"], r[f"bid_sz_{i}"] = b[i]
                r[f"ask_px_{i}"], r[f"ask_sz_{i}"] = a[i]
            rows[(v, sym)].append(r)
            if len(rows[(v, sym)]) >= 5000:
                pd.DataFrame(rows[(v, sym)]).to_parquet(f"{CFG.data_dir}/{v}_{sym}_{ts}.parquet")
                rows[(v, sym)] = []


async def record():
    await asyncio.gather(binance_feed(), lighter_feed(), sampler())
