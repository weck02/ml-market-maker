import asyncio
import heapq
import json
import os
import time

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


books = {"binance": Book(), "lighter": Book()}


async def binance_feed():
    url = CFG.binance_ws.format(s=CFG.binance_symbol)
    async for ws in websockets.connect(url):
        try:
            async for raw in ws:
                d = json.loads(raw)["data"]
                books["binance"].apply(d["b"], d["a"], snapshot=True)
        except websockets.ConnectionClosed:
            continue


async def lighter_feed():
    async for ws in websockets.connect(CFG.lighter_ws):
        try:
            sub = {"type": "subscribe", "channel": f"order_book/{CFG.lighter_market_id}"}
            await ws.send(json.dumps(sub))
            async for raw in ws:
                m = json.loads(raw)
                ob = m.get("order_book")
                if not ob:
                    if m.get("type") == "ping":
                        await ws.send(json.dumps({"type": "pong"}))
                    continue
                f = lambda x: [(l["price"], l["size"]) for l in x]
                snap = m.get("type") == "subscribed/order_book"
                books["lighter"].apply(f(ob.get("bids", [])), f(ob.get("asks", [])), snap)
        except websockets.ConnectionClosed:
            continue


async def sampler():
    rows = {"binance": [], "lighter": []}
    os.makedirs(CFG.data_dir, exist_ok=True)
    while True:
        await asyncio.sleep(CFG.snapshot_ms / 1000)
        ts = int(time.time() * 1000)
        for v, bk in books.items():
            t = bk.top(CFG.levels)
            if not t:
                continue
            b, a = t
            r = {"ts": ts, "mid": (b[0][0] + a[0][0]) / 2}
            for i in range(CFG.levels):
                r[f"bid_px_{i}"], r[f"bid_sz_{i}"] = b[i]
                r[f"ask_px_{i}"], r[f"ask_sz_{i}"] = a[i]
            rows[v].append(r)
            if len(rows[v]) >= 5000:
                pd.DataFrame(rows[v]).to_parquet(f"{CFG.data_dir}/{v}_{ts}.parquet")
                rows[v] = []


async def record():
    await asyncio.gather(binance_feed(), lighter_feed(), sampler())
