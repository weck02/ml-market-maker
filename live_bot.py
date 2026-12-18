import asyncio
import json
import logging
import os
import time
from collections import deque

import numpy as np
import websockets

from config import CFG
from strategies.adaptive_zero_fee_maker import AdaptiveZeroFeeMaker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("lighter_bot")


class LighterZeroFeeBot:
    """Paper es live vegrehajto keret a Lighter DEX 0% dijas fiokjahoz."""

    def __init__(self, symbol="ETH", live=False, max_pos=5.0, max_drawdown_usd=100.0):
        self.symbol = symbol
        self.live = live
        self.max_pos = max_pos
        self.max_drawdown_usd = max_drawdown_usd
        self.strat = AdaptiveZeroFeeMaker(max_pos=max_pos)
        self.pos = 0.0
        self.cash = 0.0
        self.peak_equity = 0.0
        self.mids = deque(maxlen=120)
        self.active_bid = None
        self.active_ask = None
        self.running = True

        if self.live and not os.getenv("LIGHTER_API_KEY"):
            raise RuntimeError("Live modhoz allitsd be a LIGHTER_API_KEY kornyezeti valtozot!")

    def _compute_vol(self):
        if len(self.mids) < 10:
            return 0.0
        arr = np.array(self.mids)
        rets = np.diff(arr) / arr[:-1]
        return float(np.std(rets) * 1e4)

    def _check_risk(self, mid):
        equity = self.cash + self.pos * mid
        self.peak_equity = max(self.peak_equity, equity)
        if self.peak_equity - equity >= self.max_drawdown_usd:
            log.error("HARD STOP: drawdown elerte a %.2f USD limitet!", self.max_drawdown_usd)
            self.running = False
            return False
        return True

    async def _send_orders(self, decision, mid):
        if not self.live:
            if decision["taker_action"] == "SELL" and self.pos > 0:
                sz = min(decision["taker_size"], self.pos)
                self.pos -= sz
                self.cash += mid * sz
                log.info("[PAPER TAKER SELL] %s sz=%.4f px=%.2f pos=%.4f", self.symbol, sz, mid, self.pos)
            elif decision["taker_action"] == "BUY" and self.pos < 0:
                sz = min(decision["taker_size"], abs(self.pos))
                self.pos += sz
                self.cash -= mid * sz
                log.info("[PAPER TAKER BUY] %s sz=%.4f px=%.2f pos=%.4f", self.symbol, sz, mid, self.pos)
            self.active_bid = decision["bid"]
            self.active_ask = decision["ask"]
            return

        # Live mod: ide kotheto a lighter-python SDK sendTxBatch (post-only maker + IOC taker)
        log.info("[LIVE BATCH] %s decision=%s", self.symbol, decision)

    async def run(self):
        log.info("Indulas: %s | mode=%s | max_pos=%.2f", self.symbol, "LIVE" if self.live else "PAPER", self.max_pos)
        while self.running:
            try:
                async with websockets.connect(CFG.lighter_ws, ping_interval=20) as ws:
                    sub = {"type": "subscribe", "channel": f"order_book/{self.symbol}"}
                    await ws.send(json.dumps(sub))
                    last_tick = 0.0
                    async for raw in ws:
                        if not self.running:
                            break
                        msg = json.loads(raw)
                        bids = msg.get("order_book", {}).get("bids") or []
                        asks = msg.get("order_book", {}).get("asks") or []
                        if not bids or not asks:
                            continue
                        best_bid = float(bids[0]["price"])
                        best_ask = float(asks[0]["price"])
                        mid = 0.5 * (best_bid + best_ask)
                        self.mids.append(mid)

                        now = time.monotonic()
                        if (now - last_tick) * 1000 < CFG.snapshot_ms:
                            continue
                        last_tick = now

                        if not self._check_risk(mid):
                            break

                        row = {"mid": mid, "vol_100": self._compute_vol(), "p_bid": 0.25, "p_ask": 0.25}
                        decision = self.strat.quote(row, self.pos)
                        await self._send_orders(decision, mid)
            except Exception as exc:
                log.warning("WS ujracsatlakozas hiba miatt: %s", exc)
                await asyncio.sleep(2.0)


async def run_bot(symbol="ETH", live=False):
    bot = LighterZeroFeeBot(symbol=symbol, live=live)
    await bot.run()
