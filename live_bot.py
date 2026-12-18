import asyncio
import json
import logging
import os
import time
from collections import deque
from pathlib import Path

import lightgbm as lgb
import numpy as np
import websockets

from config import CFG
from feeds.l2_recorder import Book, resolve_markets
from strategies.adaptive_zero_fee_maker import AdaptiveZeroFeeMaker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("lighter_bot")


class LighterZeroFeeBot:
    """Binance lead-lag + LightGBM toxicitas-elorejelzo Lighter market maker."""

    def __init__(
        self,
        symbol="ETH",
        live=False,
        max_pos=5.0,
        max_drawdown_usd=100.0,
        status_interval_s=15.0,
        requote_bps=0.8,
        lead_pull_bps=1.5,
        lead_taker_bps=3.0,
        fill_cooldown_s=2.0,
    ):
        self.symbol = symbol
        self.live = live
        self.max_pos = max_pos
        self.max_drawdown_usd = max_drawdown_usd
        self.status_interval_s = status_interval_s
        self.requote_bps = requote_bps
        self.lead_pull_bps = lead_pull_bps
        self.lead_taker_bps = lead_taker_bps
        self.fill_cooldown_s = fill_cooldown_s
        self.strat = AdaptiveZeroFeeMaker(
            min_half_bps=3.5,
            vol_k=22.0,
            skew=4.0,
            max_pos=max_pos,
            tox_k=2.5,
            alpha_shift_bps=3.0,
            basis_k=0.5,
            p_pull=0.45,
            taker_unwind_thresh=0.35,
            taker_p_thresh=0.60,
            base_size=0.5,
        )
        self.book = Book()

        self.binance_mid = None
        self.basis_ema = None
        self.last_lead_bps = 0.0
        self.last_basis_bps = 0.0
        self.bid_cooldown_until = 0.0
        self.ask_cooldown_until = 0.0

        # LightGBM modellek betoltese (ha leteznek)
        self.model_bid = None
        self.model_ask = None
        bid_path = CFG.model_path.format(sym=symbol, side="bid")
        ask_path = CFG.model_path.format(sym=symbol, side="ask")
        if os.path.exists(bid_path) and os.path.exists(ask_path):
            try:
                self.model_bid = lgb.Booster(model_file=bid_path)
                self.model_ask = lgb.Booster(model_file=ask_path)
                log.info("LightGBM modellek betoltve: %s, %s", bid_path, ask_path)
            except Exception as exc:
                log.warning("LightGBM betoltes sikertelen (%s), heurisztika hasznalata.", exc)
        else:
            log.warning("Nincs betanitott modell (%s), heurisztika hasznalata.", bid_path)

        # Rolling pufferek a 13 LightGBM feature-hoz (snapshot_ms utemben)
        self.snap_mids = deque(maxlen=305)
        self.snap_spreads = deque(maxlen=105)
        self.snap_basis = deque(maxlen=605)
        self.p_bid_hist = deque(maxlen=600)
        self.p_ask_hist = deque(maxlen=600)

        self.pos = 0.0
        self.cash = 0.0
        self.peak_equity = 0.0
        self.maker_fills = 0
        self.taker_fills = 0
        self.volume_usd = 0.0
        self.ticks = 0
        self.start_ts = time.time()

        self.active_bid = None
        self.active_ask = None
        self.active_bid_sz = 0.0
        self.active_ask_sz = 0.0
        self.running = True
        self.status_file = Path(CFG.data_dir) / "bot_status.json"
        self.status_file.parent.mkdir(parents=True, exist_ok=True)

        if self.live and not os.getenv("LIGHTER_API_KEY"):
            raise RuntimeError("Live modhoz allitsd be a LIGHTER_API_KEY kornyezeti valtozot!")

    def _compute_vol(self):
        if len(self.snap_mids) < 10:
            return 0.0
        arr = np.array(list(self.snap_mids)[-100:])
        rets = np.diff(arr) / arr[:-1]
        return float(np.std(rets) * 1e4)

    def _compute_ml_probs(self, lighter_mid, basis_bps):
        """A 13 FEATURES elo kiszamitasa es LightGBM elorejelzes (online rank skalan)."""
        if self.model_bid is None or self.model_ask is None:
            return None
        top10 = self.book.top(CFG.levels)
        if not top10 or len(top10[0]) < CFG.levels or len(top10[1]) < CFG.levels:
            return None
        if len(self.snap_mids) < 301:
            return None

        bids, asks = top10
        spread_bps = (asks[0][0] - bids[0][0]) / lighter_mid * 1e4
        spread_chg = spread_bps - float(np.mean(self.snap_spreads))

        def obi(k):
            bs = sum(sz for _, sz in bids[:k])
            asz = sum(sz for _, sz in asks[:k])
            return (bs - asz) / (bs + asz + 1e-12)

        bid_slope = (bids[0][0] - bids[-1][0]) / lighter_mid * 1e4
        ask_slope = (asks[-1][0] - asks[0][0]) / lighter_mid * 1e4

        mids = self.snap_mids
        ret_10 = (lighter_mid / mids[-11] - 1.0) * 1e4
        ret_50 = (lighter_mid / mids[-51] - 1.0) * 1e4
        ret_300 = (lighter_mid / mids[-301] - 1.0) * 1e4
        vol_100 = self._compute_vol()

        b_arr = np.array(self.snap_basis)
        basis_z = (basis_bps - float(np.mean(b_arr))) / (float(np.std(b_arr)) + 1e-9)

        vec = np.array([[
            spread_bps, spread_chg, obi(1), obi(5), obi(10),
            bid_slope, ask_slope, ret_10, ret_50, ret_300, vol_100,
            basis_bps, basis_z,
        ]], dtype=np.float64)

        raw_pb = float(self.model_bid.predict(vec)[0])
        raw_pa = float(self.model_ask.predict(vec)[0])
        self.p_bid_hist.append(raw_pb)
        self.p_ask_hist.append(raw_pa)

        if len(self.p_bid_hist) >= 30:
            pb = float(np.mean(np.array(self.p_bid_hist) <= raw_pb))
            pa = float(np.mean(np.array(self.p_ask_hist) <= raw_pa))
        else:
            pb, pa = raw_pb, raw_pa
        return round(pb, 3), round(pa, 3)

    def _compute_fair_and_toxicity(self, lighter_mid):
        """Binance lead-lag fair price + LightGBM (vagy fallback heurisztika) toxicitas."""
        if self.binance_mid is not None:
            basis_bps = (self.binance_mid - lighter_mid) / lighter_mid * 1e4
            raw_basis = lighter_mid - self.binance_mid
            if self.basis_ema is None:
                self.basis_ema = raw_basis
            else:
                self.basis_ema = 0.985 * self.basis_ema + 0.015 * raw_basis
            fair_px = self.binance_mid + self.basis_ema
            lead_bps = (fair_px - lighter_mid) / lighter_mid * 1e4
        else:
            basis_bps = 0.0
            fair_px = lighter_mid
            lead_bps = 0.0

        self.last_lead_bps = lead_bps
        self.last_basis_bps = basis_bps

        ml_out = self._compute_ml_probs(lighter_mid, basis_bps)
        if ml_out is not None:
            return fair_px, lead_bps, basis_bps, ml_out[0], ml_out[1], True

        top5 = self.book.top(5)
        imb = 0.0
        if top5:
            b_vol = sum(sz for _, sz in top5[0])
            a_vol = sum(sz for _, sz in top5[1])
            tot = b_vol + a_vol
            if tot > 0:
                imb = (b_vol - a_vol) / tot

        signal = max(-1.0, min(1.0, 0.75 * (lead_bps / self.lead_pull_bps) + 0.25 * imb))
        if signal >= 0:
            p_ask = min(0.99, 0.15 + 0.85 * signal)
            p_bid = max(0.05, 0.15 - 0.10 * signal)
        else:
            p_bid = min(0.99, 0.15 + 0.85 * abs(signal))
            p_ask = max(0.05, 0.15 - 0.10 * abs(signal))

        return fair_px, lead_bps, basis_bps, round(p_bid, 3), round(p_ask, 3), False

    def _equity(self, mid):
        return self.cash + self.pos * mid

    def _should_requote(self, current_px, target_px):
        if current_px is None or target_px is None:
            return current_px != target_px
        return abs(target_px - current_px) / current_px * 1e4 >= self.requote_bps

    def _check_risk(self, mid):
        equity = self._equity(mid)
        self.peak_equity = max(self.peak_equity, equity)
        if self.peak_equity - equity >= self.max_drawdown_usd:
            log.error("HARD STOP: drawdown elerte a %.2f USD limitet!", self.max_drawdown_usd)
            self.running = False
            return False
        return True

    def _check_paper_fills(self, best_bid, best_ask, mid):
        now = time.monotonic()
        if self.active_bid is not None and self.active_bid_sz > 0 and best_ask < self.active_bid:
            sz = min(self.active_bid_sz, self.max_pos - self.pos)
            if sz > 0:
                self.pos += sz
                self.cash -= self.active_bid * sz
                self.maker_fills += 1
                self.volume_usd += self.active_bid * sz
                self.bid_cooldown_until = now + self.fill_cooldown_s
                log.info(
                    "[PAPER MAKER BUY] %s sz=%.4f px=%.2f | pos=%.4f | pnl=%.2f USD",
                    self.symbol,
                    sz,
                    self.active_bid,
                    self.pos,
                    self._equity(mid),
                )
                self.active_bid = None
                self.active_bid_sz = 0.0

        if self.active_ask is not None and self.active_ask_sz > 0 and best_bid > self.active_ask:
            sz = min(self.active_ask_sz, self.max_pos + self.pos)
            if sz > 0:
                self.pos -= sz
                self.cash += self.active_ask * sz
                self.maker_fills += 1
                self.volume_usd += self.active_ask * sz
                self.ask_cooldown_until = now + self.fill_cooldown_s
                log.info(
                    "[PAPER MAKER SELL] %s sz=%.4f px=%.2f | pos=%.4f | pnl=%.2f USD",
                    self.symbol,
                    sz,
                    self.active_ask,
                    self.pos,
                    self._equity(mid),
                )
                self.active_ask = None
                self.active_ask_sz = 0.0

    def _emit_status(self, mid, vol_bps, p_bid, p_ask, ml_active):
        equity = self._equity(mid)
        dd = max(0.0, self.peak_equity - equity)
        uptime_min = (time.time() - self.start_ts) / 60.0
        bid_str = f"{self.active_bid:.2f}" if self.active_bid is not None else "None"
        ask_str = f"{self.active_ask:.2f}" if self.active_ask is not None else "None"
        log.info(
            "[STATUS] %s ml=%s mid=%.2f lead=%+.2fbps vol=%.2fbps pB=%.2f pA=%.2f | bid=%s ask=%s | pos=%.4f | fills=%d(M)+%d(T) | vol=$%.0f | pnl=%.2f USD | dd=%.2f USD | up=%.1fm",
            self.symbol,
            "ON" if ml_active else "WARMUP",
            mid,
            self.last_lead_bps,
            vol_bps,
            p_bid,
            p_ask,
            bid_str,
            ask_str,
            self.pos,
            self.maker_fills,
            self.taker_fills,
            self.volume_usd,
            equity,
            dd,
            uptime_min,
        )
        payload = {
            "ts": time.time(),
            "symbol": self.symbol,
            "mode": "LIVE" if self.live else "PAPER",
            "ml_active": ml_active,
            "mid": round(mid, 4),
            "binance_mid": round(self.binance_mid, 4) if self.binance_mid else None,
            "lead_bps": round(self.last_lead_bps, 3),
            "basis_bps": round(self.last_basis_bps, 3),
            "vol_bps": round(vol_bps, 3),
            "p_bid": p_bid,
            "p_ask": p_ask,
            "bid": round(self.active_bid, 4) if self.active_bid is not None else None,
            "ask": round(self.active_ask, 4) if self.active_ask is not None else None,
            "pos": round(self.pos, 4),
            "maker_fills": self.maker_fills,
            "taker_fills": self.taker_fills,
            "volume_usd": round(self.volume_usd, 2),
            "pnl_usd": round(equity, 4),
            "drawdown_usd": round(dd, 4),
            "ticks": self.ticks,
            "uptime_min": round(uptime_min, 2),
        }
        self.status_file.write_text(json.dumps(payload, indent=2))

    async def _send_orders(self, decision, best_bid, best_ask, mid, lead_bps):
        now = time.monotonic()
        if not self.live:
            taker_act = decision["taker_action"]
            taker_sz = decision["taker_size"]

            if taker_act is None:
                if lead_bps >= self.lead_taker_bps and self.pos < 0:
                    taker_act, taker_sz = "BUY", abs(self.pos)
                elif lead_bps <= -self.lead_taker_bps and self.pos > 0:
                    taker_act, taker_sz = "SELL", abs(self.pos)

            if taker_act == "SELL" and self.pos > 0 and taker_sz > 0:
                sz = min(taker_sz, self.pos)
                self.pos -= sz
                self.cash += best_bid * sz
                self.taker_fills += 1
                self.volume_usd += best_bid * sz
                log.info(
                    "[PAPER TAKER SELL] %s sz=%.4f px=%.2f lead=%+.2fbps | pos=%.4f | pnl=%.2f USD",
                    self.symbol,
                    sz,
                    best_bid,
                    lead_bps,
                    self.pos,
                    self._equity(mid),
                )
            elif taker_act == "BUY" and self.pos < 0 and taker_sz > 0:
                sz = min(taker_sz, abs(self.pos))
                self.pos += sz
                self.cash -= best_ask * sz
                self.taker_fills += 1
                self.volume_usd += best_ask * sz
                log.info(
                    "[PAPER TAKER BUY] %s sz=%.4f px=%.2f lead=%+.2fbps | pos=%.4f | pnl=%.2f USD",
                    self.symbol,
                    sz,
                    best_ask,
                    lead_bps,
                    self.pos,
                    self._equity(mid),
                )

            raw_bid = None if now < self.bid_cooldown_until else decision["bid"]
            raw_ask = None if now < self.ask_cooldown_until else decision["ask"]

            target_bid = min(raw_bid, best_bid) if raw_bid is not None else None
            target_ask = max(raw_ask, best_ask) if raw_ask is not None else None

            if self._should_requote(self.active_bid, target_bid):
                self.active_bid = target_bid
                self.active_bid_sz = decision.get("bid_size", 0.0) if target_bid is not None else 0.0
            if self._should_requote(self.active_ask, target_ask):
                self.active_ask = target_ask
                self.active_ask_sz = decision.get("ask_size", 0.0) if target_ask is not None else 0.0
            return

        log.info("[LIVE BATCH] %s decision=%s lead=%+.2fbps", self.symbol, decision, lead_bps)

    async def _binance_loop(self):
        url = f"wss://fstream.binance.com/ws/{self.symbol.lower()}usdt@bookTicker"
        while self.running:
            try:
                async with websockets.connect(url, ping_interval=20) as ws:
                    log.info("Binance lead-lag WS csatlakozva: %s", url)
                    async for raw in ws:
                        if not self.running:
                            break
                        d = json.loads(raw)
                        b, a = d.get("b"), d.get("a")
                        if b and a:
                            self.binance_mid = 0.5 * (float(b) + float(a))
            except Exception as exc:
                log.warning("Binance WS ujracsatlakozas: %s", exc)
                await asyncio.sleep(2.0)

    async def _lighter_loop(self, market_id):
        fmt = lambda xs: [(x["price"], x["size"]) for x in xs]
        last_status = 0.0
        while self.running:
            try:
                async with websockets.connect(CFG.lighter_ws, ping_interval=20) as ws:
                    channel = f"order_book/{market_id}"
                    await ws.send(json.dumps({"type": "subscribe", "channel": channel}))
                    log.info("Lighter WS csatlakozva: %s (channel=%s)", CFG.lighter_ws, channel)
                    last_tick = 0.0
                    async for raw in ws:
                        if not self.running:
                            break
                        msg = json.loads(raw)
                        if msg.get("type") == "ping":
                            await ws.send(json.dumps({"type": "pong"}))
                            continue
                        ob = msg.get("order_book")
                        if not ob:
                            continue
                        snap = msg.get("type") == "subscribed/order_book"
                        self.book.apply(fmt(ob.get("bids", [])), fmt(ob.get("asks", [])), snapshot=snap)
                        top = self.book.top(1)
                        if not top:
                            continue
                        best_bid = top[0][0][0]
                        best_ask = top[1][0][0]
                        mid = 0.5 * (best_bid + best_ask)
                        self.ticks += 1

                        if not self.live:
                            self._check_paper_fills(best_bid, best_ask, mid)

                        now = time.monotonic()
                        if (now - last_tick) * 1000 < CFG.snapshot_ms:
                            continue
                        last_tick = now

                        self.snap_mids.append(mid)
                        self.snap_spreads.append((best_ask - best_bid) / mid * 1e4)
                        if self.binance_mid is not None:
                            self.snap_basis.append((self.binance_mid - mid) / mid * 1e4)
                        else:
                            self.snap_basis.append(0.0)

                        if not self._check_risk(mid):
                            break

                        vol_bps = self._compute_vol()
                        fair_px, lead_bps, basis_bps, p_bid, p_ask, ml_active = self._compute_fair_and_toxicity(mid)
                        row = {
                            "mid": fair_px,
                            "vol_100": vol_bps,
                            "p_bid": p_bid,
                            "p_ask": p_ask,
                            "basis_bps": basis_bps,
                        }
                        decision = self.strat.quote(row, self.pos)
                        await self._send_orders(decision, best_bid, best_ask, mid, lead_bps)

                        if now - last_status >= self.status_interval_s:
                            self._emit_status(mid, vol_bps, p_bid, p_ask, ml_active)
                            last_status = now
            except Exception as exc:
                log.warning("Lighter WS ujracsatlakozas: %s", exc)
                await asyncio.sleep(2.0)

    async def run(self):
        markets = await asyncio.to_thread(resolve_markets)
        market_id = next((mid for mid, sym in markets.items() if sym == self.symbol), None)
        if market_id is None:
            raise RuntimeError(f"Nem talalhato Lighter market_id a {self.symbol} szimbolumhoz: {markets}")

        log.info(
            "Indulas: %s (market_id=%d) | mode=%s | ML+Binance Zero-Fee MM (cd=%.1fs) | status=%ds",
            self.symbol,
            market_id,
            "LIVE" if self.live else "PAPER",
            self.fill_cooldown_s,
            int(self.status_interval_s),
        )
        await asyncio.gather(self._binance_loop(), self._lighter_loop(market_id))


async def run_bot(symbol="ETH", live=False):
    bot = LighterZeroFeeBot(symbol=symbol, live=live)
    await bot.run()
