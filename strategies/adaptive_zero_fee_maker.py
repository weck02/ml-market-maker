from strategies.static_maker import StaticMaker


class AdaptiveZeroFeeMaker(StaticMaker):
    """0% maker/taker dijra optimalizalt ML + basis lead-lag market maker (Lighter Standard)."""

    def __init__(
        self,
        min_half_bps=3.5,
        vol_k=22.0,
        skew=4.0,
        max_pos=5.0,
        tox_k=2.5,
        alpha_shift_bps=3.0,
        basis_k=0.5,
        p_pull=0.45,
        taker_unwind_thresh=0.35,
        taker_p_thresh=0.60,
        base_size=1.0,
    ):
        super().__init__(
            min_half_bps=min_half_bps,
            vol_k=vol_k,
            skew=skew,
            max_pos=max_pos,
        )
        self.tox_k = tox_k
        self.alpha_shift_bps = alpha_shift_bps
        self.basis_k = basis_k
        self.p_pull = p_pull
        self.taker_unwind_thresh = taker_unwind_thresh
        self.taker_p_thresh = taker_p_thresh
        self.base_size = base_size

    def quote(self, row, pos):
        mid = row["mid"]
        p_bid = float(row.get("p_bid", 0.0))
        p_ask = float(row.get("p_ask", 0.0))
        basis_bps = float(row.get("basis_bps", 0.0))
        half = max(self.min_half_bps, self.vol_k * float(row.get("vol_100", 0.0))) / 1e4
        norm = max(-1.0, min(1.0, pos / self.max_pos))

        if norm > self.taker_unwind_thresh and p_bid > self.taker_p_thresh:
            return {
                "bid": None,
                "ask": None,
                "bid_size": 0.0,
                "ask_size": 0.0,
                "taker_action": "SELL",
                "taker_size": round(abs(pos) * 0.5, 4),
            }
        if norm < -self.taker_unwind_thresh and p_ask > self.taker_p_thresh:
            return {
                "bid": None,
                "ask": None,
                "bid_size": 0.0,
                "ask_size": 0.0,
                "taker_action": "BUY",
                "taker_size": round(abs(pos) * 0.5, 4),
            }

        # Fair-price eltolas: ML toxicitas-aszimmetria + Binance-Lighter basis_bps
        ml_shift = (self.alpha_shift_bps / 1e4) * (p_ask - p_bid)
        basis_shift = (self.basis_k * basis_bps) / 1e4
        fair = mid * (1.0 + ml_shift + basis_shift)

        bid_mult = max(0.25, 1.0 + self.skew * norm) * (1.0 + self.tox_k * p_bid)
        ask_mult = max(0.25, 1.0 - self.skew * norm) * (1.0 + self.tox_k * p_ask)

        bid = None if p_bid >= self.p_pull else fair * (1.0 - half * bid_mult)
        ask = None if p_ask >= self.p_pull else fair * (1.0 + half * ask_mult)

        bid_size = round(self.base_size * max(0.1, 1.0 - p_bid) * max(0.2, 1.0 - max(0.0, norm)), 4)
        ask_size = round(self.base_size * max(0.1, 1.0 - p_ask) * max(0.2, 1.0 - max(0.0, -norm)), 4)

        return {
            "bid": bid,
            "ask": ask,
            "bid_size": bid_size if bid is not None else 0.0,
            "ask_size": ask_size if ask is not None else 0.0,
            "taker_action": None,
            "taker_size": 0.0,
        }
