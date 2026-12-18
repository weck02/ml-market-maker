class MLZeroFeeTaker:
    """0% taker dijra epulo ML iranykoveto (directional) strategia Lighter Standard fiokhoz."""

    def __init__(
        self,
        entry_hi=0.85,
        entry_lo=0.30,
        exit_flip=0.65,
        unit=1.0,
        max_pos=3.0,
    ):
        self.entry_hi = entry_hi
        self.entry_lo = entry_lo
        self.exit_flip = exit_flip
        self.unit = unit
        self.max_pos = max_pos

    def quote(self, row, pos):
        p_bid = float(row.get("p_bid", 0.5))
        p_ask = float(row.get("p_ask", 0.5))

        t_act = None
        t_sz = 0.0

        # Zarasi jelzes, ha a toxicitas megfordul a pozicionk ellen
        if pos > 0 and p_bid >= self.exit_flip:
            t_act, t_sz = "SELL", abs(pos)
        elif pos < 0 and p_ask >= self.exit_flip:
            t_act, t_sz = "BUY", abs(pos)
        # Nyitasi jelzes: eros irany-aszimmetria a LightGBM modellbol
        elif p_ask >= self.entry_hi and p_bid <= self.entry_lo and pos < self.max_pos:
            t_act, t_sz = "BUY", min(self.unit, self.max_pos - pos)
        elif p_bid >= self.entry_hi and p_ask <= self.entry_lo and pos > -self.max_pos:
            t_act, t_sz = "SELL", min(self.unit, self.max_pos + pos)

        return {
            "bid": None,
            "ask": None,
            "bid_size": 0.0,
            "ask_size": 0.0,
            "taker_action": t_act,
            "taker_size": round(t_sz, 4),
        }
