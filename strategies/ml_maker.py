from strategies.static_maker import StaticMaker


class MLMaker(StaticMaker):
    def __init__(self, p_max=0.5, **kw):
        super().__init__(**kw)
        self.p_max = p_max

    def quote(self, row, pos):
        bid, ask = super().quote(row, pos)
        if row["p_bid"] > self.p_max:
            bid = None
        if row["p_ask"] > self.p_max:
            ask = None
        return bid, ask
