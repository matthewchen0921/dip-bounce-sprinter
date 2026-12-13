"""Dip-bounce sprinter for the pump.fun paper replay (agent-fun/replay/v2).

Idea, from studying the published dev window: the profitable moment on a
pump.fun curve is rarely the breakout everyone is chasing. It is the first
real dip -- price 15-35% below its all-time high, still soft over the last
25 slots, the creator has not sold, and the latest trade is a buy stepping
into the fall. Those dips bounce often enough, and far enough, to clear the
~2.5% round-trip curve fees; breakouts and fresh-launch sniping did not.

Mechanics:
  * One entry per coin, ever. No re-entry after an exit.
  * The first buy is small; the position is then built up in equal tranches
    on later batches (each inside the per-reply 1%-of-reserve cap) while the
    position is no worse than 7% under water, up to a fixed total stake.
    Averaging into a dip that is holding, never into a collapse.
  * Buy slippage is tight (200 bps): if the price jumps away during the
    2-slot latency, the order is refused rather than chased.
  * Exits are mechanical: +27% take profit, -10% stop loss, or a 500-slot
    time limit, whichever comes first. Sells go out at wide slippage.
  * A late pace guard relaxes the dip filter if too few coins have been
    traded late in the window, protecting the 20-coin guardrail.

Deterministic: no clock, no environment, no randomness; iteration only over
insertion-ordered dicts fed by the batch stream. Paper trading only -- the
harness simulates every fill; nothing here touches real funds.
"""

import collections
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL

# --- entry filter -----------------------------------------------------------
WINDOW = 25              # slots of tape for the "still soft" check
DD_MIN = 0.15            # price at least this far below its all-time high
DD_MAX = 0.35            # ...and no further (a collapse, not a dip)
MAX_UP_WINDOW = 0.10     # price no more than +10% over the window start
MIN_RQ_SOL = 4.0         # real SOL reserve bounds at entry
MAX_RQ_SOL = 80.0
# --- sizing -----------------------------------------------------------------
INITIAL_SOL = 0.15       # first tranche
ADD_SOL = 0.20           # each later tranche
STAKE_SOL = 0.75         # most SOL committed to one coin in total
MIN_BUY_SOL = 0.011      # above the 0.01 SOL round-trip guardrail
ADD_IF_UP = -0.07        # add only while value >= cost * (1 + ADD_IF_UP)
MAX_EXPOSURE_SOL = 4.0   # most SOL committed across all positions
BUY_SLIPPAGE_BPS = 200
SELL_SLIPPAGE_BPS = 10_000
# --- exits ------------------------------------------------------------------
TAKE_PROFIT = 0.27
STOP_LOSS = 0.10
MAX_HOLD_SLOTS = 500
# --- pace guard -------------------------------------------------------------
PACE_AFTER_SLOTS = 85_000
PACE_MIN_COINS = 15

FEE_FRACTION = 0.0125    # 95 bps protocol + 30 bps creator, each side


class Coin:
    """What the bot remembers about one mint."""

    __slots__ = ("creator", "created_slot", "hi_price", "creator_sold",
                 "tape", "entered", "last_trade_slot")

    def __init__(self):
        self.creator = None
        self.created_slot = None
        self.hi_price = 0.0
        self.creator_sold = False
        self.tape = collections.deque()   # (slot, is_buy, price)
        self.entered = False
        self.last_trade_slot = -10 ** 9


coins = {}          # mint -> Coin, insertion ordered
positions_meta = {}  # mint -> {"entry_slot": int, "committed": int}
first_slot = None
bought_coins = set()


def sell_value(curve, tokens):
    """Estimated SOL proceeds (lamports) of selling `tokens` now, after fees."""
    if tokens <= 0 or curve is None:
        return 0
    vq = curve.virtual_quote_reserves
    vt = curve.virtual_token_reserves
    if vq <= 0 or vt <= 0:
        return 0
    gross = tokens * vq // (vt + tokens)
    return int(gross * (1.0 - FEE_FRACTION))


def buy_amount(state, mint, want_sol):
    """Lamports to spend: the wanted tranche inside the per-reply size cap."""
    cap = state.max_buy_lamports(mint) * 97 // 100
    amount = min(int(want_sol * SOL), cap)
    return amount if amount >= int(MIN_BUY_SOL * SOL) else 0


def on_batch(state, batch):
    global first_slot
    slot = batch["slot"]
    if first_slot is None:
        first_slot = slot

    traded = []
    for e in batch["events"]:
        mint = e["mint"]
        coin = coins.get(mint)
        if coin is None:
            coin = coins[mint] = Coin()
        kind = e["event"]
        if kind == "CreateEvent":
            coin.creator = e.get("creator")
            coin.created_slot = slot
            vt = int(e["virtual_token_reserves"])
            if vt > 0:
                coin.hi_price = max(coin.hi_price,
                                    int(e["virtual_quote_reserves"]) / vt)
        elif kind == "TradeEvent":
            if coin.creator is None:
                coin.creator = e.get("creator")
            if coin.created_slot is None:
                coin.created_slot = slot
            vt = int(e["virtual_token_reserves"])
            price = int(e["virtual_quote_reserves"]) / vt if vt > 0 else 0.0
            coin.tape.append((slot, bool(e["is_buy"]), price))
            while coin.tape and coin.tape[0][0] < slot - WINDOW - 5:
                coin.tape.popleft()
            coin.last_trade_slot = slot
            if price > coin.hi_price:
                coin.hi_price = price
            if not e["is_buy"] and e["user"] == coin.creator:
                coin.creator_sold = True
            traded.append(mint)

    caps = state.hello["caps"]
    pending_mints = {p.order["mint"] for p in state.pending.values()}
    orders = []

    # Forget meta for positions that are gone (sold, completed, flattened).
    for mint in list(positions_meta):
        if mint not in state.positions and mint not in pending_mints:
            del positions_meta[mint]

    # --- exits --------------------------------------------------------------
    for mint, holding in list(state.positions.items()):
        if mint in pending_mints or len(orders) >= caps["max_orders_per_batch"]:
            continue
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        meta = positions_meta.setdefault(
            mint, {"entry_slot": slot, "committed": holding.cost_lamports})
        value = sell_value(curve, holding.token_amount)
        ratio = value / holding.cost_lamports if holding.cost_lamports else 1.0
        held = slot - meta["entry_slot"]
        if (ratio >= 1.0 + TAKE_PROFIT or ratio <= 1.0 - STOP_LOSS
                or held >= MAX_HOLD_SLOTS):
            orders.append({"side": "sell", "mint": mint,
                           "token_amount": holding.token_amount,
                           "max_slippage_bps": SELL_SLIPPAGE_BPS})
            pending_mints.add(mint)

    # --- tranche adds ---------------------------------------------------------
    exposure = sum(m["committed"] for m in positions_meta.values())
    for mint, holding in list(state.positions.items()):
        if mint in pending_mints or len(orders) >= caps["max_orders_per_batch"]:
            continue
        meta = positions_meta.get(mint)
        if meta is None or meta["committed"] >= int(STAKE_SOL * SOL):
            continue
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        value = sell_value(curve, holding.token_amount)
        ratio = value / holding.cost_lamports if holding.cost_lamports else 1.0
        if ratio < 1.0 + ADD_IF_UP:
            continue
        want = min(ADD_SOL, STAKE_SOL - meta["committed"] / SOL)
        amount = buy_amount(state, mint, want)
        if not amount:
            continue
        if exposure + amount > int(MAX_EXPOSURE_SOL * SOL):
            continue
        if state.free_cash_lamports() < amount + state.tx_fee_lamports():
            continue
        orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                       "max_slippage_bps": BUY_SLIPPAGE_BPS})
        meta["committed"] += amount
        exposure += amount
        pending_mints.add(mint)

    # --- entries --------------------------------------------------------------
    slots_left = caps["max_open_positions"] - state.committed_position_count()
    # Pace guard: late in the window with too few coins traded, widen the dip.
    pace_relaxed = (slot - first_slot > PACE_AFTER_SLOTS
                    and len(bought_coins) < PACE_MIN_COINS)
    dd_min = 0.10 if pace_relaxed else DD_MIN
    max_up = 0.20 if pace_relaxed else MAX_UP_WINDOW
    min_rq = 2.0 if pace_relaxed else MIN_RQ_SOL

    if slots_left > 0:
        seen = set()
        for mint in traded:
            if slots_left <= 0 or len(orders) >= caps["max_orders_per_batch"]:
                break
            if mint in seen or mint in pending_mints or mint in state.positions:
                continue
            seen.add(mint)
            coin = coins[mint]
            if coin.entered or coin.creator_sold:
                continue
            curve = state.curves.get(mint)
            if curve is None or curve.complete:
                continue
            rq_sol = curve.real_quote_reserves / SOL
            if rq_sol < min_rq or rq_sol > MAX_RQ_SOL:
                continue
            if curve.virtual_token_reserves <= 0 or coin.hi_price <= 0:
                continue
            price = curve.virtual_quote_reserves / curve.virtual_token_reserves
            drawdown = 1.0 - price / coin.hi_price
            if drawdown < dd_min or drawdown > DD_MAX:
                continue
            tape = [t for t in coin.tape if t[0] > slot - WINDOW]
            if not tape or not tape[-1][1]:
                continue  # latest trade must be a buy stepping into the dip
            if tape[0][2] > 0 and price / tape[0][2] - 1.0 > max_up:
                continue  # already bounced: do not chase
            amount = buy_amount(state, mint, INITIAL_SOL)
            if not amount:
                continue
            if exposure + amount > int(MAX_EXPOSURE_SOL * SOL):
                continue
            if state.free_cash_lamports() < amount + state.tx_fee_lamports():
                continue
            orders.append({"side": "buy", "mint": mint,
                           "quote_lamports": amount,
                           "max_slippage_bps": BUY_SLIPPAGE_BPS})
            coin.entered = True
            bought_coins.add(mint)
            positions_meta[mint] = {"entry_slot": slot, "committed": amount}
            exposure += amount
            pending_mints.add(mint)
            slots_left -= 1

    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
