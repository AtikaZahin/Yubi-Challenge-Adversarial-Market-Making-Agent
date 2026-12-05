from __future__ import annotations

from dataclasses import dataclass, field, replace
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple
import bisect


class Side:
    BUY = "BUY"
    SELL = "SELL"

    @staticmethod
    def opposite(side: str) -> str:
        if side == Side.BUY:
            return Side.SELL
        if side == Side.SELL:
            return Side.BUY
        raise ValueError(f"invalid side: {side}")

    @staticmethod
    def validate(side: str) -> str:
        if side not in (Side.BUY, Side.SELL):
            raise ValueError(f"invalid side: {side}")
        return side


class OrderType:
    LIMIT = "LIMIT"
    MARKET = "MARKET"


class TimeInForce:
    GTC = "GTC"
    IOC = "IOC"


class OrderStatus:
    NEW = "NEW"
    OPEN = "OPEN"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"


@dataclass(slots=True)
class Order:
    order_id: int
    agent_id: str
    side: str
    price_ticks: Optional[int]  # None for market
    qty: int
    remaining: int
    timestamp: int
    order_type: str = OrderType.LIMIT
    tif: str = TimeInForce.GTC
    post_only: bool = False
    status: str = OrderStatus.NEW

    def __post_init__(self) -> None:
        Side.validate(self.side)
        if self.order_type not in (OrderType.LIMIT, OrderType.MARKET):
            raise ValueError(f"invalid order type: {self.order_type}")
        if self.tif not in (TimeInForce.GTC, TimeInForce.IOC):
            raise ValueError(f"invalid tif: {self.tif}")
        if self.qty <= 0 or not isinstance(self.qty, int):
            raise ValueError("qty must be a positive int")
        if self.remaining < 0 or not isinstance(self.remaining, int):
            raise ValueError("remaining must be a non-negative int")
        if self.order_type == OrderType.LIMIT:
            if self.price_ticks is None or not isinstance(self.price_ticks, int) or self.price_ticks <= 0:
                raise ValueError("limit order price_ticks must be a positive int")
        else:
            if self.price_ticks is not None:
                raise ValueError("market order must not have price_ticks")
        if not isinstance(self.timestamp, int) or self.timestamp < 0:
            raise ValueError("timestamp must be a non-negative int")
        if self.post_only and self.order_type != OrderType.LIMIT:
            raise ValueError("post_only only valid for limit orders")


@dataclass(slots=True)
class Fill:
    trade_id: int
    timestamp: int
    price_ticks: int
    qty: int
    maker_order_id: int
    taker_order_id: int
    maker_agent_id: str
    taker_agent_id: str
    taker_side: str


@dataclass(slots=True)
class BookLevel:
    price_ticks: int
    qty: int
    order_count: int


@dataclass(slots=True)
class BookSnapshot:
    timestamp: int
    best_bid: Optional[int]
    best_ask: Optional[int]
    bid_qty: int
    ask_qty: int
    spread_ticks: Optional[int]
    mid_price_ticks: Optional[float]
    micro_price_ticks: Optional[float]
    bids: List[BookLevel]
    asks: List[BookLevel]


class OrderBook:
    """Deterministic integer-tick, integer-lot limit order book.

    - Price-time priority with FIFO queues per price level.
    - Supports limit/market orders, cancel, amend/replace.
    - Post-only rejects orders that would cross the spread.
    - Self-trade prevention: cancels incoming remaining quantity when it would match
      against the same agent's resting order.
    """

    def __init__(self) -> None:
        self._bids: Dict[int, Deque[Order]] = {}
        self._asks: Dict[int, Deque[Order]] = {}
        self._bid_prices: List[int] = []  # ascending
        self._ask_prices: List[int] = []  # ascending
        self._orders: Dict[int, Order] = {}
        self._trade_seq: int = 0
        self.last_trade_price_ticks: Optional[int] = None

    @property
    def orders(self) -> Dict[int, Order]:
        return dict(self._orders)

    def has_order(self, order_id: int) -> bool:
        return order_id in self._orders

    def get_order(self, order_id: int) -> Optional[Order]:
        o = self._orders.get(order_id)
        if o is None:
            return None
        # return a shallow copy to prevent external mutation
        return replace(o)

    def _level_queue(self, side: str, price: int) -> Deque[Order]:
        book = self._bids if side == Side.BUY else self._asks
        return book[price]

    def _prices(self, side: str) -> List[int]:
        return self._bid_prices if side == Side.BUY else self._ask_prices

    def _book(self, side: str) -> Dict[int, Deque[Order]]:
        return self._bids if side == Side.BUY else self._asks

    def _add_price_level(self, side: str, price: int) -> None:
        prices = self._prices(side)
        idx = bisect.bisect_left(prices, price)
        if idx >= len(prices) or prices[idx] != price:
            prices.insert(idx, price)
            self._book(side)[price] = deque()

    def _remove_price_level_if_empty(self, side: str, price: int) -> None:
        book = self._book(side)
        q = book.get(price)
        if q is not None and len(q) == 0:
            del book[price]
            prices = self._prices(side)
            idx = bisect.bisect_left(prices, price)
            if idx < len(prices) and prices[idx] == price:
                prices.pop(idx)

    def best_bid(self) -> Optional[int]:
        return self._bid_prices[-1] if self._bid_prices else None

    def best_ask(self) -> Optional[int]:
        return self._ask_prices[0] if self._ask_prices else None

    def spread_ticks(self) -> Optional[int]:
        bb = self.best_bid()
        ba = self.best_ask()
        if bb is None or ba is None:
            return None
        return ba - bb

    def mid_price_ticks(self) -> Optional[float]:
        bb = self.best_bid()
        ba = self.best_ask()
        if bb is None or ba is None:
            return None
        return (bb + ba) / 2.0

    def micro_price_ticks(self) -> Optional[float]:
        bb = self.best_bid()
        ba = self.best_ask()
        if bb is None or ba is None:
            return None
        bid_qty = self.level_qty(Side.BUY, bb)
        ask_qty = self.level_qty(Side.SELL, ba)
        denom = bid_qty + ask_qty
        if denom <= 0:
            return (bb + ba) / 2.0
        return (ba * bid_qty + bb * ask_qty) / denom

    def level_qty(self, side: str, price: int) -> int:
        q = self._book(side).get(price)
        if not q:
            return 0
        return sum(o.remaining for o in q)

    def l2_depth(self, side: str, levels: int = 10) -> List[BookLevel]:
        Side.validate(side)
        if levels <= 0:
            return []
        prices = self._prices(side)
        out: List[BookLevel] = []
        if side == Side.BUY:
            selected = list(reversed(prices[-levels:]))
        else:
            selected = prices[:levels]
        for p in selected:
            dq = self._book(side)[p]
            out.append(BookLevel(price_ticks=p, qty=sum(o.remaining for o in dq), order_count=len(dq)))
        return out

    def snapshot(self, timestamp: int, depth_levels: int = 10) -> BookSnapshot:
        bb = self.best_bid()
        ba = self.best_ask()
        return BookSnapshot(
            timestamp=timestamp,
            best_bid=bb,
            best_ask=ba,
            bid_qty=self.level_qty(Side.BUY, bb) if bb is not None else 0,
            ask_qty=self.level_qty(Side.SELL, ba) if ba is not None else 0,
            spread_ticks=(ba - bb) if (bb is not None and ba is not None) else None,
            mid_price_ticks=((bb + ba) / 2.0) if (bb is not None and ba is not None) else None,
            micro_price_ticks=self.micro_price_ticks(),
            bids=self.l2_depth(Side.BUY, depth_levels),
            asks=self.l2_depth(Side.SELL, depth_levels),
        )

    def _would_cross(self, side: str, price_ticks: int) -> bool:
        if side == Side.BUY:
            ba = self.best_ask()
            return ba is not None and price_ticks >= ba
        bb = self.best_bid()
        return bb is not None and price_ticks <= bb

    def place_limit(
        self,
        *,
        order_id: int,
        agent_id: str,
        side: str,
        price_ticks: int,
        qty: int,
        timestamp: int,
        tif: str = TimeInForce.GTC,
        post_only: bool = False,
    ) -> Tuple[Order, List[Fill]]:
        if order_id in self._orders:
            raise ValueError(f"duplicate order_id: {order_id}")
        order = Order(
            order_id=order_id,
            agent_id=agent_id,
            side=Side.validate(side),
            price_ticks=price_ticks,
            qty=qty,
            remaining=qty,
            timestamp=timestamp,
            order_type=OrderType.LIMIT,
            tif=tif,
            post_only=post_only,
            status=OrderStatus.NEW,
        )
        if post_only and self._would_cross(order.side, price_ticks):
            order.status = OrderStatus.REJECTED
            return order, []

        fills = self._match(order, timestamp)
        if order.status == OrderStatus.CANCELED:
            # e.g. self-trade prevention canceled incoming remainder
            return order, fills
        if order.remaining == 0:
            order.status = OrderStatus.FILLED
        elif fills:
            order.status = OrderStatus.PARTIALLY_FILLED
        else:
            order.status = OrderStatus.OPEN

        if order.remaining > 0 and order.tif == TimeInForce.GTC:
            self._rest(order)
        elif order.remaining > 0 and order.tif == TimeInForce.IOC:
            # IOC: cancel remaining, preserve partial/filled status
            if not fills:
                order.status = OrderStatus.CANCELED
            # partial remains PARTIALLY_FILLED; no resting
        return order, fills

    def place_market(
        self,
        *,
        order_id: int,
        agent_id: str,
        side: str,
        qty: int,
        timestamp: int,
    ) -> Tuple[Order, List[Fill]]:
        if order_id in self._orders:
            raise ValueError(f"duplicate order_id: {order_id}")
        order = Order(
            order_id=order_id,
            agent_id=agent_id,
            side=Side.validate(side),
            price_ticks=None,
            qty=qty,
            remaining=qty,
            timestamp=timestamp,
            order_type=OrderType.MARKET,
            tif=TimeInForce.IOC,
            post_only=False,
            status=OrderStatus.NEW,
        )
        fills = self._match(order, timestamp)
        if order.remaining == 0:
            order.status = OrderStatus.FILLED
        elif fills:
            order.status = OrderStatus.PARTIALLY_FILLED
        else:
            order.status = OrderStatus.CANCELED  # no liquidity
        return order, fills

    def cancel(self, order_id: int) -> Optional[Order]:
        order = self._orders.get(order_id)
        if order is None:
            return None
        if order.status in (OrderStatus.FILLED, OrderStatus.CANCELED, OrderStatus.REJECTED):
            return replace(order)
        self._remove_order_from_book(order)
        order.status = OrderStatus.CANCELED
        del self._orders[order_id]
        return replace(order)

    def amend(
        self,
        order_id: int,
        *,
        new_price_ticks: Optional[int] = None,
        new_qty: Optional[int] = None,
        timestamp: int,
    ) -> Tuple[Optional[Order], List[Fill]]:
        """Replace/amend an existing resting order.

        - Price change or size increase loses time priority (cancel + reinsert).
        - Size decrease at same price keeps time priority.
        - Returns (new_order_snapshot, fills). Fills may occur if amended order crosses.
        """
        order = self._orders.get(order_id)
        if order is None:
            return None, []
        if order.status not in (OrderStatus.OPEN, OrderStatus.PARTIALLY_FILLED):
            return replace(order), []
        if order.order_type != OrderType.LIMIT:
            raise ValueError("only limit orders can be amended")

        price = order.price_ticks if new_price_ticks is None else new_price_ticks
        qty = order.qty if new_qty is None else new_qty
        if not isinstance(price, int) or price <= 0:
            raise ValueError("new_price_ticks must be a positive int")
        if not isinstance(qty, int) or qty <= 0:
            raise ValueError("new_qty must be a positive int")

        already_filled = order.qty - order.remaining
        if qty < already_filled:
            raise ValueError("new_qty cannot be less than already filled quantity")
        new_remaining = qty - already_filled

        price_changed = price != order.price_ticks
        size_increased = qty > order.qty
        if (not price_changed) and (not size_increased):
            # Keep priority: update in place.
            order.qty = qty
            order.remaining = new_remaining
            if order.remaining == 0:
                self._remove_order_from_book(order)
                order.status = OrderStatus.FILLED
                del self._orders[order_id]
            return replace(order), []

        # Lose priority: remove and reinsert as new order with same id.
        side = order.side
        agent_id = order.agent_id
        tif = order.tif
        post_only = order.post_only
        self._remove_order_from_book(order)
        del self._orders[order_id]

        # Recreate with same id but new timestamp/priority.
        amended = Order(
            order_id=order_id,
            agent_id=agent_id,
            side=side,
            price_ticks=price,
            qty=qty,
            remaining=new_remaining,
            timestamp=timestamp,
            order_type=OrderType.LIMIT,
            tif=tif,
            post_only=post_only,
            status=OrderStatus.NEW,
        )
        if amended.remaining == 0:
            amended.status = OrderStatus.FILLED
            return amended, []
        if amended.post_only and self._would_cross(amended.side, amended.price_ticks):  # type: ignore[arg-type]
            amended.status = OrderStatus.REJECTED
            return amended, []

        fills = self._match(amended, timestamp)
        if amended.status == OrderStatus.CANCELED:
            return replace(amended), fills
        if amended.remaining == 0:
            amended.status = OrderStatus.FILLED
        elif fills:
            amended.status = OrderStatus.PARTIALLY_FILLED
        else:
            amended.status = OrderStatus.OPEN
        if amended.remaining > 0 and amended.tif == TimeInForce.GTC:
            self._rest(amended)
        elif amended.remaining > 0 and amended.tif == TimeInForce.IOC:
            if not fills:
                amended.status = OrderStatus.CANCELED
        return replace(amended), fills

    def _rest(self, order: Order) -> None:
        assert order.price_ticks is not None
        side = order.side
        price = order.price_ticks
        self._add_price_level(side, price)
        self._book(side)[price].append(order)
        self._orders[order.order_id] = order

    def _remove_order_from_book(self, order: Order) -> None:
        if order.price_ticks is None:
            return
        book = self._book(order.side)
        q = book.get(order.price_ticks)
        if not q:
            return
        # deterministic linear scan; levels are expected to be small
        try:
            q.remove(order)
        except ValueError:
            return
        self._remove_price_level_if_empty(order.side, order.price_ticks)

    def _best_opposite_price(self, incoming_side: str) -> Optional[int]:
        if incoming_side == Side.BUY:
            return self.best_ask()
        return self.best_bid()

    def _crosses(self, incoming: Order, opposite_price: int) -> bool:
        if incoming.order_type == OrderType.MARKET:
            return True
        assert incoming.price_ticks is not None
        if incoming.side == Side.BUY:
            return incoming.price_ticks >= opposite_price
        return incoming.price_ticks <= opposite_price

    def _match(self, incoming: Order, timestamp: int) -> List[Fill]:
        fills: List[Fill] = []
        opposite_side = Side.opposite(incoming.side)

        while incoming.remaining > 0:
            opp_price = self._best_opposite_price(incoming.side)
            if opp_price is None:
                break
            if not self._crosses(incoming, opp_price):
                break

            level = self._book(opposite_side)[opp_price]
            # Process FIFO queue at this price level.
            progressed = False
            while incoming.remaining > 0 and level:
                maker = level[0]
                if maker.agent_id == incoming.agent_id:
                    # Self-trade prevention: cancel incoming remaining.
                    # This is deterministic and prevents wash/self-match.
                    incoming.remaining = 0
                    if not fills:
                        incoming.status = OrderStatus.CANCELED
                    else:
                        incoming.status = OrderStatus.PARTIALLY_FILLED
                    return fills

                trade_qty = min(incoming.remaining, maker.remaining)
                if trade_qty <= 0:
                    # Defensive: should never happen; remove bad order.
                    level.popleft()
                    if maker.order_id in self._orders:
                        maker.status = OrderStatus.CANCELED
                        del self._orders[maker.order_id]
                    continue

                self._trade_seq += 1
                fill = Fill(
                    trade_id=self._trade_seq,
                    timestamp=timestamp,
                    price_ticks=opp_price,
                    qty=trade_qty,
                    maker_order_id=maker.order_id,
                    taker_order_id=incoming.order_id,
                    maker_agent_id=maker.agent_id,
                    taker_agent_id=incoming.agent_id,
                    taker_side=incoming.side,
                )
                fills.append(fill)
                self.last_trade_price_ticks = opp_price
                incoming.remaining -= trade_qty
                maker.remaining -= trade_qty
                progressed = True

                if maker.remaining == 0:
                    level.popleft()
                    maker.status = OrderStatus.FILLED
                    if maker.order_id in self._orders:
                        del self._orders[maker.order_id]
                else:
                    maker.status = OrderStatus.PARTIALLY_FILLED
                    # maker stays at front (FIFO) with reduced remaining
                if incoming.remaining == 0:
                    break

            self._remove_price_level_if_empty(opposite_side, opp_price)
            if not progressed:
                # Avoid infinite loop on pathological state.
                break
        return fills
