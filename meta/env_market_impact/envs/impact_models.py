from __future__ import annotations

import itertools
import math
from abc import ABC
from abc import abstractmethod
from dataclasses import dataclass
from typing import Dict
from typing import Iterator
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple
from typing import Union

import numpy as np
import pandas as pd


@dataclass
class TradeImpact:
    """
    Encapsulates the result of an impact model's trade.

    Attributes:
    -----------
    cost : float
        Total notional cost for executing the trade (impact + commission).
    price_shift : float
        Permanent price shift ΔP to apply to the mid-price for subsequent trades.
    """

    cost: float
    price_shift: float


class _StateArrayView:
    """Lightweight dict-compatible view backed by a contiguous float64 NumPy array.

    Preserves backward compatibility for callers inspecting or rolling back
    ``_perm_state`` and ``_transient_states`` while keeping the hot path on
    contiguous NumPy arrays with zero duplicate storage.
    """

    __slots__ = ("_model", "_values_attr", "_active_attr", "_active_count_attr")

    def __init__(
        self,
        model: "ImpactModel",
        values_attr: str,
        active_attr: str,
        active_count_attr: str,
    ) -> None:
        self._model = model
        self._values_attr = values_attr
        self._active_attr = active_attr
        self._active_count_attr = active_count_attr

    def _values(self) -> np.ndarray:
        return getattr(self._model, self._values_attr)

    def _active(self) -> np.ndarray:
        return getattr(self._model, self._active_attr)

    def _get_active_idx(self, symbol: str) -> Optional[int]:
        idx = self._model._symbol_to_idx.get(symbol)
        if idx is None:
            return None
        if not self._active()[idx]:
            return None
        return idx

    def __getitem__(self, symbol: str) -> float:
        idx = self._get_active_idx(symbol)
        if idx is None:
            return 0.0
        return float(self._values()[idx])

    def __setitem__(self, symbol: str, value: float) -> None:
        idx = self._model._get_or_create_slot(symbol)
        self._values()[idx] = float(value)
        if not self._active()[idx]:
            self._active()[idx] = True
            setattr(
                self._model,
                self._active_count_attr,
                getattr(self._model, self._active_count_attr) + 1,
            )

    def get(self, symbol: str, default: Optional[float] = 0.0) -> Optional[float]:
        idx = self._get_active_idx(symbol)
        if idx is None:
            return default
        return float(self._values()[idx])

    def pop(self, symbol: str, *args: float) -> Optional[float]:
        if len(args) > 1:
            raise TypeError(f"pop expected at most 2 arguments, got {1 + len(args)}")
        idx = self._get_active_idx(symbol)
        if idx is None:
            if args:
                return args[0]
            raise KeyError(symbol)
        val = float(self._values()[idx])
        self._values()[idx] = 0.0
        self._active()[idx] = False
        setattr(
            self._model,
            self._active_count_attr,
            getattr(self._model, self._active_count_attr) - 1,
        )
        return val

    def __contains__(self, symbol: object) -> bool:
        if not isinstance(symbol, str):
            return False
        return self._get_active_idx(symbol) is not None

    def __len__(self) -> int:
        return int(getattr(self._model, self._active_count_attr))

    def __bool__(self) -> bool:
        return len(self) > 0

    def __iter__(self) -> Iterator[str]:
        active = self._active()
        idx_to_sym = self._model._idx_to_symbol
        for idx in range(self._model._used_count):
            if active[idx]:
                yield idx_to_sym[idx]

    def keys(self) -> List[str]:
        return list(self)

    def values(self) -> List[float]:
        vals = self._values()
        active = self._active()
        n = self._model._used_count
        if getattr(self._model, self._active_count_attr) == n:
            return vals[:n].tolist()
        return [float(vals[i]) for i in range(n) if active[i]]

    def items(self) -> List[Tuple[str, float]]:
        vals = self._values()
        active = self._active()
        idx_to_sym = self._model._idx_to_symbol
        n = self._model._used_count
        if getattr(self._model, self._active_count_attr) == n:
            return [(idx_to_sym[i], float(vals[i])) for i in range(n)]
        return [(idx_to_sym[i], float(vals[i])) for i in range(n) if active[i]]

    def __eq__(self, other: object) -> bool:
        if isinstance(other, dict):
            return dict(self.items()) == other
        if isinstance(other, _StateArrayView):
            return dict(self.items()) == dict(other.items())
        return NotImplemented


class ImpactModel(ABC):
    _DEFAULT_CAPACITY = 64
    _supports_vectorized_batch: bool = False

    def __init__(self, perm_half_life_days: float = 5.0):
        """
        Initialize the impact model.

        Parameters
        ----------
        perm_half_life_days : float (default=5.0)
            Half-life for permanent impact decay in trading days. The permanent
            impact decays exponentially as the market absorbs the information.
            Empirical research suggests 1-5 days for large-cap stocks (default 5.0).
            Use longer values (5-20 days) for less liquid securities.

        References
        ----------
        Bouchaud, J.P., Farmer, J.D., & Lillo, F. (2009). How markets slowly digest
            changes in supply and demand. In Handbook of Financial Markets.
        """
        self.perm_half_life_days = perm_half_life_days
        # Compute decay rate: (1 - decay_rate)^half_life = 0.5
        if perm_half_life_days > 0:
            self.perm_decay_rate = 1 - 0.5 ** (1.0 / perm_half_life_days)
        else:
            self.perm_decay_rate = 0.0

        self._init_storage()
        self.reset()

    def _init_storage(self) -> None:
        cap = self._DEFAULT_CAPACITY
        self._symbol_to_idx: Dict[str, int] = {}
        self._idx_to_symbol: List[str] = []
        self._perm_values: np.ndarray = np.zeros(cap, dtype=np.float64)
        self._perm_active: np.ndarray = np.zeros(cap, dtype=bool)
        self._used_count: int = 0
        self._perm_active_count: int = 0
        self._registered_symbols: Optional[List[str]] = None
        self._registered_tuple: Optional[Tuple[str, ...]] = None
        self._registered_count: int = 0
        self._registered_dense: bool = False
        self._reset_generation: int = 0
        self._perm_state_view = _StateArrayView(
            self, "_perm_values", "_perm_active", "_perm_active_count"
        )

    @property
    def _perm_state(self) -> _StateArrayView:
        return self._perm_state_view

    @_perm_state.setter
    def _perm_state(self, value: dict) -> None:
        # Backward compatibility if external code assigns model._perm_state = defaultdict(float)
        self._perm_values.fill(0.0)
        self._perm_active.fill(False)
        self._perm_active_count = 0
        if isinstance(value, dict):
            for sym, val in value.items():
                self._perm_state_view[sym] = val

    def _ensure_capacity(self, required: int) -> None:
        cap = self._perm_values.shape[0]
        if required <= cap:
            return
        new_cap = cap
        while new_cap < required:
            new_cap *= 2
        self._resize_buffers(new_cap)

    def _resize_buffers(self, new_cap: int) -> None:
        new_perm = np.zeros(new_cap, dtype=np.float64)
        new_perm[: self._used_count] = self._perm_values[: self._used_count]
        self._perm_values = new_perm

        new_active = np.zeros(new_cap, dtype=bool)
        new_active[: self._used_count] = self._perm_active[: self._used_count]
        self._perm_active = new_active

    def _get_or_create_slot(self, symbol: str) -> int:
        idx = self._symbol_to_idx.get(symbol)
        if idx is not None:
            return idx
        idx = self._used_count
        self._ensure_capacity(idx + 1)
        self._symbol_to_idx[symbol] = idx
        self._idx_to_symbol.append(symbol)
        self._used_count = idx + 1
        self._registered_dense = False
        return idx

    @staticmethod
    def _indices_are_unique(idx: np.ndarray) -> bool:
        n = idx.size
        if n <= 1:
            return True
        if bool(np.all(idx[1:] > idx[:-1])):
            return True
        return int(np.unique(idx).size) == n

    def register_symbols(self, symbols: List[str]) -> np.ndarray:
        """Pre-register an ordered list of symbols for contiguous vector indexing.

        Parameters
        ----------
        symbols : list[str]
            Ordered asset symbols matching the environment's array columns.

        Returns
        -------
        np.ndarray
            Integer index array mapping each symbol to its slot.
        """
        n = len(symbols)
        if n == 0:
            self._registered_symbols = symbols
            self._registered_tuple = ()
            self._registered_count = 0
            self._registered_dense = True
            return np.empty(0, dtype=np.intp)

        has_no_dups = len(set(symbols)) == n
        if self._used_count == 0 and has_no_dups:
            self._ensure_capacity(n)
            for i, sym in enumerate(symbols):
                self._symbol_to_idx[sym] = i
                self._idx_to_symbol.append(sym)
            self._used_count = n
            self._registered_symbols = symbols
            self._registered_tuple = tuple(symbols)
            self._registered_count = n
            self._registered_dense = True
            return np.arange(n, dtype=np.intp)

        indices = np.empty(n, dtype=np.intp)
        for i, sym in enumerate(symbols):
            idx = self._get_or_create_slot(sym)
            indices[i] = idx
        self._ensure_capacity(self._used_count)
        self._registered_symbols = symbols
        self._registered_tuple = tuple(symbols)
        self._registered_count = n
        self._registered_dense = bool(
            has_no_dups
            and np.array_equal(indices, np.arange(n, dtype=np.intp))
            and self._used_count == n
        )
        return indices

    def _resolve_symbol_indices(
        self,
        symbols: Optional[Sequence[str]],
        symbol_indices: Optional[np.ndarray],
        n: int,
        create_missing: bool = True,
    ) -> Tuple[np.ndarray, bool]:
        if symbol_indices is not None:
            idx = np.asarray(symbol_indices, dtype=np.intp)
            unique = self._indices_are_unique(idx)
            if create_missing and idx.size > 0:
                self._ensure_capacity(int(idx.max()) + 1)
            return idx, unique
        if (
            symbols is not None
            and symbols is self._registered_symbols
            and self._registered_dense
            and len(symbols) == n
        ):
            if create_missing:
                self._ensure_capacity(self._registered_count)
            return np.arange(n, dtype=np.intp), True
        if symbols is None:
            raise ValueError("Either symbols or symbol_indices must be provided.")
        idx = np.empty(n, dtype=np.intp)
        if create_missing:
            for i, sym in enumerate(symbols):
                idx[i] = self._get_or_create_slot(sym)
        else:
            to_idx = self._symbol_to_idx
            unreg_slots: Dict[str, int] = {}
            next_virtual = -1
            for i, sym in enumerate(symbols):
                slot = to_idx.get(sym)
                if slot is not None:
                    idx[i] = slot
                else:
                    vslot = unreg_slots.get(sym)
                    if vslot is None:
                        vslot = next_virtual
                        unreg_slots[sym] = vslot
                        next_virtual -= 1
                    idx[i] = vslot
        unique = self._indices_are_unique(idx)
        return idx, unique

    def _commit_perm_shifts(
        self,
        idx: np.ndarray,
        price_shifts: np.ndarray,
        unique_indices: bool,
    ) -> None:
        if idx.size == 0:
            return
        if unique_indices:
            self._perm_values[idx] += price_shifts
            newly_active = ~self._perm_active[idx]
            if newly_active.any():
                self._perm_active[idx] = True
                self._perm_active_count += int(newly_active.sum())
        else:
            np.add.at(self._perm_values, idx, price_shifts)
            unique_slots = np.unique(idx)
            newly_active = ~self._perm_active[unique_slots]
            if newly_active.any():
                self._perm_active[unique_slots] = True
                self._perm_active_count += int(newly_active.sum())

    def preview_trades_batch(
        self,
        trade_sizes: np.ndarray,
        prices: np.ndarray,
        volatilities: np.ndarray,
        volumes: np.ndarray,
        symbols: Optional[Sequence[str]] = None,
        symbol_indices: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute batch impact costs and shifts without mutating model state."""
        raise NotImplementedError(
            f"{type(self).__name__} must override preview_trades_batch with a "
            "non-mutating implementation to support vectorized batch preview."
        )

    def apply_trades_batch(
        self,
        trade_sizes: np.ndarray,
        prices: np.ndarray,
        volatilities: np.ndarray,
        volumes: np.ndarray,
        symbols: Optional[Sequence[str]] = None,
        symbol_indices: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized batch trade application returning ``(costs, price_shifts)``."""
        n = len(trade_sizes)
        costs = np.zeros(n, dtype=np.float64)
        shifts = np.zeros(n, dtype=np.float64)
        for i in range(n):
            sym = (
                symbols[i]
                if symbols is not None
                else self._idx_to_symbol[int(symbol_indices[i])]
            )
            res = self.apply_trade(
                float(trade_sizes[i]),
                float(prices[i]),
                float(volatilities[i]),
                float(volumes[i]),
                sym,
            )
            costs[i] = res.cost
            shifts[i] = res.price_shift
        return costs, shifts

    def try_apply_trades_batch(
        self,
        trade_sizes: np.ndarray,
        prices: np.ndarray,
        volatilities: np.ndarray,
        volumes: np.ndarray,
        symbol_indices: np.ndarray,
        cash_limit: float,
    ) -> Tuple[bool, np.ndarray, np.ndarray]:
        """Atomically apply batch trades if total cash outlay <= ``cash_limit``.

        Returns ``(committed, costs, price_shifts)``. When ``committed`` is
        ``False``, no internal state is mutated.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must override try_apply_trades_batch with an "
            "atomic implementation to support vectorized cash-constrained batching."
        )

    @abstractmethod
    def apply_trade(
        self,
        trade_size: float,
        price: float,
        volatility: float,
        volume: float,
        symbol: str,
    ) -> TradeImpact:
        """
        Execute a trade and return its impact.

        Parameters
        ----------
        trade_size : float
            Signed number of shares to trade.
        price : float
            Execution price per share (e.g., VWAP).
        volatility : float
            Asset's daily return volatility.
        volume : float
            Available daily volume in shares.
        symbol : str
            Asset identifier to track per-symbol state.

        Returns
        -------
        TradeImpact
            An object containing the calculated cost and permanent price shift.
        """
        raise NotImplementedError("Subclasses must implement this method")

    def end_day(self, date_str: str) -> None:
        """
        Apply decay and record the permanent impact state at the end of a trading day.

        Parameters
        ----------
        date_str : str
            The date of the trading day being ended.

        Notes
        -----
        This method first applies exponential decay to the permanent impact state
        (simulating market absorption of information), then records the state for
        each active symbol in compact columnar/block storage for later DataFrame
        materialization via ``get_impact_history()``.

        The decay follows: impact_new = impact_old * (1 - decay_rate)
        where decay_rate is computed from perm_half_life_days.
        """
        if self._perm_active_count == 0:
            return

        n_used = self._used_count
        if self.perm_decay_rate > 0:
            decay_factor = 1.0 - self.perm_decay_rate
            if self._perm_active_count == n_used:
                self._perm_values[:n_used] *= decay_factor
            else:
                np.multiply(
                    self._perm_values[:n_used],
                    decay_factor,
                    out=self._perm_values[:n_used],
                    where=self._perm_active[:n_used],
                )

        if self._registered_dense and self._perm_active_count == self._registered_count:
            reg_tuple = self._registered_tuple
            if reg_tuple is None or len(reg_tuple) != self._registered_count:
                reg_tuple = tuple(self._idx_to_symbol[: self._registered_count])
                self._registered_tuple = reg_tuple
            self._impact_blocks.append(
                (
                    date_str,
                    None,
                    self._perm_values[: self._registered_count].copy(),
                    reg_tuple,
                )
            )
            return

        if self._perm_active_count == n_used:
            syms = self._idx_to_symbol[:n_used].copy()
            vals = self._perm_values[:n_used].copy()
        else:
            active_idx = np.flatnonzero(self._perm_active[:n_used])
            syms = [self._idx_to_symbol[int(i)] for i in active_idx]
            vals = self._perm_values[active_idx].copy()
        self._impact_blocks.append((date_str, syms, vals, None))

    def get_impact_history(self) -> pd.DataFrame:
        """
        Get the recorded impact history as a DataFrame.

        Returns
        -------
        pd.DataFrame
            The impact history with columns ['date', 'symbol', 'permanent_impact'].
        """
        blocks = self._impact_blocks
        if not blocks:
            return pd.DataFrame(columns=["date", "symbol", "permanent_impact"])

        first_syms = blocks[0][1]
        first_tuple = blocks[0][3]
        if first_syms is None and first_tuple is not None:
            n = len(first_tuple)
            all_same_dense = all(b[1] is None and b[3] is first_tuple for b in blocks)
            if all_same_dense:
                n_blocks = len(blocks)
                dates = list(
                    itertools.chain.from_iterable(
                        itertools.repeat(b[0], n) for b in blocks
                    )
                )
                symbols = list(first_tuple) * n_blocks
                vals = np.concatenate([b[2] for b in blocks])
                return pd.DataFrame(
                    {"date": dates, "symbol": symbols, "permanent_impact": vals}
                )

        dates: List[str] = []
        symbols_list: List[str] = []
        vals_parts: List[np.ndarray] = []

        for date_str, syms, vals, reg_tuple in blocks:
            if syms is None and reg_tuple is not None:
                dates.extend([date_str] * len(reg_tuple))
                symbols_list.extend(reg_tuple)
            else:
                dates.extend([date_str] * len(syms))
                symbols_list.extend(syms)
            vals_parts.append(vals)

        return pd.DataFrame(
            {
                "date": dates,
                "symbol": symbols_list,
                "permanent_impact": np.concatenate(vals_parts),
            }
        )

    def reset(self) -> None:
        """
        Reset the impact model state.
        """
        self._symbol_to_idx.clear()
        self._idx_to_symbol.clear()
        self._perm_values.fill(0.0)
        self._perm_active.fill(False)
        self._used_count = 0
        self._perm_active_count = 0
        self._registered_symbols = None
        self._registered_tuple = None
        self._registered_count = 0
        self._registered_dense = False
        self._impact_blocks: List[
            Tuple[str, Optional[List[str]], np.ndarray, Optional[Tuple[str, ...]]]
        ] = []
        self._reset_generation += 1

    def get_perm_state(self, symbol: str) -> float:
        """Get the permanent impact state for a given symbol."""
        idx = self._symbol_to_idx.get(symbol)
        if idx is None or not self._perm_active[idx]:
            return 0.0
        return float(self._perm_values[idx])

    def get_perm_state_array(self, symbols: list) -> np.ndarray:
        """Get the permanent impact state as an array for a list of symbols."""
        n = len(symbols)
        if (
            symbols is self._registered_symbols
            and self._registered_dense
            and n == self._registered_count
        ):
            if self._perm_active_count == 0:
                return np.zeros(n, dtype=np.float32)
            return self._perm_values[:n].astype(np.float32)

        out = np.zeros(n, dtype=np.float32)
        if self._perm_active_count == 0:
            return out
        to_idx = self._symbol_to_idx
        active = self._perm_active
        vals = self._perm_values
        for i, s in enumerate(symbols):
            idx = to_idx.get(s)
            if idx is not None and active[idx]:
                out[i] = vals[idx]
        return out


class SqrtImpactModel(ImpactModel):
    """
    Market impact model based on the empirically-supported square-root model of price impact.

    This model is a modern alternative to the original Almgren-Chriss model. The
    classic AC model assumes the permanent price impact is a linear function of the
    trading rate (leading to a quadratic cost), while temporary impact is linear.
    Instead, this implementation follows the "square-root law" of market impact,
    which has been extensively validated in empirical studies of market data.

    The total impact is proportional to the square root of the trade size, scaled by
    the asset's volatility. The cost is decomposed into a permanent component and a
    temporary (or "immediate") component.

    The total impact as a fraction of the price is given by:

        I(x) = Y * σ * sqrt(|x| / V)

    where:
    - x: trade size (number of shares)
    - V: total daily volume
    - σ: daily price volatility
    - Y: an empirical coefficient, typically around 0.6 for single stocks

    The permanent impact is a fraction of the total impact:

        ΔP = perm_fraction * I(x)

    The cost of the trade is calculated from the permanent and temporary components.

    Parameters
    ----------
    Y : float (default=0.6)
        Empirical square-root impact coefficient, typically 0.5–1.0.
    perm_fraction : float (default=0.25)
        Fraction of total impact assumed permanent, ~25% empirically.

    References
    ----------
    Gatheral, J. (2010). No-Dynamic-Arbitrage and Market Impact.
        *Quantitative Finance*, 10(7), 749-759.
    Tóth, B., Lempérière, Y., Deremble, C., de Lataillade, J., Kockelkoren, J., & Bouchaud, J. P. (2011).
        Anomalous Price Impact and the Critical Nature of Liquidity in Financial Markets.
        *Physical Review X*, 1(2), 021006.
    Almgren, R., & Chriss, N. (2001). Optimal execution of portfolio transactions.
        *Journal of Risk*, 3(2), 5-39. (For historical context on the original model)
    """

    _supports_vectorized_batch: bool = True

    def __init__(
        self,
        Y: float = 0.6,
        perm_fraction: float = 0.25,
        perm_half_life_days: float = 5.0,
    ) -> None:
        super().__init__(perm_half_life_days=perm_half_life_days)
        self.Y = Y
        self.perm_fraction = perm_fraction
        self._k = 2.0 / 3.0

    def __str__(self):
        return "Square-Root Law Impact Model"

    def __repr__(self):
        return f"SqrtImpactModel(Y={self.Y}, perm_fraction={self.perm_fraction}, perm_half_life_days={self.perm_half_life_days})"

    def apply_trade(
        self,
        trade_size: float,
        price: float,
        volatility: float,
        volume: float,
        symbol: str,
    ) -> TradeImpact:
        ts = float(trade_size)
        v = float(volume)
        if v <= 0.0 or ts == 0.0:
            return TradeImpact(cost=0.0, price_shift=0.0)

        p = float(price)
        vol = float(volatility)
        abs_ts = abs(ts)
        participation = abs_ts / v
        peak_frac = self.Y * vol * math.sqrt(participation)
        perm_frac = self.perm_fraction * peak_frac
        price_shift = (perm_frac * p) if ts > 0.0 else (-perm_frac * p)
        cost = (self._k * abs_ts * p) * peak_frac
        idx = self._get_or_create_slot(symbol)
        self._perm_values[idx] += price_shift
        if not self._perm_active[idx]:
            self._perm_active[idx] = True
            self._perm_active_count += 1
        return TradeImpact(cost=cost, price_shift=price_shift)

    def _compute_batch(
        self,
        ts: np.ndarray,
        prices: np.ndarray,
        volatilities: np.ndarray,
        volumes: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        n = ts.shape[0]
        if n == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy(), None

        if volumes.min() > 0.0 and np.all(ts != 0.0):
            abs_ts = np.abs(ts)
            peak_frac = (self.Y * volatilities) * np.sqrt(abs_ts / volumes)
            perm_frac = self.perm_fraction * peak_frac
            shifts = np.sign(ts) * perm_frac * prices
            costs = (self._k * abs_ts * prices) * peak_frac
            return costs, shifts, None

        valid = (volumes > 0.0) & (ts != 0.0)
        costs = np.zeros(n, dtype=np.float64)
        shifts = np.zeros(n, dtype=np.float64)
        if not valid.any():
            return costs, shifts, valid

        ts_v = ts[valid]
        abs_ts = np.abs(ts_v)
        p_v = prices[valid]
        sig_v = volatilities[valid]
        v_v = volumes[valid]

        peak_frac = (self.Y * sig_v) * np.sqrt(abs_ts / v_v)
        perm_frac = self.perm_fraction * peak_frac
        shifts[valid] = np.sign(ts_v) * perm_frac * p_v
        costs[valid] = (self._k * abs_ts * p_v) * peak_frac
        return costs, shifts, valid

    def preview_trades_batch(
        self,
        trade_sizes: np.ndarray,
        prices: np.ndarray,
        volatilities: np.ndarray,
        volumes: np.ndarray,
        symbols: Optional[Sequence[str]] = None,
        symbol_indices: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        ts = np.asarray(trade_sizes, dtype=np.float64)
        p = np.asarray(prices, dtype=np.float64)
        sig = np.asarray(volatilities, dtype=np.float64)
        v = np.asarray(volumes, dtype=np.float64)
        costs, shifts, _ = self._compute_batch(ts, p, sig, v)
        return costs, shifts

    def apply_trades_batch(
        self,
        trade_sizes: np.ndarray,
        prices: np.ndarray,
        volatilities: np.ndarray,
        volumes: np.ndarray,
        symbols: Optional[Sequence[str]] = None,
        symbol_indices: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        ts = np.asarray(trade_sizes, dtype=np.float64)
        p = np.asarray(prices, dtype=np.float64)
        sig = np.asarray(volatilities, dtype=np.float64)
        v = np.asarray(volumes, dtype=np.float64)
        costs, shifts, valid = self._compute_batch(ts, p, sig, v)
        if valid is None:
            if ts.size > 0:
                full_idx, unique = self._resolve_symbol_indices(
                    symbols, symbol_indices, ts.shape[0]
                )
                self._commit_perm_shifts(full_idx, shifts, unique)
        elif valid.any():
            full_idx, unique = self._resolve_symbol_indices(
                symbols, symbol_indices, ts.shape[0]
            )
            self._commit_perm_shifts(full_idx[valid], shifts[valid], unique)
        return costs, shifts

    def try_apply_trades_batch(
        self,
        trade_sizes: np.ndarray,
        prices: np.ndarray,
        volatilities: np.ndarray,
        volumes: np.ndarray,
        symbol_indices: np.ndarray,
        cash_limit: float,
    ) -> Tuple[bool, np.ndarray, np.ndarray]:
        ts = np.asarray(trade_sizes, dtype=np.float64)
        p = np.asarray(prices, dtype=np.float64)
        sig = np.asarray(volatilities, dtype=np.float64)
        v = np.asarray(volumes, dtype=np.float64)
        costs, shifts, valid = self._compute_batch(ts, p, sig, v)
        outlay = float(np.dot(ts, p) + costs.sum())
        if not (outlay <= cash_limit):
            return False, costs, shifts
        if ts.size > 0 and (valid is None or valid.any()):
            idx = np.asarray(symbol_indices, dtype=np.intp)
            self._ensure_capacity(int(idx.max()) + 1)
            self._commit_perm_shifts(
                idx if valid is None else idx[valid],
                shifts if valid is None else shifts[valid],
                self._indices_are_unique(idx),
            )
        return True, costs, shifts


class ACImpactModel(ImpactModel):
    """
    Classic Almgren-Chriss market impact model with full cost decomposition.

    This model captures both permanent and temporary market impact following
    the original Almgren-Chriss framework. Total execution cost is decomposed
    into three components:

    1. **Permanent Impact Cost** (quadratic in trade size):
       The price moves against you as you trade, creating a triangular cost:
           C_perm = 0.5 * α * σ * (x/V) * |x| * P

    2. **Temporary Impact Cost - Linear** (spread/fixed execution cost):
       Fixed cost per share representing bid-ask spread and execution fees:
           C_spread = ε * |x| * P

    3. **Temporary Impact Cost - Quadratic** (market depth depletion):
       Cost that grows with participation rate as you consume liquidity:
           C_depth = β * σ * (x/V) * |x| * P

    The permanent price shift affects future valuations:
        ΔP = α * σ * (x/V) * P

    Total cost:
        Cost = C_perm + C_spread + C_depth
             = [0.5 * α * σ * (x/V) + ε + β * σ * (x/V)] * |x| * P

    Parameters
    ----------
    alpha : float (default=1.0)
        Permanent impact coefficient. Scales the persistent price shift.
        Higher values = more price impact that doesn't revert.
    epsilon : float (default=0.0005)
        Linear temporary impact (half-spread) as a fraction of price.
        Default 5 bps represents typical S&P 500 half-spread.
        Set to 0 to disable spread costs.
    beta : float (default=1.0)
        Quadratic temporary impact coefficient. Scales the depth-depletion
        cost that grows with participation rate.

    Notes
    -----
    Default parameters are calibrated for S&P 500 / large-cap US equities:
    - ε = 5 bps (typical half-spread for liquid large-caps)
    - At 10% participation, 2% vol: ~35 bps permanent + depth, +5 bps spread

    The three-component model behaves as:
    - Small trades (1% ADV): spread cost dominates (~5 bps)
    - Medium trades (5% ADV): mixed (~15 bps spread+depth, ~10 bps perm)
    - Large trades (10% ADV): depth cost dominates (~25 bps depth, ~10 bps perm)

    For less liquid stocks, increase all three parameters.

    References
    ----------
    Almgren, R., & Chriss, N. (2001). Optimal execution of portfolio transactions.
        *Journal of Risk*, 3(2), 5-39.
    Almgren, R., Thum, C., Hauptmann, E., & Li, H. (2005). Direct estimation of
        equity market impact. *Risk*, 18(7), 58-62.
    """

    _supports_vectorized_batch: bool = True

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 1.0,
        epsilon: float = 0.0005,
        perm_half_life_days: float = 5.0,
    ) -> None:
        super().__init__(perm_half_life_days=perm_half_life_days)
        self.alpha = alpha
        self.beta = beta
        self.epsilon = epsilon

    def __str__(self):
        return "Almgren-Chriss Impact Model"

    def __repr__(self):
        return f"ACImpactModel(alpha={self.alpha}, beta={self.beta}, epsilon={self.epsilon}, perm_half_life_days={self.perm_half_life_days})"

    def apply_trade(
        self,
        trade_size: float,
        price: float,
        volatility: float,
        volume: float,
        symbol: str,
    ) -> TradeImpact:
        ts = float(trade_size)
        v = float(volume)
        if v <= 0.0 or ts == 0.0:
            return TradeImpact(cost=0.0, price_shift=0.0)

        p = float(price)
        vol = float(volatility)
        abs_ts = abs(ts)
        participation = abs_ts / v

        # 1. Permanent impact: price shift that persists
        eta = self.alpha * vol
        price_shift = eta * (ts / v) * p
        perm_cost = 0.5 * abs(price_shift) * abs_ts

        # 2. Linear temporary impact: spread/execution cost (fixed per share)
        notional = abs_ts * p
        spread_cost = self.epsilon * notional

        # 3. Quadratic temporary impact: depth depletion (grows with participation)
        gamma = self.beta * vol
        depth_cost = gamma * participation * notional

        total_cost = perm_cost + spread_cost + depth_cost
        idx = self._get_or_create_slot(symbol)
        self._perm_values[idx] += price_shift
        if not self._perm_active[idx]:
            self._perm_active[idx] = True
            self._perm_active_count += 1

        return TradeImpact(cost=total_cost, price_shift=price_shift)

    def _compute_batch(
        self,
        ts: np.ndarray,
        prices: np.ndarray,
        volatilities: np.ndarray,
        volumes: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        n = ts.shape[0]
        if n == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy(), None

        if volumes.min() > 0.0 and np.all(ts != 0.0):
            abs_ts = np.abs(ts)
            participation = abs_ts / volumes
            notional = abs_ts * prices
            shifts = np.sign(ts) * (
                (self.alpha * volatilities) * participation * prices
            )
            perm_cost = 0.5 * np.abs(shifts) * abs_ts
            spread_cost = self.epsilon * notional
            depth_cost = (self.beta * volatilities) * participation * notional
            costs = perm_cost + spread_cost + depth_cost
            return costs, shifts, None

        valid = (volumes > 0.0) & (ts != 0.0)
        costs = np.zeros(n, dtype=np.float64)
        shifts = np.zeros(n, dtype=np.float64)
        if not valid.any():
            return costs, shifts, valid

        ts_v = ts[valid]
        abs_ts = np.abs(ts_v)
        p_v = prices[valid]
        sig_v = volatilities[valid]
        v_v = volumes[valid]

        participation = abs_ts / v_v
        notional = abs_ts * p_v
        s_v = np.sign(ts_v) * ((self.alpha * sig_v) * participation * p_v)
        shifts[valid] = s_v
        perm_cost = 0.5 * np.abs(s_v) * abs_ts
        spread_cost = self.epsilon * notional
        depth_cost = (self.beta * sig_v) * participation * notional
        costs[valid] = perm_cost + spread_cost + depth_cost
        return costs, shifts, valid

    def preview_trades_batch(
        self,
        trade_sizes: np.ndarray,
        prices: np.ndarray,
        volatilities: np.ndarray,
        volumes: np.ndarray,
        symbols: Optional[Sequence[str]] = None,
        symbol_indices: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        ts = np.asarray(trade_sizes, dtype=np.float64)
        p = np.asarray(prices, dtype=np.float64)
        sig = np.asarray(volatilities, dtype=np.float64)
        v = np.asarray(volumes, dtype=np.float64)
        costs, shifts, _ = self._compute_batch(ts, p, sig, v)
        return costs, shifts

    def apply_trades_batch(
        self,
        trade_sizes: np.ndarray,
        prices: np.ndarray,
        volatilities: np.ndarray,
        volumes: np.ndarray,
        symbols: Optional[Sequence[str]] = None,
        symbol_indices: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        ts = np.asarray(trade_sizes, dtype=np.float64)
        p = np.asarray(prices, dtype=np.float64)
        sig = np.asarray(volatilities, dtype=np.float64)
        v = np.asarray(volumes, dtype=np.float64)
        costs, shifts, valid = self._compute_batch(ts, p, sig, v)
        if valid is None:
            if ts.size > 0:
                full_idx, unique = self._resolve_symbol_indices(
                    symbols, symbol_indices, ts.shape[0]
                )
                self._commit_perm_shifts(full_idx, shifts, unique)
        elif valid.any():
            full_idx, unique = self._resolve_symbol_indices(
                symbols, symbol_indices, ts.shape[0]
            )
            self._commit_perm_shifts(full_idx[valid], shifts[valid], unique)
        return costs, shifts

    def try_apply_trades_batch(
        self,
        trade_sizes: np.ndarray,
        prices: np.ndarray,
        volatilities: np.ndarray,
        volumes: np.ndarray,
        symbol_indices: np.ndarray,
        cash_limit: float,
    ) -> Tuple[bool, np.ndarray, np.ndarray]:
        ts = np.asarray(trade_sizes, dtype=np.float64)
        p = np.asarray(prices, dtype=np.float64)
        sig = np.asarray(volatilities, dtype=np.float64)
        v = np.asarray(volumes, dtype=np.float64)
        costs, shifts, valid = self._compute_batch(ts, p, sig, v)
        outlay = float(np.dot(ts, p) + costs.sum())
        if not (outlay <= cash_limit):
            return False, costs, shifts
        if ts.size > 0 and (valid is None or valid.any()):
            idx = np.asarray(symbol_indices, dtype=np.intp)
            self._ensure_capacity(int(idx.max()) + 1)
            self._commit_perm_shifts(
                idx if valid is None else idx[valid],
                shifts if valid is None else shifts[valid],
                self._indices_are_unique(idx),
            )
        return True, costs, shifts


class OWImpactModel(ImpactModel):
    """
    Obizhaeva–Wang market impact model with transient decay.

    This model extends the basic impact framework by adding a transient component
    that captures the temporary price displacement from past trades, which decays
    exponentially as the limit order book (LOB) resilience restores liquidity.

    The model decomposes impact into three components:

    1. **Permanent Impact**: A fraction of each trade's impact that persists indefinitely.
       ΔP_perm = perm_fraction * I(x) * sign(x) * P
       where I(x) = Y * σ * sqrt(|x|/V) is the total instantaneous impact.

    2. **Temporary Impact**: The immediate cost of crossing the spread and walking
       the book, which does not persist.
       C_temp = (1 - perm_fraction) * I(x) * |x| * P

    3. **Transient Impact**: A decaying memory of past trades' impact on liquidity.
       The transient state S_t evolves as:
           S_t = S_{t-1} * exp(-κ) + I(x_t)
       The transient cost is: C_trans = S_{t-1} * |x_t| * P
       This captures that trading into a recently-depleted order book is more expensive.

    Parameters
    ----------
    Y : float (default=0.6)
        Square-root impact coefficient. Empirically validated range: 0.5–1.0.
    perm_fraction : float (default=0.25)
        Fraction of instantaneous impact that becomes permanent (~25% empirically).
    half_life_days : float (default=0.08)
        Half-life of transient impact in trading days. Default ~30 minutes
        (30/390 ≈ 0.077 days). Typical range: 15–60 minutes for liquid stocks.

    Notes
    -----
    The half-life parameter controls LOB resilience speed:
    - Liquid large-caps: ~15-30 min (half_life_days ≈ 0.04-0.08)
    - Mid-caps: ~30-60 min (half_life_days ≈ 0.08-0.15)
    - Small-caps/illiquid: can be hours (half_life_days ≈ 0.25-1.0)

    For daily trading (one trade per day), transient effects largely wash out
    overnight. Set half_life_days < 0.5 for realistic daily simulation.

    References
    ----------
    Obizhaeva, A. & Wang, J. (2013). Optimal trading strategy and supply/demand
        dynamics. Journal of Financial Markets, 16(1), 1–32.
    Gatheral, J. & Schied, A. (2013). Dynamical Models of Market Impact and
        Algorithms for Order Execution. Handbook on Systemic Risk, pp. 579–599.
    """

    _supports_vectorized_batch: bool = True

    def __init__(
        self,
        Y: float = 0.6,
        perm_fraction: float = 0.25,
        half_life_days: float = 0.08,
        perm_half_life_days: float = 5.0,
    ):
        self.Y = Y
        self.perm_fraction = perm_fraction
        self.half_life_days = half_life_days
        # Decay rate: κ such that exp(-κ) = 0.5 after half_life_days
        self.kappa = np.log(2) / half_life_days if half_life_days > 0 else np.inf
        self._cached_kappa: float = float(self.kappa)
        self._transient_decay: float = (
            0.0 if math.isinf(self._cached_kappa) else math.exp(-self._cached_kappa)
        )
        super().__init__(perm_half_life_days=perm_half_life_days)

    def _init_storage(self) -> None:
        super()._init_storage()
        cap = self._DEFAULT_CAPACITY
        self._transient_values: np.ndarray = np.zeros(cap, dtype=np.float64)
        self._transient_active: np.ndarray = np.zeros(cap, dtype=bool)
        self._transient_active_count: int = 0
        self._transient_state_view = _StateArrayView(
            self,
            "_transient_values",
            "_transient_active",
            "_transient_active_count",
        )

    @property
    def _transient_states(self) -> _StateArrayView:
        return self._transient_state_view

    @_transient_states.setter
    def _transient_states(self, value: dict) -> None:
        self._transient_values.fill(0.0)
        self._transient_active.fill(False)
        self._transient_active_count = 0
        if isinstance(value, dict):
            for sym, val in value.items():
                self._transient_state_view[sym] = val

    def _resize_buffers(self, new_cap: int) -> None:
        super()._resize_buffers(new_cap)
        new_trans = np.zeros(new_cap, dtype=np.float64)
        new_trans[: self._used_count] = self._transient_values[: self._used_count]
        self._transient_values = new_trans

        new_tactive = np.zeros(new_cap, dtype=bool)
        new_tactive[: self._used_count] = self._transient_active[: self._used_count]
        self._transient_active = new_tactive

    def _get_transient_decay(self) -> float:
        kappa = float(self.kappa)
        if kappa != self._cached_kappa:
            self._cached_kappa = kappa
            self._transient_decay = 0.0 if math.isinf(kappa) else math.exp(-kappa)
        return self._transient_decay

    def __str__(self):
        return "Obizhaeva-Wang Impact Model"

    def __repr__(self):
        return f"OWImpactModel(Y={self.Y}, perm_fraction={self.perm_fraction}, half_life_days={self.half_life_days}, perm_half_life_days={self.perm_half_life_days})"

    def reset(self) -> None:
        """Reset both permanent and transient state."""
        super().reset()
        self._transient_values.fill(0.0)
        self._transient_active.fill(False)
        self._transient_active_count = 0

    def apply_trade(
        self,
        trade_size: float,
        price: float,
        volatility: float,
        volume: float,
        symbol: str,
    ) -> TradeImpact:
        """
        Execute a trade and compute cost and permanent price shift.

        The transient state decays by exp(-κ) per time step (assumed to be 1 day).
        If trading intraday, adjust half_life_days accordingly.
        """
        ts = float(trade_size)
        v = float(volume)
        if v <= 0.0 or ts == 0.0:
            return TradeImpact(cost=0.0, price_shift=0.0)

        p = float(price)
        vol = float(volatility)
        abs_ts = abs(ts)
        participation = abs_ts / v

        # Instantaneous impact fraction: I(x) = Y * σ * sqrt(participation)
        instant_impact_frac = self.Y * vol * math.sqrt(participation)

        # 1. Permanent impact (persists forever)
        perm_frac = self.perm_fraction * instant_impact_frac
        price_shift = (perm_frac * p) if ts > 0.0 else (-perm_frac * p)
        perm_cost = 0.5 * abs(price_shift) * abs_ts

        # 2. Temporary impact (immediate, non-persistent)
        notional = abs_ts * p
        temp_frac = (1.0 - self.perm_fraction) * instant_impact_frac
        temp_cost = temp_frac * notional

        # 3. Transient impact from past trades (decayed)
        decay = self._get_transient_decay()
        idx = self._get_or_create_slot(symbol)
        prev_transient = self._transient_values[idx] * decay
        trans_cost = prev_transient * notional

        self._transient_values[idx] = prev_transient + instant_impact_frac
        if not self._transient_active[idx]:
            self._transient_active[idx] = True
            self._transient_active_count += 1

        # Total cost
        total_cost = perm_cost + temp_cost + trans_cost
        self._perm_values[idx] += price_shift
        if not self._perm_active[idx]:
            self._perm_active[idx] = True
            self._perm_active_count += 1

        return TradeImpact(cost=total_cost, price_shift=price_shift)

    def _compute_batch(
        self,
        ts: np.ndarray,
        prices: np.ndarray,
        volatilities: np.ndarray,
        volumes: np.ndarray,
        idx: Optional[np.ndarray],
        unique: bool = True,
        ensure_capacity: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        n = ts.shape[0]
        if n == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy(), None, None

        if volumes.min() > 0.0 and np.all(ts != 0.0):
            abs_ts = np.abs(ts)
            instant_impact_frac = (self.Y * volatilities) * np.sqrt(abs_ts / volumes)
            perm_frac = self.perm_fraction * instant_impact_frac
            shifts = np.sign(ts) * perm_frac * prices

            notional = abs_ts * prices
            perm_cost = 0.5 * np.abs(shifts) * abs_ts
            temp_cost = ((1.0 - self.perm_fraction) * instant_impact_frac) * notional

            if idx is not None:
                if ensure_capacity and idx.size > 0:
                    self._ensure_capacity(int(idx.max()) + 1)
                decay = self._get_transient_decay()
                if unique:
                    if ensure_capacity:
                        prev_transient = self._transient_values[idx] * decay
                    else:
                        prev_transient = np.where(
                            idx >= 0,
                            self._transient_values[np.maximum(idx, 0)] * decay,
                            0.0,
                        )
                    trans_cost = prev_transient * notional
                    next_transient = prev_transient + instant_impact_frac
                    costs = perm_cost + temp_cost + trans_cost
                else:
                    costs = perm_cost + temp_cost
                    next_transient = np.empty(n, dtype=np.float64)
                    t_vals = self._transient_values
                    sim_tr: Dict[int, float] = {}
                    for k in range(n):
                        slot = int(idx[k])
                        if slot in sim_tr:
                            prev_t = sim_tr[slot] * decay
                        else:
                            prev_t = 0.0 if slot < 0 else float(t_vals[slot]) * decay
                        costs[k] += prev_t * notional[k]
                        next_t = prev_t + float(instant_impact_frac[k])
                        sim_tr[slot] = next_t
                        next_transient[k] = next_t
            else:
                costs = perm_cost + temp_cost
                next_transient = None
            return costs, shifts, None, next_transient

        valid = (volumes > 0.0) & (ts != 0.0)
        costs = np.zeros(n, dtype=np.float64)
        shifts = np.zeros(n, dtype=np.float64)
        if not valid.any():
            return costs, shifts, valid, None

        ts_v = ts[valid]
        abs_ts = np.abs(ts_v)
        p_v = prices[valid]
        sig_v = volatilities[valid]
        v_v = volumes[valid]

        instant_impact_frac = (self.Y * sig_v) * np.sqrt(abs_ts / v_v)
        perm_frac = self.perm_fraction * instant_impact_frac
        shifts[valid] = np.sign(ts_v) * perm_frac * p_v

        notional = abs_ts * p_v
        perm_cost = 0.5 * np.abs(shifts[valid]) * abs_ts
        temp_cost = ((1.0 - self.perm_fraction) * instant_impact_frac) * notional
        costs[valid] = perm_cost + temp_cost

        next_transient: Optional[np.ndarray] = None
        if idx is not None:
            if ensure_capacity and idx.size > 0:
                self._ensure_capacity(int(idx.max()) + 1)
            decay = self._get_transient_decay()
            if unique:
                if ensure_capacity:
                    prev_transient = self._transient_values[idx[valid]] * decay
                else:
                    idx_v = idx[valid]
                    prev_transient = np.where(
                        idx_v >= 0,
                        self._transient_values[np.maximum(idx_v, 0)] * decay,
                        0.0,
                    )
                trans_cost = prev_transient * notional
                next_transient = prev_transient + instant_impact_frac
                costs[valid] += trans_cost
            else:
                next_transient = np.empty(ts_v.shape[0], dtype=np.float64)
                t_vals = self._transient_values
                sim_tr = {}
                valid_positions = np.flatnonzero(valid)
                for j, k in enumerate(valid_positions):
                    slot = int(idx[k])
                    if slot in sim_tr:
                        prev_t = sim_tr[slot] * decay
                    else:
                        prev_t = 0.0 if slot < 0 else float(t_vals[slot]) * decay
                    costs[k] += prev_t * notional[j]
                    next_t = prev_t + float(instant_impact_frac[j])
                    sim_tr[slot] = next_t
                    next_transient[j] = next_t
        return costs, shifts, valid, next_transient

    def _commit_ow_batch(
        self,
        idx: np.ndarray,
        shifts: np.ndarray,
        next_transient: Optional[np.ndarray],
        valid: Optional[np.ndarray],
        unique: bool,
    ) -> None:
        if idx.size == 0:
            return
        if valid is None:
            v_idx = idx
            v_shifts = shifts
        else:
            if not valid.any():
                return
            v_idx = idx[valid]
            v_shifts = shifts[valid]
        self._commit_perm_shifts(v_idx, v_shifts, unique)
        if next_transient is not None:
            if unique:
                self._transient_values[v_idx] = next_transient
                newly_t = ~self._transient_active[v_idx]
                if newly_t.any():
                    self._transient_active[v_idx] = True
                    self._transient_active_count += int(newly_t.sum())
            else:
                for k, slot in enumerate(v_idx):
                    s_int = int(slot)
                    self._transient_values[s_int] = next_transient[k]
                    if not self._transient_active[s_int]:
                        self._transient_active[s_int] = True
                        self._transient_active_count += 1

    def preview_trades_batch(
        self,
        trade_sizes: np.ndarray,
        prices: np.ndarray,
        volatilities: np.ndarray,
        volumes: np.ndarray,
        symbols: Optional[Sequence[str]] = None,
        symbol_indices: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        ts = np.asarray(trade_sizes, dtype=np.float64)
        p = np.asarray(prices, dtype=np.float64)
        sig = np.asarray(volatilities, dtype=np.float64)
        v = np.asarray(volumes, dtype=np.float64)
        idx, unique = self._resolve_symbol_indices(
            symbols, symbol_indices, ts.shape[0], create_missing=False
        )
        costs, shifts, _, _ = self._compute_batch(
            ts, p, sig, v, idx, unique=unique, ensure_capacity=False
        )
        return costs, shifts

    def apply_trades_batch(
        self,
        trade_sizes: np.ndarray,
        prices: np.ndarray,
        volatilities: np.ndarray,
        volumes: np.ndarray,
        symbols: Optional[Sequence[str]] = None,
        symbol_indices: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        ts = np.asarray(trade_sizes, dtype=np.float64)
        p = np.asarray(prices, dtype=np.float64)
        sig = np.asarray(volatilities, dtype=np.float64)
        v = np.asarray(volumes, dtype=np.float64)
        full_idx, unique = self._resolve_symbol_indices(
            symbols, symbol_indices, ts.shape[0], create_missing=True
        )
        costs, shifts, valid, next_transient = self._compute_batch(
            ts, p, sig, v, full_idx, unique=unique, ensure_capacity=True
        )
        if valid is None or valid.any():
            self._commit_ow_batch(full_idx, shifts, next_transient, valid, unique)
        return costs, shifts

    def try_apply_trades_batch(
        self,
        trade_sizes: np.ndarray,
        prices: np.ndarray,
        volatilities: np.ndarray,
        volumes: np.ndarray,
        symbol_indices: np.ndarray,
        cash_limit: float,
    ) -> Tuple[bool, np.ndarray, np.ndarray]:
        ts = np.asarray(trade_sizes, dtype=np.float64)
        p = np.asarray(prices, dtype=np.float64)
        sig = np.asarray(volatilities, dtype=np.float64)
        v = np.asarray(volumes, dtype=np.float64)
        idx = np.asarray(symbol_indices, dtype=np.intp)
        unique = self._indices_are_unique(idx)
        costs, shifts, valid, next_transient = self._compute_batch(
            ts, p, sig, v, idx, unique=unique, ensure_capacity=True
        )
        outlay = float(np.dot(ts, p) + costs.sum())
        if not (outlay <= cash_limit):
            return False, costs, shifts
        if valid is None or valid.any():
            self._commit_ow_batch(idx, shifts, next_transient, valid, unique)
        return True, costs, shifts


class BaselineImpactModel(ImpactModel):
    """
    A simple baseline impact model that charges a fixed 10 basis point fee.

    This model provides a non-zero cost baseline to compare against more
    sophisticated models like Almgren-Chriss. It assumes a fixed transaction
    cost of 0.10% of the trade's notional value and no permanent impact.
    """

    _supports_vectorized_batch: bool = True

    def __init__(self, basis_points=10, perm_half_life_days: float = 5.0):
        super().__init__(perm_half_life_days=perm_half_life_days)
        self.basis_points = basis_points
        self.fee_rate = basis_points / 10000  # Convert bps to a rate

    def __str__(self):
        return "Baseline Impact Model"

    def __repr__(self):
        return f"BaselineImpactModel(basis_points={self.basis_points})"

    def apply_trade(
        self,
        trade_size: float,
        price: float,
        volatility: float,  # Unused, for interface compatibility
        volume: float,  # Unused, for interface compatibility
        symbol: str,
    ) -> TradeImpact:
        """
        Calculates a fixed cost based on trade size and price.

        Parameters
        ----------
        trade_size : float
            Number of shares traded.
        price : float
            Price per share.

        Returns
        -------
        TradeImpact
            cost : notional cost of the trade (10 bps of total value)
            price_shift : permanent mid-price shift (always 0 for this model)
        """
        cost = self.fee_rate * abs(float(trade_size)) * float(price)

        # No permanent impact in the baseline model
        price_shift = 0.0

        return TradeImpact(cost=cost, price_shift=price_shift)

    def _compute_batch(
        self,
        ts: np.ndarray,
        prices: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        costs = (self.fee_rate * np.abs(ts)) * prices
        shifts = np.zeros_like(costs)
        return costs, shifts

    def preview_trades_batch(
        self,
        trade_sizes: np.ndarray,
        prices: np.ndarray,
        volatilities: np.ndarray,
        volumes: np.ndarray,
        symbols: Optional[Sequence[str]] = None,
        symbol_indices: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        ts = np.asarray(trade_sizes, dtype=np.float64)
        p = np.asarray(prices, dtype=np.float64)
        return self._compute_batch(ts, p)

    def apply_trades_batch(
        self,
        trade_sizes: np.ndarray,
        prices: np.ndarray,
        volatilities: np.ndarray,
        volumes: np.ndarray,
        symbols: Optional[Sequence[str]] = None,
        symbol_indices: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        ts = np.asarray(trade_sizes, dtype=np.float64)
        p = np.asarray(prices, dtype=np.float64)
        return self._compute_batch(ts, p)

    def try_apply_trades_batch(
        self,
        trade_sizes: np.ndarray,
        prices: np.ndarray,
        volatilities: np.ndarray,
        volumes: np.ndarray,
        symbol_indices: np.ndarray,
        cash_limit: float,
    ) -> Tuple[bool, np.ndarray, np.ndarray]:
        ts = np.asarray(trade_sizes, dtype=np.float64)
        p = np.asarray(prices, dtype=np.float64)
        costs, shifts = self._compute_batch(ts, p)
        outlay = float(np.dot(ts, p) + costs.sum())
        if not (outlay <= cash_limit):
            return False, costs, shifts
        return True, costs, shifts
