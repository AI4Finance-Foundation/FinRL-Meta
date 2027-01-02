from __future__ import annotations

import datetime as dt
import json
import os
import urllib
import zipfile
from datetime import date
from pathlib import Path
from typing import Dict
from typing import List
from typing import Optional

import numpy as np
import pandas as pd
import requests

try:
    import pytz
except ImportError:  # pragma: no cover
    pytz = None

try:
    from dateutil import tz as _dateutil_tz
except ImportError:  # pragma: no cover
    _dateutil_tz = None

from meta.config import BINANCE_BASE_URL
from meta.config import TIME_ZONE_BERLIN
from meta.config import TIME_ZONE_JAKARTA
from meta.config import TIME_ZONE_PARIS
from meta.config import TIME_ZONE_SELFDEFINED
from meta.config import TIME_ZONE_SHANGHAI
from meta.config import TIME_ZONE_USEASTERN
from meta.config import USE_TIME_ZONE_SELFDEFINED
from meta.data_processors._base import _Base
from meta.data_processors._base import check_date

_OHLCV_COLUMNS = [
    "time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "adjusted_close",
]

_CLEAN_COLUMNS = [
    "tic",
    "time",
    "open",
    "high",
    "low",
    "close",
    "adjusted_close",
    "volume",
]

_NUMERIC_COLUMNS = ["open", "high", "low", "close", "volume"]

_AGG_TRADES_COLUMNS = [
    "AggregatetradeId",
    "Price",
    "volume",
    "FirsttradeId",
    "LasttradeId",
    "time",
    "buyerWasMaker",
    "tradeWasBestPriceMatch",
]

_INTERVAL_SECONDS: Dict[str, int] = {
    "1s": 1,
    "1m": 60,
    "3m": 180,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "2h": 7200,
    "4h": 14400,
    "6h": 21600,
    "8h": 28800,
    "12h": 43200,
    "1d": 86400,
    "3d": 259200,
    "1w": 604800,
    "1M": 2592000,
}


def _interval_timedelta(interval: Optional[str]) -> dt.timedelta:
    if interval and interval in _INTERVAL_SECONDS:
        return dt.timedelta(seconds=_INTERVAL_SECONDS[interval])
    return dt.timedelta(days=1)


def _series_to_finite_f64(series: pd.Series) -> np.ndarray:
    """Convert numeric, string, or pandas nullable Float64/Int64 Series with pd.NA to finite float64."""
    if series.dtype == np.float64:
        arr = series.to_numpy(dtype=np.float64, copy=False)
        if np.isfinite(arr).all():
            return arr
        return np.where(np.isfinite(arr), arr, np.nan)
    arr = pd.to_numeric(series, errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan, copy=False
    )
    return np.where(np.isfinite(arr), arr, np.nan)


def _resolve_local_tz():
    """Resolve the local system timezone, respecting TZ and /etc/localtime."""
    if "TZ" in os.environ:
        tz_name = os.environ["TZ"].lstrip(":").strip()
        if not tz_name:
            return dt.timezone.utc
        if pytz is not None:
            try:
                return pytz.timezone(tz_name)
            except Exception:
                pass
        if _dateutil_tz is not None:
            resolved = _dateutil_tz.gettz(tz_name)
            if resolved is not None:
                return resolved
    if os.path.islink("/etc/localtime"):
        target = os.readlink("/etc/localtime")
        if "zoneinfo/" in target:
            zi_name = target.split("zoneinfo/", 1)[1]
            if pytz is not None:
                try:
                    return pytz.timezone(zi_name)
                except Exception:
                    pass
            if _dateutil_tz is not None:
                resolved = _dateutil_tz.gettz(zi_name)
                if resolved is not None:
                    return resolved
    if _dateutil_tz is not None:
        return _dateutil_tz.tzlocal()
    return dt.datetime.now().astimezone().tzinfo


def _is_fixed_offset_tz(tz_obj) -> bool:
    if isinstance(tz_obj, dt.timezone):
        return True
    if tz_obj is None:
        return False
    name = str(tz_obj)
    return name in ("UTC", "Etc/UTC", "GMT", "Etc/GMT")


def _utc_ns_to_local_datetime_index(ts_ns: np.ndarray, tz=None) -> pd.DatetimeIndex:
    """Convert UTC epoch nanoseconds to naive local DatetimeIndex matching datetime.fromtimestamp."""
    if ts_ns.size == 0:
        return pd.DatetimeIndex([])
    target_tz = _resolve_local_tz() if tz is None else tz
    # Restrict the constant-offset fast path strictly to genuinely fixed-offset zones
    # (e.g. UTC or stdlib datetime.timezone) so DST-spanning ranges are never shifted.
    if target_tz is dt.timezone.utc or str(target_tz) in ("UTC", "Etc/UTC"):
        return pd.DatetimeIndex(ts_ns.view("datetime64[ns]"))
    if isinstance(target_tz, dt.timezone):
        offset = target_tz.utcoffset(None)
        offset_ns = int(offset.total_seconds()) * 1_000_000_000 if offset else 0
        ts_arr = np.ascontiguousarray(ts_ns, dtype=np.int64)
        if offset_ns == 0:
            return pd.DatetimeIndex(ts_arr.view("datetime64[ns]"))
        inat = np.iinfo(np.int64).min
        valid = ts_arr != inat
        if valid.all():
            return pd.DatetimeIndex((ts_arr + offset_ns).view("datetime64[ns]"))
        out = np.empty(ts_arr.shape[0], dtype="datetime64[ns]")
        out[valid] = (ts_arr[valid] + offset_ns).view("datetime64[ns]")
        out[~valid] = np.datetime64("NaT", "ns")
        return pd.DatetimeIndex(out)
    return (
        pd.DatetimeIndex(
            np.ascontiguousarray(ts_ns, dtype=np.int64).view("datetime64[ns]"),
            tz="UTC",
        )
        .tz_convert(target_tz)
        .tz_localize(None)
    )


def _local_datetimes_to_utc_ns(dt_col, tz=None) -> np.ndarray:
    """Convert naive local (or tz-aware) datetimes to UTC epoch nanoseconds."""
    dt_idx = pd.DatetimeIndex(dt_col)
    if dt_idx.tz is None:
        target_tz = _resolve_local_tz() if tz is None else tz
        try:
            dt_idx = dt_idx.tz_localize(
                target_tz, ambiguous="infer", nonexistent="shift_forward"
            )
        except Exception:
            dt_idx = dt_idx.tz_localize(
                target_tz, ambiguous=True, nonexistent="shift_forward"
            )
    return (
        dt_idx.tz_convert("UTC")
        .tz_localize(None)
        .to_numpy(dtype="datetime64[ns]")
        .view("int64")
    )


class Binance(_Base):
    def __init__(
        self,
        data_source: str,
        start_date: str,
        end_date: str,
        time_interval: str,
        **kwargs,
    ):
        if time_interval == "1D":
            raise ValueError("Please use the time_interval 1d instead of 1D")
        if time_interval == "1d":
            check_date(start_date)
            check_date(end_date)
        super().__init__(data_source, start_date, end_date, time_interval, **kwargs)
        self.url = "https://api.binance.com/api/v3/klines"
        self.time_diff: Optional[dt.timedelta] = None

    # main functions
    def download_data(
        self, ticker_list: List[str], save_path: str = "./data/dataset.csv"
    ):
        startTime = dt.datetime.strptime(self.start_date, "%Y-%m-%d")
        endTime = dt.datetime.strptime(self.end_date, "%Y-%m-%d")

        self.start_time = self.stringify_dates(startTime)
        self.end_time = self.stringify_dates(endTime)
        self.interval = self.time_interval
        self.limit = 1440

        # 1s for now, will add support for variable time and variable tick soon
        if self.time_interval == "1s":
            # as per https://binance-docs.github.io/apidocs/spot/en/#compressed-aggregate-trades-list
            self.limit = 1000
            final_df = self.fetch_n_combine(self.start_date, self.end_date, ticker_list)
            self.dataframe = (
                self.clean_data(final_df)
                if not final_df.empty
                else pd.DataFrame(columns=_CLEAN_COLUMNS)
            )
        else:
            use_fast_path = (
                type(self).dataframe_with_limit is Binance.dataframe_with_limit
                and "dataframe_with_limit" not in self.__dict__
            )
            if use_fast_path:
                ts_parts: List[np.ndarray] = []
                val_parts: List[np.ndarray] = []
                symbols_kept: List[str] = []
                lengths: List[int] = []
                for symbol in ticker_list:
                    ts_ns, vals = self._fetch_symbol_arrays_utc(
                        symbol, deduplicate=True
                    )
                    if ts_ns.size <= 1:
                        continue
                    # Preserve master's iloc[:-1] after per-symbol deduplication
                    ts_parts.append(ts_ns[:-1])
                    val_parts.append(vals[:-1])
                    symbols_kept.append(symbol)
                    lengths.append(ts_ns.size - 1)
                if ts_parts:
                    all_ts = np.concatenate(ts_parts)
                    all_vals = np.concatenate(val_parts, axis=0)
                    ts_parts.clear()
                    val_parts.clear()

                    tic_arr = np.empty(all_ts.size, dtype=object)
                    offset = 0
                    for sym, length in zip(symbols_kept, lengths):
                        tic_arr[offset : offset + length] = sym
                        offset += length

                    # Filter non-finite OHLCV rows on compact numeric arrays before stringifying timestamps
                    finite_mask = np.all(np.isfinite(all_vals), axis=1)
                    if not finite_mask.all():
                        all_ts = all_ts[finite_mask]
                        all_vals = all_vals[finite_mask]
                        tic_arr = tic_arr[finite_mask]

                    if all_ts.size > 0:
                        # Sort on (ts_ns, tic) if needed, and always deduplicate keeping last
                        if all_ts.size > 1:
                            is_sorted = bool(
                                np.all(
                                    (all_ts[1:] > all_ts[:-1])
                                    | (
                                        (all_ts[1:] == all_ts[:-1])
                                        & (tic_arr[1:] >= tic_arr[:-1])
                                    )
                                )
                            )
                            if not is_sorted:
                                order = np.lexsort((tic_arr, all_ts))
                                all_ts = all_ts[order]
                                all_vals = all_vals[order]
                                tic_arr = tic_arr[order]
                            keep = np.empty(all_ts.size, dtype=bool)
                            keep[:-1] = (all_ts[1:] != all_ts[:-1]) | (
                                tic_arr[1:] != tic_arr[:-1]
                            )
                            keep[-1] = True
                            if not keep.all():
                                all_ts = all_ts[keep]
                                all_vals = all_vals[keep]
                                tic_arr = tic_arr[keep]

                        time_vals = _utc_ns_to_local_datetime_index(all_ts).strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )
                        self.dataframe = pd.DataFrame(
                            {
                                "tic": tic_arr,
                                "time": time_vals,
                                "open": all_vals[:, 0],
                                "high": all_vals[:, 1],
                                "low": all_vals[:, 2],
                                "close": all_vals[:, 3],
                                "adjusted_close": all_vals[:, 4],
                                "volume": all_vals[:, 5],
                            },
                            copy=False,
                        )
                    else:
                        self.dataframe = pd.DataFrame(columns=_CLEAN_COLUMNS)
                else:
                    self.dataframe = pd.DataFrame(columns=_CLEAN_COLUMNS)
            else:
                frames: List[pd.DataFrame] = []
                symbols_kept = []
                lengths = []
                for symbol in ticker_list:
                    hist_data = self.dataframe_with_limit(symbol=symbol)
                    if hist_data is None or len(hist_data) <= 1:
                        continue
                    trimmed = hist_data.iloc[:-1]
                    frames.append(trimmed)
                    symbols_kept.append(symbol)
                    lengths.append(len(trimmed))
                if frames:
                    final_df = pd.concat(
                        frames, axis=0, join="outer", ignore_index=True
                    )
                    frames.clear()
                    final_df["tic"] = np.repeat(symbols_kept, lengths)
                    self.dataframe = self.clean_data(final_df, copy=False)
                else:
                    self.dataframe = pd.DataFrame(columns=_CLEAN_COLUMNS)

        self.save_data(save_path)

        print(
            f"Download complete! Dataset saved to {save_path}. \nShape of DataFrame: {self.dataframe.shape}"
        )

    def clean_data(
        self, df: Optional[pd.DataFrame] = None, copy: bool = True
    ) -> pd.DataFrame:
        """Vectorized OHLCV cleaning, timestamp normalization, sorting, and deduplication."""
        target = self.dataframe if df is None else df
        if target is None or target.empty:
            cleaned = pd.DataFrame(columns=_CLEAN_COLUMNS)
            self.dataframe = cleaned
            return cleaned

        cleaned = target.copy() if copy else target
        if "time" not in cleaned.columns:
            if "date" in cleaned.columns:
                cleaned.rename(columns={"date": "time"}, inplace=True)
            elif "datetime" in cleaned.columns:
                cleaned.rename(columns={"datetime": "time"}, inplace=True)
            elif isinstance(cleaned.index, pd.DatetimeIndex):
                idx_name = cleaned.index.name or "index"
                cleaned.reset_index(inplace=True)
                cleaned.rename(columns={idx_name: "time"}, inplace=True)

        for col in _NUMERIC_COLUMNS:
            if col in cleaned.columns:
                cleaned[col] = _series_to_finite_f64(cleaned[col])

        if "adjusted_close" not in cleaned.columns:
            if "close" in cleaned.columns:
                cleaned["adjusted_close"] = cleaned["close"]
        elif "close" in cleaned.columns:
            adj = _series_to_finite_f64(cleaned["adjusted_close"])
            cleaned["adjusted_close"] = np.where(np.isnan(adj), cleaned["close"], adj)

        required = [c for c in _CLEAN_COLUMNS if c in cleaned.columns]
        if cleaned[required].isna().any().any():
            cleaned = cleaned.dropna(subset=required)
        if cleaned.empty:
            cleaned = pd.DataFrame(columns=_CLEAN_COLUMNS)
            self.dataframe = cleaned
            return cleaned

        sort_cols = [c for c in ("time", "tic") if c in cleaned.columns]
        if sort_cols:
            cleaned.sort_values(by=sort_cols, inplace=True, kind="mergesort")
            if cleaned.duplicated(subset=sort_cols).any():
                cleaned.drop_duplicates(subset=sort_cols, keep="last", inplace=True)

        present_clean = [c for c in _CLEAN_COLUMNS if c in cleaned.columns]
        if list(cleaned.columns) != present_clean:
            cleaned = cleaned[present_clean]
        cleaned.reset_index(drop=True, inplace=True)
        self.dataframe = cleaned
        return cleaned

    def add_technical_indicator(
        self,
        tech_indicator_list: List[str],
        select_stockstats_talib: int = 0,
        drop_na_timesteps: int = 1,
    ):
        """Vectorized per-ticker technical indicator computation without O(M^2) merges."""
        if self.dataframe is None or self.dataframe.empty or not tech_indicator_list:
            return self.dataframe

        import stockstats

        if "date" in self.dataframe.columns and "time" not in self.dataframe.columns:
            self.dataframe.rename(columns={"date": "time"}, inplace=True)

        sort_cols = [c for c in ("time", "tic") if c in self.dataframe.columns]
        df = self.dataframe.reset_index(drop=True)
        if sort_cols:
            df.sort_values(by=sort_cols, inplace=True, kind="mergesort")
            df.reset_index(drop=True, inplace=True)

        if select_stockstats_talib == 1:
            self.dataframe = df
            self._add_technical_indicator_talib(tech_indicator_list)
            df = self.dataframe
        else:
            # Group once by ticker (in chronological order) and write indicator arrays
            # directly into pre-allocated float64 columns to avoid O(M^2) merges,
            # cross-ticker rolling bleed, and full-DF concat copies.
            n_rows = len(df)
            ind_cols: Dict[str, np.ndarray] = {
                ind: np.full(n_rows, np.nan, dtype=np.float64)
                for ind in tech_indicator_list
            }
            for _, group in df.groupby("tic", sort=False):
                pos = group.index.to_numpy()
                stock = stockstats.StockDataFrame.retype(group.copy())
                for ind in tech_indicator_list:
                    try:
                        vals = stock[ind].to_numpy(
                            dtype=np.float64, na_value=np.nan, copy=False
                        )
                        ind_cols[ind][pos] = vals
                    except Exception as e:
                        print(e)
                        ind_cols[ind][pos] = np.nan

            for ind in tech_indicator_list:
                df[ind] = ind_cols[ind]

        if select_stockstats_talib == 1:
            sort_cols = [c for c in ("time", "tic") if c in df.columns]
            if sort_cols:
                df.sort_values(by=sort_cols, inplace=True, kind="mergesort")

        if drop_na_timesteps and "time" in df.columns and tech_indicator_list:
            has_na = df[tech_indicator_list].isna().any(axis=1)
            if has_na.any():
                time_to_drop = df.loc[has_na, "time"].unique()
                df = df[~df["time"].isin(time_to_drop)]

        self.dataframe = df.reset_index(drop=True)
        print("Succesfully add technical indicators")
        return self.dataframe

    # helper functions
    def stringify_dates(self, date_obj: dt.datetime) -> str:
        return str(int(date_obj.timestamp() * 1000))

    @staticmethod
    def _parse_col_f64(values: tuple) -> np.ndarray:
        try:
            arr = np.asarray(values, dtype=np.float64)
            return np.where(np.isfinite(arr), arr, np.nan)
        except (ValueError, TypeError):
            return _series_to_finite_f64(pd.Series(list(values)))

    @staticmethod
    def _klines_to_arrays(raw: list):
        if not isinstance(raw, list) or len(raw) == 0:
            return None
        if not isinstance(raw[0], (list, tuple)) or len(raw[0]) < 6:
            return None

        # Extract only the first 6 required fields directly without allocating 6 unused columns
        ts_col, o_col, h_col, l_col, c_col, v_col = list(zip(*raw))[:6]
        open_arr = Binance._parse_col_f64(o_col)
        high_arr = Binance._parse_col_f64(h_col)
        low_arr = Binance._parse_col_f64(l_col)
        close_arr = Binance._parse_col_f64(c_col)
        vol_arr = Binance._parse_col_f64(v_col)
        try:
            ts_ms = np.asarray(ts_col, dtype=np.int64)
            vals = np.column_stack(
                (open_arr, high_arr, low_arr, close_arr, close_arr, vol_arr)
            )
        except (ValueError, TypeError):
            ts_num = pd.to_numeric(pd.Series(list(ts_col)), errors="coerce").to_numpy(
                dtype=np.float64, na_value=np.nan, copy=False
            )
            valid_ts = np.isfinite(ts_num)
            if not valid_ts.any():
                return None
            ts_ms = ts_num[valid_ts].astype(np.int64)
            vals = np.column_stack(
                (
                    open_arr[valid_ts],
                    high_arr[valid_ts],
                    low_arr[valid_ts],
                    close_arr[valid_ts],
                    close_arr[valid_ts],
                    vol_arr[valid_ts],
                )
            )
        ts_ns = ts_ms * 1_000_000
        return ts_ns, vals

    @staticmethod
    def _klines_to_dataframe(raw: list) -> Optional[pd.DataFrame]:
        parsed = Binance._klines_to_arrays(raw)
        if parsed is None:
            return None
        ts_ns, vals = parsed
        data = {
            "datetime": pd.DatetimeIndex(ts_ns.view("datetime64[ns]")),
            "open": vals[:, 0],
            "high": vals[:, 1],
            "low": vals[:, 2],
            "close": vals[:, 3],
            "volume": vals[:, 5],
        }
        data["adjusted_close"] = vals[:, 4]
        return pd.DataFrame(data)

    def _fetch_symbol_arrays_utc(self, symbol: str, deduplicate: bool = True):
        empty_ts = np.empty(0, dtype=np.int64)
        empty_vals = np.empty((0, 6), dtype=np.float64)
        start_ms = int(self.start_time)
        end_ms = int(self.end_time)
        if start_ms > end_ms:
            return empty_ts, empty_vals

        use_direct_http = (
            type(self).get_binance_bars is Binance.get_binance_bars
            and "get_binance_bars" not in self.__dict__
        )
        req_params = {
            "symbol": symbol,
            "interval": self.interval,
            "endTime": self.end_time,
            "limit": self.limit,
        }

        ts_parts: List[np.ndarray] = []
        val_parts: List[np.ndarray] = []
        curr_ms = start_ms
        step_delta: Optional[dt.timedelta] = None
        all_ordered_unique = True
        prev_page_max_ns = -1

        while curr_ms <= end_ms:
            if use_direct_http:
                req_params["startTime"] = curr_ms
                raw = requests.get(self.url, params=req_params).json()
                parsed = self._klines_to_arrays(raw)
                if parsed is None:
                    break
                ts_ns, vals = parsed
            else:
                new_df = self.get_binance_bars(str(curr_ms), symbol)
                if new_df is None or new_df.empty:
                    break
                ts_ns = _local_datetimes_to_utc_ns(new_df["datetime"])
                vals = np.column_stack(
                    (
                        _series_to_finite_f64(new_df["open"]),
                        _series_to_finite_f64(new_df["high"]),
                        _series_to_finite_f64(new_df["low"]),
                        _series_to_finite_f64(new_df["close"]),
                        _series_to_finite_f64(new_df["adjusted_close"]),
                        _series_to_finite_f64(new_df["volume"]),
                    )
                )
                valid_ts = ts_ns != np.iinfo(np.int64).min
                if not valid_ts.all():
                    if not valid_ts.any():
                        break
                    ts_ns = ts_ns[valid_ts]
                    vals = vals[valid_ts]

            if ts_ns.size == 0:
                break

            is_mono_unique = bool(ts_ns.size <= 1 or np.all(ts_ns[1:] > ts_ns[:-1]))
            if not is_mono_unique:
                all_ordered_unique = False

            if step_delta is None:
                step_delta = self._infer_page_time_diff_ns(ts_ns)

            if is_mono_unique:
                min_ns = int(ts_ns[0])
                max_ns = int(ts_ns[-1])
            else:
                min_ns = int(ts_ns.min())
                max_ns = int(ts_ns.max())
            if min_ns <= prev_page_max_ns:
                all_ordered_unique = False
            prev_page_max_ns = max_ns

            ts_parts.append(ts_ns)
            val_parts.append(vals)

            max_ms = max_ns // 1_000_000
            step_ms = max(int(step_delta.total_seconds() * 1000), 1)
            next_ms = max_ms + step_ms
            if max_ms >= end_ms or next_ms <= curr_ms or next_ms > end_ms:
                break
            curr_ms = next_ms

        if not ts_parts:
            return empty_ts, empty_vals

        if len(ts_parts) == 1:
            all_ts, all_vals = ts_parts[0], val_parts[0]
            ts_parts.clear()
            val_parts.clear()
        else:
            all_ts = np.concatenate(ts_parts)
            all_vals = np.concatenate(val_parts, axis=0)
            ts_parts.clear()
            val_parts.clear()

        if not all_ordered_unique:
            order = np.argsort(all_ts, kind="mergesort")
            all_ts = all_ts[order]
            all_vals = all_vals[order]
            if deduplicate:
                keep = np.empty(all_ts.size, dtype=bool)
                keep[:-1] = all_ts[1:] != all_ts[:-1]
                keep[-1] = True
                if not keep.all():
                    all_ts = all_ts[keep]
                    all_vals = all_vals[keep]

        return all_ts, all_vals

    def dataframe_with_limit(self, symbol):
        ts_ns, vals = self._fetch_symbol_arrays_utc(symbol)
        if ts_ns.size == 0:
            return pd.DataFrame(columns=_OHLCV_COLUMNS)

        local_idx = _utc_ns_to_local_datetime_index(ts_ns)
        time_vals = local_idx.strftime("%Y-%m-%d %H:%M:%S")
        return pd.DataFrame(
            {
                "time": time_vals,
                "open": vals[:, 0],
                "high": vals[:, 1],
                "low": vals[:, 2],
                "close": vals[:, 3],
                "volume": vals[:, 5],
                "adjusted_close": vals[:, 4],
            },
            copy=False,
        )

    def get_binance_bars(self, last_datetime, symbol):
        """
        klines api returns data in the following order:
        open_time, open_price, high_price, low_price, close_price,
        volume, close_time, quote_asset_volume, n_trades,
        taker_buy_base_asset_volume, taker_buy_quote_asset_volume,
        ignore
        """
        req_params = {
            "symbol": symbol,
            "interval": self.interval,
            "startTime": last_datetime,
            "endTime": self.end_time,
            "limit": self.limit,
        }
        raw = requests.get(self.url, params=req_params).json()
        parsed = self._klines_to_arrays(raw)
        if parsed is None:
            return None
        ts_ns, vals = parsed
        data = {
            "datetime": _utc_ns_to_local_datetime_index(ts_ns),
            "open": vals[:, 0],
            "high": vals[:, 1],
            "low": vals[:, 2],
            "close": vals[:, 3],
            "volume": vals[:, 5],
        }
        data["adjusted_close"] = vals[:, 4]
        return pd.DataFrame(data)

    def get_newest_bars(self, symbols, interval, limit):
        frames: List[pd.DataFrame] = []
        for symbol in symbols:
            req_params = {
                "symbol": symbol,
                "interval": interval,
                "limit": limit,
            }
            raw = requests.get(self.url, params=req_params).json()
            df = self._klines_to_dataframe(raw)
            if df is None or df.empty:
                continue

            ts_ns = df["datetime"].to_numpy(dtype="datetime64[ns]").view("int64")
            df["datetime"] = _utc_ns_to_local_datetime_index(ts_ns)
            df["tic"] = symbol
            df = df.rename(columns={"datetime": "time"})
            df.reset_index(drop=True, inplace=True)
            frames.append(df)

        if not frames:
            return None
        return pd.concat(frames, axis=0, ignore_index=True)

    def _infer_page_time_diff_ns(self, ts_ns: np.ndarray) -> dt.timedelta:
        if ts_ns.size >= 2:
            if ts_ns.size > 1 and bool(np.all(ts_ns[1:] > ts_ns[:-1])):
                diffs_ns = np.diff(ts_ns)
                inferred = dt.timedelta(microseconds=int(diffs_ns[0]) // 1000)
                if inferred > dt.timedelta(0):
                    self.time_diff = inferred
                    return inferred
            else:
                diffs_ns = np.diff(np.sort(np.unique(ts_ns)))
                pos_diffs = diffs_ns[diffs_ns > 0]
                if pos_diffs.size > 0:
                    inferred = dt.timedelta(microseconds=int(pos_diffs[0]) // 1000)
                    if inferred > dt.timedelta(0):
                        self.time_diff = inferred
                        return inferred
        if self.time_diff is not None and self.time_diff > dt.timedelta(0):
            return self.time_diff
        fallback = _interval_timedelta(getattr(self, "interval", self.time_interval))
        self.time_diff = fallback
        return fallback

    def get_download_url(self, file_url):
        return f"{BINANCE_BASE_URL}{file_url}"

    # downloads zip, unzips zip and deletes zip
    def download_n_unzip_file(self, base_path, file_name, date_range=None):
        download_path = f"{base_path}{file_name}"
        if date_range:
            date_range = date_range.replace(" ", "_")
            base_path = os.path.join(base_path, date_range)

        raw_cache_dir = "./cache/tick_raw"
        zip_save_path = os.path.join(raw_cache_dir, file_name)

        csv_name = os.path.splitext(file_name)[0] + ".csv"
        csv_save_path = os.path.join(raw_cache_dir, csv_name)

        fhandles: List[str] = []

        if os.path.exists(csv_save_path):
            print(f"\nfile already exists! {csv_save_path}")
            return [csv_save_path]

        # make the "cache" directory (only)
        if not os.path.exists(raw_cache_dir):
            Path(raw_cache_dir).mkdir(parents=True, exist_ok=True)

        download_url = self.get_download_url(download_path)
        try:
            with urllib.request.urlopen(download_url) as dl_file:
                length = dl_file.getheader("content-length")
                blocksize = max(4096, int(length) // 100) if length else 4096

                with open(zip_save_path, "wb") as out_file:
                    print(f"\nFile Download: {zip_save_path}")
                    while True:
                        buf = dl_file.read(blocksize)
                        if not buf:
                            break
                        out_file.write(buf)

            # unzip and delete zip
            with zipfile.ZipFile(zip_save_path) as zf:
                # guaranteed just 1 csv
                csvpath = zf.extract(zf.namelist()[0], raw_cache_dir)
                fhandles.append(csvpath)
            os.remove(zip_save_path)
            return fhandles

        except urllib.error.HTTPError:
            print(f"\nFile not found: {download_url}")
            return []

    def convert_to_date_object(self, d):
        year, month, day = [int(x) for x in d.split("-")]
        return date(year, month, day)

    def get_path(
        self,
        trading_type,
        market_data_type,
        time_period,
        symbol,
        interval=None,
    ):
        trading_type_path = "data/spot"
        # currently just supporting spot
        if trading_type != "spot":
            trading_type_path = f"data/futures/{trading_type}"
        return (
            f"{trading_type_path}/{time_period}/{market_data_type}/{symbol.upper()}/{interval}/"
            if interval is not None
            else f"{trading_type_path}/{time_period}/{market_data_type}/{symbol.upper()}/"
        )

    # helpers for manipulating tick level data (1s intervals)
    def download_daily_aggTrades(
        self, symbols, num_symbols, dates, start_date, end_date
    ):
        trading_type = "spot"
        date_range = start_date + " " + end_date
        start_date_obj = self.convert_to_date_object(start_date)
        end_date_obj = self.convert_to_date_object(end_date)

        print(f"Found {num_symbols} symbols")

        file_map: Dict[str, List[str]] = {}
        for current, symbol in enumerate(symbols):
            file_map[symbol] = []
            print(
                f"[{current + 1}/{num_symbols}] - start download daily {symbol} aggTrades "
            )
            for date_str in dates:
                current_date = self.convert_to_date_object(date_str)
                if start_date_obj <= current_date <= end_date_obj:
                    path = self.get_path(trading_type, "aggTrades", "daily", symbol)
                    file_name = f"{symbol.upper()}-aggTrades-{date_str}.zip"
                    fhandle = self.download_n_unzip_file(path, file_name, date_range)
                    if fhandle:
                        file_map[symbol].extend(fhandle)
        return file_map

    def fetch_aggTrades(self, startDate: str, endDate: str, tickers: List[str]):
        # all valid symbols traded on v3 api
        response = urllib.request.urlopen(
            "https://api.binance.com/api/v3/exchangeInfo"
        ).read()
        valid_symbols = list(
            map(
                lambda symbol: symbol["symbol"],
                json.loads(response)["symbols"],
            )
        )

        for tic in tickers:
            if tic not in valid_symbols:
                print(tic + " not a valid ticker, removing from download")
        tickers = list(set(tickers) & set(valid_symbols))
        num_symbols = len(tickers)
        tminus1 = (self.convert_to_date_object(startDate) - dt.timedelta(1)).strftime(
            "%Y-%m-%d"
        )
        dates = pd.date_range(start=tminus1, end=endDate)
        dates = [d.strftime("%Y-%m-%d") for d in dates]
        return self.download_daily_aggTrades(
            tickers, num_symbols, dates, tminus1, endDate
        )

    @staticmethod
    def _ticks_to_1s_ohlcva_arrays(csv_path: str):
        """Load an aggTrades CSV and aggregate to sorted 1-second OHLCVA NumPy arrays."""
        df = pd.read_csv(
            csv_path,
            names=_AGG_TRADES_COLUMNS,
            usecols=["Price", "volume", "time"],
        )
        if df.empty:
            return (
                np.empty(0, dtype=np.int64),
                np.empty((0, 5), dtype=np.float64),
            )

        price = _series_to_finite_f64(df["Price"])
        vol = _series_to_finite_f64(df["volume"])
        ts_ms_f64 = pd.to_numeric(df["time"], errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan, copy=False
        )

        valid = np.isfinite(price) & np.isfinite(vol) & np.isfinite(ts_ms_f64)
        if not valid.all():
            ts_ms_f64 = ts_ms_f64[valid]
            price = price[valid]
            vol = vol[valid]
        if price.size == 0:
            return (
                np.empty(0, dtype=np.int64),
                np.empty((0, 5), dtype=np.float64),
            )

        ts_ms = ts_ms_f64.astype(np.int64)
        if ts_ms.size > 1 and not bool(np.all(ts_ms[1:] >= ts_ms[:-1])):
            order = np.argsort(ts_ms, kind="mergesort")
            ts_ms = ts_ms[order]
            price = price[order]
            vol = vol[order]
        ts_sec = ts_ms // 1000

        change = np.empty(ts_sec.size, dtype=bool)
        change[0] = True
        change[1:] = ts_sec[1:] != ts_sec[:-1]
        starts = np.flatnonzero(change)
        ends = np.empty_like(starts)
        ends[:-1] = starts[1:] - 1
        ends[-1] = price.size - 1

        ohlcva = np.empty((starts.size, 5), dtype=np.float64)
        ohlcva[:, 0] = price[starts]
        ohlcva[:, 1] = np.maximum.reduceat(price, starts)
        ohlcva[:, 2] = np.minimum.reduceat(price, starts)
        ohlcva[:, 3] = price[ends]
        ohlcva[:, 4] = np.add.reduceat(vol, starts)
        return ts_sec[starts], ohlcva

    @staticmethod
    def _fill_uniform_day_grid_into(
        out: np.ndarray,
        unique_sec: np.ndarray,
        ohlcva: np.ndarray,
        day_start_sec: int,
        last_row: Optional[np.ndarray],
        arange_day: np.ndarray,
        scratch_idx: np.ndarray,
        valid_mask: np.ndarray,
    ) -> None:
        """Fill an 86,400-row 1-second OHLCV slice in-place from sparse 1-second ticks."""
        out[:, :4] = np.nan
        out[:, 4] = 0.0
        valid_mask.fill(False)

        if unique_sec.size > 0:
            pos = unique_sec - day_start_sec
            in_day = (pos >= 0) & (pos < 86400)
            if in_day.any():
                pos_day = pos[in_day]
                if not in_day.all():
                    ohlcva_day = ohlcva[in_day]
                else:
                    ohlcva_day = ohlcva
                if pos_day.size > 1 and not bool(np.all(pos_day[1:] > pos_day[:-1])):
                    # Keep the last bar if duplicate offsets ever appear
                    keep = np.empty(pos_day.size, dtype=bool)
                    keep[:-1] = pos_day[1:] != pos_day[:-1]
                    keep[-1] = True
                    pos_day = pos_day[keep]
                    ohlcva_day = ohlcva_day[keep]
                out[pos_day] = ohlcva_day
                valid_mask[pos_day] = True

        if last_row is not None and not valid_mask[0]:
            out[0, :4] = last_row[:4]
            valid_mask[0] = True

        # Forward-fill OHLC columns once across all 4 columns; empty seconds keep volume == 0.0
        missing = ~valid_mask
        if missing.any():
            np.copyto(scratch_idx, arange_day, where=valid_mask)
            scratch_idx[missing] = 0
            np.maximum.accumulate(scratch_idx, out=scratch_idx)
            out[missing, :4] = out[scratch_idx[missing], :4]

    # Dict[str]:List[str] -> pd.DataFrame
    def combine_raw(self, map: Dict[str, List[str]]) -> pd.DataFrame:
        """Combine per-symbol daily aggTrades CSV files into a 1-second OHLCV DataFrame."""
        final_columns = ["open", "high", "low", "close", "volume", "tic"]
        if not map:
            return pd.DataFrame(columns=final_columns)

        # Stage 1: load compact sparse 1-second bars and day metadata per symbol
        staged: List[tuple] = []
        tics_kept: List[str] = []
        row_counts: List[int] = []
        total_rows = 0

        for tic, csv_files in map.items():
            if not csv_files:
                continue

            # First CSV is explicitly the T-1 warm-up slot (may be empty)
            seed_sec, seed_ohlcva = self._ticks_to_1s_ohlcva_arrays(csv_files[0])
            seed_row: Optional[np.ndarray] = (
                seed_ohlcva[-1].copy() if seed_sec.size > 0 else None
            )

            day_specs: List[tuple] = []
            for csv_path in csv_files[1:]:
                sec_arr, ohlcva = self._ticks_to_1s_ohlcva_arrays(csv_path)
                if sec_arr.size > 0:
                    day_start_sec = (int(sec_arr[0]) // 86400) * 86400
                    day_specs.append((day_start_sec, sec_arr, ohlcva))

            if not day_specs:
                continue

            n_rows = len(day_specs) * 86400
            staged.append((seed_row, day_specs))
            tics_kept.append(tic)
            row_counts.append(n_rows)
            total_rows += n_rows

        if total_rows == 0:
            return pd.DataFrame(columns=final_columns)

        # Stage 2: pre-allocate contiguous 1D OHLCV columns, shared-string tic array, and DatetimeIndex
        open_arr = np.empty(total_rows, dtype=np.float64)
        high_arr = np.empty(total_rows, dtype=np.float64)
        low_arr = np.empty(total_rows, dtype=np.float64)
        close_arr = np.empty(total_rows, dtype=np.float64)
        vol_arr = np.empty(total_rows, dtype=np.float64)
        tic_arr = np.empty(total_rows, dtype=object)

        day_buf = np.empty((86400, 5), dtype=np.float64)
        day_offsets_sec = np.arange(86400, dtype=np.int64)
        arange_day = np.arange(86400, dtype=np.intp)
        scratch_idx = np.empty(86400, dtype=np.intp)
        valid_mask = np.empty(86400, dtype=bool)

        ts_sec_parts: List[np.ndarray] = []
        offset = 0
        for tic, (seed_row, day_specs) in zip(tics_kept, staged):
            cur_seed = seed_row
            tic_start = offset
            for day_start_sec, sec_arr, ohlcva in day_specs:
                end = offset + 86400
                self._fill_uniform_day_grid_into(
                    day_buf,
                    sec_arr,
                    ohlcva,
                    day_start_sec,
                    cur_seed,
                    arange_day,
                    scratch_idx,
                    valid_mask,
                )
                cur_seed = day_buf[-1].copy()
                open_arr[offset:end] = day_buf[:, 0]
                high_arr[offset:end] = day_buf[:, 1]
                low_arr[offset:end] = day_buf[:, 2]
                close_arr[offset:end] = day_buf[:, 3]
                vol_arr[offset:end] = day_buf[:, 4]
                ts_sec_parts.append(day_start_sec + day_offsets_sec)
                offset = end
            tic_arr[tic_start:offset] = tic

        staged.clear()
        del day_buf
        all_ts_ns = np.concatenate(ts_sec_parts) * 1_000_000_000
        ts_sec_parts.clear()
        full_idx = pd.DatetimeIndex(all_ts_ns.view("datetime64[ns]"))
        del all_ts_ns

        return pd.DataFrame(
            {
                "open": open_arr,
                "high": high_arr,
                "low": low_arr,
                "close": close_arr,
                "volume": vol_arr,
                "tic": tic_arr,
            },
            index=full_idx,
            copy=False,
        )

    def fetch_n_combine(self, startDate, endDate, tickers):
        # return combine_raw(fetchAggTrades(startDate, endDate, tickers))
        mapping = self.fetch_aggTrades(startDate, endDate, tickers)
        return self.combine_raw(mapping)
