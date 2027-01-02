"""Market data downloading, caching, preprocessing, and env-config creation.

Consolidates all the data-preparation steps into a single
:class:`MarketDataPreparator` class.  Construction downloads (or loads
from cache), preprocesses, and splits the data -- the instance is
ready to use immediately.

Typical usage
-------------
>>> prep = MarketDataPreparator(
...     tickers=NAS_100_TICKER,
...     start_date="2020-01-01",
...     end_date="2025-07-01",
...     tech_indicators=INDICATORS,
...     benchmark_ticker="QQEW",
...     train_ratio=0.9,
... )
>>> train_config = prep.create_env_config(Split.TRAIN)
>>> trade_config = prep.create_env_config(Split.TRADE)
"""

import enum
import hashlib
import json
import os
import tempfile
from typing import Dict
from typing import List
from typing import Tuple

import numpy as np
import pandas as pd

from .utils import get_logger
from meta.data_processor import DataProcessor
from meta.data_processors._base import DataSource
from meta.data_processors._base import IndicatorLib

log = get_logger()


class Split(enum.Enum):
    """Identifies a data split for :meth:`MarketDataPreparator.create_env_config`."""

    TRAIN = "train"
    TRADE = "trade"


class MarketDataPreparator:
    """Download, cache, preprocess, split, and reshape market data.

    All heavy work (download / cache lookup, indicator computation,
    train-trade split) happens during construction so the instance is
    immediately ready to use.

    Parameters
    ----------
    tickers : list[str]
        Tradeable ticker symbols.
    start_date, end_date : str
        Date range in ``"YYYY-MM-DD"`` format.
    tech_indicators : list[str]
        Technical-indicator column names to compute.
    train_ratio : float
        Fraction of unique dates assigned to the training set
        (e.g. ``0.9``).
    benchmark_ticker : str
        Ticker used as the portfolio benchmark (e.g. ``"SPY"``,
        ``"QQEW"``).
    rf_ticker : str
        Ticker for the risk-free rate proxy.  Defaults to ``"^IRX"``
        (13-week T-bill yield).
    data_source : DataSource
        Which market-data provider to use.  Defaults to
        ``DataSource.yahoofinance``.
    indicator_lib : IndicatorLib
        Which technical-indicator library to use.  Defaults to
        ``IndicatorLib.TALIB``.
    cache_dir : str
        Directory for pickle caches of the downloaded data.
    """

    def __init__(
        self,
        tickers: List[str],
        start_date: str,
        end_date: str,
        tech_indicators: List[str],
        train_ratio: float,
        benchmark_ticker: str = "SPY",
        rf_ticker: str = "^IRX",
        data_source: DataSource = DataSource.yahoofinance,
        indicator_lib: IndicatorLib = IndicatorLib.TALIB,
        cache_dir: str = "data",
    ) -> None:
        self.tickers = list(tickers)
        self.start_date = start_date
        self.end_date = end_date
        self.tech_indicators = list(tech_indicators)
        self.train_ratio = train_ratio
        self.benchmark_ticker = benchmark_ticker
        self.rf_ticker = rf_ticker
        self.data_source = data_source
        self.indicator_lib = indicator_lib
        self.cache_dir = cache_dir

        # Fetch / load, then split
        self._prepare()
        self._split()

    @property
    def universe_size(self) -> int:
        """Return the number of tickers in the universe."""
        return len(self.tickers)

    def create_env_config(self, split: Split) -> Dict:
        """Build the config dict consumed by :class:`MACEStockTradingEnv`.

        Uses single-pass factorized indexing with a zero-loop contiguous panel
        fast path (and O(M) scatter fallback for partial/unaligned panels)
        instead of O(T^2) per-date DataFrame filtering.

        Parameters
        ----------
        split : Split
            Which data split to use (``Split.TRAIN`` or ``Split.TRADE``).

        Returns
        -------
        dict
            Keys: ``date_list``, ``price_array``, ``tech_array``,
            ``volatility_array``, ``volume_array``, ``adv20_array``,
            ``tbill_rates``, ``tic_list``.
        """
        df, rf_df = self._get_split(split)

        if df.empty:
            n_tech = len(self.tech_indicators)
            return {
                "date_list": np.empty(0, dtype=object),
                "price_array": np.empty((0, 0), dtype=np.float64),
                "tech_array": np.empty((0, n_tech), dtype=np.float64),
                "volatility_array": np.empty((0, 0), dtype=np.float64),
                "volume_array": np.empty((0, 0), dtype=np.float64),
                "adv20_array": np.empty((0, 0), dtype=np.float64),
                "tbill_rates": np.empty(0, dtype=np.float64),
                "tic_list": np.empty(0, dtype=object),
            }

        date_codes, date_list = pd.factorize(
            df["date"], sort=False, use_na_sentinel=True
        )
        tic_codes, tic_list = pd.factorize(df["tic"], sort=False, use_na_sentinel=True)

        n_days = len(date_list)
        n_tics = len(tic_list)
        n_rows = len(df)
        n_tech = len(self.tech_indicators)

        is_contiguous_panel = False
        if n_days > 0 and n_tics > 0 and n_rows == n_days * n_tics:
            expected_dates = np.repeat(np.arange(n_days, dtype=np.intp), n_tics)
            expected_tics = np.tile(np.arange(n_tics, dtype=np.intp), n_days)
            if bool(
                np.array_equal(date_codes, expected_dates)
                and np.array_equal(tic_codes, expected_tics)
            ):
                is_contiguous_panel = True

        if not is_contiguous_panel:
            date_s = df["date"]
            tic_s = df["tic"]
            if (
                n_rows > 1
                and not bool(date_s.isna().any())
                and not bool(tic_s.isna().any())
            ):
                d_np = date_s.to_numpy()
                t_np = tic_s.to_numpy()
                is_sorted = bool(
                    np.all(
                        (d_np[1:] > d_np[:-1])
                        | ((d_np[1:] == d_np[:-1]) & (t_np[1:] >= t_np[:-1]))
                    )
                )
            else:
                is_sorted = False
            if not is_sorted:
                df = df.sort_values(
                    ["date", "tic"], kind="mergesort", ignore_index=True
                )
                date_codes, date_list = pd.factorize(
                    df["date"], sort=False, use_na_sentinel=True
                )
                tic_codes, tic_list = pd.factorize(
                    df["tic"], sort=False, use_na_sentinel=True
                )
                n_days = len(date_list)
                n_tics = len(tic_list)
                n_rows = len(df)
                if n_days > 0 and n_tics > 0 and n_rows == n_days * n_tics:
                    expected_dates = np.repeat(np.arange(n_days, dtype=np.intp), n_tics)
                    expected_tics = np.tile(np.arange(n_tics, dtype=np.intp), n_days)
                    is_contiguous_panel = bool(
                        np.array_equal(date_codes, expected_dates)
                        and np.array_equal(tic_codes, expected_tics)
                    )

        close_arr = df["close"].to_numpy(dtype=np.float64, copy=False)
        vol_arr = df["volatility"].to_numpy(dtype=np.float64, copy=False)
        volume_arr = df["volume"].to_numpy(dtype=np.float64, copy=False)
        adv20_arr = df["adv20"].to_numpy(dtype=np.float64, copy=False)
        if n_tech > 0:
            tech_raw = df[self.tech_indicators].to_numpy(dtype=np.float64, copy=False)
        else:
            tech_raw = np.empty((n_rows, 0), dtype=np.float64)

        if is_contiguous_panel:
            price_array = np.ascontiguousarray(close_arr.reshape(n_days, n_tics))
            volatility_array = np.ascontiguousarray(vol_arr.reshape(n_days, n_tics))
            volume_array = np.ascontiguousarray(volume_arr.reshape(n_days, n_tics))
            adv20_array = np.ascontiguousarray(adv20_arr.reshape(n_days, n_tics))
            tech_array = (
                np.ascontiguousarray(tech_raw.reshape(n_days, n_tics * n_tech))
                if n_tech > 0
                else np.empty((n_days, 0), dtype=np.float64)
            )
        else:
            price_array = np.full((n_days, n_tics), np.nan, dtype=np.float64)
            volatility_array = np.full((n_days, n_tics), np.nan, dtype=np.float64)
            volume_array = np.full((n_days, n_tics), np.nan, dtype=np.float64)
            adv20_array = np.full((n_days, n_tics), np.nan, dtype=np.float64)
            tech_3d = np.full((n_days, n_tics, n_tech), np.nan, dtype=np.float64)

            valid_cell = (date_codes >= 0) & (tic_codes >= 0)
            if valid_cell.any():
                d_c = date_codes[valid_cell]
                t_c = tic_codes[valid_cell]
                price_array[d_c, t_c] = close_arr[valid_cell]
                volatility_array[d_c, t_c] = vol_arr[valid_cell]
                volume_array[d_c, t_c] = volume_arr[valid_cell]
                adv20_array[d_c, t_c] = adv20_arr[valid_cell]
                if n_tech > 0:
                    tech_3d[d_c, t_c] = tech_raw[valid_cell]

            tech_array = (
                tech_3d.reshape(n_days, n_tics * n_tech)
                if n_tech > 0
                else np.empty((n_days, 0), dtype=np.float64)
            )

        rf_dates = rf_df["date"].to_numpy()
        rf_closes = rf_df["close"].to_numpy(dtype=np.float64, copy=False)
        if rf_dates.size == n_days and bool(np.array_equal(rf_dates, date_list)):
            tbill_rates = rf_closes.copy()
        elif rf_dates.size > 0:
            rf_dedup = rf_df.drop_duplicates("date", keep="last")
            rf_idx = pd.Index(rf_dedup["date"]).get_indexer(date_list)
            tbill_rates = np.full(n_days, np.nan, dtype=np.float64)
            valid_rf = rf_idx >= 0
            if valid_rf.any():
                tbill_rates[valid_rf] = rf_dedup["close"].to_numpy(
                    dtype=np.float64, copy=False
                )[rf_idx[valid_rf]]
        else:
            tbill_rates = np.full(n_days, np.nan, dtype=np.float64)

        return {
            "date_list": date_list,
            "price_array": price_array,
            "tech_array": tech_array,
            "volatility_array": volatility_array,
            "volume_array": volume_array,
            "adv20_array": adv20_array,
            "tbill_rates": tbill_rates,
            "tic_list": tic_list,
        }

    def get_benchmark_df(self, split: Split) -> pd.DataFrame:
        """Return the benchmark DataFrame for the given split."""
        if split is Split.TRAIN:
            return self._train_benchmark_df
        return self._trade_benchmark_df

    def _get_split(self, split: Split) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Return ``(market_df, rf_df)`` for the requested split."""
        if split is Split.TRAIN:
            return self._train_df, self._train_rf_df
        return self._trade_df, self._trade_rf_df

    @staticmethod
    def _write_pickle_atomic(df: pd.DataFrame, cache_path: str) -> None:
        """Atomically persist a DataFrame pickle so interrupted writes never corrupt cache."""
        cache_dir = os.path.dirname(os.path.abspath(cache_path))
        os.makedirs(cache_dir, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            dir=cache_dir, prefix=".cache_tmp_", suffix=".pickle"
        )
        os.close(fd)
        try:
            df.to_pickle(tmp_path)
            os.replace(tmp_path, cache_path)
        except BaseException:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise

    def _prepare(self) -> None:
        """Download (or load from cache) and separate market / benchmark / rf."""
        cache_path = self._get_cache_path()

        if not os.path.exists(cache_path):
            log.info("No cache found. Fetching and processing data...")
            processed_df = self._fetch_data()
            log.info(f"Saving data to cache: {cache_path}")
            self._write_pickle_atomic(processed_df, cache_path)
        else:
            log.info(f"Loading cached data from {cache_path}")
            processed_df = pd.read_pickle(cache_path)

        if processed_df.empty:
            empty_df = processed_df.iloc[0:0].copy()
            self._market_df = empty_df
            self._benchmark_df = empty_df
            self._rf_df = empty_df
            return

        processed_df = processed_df.sort_values(by=["date", "tic"], kind="mergesort")
        tic_series = processed_df["tic"]

        bench_mask = (tic_series == self.benchmark_ticker).to_numpy()
        rf_mask = (tic_series == self.rf_ticker).to_numpy()
        if self.tickers:
            mkt_mask = tic_series.isin(frozenset(self.tickers)).to_numpy()
        else:
            mkt_mask = np.zeros(len(processed_df), dtype=bool)

        self._market_df = processed_df.loc[mkt_mask].reset_index(drop=True)
        self._benchmark_df = processed_df.loc[bench_mask].reset_index(drop=True)
        self._rf_df = processed_df.loc[rf_mask].reset_index(drop=True)

    def _split(self) -> None:
        """Split the prepared data into train / trade sets by date."""
        unique_dates = self._market_df["date"].unique()
        if unique_dates.size == 0:
            empty_mkt = self._market_df.iloc[0:0].copy()
            empty_bench = self._benchmark_df.iloc[0:0].copy()
            empty_rf = self._rf_df.iloc[0:0].copy()
            self._train_df = empty_mkt
            self._trade_df = empty_mkt.copy()
            self._train_benchmark_df = empty_bench
            self._trade_benchmark_df = empty_bench.copy()
            self._train_rf_df = empty_rf
            self._trade_rf_df = empty_rf.copy()
            return

        split_index = max(
            0, min(int(len(unique_dates) * self.train_ratio), len(unique_dates) - 1)
        )
        split_date = unique_dates[split_index]

        self._train_df = self._market_df[
            self._market_df["date"] < split_date
        ].reset_index(drop=True)
        self._trade_df = self._market_df[
            self._market_df["date"] >= split_date
        ].reset_index(drop=True)
        self._train_benchmark_df = self._benchmark_df[
            self._benchmark_df["date"] < split_date
        ].reset_index(drop=True)
        self._trade_benchmark_df = self._benchmark_df[
            self._benchmark_df["date"] >= split_date
        ].reset_index(drop=True)
        self._train_rf_df = self._rf_df[self._rf_df["date"] < split_date].reset_index(
            drop=True
        )
        self._trade_rf_df = self._rf_df[self._rf_df["date"] >= split_date].reset_index(
            drop=True
        )

        if not self._train_df.empty:
            log.info(
                f"Training from {self._train_df['date'].min()} "
                f"to {self._train_df['date'].max()}"
            )
        if not self._trade_df.empty:
            log.info(
                f"Trading from {self._trade_df['date'].min()} "
                f"to {self._trade_df['date'].max()}"
            )

    def _get_cache_path(self) -> str:
        """Deterministic, collision-free cache-file path covering all request parameters."""
        os.makedirs(self.cache_dir, exist_ok=True)
        ds_val = (
            self.data_source.value
            if isinstance(self.data_source, enum.Enum)
            else str(self.data_source)
        )
        lib_val = (
            self.indicator_lib.value
            if isinstance(self.indicator_lib, enum.Enum)
            else str(self.indicator_lib)
        )
        key_payload = {
            "schema": "v2",
            "tickers": sorted(set(self.tickers)),
            "start_date": self.start_date,
            "end_date": self.end_date,
            "tech_indicators": list(self.tech_indicators),
            "benchmark_ticker": self.benchmark_ticker,
            "rf_ticker": self.rf_ticker,
            "data_source": ds_val,
            "indicator_lib": lib_val,
        }
        cache_key = json.dumps(key_payload, separators=(",", ":"), sort_keys=True)
        filename = hashlib.sha256(cache_key.encode("utf-8")).hexdigest() + ".pickle"
        return os.path.join(self.cache_dir, filename)

    def _fetch_data(self) -> pd.DataFrame:
        """Download raw data, compute derived columns, and clean NaNs."""
        p = DataProcessor(
            data_source=self.data_source,
            start_date=self.start_date,
            end_date=self.end_date,
            time_interval="1d",
        )
        p.download_data(
            ticker_list=self.tickers + [self.benchmark_ticker, self.rf_ticker]
        )
        p.clean_data()
        p.add_technical_indicator(
            self.tech_indicators,
            select_stockstats_talib=self.indicator_lib,
            drop_na_timesteps=False,
        )

        df = p.dataframe
        df = df.drop(["index"], axis=1, errors="ignore")
        df = df.rename(columns={"time": "date"})

        # Sort once by (tic, date) so rolling per-ticker ops run on contiguous memory
        # using native vectorized groupby/rolling instead of per-ticker Python lambdas
        # or deprecated groupby().apply().
        df = df.sort_values(by=["tic", "date"], kind="mergesort").reset_index(drop=True)
        grp = df.groupby("tic", sort=False)
        df["daily_return"] = grp["close"].pct_change(fill_method=None)
        df["volatility"] = (
            grp["daily_return"]
            .shift(1)
            .groupby(df["tic"], sort=False)
            .rolling(window=20, min_periods=2)
            .std()
            .droplevel(0)
        )
        df["adv20"] = (
            grp["volume"]
            .shift(1)
            .groupby(df["tic"], sort=False)
            .rolling(window=20, min_periods=1)
            .mean()
            .droplevel(0)
        )

        # First date where all derived indicators are valid
        indicator_cols = self.tech_indicators + [
            "volatility",
            "adv20",
            "daily_return",
        ]
        df_valid = df.dropna(subset=indicator_cols)
        if df_valid.empty:
            raise ValueError(
                "No rows with complete indicator data found. "
                "Check data and indicator settings."
            )

        valid_start_date = df_valid["date"].min()
        log.info(
            f"Filtering data to start from {valid_start_date}, "
            "where all indicators are valid."
        )
        df = df[df["date"] >= valid_start_date].copy()

        # Forward-fill remaining NaNs within each stock without groupby().apply()
        non_tic_cols = [c for c in df.columns if c != "tic"]
        ffilled = df[non_tic_cols].groupby(df["tic"], sort=False).ffill()
        df[non_tic_cols] = ffilled
        df = (
            df.sort_values(by=["date", "tic"], kind="mergesort")
            .fillna(0)
            .reset_index(drop=True)
        )
        return df
