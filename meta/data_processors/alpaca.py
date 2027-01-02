import datetime
import re
from typing import List

try:
    import alpaca_trade_api as tradeapi
except ImportError:
    tradeapi = None
import numpy as np
import pandas as pd
import pytz

try:
    import pandas_market_calendars as tc
except ImportError:
    print(
        "Cannot import pandas_market_calendars.",
        "If you are using python>=3.7, please install it.",
    )
    import trading_calendars as tc

    print("Use trading_calendars instead for alpaca processor.")
_NYSE_CALENDAR = None


def _get_nyse_calendar():
    global _NYSE_CALENDAR
    if _NYSE_CALENDAR is None:
        _NYSE_CALENDAR = tc.get_calendar("NYSE")
    return _NYSE_CALENDAR


# from basic_processor import _Base
from meta.data_processors._base import _Base
from meta.data_processors._base import calc_time_zone

from meta.config import (
    TIME_ZONE_SHANGHAI,
    TIME_ZONE_USEASTERN,
    TIME_ZONE_PARIS,
    TIME_ZONE_BERLIN,
    TIME_ZONE_JAKARTA,
    TIME_ZONE_SELFDEFINED,
    USE_TIME_ZONE_SELFDEFINED,
    BINANCE_BASE_URL,
)

_TZ_OFFSET_SUFFIX_RE = re.compile(
    r"\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})$"
)


class Alpaca(_Base):
    # def __init__(self, API_KEY=None, API_SECRET=None, API_BASE_URL=None, api=None):
    #     if api is None:
    #         try:
    #             self.api = tradeapi.REST(API_KEY, API_SECRET, API_BASE_URL, "v2")
    #         except BaseException:
    #             raise ValueError("Wrong Account Info!")
    #     else:
    #         self.api = api
    def __init__(
        self,
        data_source: str,
        start_date: str,
        end_date: str,
        time_interval: str,
        **kwargs,
    ):
        super().__init__(data_source, start_date, end_date, time_interval, **kwargs)
        if kwargs.get("API") is None:
            if tradeapi is None:
                raise ModuleNotFoundError(
                    "alpaca_trade_api package is required when API is not provided. "
                    "Install it with `pip install alpaca_trade_api`."
                )
            try:
                self.api = tradeapi.REST(
                    kwargs["API_KEY"],
                    kwargs["API_SECRET"],
                    kwargs["API_BASE_URL"],
                    "v2",
                )
            except BaseException:
                raise ValueError("Wrong Account Info!")
        else:
            self.api = kwargs["API"]

    def download_data(
        self,
        ticker_list,
        start_date,
        end_date,
        time_interval,
        save_path: str = "./data/dataset.csv",
    ) -> pd.DataFrame:
        self.time_zone = calc_time_zone(
            ticker_list, TIME_ZONE_SELFDEFINED, USE_TIME_ZONE_SELFDEFINED
        )
        if start_date:
            self.start_date = start_date
        if end_date:
            self.end_date = end_date
        start_ts = pd.Timestamp(self.start_date, tz=self.time_zone)
        end_ts = pd.Timestamp(self.end_date, tz=self.time_zone) + pd.Timedelta(days=1)
        self.time_interval = time_interval

        date = start_ts
        frames = []
        while date != end_ts:
            start_time = (date + pd.Timedelta("09:30:00")).isoformat()
            end_time = (date + pd.Timedelta("15:59:00")).isoformat()
            for tic in ticker_list:
                barset = self.api.get_bars(
                    tic,
                    time_interval,
                    start=start_time,
                    end=end_time,
                    limit=500,
                ).df
                barset["tic"] = tic
                barset = barset.reset_index()
                frames.append(barset)
            print(("Data before ") + end_time + " is successfully fetched")
            # print(data_df.head())
            date = date + pd.Timedelta(days=1)
            if date.isoformat()[-14:-6] == "01:00:00":
                date = date - pd.Timedelta("01:00:00")
            elif date.isoformat()[-14:-6] == "23:00:00":
                date = date + pd.Timedelta("01:00:00")
            if date.isoformat()[-14:-6] != "00:00:00":
                raise ValueError("Timezone Error")

        data_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        if not data_df.empty and "timestamp" in data_df.columns:
            ts_col = data_df["timestamp"]
            if pd.api.types.is_datetime64_any_dtype(ts_col):
                data_df["time"] = ts_col.dt.strftime("%Y-%m-%d %H:%M:%S")
            else:
                data_df["time"] = ts_col.apply(
                    lambda x: x.strftime("%Y-%m-%d %H:%M:%S")
                )
        self.dataframe = data_df

        self.save_data(save_path)

        print(
            f"Download complete! Dataset saved to {save_path}. \nShape of DataFrame: {self.dataframe.shape}"
        )

    @staticmethod
    def _build_trading_minutes_index(
        trading_days: List[str], time_zone: str
    ) -> pd.DatetimeIndex:
        """Builds the 390-minute (09:30..15:59) tz-aware market clock via pd.date_range."""
        if not trading_days:
            return pd.DatetimeIndex([], tz=time_zone)
        day_ranges = [
            pd.date_range(
                start=pd.Timestamp(day + " 09:30:00").tz_localize(time_zone),
                periods=390,
                freq="1min",
            )
            for day in trading_days
        ]
        if len(day_ranges) == 1:
            return day_ranges[0]
        return day_ranges[0].append(day_ranges[1:])

    @staticmethod
    def _has_explicit_tz(time_values) -> bool:
        """Returns True if the first non-null entry carries an explicit timezone/offset."""
        non_null = time_values.dropna()
        if non_null.empty:
            return False
        first = non_null.iloc[0]
        if isinstance(first, str):
            return bool(_TZ_OFFSET_SUFFIX_RE.search(first.strip()))
        if isinstance(first, datetime.datetime):
            return first.tzinfo is not None and first.utcoffset() is not None
        return False

    @staticmethod
    def _to_epoch_ns(time_values, target_tz=None) -> np.ndarray:
        """Converts a Datetime Series or DatetimeIndex (any tz, DST offset, or unit) to int64 UTC ns."""
        if isinstance(time_values, pd.Series):
            if not pd.api.types.is_datetime64_any_dtype(time_values):
                if Alpaca._has_explicit_tz(time_values):
                    time_values = pd.to_datetime(time_values, utc=True)
                else:
                    try:
                        parsed = pd.to_datetime(time_values)
                    except (ValueError, TypeError):
                        parsed = pd.to_datetime(time_values, utc=True)
                    if not pd.api.types.is_datetime64_any_dtype(parsed):
                        parsed = pd.to_datetime(time_values, utc=True)
                    time_values = parsed
            if time_values.dt.tz is None:
                if target_tz is not None:
                    naive = (
                        time_values.dt.tz_localize(
                            target_tz, ambiguous="NaT", nonexistent="NaT"
                        )
                        .dt.tz_convert("UTC")
                        .dt.tz_localize(None)
                    )
                else:
                    naive = time_values
            else:
                naive = time_values.dt.tz_convert("UTC").dt.tz_localize(None)
            return naive.to_numpy(dtype="datetime64[ns]").view(np.int64)
        if not isinstance(time_values, pd.DatetimeIndex):
            try:
                idx = pd.to_datetime(time_values)
            except (ValueError, TypeError):
                idx = pd.to_datetime(time_values, utc=True)
            if not isinstance(idx, pd.DatetimeIndex):
                idx = pd.to_datetime(time_values, utc=True)
        else:
            idx = time_values
        if idx.tz is None:
            if target_tz is not None:
                naive_idx = (
                    idx.tz_localize(target_tz, ambiguous="NaT", nonexistent="NaT")
                    .tz_convert("UTC")
                    .tz_localize(None)
                )
            else:
                naive_idx = idx
        else:
            naive_idx = idx.tz_convert("UTC").tz_localize(None)
        return naive_idx.to_numpy(dtype="datetime64[ns]").view(np.int64)

    @staticmethod
    def _align_and_fill_panel(
        df: pd.DataFrame,
        tic_list,
        times: pd.DatetimeIndex,
        log_missing: bool = True,
    ) -> pd.DataFrame:
        """Aligns all tickers onto `times` and fills missing OHLCV slots in O(N * T).

        Preserves the exact order and membership of `tic_list`. Missing close
        values (including leading NaNs, halted/absent tickers, and off-grid
        timestamps) are filled via per-ticker leading backfill from the first
        valid close followed by forward-fill (with volume set to 0.0), or 0.0
        if a ticker has no valid prices at all.
        """
        ohlcv_cols = ["open", "high", "low", "close", "volume"]
        tic_index = pd.Index(tic_list)
        n_tics = len(tic_index)
        n_times = len(times)
        if n_tics == 0 or n_times == 0:
            return pd.DataFrame(columns=["time"] + ohlcv_cols + ["tic"])

        ohlcv = np.full((n_tics, n_times, 5), np.nan, dtype=np.float64)
        if not df.empty:
            if df["time"].isna().any():
                raise ValueError(
                    "Input dataframe contains missing values (NaT/NaN) in 'time' column."
                )
            if df["tic"].isna().any():
                raise ValueError(
                    "Input dataframe contains missing values (NaN/None) in 'tic' column."
                )

            # Fast int64 nanosecond searchsorted handles strings, tz-naive, tz-aware,
            # DST-spanning offsets, and any datetime resolution.
            target_tz = times.tz
            time_ns = Alpaca._to_epoch_ns(df["time"], target_tz=target_tz)
            grid_ns = Alpaca._to_epoch_ns(times, target_tz=target_tz)

            nat_sentinel = np.iinfo(np.int64).min
            valid_time = time_ns != nat_sentinel
            time_ns_valid = time_ns[valid_time]
            pos = np.searchsorted(grid_ns, time_ns_valid)
            in_bounds = pos < n_times
            matched = np.zeros(len(pos), dtype=bool)
            matched[in_bounds] = grid_ns[pos[in_bounds]] == time_ns_valid[in_bounds]
            matched_idx = np.nonzero(valid_time)[0][matched]
            t_idx = pos[matched]

            tic_codes_all = tic_index.get_indexer(df["tic"])
            n_idx = tic_codes_all[matched_idx]
            in_tics = n_idx >= 0
            matched_idx = matched_idx[in_tics]
            t_idx = t_idx[in_tics]
            n_idx = n_idx[in_tics]

            if len(matched_idx) > 0:
                vals = df.iloc[matched_idx][ohlcv_cols].to_numpy(
                    dtype=np.float64, copy=False
                )
                ohlcv[n_idx, t_idx] = vals

        # Vectorized per-ticker leading backfill + forward fill on missing close slots
        close = ohlcv[:, :, 3]
        missing = np.isnan(close)
        if missing.any():
            valid = ~missing
            t_grid = np.broadcast_to(
                np.arange(n_times, dtype=np.intp), (n_tics, n_times)
            )
            valid_idx = np.where(valid, t_grid, -1)
            last_valid_idx = np.maximum.accumulate(valid_idx, axis=1)
            has_valid = valid.any(axis=1)
            first_valid_idx = np.argmax(valid, axis=1)
            fill_idx = np.where(
                last_valid_idx >= 0, last_valid_idx, first_valid_idx[:, None]
            )
            filled_close = close[np.arange(n_tics)[:, None], fill_idx]
            if not np.all(has_valid):
                filled_close[~has_valid, :] = 0.0

            if log_missing:
                leading_nan = missing[:, 0] & has_valid
                for ti in np.nonzero(leading_nan)[0]:
                    print(
                        "The price of the first row for ticker ",
                        tic_index[ti],
                        " is NaN. ",
                        "It will filled with the first valid price.",
                    )
                for ti in np.nonzero(~has_valid)[0]:
                    print(
                        "Missing data for ticker: ",
                        tic_index[ti],
                        " . The prices are all NaN. Fill with 0.",
                    )

            filled_missing = filled_close[missing]
            ohlcv[:, :, 0][missing] = filled_missing
            ohlcv[:, :, 1][missing] = filled_missing
            ohlcv[:, :, 2][missing] = filled_missing
            ohlcv[:, :, 3] = filled_close
            ohlcv[:, :, 4][missing] = 0.0

        flat_ohlcv = ohlcv.reshape(n_tics * n_times, 5)
        time_col_out = times.take(np.tile(np.arange(n_times, dtype=np.intp), n_tics))
        return pd.DataFrame(
            {
                "time": time_col_out,
                "open": flat_ohlcv[:, 0],
                "high": flat_ohlcv[:, 1],
                "low": flat_ohlcv[:, 2],
                "close": flat_ohlcv[:, 3],
                "volume": flat_ohlcv[:, 4],
                "tic": np.repeat(tic_index.to_numpy(), n_times),
            }
        )

    def clean_data(self):
        df = self.dataframe
        if df.empty:
            self.dataframe = pd.DataFrame(
                columns=["time", "open", "high", "low", "close", "volume", "tic"]
            )
            print("Data clean finished!")
            return

        tic_list = np.unique(df.tic.values)
        if not getattr(self, "time_zone", None):
            self.time_zone = calc_time_zone(
                tic_list.tolist(),
                TIME_ZONE_SELFDEFINED,
                USE_TIME_ZONE_SELFDEFINED,
            )

        start = getattr(self, "start", None) or self.start_date
        end = getattr(self, "end", None) or self.end_date
        trading_days = self.get_trading_days(start=start, end=end)
        times = self._build_trading_minutes_index(trading_days, self.time_zone)

        new_df = self._align_and_fill_panel(df, tic_list, times, log_missing=True)
        print("Data clean finished!")

        self.dataframe = new_df

    # def add_technical_indicator(
    #     self,
    #     df,
    #     tech_indicator_list=[
    #         "macd",
    #         "boll_ub",
    #         "boll_lb",
    #         "rsi_30",
    #         "dx_30",
    #         "close_30_sma",
    #         "close_60_sma",
    #     ],
    # ):
    #     df = df.rename(columns={"time": "date"})
    #     df = df.copy()
    #     df = df.sort_values(by=["tic", "date"])
    #     stock = Sdf.retype(df.copy())
    #     unique_ticker = stock.tic.unique()
    #     tech_indicator_list = tech_indicator_list
    #
    #     for indicator in tech_indicator_list:
    #         indicator_df = pd.DataFrame()
    #         for i in range(len(unique_ticker)):
    #             # print(unique_ticker[i], i)
    #             temp_indicator = stock[stock.tic == unique_ticker[i]][indicator]
    #             temp_indicator = pd.DataFrame(temp_indicator)
    #             temp_indicator["tic"] = unique_ticker[i]
    #             # print(len(df[df.tic == unique_ticker[i]]['date'].to_list()))
    #             temp_indicator["date"] = df[df.tic == unique_ticker[i]][
    #                 "date"
    #             ].to_list()
    #             indicator_df = indicator_df.append(temp_indicator, ignore_index=True)
    #         df = df.merge(
    #             indicator_df[["tic", "date", indicator]], on=["tic", "date"], how="left"
    #         )
    #     df = df.sort_values(by=["date", "tic"])
    #     df = df.rename(columns={"date": "time"})
    #     print("Succesfully add technical indicators")
    #     return df

    # def add_vix(self, data):
    #     vix_df = self.download_data(["VIXY"], self.start, self.end, self.time_interval)
    #     cleaned_vix = self.clean_data(vix_df)
    #     vix = cleaned_vix[["time", "close"]]
    #     vix = vix.rename(columns={"close": "VIXY"})
    #
    #     df = data.copy()
    #     df = df.merge(vix, on="time")
    #     df = df.sort_values(["time", "tic"]).reset_index(drop=True)
    #     return df

    # def calculate_turbulence(self, data, time_period=252):
    #     # can add other market assets
    #     df = data.copy()
    #     df_price_pivot = df.pivot(index="date", columns="tic", values="close")
    #     # use returns to calculate turbulence
    #     df_price_pivot = df_price_pivot.pct_change()
    #
    #     unique_date = df.date.unique()
    #     # start after a fixed time period
    #     start = time_period
    #     turbulence_index = [0] * start
    #     # turbulence_index = [0]
    #     count = 0
    #     for i in range(start, len(unique_date)):
    #         current_price = df_price_pivot[df_price_pivot.index == unique_date[i]]
    #         # use one year rolling window to calcualte covariance
    #         hist_price = df_price_pivot[
    #             (df_price_pivot.index < unique_date[i])
    #             & (df_price_pivot.index >= unique_date[i - time_period])
    #         ]
    #         # Drop tickers which has number missing values more than the "oldest" ticker
    #         filtered_hist_price = hist_price.iloc[
    #             hist_price.isna().sum().min() :
    #         ].dropna(axis=1)
    #
    #         cov_temp = filtered_hist_price.cov()
    #         current_temp = current_price[[x for x in filtered_hist_price]] - np.mean(
    #             filtered_hist_price, axis=0
    #         )
    #         temp = current_temp.values.dot(np.linalg.pinv(cov_temp)).dot(
    #             current_temp.values.T
    #         )
    #         if temp > 0:
    #             count += 1
    #             if count > 2:
    #                 turbulence_temp = temp[0][0]
    #             else:
    #                 # avoid large outlier because of the calculation just begins
    #                 turbulence_temp = 0
    #         else:
    #             turbulence_temp = 0
    #         turbulence_index.append(turbulence_temp)
    #
    #     turbulence_index = pd.DataFrame(
    #         {"date": df_price_pivot.index, "turbulence": turbulence_index}
    #     )
    #     return turbulence_index
    #
    # def add_turbulence(self, data, time_period=252):
    #     """
    #     add turbulence index from a precalcualted dataframe
    #     :param data: (df) pandas dataframe
    #     :return: (df) pandas dataframe
    #     """
    #     df = data.copy()
    #     turbulence_index = self.calculate_turbulence(df, time_period=time_period)
    #     df = df.merge(turbulence_index, on="date")
    #     df = df.sort_values(["date", "tic"]).reset_index(drop=True)
    #     return df

    # def df_to_array(self, df, tech_indicator_list, if_vix):
    #     df = df.copy()
    #     unique_ticker = df.tic.unique()
    #     if_first_time = True
    #     for tic in unique_ticker:
    #         if if_first_time:
    #             price_array = df[df.tic == tic][["close"]].values
    #             tech_array = df[df.tic == tic][tech_indicator_list].values
    #             if if_vix:
    #                 turbulence_array = df[df.tic == tic]["VIXY"].values
    #             else:
    #                 turbulence_array = df[df.tic == tic]["turbulence"].values
    #             if_first_time = False
    #         else:
    #             price_array = np.hstack(
    #                 [price_array, df[df.tic == tic][["close"]].values]
    #             )
    #             tech_array = np.hstack(
    #                 [tech_array, df[df.tic == tic][tech_indicator_list].values]
    #             )
    #     print("Successfully transformed into array")
    #     return price_array, tech_array, turbulence_array

    def get_trading_days(self, start, end):
        nyse = _get_nyse_calendar()
        # df = nyse.sessions_in_range(
        #     pd.Timestamp(start, tz=pytz.UTC), pd.Timestamp(end, tz=pytz.UTC)
        # )
        df = nyse.date_range_htf("1D", pd.Timestamp(start), pd.Timestamp(end))

        return [str(day)[:10] for day in df]

    def fetch_latest_data(
        self, ticker_list, time_interval, tech_indicator_list, limit=100
    ) -> pd.DataFrame:
        frames = []
        for tic in ticker_list:
            barset_df = self.api.get_barset([tic], time_interval, limit=limit).df[tic]
            if barset_df is not None and not barset_df.empty:
                barset = barset_df.copy()
                barset["tic"] = tic
                barset = barset.reset_index()
                frames.append(barset)

        if not frames:
            new_df = pd.DataFrame(
                columns=["time", "open", "high", "low", "close", "volume", "tic"]
            )
        else:
            data_df = pd.concat(frames, ignore_index=True)
            valid_times = data_df["time"].dropna()
            if valid_times.empty:
                new_df = pd.DataFrame(
                    columns=["time", "open", "high", "low", "close", "volume", "tic"]
                )
            else:
                start_time = valid_times.min()
                end_time = valid_times.max()
                times = pd.date_range(start=start_time, end=end_time, freq="1min")
                new_df = self._align_and_fill_panel(
                    data_df, ticker_list, times, log_missing=True
                )

        turb_df = self.api.get_barset(["VIXY"], time_interval, limit=1).df["VIXY"]
        latest_turb = (
            turb_df["close"].values
            if turb_df is not None and not turb_df.empty
            else np.array([], dtype=np.float64)
        )

        if new_df.empty:
            latest_price = np.zeros(len(ticker_list), dtype=np.float64)
            latest_tech = np.zeros(
                len(tech_indicator_list) if tech_indicator_list is not None else 0,
                dtype=np.float64,
            )
            return latest_price, latest_tech, latest_turb

        df = self.add_technical_indicator(new_df, tech_indicator_list)
        df["VIXY"] = 0

        price_array, tech_array, turbulence_array = self.df_to_array(
            df, tech_indicator_list, if_vix=True
        )
        latest_price = price_array[-1]
        latest_tech = tech_array[-1]
        return latest_price, latest_tech, latest_turb

    def get_portfolio_history(self, start, end):
        trading_days = self.get_trading_days(start, end)
        frames = []
        for day in trading_days:
            frames.append(
                self.api.get_portfolio_history(
                    date_start=day, timeframe="5Min"
                ).df.iloc[:79]
            )
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        equities = df.equity.values
        cumu_returns = equities / equities[0]
        cumu_returns = cumu_returns[~np.isnan(cumu_returns)]
        return cumu_returns
