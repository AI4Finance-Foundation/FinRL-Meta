import datetime
from typing import List

import numpy as np
import pandas as pd
import pytz

try:
    import wrds
except ImportError:
    wrds = None

try:
    import pandas_market_calendars as tc
except ImportError:
    print(
        "Cannot import pandas_market_calendars.",
        "If you are using python>=3.7, please install it.",
    )
    import trading_calendars as tc

    print("Use trading_calendars instead for wrds processor.")

_NYSE_CALENDAR = None


def _get_nyse_calendar():
    global _NYSE_CALENDAR
    if _NYSE_CALENDAR is None:
        _NYSE_CALENDAR = tc.get_calendar("NYSE")
    return _NYSE_CALENDAR


# from basic_processor import _Base
from meta.data_processors._base import _Base

_NS_PER_DAY = 86_400_000_000_000
_NS_1600 = 16 * 3600 * 1_000_000_000


def _normalize_resample_freq(time_interval: str) -> str:
    """Normalizes legacy pandas frequency aliases ('60S', '1S', 'S', '1T', 'T',
    '1Min', 'Min', '1H', 'H') to pandas 2.2+/3.0-compatible lowercase equivalents.
    """
    s = time_interval.strip()
    if not s:
        return time_interval
    if s.endswith("Min"):
        prefix = s[:-3]
        return prefix + "min"
    if s.endswith("T"):
        prefix = s[:-1]
        if not prefix or prefix.isdigit():
            return prefix + "min"
    if s.endswith("S"):
        prefix = s[:-1]
        if not prefix or prefix.isdigit():
            return prefix + "s"
    if s.endswith("H"):
        prefix = s[:-1]
        if not prefix or prefix.isdigit():
            return prefix + "h"
    return time_interval


def _parse_wrds_timestamps(dates: pd.Series, times_m: pd.Series) -> pd.Series:
    """Vectorized timestamp parsing supporting both fractional and whole-second time_m."""
    ts_str = dates.astype(str) + " " + times_m.astype(str)
    try:
        return pd.to_datetime(ts_str, format="%Y-%m-%d %H:%M:%S.%f")
    except (ValueError, TypeError):
        has_dot = ts_str.str.contains(".", regex=False)
        if not has_dot.any():
            return pd.to_datetime(ts_str, format="%Y-%m-%d %H:%M:%S")
        if has_dot.all():
            return pd.to_datetime(ts_str, format="%Y-%m-%d %H:%M:%S.%f")
        ts_normalized = ts_str.where(has_dot, ts_str + ".000000")
        return pd.to_datetime(ts_normalized, format="%Y-%m-%d %H:%M:%S.%f")


class Wrds(_Base):
    # def __init__(self,if_offline=False):
    #     if not if_offline:
    #         self.db = wrds.Connection()
    def __init__(
        self,
        data_source: str,
        start_date: str,
        end_date: str,
        time_interval: str,
        **kwargs,
    ):
        super().__init__(data_source, start_date, end_date, time_interval, **kwargs)
        if "if_offline" in kwargs.keys() and not kwargs["if_offline"]:
            if wrds is None:
                raise ModuleNotFoundError(
                    "wrds package is required when if_offline=False. "
                    "Install it with `pip install wrds`."
                )
            self.db = wrds.Connection()

    def download_data(
        self,
        ticker_list: List[str],
        if_save_tempfile=False,
        filter_shares=0,
        save_path: str = "./data/dataset.csv",
    ):
        dates = self.get_trading_days(self.start_date, self.end_date)
        print("Trading days: ")
        print(dates)
        frames = []
        stock_set = tuple(ticker_list)
        for i in dates:
            x = self.data_fetch_wrds(i, stock_set, filter_shares, self.time_interval)

            if not x[1]:
                dataset = x[0]
                dataset = self.preprocess_to_ohlcv(
                    dataset, time_interval=(str(self.time_interval) + "S")
                )
                print("Data for date: " + i + " finished")
                frames.append(dataset)
                if if_save_tempfile:
                    pd.concat(frames, ignore_index=True).to_csv("./temp.csv")
        if not frames:
            raise ValueError("Empty Data under input parameters!")
        result = pd.concat(frames, ignore_index=True)
        result = result.sort_values(by=["time", "tic"])
        result = result.reset_index(drop=True)
        self.dataframe = result

        self.save_data(save_path)

        print(
            f"Download complete! Dataset saved to {save_path}. \nShape of DataFrame: {self.dataframe.shape}"
        )

    def preprocess_to_ohlcv(self, df, time_interval="60S"):
        df = df[["date", "time_m", "sym_root", "size", "price"]].copy()
        if df.empty:
            return pd.DataFrame(
                columns=["time", "open", "high", "low", "close", "volume", "tic"]
            )

        freq = _normalize_resample_freq(str(time_interval))
        df["time"] = _parse_wrds_timestamps(df["date"], df["time_m"])
        frames = []
        for tic, temp_df in df.groupby("sym_root", sort=True):
            temp_indexed = temp_df.set_index("time")
            data_ohlc = temp_indexed["price"].resample(freq).ohlc()
            data_ohlc["volume"] = temp_indexed["size"].resample(freq).sum()
            data_ohlc["tic"] = tic
            frames.append(data_ohlc.reset_index())
        if not frames:
            return pd.DataFrame(
                columns=["time", "open", "high", "low", "close", "volume", "tic"]
            )
        return pd.concat(frames, ignore_index=True)

    def clean_data(self):
        df = self.dataframe[["time", "open", "high", "low", "close", "volume", "tic"]]
        if df.empty:
            self.dataframe = df.reset_index(drop=True)
            print("Data clean finished")
            return

        if df["time"].isna().any():
            raise ValueError(
                "Input dataframe contains missing values (NaT/NaN) in 'time' column."
            )
        if df["tic"].isna().any():
            raise ValueError(
                "Input dataframe contains missing values (NaN/None) in 'tic' column."
            )

        # remove 16:00:00 data without formatting every timestamp to Python strings
        time_col = df["time"]
        if time_col.dtype == np.dtype("datetime64[ns]"):
            is_1600 = (time_col.array.asi8 % _NS_PER_DAY) == _NS_1600
        elif pd.api.types.is_datetime64_any_dtype(time_col):
            is_1600 = (
                (time_col.dt.hour == 16)
                & (time_col.dt.minute == 0)
                & (time_col.dt.second == 0)
                & (time_col.dt.microsecond == 0)
                & (time_col.dt.nanosecond == 0)
            )
        else:
            is_1600 = time_col.astype(str).str.endswith("16:00:00")
        if is_1600.any():
            df = df.loc[~is_1600]
        if df.empty:
            self.dataframe = df.reset_index(drop=True)
            print("Data clean finished")
            return

        time_codes, normal_time = pd.factorize(df["time"], sort=True)
        tic_codes, tic_list = pd.factorize(df["tic"], sort=True)
        n_times = len(normal_time)
        n_tics = len(tic_list)

        # Scatter into a contiguous (N, T, 5) NumPy panel (missing slots have NaN OHLC, 0 volume)
        ohlcv = np.full((n_tics, n_times, 5), np.nan, dtype=np.float64)
        ohlcv[:, :, 4] = 0.0
        vals = df[["open", "high", "low", "close", "volume"]].to_numpy(
            dtype=np.float64, copy=False
        )
        ohlcv[tic_codes, time_codes] = vals

        # Vectorized forward-fill with per-ticker leading backfill (0.0 if all missing)
        missing = (
            (ohlcv[:, :, 4] == 0.0)
            | np.isnan(ohlcv[:, :, 4])
            | np.isnan(ohlcv[:, :, 3])
        )
        if missing.any():
            close = ohlcv[:, :, 3]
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

            filled_missing = filled_close[missing]
            ohlcv[:, :, 0][missing] = filled_missing
            ohlcv[:, :, 1][missing] = filled_missing
            ohlcv[:, :, 2][missing] = filled_missing
            ohlcv[:, :, 3] = filled_close
            ohlcv[:, :, 4][missing] = 0.0

        flat_ohlcv = ohlcv.reshape(n_tics * n_times, 5)
        tiled_times = normal_time.take(
            np.tile(np.arange(n_times, dtype=np.intp), n_tics)
        )
        df = pd.DataFrame(
            {
                "time": tiled_times,
                "open": flat_ohlcv[:, 0],
                "high": flat_ohlcv[:, 1],
                "low": flat_ohlcv[:, 2],
                "close": flat_ohlcv[:, 3],
                "volume": flat_ohlcv[:, 4],
                "tic": np.repeat(tic_list, n_times),
            }
        )
        assert np.isnan(np.min(flat_ohlcv)) == False
        print("Data clean finished")
        self.dataframe = df

    def get_trading_days(self, start, end):
        nyse = _get_nyse_calendar()
        # df = nyse.sessions_in_range(
        #     pd.Timestamp(start, tz=pytz.UTC), pd.Timestamp(end, tz=pytz.UTC)
        # )
        df = nyse.date_range_htf("1D", pd.Timestamp(start), pd.Timestamp(end))

        return [str(day)[:10] for day in df]

    def data_fetch_wrds(
        self,
        date="2021-05-01",
        stock_set=("AAPL"),
        filter_shares=0,
        time_interval=60,
    ):
        # start_date, end_date should be in the same year
        current_date = datetime.datetime.strptime(date, "%Y-%m-%d")
        lib = "taqm_" + str(current_date.year)  # taqm_2021
        table = "ctm_" + current_date.strftime("%Y%m%d")  # ctm_20210501

        parm = {"syms": stock_set, "num_shares": filter_shares}
        try:
            data = self.db.raw_sql(
                "select * from "
                + lib
                + "."
                + table
                + " where sym_root in %(syms)s and time_m between '9:30:00' and '16:00:00' and size > %(num_shares)s and sym_suffix is null",
                params=parm,
            )
            if_empty = False
            return data, if_empty
        except:
            print("Data for date: " + date + " error")
            if_empty = True
            return None, if_empty

    # def add_technical_indicator(self, df, tech_indicator_list = [
    #         'macd', 'boll_ub', 'boll_lb', 'rsi_30', 'dx_30',
    #         'close_30_sma', 'close_60_sma']):
    #     df = df.rename(columns={'time':'date'})
    #     df = df.copy()
    #     df = df.sort_values(by=['tic', 'date'])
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
    #             temp_indicator['tic'] = unique_ticker[i]
    #             # print(len(df[df.tic == unique_ticker[i]]['date'].to_list()))
    #             temp_indicator['date'] = df[df.tic == unique_ticker[i]]['date'].to_list()
    #             indicator_df = indicator_df.append(
    #                 temp_indicator, ignore_index=True
    #             )
    #         df = df.merge(indicator_df[['tic', 'date', indicator]], on=['tic', 'date'], how='left')
    #     df = df.sort_values(by=['date', 'tic'])
    #     print('Succesfully add technical indicators')
    #     return df

    # def calculate_turbulence(self,data, time_period=252):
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
    #             ]
    #         # Drop tickers which has number missing values more than the "oldest" ticker
    #         filtered_hist_price = hist_price.iloc[hist_price.isna().sum().min():].dropna(axis=1)
    #
    #         cov_temp = filtered_hist_price.cov()
    #         current_temp = current_price[[x for x in filtered_hist_price]] - np.mean(filtered_hist_price, axis=0)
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
    # def add_turbulence(self,data, time_period=252):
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

    # def add_vix(self, data):
    #     vix_df = self.download_data(['vix'], self.start, self.end_date, self.time_interval)
    #     cleaned_vix = self.clean_data(vix_df)
    #     vix = cleaned_vix[['date','close']]
    #
    #     df = data.copy()
    #     df = df.merge(vix, on="date")
    #     df = df.sort_values(["date", "tic"]).reset_index(drop=True)
    #
    #     return df

    # def df_to_array(self,df,tech_indicator_list):
    #     unique_ticker = df.tic.unique()
    #     print(unique_ticker)
    #     if_first_time = True
    #     for tic in unique_ticker:
    #         if if_first_time:
    #             price_array = df[df.tic==tic][['close']].values
    #             #price_ary = df[df.tic==tic]['close'].values
    #             tech_array = df[df.tic==tic][tech_indicator_list].values
    #             risk_array = df[df.tic==tic]['turbulence'].values
    #             if_first_time = False
    #         else:
    #             price_array = np.hstack([price_array, df[df.tic==tic][['close']].values])
    #             tech_array = np.hstack([tech_array, df[df.tic==tic][tech_indicator_list].values])
    #     print('Successfully transformed into array')
    #     return price_array, tech_array, risk_array
