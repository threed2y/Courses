
import sqlite3
import requests
import pandas as pd


class AlphaVantageAPI:
    """Get daily stock data from Alpha Vantage."""

    def __init__(self, api_key="demo"):
        self.__api_key = api_key

    def get_daily(self, ticker, output_size="full"):
        """Download daily stock data and return a DataFrame."""

        url = (
            "https://www.alphavantage.co/query?"
            "function=TIME_SERIES_DAILY"
            f"&symbol={ticker}"
            f"&outputsize={output_size}"
            f"&apikey={self.__api_key}"
        )

        response = requests.get(url)
        data = response.json()

        if "Time Series (Daily)" not in data:
            raise ValueError(
                f"Could not retrieve data for {ticker}. "
                f"API response: {data}"
            )

        df = pd.DataFrame(data["Time Series (Daily)"]).T

        df.columns = [
            col.split(". ", 1)[1] for col in df.columns
        ]

        df = df.astype(float)
        df.index = pd.to_datetime(df.index)
        df.index.name = "date"

        df = df[
            ["open", "high", "low", "close", "volume"]
        ]

        df = df.sort_index()

        return df


class SQLRepository:
    """Store and retrieve stock data using SQLite."""

    def __init__(self, connection):
        self.connection = connection

    def insert_table(self, table_name, records, if_exists="fail"):
        """Insert records into an SQLite table."""

        try:
            records.to_sql(
                table_name,
                self.connection,
                if_exists=if_exists,
                index=True,
                index_label="date"
            )

            return {
                "records_inserted": len(records),
                "transaction_successful": True
            }

        except Exception:
            return {
                "records_inserted": 0,
                "transaction_successful": False
            }

    def read_table(self, table_name, limit=None):
        """Read records from an SQLite table."""

        query = f'SELECT * FROM "{table_name}"'

        if limit is not None:
            query += f" LIMIT {int(limit)}"

        df = pd.read_sql(
            query,
            self.connection,
            parse_dates=["date"],
            index_col="date"
        )

        return df


def wrangle_data(data):
    """Clean stock data and prepare it for analysis."""

    df = pd.DataFrame(data).copy()

    df.index = pd.to_datetime(df.index)
    df.index.name = "date"

    df = df.sort_index()
    df.columns = df.columns.str.lower()

    df = df.apply(pd.to_numeric, errors="coerce")
    df = df[~df.index.duplicated(keep="last")]
    df = df.dropna()

    return df
