OK_FORMAT = "ok"

test = {
    "name": "q1",
    "points": 2,
    "suites": [
        {
            "cases": [
                {
                    "code": r"""
                    >>> # The dataframe must exist and be a pandas DataFrame
                    >>> import pandas as pd
                    >>> isinstance(df, pd.DataFrame)
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },
                {
                    "code": r"""
                    >>> # The shape of the dataframe must be correct (8763 rows, 26 columns)
                    >>> df.shape == (8763, 26)
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },
                {
                    "code": r"""
                    >>> # Check if key columns are present
                    >>> required_cols = ['Patient ID', 'Age', 'Heart Attack Risk', 'Blood Pressure']
                    >>> all(col in df.columns for col in required_cols)
                    True
                    """,
                    "hidden": False,
                    "locked": False
                }
            ],
            "scored": True,
            "setup": "",
            "teardown": "",
            "type": "doctest"
        }
    ]
}