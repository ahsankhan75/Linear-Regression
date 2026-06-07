OK_FORMAT = "ok"

test = {
    "name": "q4",
    "points": 3,
    "suites": [
        {
            "cases": [
                {
                    "code": r"""
                    >>> # Check if missing_counts is defined and is a Pandas Series
                    >>> import pandas as pd
                    >>> isinstance(missing_counts, pd.Series)
                    True
                    """,
                    "hidden": False, "locked": False
                },
                {
                    "code": r"""
                    >>> # Check if missing_counts correctly calculated the values (all should be 0)
                    >>> missing_counts.sum() == 0
                    True
                    """,
                    "hidden": False, "locked": False
                },
                {
                    "code": r"""
                    >>> # Check if df is still a valid Pandas DataFrame
                    >>> isinstance(df, pd.DataFrame)
                    True
                    """,
                    "hidden": False, "locked": False
                },
                {
                    "code": r"""
                    >>> # Verify df has no missing values left
                    >>> df.isnull().sum().sum() == 0
                    True
                    """,
                    "hidden": False, "locked": False
                },
                {
                    "code": r"""
                    >>> 
                    >>> 
                    >>> len(df) == 8763 and df.shape[1] == 26
                    True
                    """,
                    "hidden": False, "locked": False
                }
            ],
            "scored": True, "setup": "", "teardown": "", "type": "doctest"
        }
    ]
}