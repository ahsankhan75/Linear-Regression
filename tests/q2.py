OK_FORMAT = "ok"

test = {
    "name": "q2",
    "points": 2,
    "suites": [
        {
            "cases": [
                {
                    "code": r"""
                    >>> # The output must be a pandas DataFrame
                    >>> import pandas as pd
                    >>> isinstance(first_five_rows, pd.DataFrame)
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },
                {
                    "code": r"""
                    >>> # The shape must be exactly 5 rows by 26 columns
                    >>> first_five_rows.shape
                    (5, 26)
                    """,
                    "hidden": False,
                    "locked": False
                },
                {
                    "code": r"""
                    >>> # Verify the content matches the first 5 rows of the main dataframe
                    >>> pd.testing.assert_frame_equal(first_five_rows, df.iloc[:5])
                    >>> True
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