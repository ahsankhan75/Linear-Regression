OK_FORMAT = "ok"

test = {
    "name": "q3",
    "points": 3,
    "suites": [
        {
            "cases": [

                # Check variable exists
                {
                    "code": r"""
                    >>> 'column_types' in globals()
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },

                # Check type is Pandas Series
                {
                    "code": r"""
                    >>> import pandas as pd
                    >>> isinstance(column_types, pd.Series)
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },

                # Check it matches df.dtypes exactly
                {
                    "code": r"""
                    >>> column_types.equals(df.dtypes)
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },

                # Check important columns exist
                {
                    "code": r"""
                    >>> all(col in column_types.index for col in ['Age', 'Cholesterol', 'Heart Rate', 'Heart Attack Risk'])
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },

                # Check those columns are numeric
                {
                    "code": r"""
                    >>> all(column_types[col].kind in ['i','f'] for col in ['Age', 'Cholesterol', 'Heart Rate', 'Heart Attack Risk'])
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