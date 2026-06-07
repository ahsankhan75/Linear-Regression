OK_FORMAT = "ok"

test = {
    "name": "q10",
    "points": 3,
    "suites": [
        {
            "cases": [
                {
                    "code": r"""
                    >>> # Check that all four variables exist
                    >>> 'X_train' in globals() and 'X_test' in globals() and 'y_train' in globals() and 'y_test' in globals()
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },
                {
                    "code": r"""
                    >>> # Check that X and y are the correct types (DataFrame and Series)
                    >>> import pandas as pd
                    >>> isinstance(X_train, pd.DataFrame) and isinstance(X_test, pd.DataFrame)
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },
                {
                    "code": r"""
                    >>> # Check y types
                    >>> isinstance(y_train, pd.Series) and isinstance(y_test, pd.Series)
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },
                {
                    "code": r"""
                    >>> # Check Train size is approximately 80% (allowing small float variance)
                    >>> total = len(X_train) + len(X_test)
                    >>> frac = len(X_train) / total
                    >>> abs(frac - 0.8) < 0.01
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },
                {
                    "code": r"""
                    >>> # Check Test size is approximately 20%
                    >>> total = len(X_train) + len(X_test)
                    >>> frac = len(X_test) / total
                    >>> abs(frac - 0.2) < 0.01
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },
                {
                    "code": r"""
                    >>> # Check for Data Leakage: Train and Test indices must be completely disjoint
                    >>> set(X_train.index).isdisjoint(set(X_test.index))
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },
                {
                    "code": r"""
                    >>> # Verify Alignment: Lengths of X and y must match in both sets
                    >>> len(X_train) == len(y_train) and len(X_test) == len(y_test)
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },
                {
                    "code": r"""
                    >>> # Verify the Target Variable is NOT in the feature set X
                    >>> 'Heart Attack Risk' not in X_train.columns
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