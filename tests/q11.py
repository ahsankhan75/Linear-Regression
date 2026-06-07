OK_FORMAT = "ok"

test = {
    "name": "q11",
    "points": 3,
    "suites": [
        {
            "cases": [
                {
                    "code": r"""
                    >>> # Check if scaler is defined and is a StandardScaler
                    >>> from sklearn.preprocessing import StandardScaler
                    >>> isinstance(scaler, StandardScaler)
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },
                {
                    "code": r"""
                    >>> # Check if X_train is still a DataFrame
                    >>> import pandas as pd
                    >>> isinstance(X_train, pd.DataFrame)
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },
                {
                    "code": r"""
                    >>> # Check if 'Age' is scaled (Mean approx 0, Std approx 1)
                    >>> # We use 1e-3 tolerance for std to account for ddof=0 (sklearn) vs ddof=1 (pandas) mismatch
                    >>> abs(X_train['Age'].mean()) < 1e-6 and abs(X_train['Age'].std() - 1) < 1e-3
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },
                {
                    "code": r"""
                    >>> # Check if 'Cholesterol' is scaled
                    >>> abs(X_train['Cholesterol'].mean()) < 1e-6
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },
                {
                    "code": r"""
                    >>> # CRITICAL: Binary columns (e.g., Diabetes) must NOT be scaled
                    >>> # Diabetes is 0/1. If scaled, it would be floats centered at 0.
                    >>> set(X_train['Diabetes'].unique()).issubset({0, 1, 0.0, 1.0})
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },
                {
                    "code": r"""
                    >>> # Check X_test is transformed using TRAIN stats
                    >>> abs(X_test['Age'].mean() - X_train['Age'].mean()) > 0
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