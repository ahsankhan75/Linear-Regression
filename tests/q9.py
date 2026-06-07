OK_FORMAT = "ok"

test = {
    "name": "q9",
    "points": 3,
    "suites": [
        {
            "cases": [
                {
                    "code": r"""
                    >>> # The variable df must still be a DataFrame
                    >>> import pandas as pd
                    >>> isinstance(df, pd.DataFrame)
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },
                {
                    "code": r"""
                    >>> # Original categorical columns must be removed
                    >>> cols_to_check = ['Sex', 'Diet', 'Continent', 'Hemisphere']
                    >>> all(col not in df.columns for col in cols_to_check)
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },
                {
                    "code": r"""
                    >>> # Check for existence of new dummy columns
                    >>> # e.g., Sex had 2 values, so 1 dummy column (Sex_Male) should exist
                    >>> 'Sex_Male' in df.columns
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },
                {
                    "code": r"""
                    >>> # Diet had 3 values, so 2 dummy columns should exist
                    >>> diet_cols = [c for c in df.columns if c.startswith('Diet_')]
                    >>> len(diet_cols) == 2
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },
                {
                    "code": r"""
                    >>> # Continent had 6 values, so 5 dummy columns should exist
                    >>> cont_cols = [c for c in df.columns if c.startswith('Continent_')]
                    >>> len(cont_cols) == 5
                    True
                    """,
                    "hidden": False,
                    "locked": False
                },
                {
                    "code": r"""
                    >>> # Hemisphere had 2 values, so 1 dummy column should exist
                    >>> hem_cols = [c for c in df.columns if c.startswith('Hemisphere_')]
                    >>> len(hem_cols) == 1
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