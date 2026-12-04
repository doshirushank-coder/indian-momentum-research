from importlib import import_module

import pytest


@pytest.mark.parametrize("module", ["duckdb", "kiteconnect", "pandas", "pyarrow"])
def test_required_dependency_imports(module):
    import_module(module)
