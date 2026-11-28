"""Test collection rules."""
import os

# tests/test_gbrain_live.py runs a real GBrain (third-party code) and is opt-in:
# it is not collected, so not counted as skipped either, unless
# CORTEX_TEST_GBRAIN_SRC names a GBrain checkout. See its docstring.
collect_ignore = [] if os.environ.get("CORTEX_TEST_GBRAIN_SRC") else ["test_gbrain_live.py"]
