"""Shared test setup.

One OpenMP thread for sklearn's HistGradientBoosting: on the tiny made-up tables the tests fit, starting and
syncing threads costs far more than the work (about 5x slower per fit on a 2-core machine). Set here, before
any test module imports sklearn, so it applies to the whole run; real training is unaffected.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
