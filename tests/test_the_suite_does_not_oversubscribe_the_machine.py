"""The cap in conftest.py has to actually reach the BLAS library.

An environment variable set after numpy has loaded changes nothing and
reports nothing, so the cap is checked where it matters: on the thread
pool numpy is really using in this process.

Whether that pool is VISIBLE depends on which BLAS numpy was built
against, and that is not the same question as whether the cap holds.
The distinction is enforced below rather than collapsed: unverifiable
skips and says so, violated fails, and unverifiable on Linux -- the
lane that gates the deploy and the arch the production image runs --
fails too, because there the pool is readable and its absence means
the check has broken.
"""

import os
import sys

import pytest


def test_blas_runs_one_thread_per_test_process():
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        pytest.skip("the caller asked for a different thread count")
    threadpoolctl = pytest.importorskip("threadpoolctl")
    import numpy as np

    np.ones((8, 8)) @ np.ones((8, 8))
    pools = [p for p in threadpoolctl.threadpool_info()
             if p.get("user_api") == "blas"]
    if not pools:
        # threadpoolctl reads the thread API of a known set of BLAS
        # libraries. Apple's Accelerate is not one of them, so numpy
        # 2.5.4 built against it reports an EMPTY list: the cap is
        # UNVERIFIABLE here, not violated. Asserting on that made this
        # file red on every macOS checkout while saying nothing
        # whatever about the cap -- a failure that carries no
        # information, which is how it came to be ignored.
        #
        # It is not allowed to be invisible where it counts. The CI
        # lane and the production image both build numpy against
        # OpenBLAS, which threadpoolctl does read, so on Linux an
        # empty list means the check itself has stopped working and
        # must fail rather than skip -- otherwise the guard retires
        # without anyone deciding to.
        assert sys.platform != "linux", (
            "numpy reported no BLAS pool on Linux, where it is built "
            "against OpenBLAS and threadpoolctl can read it; the cap "
            "is now unverifiable in the lane that matters")
        pytest.skip(
            f"threadpoolctl cannot introspect this BLAS (platform "
            f"{sys.platform}, numpy {np.__version__}); the cap is "
            f"unverifiable here, not broken")
    wide = {p.get("internal_api"): p["num_threads"]
            for p in pools if p["num_threads"] != 1}
    assert not wide, (
        "BLAS started more than one thread per test process, so the cap "
        "in tests/conftest.py ran after numpy was imported", wide)
