import numpy as np
import pandas as pd
import pytest

from ttf.data.io import load_data
from ttf.data.profiling import date_formats
from ttf.demo import demo_config, simulate_nsclc


def reference_survival_data() -> pd.DataFrame:
    """Data set used to obtain the R (survival 3.5-8) reference values stored in the tests."""
    rng = np.random.default_rng(1)
    n = 300
    x1 = rng.binomial(1, .4, n)
    x2 = rng.normal(size=n)
    lin = 0.5 * x1 - 0.3 * x2
    t = np.ceil(rng.exponential(10 * np.exp(-lin)))
    c = np.ceil(rng.uniform(2, 30, n))
    time = np.minimum(t, c)
    ev = (t <= c).astype(int)
    w = rng.uniform(0.3, 3, n)
    st = rng.integers(0, 3, n)
    return pd.DataFrame(dict(time=time, ev=ev, x1=x1, x2=x2, w=w, st=st))


@pytest.fixture(scope="session")
def ref_data():
    return reference_survival_data()


@pytest.fixture(scope="session")
def demo(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "demo_nsclc.csv"
    simulate_nsclc().to_csv(path, index=False)
    df, meta = load_data(str(path))
    cfg = demo_config()
    cfg.data.sha256 = meta["sha256"]
    cfg.data.date_formats = date_formats(df)
    return df, cfg, path
