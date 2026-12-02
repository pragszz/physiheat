"""Stage 1 Freiburg inputs: DEM estimate and forcing conversion (needs the HTC-NN archive; skipped without it)."""
import os
from pathlib import Path

import numpy as np
import pytest

ARCHIVE = Path(os.environ.get("HTCNN_ARCHIVE", Path.home() / "Downloads" / "HTC-NN_data"))
pytestmark = pytest.mark.skipif(not (ARCHIVE / "forcing_data").is_dir(), reason="HTC-NN archive not present")


def test_dem_estimate_close_to_real_dem():
    from physiheat.data import freiburg as F
    r = F.validate_dem(ARCHIVE)
    assert r["dem_mae_m"] < 0.5 and abs(r["bldg_h_est_mean_m"] - r["bldg_h_true_mean_m"]) < 0.5


def test_forcing_is_utc_and_end_of_hour():
    """ElevationAngle at dt equals the sun at dt read as UTC (so no CET shift), and units are converted."""
    from physiheat.data import freiburg as F
    t = F.forcing_table(ARCHIVE, ["2019-07-24"])
    assert len(t) == 24 and (t.time_local.dt.minute == 0).all()
    noon = t[t.time_local.dt.hour == 12].iloc[0]
    assert 55 < noon.sun_alt < 65 and 180 < noon.sun_az < 200       # 12 UTC = just after solar noon (11:30 UTC)
    assert 900 < noon.pressure < 1050                                  # kPa -> hPa
    assert np.isfinite(t[["ta", "rh", "global_rad", "ws"]].to_numpy()).all()
