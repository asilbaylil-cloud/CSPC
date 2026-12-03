"""Generate synthetic accelerometer data. This is NOT a real phone recording."""
import numpy as np
import pandas as pd
from pathlib import Path

out = Path(__file__).parent / "data" / "phone_simulated_raw.csv"
rng = np.random.default_rng(42)
dt = 0.01 * rng.uniform(0.92, 1.08, 6500)
t = np.cumsum(dt)
t -= t[0]
t = t[t <= 65]
a = np.full(t.shape, 9.81) + rng.normal(0, 0.035, t.size)

for h, t0 in zip([0.10, 0.20, 0.40, 0.80], [20, 32, 44, 56]):
    p = t - t0
    active = p >= 0
    amp = 1.6 * np.sqrt(h / 0.10)
    pulse = np.zeros_like(t)
    pulse[active] = amp * np.exp(-p[active] / 0.75) * np.sin(2*np.pi*6*p[active])
    onset = np.exp(-0.5 * (p / 0.035)**2)
    onset[p < 0] = 0
    a += pulse + 0.45 * amp * onset

out.parent.mkdir(exist_ok=True)
pd.DataFrame({"time_s": t, "acceleration_m_s2": a}).to_csv(out, index=False)
print("Saved synthetic recording:", out)
