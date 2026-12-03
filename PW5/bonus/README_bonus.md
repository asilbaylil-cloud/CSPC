# PW5 bonus — simulated smartphone seismometer

**This is a simulation, not a real smartphone experiment.** No physical drops
or phone measurements were performed.

Modelled setup:
- 1.5 kg water bottle (approximate mass)
- drop heights: 10, 20, 40 and 80 cm
- phone-to-impact distance: assumed to be about 1 m
- synthetic accelerometer signal with gravity baseline, irregular sampling,
  small noise and damped impact pulses

Run from this directory:
```bash
python simulate_phone.py
python analyse_phone.py
```

Processing: `np.diff(t)`, `np.interp`, gravity removal, 1–15 Hz band-pass
filtering, Hilbert envelope, peak detection, `M_phone = log10(A/A1)`, and
comparison with drop energy `mgh`.

The increasing trend is illustrative and depends on the assumed synthetic
impact-response model. Do not describe these results as real measurements.
