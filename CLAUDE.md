# Weight Monitor

A Tkinter desktop app for logging daily body weight and analyzing trends.

**Repository:** https://github.com/ShunIguchi/weight_monitor.git

## Running

```
pip install -r requirements.txt
python app.py
```

## Structure

Single-file app in `app.py`:

- `WeightStore` — reads/writes `weight_data.csv` (gitignored; contains personal data).
- `WeightMonitorApp` — main window: add/delete entries, table (newest first), chart
  (daily entries + yearly average).
- `AnalysisWindow` — two-period comparison (mouse-drag or typed date ranges),
  descriptive stats, Yield %, Cp/Cpk against a target/tolerance spec, and a
  Welch's t-test between the two periods.
- `MLAnalysisWindow` — aggregates entries into weekly/monthly periods and flags
  unusual ones via a control chart (k-sigma) or Isolation Forest, plus a linear
  trend forecast with a 95% prediction interval.

`Daily_Weight_Record.xlsx` (gitignored) is an optional seed file: on first run
(no `weight_data.csv` yet) its data is imported automatically; the "Import Excel"
button on the main form re-merges it later without overwriting existing entries.

## Notes

- `weight_data.csv` and `Daily_Weight_Record.xlsx` are gitignored — they hold
  real personal weight data and should not be pushed to the (public) repo.
- No automated tests; changes have been verified with ad hoc smoke scripts
  during development rather than a committed test suite.
