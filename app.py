"""Weight Monitor - a small desktop app to log body weight over time.

Lets you type a weight, pick a date from a calendar, save the entry,
and see a chart of all entries (date on the x-axis, weight on the y-axis)
with a yearly average trend, plus analysis and ML analysis windows.
"""

import csv
import os
import statistics
from datetime import date, datetime, timedelta

import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox

import openpyxl
from tkcalendar import DateEntry
from scipy import stats as scipy_stats
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.dates as mdates
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.widgets import SpanSelector

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(APP_DIR, "weight_data.csv")
EXCEL_FILE = os.path.join(APP_DIR, "Daily_Weight_Record.xlsx")

# Categorical palette, fixed order.
SERIES_COLOR = "#2a78d6"    # blue - daily entries / period A
MONTHLY_COLOR = "#1baf7a"   # aqua - monthly aggregation (ML analysis)
YEARLY_COLOR = "#eda100"    # yellow - yearly average / forecast trend
PERIOD_A_COLOR = "#2a78d6"  # blue
PERIOD_B_COLOR = "#e34948"  # red
ANOMALY_COLOR = "#e34948"   # red - flagged/critical points
GRID_COLOR = "#d9d9d6"
TEXT_SECONDARY = "#52514e"
TEXT_PRIMARY = "#0b0b0b"
CHART_SURFACE = "#fcfcfb"


def yearly_averages(entries):
    """Average weight per year, plotted at the middle of the year."""
    buckets = {}
    for e in entries:
        buckets.setdefault(e["date"].year, []).append(e["weight"])
    return [
        (date(y, 7, 1), sum(ws) / len(ws))
        for y, ws in sorted(buckets.items())
    ]


def aggregate_periods(entries, granularity):
    """Groups entries into weekly or monthly periods.

    Returns a list of dicts sorted chronologically, one per period:
    label, mid_date (for plotting/fitting), start, end, count, mean, std.
    """
    buckets = {}
    for e in entries:
        d = e["date"]
        if granularity == "weekly":
            key = d.isocalendar()[:2]  # (iso_year, iso_week)
        else:
            key = (d.year, d.month)
        buckets.setdefault(key, []).append(e)

    periods = []
    for key, items in sorted(buckets.items()):
        items = sorted(items, key=lambda e: e["date"])
        weights = [e["weight"] for e in items]

        if granularity == "weekly":
            y, w = key
            monday = date.fromisocalendar(y, w, 1)
            mid_date = monday + timedelta(days=3)
            label = f"{y}-W{w:02d}"
        else:
            y, m = key
            mid_date = date(y, m, 15)
            label = f"{y}-{m:02d}"

        periods.append({
            "label": label,
            "mid_date": mid_date,
            "start": items[0]["date"],
            "end": items[-1]["date"],
            "count": len(weights),
            "mean": statistics.mean(weights),
            "std": statistics.pstdev(weights) if len(weights) > 1 else 0.0,
        })
    return periods


def detect_anomalies_control_chart(periods, k=3.0):
    """Flags periods whose mean is more than k standard deviations from the
    overall mean of period means (a Shewhart-style individuals control chart).
    Returns (flags, scores) where scores are in sigma units."""
    means = [p["mean"] for p in periods]
    if len(means) < 2:
        return [False] * len(periods), [0.0] * len(periods)

    center = statistics.mean(means)
    sigma = statistics.stdev(means)
    if sigma == 0:
        return [False] * len(periods), [0.0] * len(periods)

    scores = [(m - center) / sigma for m in means]
    flags = [abs(s) > k for s in scores]
    return flags, scores


def detect_anomalies_isolation_forest(periods, contamination=0.1):
    """Flags periods using IsolationForest on (mean, spread, sample size).
    Returns (flags, scores) where lower scores are more anomalous."""
    if len(periods) < 5:
        return [False] * len(periods), [0.0] * len(periods)

    x = np.array([[p["mean"], p["std"], p["count"]] for p in periods])
    x_scaled = StandardScaler().fit_transform(x)

    model = IsolationForest(contamination=contamination, random_state=42)
    labels = model.fit_predict(x_scaled)
    scores = model.decision_function(x_scaled)
    flags = [label == -1 for label in labels]
    return flags, scores.tolist()


def fit_trend_forecast(periods, horizon_periods, granularity, fit_window=None):
    """Fits a linear trend on period means and extrapolates forward.

    Returns fitted line points, forecast points with a 95% prediction
    interval, and the trend slope per day - or None if there isn't enough
    data to fit a meaningful line.
    """
    data = periods[-fit_window:] if fit_window else periods
    if len(data) < 3:
        return None

    x = np.array([p["mid_date"].toordinal() for p in data], dtype=float)
    y = np.array([p["mean"] for p in data], dtype=float)
    n = len(x)

    xbar = x.mean()
    sxx = float(np.sum((x - xbar) ** 2))
    if sxx == 0:
        return None

    slope, intercept = np.polyfit(x, y, 1)
    y_fit = intercept + slope * x
    dof = n - 2
    if dof <= 0:
        return None

    residual_std = float(np.sqrt(np.sum((y - y_fit) ** 2) / dof))
    t_crit = float(scipy_stats.t.ppf(0.975, dof))

    step_days = 30 if granularity == "monthly" else 7
    last_date = data[-1]["mid_date"]
    future_dates = [last_date + timedelta(days=step_days * i) for i in range(1, horizon_periods + 1)]
    x_future = np.array([d.toordinal() for d in future_dates], dtype=float)
    y_future = intercept + slope * x_future

    se_pred = residual_std * np.sqrt(1 + 1 / n + (x_future - xbar) ** 2 / sxx)
    margin = t_crit * se_pred

    return {
        "fit_x": [p["mid_date"] for p in data],
        "fit_y": y_fit.tolist(),
        "future_x": future_dates,
        "future_y": y_future.tolist(),
        "future_lower": (y_future - margin).tolist(),
        "future_upper": (y_future + margin).tolist(),
        "slope_per_day": float(slope),
    }


def _find_columns(header_row):
    """Locate the date/weight columns by header text, case-insensitively."""
    date_idx = weight_idx = None
    for i, val in enumerate(header_row):
        if val is None:
            continue
        text = str(val).strip().lower()
        if "date" in text:
            date_idx = i
        elif "weight" in text:
            weight_idx = i
    return date_idx, weight_idx


def import_from_excel(path):
    """Reads (date, weight) rows from an Excel workbook like Daily_Weight_Record.xlsx."""
    entries = []
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb.active
    rows = ws.iter_rows(values_only=True)
    header = next(rows, None)
    if header is None:
        return entries

    date_idx, weight_idx = _find_columns(header)
    if date_idx is None or weight_idx is None:
        return entries

    for row in rows:
        d = row[date_idx] if date_idx < len(row) else None
        w = row[weight_idx] if weight_idx < len(row) else None
        if d is None or w is None:
            continue
        if isinstance(d, datetime):
            d = d.date()
        elif not isinstance(d, date):
            continue
        try:
            w = float(w)
        except (TypeError, ValueError):
            continue
        if w <= 0:
            continue
        entries.append({"date": d, "weight": w})
    return entries


def merge_entries(existing, imported):
    """Combines two entry lists, keeping existing entries as-is on date clashes."""
    existing_dates = {e["date"] for e in existing}
    merged = list(existing)
    for e in imported:
        if e["date"] not in existing_dates:
            merged.append(e)
            existing_dates.add(e["date"])
    merged.sort(key=lambda e: e["date"])
    return merged


def style_axes(ax):
    ax.grid(False)
    ax.tick_params(colors=TEXT_SECONDARY)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID_COLOR)
    ax.spines["bottom"].set_color(GRID_COLOR)


class WeightStore:
    """Reads and writes weight entries to a CSV file."""

    def __init__(self, path):
        self.path = path

    def load(self):
        entries = []
        if os.path.exists(self.path):
            with open(self.path, newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if header is not None:
                    date_idx, weight_idx = _find_columns(header)
                    if date_idx is not None and weight_idx is not None:
                        for row in reader:
                            if date_idx >= len(row) or weight_idx >= len(row):
                                continue
                            try:
                                d = datetime.strptime(row[date_idx].strip(), "%Y-%m-%d").date()
                                w = float(row[weight_idx])
                            except (ValueError, AttributeError):
                                continue
                            entries.append({"date": d, "weight": w})
        entries.sort(key=lambda e: e["date"])
        return entries

    def save(self, entries):
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["date", "weight"])
            writer.writeheader()
            for e in sorted(entries, key=lambda e: e["date"]):
                writer.writerow({"date": e["date"].strftime("%Y-%m-%d"), "weight": e["weight"]})


class WeightMonitorApp(ttk.Frame):
    def __init__(self, master):
        super().__init__(master, padding=12)
        self.master = master
        self.store = WeightStore(DATA_FILE)
        self.entries = self.store.load()
        self.analysis_window = None

        # First run (no saved data yet): seed from the Excel file if present.
        if not os.path.exists(DATA_FILE) and os.path.exists(EXCEL_FILE):
            imported = import_from_excel(EXCEL_FILE)
            if imported:
                self.entries = imported
                self.store.save(self.entries)

        self.grid(row=0, column=0, sticky="nsew")
        master.columnconfigure(0, weight=1)
        master.rowconfigure(0, weight=1)

        self._build_input_row()
        self._build_body()

        self._refresh_table()
        self._refresh_chart()

    # ---------- UI construction ----------

    def _build_input_row(self):
        row = ttk.Frame(self)
        row.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 10))

        ttk.Label(row, text="Weight (kg):").pack(side="left")
        self.weight_var = tk.StringVar()
        weight_entry = ttk.Entry(row, textvariable=self.weight_var, width=10)
        weight_entry.pack(side="left", padx=(4, 16))

        ttk.Label(row, text="Date:").pack(side="left")
        self.date_entry = DateEntry(row, width=12, date_pattern="yyyy-mm-dd", maxdate=datetime.now())
        self.date_entry.pack(side="left", padx=(4, 16))

        add_btn = ttk.Button(row, text="Add Entry", command=self._on_add)
        add_btn.pack(side="left")

        analysis_btn = ttk.Button(row, text="Analysis", command=self._open_analysis)
        analysis_btn.pack(side="right")

        import_btn = ttk.Button(row, text="Import Excel", command=self._on_import_excel)
        import_btn.pack(side="right", padx=(0, 8))

        weight_entry.bind("<Return>", lambda _e: self._on_add())
        weight_entry.focus_set()

    def _build_body(self):
        body = ttk.Frame(self)
        body.grid(row=1, column=0, columnspan=2, sticky="nsew")
        self.rowconfigure(1, weight=1)
        self.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        # Left: table of entries
        table_frame = ttk.Frame(body)
        table_frame.grid(row=0, column=0, sticky="ns", padx=(0, 12))

        self.tree = ttk.Treeview(table_frame, columns=("date", "weight"), show="headings", height=18)
        self.tree.heading("date", text="Date")
        self.tree.heading("weight", text="Weight (kg)")
        self.tree.column("date", width=100, anchor="center")
        self.tree.column("weight", width=90, anchor="center")
        self.tree.pack(side="top", fill="y")

        del_btn = ttk.Button(table_frame, text="Delete Selected", command=self._on_delete)
        del_btn.pack(side="top", fill="x", pady=(6, 0))

        # Right: chart
        chart_frame = ttk.Frame(body)
        chart_frame.grid(row=0, column=1, sticky="nsew")

        self.figure = Figure(figsize=(6, 5), dpi=100, facecolor=CHART_SURFACE)
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=chart_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    # ---------- Actions ----------

    def _on_add(self):
        raw = self.weight_var.get().strip()
        try:
            weight = float(raw)
            if weight <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid weight", "Please enter a positive number for weight.")
            return

        entry_date = self.date_entry.get_date()

        # Replace an existing entry for the same date, if any.
        self.entries = [e for e in self.entries if e["date"] != entry_date]
        self.entries.append({"date": entry_date, "weight": weight})
        self.entries.sort(key=lambda e: e["date"])

        self.store.save(self.entries)
        self.weight_var.set("")
        self._refresh_table()
        self._refresh_chart()

    def _on_delete(self):
        selected = self.tree.selection()
        if not selected:
            return
        # The table lists entries newest-first, so map its row index back
        # onto self.entries (kept oldest-first internally).
        row_index = self.tree.index(selected[0])
        index = len(self.entries) - 1 - row_index
        del self.entries[index]
        self.store.save(self.entries)
        self._refresh_table()
        self._refresh_chart()

    def _on_import_excel(self):
        if not os.path.exists(EXCEL_FILE):
            messagebox.showerror(
                "File not found",
                f"Could not find {os.path.basename(EXCEL_FILE)} in the app folder.",
            )
            return

        imported = import_from_excel(EXCEL_FILE)
        if not imported:
            messagebox.showinfo("Import Excel", "No valid rows found in the Excel file.")
            return

        before = len(self.entries)
        self.entries = merge_entries(self.entries, imported)
        added = len(self.entries) - before

        self.store.save(self.entries)
        self._refresh_table()
        self._refresh_chart()
        messagebox.showinfo(
            "Import Excel",
            f"Imported {added} new entr{'y' if added == 1 else 'ies'} from Excel.\n"
            "Existing entries were left unchanged.",
        )

    def _open_analysis(self):
        if self.analysis_window is not None and self.analysis_window.winfo_exists():
            self.analysis_window.lift()
            self.analysis_window.focus_force()
            return
        self.analysis_window = AnalysisWindow(self.master, self)

    # ---------- Rendering ----------

    def _refresh_table(self):
        self.tree.delete(*self.tree.get_children())
        for e in reversed(self.entries):
            self.tree.insert("", "end", values=(e["date"].strftime("%Y-%m-%d"), f"{e['weight']:.1f}"))

    def _refresh_chart(self):
        self.ax.clear()
        has_data = bool(self.entries)

        if has_data:
            dates = [e["date"] for e in self.entries]
            weights = [e["weight"] for e in self.entries]
            # Thin, muted backdrop so the averages read as the trend on top of it.
            self.ax.plot(
                dates, weights,
                color=SERIES_COLOR, linewidth=0.7, alpha=0.35,
                marker="o", markersize=1.5,
                markerfacecolor=SERIES_COLOR, markeredgewidth=0,
                label="Daily entries", zorder=1,
            )

            yearly = yearly_averages(self.entries)
            if len(yearly) > 1:
                y_dates, y_weights = zip(*yearly)
                self.ax.plot(
                    y_dates, y_weights,
                    color=YEARLY_COLOR, linewidth=2.2,
                    marker="^", markersize=5,
                    markerfacecolor=YEARLY_COLOR, markeredgecolor=CHART_SURFACE, markeredgewidth=0.6,
                    label="Yearly average", zorder=2,
                )

            self.ax.xaxis_date()
            self.ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
            self.figure.autofmt_xdate(rotation=30, ha="right")
            self.ax.legend(loc="best", frameon=False, fontsize=9)
        else:
            self.ax.text(0.5, 0.5, "No entries yet", ha="center", va="center",
                         color=TEXT_SECONDARY, transform=self.ax.transAxes)

        self.ax.set_xlabel("Date", color=TEXT_PRIMARY)
        self.ax.set_ylabel("Weight (kg)", color=TEXT_PRIMARY)
        self.ax.set_title("Weight over time", color=TEXT_PRIMARY)
        style_axes(self.ax)

        self.figure.tight_layout()
        self.canvas.draw()


def compute_period_stats(entries, start, end):
    """Basic statistics for entries within [start, end], or None if empty."""
    weights = [e["weight"] for e in entries if start <= e["date"] <= end]
    if not weights:
        return None
    return {
        "count": len(weights),
        "average": statistics.mean(weights),
        "stdev": statistics.stdev(weights) if len(weights) >= 2 else None,
        "max": max(weights),
        "min": min(weights),
    }


def compute_capability(stats, target, tolerance):
    """Cp/Cpk against spec limits target +/- tolerance. None if inputs are unusable."""
    if stats is None or stats["stdev"] is None or stats["stdev"] <= 0:
        return None, None
    if target is None or tolerance is None or tolerance <= 0:
        return None, None

    usl = target + tolerance
    lsl = target - tolerance
    sigma = stats["stdev"]
    mean = stats["average"]

    cp = (usl - lsl) / (6 * sigma)
    cpk = min((usl - mean) / (3 * sigma), (mean - lsl) / (3 * sigma))
    return cp, cpk


def compute_yield_percent(entries, start, end, target, tolerance):
    """% of a period's data points that fall within target +/- tolerance."""
    weights = [e["weight"] for e in entries if start <= e["date"] <= end]
    if not weights or target is None or tolerance is None or tolerance <= 0:
        return None

    lsl, usl = target - tolerance, target + tolerance
    in_spec = sum(1 for w in weights if lsl <= w <= usl)
    return 100.0 * in_spec / len(weights)


def compare_periods(entries, range_a, range_b):
    """Welch's t-test comparing the weights in two date ranges."""
    weights_a = [e["weight"] for e in entries if range_a[0] <= e["date"] <= range_a[1]]
    weights_b = [e["weight"] for e in entries if range_b[0] <= e["date"] <= range_b[1]]

    if len(weights_a) < 2 or len(weights_b) < 2:
        return None

    result = scipy_stats.ttest_ind(weights_a, weights_b, equal_var=False)
    mean_diff = statistics.mean(weights_a) - statistics.mean(weights_b)
    return {
        "t_stat": float(result.statistic),
        "p_value": float(result.pvalue),
        "df": float(result.df),
        "mean_diff": mean_diff,
    }


class Period:
    """One selectable date range plus the widgets that drive it."""

    def __init__(self, name, color):
        self.name = name
        self.color = color
        self.start_entry = None
        self.end_entry = None
        self.span_selector = None

    def get_range(self):
        start = self.start_entry.get_date()
        end = self.end_entry.get_date()
        if start > end:
            start, end = end, start
        return start, end

    def set_range(self, start, end):
        self.start_entry.set_date(start)
        self.end_entry.set_date(end)


class AnalysisWindow(tk.Toplevel):
    """A secondary window: pick two periods (typed dates or by dragging on
    the chart with the left/right mouse button), compare their statistics,
    and evaluate process capability (Cp/Cpk) against a target +/- tolerance."""

    def __init__(self, master, app):
        super().__init__(master)
        self.title("Weight Analysis")
        self.geometry("900x680")
        self.minsize(760, 560)

        self.app = app
        self.entries = []
        self._full_start = datetime.now().date()
        self._full_end = datetime.now().date()

        self.ml_window = None

        self.period_a = Period("Period A", PERIOD_A_COLOR)
        self.period_b = Period("Period B", PERIOD_B_COLOR)

        self._build_period_controls()
        self._build_spec_controls()
        self._build_results()
        self._build_ttest()
        self._build_footer()
        self._build_chart()
        self._load_data()

    # ---------- UI construction ----------

    def _build_period_row(self, parent, row_index, period):
        swatch = tk.Label(parent, text="  ", background=period.color, width=2)
        swatch.grid(row=row_index, column=0, padx=(0, 6), pady=2)

        ttk.Label(parent, text=period.name, width=9).grid(row=row_index, column=1, sticky="w")

        ttk.Label(parent, text="From:").grid(row=row_index, column=2, padx=(8, 2))
        period.start_entry = DateEntry(parent, width=12, date_pattern="yyyy-mm-dd")
        period.start_entry.grid(row=row_index, column=3, padx=(0, 12))

        ttk.Label(parent, text="To:").grid(row=row_index, column=4, padx=(0, 2))
        period.end_entry = DateEntry(parent, width=12, date_pattern="yyyy-mm-dd")
        period.end_entry.grid(row=row_index, column=5, padx=(0, 12))

        ttk.Button(
            parent, text="Full Range",
            command=lambda: self._reset_period(period),
        ).grid(row=row_index, column=6)

        period.start_entry.bind("<<DateEntrySelected>>", lambda _e: self._on_dates_changed())
        period.end_entry.bind("<<DateEntrySelected>>", lambda _e: self._on_dates_changed())

    def _build_period_controls(self):
        box = ttk.Frame(self, padding=12)
        box.pack(side="top", fill="x")

        self._build_period_row(box, 0, self.period_a)
        self._build_period_row(box, 1, self.period_b)

        ttk.Button(box, text="Refresh Data", command=self._load_data).grid(
            row=0, column=7, rowspan=2, padx=(16, 0)
        )

        hint = ttk.Label(
            self, text="Tip: left-drag on the chart = Period A, right-drag = Period B",
            foreground=TEXT_SECONDARY, padding=(12, 0),
        )
        hint.pack(side="top", anchor="w")

    def _build_spec_controls(self):
        row = ttk.Frame(self, padding=12)
        row.pack(side="top", fill="x")

        ttk.Label(row, text="Spec for Cp / Cpk  —  Target weight:").pack(side="left")
        self.target_var = tk.StringVar()
        ttk.Entry(row, textvariable=self.target_var, width=8).pack(side="left", padx=(4, 16))

        ttk.Label(row, text="Tolerance (±):").pack(side="left")
        self.tolerance_var = tk.StringVar()
        ttk.Entry(row, textvariable=self.tolerance_var, width=8).pack(side="left", padx=(4, 4))
        ttk.Label(row, text="kg", foreground=TEXT_SECONDARY).pack(side="left")

        self.target_var.trace_add("write", lambda *_: self._update_results())
        self.tolerance_var.trace_add("write", lambda *_: self._update_results())

    def _build_results(self):
        frame = ttk.Frame(self, padding=(12, 0, 12, 12))
        frame.pack(side="top", fill="x")

        columns = ("period", "count", "average", "stdev", "max", "min", "cp", "cpk", "yield")
        headings = ("Period", "Entries", "Average", "Std Dev", "Max", "Min", "Cp", "Cpk", "Yield %")

        self.results = ttk.Treeview(frame, columns=columns, show="headings", height=2)
        for col, text in zip(columns, headings):
            self.results.heading(col, text=text)
            self.results.column(col, width=90, anchor="center")
        self.results.column("period", width=90, anchor="w")
        self.results.pack(fill="x")

        self.results.tag_configure("period_a", foreground=PERIOD_A_COLOR)
        self.results.tag_configure("period_b", foreground=PERIOD_B_COLOR)
        self.results.insert("", "end", iid="A", values=(), tags=("period_a",))
        self.results.insert("", "end", iid="B", values=(), tags=("period_b",))

    def _build_ttest(self):
        frame = ttk.Frame(self, padding=(12, 0, 12, 12))
        frame.pack(side="top", fill="x")

        ttk.Label(frame, text="A vs B (Welch's t-test):", font=("", 9, "bold")).pack(side="left")
        self.ttest_var = tk.StringVar(value="-")
        ttk.Label(frame, textvariable=self.ttest_var).pack(side="left", padx=(6, 0))

    def _build_footer(self):
        frame = ttk.Frame(self, padding=12)
        frame.pack(side="bottom", fill="x")

        ttk.Button(frame, text="Close", command=self.destroy).pack(side="right")
        ttk.Button(
            frame, text="Further Analysis (ML) →", command=self._open_ml_analysis,
        ).pack(side="right", padx=(0, 8))

    def _build_chart(self):
        chart_frame = ttk.Frame(self, padding=(12, 0, 12, 12))
        chart_frame.pack(side="top", fill="both", expand=True)

        self.figure = Figure(figsize=(7, 4), dpi=100, facecolor=CHART_SURFACE)
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=chart_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def _open_ml_analysis(self):
        if self.ml_window is not None and self.ml_window.winfo_exists():
            self.ml_window.lift()
            self.ml_window.focus_force()
            return
        self.ml_window = MLAnalysisWindow(self, self.app)

    # ---------- Data / actions ----------

    def _load_data(self):
        self.entries = sorted(self.app.entries, key=lambda e: e["date"])
        if self.entries:
            self._full_start = self.entries[0]["date"]
            self._full_end = self.entries[-1]["date"]
        else:
            today = datetime.now().date()
            self._full_start = today
            self._full_end = today

        self.period_a.set_range(self._full_start, self._full_end)
        self.period_b.set_range(self._full_start, self._full_end)

        self._draw_chart()
        self._update_results()

    def _reset_period(self, period):
        period.set_range(self._full_start, self._full_end)
        self._on_dates_changed()

    def _on_dates_changed(self):
        self._sync_spans_from_dates()
        self._update_results()

    def _on_span_select_a(self, xmin, xmax):
        self._on_span_select(self.period_a, xmin, xmax)

    def _on_span_select_b(self, xmin, xmax):
        self._on_span_select(self.period_b, xmin, xmax)

    def _on_span_select(self, period, xmin, xmax):
        start = mdates.num2date(xmin).date()
        end = mdates.num2date(xmax).date()
        if start > end:
            start, end = end, start
        period.set_range(start, end)
        self._update_results()

    def _sync_spans_from_dates(self):
        for period in (self.period_a, self.period_b):
            if period.span_selector is None:
                continue
            start, end = period.get_range()
            try:
                period.span_selector.extents = (mdates.date2num(start), mdates.date2num(end))
            except Exception:
                pass
        self.canvas.draw_idle()

    def _parse_spec(self):
        try:
            target = float(self.target_var.get())
        except ValueError:
            target = None
        try:
            tolerance = float(self.tolerance_var.get())
        except ValueError:
            tolerance = None
        return target, tolerance

    def _update_results(self):
        target, tolerance = self._parse_spec()

        for period, iid in ((self.period_a, "A"), (self.period_b, "B")):
            start, end = period.get_range()
            stats = compute_period_stats(self.entries, start, end)

            if stats is None:
                self.results.item(iid, values=(period.name, "0", "-", "-", "-", "-", "-", "-", "-"))
                continue

            cp, cpk = compute_capability(stats, target, tolerance)
            yield_pct = compute_yield_percent(self.entries, start, end, target, tolerance)
            self.results.item(iid, values=(
                period.name,
                stats["count"],
                f"{stats['average']:.1f} kg",
                f"{stats['stdev']:.2f} kg" if stats["stdev"] is not None else "N/A",
                f"{stats['max']:.1f} kg",
                f"{stats['min']:.1f} kg",
                f"{cp:.2f}" if cp is not None else "N/A",
                f"{cpk:.2f}" if cpk is not None else "N/A",
                f"{yield_pct:.1f}%" if yield_pct is not None else "N/A",
            ))

        self._update_ttest()

    def _update_ttest(self):
        range_a = self.period_a.get_range()
        range_b = self.period_b.get_range()
        result = compare_periods(self.entries, range_a, range_b)

        if result is None:
            self.ttest_var.set("Need at least 2 entries in each period.")
            return

        significance = "significant" if result["p_value"] < 0.05 else "not significant"
        self.ttest_var.set(
            f"t = {result['t_stat']:.2f}, df = {result['df']:.1f}, p = {result['p_value']:.4f} "
            f"({significance} at α=0.05)   ·   mean(A) − mean(B) = {result['mean_diff']:+.2f} kg"
        )

    # ---------- Rendering ----------

    def _draw_chart(self):
        self.ax.clear()

        if self.entries:
            dates = [e["date"] for e in self.entries]
            weights = [e["weight"] for e in self.entries]
            self.ax.plot(
                dates, weights,
                color=TEXT_SECONDARY, linewidth=0.8, alpha=0.6,
                marker="o", markersize=2,
                markerfacecolor=TEXT_SECONDARY, markeredgewidth=0,
            )
            self.ax.xaxis_date()
            self.ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
            self.figure.autofmt_xdate(rotation=30, ha="right")
        else:
            self.ax.text(0.5, 0.5, "No entries yet", ha="center", va="center",
                         color=TEXT_SECONDARY, transform=self.ax.transAxes)

        self.ax.set_xlabel("Date", color=TEXT_PRIMARY)
        self.ax.set_ylabel("Weight (kg)", color=TEXT_PRIMARY)
        self.ax.set_title("Left-drag: Period A   ·   Right-drag: Period B", color=TEXT_PRIMARY, fontsize=10)
        style_axes(self.ax)
        self.figure.tight_layout()

        # Span selectors must be re-attached to the axes after clear().
        self.period_a.span_selector = SpanSelector(
            self.ax, self._on_span_select_a, "horizontal", button=[1],
            useblit=True, interactive=True, drag_from_anywhere=True,
            props=dict(alpha=0.25, facecolor=self.period_a.color),
        )
        self.period_b.span_selector = SpanSelector(
            self.ax, self._on_span_select_b, "horizontal", button=[3],
            useblit=True, interactive=True, drag_from_anywhere=True,
            props=dict(alpha=0.25, facecolor=self.period_b.color),
        )
        self._sync_spans_from_dates()
        self.canvas.draw()


FIT_WINDOW_OPTIONS = [
    ("All periods", None),
    ("Last 12 periods", 12),
    ("Last 24 periods", 24),
    ("Last 36 periods", 36),
]
DETECTION_METHODS = ["Control Chart (3σ)", "Isolation Forest (ML)"]

METHOD_HELP = {
    "Control Chart (3σ)": (
        "Classic SPC rule: flags any period whose average is more than k standard "
        "deviations from the overall average across all periods. k (σ) sets how strict "
        "the rule is — lower k flags more periods, higher k flags fewer. Simple and explainable."
    ),
    "Isolation Forest (ML)": (
        "Unsupervised ML model: scores each period by how unusual its (average, spread, "
        "sample size) combination is compared to the rest. Contamination is your estimate of "
        "what fraction of periods are genuinely unusual (e.g. 0.10 ≈ 10%) — it sets the "
        "model's anomaly threshold: raise it to flag more periods, lower it to flag fewer."
    ),
}


class MLAnalysisWindow(tk.Toplevel):
    """Further analysis: identify unusual (assignable-cause) periods and
    forecast the near-term trend, using the same data as the Analysis window."""

    def __init__(self, master, app):
        super().__init__(master)
        self.title("Further Analysis (Machine Learning)")
        self.geometry("1000x760")
        self.minsize(820, 620)

        self.app = app
        self.entries = []
        self.periods = []

        self.granularity_var = tk.StringVar(value="Monthly")
        self.method_var = tk.StringVar(value=DETECTION_METHODS[0])
        self.k_var = tk.StringVar(value="3.0")
        self.contamination_var = tk.StringVar(value="0.10")
        self.fit_window_var = tk.StringVar(value=FIT_WINDOW_OPTIONS[0][0])
        self.horizon_var = tk.StringVar(value="6")
        self.horizon_unit_var = tk.StringVar(value="months")
        self.help_var = tk.StringVar(value=METHOD_HELP[DETECTION_METHODS[0]])
        self.summary_var = tk.StringVar(value="-")

        self._build_controls()
        self._build_help()
        self._build_summary()
        self._build_chart()
        self._build_table()
        self._load_data()

        for var in (self.granularity_var, self.method_var, self.k_var,
                    self.contamination_var, self.fit_window_var, self.horizon_var):
            var.trace_add("write", lambda *_: self._recompute())

    # ---------- UI construction ----------

    def _build_controls(self):
        row = ttk.Frame(self, padding=12)
        row.pack(side="top", fill="x")

        ttk.Label(row, text="Aggregation:").pack(side="left")
        ttk.Combobox(
            row, textvariable=self.granularity_var, values=["Monthly", "Weekly"],
            state="readonly", width=9,
        ).pack(side="left", padx=(4, 16))

        ttk.Label(row, text="Detection method:").pack(side="left")
        method_box = ttk.Combobox(
            row, textvariable=self.method_var, values=DETECTION_METHODS,
            state="readonly", width=20,
        )
        method_box.pack(side="left", padx=(4, 16))
        method_box.bind("<<ComboboxSelected>>", lambda _e: self._on_method_changed())

        ttk.Label(row, text="k (σ):").pack(side="left")
        ttk.Spinbox(
            row, textvariable=self.k_var, from_=1.0, to=5.0, increment=0.5, width=5,
        ).pack(side="left", padx=(4, 16))

        ttk.Label(row, text="Contamination:").pack(side="left")
        ttk.Spinbox(
            row, textvariable=self.contamination_var, from_=0.01, to=0.5, increment=0.01, width=5,
        ).pack(side="left")

        ttk.Button(row, text="Close", command=self.destroy).pack(side="right")

    def _build_help(self):
        ttk.Label(
            self, textvariable=self.help_var, foreground=TEXT_SECONDARY,
            wraplength=900, justify="left", padding=(12, 0, 12, 8),
        ).pack(side="top", fill="x")

        row = ttk.Frame(self, padding=(12, 0, 12, 12))
        row.pack(side="top", fill="x")

        ttk.Label(row, text="Forecast fit window:").pack(side="left")
        ttk.Combobox(
            row, textvariable=self.fit_window_var,
            values=[label for label, _ in FIT_WINDOW_OPTIONS],
            state="readonly", width=16,
        ).pack(side="left", padx=(4, 16))

        ttk.Label(row, text="Horizon:").pack(side="left")
        ttk.Spinbox(row, textvariable=self.horizon_var, from_=1, to=36, width=5).pack(side="left", padx=(4, 4))
        ttk.Label(row, textvariable=self.horizon_unit_var, foreground=TEXT_SECONDARY).pack(side="left")

        ttk.Button(row, text="Refresh Data", command=self._load_data).pack(side="right")

    def _build_summary(self):
        ttk.Label(
            self, textvariable=self.summary_var, font=("", 9, "bold"),
            padding=(12, 0, 12, 8), wraplength=960, justify="left",
        ).pack(side="top", fill="x")

    def _build_chart(self):
        chart_frame = ttk.Frame(self, padding=(12, 0, 12, 12))
        chart_frame.pack(side="top", fill="both", expand=True)

        self.figure = Figure(figsize=(8, 6), dpi=100, facecolor=CHART_SURFACE)
        self.ax_anomaly = self.figure.add_subplot(211)
        self.ax_forecast = self.figure.add_subplot(212, sharex=self.ax_anomaly)
        self.canvas = FigureCanvasTkAgg(self.figure, master=chart_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def _build_table(self):
        frame = ttk.Frame(self, padding=(12, 0, 12, 12))
        frame.pack(side="top", fill="x")

        columns = ("period", "mean", "std", "count", "score", "flag")
        headings = ("Period", "Average", "Std Dev", "Entries", "Score", "Anomaly")

        self.table = ttk.Treeview(frame, columns=columns, show="headings", height=8)
        for col, text in zip(columns, headings):
            self.table.heading(col, text=text)
            self.table.column(col, width=100, anchor="center")

        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self.table.tag_configure("anomaly", foreground=ANOMALY_COLOR)

    # ---------- Data / actions ----------

    def _on_method_changed(self):
        self.help_var.set(METHOD_HELP[self.method_var.get()])

    def _load_data(self):
        self.entries = sorted(self.app.entries, key=lambda e: e["date"])
        self._recompute()

    def _fit_window_count(self):
        label = self.fit_window_var.get()
        for text, count in FIT_WINDOW_OPTIONS:
            if text == label:
                return count
        return None

    def _granularity(self):
        return "monthly" if self.granularity_var.get() == "Monthly" else "weekly"

    def _recompute(self):
        granularity = self._granularity()
        self.horizon_unit_var.set("months" if granularity == "monthly" else "weeks")

        self.periods = aggregate_periods(self.entries, granularity)

        try:
            k = float(self.k_var.get())
        except ValueError:
            k = 3.0
        try:
            contamination = float(self.contamination_var.get())
            contamination = min(max(contamination, 0.01), 0.5)
        except ValueError:
            contamination = 0.10
        try:
            horizon = max(1, int(float(self.horizon_var.get())))
        except ValueError:
            horizon = 6

        if self.method_var.get() == "Control Chart (3σ)":
            flags, scores = detect_anomalies_control_chart(self.periods, k=k)
            limits = None
            if len(self.periods) >= 2:
                means = [p["mean"] for p in self.periods]
                center = statistics.mean(means)
                sigma = statistics.stdev(means)
                limits = (center, center - k * sigma, center + k * sigma)
        else:
            flags, scores = detect_anomalies_isolation_forest(self.periods, contamination=contamination)
            limits = None

        forecast = fit_trend_forecast(
            self.periods, horizon, granularity, fit_window=self._fit_window_count(),
        )

        self._draw_charts(flags, scores, limits, forecast, granularity)
        self._update_table(flags, scores)
        self._update_summary(flags, forecast, granularity)

    # ---------- Rendering ----------

    def _draw_charts(self, flags, scores, limits, forecast, granularity):
        self.ax_anomaly.clear()
        self.ax_forecast.clear()

        if not self.periods:
            for ax in (self.ax_anomaly, self.ax_forecast):
                ax.text(0.5, 0.5, "No entries yet", ha="center", va="center",
                        color=TEXT_SECONDARY, transform=ax.transAxes)
                style_axes(ax)
            self.figure.tight_layout()
            self.canvas.draw()
            return

        dates = [p["mid_date"] for p in self.periods]
        means = [p["mean"] for p in self.periods]

        # --- Anomaly detection panel ---
        self.ax_anomaly.plot(
            dates, means, color=MONTHLY_COLOR, linewidth=1.3,
            marker="o", markersize=3, markerfacecolor=MONTHLY_COLOR, markeredgewidth=0,
            label="Period average", zorder=2,
        )
        flagged_x = [d for d, f in zip(dates, flags) if f]
        flagged_y = [m for m, f in zip(means, flags) if f]
        if flagged_x:
            self.ax_anomaly.scatter(
                flagged_x, flagged_y, color=ANOMALY_COLOR, marker="X", s=70,
                zorder=3, label="Assignable-cause candidate",
            )
        if limits is not None:
            center, lcl, ucl = limits
            self.ax_anomaly.axhline(center, color=GRID_COLOR, linewidth=1, linestyle="--")
            self.ax_anomaly.axhline(ucl, color=ANOMALY_COLOR, linewidth=1, linestyle=":", alpha=0.7)
            self.ax_anomaly.axhline(lcl, color=ANOMALY_COLOR, linewidth=1, linestyle=":", alpha=0.7)

        self.ax_anomaly.set_ylabel("Weight (kg)", color=TEXT_PRIMARY)
        self.ax_anomaly.set_title("Unusual periods", color=TEXT_PRIMARY, fontsize=10)
        self.ax_anomaly.legend(loc="best", frameon=False, fontsize=8)
        style_axes(self.ax_anomaly)

        # --- Forecast panel ---
        self.ax_forecast.plot(
            dates, means, color=TEXT_SECONDARY, linewidth=1, alpha=0.5,
            marker="o", markersize=2, markerfacecolor=TEXT_SECONDARY, markeredgewidth=0,
            label="Period average", zorder=1,
        )
        if forecast is not None:
            self.ax_forecast.plot(
                forecast["fit_x"], forecast["fit_y"], color=YEARLY_COLOR, linewidth=2,
                label="Fitted trend", zorder=2,
            )
            self.ax_forecast.plot(
                forecast["future_x"], forecast["future_y"], color=YEARLY_COLOR, linewidth=2,
                linestyle="--", marker="o", markersize=3, label="Forecast", zorder=2,
            )
            self.ax_forecast.fill_between(
                forecast["future_x"], forecast["future_lower"], forecast["future_upper"],
                color=YEARLY_COLOR, alpha=0.15, label="95% prediction interval", zorder=0,
            )

        self.ax_forecast.set_xlabel("Date", color=TEXT_PRIMARY)
        self.ax_forecast.set_ylabel("Weight (kg)", color=TEXT_PRIMARY)
        self.ax_forecast.set_title("Trend forecast", color=TEXT_PRIMARY, fontsize=10)
        self.ax_forecast.xaxis_date()
        self.ax_forecast.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        self.figure.autofmt_xdate(rotation=30, ha="right")
        self.ax_forecast.legend(loc="best", frameon=False, fontsize=8)
        style_axes(self.ax_forecast)

        self.figure.tight_layout()
        self.canvas.draw()

    def _update_table(self, flags, scores):
        self.table.delete(*self.table.get_children())
        for period, flag, score in zip(reversed(self.periods), reversed(flags), reversed(scores)):
            tags = ("anomaly",) if flag else ()
            self.table.insert("", "end", values=(
                period["label"],
                f"{period['mean']:.1f} kg",
                f"{period['std']:.2f} kg",
                period["count"],
                f"{score:+.2f}",
                "⚠ Yes" if flag else "No",
            ), tags=tags)

    def _update_summary(self, flags, forecast, granularity):
        n_flagged = sum(flags)
        parts = [f"{n_flagged} of {len(self.periods)} periods flagged as possible assignable-cause variation."]

        if forecast is not None:
            slope_per_unit = forecast["slope_per_day"] * (30 if granularity == "monthly" else 7)
            unit_label = "month" if granularity == "monthly" else "week"
            last_x, last_y = forecast["future_x"][-1], forecast["future_y"][-1]
            last_lo, last_hi = forecast["future_lower"][-1], forecast["future_upper"][-1]
            parts.append(
                f"Trend: {slope_per_unit:+.3f} kg/{unit_label}. "
                f"Predicted on {last_x.strftime('%Y-%m-%d')}: {last_y:.1f} kg "
                f"(95% PI: {last_lo:.1f}-{last_hi:.1f} kg)."
            )
        else:
            parts.append("Not enough periods to fit a trend yet.")

        self.summary_var.set("  ".join(parts))


def main():
    root = tk.Tk()
    root.title("Weight Monitor")
    root.geometry("820x520")
    root.minsize(700, 450)
    WeightMonitorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
