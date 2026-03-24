import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.figure import Figure
import os

CSV_FILE = "alerts.csv"

if not os.path.isfile(CSV_FILE):
    print(f"No '{CSV_FILE}' found. Run main.py first to generate alerts.")
    exit()

# on_bad_lines='skip' fixes the zone comma parsing error
df = pd.read_csv(CSV_FILE, on_bad_lines='skip')

if df.empty:
    print("No alerts logged yet. Let main.py run longer.")
    exit()

# clean up column names in case of extra spaces
df.columns = df.columns.str.strip()

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
df = df.dropna(subset=["timestamp"])
df["hour"]   = df["timestamp"].dt.hour
df["minute"] = df["timestamp"].dt.strftime("%H:%M")

print(f"Total alerts loaded: {len(df)}")
print(df["alert_type"].value_counts())
print()

# ── Plot ───────────────────────────────────────────────────────────────────────
fig: Figure = plt.figure(figsize=(14, 8))
fig.suptitle("Smart Surveillance — Data Mining Dashboard",
             fontsize=16, fontweight="bold", y=0.98)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# 1. Alert type frequency
ax1 = fig.add_subplot(gs[0, 0])
counts = df["alert_type"].value_counts()
color_map = {
    "LOITERING":      "#e74c3c",
    "CROWD":          "#e67e22",
    "FAST MOVE":      "#9b59b6",
    "DARK CLOTHING":  "#2c3e50",
    "DARK + FAST MOVE": "#c0392b",
}
bar_colors = [color_map.get(t, "#3498db") for t in counts.index]
counts.plot(kind="bar", ax=ax1, color=bar_colors, edgecolor="white")
ax1.set_title("Alert type frequency", fontweight="bold")
ax1.set_xlabel("")
ax1.set_ylabel("Count")
ax1.tick_params(axis="x", rotation=20)
for p in ax1.patches:
    ax1.annotate(str(int(p.get_height())),
                 (p.get_x() + p.get_width() / 2, p.get_height() + 0.1),
                 ha="center", fontsize=10)

# 2. Alerts over time
ax2 = fig.add_subplot(gs[0, 1:])
time_series = df.groupby("minute").size()
ax2.plot(time_series.index, time_series.values,
         color="#e74c3c", linewidth=2, marker="o", markersize=4)
ax2.fill_between(time_series.index, time_series.values,
                 alpha=0.15, color="#e74c3c")
ax2.set_title("Alert frequency over time", fontweight="bold")
ax2.set_xlabel("Time (HH:MM)")
ax2.set_ylabel("Alerts per minute")
ax2.tick_params(axis="x", rotation=45)

# 3. Alerts by zone
ax3 = fig.add_subplot(gs[1, 0])
if "zone" in df.columns:
    zone_counts = df["zone"].astype(str).value_counts().head(9)
    zone_counts.plot(kind="bar", ax=ax3, color="#3498db", edgecolor="white")
    ax3.set_title("Alerts by zone", fontweight="bold")
    ax3.set_xlabel("Zone")
    ax3.set_ylabel("Count")
    ax3.tick_params(axis="x", rotation=30)

# 4. Person count distribution
ax4 = fig.add_subplot(gs[1, 1])
if "person_count" in df.columns:
    df["person_count"] = pd.to_numeric(df["person_count"], errors="coerce")
    df["person_count"].dropna().plot(kind="hist", ax=ax4, bins=10,
                                     color="#1abc9c", edgecolor="white")
ax4.set_title("Person count at alert time", fontweight="bold")
ax4.set_xlabel("Number of people in frame")
ax4.set_ylabel("Frequency")

# 5. Summary stats
ax5 = fig.add_subplot(gs[1, 2])
ax5.axis("off")
total      = len(df)
most_type  = df["alert_type"].mode()[0] if not df.empty else "N/A"
peak_min   = time_series.idxmax() if not time_series.empty else "N/A"
unique_ids = df["person_id"].nunique() if "person_id" in df.columns else "N/A"

summary = (
    f"Total alerts      : {total}\n"
    f"Most common type  : {most_type}\n"
    f"Peak alert time   : {peak_min}\n"
    f"Unique persons    : {unique_ids}\n"
)
ax5.text(0.05, 0.75, "Summary", fontsize=13, fontweight="bold",
         transform=ax5.transAxes)
ax5.text(0.05, 0.15, summary, fontsize=11,
         transform=ax5.transAxes, verticalalignment="bottom",
         fontfamily="monospace",
         bbox=dict(boxstyle="round,pad=0.5", facecolor="#f0f0f0", alpha=0.8))

plt.savefig("surveillance_report.png", dpi=150, bbox_inches="tight")
print("Chart saved as 'surveillance_report.png'")
plt.show()