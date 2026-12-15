import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from legendmeta import LegendMetadata
import legendstyles

plt.style.use(legendstyles.LEGEND)

META_PATH  = "/global/cfs/cdirs/m2676/data/lngs/l200/public/prodenv/prod-blind/auto/latest/inputs"
SKIP_NAMES = ['BSLN01', 'PULS01ANA', 'PULS01', 'MUON01']

WEIGHTED_AVERAGE = True
GAP              = 1.0

GLOBAL_MARKER_SIZE = 50     # <-- change this to rescale all markers at once
REF_MASS           = 2.0    # kg, reference mass that gets exactly GLOBAL_MARKER_SIZE
SIZE_POWER         = 2

LEGEND_MARKER_SIZE = 6      # uniform marker diameter in points

lmeta    = LegendMetadata(META_PATH)
chmap = lmeta.hardware.detectors.germanium.diodes
dets_map = lmeta.hardware.detectors.germanium.diodes


def _is_ge_diode(det):
    if det[0] in ["B","C","P"] or "S" in det or "PMT" in det or "DUMM" in det:
        return False
    return det not in SKIP_NAMES


def _read_fwhm_qbb(det):
    return dets_map[det].characterization.l200_site.fwhm_in_keV.qbb


def load_detector_data():
    # Returns {detector_name: (mass_kg, fwhm_keV_at_Qbb)}"""
    data = {}

    for det in dets_map.keys():
        if det not in chmap:
            continue
        if not _is_ge_diode(det):
            continue

        try:
            mass = dets_map[det]["production"]["mass_in_g"] / 1000
        except (KeyError, TypeError):
            print(f"[skip] {det}: no mass in metadata")
            continue

        try:
            fwhm = _read_fwhm_qbb(det)
        except (KeyError, AttributeError, TypeError, FileNotFoundError):
            print(f"[skip] {det}: no FWHMatQbb found")
            continue

        if fwhm is None:
            print(f"[skip] {det}: no FWHMatQbb found")
            continue

        data[det] = (mass, fwhm)

    print(f"Loaded {len(data)} detectors")
    return data


ORDER_RE = re.compile(r"^[A-Z](\d{2})")
def get_batch(name):
    m = ORDER_RE.match(name)
    if name.startswith("V") and m:
        return int(m.group(1))
    return "GERDA"


BATCH_COLORS = {
    "GERDA": "#lightgrey", 
    1:  "#07A9FF",       # Achat blue
    2:  "#1A2A5B",       # Deep cove
    3:  "#EE7733",       # Pumpkin
    4:  "#009988",       # Teal
    5:  "#CC3311",       # Brick red
    6:  "#EE3377",       # Fuchsia
    7:  "#0077BB",       # Steel blue
    8:  "#66CCEE",       # Light blue
    9:  "#AA4499",       # Purple
    10: "#44AA99",       # Light teal
    11: "#DDCC77",       # Sand
    12: "#882255",       # Wine
    13: "#332288",       # Indigo
    14: "#999933",       # Olive
}


def batch_label(b):
    return b if b == "GERDA" else f"Order #{b:02d}"


def average(fwhm, mass):
    return np.average(fwhm, weights=mass) if WEIGHTED_AVERAGE else np.mean(fwhm)


def marker_sizes(mass):
    """Marker area (pt^2): proportional to (mass/REF_MASS)^SIZE_POWER,
    overall scale set by GLOBAL_MARKER_SIZE."""
    return GLOBAL_MARKER_SIZE * (np.asarray(mass, dtype=float) / REF_MASS) ** SIZE_POWER


data = load_detector_data()

# Group by batch: {batch: [(det, mass, fwhm), ...]}
groups = {}
for det, (mass, fwhm) in data.items():
    groups.setdefault(get_batch(det), []).append((det, mass, fwhm))

for b in groups:
    groups[b].sort(key=lambda t: t[0])

# GERDA first, then orders ascending
keys = sorted(groups, key=lambda b: (b != "GERDA", b if b != "GERDA" else 0))

fig, ax = plt.subplots(figsize=(11, 4.5))

xticks, xlabels = [], []
handles = []
x0 = 0.0

for b in keys:
    dets, mass, fwhm = map(np.array, zip(*groups[b]))
    mass = mass.astype(float)
    fwhm = fwhm.astype(float)

    x = x0 + np.arange(len(dets))
    color = BATCH_COLORS.get(b, "gray")

    # marker area follows detector mass 
    sizes = marker_sizes(mass)

    ax.plot(x, fwhm, "-", color=color, lw=1.2, zorder=3)
    ax.scatter(x, fwhm, s=sizes, color=color, zorder=4)

    # per-batch average
    b_avg = average(fwhm, mass)
    ax.hlines(
        b_avg, x[0] - 0.4, x[-1] + 0.4,
        color=color, ls="--", lw=1.8, zorder=2
    )

    handles.append(
        Line2D(
            [], [],
            marker="o",
            ls="",
            color=color,
            markersize=LEGEND_MARKER_SIZE,
            label=f"{batch_label(b)}: {round(b_avg, 2)} keV",
        )
    )

    xticks += x.tolist()
    xlabels += dets.tolist()
    x0 = x[-1] + 1 + GAP

# Global average
all_mass = np.array([v[0] for v in data.values()], dtype=float)
all_fwhm = np.array([v[1] for v in data.values()], dtype=float)
g_avg = average(all_fwhm, all_mass)
ax.axhline(g_avg, color="gray", ls="--", lw=1.5, zorder=1)
handles.append(
    Line2D(
        [], [],
        color="gray",
        ls="--",
        lw=1.5,
        label=f"Global average: {g_avg:.2f} keV",
    )
)

ax.set_xticks(xticks)
ax.set_xticklabels(xlabels, rotation=90)
ax.set_xlim(-1, x0 - GAP)
ax.set_ylim(1.5, 3.0)
ax.set_ylabel(r"FWHM at $Q_{\beta\beta}$ (keV)")
#ax.grid(True, ls="--", lw=0.6, color="gray", alpha=0.6, zorder=0)
ax.set_axisbelow(True)
ax.legend(
    handles=handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    ncol=5,
    frameon=True,
    fontsize=10,
    facecolor="white",
    framealpha=1,
)

legendstyles.legend_watermark(ax, logo_suffix="-200", approved=True)

plt.savefig("fwhm_per_detector.pdf", bbox_inches="tight")
plt.show()
