import re
import numpy as np
import matplotlib.pyplot as plt
import legendstyles

plt.style.use(legendstyles.LEGEND)

import os
import yaml
from legendmeta import LegendMetadata

META_PATH    = "/global/cfs/cdirs/m2676/data/lngs/l200/public/prodenv/prod-blind/auto/latest/inputs"
SKIP_NAMES = ['BSLN01', 'PULS01ANA', 'PULS01', 'MUON01']

lmeta = LegendMetadata(META_PATH)
chmap = lmeta.hardware.detectors.germanium.diodes
dets_map = lmeta.hardware.detectors.germanium.diodes

def _is_ge_diode(det):
    if det[0] in ["B","C","P"] or "S" in det or "PMT" in det or "DUMM" in det:
        return False
    return det not in SKIP_NAMES


def _read_fwhm_qbb(det):
    return (
        lmeta.hardware.detectors
        .germanium.diodes[det]
        .characterization.l200_site.fwhm_in_keV.qbb
    )

def load_detector_data():
    # Returns {detector_name: (mass_kg, fwhm_keV_at_Qbb)}
    data = {}
    for det in dets_map.keys():
        if det not in chmap:
            continue
        if not _is_ge_diode(det):
            continue

        try:
            mass = dets_map[det]["production"]["mass_in_g"] / 1000  # kg
        except (KeyError, TypeError):
            print(f"[skip] {det}: no mass in metadata")
            continue

        try:
            fwhm = _read_fwhm_qbb(det)
        except (KeyError, AttributeError, TypeError):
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
    print(f"{name} -> associated to GERDA") 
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

data = load_detector_data()
# group by batch
groups = {}
for name, (mass, fwhm) in data.items():
    groups.setdefault(get_batch(name), []).append((mass, fwhm))

# GERDA first, then orders ascending
keys = sorted(groups, key=lambda b: (b != "GERDA", b if b != "GERDA" else 0))

fig, ax = plt.subplots(figsize=(11, 4.5))

for b in keys:
    mass, fwhm = np.array(groups[b]).T
    b_avg = np.average(fwhm, weights=mass)   # mass-weighted batch average
    ax.scatter(
        mass, fwhm,
        color=BATCH_COLORS.get(b, "gray"),
        label=f"{batch_label(b)}: {round(b_avg, 2)} keV",
        s=50, zorder=3,
    )

# average FWHM
all_fwhm = np.array([v[1] for v in data.values()])
mean_fwhm = np.average(
    [v[1] for v in data.values()],
    weights=[v[0] for v in data.values()]
)
ax.axhline(
    mean_fwhm, color="gray", ls="--", lw=1.5, zorder=2,
    label=f"Global average: {mean_fwhm:.2f} keV",
)

ax.set_xlabel("Ge detector mass (kg)")
ax.set_ylabel(r"FWHM at $Q_{\beta\beta}$ (keV)")
ax.grid(False)

ax.legend(
    loc="lower center", bbox_to_anchor=(0.5, 1.02),
    ncol=5, frameon=True, fontsize=10,
    facecolor="white", framealpha=1,
)

legendstyles.legend_watermark(ax, logo_suffix="-200", approved=True)
plt.savefig("fwhm_vs_mass.pdf", bbox_inches="tight")
plt.show()