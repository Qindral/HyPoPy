"""
Amorphe (unregelmaessige) Porenform generieren und mit beiden Methoden
auswerten:

  MODELL (deine Methode) : d = alpha * mean(EDT)     -> mittlere Weite
  MAX-INSCRIBED-SPHERE   : d = 2 * max(EDT)          -> Engpass/Durchlass
  LOCAL THICKNESS        : d = mean(local thickness) -> mittlerer Durchlass

Die amorphe Form entsteht aus einem zufaelligen, geglaetteten Radius-Profil
(radiale Fourier-Stoerung eines Kreises) -> weiche, organische Berandung.
Zusaetzlich laenglich gestreckt und sanft gebogen (wie ein Stiefel/Italien),
mit staerker gewichteten tiefen Moden fuer ein paar grosse Ausbuchtungen
(Halbinseln/Buchten) statt vieler kleiner Wellen.
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Skript zeigt nichts an, speichert nur eine PNG-Datei
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt

ALPHA = 6.0
N = 1000
rng = np.random.default_rng()  # fester Seed -> reproduzierbar
OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "amorph_vergleich.png")


# ---------- amorphe Form erzeugen ----------

def amorphous_polygon(n_angles=600, base=1.0, roughness=0.5, n_modes=8,
                       elongation=2.6, bend=0.85):
    """Laengliche, komplexe Porenform mit grossen Ausbuchtungen ("wie
    Italien"): eine radiale Fourier-Stoerung (wie zuvor, aber mit mehr
    Moden/hoeherer roughness und tiefe Moden k=2,3 zusaetzlich verstaerkt,
    damit ein paar GROSSE Halbinseln/Buchten entstehen statt vieler kleiner
    Wellen), dann in y-Richtung gestreckt (elongation) und mit einer sanften
    Bananenkruemmung entlang der langen Achse (bend) versehen -- beides sind
    reine Scherungs-/Streckungs-Transformationen (bijektiv in der Ebene), die
    eine einfache, nicht selbstueberschneidende Kontur erhalten."""
    theta = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    r = np.ones_like(theta) * base
    for k in range(2, 2 + n_modes):
        weight = 1.7 if k <= 3 else 1.0  # tiefe Moden = grosse Ausbuchtungen
        amp = roughness * weight * rng.uniform(0.4, 1.0) / k
        phase = rng.uniform(0, 2 * np.pi)
        r += amp * np.sin(k * theta + phase)
    r = np.clip(r, 0.2 * base, None)

    x = r * np.cos(theta)
    y = r * np.sin(theta) * elongation  # laenglich strecken

    # sanfte Bananenkruemmung entlang der langen (y-)Achse, wie Italiens
    # Kruemmung -- (x,y) -> (x+f(y), y) ist eine Scherung, also bijektiv.
    x = x + bend * (y / (elongation * base)) ** 2 * base

    return np.column_stack([x, y])


def point_in_polygon(px, py, poly):
    n = len(poly)
    inside = np.zeros(px.shape, dtype=bool)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]; xj, yj = poly[j]
        cond = ((yi > py) != (yj > py)) & \
               (px < (xj - xi) * (py - yi) / (yj - yi + 1e-30) + xi)
        inside ^= cond
        j = i
    return inside


# ---------- rastern ----------

poly = amorphous_polygon()
pad = 0.15
x0, x1 = poly[:, 0].min() - pad, poly[:, 0].max() + pad
y0, y1 = poly[:, 1].min() - pad, poly[:, 1].max() + pad
# Quadratische Pixel erzwingen (dx == dy): die laengliche Form hat eine
# x-Spanne != y-Spanne, mit N Punkten auf beiden Achsen UND px nur aus der
# x-Spanne waeren die Pixel anisotrop -- distance_transform_edt behandelt
# beide Achsen aber als gleich skaliert und wuerde verzerrte Distanzen liefern.
w, h = x1 - x0, y1 - y0
px = max(w, h) / (N - 1)
nx = max(2, int(round(w / px)) + 1)
ny = max(2, int(round(h / px)) + 1)
xs = x0 + np.arange(nx) * px
ys = y0 + np.arange(ny) * px
X, Y = np.meshgrid(xs, ys)
mask = point_in_polygon(X, Y, poly)

edt_pix = distance_transform_edt(mask)
edt = edt_pix * px


# ---------- Masse ----------

vals = edt[mask]
mean_edt = vals[vals > 0].mean()
d_model = ALPHA * mean_edt

r_max = edt.max()
d_max = 2 * r_max
idx = np.unravel_index(np.argmax(edt), edt.shape)
c_max = (X[idx], Y[idx])


def local_thickness(edt_pix, mask):
    H, W = edt_pix.shape
    ridge = mask.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            sh = np.full_like(edt_pix, -1)
            ysrc = slice(max(0, dy), H + min(0, dy)); xsrc = slice(max(0, dx), W + min(0, dx))
            ydst = slice(max(0, -dy), H + min(0, -dy)); xdst = slice(max(0, -dx), W + min(0, -dx))
            sh[ydst, xdst] = edt_pix[ysrc, xsrc]
            ridge &= (edt_pix >= sh)
    thick = np.zeros_like(edt_pix)
    ry, rx = np.where(ridge)
    radii = edt_pix[ry, rx]
    yy, xx = np.mgrid[0:H, 0:W]
    for k in np.argsort(-radii):
        cy, cx, r = ry[k], rx[k], radii[k]
        if r <= 0:
            continue
        ya = max(0, int(cy - r)); yb = min(H, int(cy + r) + 1)
        xa = max(0, int(cx - r)); xb = min(W, int(cx + r) + 1)
        d2 = (yy[ya:yb, xa:xb] - cy) ** 2 + (xx[ya:yb, xa:xb] - cx) ** 2
        blk = thick[ya:yb, xa:xb]
        np.maximum(blk, np.where(d2 <= r * r, 2 * r, blk), out=blk)
    thick[~mask] = 0
    return thick


thick_pix = local_thickness(edt_pix, mask)
lt_vals = thick_pix[mask]
d_lt = lt_vals[lt_vals > 0].mean() * px

area = mask.sum() * px * px
d_equiv = 2 * np.sqrt(area / np.pi)  # flaechengleicher Kreisdurchmesser (Kontext)

print("=== Amorphe Pore ===")
print(f"Flaeche                         A = {area:.4f}")
print(f"flaechengleicher Kreis          d = {d_equiv:.4f}   (nur Kontext)")
print("-" * 52)
print(f"MODELL (deine)  alpha*mean(EDT) d = {d_model:.4f}   <- mittlere Weite")
print(f"MAX inscribed   2*max(EDT)      d = {d_max:.4f}   <- Engpass/Durchlass")
print(f"LOCAL THICKNESS mean(LT)        d = {d_lt:.4f}   <- mittl. Durchlass")
print("-" * 52)
print(f"mean(EDT) = {mean_edt:.4f}   max(EDT) = {r_max:.4f}")
print(f"Verhaeltnis MODELL/MAX = {d_model/d_max:.3f}")


# ---------- Visualisierung ----------

fig, ax = plt.subplots(1, 3, figsize=(16, 5.5))

closed = np.vstack([poly, poly[0]])

# Panel 1: Form + EDT-Feld
im = ax[0].imshow(np.where(mask, edt, np.nan), origin="lower",
                  extent=[x0, x1, y0, y1], cmap="viridis")
ax[0].plot(closed[:, 0], closed[:, 1], "k-", lw=1.5)
ax[0].set_title("EDT-Feld (Abstand zur Wand)\ndeine Methode mittelt DIESES Feld")
fig.colorbar(im, ax=ax[0], fraction=0.046)
ax[0].set_aspect("equal")

# Panel 2: MODELL vs MAX Kreise
ax[1].plot(closed[:, 0], closed[:, 1], "k-", lw=1.5)
ax[1].fill(poly[:, 0], poly[:, 1], color="tab:blue", alpha=0.08)
cx, cy = X.mean(), Y.mean()
# Modellkreis ins EDT-Maximum-Zentrum, damit vergleichbar
from matplotlib.patches import Circle
ax[1].add_patch(Circle(c_max, d_model / 2, fill=False, color="tab:blue",
                       lw=2.2, label=f"MODELL d={d_model:.3f}"))
ax[1].add_patch(Circle(c_max, d_max / 2, fill=False, color="tab:red",
                       lw=2.2, ls="--", label=f"MAX inscribed d={d_max:.3f}"))
ax[1].plot(*c_max, "r+", ms=12)
ax[1].set_title("MODELL (mittlere Weite) vs\nMAX inscribed sphere (Engpass)")
ax[1].legend(loc="upper right", fontsize=9)
ax[1].set_aspect("equal")

# Panel 3: Local Thickness Feld
im2 = ax[2].imshow(np.where(mask, thick_pix * px, np.nan), origin="lower",
                   extent=[x0, x1, y0, y1], cmap="magma")
ax[2].plot(closed[:, 0], closed[:, 1], "w-", lw=1.2)
ax[2].set_title(f"Local Thickness (lokaler Durchlass)\nMittelwert d={d_lt:.3f}")
fig.colorbar(im2, ax=ax[2], fraction=0.046)
ax[2].set_aspect("equal")

plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=130, bbox_inches="tight")
print(f"\nBild gespeichert: {OUTPUT_PATH}")