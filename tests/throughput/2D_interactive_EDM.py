"""
Vergleich von vier Porengroessen-Massen auf Testformen.

Masse:
  1) MODELL   : d = alpha * mean(EDT)          (dein Verfahren, alpha=6)
  2) MAX       : d = 2 * max(EDT)               (globales EDT-Maximum)
  3) LOCALTHICK: d = mean(local thickness)      (maximal inscribed spheres)
  4) INKREIS   : d = 2 * rho  (analytisch)       -> exakte Referenz

Local Thickness (Hildebrand & Rueegsegger):
  Fuer jeden Porenpunkt der Durchmesser der groessten im Porenraum
  liegenden Kugel, die diesen Punkt enthaelt. Umgesetzt ueber:
  fuer jeden EDT-Maximums-Punkt (Radius r) werden alle Punkte im
  Umkreis r auf max(bisher, 2r) gesetzt.

Testformen: mehrere Kreise unterschiedlicher Groesse, Dreiecke,
Rechtecke mit wachsendem Seitenverhaeltnis.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt

ALPHA = 6.0
N = 1200  # Rasteraufloesung (fein, damit local thickness sauber wird)


def rasterize(mask_fn, extent):
    """extent = (x0,x1,y0,y1). mask_fn(X,Y)->bool. Gibt maske + pixelgroesse.

    Erzwingt QUADRATISCHE Pixel (dx == dy), unabhaengig vom Seitenverhaeltnis
    von extent: die alte Version hat xs/ys beide auf N Punkte gelegt und px
    nur aus der x-Spanne abgeleitet. Sobald extent kein Quadrat war (z.B.
    eq_triangle_mask, dessen y-Spanne wegen der Dreieckshoehe von der
    x-Spanne abweicht), war dy != dx, aber distance_transform_edt behandelt
    beide Achsen als gleich skaliert -- das EDT-Feld war dann anisotrop
    verzerrt (Dreieck: MAX wich um ~4.6% vom exakten Inkreis ab, obwohl
    2*max(EDT) per Definition exakt = 2*rho sein muss)."""
    x0, x1, y0, y1 = extent
    w, h = x1 - x0, y1 - y0
    px = max(w, h) / (N - 1)
    nx = max(2, int(round(w / px)) + 1)
    ny = max(2, int(round(h / px)) + 1)
    xs = x0 + np.arange(nx) * px
    ys = y0 + np.arange(ny) * px
    X, Y = np.meshgrid(xs, ys)
    m = mask_fn(X, Y)
    return m, px


def edt_of(mask, px):
    return distance_transform_edt(mask) * px  # in Laengeneinheiten


def local_thickness(mask, px):
    """Vereinfachte, korrekte local-thickness via distance ridge + dilation.

    Standardverfahren: EDT -> lokale Maxima (distance ridge) -> jede Ridge-
    Kugel (Radius r) traegt 2r in ihren gesamten Umkreis ein; pro Pixel
    das Maximum. Hier ridge = alle Punkte, deren EDT >= EDT der 4 Nachbarn
    (robuste Naeherung des Skeletts fuer glatte konvexe Formen).
    """
    edt = distance_transform_edt(mask)  # in Pixeln
    H, W = edt.shape
    # Ridge: lokale Maxima (>= alle 8 Nachbarn), nur im Inneren
    ridge = np.ones_like(mask, dtype=bool) & mask
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            shifted = np.full_like(edt, -1)
            ys = slice(max(0, dy), H + min(0, dy))
            xs = slice(max(0, dx), W + min(0, dx))
            yt = slice(max(0, -dy), H + min(0, -dy))
            xt = slice(max(0, -dx), W + min(0, -dx))
            shifted[yt, xt] = edt[ys, xs]
            ridge &= (edt >= shifted)

    thick = np.zeros_like(edt)  # in Pixeln (Durchmesser)
    ry, rx = np.where(ridge)
    radii = edt[ry, rx]
    # jede Ridge-Kugel in ihren Umkreis eintragen (nach Radius absteigend)
    order = np.argsort(-radii)
    yy, xx = np.mgrid[0:H, 0:W]
    for k in order:
        cy, cx, r = ry[k], rx[k], radii[k]
        if r <= 0:
            continue
        y0 = max(0, int(cy - r)); y1 = min(H, int(cy + r) + 1)
        x0 = max(0, int(cx - r)); x1 = min(W, int(cx + r) + 1)
        sub_y = yy[y0:y1, x0:x1]; sub_x = xx[y0:y1, x0:x1]
        d2 = (sub_y - cy) ** 2 + (sub_x - cx) ** 2
        inside = d2 <= r * r
        block = thick[y0:y1, x0:x1]
        np.maximum(block, np.where(inside, 2 * r, block), out=block)
    thick[~mask] = 0
    vals = thick[mask]
    return (vals[vals > 0].mean() * px) if vals.size else 0.0


def analyze(mask, px, rho_exact):
    edt = edt_of(mask, px)
    vals = edt[mask]
    mean_edt = vals[vals > 0].mean()
    d_model = ALPHA * mean_edt
    d_max = 2 * edt.max()
    d_lt = local_thickness(mask, px)
    d_ink = 2 * rho_exact
    return d_model, d_max, d_lt, d_ink


def circle_mask(R):
    ext = (-R * 1.1, R * 1.1, -R * 1.1, R * 1.1)
    return rasterize(lambda X, Y: X**2 + Y**2 <= R**2, ext), R


def square_mask(a):
    ext = (-0.05 * a, 1.05 * a, -0.05 * a, 1.05 * a)
    return rasterize(lambda X, Y: (X >= 0) & (X <= a) & (Y >= 0) & (Y <= a), ext), a / 2


def rect_mask(a, b):
    ext = (-0.05 * b, 1.05 * b, -0.05 * b, 1.05 * b)  # quadratisches sichtfeld
    return rasterize(lambda X, Y: (X >= 0) & (X <= b) & (Y >= 0) & (Y <= a), ext), a / 2


def eq_triangle_mask(s):
    h = np.sqrt(3) / 2 * s
    v = np.array([[0, 0], [s, 0], [s / 2, h]])
    rho = s / (2 * np.sqrt(3))
    ext = (-0.05 * s, 1.05 * s, -0.05 * s, 1.1 * h)

    def inside(X, Y):
        def side(x, y, x1, y1, x2, y2):
            return (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        d1 = side(X, Y, *v[0], *v[1])
        d2 = side(X, Y, *v[1], *v[2])
        d3 = side(X, Y, *v[2], *v[0])
        return ((d1 >= 0) & (d2 >= 0) & (d3 >= 0)) | ((d1 <= 0) & (d2 <= 0) & (d3 <= 0))
    return rasterize(inside, ext), rho


def row(name, res):
    (mask, px), rho = res
    d_model, d_max, d_lt, d_ink = analyze(mask, px, rho)
    e_model = 100 * (d_model - d_ink) / d_ink
    e_max = 100 * (d_max - d_ink) / d_ink
    e_lt = 100 * (d_lt - d_ink) / d_ink
    print(f"{name:20s} {d_model:8.3f} {d_max:8.3f} {d_lt:8.3f} {d_ink:8.3f}   "
          f"| {e_model:+6.1f} {e_max:+6.1f} {e_lt:+6.1f}")


print("Form                   MODELL     MAX  LOCALTH  INKREIS   |  Abw.% ggue. Inkreis")
print("                     a*mean  2*maxED  meanLT   2*rho     | MODEL   MAX    LT")
print("-" * 84)

print("--- Kreise verschiedener Groesse ---")
for R in [0.5, 1.0, 2.0, 3.5]:
    row(f"Kreis R={R}", circle_mask(R))

print("--- Quadrat ---")
row("Quadrat a=1", square_mask(1.0))

print("--- Gleichseitige Dreiecke ---")
for s in [1.0, 2.0, 3.0]:
    row(f"Dreieck s={s}", eq_triangle_mask(s))

print("--- Rechtecke a=1, wachsendes b ---")
for b in [1.0, 2.0, 3.0, 5.0, 8.0]:
    row(f"Rechteck 1x{b:.0f}", rect_mask(1.0, b))