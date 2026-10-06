"""
Interaktive Porengrößen-Bestimmung aus einem geschlossenen Polygon.

Bedienung:
    - Linksklick setzt Polygon-Eckpunkte.
    - ENTER schliesst das Polygon und startet die Auswertung.
    - Rechtsklick / Backspace entfernt den letzten Punkt.

Zwei Groessen werden verglichen:
    1) EDM-Verfahren:  d_pore = alpha * mean(EDM)
       - EDM(x) = kontinuierlicher Abstand zur naechsten Polygonkante,
         nur im Inneren des Polygons.
       - Mittelwert ueber die Flaeche (Nullwerte auf dem Rand zaehlen nicht mit).
       - alpha = 6 (2D-Normierung auf den Inkreisdurchmesser).
       Der gezeichnete Kreis hat Radius d_pore/2 und Zentrum am EDM-Maximum.

    2) Analytisch exakt: der INKREIS.
       - Kontinuierliche Distanzfunktion f(x) = min_k dist(x, Kante_k).
       - Der Inkreismittelpunkt maximiert f; Inkreisradius rho = max f.
       - Fuer konvexe Formen ist das die exakte Referenz der Porengroesse:
         d_exakt = 2*rho (Inkreisdurchmesser).

Fuer Kreis / Quadrat / gleichseitiges Dreieck stimmen beide (bis auf
Diskretisierung) ueberein, da dort mean(EDM) = rho/3 und alpha=6.
Bei stark anisotropen (langen) Formen driftet das EDM-Verfahren
(alpha_eff wandert 6 -> 4), was sichtbar gemacht wird.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.path import Path
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize

ALPHA_2D = 6.0
GRID = 900  # Mindestanzahl Pixel auf der langen Bounding-Box-Seite (EDM-Raster)


# ---------- Geometrie: kontinuierliche Distanzfunktion ----------

def _point_segment_distance(px, py, ax, ay, bx, by):
    """Vektorisierter Abstand von Punkten (px,py) zum Segment A->B."""
    abx, aby = bx - ax, by - ay
    apx, apy = px - ax, py - ay
    denom = abx * abx + aby * aby
    t = np.zeros_like(px) if denom == 0 else (apx * abx + apy * aby) / denom
    t = np.clip(t, 0.0, 1.0)
    cx, cy = ax + t * abx, ay + t * aby
    return np.hypot(px - cx, py - cy)


def edge_distance_field(px, py, poly):
    """f(x) = min_k dist(x, Kante_k). Kontinuierlich, unabh. vom Innen/Aussen."""
    n = len(poly)
    dist = np.full(px.shape, np.inf)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        d = _point_segment_distance(px, py, ax, ay, bx, by)
        dist = np.minimum(dist, d)
    return dist


def point_in_polygon(px, py, poly):
    """Ray-Casting, vektorisiert. Gibt bool-Maske zurueck."""
    n = len(poly)
    inside = np.zeros(px.shape, dtype=bool)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cond = ((yi > py) != (yj > py)) & \
               (px < (xj - xi) * (py - yi) / (yj - yi + 1e-30) + xi)
        inside ^= cond
        j = i
    return inside


# ---------- EDM-Verfahren: exakt das Verfahren der HyPoPy-Software ----------
# (Analysis_neu._compute_pore_stats / 2D_interactive_EDM.py: Polygon auf ein
# Pixelgitter rastern, dann scipy.ndimage.distance_transform_edt -- NICHT die
# kontinuierliche, analytische edge_distance_field()-Kantendistanz oben, die
# ist nur fuer inscribed_circle() als exakte Vergleichsreferenz gedacht.)

def edm_method(poly):
    xs = poly[:, 0]; ys = poly[:, 1]
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    long0 = max(x1 - x0, y1 - y0)
    if long0 <= 1e-9:
        return 0.0, np.array([xs.mean(), ys.mean()]), 0.0

    # Rand um die Bounding-Box, damit die Rasterung eine echte Aussenkante hat
    # (ohne das haette z.B. ein achsenparalleles Quadrat, dessen Eckpunkte
    # bereits die Bounding-Box sind, gar keine Aussenpixel im Raster --
    # distance_transform_edt findet dann keine Null-Pixel und liefert
    # Falschwerte. Gleiche 5%-Marge wie in 2D_interactive_EDM.py.)
    margin = 0.05 * long0
    x0, x1 = x0 - margin, x1 + margin
    y0, y1 = y0 - margin, y1 + margin
    w, h = x1 - x0, y1 - y0
    pixel_size = max(w, h) / GRID

    # --- Schritt 1: Polygoninneres auf ein feines Gitter rastern (innen=1, aussen=0) ---
    nx = max(2, int(np.ceil(w / pixel_size)))
    ny = max(2, int(np.ceil(h / pixel_size)))
    xg = x0 + (np.arange(nx) + 0.5) * pixel_size
    yg = y0 + (np.arange(ny) + 0.5) * pixel_size
    PX, PY = np.meshgrid(xg, yg)
    inside = Path(poly).contains_points(np.column_stack([PX.ravel(), PY.ravel()])).reshape(PY.shape)
    mask = inside.astype(np.uint8)

    if not mask.any():
        return 0.0, np.array([xs.mean(), ys.mean()]), 0.0

    # --- Schritt 2: EDM des Innenbereichs (Abstand jedes Innen-Pixels zur naechsten Wand) ---
    dist_px = distance_transform_edt(mask)

    # --- Schritt 3+4: gleiche Formel wie Analysis_neu._compute_pore_stats
    # (dist_array -> diameter_array_um = dist/dx_res*2 -> Werte>0 filtern, d.h.
    # Aussenbereich/0 ignorieren -- entspricht Mittelwert in Weltkoordinaten,
    # nur schon mit dem Faktor 2 vorskaliert). dx_res = Pixel pro Welteinheit.
    dx_res = 1.0 / pixel_size
    diameter_array = (dist_px / dx_res).flatten() * 2.0
    diameter_array = diameter_array[diameter_array > 0]

    # --- Schritt 5: Porengroesse (Durchmesser) D = alpha * d_bar ---
    d_pore = float(np.mean(diameter_array * (ALPHA_2D / 2.0)))
    mean_edm = d_pore / ALPHA_2D

    # Zentrum = EDM-Maximum (Inkreis-Mittelpunkt)
    idx = np.unravel_index(np.argmax(dist_px), dist_px.shape)
    center = np.array([PX[idx], PY[idx]])
    return d_pore, center, mean_edm


# ---------- Analytisch exakt: Inkreis ----------

def inscribed_circle(poly):
    """Maximiere die Distanz-zur-naechsten-Kante ueber das Innere (Chebyshev-Zentrum)."""
    xs = poly[:, 0]; ys = poly[:, 1]
    # Startpunkt: Schwerpunkt
    c0 = np.array([xs.mean(), ys.mean()])

    def neg_dist(c):
        cx, cy = c
        if not point_in_polygon(np.array([cx]), np.array([cy]), poly)[0]:
            return 1e6 + np.hypot(cx - c0[0], cy - c0[1])
        d = edge_distance_field(np.array([cx]), np.array([cy]), poly)[0]
        return -d

    # Mehrere Starts, um lokale Maxima zu vermeiden
    best = None
    for sx in np.linspace(xs.min(), xs.max(), 5):
        for sy in np.linspace(ys.min(), ys.max(), 5):
            if not point_in_polygon(np.array([sx]), np.array([sy]), poly)[0]:
                continue
            res = minimize(neg_dist, np.array([sx, sy]), method="Nelder-Mead",
                           options={"xatol": 1e-6, "fatol": 1e-9})
            if best is None or res.fun < best.fun:
                best = res
    if best is None:
        return c0, 0.0
    rho = -best.fun
    return best.x, rho


# ---------- Interaktion ----------

class PolygonPicker:
    def __init__(self):
        self.pts = []
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.ax.set_title("Linksklick: Punkte setzen  |  ENTER: auswerten  |  "
                          "Backspace: letzten Punkt loeschen")
        self.ax.set_aspect("equal")
        self.ax.grid(True, alpha=0.3)
        self.line, = self.ax.plot([], [], "o-", color="tab:blue")
        self.done = False
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

    def on_click(self, e):
        if self.done or e.inaxes != self.ax:
            return
        if e.button == 1:
            self.pts.append((e.xdata, e.ydata))
        elif e.button == 3 and self.pts:
            self.pts.pop()
        self._redraw()

    def on_key(self, e):
        if e.key == "enter" and len(self.pts) >= 3:
            self.done = True
            self.evaluate()
        elif e.key == "backspace" and self.pts:
            self.pts.pop()
            self._redraw()

    def _redraw(self):
        if self.pts:
            xs, ys = zip(*self.pts)
            self.line.set_data(xs, ys)
        else:
            self.line.set_data([], [])
        self.fig.canvas.draw_idle()

    def evaluate(self):
        poly = np.array(self.pts, dtype=float)

        d_pore, c_edm, mean_edm = edm_method(poly)
        c_in, rho = inscribed_circle(poly)
        d_exact = 2 * rho

        self.ax.clear()
        self.ax.set_aspect("equal")
        self.ax.grid(True, alpha=0.3)

        # Polygon geschlossen zeichnen
        closed = np.vstack([poly, poly[0]])
        self.ax.plot(closed[:, 0], closed[:, 1], "-", color="black", lw=2)
        self.ax.fill(poly[:, 0], poly[:, 1], color="tab:blue", alpha=0.08)

        # EDM-Kreis (Verfahren)
        self.ax.add_patch(Circle(c_edm, d_pore / 2, fill=False,
                                 color="tab:red", lw=2, ls="-",
                                 label=f"EDM-Verfahren  d = {d_pore:.3f}"))
        self.ax.plot(*c_edm, "x", color="tab:red")

        # Inkreis (analytisch exakt)
        self.ax.add_patch(Circle(c_in, rho, fill=False,
                                 color="tab:green", lw=2, ls="--",
                                 label=f"Inkreis exakt   d = {d_exact:.3f}"))
        self.ax.plot(*c_in, "+", color="tab:green", ms=12)

        rel = 100 * (d_pore - d_exact) / d_exact if d_exact else float("nan")
        self.ax.set_title(
            f"mean(EDM) = {mean_edm:.4f}   alpha = {ALPHA_2D:.0f}\n"
            f"EDM d = {d_pore:.3f}   |   Inkreis d = {d_exact:.3f}   "
            f"|   Abweichung = {rel:+.1f}%"
        )
        self.ax.legend(loc="upper right")
        self.fig.canvas.draw_idle()

        print(f"mean(EDM)        = {mean_edm:.5f}")
        print(f"EDM-Verfahren  d = {d_pore:.5f}  (alpha={ALPHA_2D})")
        print(f"Inkreis exakt  d = {d_exact:.5f}  (rho={rho:.5f})")
        print(f"Abweichung       = {rel:+.2f}%")


if __name__ == "__main__":
    print(__doc__)
    picker = PolygonPicker()
    plt.show()