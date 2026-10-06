"""
=============================================================================
DIFFUSION DURCH EIN POROESES MEDIUM
Grafik 1: normierte Diffusionskonstante D/D0 vs. Partikelgroesse,
          mit den beiden Porengroessen als senkrechte Linien:
             - Hypopy         : d = alpha * mean(EDT)   (dein Modell)
             - MaxInclSphere  : d = 2 * max(EDT)        (groesste einbeschr. Kugel)
Grafik 2: die Porenstruktur (Medium) grafisch, mit eingezeichneter
          gemessener Porengroesse und einigen Partikelgroessen zum Vergleich.
=============================================================================
"""

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# ------------------------- KONFIGURATION -------------------------
# Alle Laengen in µm.
MEDIUM_TYPE =  "random" #"ordered"    # "ordered" (Gitter) | "random" (Poisson)
R_OBST      = 0.5          # Hindernisradius (Durchmesser 1)
SPACING     = 10.0         # Gitterabstand / mittlerer Abstand
N_SIDE      = 55           # N_SIDE^2 Hindernisse
ALPHA       = 6.0          # Kalibrierfaktor deines Modells (2D)
SEED        = np.random.randint(0, 80)  # Zufallsgenerator-Seed (fester Wert = reproduzierbar)

# Partikelgroessen: Sweep fuer Grafik 1 (D/D0 vs. Partikelgroesse)
RP_MIN      = SPACING * 3 / 3   # µm, kleinster Partikelradius im Sweep
RP_MAX      = SPACING * 2.2     # µm, groesster Partikelradius im Sweep
N_RP        = 60                # Anzahl Partikelgroessen im Sweep

# Partikelgroessen: Vergleichsdarstellung in Grafik 2 (Porenstruktur)
DEMO_RPS    = np.arange(RP_MIN, RP_MAX, (RP_MAX - RP_MIN) / 4)  # µm, Radien; letzter = kritische Groesse

# Simulation
N_PART      = 2000
N_STEPS     = 1200
N_REPEATS   = 3             # Wiederholungen der Diffusionssimulation je Partikelgroesse
# -----------------------------------------------------------------

# --------------------- PHYSIK (Stokes-Einstein) -------------------
# Schrittweite jedes Partikels wird aus seiner physikalischen Diffusions-
# konstante D0(r) = kB*T / (6*pi*eta*r) (Stokes-Einstein) abgeleitet,
# statt eine feste Schrittlaenge fuer alle Partikelgroessen zu benutzen.
# Zeiten in s, Laengen in µm, Medium: Wasser.
KB       = 1.380649e-23    # J/K, Boltzmann-Konstante
T_KELVIN = 400.0           # K
DT_PHYS  = 1.0e-3          # s, physikalische Zeit pro Simulationsschritt
R_MIN_UM = 1.0e-3          # µm, unterer Grenzwert fuer den hydrodynamischen
                            #     Radius (verhindert die Stokes-Einstein-
                            #     Singularitaet bei rp -> 0; Groessenordnung
                            #     eines kleinen Molekuels/Ions)


def water_viscosity_pa_s(T):
    """Dynamische Viskositaet von Wasser, Andrade/Vogel-Naeherung
    eta(T) = 2.414e-5 * 10**(247.8/(T-140))  [Pa*s], T in K,
    gueltig etwa im Bereich 273-640 K (Reid/Prausnitz/Poling)."""
    return 2.414e-5 * 10.0 ** (247.8 / (T - 140.0))


ETA_WATER = water_viscosity_pa_s(T_KELVIN)   # Pa*s


def stokes_einstein_D_um2_s(r_um, T=T_KELVIN, eta=ETA_WATER):
    """Diffusionskonstante D0(r) = kB*T / (6*pi*eta*r) eines kugelfoermigen
    Partikels vom hydrodynamischen Radius r_um [µm] in Wasser, in µm^2/s."""
    r_m = max(r_um, R_MIN_UM) * 1e-6
    D_m2_s = KB * T / (6.0 * np.pi * eta * r_m)
    return D_m2_s * 1e12   # m^2/s -> µm^2/s


def step_length_um(rp):
    """Schrittweite eines 2D-Zufallswegs mit fester Schrittlaenge, die im
    Mittel dieselbe mittlere quadratische Verschiebung wie physikalische
    Diffusion erzeugt: <r^2> = 4*D0*dt = STEP^2."""
    D0 = stokes_einstein_D_um2_s(rp)
    return np.sqrt(4.0 * D0 * DT_PHYS)


print(f"Wasser bei T={T_KELVIN:.0f} K: eta = {ETA_WATER*1e3:.4f} mPa*s, "
      f"dt_phys = {DT_PHYS*1e3:.3f} ms")
# -----------------------------------------------------------------

rng = np.random.default_rng(SEED)
L = SPACING * N_SIDE


def make_obstacles():
    if MEDIUM_TYPE == "ordered":
        c = np.arange(N_SIDE) * SPACING + SPACING / 2
        OX, OY = np.meshgrid(c, c)
        return np.column_stack([OX.ravel(), OY.ravel()])
    pts, target, tries = [], N_SIDE * N_SIDE, 0
    while len(pts) < target and tries < target * 500:
        cand = rng.uniform(0, L, 2)
        ok = all(
            (min(abs(cand[0]-p[0]), L-abs(cand[0]-p[0]))**2 +
             min(abs(cand[1]-p[1]), L-abs(cand[1]-p[1]))**2) >= (2.05*R_OBST)**2
            for p in pts)
        if ok:
            pts.append(cand)
        tries += 1
    return np.array(pts)


obst = make_obstacles()
obst_tree = cKDTree(obst, boxsize=L)   # fuer schnelle periodische Naehe-Abfragen

# ---- Porengroessen des leeren Mediums (r_p = 0) ----
G = 800
gx = np.linspace(0, L, G, endpoint=False)
Xg, Yg = np.meshgrid(gx, gx)
px = L / G

grid_pts = np.column_stack([Xg.ravel(), Yg.ravel()])
forb = (obst_tree.query_ball_point(grid_pts, R_OBST, workers=-1,
                                    return_length=True) > 0).reshape(Xg.shape)
accessible = ~forb

# distance_transform_edt kennt keine periodischen Raender; das Gitter wird
# dafuer 3x3 gekachelt (wie beim Diffusions-Random-Walk und der obst_tree-
# Abfrage per boxsize=L) und danach auf die Mitte zurueckgeschnitten, damit
# auch Poren an den Domaenenraendern korrekt (umlaufend) vermessen werden.
accessible_tiled = np.tile(accessible, (3, 3))
edt = distance_transform_edt(accessible_tiled)[G:2*G, G:2*G] * px
vals = edt[accessible]; vals = vals[vals > 0]
d_hypopy = ALPHA * vals.mean()      # dein Modell
d_maxincl = 2.0 * edt.max()         # max inscribed sphere

# Ort der groessten einbeschriebenen Kugel (fuer Grafik 2)
idx = np.unravel_index(np.argmax(edt), edt.shape)
c_maxincl = (Xg[idx], Yg[idx])


# ---- Diffusionssimulation ----
def blocked(P, reff2):
    counts = obst_tree.query_ball_point(np.mod(P, L), np.sqrt(reff2),
                                         workers=-1, return_length=True)
    return counts > 0


def simulate(rp):
    reff2 = (R_OBST + rp) ** 2
    step = step_length_um(rp)
    P = np.empty((0, 2)); guard = 0
    while len(P) < N_PART and guard < 100:
        cand = rng.uniform(0, L, (N_PART * 4, 2))
        P = np.vstack([P, cand[~blocked(cand, reff2)]]); guard += 1
    if len(P) < 10:
        return 0.0
    P = P[:N_PART]; start = P.copy(); unwrap = P.copy()
    for _ in range(N_STEPS):
        ang = rng.uniform(0, 2*np.pi, len(P))
        d = np.column_stack([np.cos(ang), np.sin(ang)]) * step
        newP = (P + d) % L
        mv = ~blocked(newP, reff2)
        P[mv] = newP[mv]; unwrap[mv] += d[mv]
    return np.mean(np.sum((unwrap - start)**2, axis=1))


rps = np.linspace(RP_MIN, RP_MAX, N_RP)


part_diam_all, DnD0_all = [], []   # alle einzelnen Messpunkte (je rp x N_REPEATS)
part_diam, DnD0 = [], []           # Mittelwert je Partikelgroesse (fuer die Kurve)
print(f"{'rp':>5} {'2*rp':>6} {'rep':>4} {'STEP':>7} {'D0':>9} {'D/D0':>7}")
print("-"*46)
blocked_from_here = False   # sobald D/D0 = 0: groessere Partikel nicht mehr simulieren
for rp in rps:
    step = step_length_um(rp)
    d_reps = []
    if blocked_from_here:
        for rep in range(N_REPEATS):
            d_reps.append(0.0)
            part_diam_all.append(2*rp); DnD0_all.append(0.0)
            print(f"{rp:5.2f} {2*rp:6.2f} {rep+1:4d} {step:7.3f} "
                  f"{stokes_einstein_D_um2_s(rp):9.3f} {0.0:7.3f}  (uebersprungen)")
    else:
        reff2 = (R_OBST + rp)**2
        acc_frac = 1 - blocked(np.column_stack([Xg.ravel(), Yg.ravel()]), reff2).mean()
        msd_free = N_STEPS * step**2
        for rep in range(N_REPEATS):
            d = 0.0 if (acc_frac < 1e-4) else simulate(rp)/msd_free
            d_reps.append(d)
            part_diam_all.append(2*rp); DnD0_all.append(d)
            print(f"{rp:5.2f} {2*rp:6.2f} {rep+1:4d} {step:7.3f} "
                  f"{stokes_einstein_D_um2_s(rp):9.3f} {d:7.3f}")
    mean_d = np.mean(d_reps)
    part_diam.append(2*rp); DnD0.append(mean_d)
    if mean_d == 0.0:
        blocked_from_here = True

part_diam_all = np.array(part_diam_all); DnD0_all = np.array(DnD0_all)
part_diam = np.array(part_diam); DnD0 = np.array(DnD0)


# =========================== GRAFIK 1 ===========================
fig1, ax = plt.subplots(figsize=(10, 6.5))
ax.plot(part_diam_all, DnD0_all, 'o', color='tab:blue', ms=4, alpha=0.35,
        label=f'$D/D_0$ (Einzelmessungen, {N_REPEATS}x je Groesse)')
ax.plot(part_diam, DnD0, 'o-', color='tab:blue', lw=2, ms=6,
        label='$D/D_0$ (Mittelwert)')
ax.axvline(d_hypopy, color='tab:green', ls='--', lw=2.2,
           label=f'Hypopy  d = {d_hypopy:.2f}')
ax.axvline(d_maxincl, color='tab:red', ls='-.', lw=2.2,
           label=f'MaxInclSphere  d = {d_maxincl:.2f}')
ax.axhline(0, color='gray', lw=0.8)
ax.set_xlabel('Partikelgroesse (Durchmesser $2 r_p$)')
ax.set_ylabel('normierte Diffusionskonstante $D/D_0$')
ax.set_title(f'Diffusion vs. Partikelgroesse  ({MEDIUM_TYPE} Medium)')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('diffusion_kurve.png', dpi=140, bbox_inches='tight')
print(f"\ngespeichert: diffusion_kurve.png")


# =========================== GRAFIK 2 ===========================
# Porenstruktur + gemessene Porengroessen + Partikelgroessen im Vergleich
fig2, ax2 = plt.subplots(figsize=(9, 9))

# EDT-Feld als Hintergrund (zeigt die Weite des Porenraums)
im = ax2.imshow(np.where(accessible, edt, np.nan), origin='lower',
                extent=[0, L, 0, L], cmap='Blues', alpha=0.9)
plt.colorbar(im, ax=ax2, fraction=0.046, label='Abstand zur naechsten Wand (EDT)')

# Hindernisse
for oxc, oyc in obst:
    ax2.add_patch(Circle((oxc, oyc), R_OBST, color='black', zorder=3))

# gemessene Porengroessen als Kreise, zentriert an der groessten Kammer
ax2.add_patch(Circle(c_maxincl, d_maxincl/2, fill=False, edgecolor='tab:red',
                     lw=2.5, ls='-.', zorder=4,
                     label=f'MaxInclSphere d={d_maxincl:.2f}'))
ax2.add_patch(Circle(c_maxincl, d_hypopy/2, fill=False, edgecolor='tab:green',
                     lw=2.5, ls='--', zorder=4,
                     label=f'Hypopy d={d_hypopy:.2f}'))

# einige Partikelgroessen zum Groessenvergleich (als gefuellte Kreise unten links)
colors = ['tab:orange', 'tab:purple', 'tab:brown', 'crimson']
x0 = 0.10 * L
y0 = 0.10 * L
for rp, col in zip(DEMO_RPS, colors):
    ax2.add_patch(Circle((x0, y0), rp, color=col, alpha=0.55, zorder=5))
    ax2.plot([], [], 'o', color=col, ms=10,
             label=f'Partikel $2r_p$={2*rp:.1f}')

ax2.set_xlim(0, L); ax2.set_ylim(0, L)
ax2.set_aspect('equal')
ax2.set_title('Porenstruktur mit gemessener Porengroesse\n'
              'und Partikelgroessen im Vergleich')
ax2.legend(loc='upper right', fontsize=9, framealpha=0.95)
plt.tight_layout()
plt.savefig('porenstruktur.png', dpi=140, bbox_inches='tight')
print(f"gespeichert: porenstruktur.png")

print(f"\nHypopy         d = {d_hypopy:.3f}")
print(f"MaxInclSphere  d = {d_maxincl:.3f}")
plt.show()