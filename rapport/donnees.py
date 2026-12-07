"""Données des figures du rapport (pgfplots). Reprend prix_options_ml.py sans le modifier.
Usage : python rapport/donnees.py (depuis la racine du dépôt)."""
import os, sys
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
ici = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(ici))
import prix_options_ml as m

out = os.path.join(ici, "donnees"); os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(m.GRAINE)
bs = m.call_black_scholes(100., 100., 1., .2, .03)
with open(os.path.join(out, "convergence.dat"), "w") as f:
    f.write("n prix et err\n")
    for n in [1_000, 10_000, 100_000, 1_000_000]:
        p, e = m.call_monte_carlo(100., 100., 1., .2, .03, n, rng)
        f.write(f"{n} {p:.4f} {e:.4f} {abs(p-bs):.4f}\n")
xa, ya = m.tirer_options(m.N_APPRENTISSAGE, rng); xt, yt = m.tirer_options(m.N_TEST, rng)
sc = StandardScaler().fit(xa)
mod = MLPRegressor(hidden_layer_sizes=(64, 64), activation="relu", max_iter=200, early_stopping=True, random_state=m.GRAINE)
mod.fit(sc.transform(xa), ya)
err = mod.predict(sc.transform(xt)) - yt
print("MAE %", np.mean(np.abs(err))*100, "R2", 1-np.sum(err**2)/np.sum((yt-yt.mean())**2))
h, b = np.histogram(err*100, bins=50, range=(-0.6, 0.6))
with open(os.path.join(out, "histogramme.dat"), "w") as f:
    f.write("x n\n" + "".join(f"{(b[i]+b[i+1])/2:.4f} {h[i]}\n" for i in range(len(h))))
print("hors plage", np.sum(np.abs(err*100) > 0.6))
# Prix appris contre Black-Scholes pour T = 1 an, sigma = 20 %, r = 3 %
mny = np.linspace(0.6, 1.4, 41)
g = np.column_stack([mny, np.full_like(mny, 1.), np.full_like(mny, .2), np.full_like(mny, .03)])
with open(os.path.join(out, "courbe.dat"), "w") as f:
    f.write("m bs rn\n" + "".join(f"{a:.3f} {100*c:.4f} {100*d:.4f}\n" for a, c, d in zip(mny, m.call_black_scholes(mny, 1., 1., .2, .03), mod.predict(sc.transform(g)))))
# Erreur absolue moyenne par tranche de moneyness
bins = np.linspace(0.6, 1.4, 9); idx = np.digitize(xt[:, 0], bins) - 1
with open(os.path.join(out, "erreur_moneyness.dat"), "w") as f:
    f.write("m mae rel\n")
    for i in range(8):
        s = idx == i; liq = s & (yt > 0.01)
        f.write(f"{(bins[i]+bins[i+1])/2:.2f} {np.mean(np.abs(err[s]))*100:.4f} {np.mean(np.abs(err[liq])/yt[liq])*100:.3f}\n")
