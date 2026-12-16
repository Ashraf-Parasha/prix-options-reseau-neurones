"""
Trois façons d'évaluer un call européen : Black-Scholes, Monte-Carlo, réseau de neurones.

1. Formule fermée de Black-Scholes (prix de référence).
2. Monte-Carlo sous un mouvement brownien géométrique, avec sa vitesse de convergence.
3. Un réseau de neurones entraîné à apprendre la fonction de prix
       (S/K, T, sigma, r)  ->  prix / K
   puis comparé aux deux autres méthodes en précision et en vitesse.

Usage :  python prix_options_ml.py
"""
import os
import time

import numpy as np
from scipy.stats import norm
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GRAINE = 42
N_APPRENTISSAGE, N_TEST = 100_000, 20_000


# ------------------------------------------------------------ Black-Scholes
def call_black_scholes(s, k, t, sigma, r):
    """Prix Black-Scholes d'un call européen (sans dividende). Vectorisé."""
    d1 = (np.log(s / k) + (r + 0.5 * sigma**2) * t) / (sigma * np.sqrt(t))
    d2 = d1 - sigma * np.sqrt(t)
    return s * norm.cdf(d1) - k * np.exp(-r * t) * norm.cdf(d2)


# -------------------------------------------------------------- Monte-Carlo
def call_monte_carlo(s, k, t, sigma, r, n_traj, rng):
    """Prix Monte-Carlo d'un call européen. Renvoie (prix, erreur type)."""
    z = rng.standard_normal(n_traj)
    s_t = s * np.exp((r - 0.5 * sigma**2) * t + sigma * np.sqrt(t) * z)
    gain = np.exp(-r * t) * np.maximum(s_t - k, 0.0)
    return gain.mean(), gain.std(ddof=1) / np.sqrt(n_traj)


# ----------------------------------------------------- données d'apprentissage
def tirer_options(n, rng):
    """Paramètres d'options tirés au hasard. Entrées : S/K, maturité, volatilité, taux.

    Le prix est homogène en (S, K) : le réseau apprend prix / K en fonction
    de S / K, ce qui retire une entrée et tout problème d'échelle.
    """
    x = np.column_stack([
        rng.uniform(0.6, 1.4, n),      # moneyness S / K
        rng.uniform(0.1, 2.0, n),      # maturité en années
        rng.uniform(0.10, 0.60, n),    # volatilité
        rng.uniform(0.00, 0.06, n),    # taux sans risque
    ])
    y = call_black_scholes(x[:, 0], 1.0, x[:, 1], x[:, 2], x[:, 3])
    return x, y


def main():
    rng = np.random.default_rng(GRAINE)

    # --- 1. Black-Scholes contre Monte-Carlo sur une option
    s, k, t, sigma, r = 100.0, 100.0, 1.0, 0.20, 0.03
    bs = call_black_scholes(s, k, t, sigma, r)
    print("Option de référence : S = K = 100, T = 1 an, sigma = 20 %, r = 3 %")
    print(f"Prix Black-Scholes = {bs:.4f}\n")
    print("--- Convergence du Monte-Carlo ---")
    nb_traj = [1_000, 10_000, 100_000, 1_000_000]
    erreurs_mc, ecarts_mc = [], []
    for n in nb_traj:
        prix, et = call_monte_carlo(s, k, t, sigma, r, n, rng)
        erreurs_mc.append(abs(prix - bs))
        ecarts_mc.append(et)
        print(f"N = {n:>9,}   prix = {prix:8.4f}   erreur type = {et:.4f}   |erreur| = {abs(prix - bs):.4f}")

    # --- 2. Réseau de neurones
    x_app, y_app = tirer_options(N_APPRENTISSAGE, rng)
    x_test, y_test = tirer_options(N_TEST, rng)
    normaliseur = StandardScaler().fit(x_app)
    modele = MLPRegressor(hidden_layer_sizes=(64, 64), activation="relu", max_iter=200,
                          early_stopping=True, random_state=GRAINE)
    debut = time.perf_counter()
    modele.fit(normaliseur.transform(x_app), y_app)
    duree_app = time.perf_counter() - debut

    pred = modele.predict(normaliseur.transform(x_test))
    # Conserver les scores bruts pour que la correction reste mesurable.
    m, t, _, rate = x_test.T
    lower = np.maximum(0.0, m - np.exp(-rate * t))
    upper = m
    bounded = np.clip(pred, lower, upper)
    assert np.all((bounded >= lower) & (bounded <= upper))
    outside = (pred < lower - 1e-12) | (pred > upper + 1e-12)
    print("Prix négatifs:", int((pred < 0).sum()))
    print("Hors bornes:", int(outside.sum()))
    print("Erreur absolue après projection (% du strike):", round(float(np.abs(bounded - y_test).mean() * 100), 5))
    err = pred - y_test
    liquides = y_test > 0.01                    # options qui valent plus de 1 % du strike
    print(f"\n--- Réseau de neurones (2 x 64 neurones, {N_APPRENTISSAGE:,} prix d'apprentissage) ---")
    print(f"Durée d'apprentissage    = {duree_app:.1f} s  ({modele.n_iter_} époques)")
    print(f"R^2 sur le test          = {1 - np.sum(err**2) / np.sum((y_test - y_test.mean())**2):.5f}")
    print(f"Erreur absolue moyenne   = {np.mean(np.abs(err)) * 100:.3f} % du strike")
    print(f"RMSE                     = {np.sqrt(np.mean(err**2)) * 100:.3f} % du strike")
    print(f"99e centile de |erreur|  = {np.percentile(np.abs(err), 99) * 100:.3f} % du strike")
    print(f"Erreur relative moyenne  = {np.mean(np.abs(err[liquides]) / y_test[liquides]):.2%}"
          f"  (options de prix > 1 % du strike, {liquides.mean():.0%} du test)")

    # --- 3. Vitesse : temps pour évaluer les 20 000 options de test
    debut = time.perf_counter()
    call_black_scholes(x_test[:, 0], 1.0, x_test[:, 1], x_test[:, 2], x_test[:, 3])
    t_bs = time.perf_counter() - debut

    debut = time.perf_counter()
    modele.predict(normaliseur.transform(x_test))
    t_rn = time.perf_counter() - debut

    n_chrono, n_traj = 200, 100_000
    debut = time.perf_counter()
    for ligne in x_test[:n_chrono]:
        call_monte_carlo(ligne[0], 1.0, ligne[1], ligne[2], ligne[3], n_traj, rng)
    t_mc = (time.perf_counter() - debut) / n_chrono * N_TEST    # extrapolé à 20 000 options

    print(f"\n--- Temps pour évaluer {N_TEST:,} options ---")
    print(f"Black-Scholes (formule fermée)        = {t_bs * 1e3:9.1f} ms")
    print(f"Réseau de neurones                    = {t_rn * 1e3:9.1f} ms")
    print(f"Monte-Carlo ({n_traj:,} trajectoires) = {t_mc * 1e3:9.0f} ms  (extrapolé à partir de {n_chrono} options)")
    print(f"Réseau de neurones contre Monte-Carlo : {t_mc / t_rn:,.0f} fois plus rapide")

    # --- figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.loglog(nb_traj, ecarts_mc, "o-", color="#1F5A8C", lw=2, label="Erreur type du Monte-Carlo")
    ax1.loglog(nb_traj, ecarts_mc[0] * np.sqrt(nb_traj[0] / np.array(nb_traj)),
               "--", color="#7A808C", label=r"$1/\sqrt{N}$")
    ax1.set_xlabel("Nombre de trajectoires N")
    ax1.set_ylabel("Erreur type")
    ax1.set_title("Convergence du Monte-Carlo")
    ax1.legend()
    ax2.hist(err * 100, bins=80, color="#1F5A8C")
    ax2.set_xlabel("Erreur du réseau (% du strike)")
    ax2.set_ylabel("Nombre d'options de test")
    ax2.set_title("Erreur de prix du réseau de neurones")
    fig.tight_layout()
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/prix_options_ml.png", dpi=150)
    print("\nFigure enregistrée : figures/prix_options_ml.png")


if __name__ == "__main__":
    main()
