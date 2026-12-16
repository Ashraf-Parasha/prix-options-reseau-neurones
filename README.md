# Un réseau de neurones peut-il évaluer une option plus vite que Monte-Carlo ?

**Dérivés actions et apprentissage automatique : prix d'un call européen par Black-Scholes, Monte-Carlo et réseau de neurones.**
Finance de marché · options · apprentissage automatique · simulation Monte-Carlo · Python, NumPy, SciPy, scikit-learn

![Convergence de Monte-Carlo et erreur du réseau](figures/prix_options_ml.png)

📄 [Rapport PDF (6 pages)](rapport/rapport.pdf) · 🇬🇧 [Version anglaise de ce projet](https://github.com/Ashraf-Parasha/ml-option-pricing)

## Problématique

Monte-Carlo évalue presque n'importe quel produit dérivé, mais lentement. Un réseau de neurones, entraîné une fois hors
ligne, rend un prix presque instantanément. **Peut-il reproduire le prix d'une option plus vite que Monte-Carlo, et avec
quelle erreur ?** Le test porte sur un call européen, où Black-Scholes donne le prix exact.

## Réponse en une ligne

Le réseau se trompe en moyenne de **0,11 % du prix d'exercice** (R² = 0,99992) et va environ **2 000 fois plus vite** qu'un
Monte-Carlo à 100 000 trajectoires.

## Méthode

- **Black-Scholes** : prix de référence en formule fermée.
- **Monte-Carlo** : mouvement brownien géométrique, convergence en `1/sqrt(N)` jusqu'à 1 000 000 de trajectoires.
- **Réseau de neurones** (`MLPRegressor` de scikit-learn, 2 × 64 neurones, ReLU) : entraîné sur 100 000 options simulées
  pour apprendre `prix / K` en fonction de `(S/K, T, sigma, r)`.

## Résultats

Option de référence (S = K = 100, T = 1 an, sigma = 20 %, r = 3 %) : prix de Black-Scholes 9,4134. Graine 42.

| Trajectoires | Prix Monte-Carlo | Erreur type |
|---|---|---|
| 1 000 | 8,8811 | 0,4293 |
| 10 000 | 9,3590 | 0,1421 |
| 100 000 | 9,3936 | 0,0449 |
| 1 000 000 | 9,4200 | 0,0141 |

Réseau de neurones sur 20 000 options de test jamais vues :

| Mesure | Valeur |
|---|---|
| R² | 0,99992 |
| Erreur absolue moyenne | 0,106 % du prix d'exercice |
| 99e centile de l'erreur absolue | 0,351 % du prix d'exercice |
| Erreur relative moyenne (options de plus de 1 % du prix d'exercice) | 1,31 % |

Sur les 20 000 options de test, 430 prix bruts dépassent les bornes théoriques, dont 135 prix négatifs. La projection dans l’intervalle admissible ramène l’erreur absolue moyenne de 0,106 % à 0,104 % du prix d’exercice. Le tableau présente les scores bruts.

Temps pour évaluer 20 000 options (machine à deux cœurs, à titre indicatif) : Black-Scholes 3 ms, réseau de neurones
26 ms, Monte-Carlo à 100 000 trajectoires par option 57 s. Le réseau va environ 2 000 fois plus vite que Monte-Carlo.

## Limites

- Pour un call européen, le réseau ne sert à rien en pratique (Black-Scholes est exact et plus rapide) : c'est une preuve
  de concept pour les produits sans formule fermée.
- Valable uniquement dans les plages d'apprentissage ; ni borne d'erreur, ni garantie d'absence d'arbitrage.

## Reproduire

```bash
pip install -r requirements.txt
python prix_options_ml.py        # Monte-Carlo, apprentissage du réseau, chronométrage, figure
```

Rapport : `python rapport/donnees.py && cd rapport && pdflatex rapport.tex` (figures pgfplots, style commun `rapport-ash.sty`).

## Structure du dépôt

| Fichier | Rôle |
|---|---|
| `prix_options_ml.py` | Black-Scholes, Monte-Carlo, réseau de neurones, mesures de précision et de vitesse, figure |
| `figures/prix_options_ml.png` | Convergence de Monte-Carlo et distribution des erreurs du réseau |
| `rapport/rapport.pdf`, `rapport/` | Rapport de 6 pages, sa source LaTeX et les données de ses figures |

---

Bilal Ashraf · Master en Ingénierie Mathématique, Université Côte d'Azur
