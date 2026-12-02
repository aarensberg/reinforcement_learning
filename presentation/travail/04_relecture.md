# Relecture indépendante de la présentation orale (deck HTML et script)

> Rapport du sous-agent relecteur, archivé tel quel. Les suites données à chaque correctif sont dans
> `05_correctifs.md`.

**Périmètre.** J'ai relu `presentation/deck.html`, `presentation/presentation.html` (le fichier construit), les 12 figures de `presentation/figures/`, `make_figures.py`, `build_deck.py`, `script.md` et `travail/03_decoupage.md`. Je les ai confrontés à `README.md`, `LOG.md`, `PRESENTATION.md`, `results/`, `eval/` et `data/`.

**Méthode.** Aucun fichier du dépôt n'a été modifié, aucun entraînement ni `final`/`wf-final` n'a été lancé. Les scripts de vérification et les captures sont dans le dossier temporaire de session `scratchpad/relecture/` :
- `rebuild.py` : régénère les figures et le deck dans le scratchpad, puis les compare aux fichiers du dépôt ;
- `hist.py` et `wf.py` : recalculent les chiffres ;
- `pw.py`, `pw2.py`, `pw3.py` : tests Playwright dans Chrome en contexte `offline=True` ;
- `shots/*.png` : une capture par état de chaque slide, plus les notes et les tailles d'écran.

---

## 1. Synthèse

Le deck est sobre, bien construit et honnête dans l'ensemble. Le récit (v1 → échec sur le test → v2 → bilan) est clair, les échecs sont exposés et la conclusion apporte une idée nouvelle.

**Ce qui fonctionne :**
- **Mode hors ligne :** une seule requête, le fichier lui-même. Les 12 images se décodent et la console n'affiche aucune erreur.
- **Raccourcis clavier :** tous fonctionnent.
- **Fichier construit :** il est à jour. Le rebuild donne un `presentation.html` identique octet pour octet.
- **Figures :** elles se régénèrent à l'identique depuis les données. Seuls les identifiants internes des SVG diffèrent, le texte est identique.
- **Chiffres :** presque tous sont exacts.

**Ce qui reste à corriger :**
- **Un libellé faux sur la slide 6.** « +11 355 % rejoué sur son année d'entraînement » n'est pas un rejeu (voir P1-2).
- **La durée risque de dépasser 10 minutes** une fois le script dit en phrases complètes (P1-1).
- **Des unités mélangées sur la slide 13.** Moyenne des seeds et ensemble se côtoient, et une comparaison qui relativise le « ✓ drawdown » manque.
- **Plusieurs formulations à resserrer** sur les slides 7, 8, 9 et 11 et dans le script.
- **Une interprétation sera probablement attaquée en questions.** La baisse du drawdown en v2 s'explique entièrement par la baisse de l'exposition brute, ce qui était attendu par construction.

---

## 2. Vérification des chiffres

Légende : ✓ = exact ; ⚠ = exact mais libellé, arrondi ou unité à revoir ; ✗ = faux ou trompeur.

| Slide | Chiffre affiché | Source / recalcul | Verdict |
|---|---|---|---|
| 2 | entraînement −44 %, validation −4.3 %, test « ? » | Clôtures de `data/binance-…-20250810-20260917.pkl` : −43.99 %, −4.26 % ; `train_market_return` = −0.4399 | ✓ (mais LOG E11/E15 et `PRESENTATION.md` disent −45 %, voir P3) |
| 2 | frais 0.01 %, positions −1 · 0 · 0.5 · 1 · 2 | `config.py`, LOG E01 | ✓ |
| 3 | 64×64, buffer 50 k, batch 64, cible /250, MSE · Adam, 5 features | `config.py` l. 43-48, `features.py` l. 20-24 | ✓ |
| 3 | 58 tests | `pytest --collect-only` : 58 | ✓ |
| 4 | Q ≈ 0.1 | `q_mean` de la baseline sur 10 seeds : 0.19 (épisode 1) → 0.074 (épisode 30) | ✓ (ordre de grandeur) |
| 4 | \|r\| ≈ 0.005 | Log-rendements horaires sur la période d'entraînement : moyenne de \|r\| = 0.0031, écart-type = 0.0047 | ⚠ c'est σ(r), pas \|r\| |
| 4 | −7.2 / −11.8 / −1.2 / +4.3 % | `results/runs.csv`, `val_tail_return` | ✓ |
| 5 | +4.3 / −1.8 / −3.4 / +4.6 / −0.9 / +1.7 % | `runs.csv` (p2_ddqn = −1.849 %) | ✓ (LOG E07 écrit −1.9 % : arrondi faux dans le LOG) |
| 6 | **+11 355 %** « rejoué sur son année d'entraînement » | Moyenne de `train_portfolio_return` à l'épisode 30 de **norm_rscale** (5 seeds, de +1 952 % à +22 221 %) : épisode d'entraînement en ligne, ε = 0.01, poids mis à jour en continu. Ce n'est **pas** un rejeu. Le vrai rejeu glouton de la finale v1 sur l'entraînement donne **+1 374 %** (`eval/v1/robustness_metrics.csv`, LOG E17, README « ×14.7 ») | ✗ libellé |
| 6 | −44 % | `train_market_return` = −0.4399 | ✓ |
| 6 | 636 → 179 trades | `summary.csv` : norm_rscale 636.2, p3_turnover 179.0 | ✓ |
| 6 | −16.9 % (3 ans) | `summary.csv` : p3_hist3y −0.1691 | ✓ (le libellé ne précise pas qu'il s'agit de la validation) |
| 6 | +1 918 % ; validation −1.1 % | Moyenne de `train_portfolio_return` de p3_small_l2 = 19.177 ; `val_tail` −1.09 % | ⚠ même métrique d'entraînement que +11 355 % |
| 7 | +4.3 / +0.4 / +4.8 / +11.7 / +11.3 % ; 636 / 322 / 179 / 85 / 22 trades ; baseline −7.2 % | `runs.csv`, `summary.csv` (p4_turn10 : 84.5 trades, 10 seeds ; les autres : 5 seeds) | ✓ (la validation n'est pas monotone entre 0 et 0.02 %, voir P2) |
| 8 | −9.85 % | `eval/v1/evaluation_results.csv` : moyenne −9.849 % | ✓ |
| 8 | +21.12 % | Clôtures du test et `market_return` = 0.2112 | ✓ |
| 8 | **80 %** du temps à découvert, à côté de « finale v1, évaluation officielle » | 80 % = moyenne des 10 seeds de p4_turn10. L'agent soumis (seed 7) est à **82.5 %**, soit « +83 % » dans `eval/v1/robustness_analysis.md` l. 119 | ⚠ attribution |
| 9 | r = −0.20 ; n = 105 ; 18 configurations ; buy & hold +21.1 % | `runs_with_test.csv` : r = −0.2023, 105 lignes, 18 configurations | ✓ (mais l'axe x est le checkpoint retenu, alors que les slides 4-7 montrent les 10 derniers épisodes ; avec cette métrique, r = −0.33) |
| 10 | Formule du score, ≤ 150 trades, 10 + 4 folds | LOG E18, `walkforward.make_folds` | ✓ |
| 11 | Pentes 0.71 / 1.17 / 0.15 | `np.polyfit` sur `selection_per_fold.csv` : 0.7124 / 1.1739 / 0.1548 | ✓ |
| 11 | Exposition nette +0.70 → +0.04 | `selection_selection.csv` : 0.7043 / 0.0431 | ✓ |
| 12 | r = +0.945 (100 modèles) | `selection_symmetry.csv`, w6 : 0.9447, n = 100 | ✓ |
| 12 | +0.3 %/mois, IC [−1.3 ; +2.1] | `selection_summary.csv` : 0.29 % [−1.26 ; +2.06] | ✓ (buy & hold fait aussi +0.27 % sur ces folds, non dit) |
| 12 | 0 > −0.079 | `selection_selection.csv` : −0.0792 | ✓ |
| 13 | H1, IC [+0.16 ; +1.03] | `secondary_hypotheses.csv` | ✓ |
| 13 | Drawdown 14.4 % contre baseline 24.5 % | `secondary_summary.csv` : 0.1437 / 0.2452. Ce sont des **moyennes des seeds** | ⚠ unité différente de la ligne Rendement |
| 13 | −9.7 %/mois « agent soumis » ; buy & hold +5.3 % | `secondary_ensemble.csv` : moyenne des 4 folds −0.0972 (**ensemble**) ; buy & hold 0.0531 | ✓ (mais l'ensemble baseline fait **+7.4 %**, non montré) |
| 13 | +0.09 ; 7.5 % ; ensemble baseline 28.1 % | `eval/robustness_ensembles.csv` : 0.0895 ; 0.0752 ; 0.2807. **Rejeu de l'ensemble, position initiale 0** | ⚠ même colonne que +1.985 % (CSV officiel, positions initiales aléatoires) ; le drawdown du buy & hold, 7.7 %, manque |
| 13 | +1.985 % ; +21.12 % ; +6.3 % contre +12.2 % | `eval/evaluation_results.csv` (moyenne 0.01985) ; `robustness_analysis.md` | ✓ |
| 14 | 18 essais | 18 configurations v1 | ✓ |

**Chiffres cités seulement dans le script** (vérifiés) :
- 7 296 h ; 30 passages ; ~600 trades ; ÷3.5 ;
- corrélation 0.93 (`selection_exposure_vs_training_trend.csv` : 0.925) ;
- +11.7 % contre −7.2 % ;
- −10.7 % contre −6.8 % sur le test (`runs_with_test.csv`) ;
- +0.945.

Tous sont exacts. **En revanche**, l'en-tête du script annonce « leur source est indiquée entre crochets pour les questions » : il n'y a **aucun** crochet dans `script.md` (`grep "\["` ne renvoie rien).

---

## 3. Rendu et fonctionnement (testé dans Chrome via Playwright, contexte hors ligne)

### Raccourcis et navigation
- **→ / ←** : parcourent les 30 états (14 slides et leurs étapes) dans l'ordre. ← depuis le début d'une slide revient à la dernière étape de la précédente : correct.
- **Espace, PageDown, PageUp** : fonctionnent aussi (compatible avec une télécommande de présentation).
- **Home / End** : fonctionnent.
- **N / Shift+N** : ouvrent et ferment le panneau. Le panneau suit les slides et les étapes (« étape 1 / 1 »), sans débordement.
- **F** : entre en plein écran, et un second F en sort.

### Hors ligne
- Une seule requête (`file://…presentation.html`), zéro échec réseau.
- Les seules URL présentes dans les SVG sont des espaces de noms et des métadonnées.
- Aucun débordement mesuré hors du cadre 1600×900, à aucun état.

### Animations
- Seul un fondu d'opacité de 0.35 s est utilisé, et aucune transition entre slides : conforme à la consigne.
- Les étapes sont justifiées :
  - slide 3 : boucle d'action, puis boucle d'apprentissage ;
  - slide 8 : révélation du test ;
  - slide 10 : construction du protocole ;
  - slide 11 : ajout de la v2 ;
  - slide 6 : un verdict à la fois.
- Seule réserve, la slide 14 : son titre « L'expérimentateur est le second agent » dévoile la chute avant l'animation qui la construit (P3).

### Défauts mineurs observés
1. **Navigation par l'URL :** il n'y a pas d'écouteur `hashchange`. Changer `#9.0` à la main sans recharger la page ne fait rien.
2. **En-tête du panneau de notes :** la mise en majuscules CSS affiche « 50 S » au lieu de « 50 s ».
3. **Polices :** le deck repose sur Helvetica Neue, police système du Mac. Avec Arial (Windows), rien ne bouge. Avec une police large (Verdana ou DejaVu, sous Linux), les titres des slides 9, 10 et 13 passent sur deux lignes et la slide 10 déborde (3 éléments). Il faut présenter depuis le Mac, ou tester la machine de la salle.
4. **Projection en recopie d'écran :** le panneau N est visible par le public. Ce n'est pas une vue présentateur.
5. **Graphique du cours (slides 2 et 8) :** le pic de 126 011 $ du 6 octobre 2025 est coupé par `ylim` à 125 k.
6. **Slide 9 :** l'étiquette « r = −0.20 (n = 105 runs) » recouvre deux points. La légende ne nomme pas les points gris clair (les 16 autres configurations), et le gris de la baseline se distingue mal du gris clair en projection.
7. **Slide 13 :** les ✓/✗ (20 px) sont petits devant les nombres (34 px).

---

## 4. Analyse slide par slide (surcharge, idée forte, cohérence avec le script)

| # | Surcharge / idée forte | Cohérence avec le script |
|---|---|---|
| 1 | Sobre. **Aucun nom d'étudiant** alors que l'équipe compte deux personnes ; ni date ni cours précis. | 10 s pour 32 mots, soit 192 mots/min : irréaliste, compter 15 s. |
| 2 | Bonne. Les chips sont secondaires. La chip « positions » ressemble à une contrainte imposée, alors qu'elle est libre (le script le dit). | OK. |
| 3 | Bon schéma ; « option : Double DQN » flotte seul à gauche. | 134 mots pour 50 s, soit 161 mots/min : la slide la plus chargée à l'oral. |
| 4 | Deux temps (diagnostic, puis remède), acceptable. \|r\| ≈ 0.005 est en fait l'écart-type. | OK. |
| 5 | Excellente, une idée. | OK. |
| 6 | **Libellé faux** (« rejoué ») et précision illusoire (+11 355 %, moyenne de 5 seeds dispersées de ×20 à ×223). Trois métriques différentes dans trois cartes (trades, validation, rendement d'entraînement). La carte « succès » mesure la rotation, pas la mémorisation annoncée par le titre. Elle anticipe aussi la slide 7. « +1 918 % » en gros sous « demi-succès » se lit comme une performance. | Point 1 : « Rejoué… plus de 11 000 % », même erreur. |
| 7 | Une idée. Le titre « effet dose-réponse » est contredit par le point 0.02 % (+0.4 %, sous les +4.3 % du point 0). Les trades, eux, décroissent de façon monotone. Le point 0.10 % compte 10 seeds, les autres 5. | Point 2 : « de 0.02 % à 0.10 %, la validation monte » est exact, mais le passage de 0 à 0.02 % n'est pas commenté. |
| 8 | Bonne animation. Titre descriptif, pas une assertion (le plan `03_decoupage.md` prévoyait « Test : −9.85 % quand le marché fait +21.12 % »). « Évalué une (seule) fois » revient sur les slides 8, 10 et 13. Le 80 % porte sur les 10 seeds, pas sur l'agent évalué. | OK. |
| 9 | Une idée. L'axe x change de métrique (checkpoint retenu) par rapport aux slides 4-7 (10 derniers épisodes) : les points orange s'étalent de +23 à +47 % alors que le public vient de lire +11.7 %. | Point 2 : « Mieux un run faisait en validation, moins bien il faisait en test » est trop fort pour r = −0.20 (r² = 4 % ; p ≈ 0.04 si les runs étaient indépendants, ce qu'ils ne sont pas). |
| 10 | Bonne construction. La formule du score en pied de page (21 px, R̄, σ, DD) est la seule formule du deck : à garder ou à réduire en mots-clés. | OK, mais 106 mots. |
| 11 | Une idée. Le titre « le biais directionnel disparaît » est fort, puisque chaque modèle garde un biais (\|exposition nette\| moyenne par modèle = 0.40, `selection_symmetry.csv`) : c'est le biais **systématique** qui disparaît. La liste des 3 mécanismes n'a pas de titre. | Point 1 : « la baseline et la finale v1 apprennent un biais long sur des fenêtres surtout haussières ». Or LOG E20 a rectifié ce point : pour la baseline, le biais n'est pas expliqué par le régime (r = 0.27, puis 0.47) mais probablement par l'asymétrie des positions (3 longues pour 1 courte). La phrase réintroduit l'affirmation corrigée. |
| 12 | Deux idées, cause puis conséquence (pas de timing, donc pas de rendement) : acceptable. « 0 > −0.079 » est cryptique de loin. Buy & hold fait aussi +0.3 % sur ces folds. | OK. |
| 13 | La slide la plus dense (~60 mots, 6 cellules). Elle mélange moyennes des seeds (14.4 / 24.5 %) et ensembles (−9.7 %, 7.5 %, 28.1 %, +0.09), rejeu en position 0 (7.5 %, +0.09) et CSV officiel (+1.985 %). Le jargon « H1 » n'est jamais défini à l'écran. Le « ✓ 7.5 % » omet le buy & hold à 7.7 %. Dans la ligne Rendement, l'ensemble baseline des folds vierges (+7.4 %) n'est pas montré. | OK, mais dépend des correctifs. |
| 14 | Visuel épuré ; les sous-textes gris de 19 px sont petits. La phrase finale est forte. Le titre dévoile la chute avant l'animation. | Point 2 : « la corrélation avec le test est devenue négative » : rien ne « devient », elle est négative. |

---

## 5. Force de la conclusion

**Ce qui est réussi.** L'idée « l'expérimentateur est le second agent ; regarder la validation, c'est déjà s'entraîner dessus » est nouvelle, découle du récit sans le récapituler et donne du sens au projet. C'est conforme à la consigne.

**Comment la renforcer, sans ajouter de texte à l'écran :**
1. **S'appuyer sur la preuve la plus parlante, tirée de la v2 elle-même.** L'ensemble soumis fait +1.3 %/mois sur les folds qui ont servi à choisir, mais −9.7 %/mois sur les folds jamais regardés (`selection_ensemble.csv`, `secondary_ensemble.csv`). Même avec dix régimes, la seconde boucle surapprend. Le script ne l'utilise pas.
2. **Assumer la limite.** Le test v1, une fois regardé, est devenu une donnée d'entraînement pour l'expérimentateur. C'est la raison pour laquelle le test v2 n'est pas vierge (dit en slide 10). Le rappeler ici rendrait la conclusion à la fois plus honnête et plus forte.
3. **Boucler avec la question du titre.** Par exemple : « L'agent apprenait le régime de son année ; nous, celui de notre fenêtre de validation. » La question de la slide 1 n'a sinon pas de réponse explicite.

---

## 6. Durée

**Somme des durées annoncées :** 550 s, soit 9 min 10 s, conforme.

**Volume du script :** 1 116 mots de points à dire. Lus mot à mot à 140 mots/min, cela fait 8 min. Mais le script est télégraphique : à l'oral, liaisons, transitions et nombres lus en entier allongent le texte de 20 à 30 %. Par exemple, « +11 355 % » se dit « plus onze mille trois cent cinquante-cinq pour cent ».

**Estimation réaliste :** 1 350 à 1 450 mots, soit **9 min 40 à 11 min** à 130-150 mots/min. Il faut y ajouter environ 25 appuis de touche, les pauses de lecture des figures et un changement d'orateur pour un binôme. Le dépassement de 10 minutes est probable sans coupes.

**Slides en dépassement de rythme :**
- slide 1 : 192 mots/min ;
- slide 3 : 161 mots/min.

---

## 7. Questions à anticiper (les réponses sont dans le dépôt)

1. **« La baisse du drawdown n'est-elle pas mécanique ? »** Oui, entièrement. Le drawdown rapporté à l'exposition brute est identique entre la v2 et la baseline :

   | Jeu de données | v2 (w6) | baseline |
   |---|---|---|
   | Folds de sélection | 0.0949 / 0.643 = 0.148 | 0.167 / 1.176 = 0.142 |
   | Folds vierges | 0.144 / 0.684 = 0.21 | 0.245 / 1.29 = 0.19 |
   | Test, ensembles | 0.075 / 0.457 = 0.16 | 0.281 / 1.497 = 0.19 |

   Les positions sont bornées à ±1 (contre 2 pour la baseline) et le coût d'exposition pousse vers le cash. H1 (|exposition| plus faible) est elle aussi en partie mécanique, puisque la baseline peut monter à +2.
2. **« Pourquoi multiplier la récompense par 100 si Adam est invariant à l'échelle du gradient ? »** C'est l'échelle des cibles face à la sortie initiale du réseau qui compte, pas celle du gradient.
3. **« Une corrélation de −0.20 est-elle significative ? »** Les runs ne sont pas indépendants. Avec la métrique de sélection (10 derniers épisodes), r = −0.33.
4. **« Le test de symétrie porte sur l'exposition mensuelle : prouve-t-il l'absence de timing horaire ? »** Complément disponible : la moyenne de (R_réel + R_miroir)/2, qui est le rendement neutre en direction, vaut +0.20 %/mois pour w6 (erreur standard naïve 0.57). Ce n'est pas différent de zéro.
5. **« Pourquoi l'ensemble fait-il bien pire que ses seeds sur les folds vierges (−9.7 % contre −0.7 %) ? »** Mauvais timing à l'intérieur du mois 2021-07 (LOG E23).
6. **Autres questions probables :**
   - le placebo w7 ;
   - le fait que e* n'est pas identifiable ;
   - les fenêtres d'entraînement des folds qui se chevauchent (IC optimistes) ;
   - la série miroir peut-être reconnaissable (mèches, volume) ;
   - la sensibilité à la position initiale (de −1.90 % à +4.39 % dans le CSV).

---

## 8. Cohérence documentaire

- **Le dossier n'est pas versionné et la doc n'est pas à jour.** `presentation/` est non suivi (`git status` : `?? presentation/`). Le README présente encore `PRESENTATION.md` (Marp) comme les diapositives, et `LOG.md` n'a pas d'entrée pour ce nouveau deck. `CLAUDE.local.md` exige une entrée numérotée et la cohérence README / LOG / diapositives.
- **−44 % ou −45 % pour l'année d'entraînement.** Le deck dit −44 %, qui est correct (−43.99 %). LOG E11 et E15 ainsi que `PRESENTATION.md` disent −45 %.
- **p2_ddqn.** Le deck dit −1.8 %, qui est correct (−1.849 %). LOG E07 dit −1.9 %.
- **Plan et script divergent.** `03_decoupage.md` prévoyait de traiter à l'oral seulement le placebo w7, la dispersion de l'ensemble et la position initiale « collante ». Le script n'en reprend aucun : c'est sans gravité, mais le plan et le script ne concordent pas.

---

## 9. Correctifs à implémenter, classés par priorité

### P1 — bloquant

**P1-1 · `script.md`, ensemble — Durée**
- **Problème.** 1 116 mots télégraphiques donnent environ 1 350-1 450 mots dits, soit 9 min 40 à 11 min plus les animations. Rythmes impossibles sur la slide 1 (192 mots/min) et la slide 3 (161 mots/min).
- **Correctif.** Faire une répétition chronométrée à voix haute avec le deck. Viser au plus 9 min 15 et retirer environ 150 mots :
  - slide 3 : passer le point 5 (le piège de l'observation-vue) aux questions et réduire le point 2 à « REINFORCE trop variant, A2C/PPO on-policy » ;
  - slide 4 : fusionner les points 2 et 3 ;
  - slide 5 : supprimer la fin du point 3 ;
  - slide 10 : raccourcir les points 1 et 6 ;
  - slide 12 : fusionner les points 1 et 2.

  Porter la slide 1 à 15 s. Indiquer dans le script qui parle sur chaque slide et à quel moment se fait le passage de relais.

**P1-2 · Slide 6 (`deck.html` l. 181 et 198) et script, point 1 de la slide 6 — Libellé faux**
- **Problème.** « +11 355 % rejoué sur son année d'entraînement » est la moyenne de `train_portfolio_return` à l'épisode 30 de **norm_rscale** (5 seeds, de +1 952 % à +22 221 %) : un épisode d'**entraînement** avec ε = 0.01 et poids en cours de mise à jour, pas un rejeu. Le rejeu glouton de la finale v1 donne +1 374 % (`eval/v1/robustness_metrics.csv`, LOG E17). Le « +1 918 % » de p3_small_l2 est la même métrique d'entraînement.
- **Correctif.** Remplacer les libellés :
  - « +11 355 % » → « pendant l'entraînement, épisode 30 (z-score + ×100, 5 seeds) » ;
  - « +1 918 % » → « mémorisation : +11 355 % → +1 918 % · validation −1.1 % ».

  Dans le script, remplacer « Rejoué sur son année d'entraînement » par « En fin d'entraînement, sur sa propre année ». Option plus prudente : afficher « ×115 » et préciser la dispersion à l'oral.

### P2 — important

**P2-1 · Slide 13 — Unités mélangées et comparaisons incomplètes**
- **Problème.**
  - Ligne Drawdown en moyenne des seeds (14.4 % contre 24.5 %, `secondary_summary.csv`), ligne Rendement en ensemble (−9.7 %, `secondary_ensemble.csv`).
  - Colonne test : rejeu en position 0 (+0.09, 7.5 %) à côté du CSV officiel (+1.985 %). E27, point 3, avait déjà demandé cette distinction pour `PRESENTATION.md`.
  - Le « ✓ 7.5 % » omet le buy & hold à 7.7 %.
  - L'ensemble baseline des folds vierges (+7.4 %) n'est pas montré.
- **Correctif.** Tout exprimer en ensembles, l'objet soumis :
  - drawdown des folds vierges : « 14.9 % · ensemble baseline 24.2 % » (moyenne des `max_dd` de `secondary_ensemble.csv`) ;
  - rendement des folds vierges : « −9.7 %/mois · ensemble baseline +7.4 %, buy & hold +5.3 % » ;
  - drawdown du test : « 7.5 % · ensemble baseline 28.1 %, buy & hold 7.7 % » ;
  - pied de page : « rejeu position initiale 0 ; CSV officiel +1.985 % ».

  Remplacer « H1 confirmée » par « exposition réduite · IC [+0.16 ; +1.03] ». Alléger les sous-lignes.

**P2-2 · Slides 11 et 13, script des slides 11 et 13 — Risque réduit par construction**
- **Problème.** La baisse du drawdown s'explique entièrement par l'exposition brute (drawdown / exposition brute ≈ 0.15 pour la v2 comme pour la baseline en sélection, voir § 7). Sans le dire, le « ✓ » laisse croire à un apprentissage.
- **Correctif.** Ajouter une phrase à l'oral, slide 13 : « Le risque baisse parce que l'exposition baisse, positions bornées à ±1 et coût d'exposition ; c'est voulu, pas une compétence. » Éventuellement « (exposition ÷2) » en sous-ligne du drawdown.

**P2-3 · Slide 8 (`deck.html` l. 222) — Chiffre attribué au mauvais agent**
- **Problème.** « 80 % du temps à découvert » est la moyenne des 10 seeds, placée à côté de « finale v1, évaluation officielle ». L'agent soumis (seed 7) est à 82.5 % (`eval/v1/robustness_metrics.csv`), soit « 83 % » dans `eval/v1/robustness_analysis.md` l. 119.
- **Correctif.** Afficher « 83 % » (« de l'agent soumis »), ou garder 80 % avec le libellé « du temps à découvert (10 seeds) ».

**P2-4 · Slide 7 (titre) et script de la slide 7, point 2 — Titre contredit par un point**
- **Problème.** « Un effet dose-réponse » : le point 0.02 % (+0.4 %) est sous le point 0 (+4.3 %). Seuls les trades décroissent de façon monotone (636 → 22). Le point 0.10 % compte 10 seeds, les autres 5.
- **Correctif.** Retitrer, par exemple : « Pénaliser la rotation : les trades fondent, la validation plafonne à 0.10 % ». À l'oral, dire « 0.02 % reste dans le bruit » et « 0.10 % : 10 seeds ».

**P2-5 · Slide 9 et script de la slide 9, point 2 — Changement de métrique et formulation trop forte**
- **Problème.** L'axe x « checkpoint retenu » change de métrique par rapport aux slides 4-7 (les orange vont de +23 à +47 % contre +11.7 % affiché avant). « Mieux un run faisait en validation, moins bien il faisait en test » surinterprète r = −0.20 (r² = 4 %, runs dépendants).
- **Correctif.** Annoncer à l'oral : « ici le meilleur checkpoint de chaque run ; avec la métrique de sélection, r = −0.33 ». Reformuler : « La validation ne prédisait pas le test ; la tendance est même légèrement négative. » Ajouter « autres runs » en légende des points gris clair.

**P2-6 · Script de la slide 11, point 1 — Affirmation déjà rectifiée dans le LOG**
- **Problème.** « la baseline et la finale v1 apprennent un biais long sur des fenêtres surtout haussières » réintroduit l'affirmation corrigée en LOG E20 : pour la baseline, le biais est peu lié au régime (r = 0.47, `selection_exposure_vs_training_trend.csv`). Il est probablement dû à l'asymétrie des positions (3 longues, 1 courte).
- **Correctif.** « La finale v1 suit la tendance de son entraînement (0.93) ; la baseline est longue presque partout, plutôt à cause de positions asymétriques, 3 longues pour 1 courte. D'où les positions symétriques. »

**P2-7 · `script.md`, en-tête (l. 4-5) — Promesse non tenue**
- **Problème.** « leur source est indiquée entre crochets pour les questions » : aucun crochet dans le fichier.
- **Correctif.** Ajouter les sources entre crochets, par exemple `[results/summary.csv]`, `[secondary_ensemble.csv]`, `[eval/robustness_ensembles.csv]`. Sinon, supprimer la phrase.

**P2-8 · Slide 1 — Noms manquants**
- **Problème.** Aucun nom d'étudiant pour un binôme, ni date ni cours.
- **Correctif.** Ajouter une ligne « Prénom Nom · Prénom Nom — Master …, cours de Deep RL, décembre 2026 ».

**P2-9 · Slide 14 et script de la slide 14 — Conclusion à renforcer**
- **Problème.** La meilleure preuve n'est pas utilisée : l'ensemble fait +1.3 %/mois sur les folds de sélection contre −9.7 % sur les folds vierges. Le titre de la slide 1 n'a pas de réponse. Le script dit « est devenue négative ».
- **Correctif.**
  - Ajouter au script : « même en v2, sur les mois qui ont servi à choisir, l'ensemble faisait +1.3 % ; sur des mois jamais regardés, −9.7 % ; et le test v1, une fois vu, est devenu une donnée d'entraînement pour nous ».
  - Envisager de compléter la phrase finale : « L'agent apprenait le régime de son année ; nous, celui de notre validation. »
  - Remplacer « est devenue négative » par « est négative ».

**P2-10 · Dépôt — Versionnement et cohérence documentaire**
- **Problème.** `presentation/` n'est pas suivi ; le README renvoie à `PRESENTATION.md` ; aucune entrée LOG.
- **Correctif.**
  - Committer `presentation/` (deck, figures, scripts, `presentation.html`).
  - Mettre à jour le lien du README (et choisir entre le Marp et le HTML).
  - Ajouter une entrée E28 au LOG (décision, alternatives, commandes `make_figures.py` / `build_deck.py`).
  - Corriger −45 % → −44 % dans LOG E11/E15 et `PRESENTATION.md`, et −1.9 % → −1.8 % dans LOG E07, sans réécrire l'histoire : par une note de rectification.

### P3 — mineur

1. **Slide 4.** « \|r\| ≈ 0.005 » → « σ(r) ≈ 0.005 », ou « \|r\| ≈ 0.003 » (moyenne mesurée 0.0031, écart-type 0.0047).
2. **Slide 11, titre.** « le biais directionnel disparaît » → « le biais **systématique** disparaît » (chaque modèle garde une exposition, \|exposition\| moyenne 0.40). Ajouter un petit intitulé « mécanismes » au-dessus de la liste. Dans le script, préciser « au criblage, 3 seeds » pour l'ablation miroir / positions.
3. **Slide 12.**
   - « 0 > −0.079 » → « cash 0 > v2 −0.079 ».
   - Sous « +0.3 %/mois », ajouter « buy & hold +0.3 % » (`selection_summary.csv` : 0.27 %).
4. **Slide 6.** Unifier les métriques des cartes, ou préciser « validation » sous −16.9 %. La carte « pénalité de rotation » répète la slide 7 : on pourrait y montrer « mémorisation ×114 → ×68 » (p3_turnover, LOG E11) pour rester sur le titre.
5. **Slide 8, titre.** Formuler une assertion, par exemple « Test : la v1 parie contre un marché qui monte de 21 % ». Cela évite aussi la troisième répétition de « évalué une fois ».
6. **Slide 14.** Titre neutre à l'étape 0 (par exemple « Deux boucles d'apprentissage »), ou titre affiché à l'étape 1, pour ne pas dévoiler la chute avant l'animation. Grossir les sous-textes gris (19 px).
7. **Slide 10.** Remplacer la formule par des mots-clés lisibles de loin (« score écrit avant : rendement − instabilité (régimes, seeds) − drawdown − biais · ≤ 150 trades/mois »), la formule exacte allant dans le script pour les questions. Ou bien l'agrandir.
8. **`make_figures.py`.**
   - `ylim` du cours à 130 000 : le pic de 126 011 $ est coupé sur les slides 2 et 8.
   - Slide 9 : déplacer l'étiquette « r = … », qui recouvre deux points.
   - Slide 9 : renforcer le contraste baseline / autres runs.
9. **`deck.html`, JavaScript.**
   - Ajouter `window.addEventListener('hashchange', …)`.
   - Ne pas mettre la durée en majuscules dans `.meta` (« 50 S »).
10. **Polices.** Présenter depuis le Mac (Helvetica Neue). Sur une autre machine, les titres des slides 9, 10 et 13 peuvent passer sur deux lignes et la slide 10 déborder (testé avec Verdana / DejaVu). Option : réduire le `font-size` des `h1` longs, ou prévoir un repli plus étroit.
11. **Projection.** En recopie d'écran, le panneau N est vu par le public. Garder le script sur un autre support ou utiliser un écran étendu.
12. **Slide 13.** Agrandir les ✓/✗ (20 px) pour la lecture à distance.
13. **Slide 3.** Placer « option : Double DQN » près de la boîte de la cible, ou le supprimer (il est dit à l'oral).
14. **Facultatif.** Une ou deux diapositives de réserve après la 14, non numérotées, pour les questions du § 7. Par exemple le tableau des expositions et drawdowns rapportés à l'exposition brute, et le rendement neutre en direction du test de symétrie.
