# Suite donnée à la relecture n°4

Chaque correctif de `04_relecture.md` § 9, avec ce qui a été fait. ✅ = appliqué ; ↔ = appliqué
autrement ; ✗ = écarté (justification).

## P1

| # | Correctif | Suite |
|---|---|---|
| P1-1 | Durée : couper ~150 mots, slide 1 à 15 s, attribuer les orateurs | ✅ Script réécrit de 1 116 à **1 024 mots** (hors sources entre crochets) ; piège de la vue renvoyé aux questions ; points fusionnés sur les slides 3, 4, 5, 10, 12 ; resserrement des slides 2, 6, 7, 9, 11, 13, 14 (les correctifs P2 avaient d'abord porté le total à 1 201 mots). Slide 1 à 15 s. Somme des durées : 545 s. ✗ **Attribution des orateurs écartée** : la demande parle à la première personne et ne dit rien d'un binôme ; je n'invente pas de répartition. Si vous présentez à deux, le relais naturel est entre la slide 9 (fin de la v1) et la slide 10 (v2). |
| P1-2 | Slide 6 : « rejoué » est faux | ✅ Libellé : « sur son année, en fin d'entraînement (épisode 30, moyenne de 5 seeds) ». Carte 3 : le grand chiffre devient la validation (−1.1 %), avec « mémorisation réduite +11 355 % → +1 918 % » en sous-ligne, pour qu'un rendement d'entraînement ne se lise plus comme une performance. Script : « En fin d'entraînement, sur sa propre année… très dispersé selon les seeds », la plage +1 952 % … +22 221 % en source. ✗ « ×115 » non retenu : même métrique, et le pourcentage est celui du fichier. |

## P2

| # | Correctif | Suite |
|---|---|---|
| P2-1 | Slide 13 : unités mélangées | ✅ Tout en ensembles de 10 seeds (l'objet soumis) : drawdown des folds vierges **14.9 %** contre ensemble baseline **24.2 %** (moyennes des `max_dd` de `secondary_ensemble.csv`) ; rendement **−9.7 %/mois** contre ensemble baseline **+7.4 %** et buy & hold +5.3 % ; drawdown du test 7.5 % contre 28.1 % et **buy & hold 7.7 %** ; biais du test +0.09 contre ensemble baseline +0.49. « H1 confirmée » devient « exposition réduite · hypothèse pré-enregistrée ». Pied de page : « Ensembles de 10 seeds, position initiale 0 ; +1.985 % = évaluation officielle (CSV) ». ✓/✗ passés à 32 px. |
| P2-2 | Risque réduit par construction | ✅ Point 3 de la slide 13 : « le risque baisse parce que l'exposition baisse. C'est voulu, pas une compétence. » Le calcul drawdown / exposition brute est dans « Questions probables ». |
| P2-3 | 80 % attribué au mauvais agent | ✅ « 83 % du temps à découvert (agent soumis) » (`eval/v1/robustness_analysis.md` l. 119 ; 82.5 % dans `robustness_metrics.csv`). |
| P2-4 | Titre « dose-réponse » contredit | ✅ Titre : « Pénaliser la rotation : moins de trades, pic à 0.10 % ». La figure indique le nombre de seeds sous chaque colonne (10 pour 0.10 %, 5 ailleurs). Script : « la validation reste dans le bruit à 0.02 % ». |
| P2-5 | Slide 9 : métrique et formulation | ✅ Script : « au checkpoint retenu » ; « la validation ne prédisait pas le test : −0.20, et −0.33 avec la moyenne des 10 derniers épisodes ». La phrase « mieux en validation, moins bien en test » est supprimée. Légende « autres runs (16 configurations) » au-dessus du graphique, gris éclairci, étiquette r en bas à gauche, sans recouvrement. |
| P2-6 | Slide 11 : affirmation rectifiée en E20 | ✅ « la finale v1 suit la tendance (0.93) ; la baseline est longue presque partout : positions asymétriques, trois longues pour une courte ». Ablation miroir / positions attribuée au criblage à 3 seeds (source E19). |
| P2-7 | Sources promises absentes | ✅ Sources entre crochets ajoutées, affichées en petit gris dans le panneau N, exclues du décompte de mots. |
| P2-8 | Noms sur la slide 1 | ✗ **Écarté** : les noms, le nom du master et la date ne figurent nulle part dans le dépôt ; je ne les invente pas. **À ajouter vous-même** dans `presentation/deck.html` (slide 1, sous le sous-titre), puis `uv run python presentation/build_deck.py`. |
| P2-9 | Conclusion | ✅ Titre neutre « Deux boucles d'apprentissage » à l'étape 0, pour que la chute vienne de l'animation. Sous-textes : « ajuste ses poids → apprend le régime de son année » / « ajustons nos configurations → apprenons le régime de la validation », ce qui répond à la question du titre de la slide 1. Texte agrandi à 23 px. Script : preuve v2 (+1.3 %/mois sur les folds de sélection contre −9.7 % sur les folds vierges) et « le test v1, une fois vu, nous a entraînés ». « Devenue négative » est supprimé. |
| P2-10 | Versionnement et documentation | ✅ LOG **E28** (décision, alternatives, commandes, relecture, rectifications −45 % → −43.99 % et −1.9 % → −1.849 %, sans réécrire E07/E11/E15). README : lien vers le deck et arborescence. `PRESENTATION.md` marqué comme ancien brouillon. `presentation/` commité. |

## P3

| # | Correctif | Suite |
|---|---|---|
| 1 | \|r\| → σ(r) | ✅ « σ(r) ≈ 0.005 ». |
| 2 | « biais systématique », intitulé des mécanismes | ✅ Les deux. |
| 3 | Slide 12 : « cash 0 > v2 −0.079 », buy & hold | ✅ Les deux (buy & hold +0.27 %/mois, `selection_summary.csv`). |
| 4 | Slide 6 : unifier les métriques | ↔ « en validation » précisé sous −16.9 % et −1.1 %. ✗ Carte « rotation » conservée : la rotation est l'autre symptôme de la mémorisation (636 trades), et elle introduit la slide 7 ; la remplacer par un ratio de mémorisation ajouterait une quatrième métrique. |
| 5 | Slide 8 : titre | ↔ « Le verdict du test », neutre. ✗ Une assertion comme « la v1 parie contre un marché qui monte » gâcherait la révélation animée. |
| 6 | Slide 14 : titre qui dévoile la chute | ✅ Voir P2-9. |
| 7 | Slide 10 : formule → mots-clés | ✅ « score écrit avant les résultats : rendement − instabilité (régimes, seeds) − drawdown − biais · ≤ 150 trades / mois » ; la formule exacte est dans la source du script. |
| 8 | Figures : `ylim` du cours, étiquette r, contraste | ✅ `ylim` à 130 k$ (pic de 126 011 $ visible), étiquette r déplacée, autres runs en gris plus clair. |
| 9 | JS : `hashchange`, majuscules de `.meta` | ✅ Les deux (testé : `#9.0` saisi à la main affiche la slide 9). |
| 10 | Polices | ✗ Pas de changement de police : Helvetica Neue est présente sur le Mac de présentation, et une police embarquée alourdirait le fichier. **Présenter depuis le Mac.** Sinon, tester la machine de la salle avant (titres des slides 9, 10 et 13). |
| 11 | Projection en recopie | ✗ Pas de vue présentateur : ce n'est pas demandé, et le panneau N répond à la consigne. **Conseil** : écran étendu, ou script sur un autre support. |
| 12 | ✓/✗ plus grands | ✅ 32 px. |
| 13 | « option Double DQN » isolé | ✅ Placé sous la boîte du réseau cible. |
| 14 | Diapositives de réserve | ↔ Une section « Questions probables » à la fin de `script.md` (hors diaporama), avec les réponses et leurs sources. Le parseur de `build_deck.py` s'arrête au premier titre `# ` après les diapositives et refuse un titre `##` mal formé. Pas de diapositive supplémentaire, ce qui garde le deck à 14. |

## Vérifications après correctifs

- `uv run python presentation/make_figures.py` puis `uv run python presentation/build_deck.py` ; `ruff format` et `ruff check` sans erreur.
- Test Chrome (Playwright, contexte hors ligne) :
  - 24 états parcourus avec → puis ←, dans l'ordre ;
  - N ouvre et ferme le panneau, qui suit les étapes et les diapositives ;
  - F entre et sort du plein écran ;
  - `hashchange` fonctionne ;
  - aucun débordement hors du cadre 1600×900 ;
  - aucune requête réseau, aucune erreur console ;
  - captures de chaque état relues.
- Durée : 1 024 mots dits. Avec un allongement de 10 à 20 % à l'oral et un débit de 130 à 145 mots/min, l'estimation va de 7 min 45 à 9 min 25, plus environ 20 s de pauses sur les animations. Estimation centrale : environ 9 min. À confirmer par une répétition chronométrée.
