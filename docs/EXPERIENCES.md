# Expériences reproductibles — protocoles, fenêtre d'expérience, ligne de commande

Une expérience est un **protocole** : un fichier texte (`.exp`) écrit en français qui dit d'où l'on part, ce que l'on pose, ce que
l'on fait à quel moment et ce que l'on mesure. Par exemple, « de la température ici, puis j'accélère là, puis je simule 5 s,
j'arrête et je sauvegarde des statistiques » s'écrit :

```
départ scénario "Rupture de barrage" grille 120 x 80 maille 5 mm
mesurer toutes les 10 ms : stats, T en (0.1, 0.05), max vitesse dans partout
chauffer disque (0.1, 0.05) rayon 2 cm à 350 K pendant 1 s
simuler 1 s
accélérer rect (0.3, 0) (0.4, 0.1) de (8, 0) m/s² pendant 0.5 s
simuler 5 s
sauver état "fin"
```

Le même protocole s'exécute dans la **fenêtre d'expérience** (écran de démarrage → « Fenêtre d'expérience »), pour le regarder et
le mettre au point, ou en **ligne de commande**, sans affichage, pour enchaîner des séries. Les résultats vont dans
`résultats/<nom du protocole>/`, à côté du protocole :

- `mesures.csv` : une ligne par relevé ; séparateur `;`, point décimal, nombres en notation scientifique ;
- `journal.txt` : chaque action, avec son temps simulé, et les avertissements ;
- les états complets demandés (`.mps`), relisibles par les fenêtres et par `départ état` ;
- les images (`.png`, séries dans `images-<affichage>/`) et les vidéos (`.gif`) demandées ;
- `protocole.exp` : la copie exacte du protocole exécuté ;
- `réglages.exp` : les réglages du solveur au premier `simuler`, en lignes `réglage` qui se relisent.

Exemples : `experiences/barrage.exp`, `experiences/chauffage.exp` (balayage de trois températures), `experiences/champs.exp`
(conditions initiales par formules). Par thème :
- fluides : `goutte_bassin.exp`, `bulle_montante.exp`, `rayleigh_taylor.exp`, `kelvin_helmholtz.exp`, `marche_descendante.exp`,
  `jet_parabolique.exp`, `vidange_torricelli.exp`, `vases_communicants.exp` ;
- chaleur : `casserole.exp`, `deux_panaches.exp`, `conduction_barre.exp`, `rayleigh_benard.exp`, `tube_rijke.exp` ;
- grains : `lit_fluidise.exp`, `lit_eau.exp`, `filtre_a_sable.exp`, `sablier.exp` ;
- corps : `flotteurs_densites.exp`, `houle_flotteur.exp`, `pendules_eau_air.exp`, `plan_incline.exp`, `balance.exp`,
  `chute_huile.exp`, `suspension.exp`, `trebuchet.exp`.
Leurs en-têtes donnent la théorie attendue et les résultats relevés. Des montages réutilisables — un cylindre de moteur, deux moteurs, un réservoir, une soupape, un
compresseur réglé, une chauffe par paliers — sont des **composants** (`experiences/composants/`), qu'une expérience inclut avec ses
valeurs : voir « Composants » (§ 3).

## 1. Ce qui est garanti

- **Les actions tombent pile à leur heure.** Le pas qui précède une échéance est raccourci (`dt_max`). Quand l'échéance tombe entre
  un et deux pas, ce pas est partagé en deux, pour éviter un pas minuscule. Une échéance est atteinte à un millionième de pas près.
- **Mesurer ne change pas le résultat.** Un relevé est fait au premier pas qui atteint son heure, et le temps réel de ce pas est
  noté ; les mesures ne raccourcissent jamais un pas. Un test vérifie que la même expérience, avec et sans mesures, donne un état
  final identique au bit près.
- **Sur le CPU (f64), rejouer redonne les mêmes nombres au bit près**, quel que soit le nombre de fils (testé avec 1 et 3 fils).
  Le GPU (f32) suit le même protocole avec les mêmes échéances, plus vite, mais sans cette garantie : ses résultats restent
  proches de ceux du CPU.
- **Le protocole se lit en mètres.** L'origine est en bas à gauche et y vers le haut : le même protocole tourne à n'importe
  quelle résolution.

## 2. Écriture

- Une commande par ligne ; `#` commence un commentaire.
- Les mots-clés s'écrivent avec ou sans accents ni majuscules (`départ` = `depart`).
- Les noms (fluides, mélanges, matériaux, fichiers, scénarios) vont entre guillemets. Un début de nom suffit s'il est unique :
  `"barrage"` pour « Rupture de barrage », `"méthane"` pour « méthane–air ».
- Les nombres s'écrivent avec un **point** décimal (`2.5`) ; la virgule sépare les coordonnées : `(0.2, 0.1)`.
- Les unités sont facultatives ; sans unité, c'est le SI :
  - longueurs : m, cm, mm ;
  - durées : s, ms, min, h ;
  - températures : K, °C ;
  - vitesses : m/s, cm/s, km/h ;
  - accélérations : m/s² (ou m/s2) ;
  - pressions : Pa, kPa, bar, atm ;
  - puissances : W/m³.
- Température et pression d'un fluide (`remplir`, `émetteur`) : `à T` et `à p`, dans n'importe quel ordre, l'unité les distinguant
  (`à 20 °C à 2 bar`) ; un nombre sans unité après `à` est une température. `sous p` et `pression p` (en Pa sans unité) aussi. La
  pression est absolue (1 atm : 101325 Pa).
- Dans une paire, chaque composante peut avoir son unité, ou une seule unité suit la parenthèse : `(5, 0) m/s²`.
- Une erreur donne sa ligne : « ligne 4 : unité « m » : il faut ici une température (K, °C) ». Les noms inconnus sont signalés
  avec la liste des noms disponibles.

## 3. Commandes

### Départ (avant toute action)

| Commande | Effet |
|---|---|
| `départ scénario "nom" [grille NX x NY] [maille DX] [gravité G]` | un scénario préréglé ; par défaut grille 80 x 60, maille 1 cm, gravité 9.81 m/s² |
| `départ état "fichier.mps"` | un état complet enregistré : fenêtre multiphasique (« Sauver l'état complet »), ou `sauver état` d'une expérience |
| `matériaux "fichier.json"` | une bibliothèque de matériaux exportée par l'éditeur (sinon les matériaux par défaut) ; celles des scénarios et des essais sont dans `experiences/matériaux` (`matériaux "matériaux/poudre_noire.json"`) ; `combustion_radicaux` : la combustion avec les radicaux OH, H et O (flammes plus justes de 15 à 40 K, explosions fermées de près de 200 K) ; `gaz_dissous` : le CO2, qui se dissout dans l'eau (loi de Henry, exemple `experiences/bulle_co2.exp`), `huile_et_eau` : la tension entre l'huile et l'eau (exemple `experiences/huile_sur_eau.exp`), ces deux-là sur le CPU seulement, réécrites par `cargo test --release export_material_presets -- --ignored` |
| `calcul gpu` ou `calcul cpu` | le calcul demandé (la fenêtre et `--gpu` / `--cpu` peuvent l'imposer) |

Les fichiers sont lus par rapport au dossier du protocole.

### Réglages du solveur

`réglage <nom> = <valeur>` change un réglage du solveur : au départ (avant le premier `simuler`, comme une condition initiale), ou
en cours de route, en action datée ou dans une règle (`à 0.5 s : réglage cfl = 0.2`, `quand … : réglage chimie = non`), aussi en
valeur calculée (`réglage cfl = {c}`). Ce sont les réglages de la fenêtre multiphasique (« Numérique », « Tous les réglages » : les
mêmes noms, et un bouton qui copie en lignes `réglage` ceux qui diffèrent des valeurs par défaut).

- **Nom** : sans casse ni accents obligatoires, les mots séparés par des espaces ou par `_` (`réglage tension de surface = non` =
  `réglage tension_de_surface = non`) ; un nom inconnu est refusé à la lecture, avec les noms proches.
- **Valeur** : `oui` ou `non` (aussi `vrai`, `faux`, `actif`, `inactif`) pour une loi ou une option ; un nombre sinon, avec son
  unité s'il en a une (`réglage pas max = 2 ms`, `réglage limite vitesse = 3600 km/h` ; un écart de température en K seulement).
  Une valeur hors bornes, ou décimale pour un entier, est refusée à la lecture (une valeur calculée, quand l'action est faite).
- **CPU seulement** : sans effet sur le GPU (le GPU fait autrement, ou la scène qui s'en sert, avec des corps libres, se calcule
  sur le CPU) ; le journal le note.
- **Copie** : au premier `simuler`, `réglages.exp` (dans le dossier des résultats) donne tous les réglages de cet instant en lignes
  `réglage`, avec la valeur par défaut de ceux qui en diffèrent ; il se relit dans un protocole (copié ou inclus) et refait le
  calcul avec les mêmes réglages. Le journal liste ceux qui diffèrent des valeurs par défaut.
- Un état enregistré (`.mps`) garde tous ces réglages ; `départ état` les rétablit, les lignes `réglage` qui suivent les changent.

Tableau réécrit par `cargo test --release print_settings_table -- --ignored --nocapture` (défauts du solveur ; une scène peut en
poser d'autres) :

| Réglage | Défaut | Valeurs | Effet |
|---|---|---|---|
| **Pas de temps** | | | |
| `cfl` (aussi `courant`) | 0.4 | 0.01 à 1 | dt ≤ cfl · dx / u_max (vitesse du fluide et de la surface des corps qui bougent). |
| `cfl_flamme` | 0.1 | 0.01 à 1 | flamme présente : dt ≤ cfl_flamme · dx / vitesse_flamme. |
| `vitesse_flamme` | 2.5 m/s | 0.01 à 100 m/s | vitesse de la borne de pas des flammes, ≈ (σ − 1) S_L d'une flamme d'hydrocarbure ou d'hydrogène. |
| `cfl_corps` | 0.15 | 0.01 à 1 | la surface d'un corps libre ne parcourt pas plus de cfl_corps maille par pas (rotation comprise). CPU seulement. |
| `pas_par_période_ressort` (aussi `pas_ressort`) | 20 | 4 à 1000 | au moins ce nombre de pas par période propre d'un ressort (raideur explicite). CPU seulement. |
| `cfl_grains` | 0.5 | 0.05 à 1 | dt ≤ cfl_grains · dx / (dérive des grains ou vitesse de Darcy). |
| `cfl_capillaire` (aussi `sécurité_capillaire`) | 0.3 | 0.01 à 1 | facteur de la borne de Brackbill, dt ≤ f · √((ρ₁ + ρ₂) dx³ / (4π σ)). |
| `cfl_acoustique` | 0 | 0 à 10 | en option : (u_max + c_max) dt/dx ≤ cfl_acoustique, le son résolu en temps (chocs, ondes) ; 0 : sans borne, le son étant implicite. |
| `cfl_refus` | 2 | 1 à 100 | un pas dont les vitesses dépassent ce nombre de Courant est refait (dt / 4). |
| `pas_max` | 0.01 s | 1e-9 à 1 s | aussi « pas max <durée> ». |
| `limite_vitesse` | 1000 m/s | 1 à 100000 m/s | un pas qui produit une vitesse plus grande est jugé aberrant et refait en sous-pas. |
| **Garde-fous** | | | |
| `température_min` | 50 K | 1 à 300 K | un pas qui laisse une maille fluide plus froide est refait en sous-pas. |
| `température_max` | 5000 K | 1000 à 100000 K | un pas qui laisse une maille fluide plus chaude est refait en sous-pas (un choc de Mach 10 dans l'air à 293 K le porte à 6000 K). |
| **Pression et fermeture** | | | |
| `tolérance_pression` | 1e-10 | 1e-14 à 0.001 | résidu relatif du gradient conjugué de la pression (au moins 1e-6 sur le GPU, en f32). |
| `itérations_pression` | 600 | entier, 10 à 100000 | plafond d'itérations du gradient conjugué de la pression. |
| `multigrille` | oui | oui, non | préconditionneur multigrille (sinon Cholesky incomplet, ~10 fois plus d'itérations) ; le GPU est toujours en multigrille. CPU seulement. |
| `relaxation_fermeture` | 0.25 | 0.01 à 1 | part d'une grosse erreur de fermeture volumique (> 0.1) corrigée par pas dans un liquide (1 : tout en un pas). |
| `itérations_frottement` | 3000 | entier, 10 à 100000 | plafond d'itérations du gradient conjugué du frottement des grains. |
| **Transport** | | | |
| `transport_conservatif` (aussi `quantité_de_mouvement_conservative`) | oui | oui, non | transport de la quantité de mouvement par les flux de masse (sinon semi-lagrangien). |
| `pression_aux_faces` | oui | oui, non | la masse volumique transportée est celle de l'état reconstruit à la face, ρ(p, T) (second ordre à travers un choc) ; sinon la pression de la maille donneuse. |
| `maccormack` | non | oui, non | semi-lagrangien moins diffusif, qui crée de l'énergie cinétique entre l'eau et l'air (sans transport conservatif seulement). |
| `theta` (aussi `schéma_theta`) | 1 | 0.5 à 1 | masses, énergie et quantité de mouvement transportées par θ uⁿ + (1 − θ) uⁿ⁻¹, la fermeture anticipant la part θ du transport suivant : 1, Euler implicite (le son s'amortit, 9 % par période à c dt/dx = 1) ; ½, Crank–Nicolson (le son sans perte, mais neutre : rien n'amortit le bruit à l'échelle de la maille, qui grandit au coin vif d'un col) ; 0.51, Crank–Nicolson décalé, pour le son d'une scène (ce bruit perd 4 % par pas, le son résolu 0.2 % par période à 200 pas par période) ; sans effet avec des corps en mouvement ou le prédicteur-correcteur. CPU seulement. |
| `prédicteur_correcteur` | non | oui, non | masses et énergie transportées par la moyenne des vitesses du début et de la fin du pas (≈ 2 fois plus lent). |
| `chaleur_cinétique` (aussi `énergie_cinétique_du_schéma`) | oui | oui, non | l'énergie cinétique que le transport et la projection perdent ou créent va à l'énergie interne. |
| `viscosité_implicite` | oui | oui, non | la part de la viscosité au-delà de la borne explicite est résolue implicitement (un fluide très visqueux ne réduit plus le pas). |
| **Lois** | | | |
| `tension_de_surface` (aussi `capillarité`) | oui | oui, non | tension de surface des liquides. |
| `viscosité` | oui | oui, non | viscosité des fluides. |
| `conduction` | oui | oui, non | conduction de la chaleur dans les fluides et les solides. |
| `changements_d_état` (aussi `changement_de_phase`, `changements_de_phase`) | oui | oui, non | ébullition, condensation, cavitation, évaporation, gel et fusion. |
| `chimie` (aussi `réactions`) | oui | oui, non | cinétique chimique (flammes, explosions, poudres). |
| `rayonnement` | oui | oui, non | rayonnement de H2O et CO2, optiquement mince (actif par défaut quand il y a des réactions). |
| `percolation` | oui | oui, non | le fluide traverse les lits de grains tassés et les grilles. |
| `échange_entre_phases` | 1 | 0 à 1000000, infini | facteur de l'échange entre les groupes d'une maille mixte (1 : conduction à travers la demi-épaisseur de chaque phase ; 0 : aucun ; infini : une seule température par maille). |
| **Flammes** | | | |
| `sous_pas_flamme` | 4 | entier, 1 à 64 | conduction, diffusion des espèces et chimie des flammes épaissies en autant de sous-pas. |
| `épaisseur_flamme` | 6 mailles | 2 à 30 mailles | épaisseur visée d'une flamme épaissie, en mailles. |
| `limite_volume_chimie` | 0.5 | 0.01 à 1 | variation relative de volume que la chimie peut produire en un pas (au-delà, le pas diminue). |
| **Ébullition** | | | |
| `limite_volume_ébullition` | 0.25 | 0.01 à 1 | fraction du volume d'une maille que l'ébullition peut changer en vapeur en un pas. |
| `relaxation_ébullition` | 0.0001 s | 1e-7 à 1 s | temps qui ramène la température vers la saturation (modèle de Lee). |
| `surchauffe_nucléation` | 4 K | 0 à 200 K | surchauffe d'un liquide sans vapeur au-delà de laquelle naissent des germes. |
| `fraction_germes` | 0.001 | 1e-9 à 0.1 | fraction de vapeur créée à la nucléation. |
| `densité_germes` | 1e13 /m³ | 1 à 1e20 /m³ | nombre de bulles par m³ de liquide (Schnerr–Sauer). |
| `surchauffe_ébullition` | 15 K | 0 à 500 K | surchauffe au-delà de laquelle un liquide chauffé bout en volume (en dessous : métastable). |
| **Chauffage** | | | |
| `chauffage_temps` | 0.2 s | 1e-5 à 100 s | constante de temps d'un chauffage vers une température (« chauffer … à T »). |
| `chauffage_puissance_max` | 3e8 W/m³ | 1 à 1e12 W/m³ | puissance volumique maximale d'un chauffage vers une température. |

### Zones

| Zone | Mailles |
|---|---|
| `partout` | tout le domaine |
| `disque (x, y) rayon r` | centre à moins de r |
| `rect (x1, y1) (x2, y2)` | centre dans le rectangle |
| `polygone (x1, y1) (x2, y2) (x3, y3) …` | centre dans le polygone (3 sommets au moins, convexe ou non, règle pair–impair) : rampe, coin, tuyère |
| `point (x, y)` (ou `en (x, y)`) | la maille qui contient le point |
| `trait (x1, y1) (x2, y2) … rayon r` | centre à moins de r de la ligne brisée (trait de pinceau) |

Une maille fait partie de la zone si son centre y est. Une zone trop petite pour contenir un centre prend la maille de son centre.

**Zones nommées** : `zone "cuve" = rect (0.12, 0.22) (0.28, 0.37)` nomme une zone ; `zone "cuve"` la remplace ensuite partout où
une zone s'écrit (`remplir zone "cuve" avec "eau"`, `vanne zone "sortie" ouverte`, `masse "eau" dans zone "cuve"`, conditions et
règles comprises). Une zone nommée qui est un point sert aussi là où s'écrit un point : `zone "capteur" = point (0.15, 0.1)`, puis
`p en zone "capteur"` ou `allumer disque zone "capteur" rayon 4 mm`. Le nom (sans casse ni accents obligatoires) est défini une
fois, avant ses usages ; la zone est fixée à la lecture (`$(…)` pour la calculer, pas `{…}`).

### Conditions initiales et actions instantanées

Toutes les commandes de ce tableau peuvent servir de conditions initiales (avant le premier `simuler`), ou d'actions en cours
d'expérience.

| Commande | Effet |
|---|---|
| `remplir <zone> avec "fluide" [à T] [à p]` | fluide pur ou mélange nommé, à T (par défaut la température ambiante) ; un liquide au-dessus de son ébullition à cette pression est posé en vapeur. Avec p (pression absolue) : p au centre de la plus haute maille fluide de la zone, le poids du fluide posé en dessous (ρ g h, ρ suivant la pression : une colonne d'eau à 2 bar en haut a 2 bar + 881 Pa 9 cm plus bas). Sans p, chaque maille garde sa pression. Une bouteille d'air à 5 bar : `remplir rect (0, 0) (0.2, 0.3) avec "air" à 5 bar` (entourée d'air à 1 atm, elle se détend en onde de choc) |
| `température <zone> T` | change la température, composition gardée (les masses suivent : la fermeture reste juste) |
| `solide <zone> "matériau" [isotherme T \| chauffant P] [adhérent \| mobile (vx, vy) \| rotation ω [autour de (x, y)]] [lisse] [à T]` | solide passif, à température imposée, ou chauffant (W/m³). Sa surface glisse librement, ou ADHÈRE : `adhérent`, le fluide qui la longe y colle (frottement visqueux, couche limite, traînée de frottement) ; `mobile (vx, vy)`, elle glisse à cette vitesse (tapis : seule la composante le long de chaque face compte) ; `rotation ω`, elle tourne à ω (tr/min, rad/s ; sens trigonométrique) autour de (x, y), le centre de la zone par défaut (tambour, cylindre tournant). Le solide, lui, reste en place. CPU et GPU. `lisse` (un disque, un rectangle ou un polygone de 16 sommets au plus) : le solide garde sa FORME EXACTE, et non l'escalier de ses mailles — les mailles qu'il couvre entièrement sont solides, celles que son bord coupe restent fluides, et l'écoulement adhère à la vraie paroi, à la vitesse de sa surface (immobile, `mobile`, `rotation` ; frontière immergée, voir PHYSICS.md). Une paroi qui coupe ses mailles reste à sa place ; un cylindre lâche ses tourbillons au bon rythme (allée de Kármán à Re = 100 : Strouhal 0.168 pour 0.164, 0.175 en escalier) ; une rampe en polygone lisse sous un écoulement à Mach 3 (`diedre.exp`) donne le choc oblique à p₂ +2.3 % (+3.7 % en corps). La paroi lisse ADHÈRE toujours : dans un écoulement rapide, la couche limite qu'elle fait à l'échelle de la maille rétrécit un col (tuyère de Laval à 2 mm : débit −16 % en parois lisses, −7.4 % en corps) — pour une tuyère, des corps. CPU seulement pour l'instant (sur le GPU, la simulation passe au CPU) ; effacer une de ses mailles le rend à l'escalier ordinaire. Exemple : `experiences/karman.exp` (allée de Kármán) |
| `corps disque (x, y) rayon r "matériau"`, `corps rect (x1, y1) (x2, y2) "matériau" [angle a]`, `corps polygone (x1, y1) (x2, y2) (x3, y3) … "matériau"` | corps rigide aux bords lissés (fraction exacte de chaque maille, voir SOLID.md) : le fluide de son volume est chassé, l'écoulement le contourne ; angle en degrés (ou `rad`) ; polygone convexe. Corps COMPOSÉ : d'autres formes ajoutées (`plus`) ou retirées (`moins`) après la première, dans l'ordre — `corps rect (0, 0) (0.1, 0.04) moins disque (0.03, 0.02) rayon 1 cm plus disque (0.1, 0.02) rayon 2 cm "acier"` (plaque percée, anneau, équerre, roue à rayons ; aussi pour `pièce`) ; l'outil « Corps rigide » de la fenêtre perce le dernier corps posé (case « Percer »). Fixe, ou à mouvement IMPOSÉ (il pousse le fluide), avec les options ci-dessous |
| … `vitesse (vx, vy)` | translation à vitesse constante |
| … `rotation ω` | rotation à vitesse constante, en °/s sans unité (ou `rad/s`, `tr/min`, `tr/s`) |
| … `oscillation (vx, vy) période T`, … `oscillation rotation ω période T` | vitesse (ou rotation) sinusoïdale d'amplitude donnée : le corps revient pile à son point de départ à chaque période (batteur à vagues, agitateur) ; s'ajoute à la partie constante |
| … `pivot (x, y)` | rotation autour de ce point fixe (charnière) : seules `rotation` et `oscillation rotation` s'y appliquent |
| … `libre` | corps LIBRE, poussé par l'écoulement (pesanteur, pression, frottement) ; `vitesse` et `rotation` donnent alors sa vitesse de départ ; avec `pivot (x, y)`, il tourne librement autour de la charnière (clapet) |
| … `bloqué x \| y \| rotation` | axes bloqués d'un corps libre, un ou plusieurs (`bloqué x et rotation` : il ne fait que monter et descendre) |
| … `position formule "x" "y"`, `vitesse formule "vx" "vy"`, `accélération formule "ax" "ay"` | translation IMPOSÉE par des formules : position du centre (m, posée exactement à chaque pas), vitesse (m/s) ou accélération (m/s², à partir de la vitesse de départ `vitesse (vx, vy)`), intégrées sur chaque pas (Runge–Kutta d'ordre 4). Variables : `t` (s), `x`, `y` (centre du corps), `vx`, `vy`, `ax`, `ay` (accélération sur le dernier pas), `angle` (°), `rotation` (°/s), `x0`, `y0` (position de départ) ; fonctions des champs (`sin`, `cos`, `si`, `step`, `min`…). Exemple, bielle–manivelle : `position formule "x0" "y0 + 0.02*(1 - cos(2*pi*5*t))"`. Une seule loi de translation ; pas de loi de translation sur un pivot |
| … `angle formule "θ"`, `rotation formule "ω"` | rotation IMPOSÉE : angle (°, posé à chaque pas) ou vitesse de rotation (°/s, intégrée), mêmes variables ; sur un pivot, autour du pivot |
| … `force formule "fx" "fy"`, `couple formule "c"` | corps LIBRE : force (N/m) et couple (N, autour du centre de masse) ajoutés à la pesanteur, à l'écoulement et aux contacts, évalués au début de chaque pas — ressort `force formule "-100*(x - x0)" "0"`, amortisseur `"-2*vx"`, moteur, frein. `corps n fx loi` la relit ; `corps n fx` reste la force du fluide seule |
| … `masse volumique ρ` | masse volumique propre du corps, en kg/m³ sans unité (ou `g/cm³`), à la place de celle du matériau : bouchon de liège, bloc de bois, corps de la densité de l'eau |
| … `à T` | température du corps au départ (sinon celle du fluide ambiant) : il échange ensuite sa chaleur avec le fluide qui le borde (une température par corps, SOLID.md § 6.4) |
| … `rebond e`, … `frottement μ` | contacts d'un corps libre contre les bords du domaine, les solides et les autres corps : coefficient de restitution e entre 0 (choc mou) et 1 (rebond parfait), 0.5 par défaut ; coefficient de frottement de Coulomb μ, 0.3 par défaut ; entre deux corps, la moyenne de leurs deux valeurs |
| … `nom "X"` | nom du corps : ses relevés s'écrivent `corps "X" y` (voir « Composants ») ; deux corps ne portent pas le même nom |
| … `groupe g [et g2 …]` | groupes de contact du corps (de 1 à 32 ; le groupe 1 par défaut) : deux corps sans groupe commun ne se touchent pas, ils se traversent comme s'ils étaient dans deux plans (pendules dont les bras se croisent, pièces qui passent l'une devant l'autre) ; les bords du domaine et les solides les arrêtent toujours. Le fluide voit leur union : la place qu'ils occupent ensemble n'est comptée qu'une fois. Aussi option de `vilebrequin`, de `roue` et de `pièce`. Exemple : `experiences/pendules_croises.exp` |
| `vilebrequin (x, y) rayon r bielle l ["matériau"] [options]` | SYSTÈME BIELLE-MANIVELLE : vilebrequin (manivelle autour de l'axe (x, y), de rayon r : la course vaut 2r), bielle de longueur l entre ses axes, piston qui glisse le long de l'axe du cylindre (`axe a`, direction en degrés depuis l'axe du vilebrequin, 90 par défaut : vers le haut). Trois corps menés (numérotés à la suite des autres : manivelle, bielle, piston), dont la pose suit exactement l'angle du vilebrequin (0 au point mort haut, `angle a0` au départ). Options : `alésage d` (largeur du piston, 2r par défaut), `piston h` (sa hauteur, r par défaut), `cylindre` (parois et culasse en mailles solides du même matériau, axe à 0, 90, 180 ou 270° ; alésage arrondi à un nombre entier de mailles, l'axe recalé au milieu : le piston y glisse sans fuite), `chambre c` (longueur de la chambre au point mort haut, r/2 par défaut : rapport volumétrique (c + 2r)/c), `paroi e` (épaisseur, une maille par défaut), `groupe g` (groupe de contact de ses trois pièces, voir `corps`), `à T`. Mené à `rotation ω` (compresseur, pompe ; 0 par défaut : immobile), ou `libre` (moteur) : l'angle suit l'équation du mécanisme sous les forces du fluide, les poids, `inertie I` (volant, kg·m par mètre de profondeur) et `couple "formule"` (N, en t, angle, tours, rotation : frein `"-0.001*rotation"`, charge, démarreur) ; `rotation ω` est alors sa vitesse de départ. `nom "X"` nomme le vilebrequin (relevés `vilebrequin "X" …`) et ses pièces (« X.manivelle », « X.bielle », « X.piston » : `corps "X.piston" fy`). Exemples : `experiences/moteur.exp` (moteur à air comprimé, lumière de culasse menée par l'angle), `experiences/moteur_explosion.exp` (moteur à explosion à deux temps idéalisé : échappement par la lumière, balayage au point mort bas par `remplir` du mélange hydrogène–air, étincelle `allumer` à 355° ; un volant de l'ordre de 0.5 kg·m par mètre : en 2D, la chambre a un mètre de profondeur, sa compression coûte des centaines de joules) |
| `mécanisme "X" [libre] [rotation ω] [inertie I] [couple "formule"] [angle a]` | MÉCANISME À UN DEGRÉ DE LIBERTÉ : un arbre, d'abord sans pièce, auquel `roue … sur "X"` et `pièce … sur "X"` en ajoutent (un vilebrequin nommé « X » en est un : ses roues et ses pièces tournent avec lui). Mené à `rotation ω` (0 par défaut : immobile), ou `libre` : son angle suit l'équation du mécanisme sous les forces du fluide sur toutes ses pièces, leurs poids, `inertie I` (volant) et `couple "formule"` (N, en t, angle, tours, rotation), comme un vilebrequin libre |
| `roue (x, y) rayon r ["matériau"] sur "X" [rapport k]` ou `… engrène "R"` | ROUE d'un mécanisme : disque de rayon r (acier par défaut ; le matériau peut s'écrire parmi les options). `sur "X"` : sur l'arbre de X, k fois son angle (1 par défaut ; un autre rapport : une courroie, négatif si elle est croisée) ; `engrène "R"` : elle roule sur la roue R, en sens inverse, au rapport de leurs rayons (centres à la somme des rayons, 2 % près). Options : `dents n` (roue dentée : r est le rayon primitif, module m = 2r/n ; dents en développante de cercle, calées sur la roue d'en face ; deux roues dentées qui engrènent ont le même module, d'au moins trois mailles), `pales n longueur L [épaisseur e]` (roue à aubes : n pales droites depuis le bord du disque ; épaisseur r/10 par défaut, au moins une maille), `angle a` (de départ, °), `nom "R"` (pour l'engrener ; corps « R », « R.dent1 »…, « R.pale1 »…), `groupe g` (groupe de contact de ses pièces, voir `corps`), `à T` |
| `pièce <forme> ["matériau"] sur "X" [position "x" "y"] [angle "a"] [angle a] [nom "P"] [groupe g] [à T]` | PIÈCE d'un mécanisme, de forme `disque`, `rect` ou `polygone` comme un corps, posée telle qu'écrite, puis menée par des formules de la rotation du mécanisme depuis sa pose (`theta` en rad, `angle` en °, `tours`) et de sa pose écrite (`x0`, `y0` en m, `a0` en °) : position (m), angle (°) ; sans formule, elle garde la valeur écrite. Crémaillère `position "x0 + 0.02*theta" "y0"`, poussoir de came `"x0 + 0.01*(cos(theta) - 1)" "y0"`, bras de levier, pendule |
| `liaison <type> entre X [(x, y)] et Y [(x, y)] [options] [nom "L"]` | LIAISON entre deux corps, ou entre un corps et le `décor` (point fixe du domaine) ; X et Y : `"nom"`, numéro ou `décor` ; au moins un corps libre. Mécanismes à plusieurs degrés de liberté, boucles fermées comprises (quadrilatère articulé) : chaque corps garde ses trois mouvements, que la liaison contraint ; les corps reliés se résolvent ensemble avec la pression (masse ajoutée comprise), puis sont ramenés exactement sur leurs liaisons (SOLID.md § 8, « Liaisons et ressorts »). Types : `articulation` (ou `pivot`) `en (x, y)` : les deux corps tournent l'un par rapport à l'autre autour de ce point ; `glissière en (x, y) axe (ax, ay) \| angle a` (a en degrés depuis l'horizontale) : le second corps glisse le long de l'axe (lié au premier corps, fixe pour le décor) sans tourner par rapport au premier ; `pivot glissant … axe … \| angle …` : il glisse et tourne (moyeu de roue sur sa suspension, tenon dans une rainure) ; `soudure [en (x, y)]` : solidaires ; `tige entre X [(x1, y1)] et Y [(x2, y2)] [longueur L]` : tige sans masse entre deux points (le centre d'un corps sans point ; la distance de la pose sans longueur) ; `rapport \| engrenage \| courroie … rapport k` : ω_Y = k ω_X (engrenage : −\|k\|, courroie : +\|k\|), sans dent : la rotation seule est liée. Sans `en`, une glissière, un pivot glissant ou une soudure se posent au centre du second corps (ou du seul). Les angles gardés (soudure, glissière, rapport) sont ceux de la pose. Les deux corps d'une liaison ne se touchent pas. COMMANDES (articulation et pivot glissant : sur la rotation du second corps par rapport au premier ; glissière : sur son déplacement le long de l'axe) : `moteur ω` (vitesse imposée : °/s sans unité, tr/min, rad/s ; m/s pour une glissière — un vérin), `couple τ` (N, par mètre de profondeur ; sens trigonométrique) ou `force F` (N/m, dans le sens de l'axe), `frottement f` (frottement sec, couple en N ou force en N/m : la liaison tient tant que l'effort qui la charge reste sous f, et glisse au-delà sous l'effort f), `butées a b` (angles en degrés depuis la pose, a ≤ 0 ≤ b ; articulation, pivot glissant) ou `course a b` (déplacements en mètres le long de l'axe ; glissière, pivot glissant), `rebond e` (sur les butées, 0 à 1 ; 0.3 par défaut), `rupture F` (la liaison cède au-delà de cette force, en N/m ; notée au journal). Relevés `liaison "L" fx …` (moteur, couple, frottement et butées compris dans l'effort). Exemples : `experiences/pendule_double.exp`, `experiences/triple_pendule.exp`, `experiences/suspension.exp`, `experiences/volet.exp`, `experiences/trebuchet.exp` (sans moteur : un contrepoids, une fronde défaite par une règle, des butées) |
| `défaire liaison "L"` (ou son numéro) | la liaison ne tient plus rien (une fronde qui lâche, une goupille qu'on retire), aussi dans une règle : `quand corps "bras" angle < -100 : défaire liaison "fronde"` |
| `ressort entre X [(x1, y1)] et Y [(x2, y2)] raideur k [longueur L0] [amortissement c] [nom "R"]` | RESSORT linéaire entre deux points (le centre d'un corps sans point) : tension k (L − L0) + c L̇ le long de la ligne, en N/m (k en N/m², c en N·s/m² : par mètre de profondeur) ; sans `longueur`, il est au repos à la pose. `corde … raideur k [longueur L]` : ne tire qu'au-delà de L (une raideur forte, 1e5 et plus, la rend presque inextensible) ; `amortisseur … amortissement c` : c L̇ seul ; `ressort de torsion entre X et Y raideur k [angle a0] [amortissement c]` : couple k (θ_Y − θ_X − a0) + c (ω_Y − ω_X), en N par radian (par mètre de profondeur), au repos à la pose sans `angle`. Raideur explicite (le pas descend à 1/20 de la période propre du ressort sur les deux corps), amortissement implicite (stable quel que soit c). Relevés `ressort "R" tension …` |
| `effacer <zone>` | retire solides et cellules spéciales (fluide ambiant) |
| `allumer <zone> [à T]` | noyau de gaz brûlés (2200 K par défaut) : il REMPLACE le mélange de la zone, sans en dégager la chaleur ; c'est la flamme partie du noyau qui brûle le reste. Une petite zone (quelques mailles) allume ; une grande gaspille la charge (dans le cylindre de `experiences/moteur_explosion.exp`, 4 mm de rayon : 28 atm ; 9 mm : 21 atm) |
| `vitesse <zone> (vx, vy)` | impose la vitesse des faces intérieures de la zone ; la projection du pas suivant la rend admissible |
| `puits <zone> [v]` | cellules qui aspirent le fluide (0.2 m/s par défaut) |
| `émetteur <zone> "fluide" [(vx, vy)] [à T] [à p]` | SOURCE de fluide : elle en AJOUTE sans jamais en avaler, et dans une boîte fermée la pression monte. Avec une vitesse, une BUSE : les faces de la zone qui vont dans le sens de (vx, vy) débitent v·A (les autres sont fermées), le fluide créé à la pression du lieu, à T (débit massique ρ(p, T) v A) ; une boîte fermée monte sans fin. Sans vitesse (ou `(0, 0) m/s`), une RÉSERVE à la pression p (absolue ; sans p, celle du lieu au centre de la plus haute maille fluide de la zone) au centre de sa plus haute maille, le poids de son fluide en dessous (une cuve pleine) : ses faces vers le fluide voisin sont des clapets sans seuil vers le dehors. Son fluide en sort quand p l'emporte, poids déduit, à la pression totale p comme d'un évent (p − ½ ρ w² à la sortie, w sa vitesse), et rien n'y entre : une boîte fermée monte jusqu'à p (l'élan de l'afflux la laisse un peu au-dessus, de 1 à 5 %) ; une réserve de liquide posée au-dessus du gaz d'une boîte fermée s'y vide jusqu'à ce que le gaz comprimé la retienne. Une réserve à la pression du lieu n'ajoute donc rien à une boîte de gaz à la même pression : lui donner une pression (`émetteur … "air" à 1.5 bar`) ou une vitesse. Vitesse et pression ensemble : erreur. Rien n'entre non plus par diffusion : les espèces ne diffusent pas par les faces d'un émetteur (une réserve d'hydrogène dans une boîte d'air fermée la laisse à sa pression, au lieu de la faire monter de 1.7 % en 0.5 s). Le fluide de la réserve y est au repos, à sa température : il entre dans le domaine sans quantité de mouvement, et le jet y accélère aux dépens de son énergie interne ; une boîte rigide emplie reçoit l'enthalpie d'arrêt h(T) de la réserve par kilogramme, à 0.1 % près (essai `a_reserve_gives_a_closed_box_its_total_enthalpy`). Le jet sort un peu lent (213 m/s au plus pour une réserve d'air à 1.5 bar dans 1 atm, Bernoulli : 234). CPU et GPU. (Avant le 2026-12-10, une réserve avait des faces libres : elle avalait ce qu'on poussait vers elle, et une buse et une réserve posées dans la même boîte fermée la laissaient à 1 atm ; la chambre fermée de `experiences/valve.exp` s'y emplissait d'eau parce que la réserve en avalait l'air.) |
| `grille <zone> [trous d] [ouverte f]` | grille qui arrête les grains (trous de 1 cm, 60 % ouverte par défaut) |
| `membrane <zone> [trous d] [ouverte f]` | MEMBRANE SÉLECTIVE (cellules spéciales) : une grille que le GAZ seul traverse — évent respirant, membrane hydrophobe (trous de 1 mm, 40 % ouverte par défaut ; `pores` vaut `trous`). Faces fermées au mélange, grains arrêtés ; le gaz percole selon la loi d'Ergun de la grille, la conductance de chaque face multipliée par la part de gaz du fluide de la maille amont : un liquide posé dessus y reste, le gaz poussé vers un liquide le traverse et y fait des bulles. À poser dans le gaz (le liquide qu'elle contient au départ y reste). CPU et GPU. Exemple : `experiences/flacon_respirant.exp` |
| `téléporteur <zone> vers (x, y) [v] [rayon r]` | les mailles de la zone aspirent à v (0.5 m/s par défaut) ; le fluide absorbé (composition, température) ressort avec le même débit volumique sur le disque de rayon r (0 par défaut : la seule maille) autour de (x, y). Plusieurs téléporteurs vers la même destination mélangent leurs fluides. La destination est dans le domaine, hors des solides et des autres cellules spéciales (une zone qui la couvre la laisse libre). CPU et GPU |
| `pompe <zone> (vx, vy)` (ou `compresseur …`) | pompe à débit volumique fixé : la vitesse vx est imposée sur les faces verticales des mailles fluides de la zone, vy sur leurs faces horizontales ; la zone est un conduit fermé sur ses côtés, que le fluide traverse à ce débit quoi qu'il arrive — en aval fermé, un gaz se comprime (compresseur). `pompe <zone> (0, 0)` la retire. CPU et GPU |
| `ventilateur <zone> (vx, vy) pression Δp₀` | VENTILATEUR : souffle dans le sens de (vx, vy) ; U = |(vx, vy)| est sa vitesse à débit libre (aucune perte en aval), Δp₀ son saut de pression à débit nul ; entre les deux, le saut à travers la zone suit la droite Δp = Δp₀ (1 − u/U), u la vitesse qui la traverse. Au lieu du débit fixé d'une pompe, le débit s'ajuste aux pertes du circuit (registre qu'on ferme, contre-pression, gaine plus longue) ; aval fermé, le saut vaut Δp₀ et l'air ne se comprime pas plus. Force ρ σ (U − u) par unité de volume dans les mailles fluides de la zone, σ = Δp₀ / (ρ L U) (L : longueur de la zone dans le sens du souffle ; ρ : masse volumique moyenne de son fluide quand la ligne est faite), explicite : en régime établi, le saut est exact quel que soit le pas, borné à 1/σ. Dans un autre fluide, le saut suit sa masse volumique (Δp ∝ ρ : les lois de similitude des ventilateurs). La composante transverse de la vitesse y est ramenée à 0 au même taux (un redresseur). La zone barre la gaine sur toute sa section, sinon l'air la contourne (à l'air libre, un ventilateur brasse). `ventilateur <zone> (0, 0)` le retire. CPU et GPU. Exemple : `experiences/ventilateur.exp` (registre fermé peu à peu : le débit descend le long de la courbe, jusqu'au saut de 20 Pa registre fermé) |
| `évent <zone> [p]` (ou `évent <zone> retiré`) | ÉVENT INTÉRIEUR : les mailles fluides de la zone s'ouvrent sur le dehors, comme un bord ouvert au milieu du domaine (cheminée, prise d'air, trou dans une paroi). Sans p, chaque maille est à la pression du dehors à sa hauteur, celle d'un bord ouvert : la pression du premier bord ouvert du domaine (1 atm s'il n'y en a pas) au point le plus haut du domaine, plus l'hydrostatique du fluide ambiant en dessous ; c'est celle de l'air intérieur au repos, et des évents à plusieurs hauteurs ne font souffler aucun courant. Avec p (pression absolue, positive) : p au centre de la maille la plus haute de la zone, l'hydrostatique du fluide ambiant en dessous. Un évent contient le fluide ambiant à la température ambiante, remis à chaque pas : le fluide qui en sort a pour pression totale celle de l'évent (p − ½ ρ w² à sa face, w sa vitesse de sortie), celui qui y entre part au dehors, comme à un bord ouvert (l'advection de la quantité de mouvement ne touche pas les faces d'un évent). Dans un liquide, un évent y fait entrer le fluide ambiant (de l'air). `évent <zone> retiré` le retire. CPU et GPU. Exemple : `experiences/cheminee.exp` (tirage d'une cheminée, puis sortie bouchée) |
| `éponge <zone> [temps τ] [vers (vx, vy)] [uniforme]` | COUCHE ÉPONGE (bord absorbant) : dans les mailles fluides de la zone, la vitesse est ramenée vers le repos (ou vers (vx, vy), pour un courant) par une force −σ (u − u_cible), implicite (stable à tout pas). Le taux σ monte en rampe, ((d + 1) / (d_max + 1))² / τ, depuis l'entrée de la zone (ses mailles voisines du fluide hors de la zone, d = 0) jusqu'au fond (τ = 0.1 s par défaut) ; `uniforme` : 1/τ partout, de même pour une zone sans entrée (qui couvre tout le fluide). Les vagues et les ondes de pression qui y entrent s'y amortissent au lieu de se réfléchir sur le bord : posée contre un mur ou un bord ouvert, c'est une plage numérique (bac à houle, explosion à l'air libre). Elle n'agit que sur la vitesse : l'eau au repos le reste (à 1e-7 m/s près). Réglage : τ d'un cinquième à un dixième de la période des ondes, une zone d'au moins une longueur d'onde — les vagues d'une bosse d'eau lâchée dans un bassin de 10 cm d'eau reviennent d'une éponge de 0.5 m avec un quart de la hauteur que renvoie un mur, d'une éponge de 1 m avec un dixième ; une éponge uniforme (un saut de taux) en renvoie plus. Elle freine aussi un écoulement moyen (perte de charge ρ σ u par mètre de zone) : `vers (vx, vy)` pour le laisser passer. Exemple : `experiences/plage.exp` (bassin à houle à came et sa plage). CPU et GPU |
| `vanne <zone> [fermée \| ouverte [f \| n %]]` | vanne à guillotine (fermée par défaut) : le long du plus grand côté de la zone, la part ouverte (fraction f de 0 à 1, ou n %) de ses rangées, depuis la gauche ou le bas, laisse passer l'écoulement ; les autres mailles ont leurs faces fermées et gardent leur fluide. À répéter pour l'ouvrir ou la fermer en cours d'expérience, par exemple `toutes les 0.2 s : vanne … ouverte` et `toutes les 0.2 s à partir de 0.1 s : vanne … fermée`. CPU et GPU |
| `clapet <zone> vers la droite\|la gauche\|le haut\|le bas\|(dx, dy) [seuil Δp]` | CLAPET ANTI-RETOUR : l'écoulement ne traverse les mailles fluides de la zone que dans ce sens (les signes de dx et dy ; les faces de l'autre direction sont fermées). Il s'ouvre quand la pression d'amont dépasse celle d'aval, poids du fluide déduit, de plus du seuil (0 Pa par défaut ; un clapet de plusieurs mailles d'épaisseur s'ouvre au même seuil qu'un clapet mince), et se referme dès qu'une contre-pression inverserait l'écoulement : le fluide ne repart jamais en arrière. Son fluide reste en place et le traverse. `clapet <zone> retiré` l'enlève. CPU et GPU, posable au pinceau dans les deux fenêtres (sens d'une flèche, seuil) |
| `chauffage <zone> P` | PUISSANCE de chauffe des mailles SOLIDES de la zone (W/m³, positive ou nulle) : elles deviennent des solides chauffants, leur température gardée (contrairement à `solide … chauffant`, qui pose un solide neuf). L'actionneur d'un régulateur : `réguler … : chauffage <zone> {u} W/m3`. Une zone sans maille solide arrête l'expérience |
| `bord gauche\|droite\|bas\|haut mur` | paroi, le long de laquelle le fluide glisse librement (pas de frottement) |
| `bord … mur adhérent` | paroi ADHÉRENTE : le fluide qui la touche y colle (non-glissement : la viscosité freine la couche qui la longe) — profils de Poiseuille et de Couette, couches limites. CPU et GPU |
| `bord … mur mobile (vx, vy)` | paroi adhérente qui glisse le long de son bord à cette vitesse ((vx, 0) en bas et en haut, (0, vy) à gauche et à droite) et entraîne le fluide qui la touche : couvercle d'une cavité entraînée, tapis. Exemple : `experiences/cavite.exp` (cavité entraînée à Re = 100, à 2 % des solutions de référence en 40 × 40 mailles) |
| `bord … ouvert [p]` | ouvert à la pression p (1 atm par défaut) au point le plus haut du bord ; le fluide du dehors qui y entre a pour pression totale celle du dehors (p − ½ ρ v² à la face) |
| `bord … entrée (vx, vy) [à T] [à p] ["fluide"]` | entrée à vitesse imposée (premier liquide par défaut). Avec sa pression `à p` (absolue, `à 1 bar`), l'état entrant est tout imposé — vitesse, température et masse volumique ρ(p, T) : une ENTRÉE SUPERSONIQUE (FORLATER.md S4) ; sans elle, le fluide entre à la pression de la maille du bord (entrée subsonique) |
| `bord … ouvert non réfléchissant [p]` (ou `absorbant [p]`) | bord ouvert à la pression p (1 atm par défaut) qui laisse SORTIR LE SON : la pression de la face du bord est p + ρ c u_sortant (impédance d'une onde plane, Engquist & Majda 1977) ; une impulsion sonore qui l'atteint de face revient à 1.5 % (le bord `ouvert` la renvoie inversée, le mur telle quelle). En incidence oblique φ, il en revient (1 − cos φ)/(1 + cos φ). Le fluide y entre et en sort comme par `ouvert`. CPU seulement (sur le GPU, la simulation passe au CPU) ; exemple : `experiences/resonateur_helmholtz.exp` |
| `bord … sortie libre` (ou `sortie supersonique`) | SORTIE LIBRE : rien n'imposé — chaque face du bord prend, au début du pas, la vitesse sortante de sa voisine intérieure (0 si elle rentre), la pression n'y est pas fixée, masse et énergie sortent par le transport. Pour un écoulement qui sort plus vite que le son (tuyère, jet, gaz qui s'échappe) ; une sortie subsonique se fait par `ouvert` (pression imposée). CPU et GPU |
| `bord … sortie (vx, vy)` | sortie à vitesse imposée, dirigée vers l'extérieur (pompe, vidange) : le fluide des mailles du bord sort à cette vitesse, quel qu'il soit ; seule la composante normale au bord compte. Sur une cuve fermée, la pression baisse (jusqu'à la cavitation d'un liquide) |
| `champ …` | champ de valeurs, voir ci-dessous |
| `gravité (gx, gy)` ou `gravité g` | gravité ; un nombre seul est dirigé vers le bas |
| `pas max d` | pas de temps maximal (aussi `réglage pas_max = d`) |
| `réglage <nom> = <valeur>` | un réglage du solveur : voir « Réglages du solveur » ci-dessus |

### Actions à durée

| Commande | Effet |
|---|---|
| `chauffer <zone> à T [pendant d]` | cible de température du FLUIDE de la zone, comme le pinceau « Chauffer » : elle est atteinte avec la constante de temps du chauffage (0.2 s), à la puissance maximale près. Sans durée, jusqu'à la fin. Pour un solide : `solide … isotherme` ou `chauffant`. |
| `grille chaude <zone> à T [fils d] [écart e]` (`… éteinte` la retire) | GRILLE CHAUDE sous la maille (tube de Rijke) : des fils de diamètre d (0.3 mm par défaut), espacés de e (1 mm), tenus à T, qui barrent les mailles fluides de la zone. La chaleur cédée suit l'écoulement — loi de King, π k Nu (T − T_fluide) par mètre de fil, Nu fonction du Reynolds du fil — avec le retard thermique des fils, 0.2 d/\|u\| : c'est ce qui peut faire chanter un tube. Le fluide la traverse librement (sa traînée n'est pas comptée). CPU seulement. Exemple : `experiences/tube_rijke.exp` |
| `chauffer <zone> à P W/m3` | CHAUFFE-FLUIDE (cellules spéciales) : puissance P par unité de volume apportée au fluide des mailles de la zone (résistance plongée, effet Joule, micro-ondes), au lieu d'une température visée ; partagée entre les fluides d'une maille au prorata de leur capacité calorifique (ils chauffent au même rythme). Le fluide traverse la zone librement. Il reste posé : `chauffer <zone> à 0 W/m3` le retire (pas de `pendant`). Dans une couche d'une maille contre un fond, un flux imposé q = P dx (convection à flux imposé). La maille chauffée, relevée en fin de pas, est plus froide que sa moyenne sur le pas d'à peu près P dt / (ρ c) (la chaleur entre au début du pas, la conduction l'emporte pendant) : relever plutôt la rangée voisine. Actionneur d'un régulateur : `réguler … : chauffer <zone> à {u} W/m3`. CPU et GPU. Exemple : `experiences/rayleigh_benard.exp` (couche d'air chauffée par le fond, rouleaux de convection) |
| `accélérer <zone> de (ax, ay) [pendant d]` | accélération de volume : des cellules « accélérateur » sont posées, puis retirées au bout de la durée. Sans durée, elles restent. Les solides et les cellules spéciales déjà posées sont laissés. |

La fin d'une action à durée est une échéance comme une autre : elle tombe pile.

### Champs de valeurs

```
champ T fichier "carte.csv" [origine haut|bas] [dans <zone>]
champ fraction "eau" fichier "niveaux.png" [valeurs a b] [dans <zone>] [à T]
champ solide "acier" fichier "murs.png" valeurs 1 0
champ vx formule "0.2*y/ly" dans rect (0, 0.2) (0.4, 0.3)
champ T formule "293.15 + 60*exp(-((x - 0.2)^2 + (y - 0.06)^2)/0.03^2)"
```

- **Grandeurs :**
  - `T` (K). Composition gardée, les masses suivent ; dans un solide, sa température.
  - `vx`, `vy` (m/s). Faces intérieures, moyenne des deux mailles voisines ; les parois restent fermées.
  - `fraction "fluide"` (0 à 1, fluide pur ou mélange). Le reste de la maille garde sa composition, sans le fluide posé ; s'il n'y
    a rien d'autre, c'est l'ambiant. Avec `à T`, la maille est mise à cette température.
  - `solide "matériau"`. Un solide est posé là où la valeur vaut au moins 0.5 ; ailleurs, rien ne change.
- **Fichier CSV** (ou texte) :
  - une rangée de valeurs par ligne, séparées par `;`, `,`, des espaces ou des tabulations ;
  - case vide, `nan` ou `-` : la maille reste telle quelle ;
  - lignes vides et lignes qui commencent par `#` ignorées ;
  - la première rangée est en haut (`origine bas` pour l'inverse).
- **Image PNG** :
  - la valeur est la luminance, de 0 (noir) à 1 (blanc) ; `valeurs a b` donne a au noir et b au blanc ;
  - pixel transparent : la maille reste telle quelle ;
  - pour dessiner des murs en noir sur fond blanc : `champ solide "acier" fichier "murs.png" valeurs 1 0`.
- **Étalement** : la grille du fichier couvre la boîte de la zone (le domaine entier par défaut), quelle que soit la résolution.
  Elle est lue au centre de chaque maille, en interpolation bilinéaire (au plus proche pour les solides) ; les cases sans valeur
  sont écartées.
- **Formules** :
  - variables : `x`, `y` (m), `lx`, `ly` (taille du domaine) ; opérations : `+ - * / ^` et parenthèses ; constantes : `pi`, `e` ;
  - fonctions : `exp`, `ln`, `log10`, `sqrt`, `abs`, `sin`, `cos`, `tan`, `tanh`, `atan2`, `min`, `max`, `pow`, `hypot`,
    `clamp(v, a, b)`, `step(v)` (0 si v < 0, sinon 1) et `si(c, a, b)` (a si c > 0, sinon b) ;
  - valeurs en SI (K, m/s), sans unités.

### Temps

| Commande | Effet |
|---|---|
| `simuler d` | avance de la durée d |
| `simuler jusqu'à t` | avance jusqu'au temps simulé t |
| `simuler jusqu'à ce que <relevé> < \| <= \| > \| >= <seuil> [et \| ou …] [au plus d]` | avance jusqu'à ce que le relevé franchisse le seuil (≤ et ≥ s'écrivent aussi) : le relevé s'écrit comme une mesure (`T en (x, y)`, `max T dans <zone>`, `masse "eau" dans <zone>`, `corps 1 y`…), le seuil dans son unité (`400 K`, `20 °C`, `2 bar`, `30` pour un angle en degrés). Plusieurs comparaisons se relient par `et` (toutes vraies) ou par `ou` (l'une d'elles) : `simuler jusqu'à ce que max T dans partout > 400 K ou corps 1 y < 5 cm` ; pour mêler les deux, des parenthèses : `(T en (0.1, 0.1) > 400 K ou T en (0.3, 0.1) > 400 K) et temps > 1 s`. Le seuil peut être une variable ou une formule entre guillemets (voir `soit`), recalculé à chaque relevé. Vérifié après chaque pas (sur le GPU, après chaque série de pas, puis pas à pas près du seuil) ; le journal note l'instant et les valeurs. `au plus d` borne la durée (sinon, aucune limite) |
| `attendre d` · `attendre jusqu'à t` · `attendre [que \| jusqu'à ce que] <condition> [au plus d]` | comme `simuler d`, `simuler jusqu'à t` et `simuler jusqu'à ce que <condition> [au plus d]`, en plus lisible dans une boucle : `attendre 0.2 s`, `attendre que T en (0.1, 0.1) > 350 K` |
| `tant que <condition> [au plus d]` … `fin` | BOUCLE : la condition (écrite comme pour `simuler jusqu'à ce que`) est relevée à chaque tour ; vraie, les lignes jusqu'au `fin` sont faites, puis on revient au test ; fausse, ou la durée d écoulée depuis l'entrée dans la boucle, on continue après le `fin`. Les boucles s'imbriquent (chaque `fin`, ou `fin tant que`, ferme la plus récente). Le corps doit faire avancer le temps (`simuler`, `attendre`) ; une boucle qui tourne sans que le temps avance (attentes déjà atteintes) arrête l'expérience. Une règle `quand` ou une répétition écrite dans le corps n'est posée qu'une fois. Le journal note les trois premiers tours et la sortie. Exemple : `experiences/bachees.exp` (vidange par bâchées : vanne ouverte 0.2 s, fermée 0.3 s, tant que le réservoir n'est pas vide) |
| `répéter n fois` … `fin` | BOUCLE de n tours (n entier ≥ 1) |
| `soit <nom> = <valeur>` | VARIABLE du protocole. `<valeur>` : un relevé écrit comme une mesure (`p en (0.1, 0.1)`, `corps 1 y`, `temps`… : sa valeur à cet instant, dans l'unité de la mesure), un nombre avec son unité (`104 kPa`, `20 °C` : en unités SI, angles en degrés), ou une formule entre guillemets en t (temps simulé) et en variables (`"n + 1"`, `"t0 + 0.5"`). Une variable vaut 0 avant sa première affectation ; son nom (lettres, chiffres, `_`) n'est pas un mot du protocole (relevé, liaison, fonction des formules). Elle sert ensuite de relevé (`si n >= 3`, `mesurer … : n`), de seuil (`attendre que temps > t0`, `quand p en (x, y) > "p0 + 2000" : …`, recalculé à chaque relevé) et s'affiche dans un repère (`marque "{n} rebonds"`). Exemple : `experiences/compteur.exp` (rebonds d'une bille comptés par une règle, arrêt au cinquième) |
| `{formule}` | VALEUR CALCULÉE, formule en t et en variables écrite à la place d'un nombre : dans une action (`chauffer … à {300 + 20*k} K`, `pompe … ({débit/0.02}, 0) m/s`, `gravité (0, {-g0})`), relue avec les valeurs de l'instant chaque fois que l'action est faite (aussi dans une règle ou une répétition : `quand … : gravité ({vent}, 0)` prend la valeur de l'instant où la règle joue) ; dans une durée (`attendre {d} s`, `simuler {2*d} ms`, quand la ligne est atteinte) ; dans le nombre de tours (`répéter {n} fois`, à l'entrée dans la boucle) ; dans un seuil ou la valeur de `soit` (comme entre guillemets) ; dans un repère (`marque "palier {k} : {300 + 20*k} K"`). Une valeur qui n'est pas un nombre (division par zéro…) arrête l'expérience. Une action aux valeurs calculées n'apparaît pas dans l'aperçu des conditions initiales. Exemple : `experiences/rampe.exp` (chauffe par paliers de 20 K) |
| `si <condition>` … [`sinon si <condition>` …]… [`sinon` …] `fin` | CHOIX : la condition est relevée quand la ligne est atteinte ; vraie, la branche qui suit est faite ; fausse, la suivante est essayée (`sinon si`) ou prise (`sinon`, la dernière) ; on continue après le `fin` |
| `quand <condition>` … `fin` | RÈGLE EN BLOC : comme `quand <condition> : <action>`, mais chaque fois que la condition devient vraie, les lignes du bloc se déroulent EN PARALLÈLE du protocole, attentes comprises (`attendre 0.2 s`, `attendre que …`), avec leurs boucles et leurs `si`. Une seule suite à la fois par règle : si la condition redevient vraie avant la fin de la suite d'avant, cette fois est sautée (comptée au journal). Les suites en cours s'arrêtent avec le protocole. Le protocole passe par-dessus le bloc (ses lignes ne sont pas des conditions initiales). Exemple : `experiences/chasse.exp` (chasse d'eau : vanne ouverte jusqu'à ce que le réservoir soit presque vide, à chaque remplissage) |
| `toutes les T [à partir de t0] [jusqu'à t1] : <action>` (ou `chaque T …`) | action RÉPÉTÉE en parallèle du déroulement : toute action d'une ligne (remplir, chauffer … pendant d, accélérer, bord …, solide, effacer, corps, marque, sauver état…), faite à t0 (sinon à l'instant où la ligne est atteinte), puis toutes les T, jusqu'à t1 (sinon jusqu'à la fin), chaque fois à l'heure pile (le pas s'arrête sur ses échéances). Une vanne : `toutes les 0.2 s : bord bas sortie (0, -0.05)` et `toutes les 0.2 s à partir de 0.1 s : bord bas mur`. Le journal note les trois premières fois, puis le nombre de fois à la fin. Pas de répétition d'une répétition, ni de `simuler`, `mesurer` ou `pause` |
| `à t : <action>` | action DATÉE : faite une fois, à l'instant t pile, en parallèle du déroulement (comme une répétition qui ne se répète pas) ; c'est ainsi que la fenêtre inscrit les gestes faits pendant une expérience. Un instant déjà passé quand la ligne est atteinte : faite tout de suite, et notée au journal |
| `quand <relevé> < \| <= \| > \| >= <seuil> [et \| ou …] : <action>` | RÈGLE, en parallèle du déroulement dès que sa ligne est atteinte : l'action (une action d'une ligne, comme pour `toutes les`, ou `pause`) est faite chaque fois que la condition DEVIENT vraie, relevée après chaque pas (relevés et seuils s'écrivent comme pour `simuler jusqu'à ce que`) ; tout de suite si elle l'est déjà quand la ligne est atteinte. Deux règles aux seuils écartés font une hystérésis — soupape de sécurité : `quand p en (x, y) > 104 kPa : vanne … ouverte` et `quand p en (x, y) < 102 kPa : vanne … fermée` (`experiences/soupape.exp`) ; thermostat tout ou rien : `quand T en (x, y) < 340 K : chauffer … à 360 K pendant 0.5 s`. Le journal note les trois premières fois, puis le nombre de fois à la fin. CPU et GPU, au même pas : le GPU relève pas à pas près d'un seuil et après chaque action |
| `réguler <relevé> à <consigne> par <variable> gain K [intégrale Tᵢ] [entre a et b] [départ u₀] [toutes les T] [jusqu'à t1] [: <action>]` | RÉGULATEUR PI, en parallèle du déroulement dès que sa ligne est atteinte : toutes les T (10 ms par défaut, à l'heure pile), le relevé (écrit comme une mesure : `moyenne T dans <zone>`, `p en (x, y)`, `masse "eau" dans <zone>`, `débit …`) donne l'écart e = consigne − relevé, et la commande u = u₀ + K (e + ∫e dt / Tᵢ), bornée à [a, b], va dans la variable ; puis l'action est faite, qui la lit en valeur calculée (`pompe … ({u}, 0) m/s`, `vanne … ouverte {u}`, `chauffage … {u} W/m3`). La consigne s'écrit comme un seuil, dans l'unité du relevé : nombre (`37 °C`, `110 kPa`), variable (changée par `soit`), formule. K est en commande par unité d'écart (négatif : la commande baisse quand le relevé est sous la consigne) ; sans `intégrale`, proportionnel seul (il reste l'écart qui donne la commande d'équilibre). L'intégrale n'avance pas quand la commande bute déjà sur une borne et que l'écart l'y pousse (pas d'emballement : au sortir d'une saturation, la commande repart aussitôt). Le journal note les trois premières mises à jour, la fin le nombre de mises à jour et la dernière commande ; `mesurer : u` relève la commande. Au lieu du tout ou rien de deux règles `quand`, la grandeur se tient à la consigne : `experiences/pression_reglee.exp` (pression d'une cuve tenue par une pompe réversible, malgré un consommateur). Une pompe posée à (0, 0) est retirée et sa lumière s'ouvre : pour une pompe, pas de borne à 0 (elle la retirerait chaque fois que la commande y bute) |
| `pause` | met l'expérience en pause dans la fenêtre (ignorée en ligne de commande) |
| `marque "texte"` | repère dans le journal |
| `sauver état "nom"` | écrit `nom.mps` dans le dossier des résultats |
| `micro (x, y) ["nom"]` | MICRO : la pression de la maille qui contient (x, y), relevée à CHAQUE pas de calcul (pas seulement aux mesures), puis à la fin, comme `son` : `spectre-<nom>.csv`, `son-<nom>.wav` (44.1 kHz) et niveau et pic au journal. Les ondes sonores de la simulation à l'oreille : à 0.1 ms par pas, jusqu'à 5 kHz. CPU (sur le GPU, utiliser `son` sur une mesure) |
| `son "colonne"` | à la fin de l'expérience, le SON de la colonne des mesures qui commence par ce nom (une pression relevée souvent : `mesurer toutes les 50 µs : p en (x, y) comme "micro"`, puis `son "micro"`) : `spectre-<nom>.csv` (fréquence, amplitude, niveau en dB SPL ; transformée de Fourier sous une fenêtre de Hann), `son-<nom>.wav` (44.1 kHz, 16 bits, en temps réel, ramené à 90 % de la pleine échelle) et, au journal, le niveau global en dB SPL et la fréquence du pic. La période des mesures fixe la plus haute fréquence vue, 1/(2 période). Pour un son peu amorti par le schéma : `réglage theta = 0.51` |
| `images toutes les d [affichage]` | série d'images PNG, de quoi faire une animation : `images-<affichage>/0000.png`, `0001.png`… dans le dossier des résultats, au premier `simuler`, puis toutes les d (aux mêmes instants que les mesures) et à la fin ; une série par affichage, plusieurs affichages possibles |
| `sauver image "nom" [affichage]` | écrit `nom.png` dans le dossier des résultats : le rendu de la fenêtre, agrandi d'un facteur entier (au plus 16) jusqu'à ~800 pixels de côté ; affichage `phases` (par défaut), `température` (échelle ΔT 100 K), `pression`, `vitesse`, `masse volumique`, `vapeur`, `divergence`, `vorticité` (rotationnel ∂v/∂x − ∂u/∂y : rouge dans le sens trigonométrique, bleu-vert dans l'autre), `flamme` ou `chaleur` |
| `vidéo "nom" <dt> [affichage] [zones] [cellules spéciales] [sans légende]` | VIDÉO : MP4 `nom.mp4` (H.264, par ffmpeg : `winget install Gyan.FFmpeg`, trouvé dans le PATH, l'installation de winget ou la variable `FLUIDSIM_FFMPEG`), sinon GIF animé `nom.gif` ; `"nom.gif"` force le GIF, `"nom.mp4"` le MP4. Dans le dossier des résultats, une image tous les dt de temps simulé, lue à 25 images/s (une image toutes les 10 ms simulées : ralenti ×4 ; toutes les 40 ms : temps réel). Elle commence quand la ligne est atteinte (première image juste avant le pas suivant : avant le premier `simuler`, l'état de départ, conditions initiales posées) et va jusqu'à la fin de l'expérience, ou jusqu'à son arrêt (fichier lisible). Plusieurs vidéos à la fois, chacune son nom (son fichier : deux noms qui ne diffèrent que par les majuscules sont refusés), son dt et son affichage ; aussi après `à t :` ou dans une règle `quand … :`, à partir de cet instant. `toutes les` facultatif avant dt (`vidéo "flamme" toutes les 2 ms flamme`) ; nom sans guillemets possible, « .gif » facultatif. Affichage comme `sauver image` (`phases` par défaut), même agrandissement ; `zones` (ou `zones du protocole`) : zones des actions et des mesures et contours des corps tracés, comme « Zones du protocole sur l'image » de la fenêtre ; `cellules` (ou `cellules spéciales`) : leurs couleurs et celles des solides thermiques. Sous l'image, un bandeau de légende : temps simulé à gauche (autant de décimales que dt), grandeur affichée à droite, et, sauf pour `phases` et `flamme`, la barre de couleurs de l'image avec ses bornes et son unité (celles de l'image : l'échelle automatique suit le champ d'une image à l'autre ; `(log)` pour la masse volumique et la chaleur dégagée) ; `sans légende` l'enlève (image à la taille de `sauver image`). La vidéo ne change pas le calcul : elle ne raccourcit pas les pas, et une image prise après un pas plus long que dt tient tous les instants qu'il a franchis. 256 couleurs par image (coupe médiane : les couleurs rares, comme un point chaud, sont gardées ; les tracés gardent les leurs) ; la dernière image reste 1 s de plus avant que la vidéo ne reprenne. Le journal donne, à la fin, le nombre d'images, la durée, le ralenti et la taille du fichier |

### Mesures

```
mesurer toutes les 10 ms : stats, T en (0.2, 0.1), moyenne p dans rect (0, 0) (0.1, 0.05), masse "eau" dans disque (0.3, 0.1) rayon 5 cm comme "eau du bassin"
```

- **Une seule période par protocole.** Plusieurs lignes `mesurer` ajoutent des colonnes. `mesurer : <mesures>`, sans période,
  ajoute des colonnes relevées à la période d'une autre ligne (c'est ainsi qu'un composant ajoute les siennes) ;
  `mesurer toutes les 2 ms` seul fixe la période.
- **Grandeurs** : `T`, `p`, `vx`, `vy`, `vitesse`, `rho`, `fraction "fluide pur"`, `chaleur` (puissance chimique, W/m³).
- **Relevés** :
  - `<grandeur> en (x, y)` : valeur au point, interpolée entre les quatre centres de mailles voisins (bilinéaire ; les composantes
    de vitesse, entre les faces où elles sont calculées). Au centre d'une maille, c'est sa valeur ; à moins d'une demi-maille d'un
    bord, celle de la rangée la plus proche (pas d'extrapolation). Les grandeurs du fluide écartent les mailles solides voisines, et
    un point dans une maille solide n'a pas de valeur (NaN) ; T compte les solides ;
  - `moyenne | max | min | somme <grandeur> dans <zone>` : la somme est une intégrale (× dx², par mètre de profondeur) ;
    les grandeurs du fluide ignorent les mailles solides, T les compte ;
  - `masse "fluide" [dans <zone>]` : en kg par mètre de profondeur ;
  - `front "fluide" [vers [la] droite | gauche | [le] haut | bas] [dans <zone>]` : position (m, abscisse ou ordonnée) du point le
    plus avancé de la ligne α = ½ d'un fluide pur, vers la droite par défaut : entre une maille où sa fraction atteint ½ et sa
    voisine dans la direction, par interpolation linéaire de la fraction entre leurs centres ; une paroi, un solide ou le bord du
    domaine comptent pour une fraction nulle (une maille pleine contre une paroi met le front sur la paroi). NaN si aucune maille
    de la zone n'atteint ½. Front d'un barrage (`experiences/martin_moyce.exp`), d'une coulée, d'un remplissage
    (`simuler jusqu'à ce que front "eau" vers le haut > 8 cm`) ;
  - `temps` : le temps simulé (s), surtout pour les conditions (`tant que temps < 2 s`, `quand temps > 1 s et …`) ;
  - `<variable>` : la valeur d'une variable (`soit`), sans unité ;
  - `corps n x | y | angle | vx | vy | rotation | fx | fy | couple | température` : position (m), angle (°), vitesse (m/s, °/s) du
    n-ième corps posé (`corps "bille" y` : celui qui porte ce nom), force du fluide sur lui (pression et frottement, N/m ; couple
    autour de son centre de masse, N) à la dernière projection, ou sa température (K). `fx`, `fy` et `couple` peuvent être suivis de
    `contact` (bords, solides et autres corps, rebond et frottement compris), `loi` (force ou couple en formule d'un corps libre),
    `liaisons` (liaisons et ressorts qui le tiennent) ou `total` (fluide + contacts + loi + liaisons + poids : M a pour un corps
    libre sans pivot ni axe bloqué ; pour un corps fixe ou mené, l'opposé de ce que son support doit fournir) ;
  - `liaison "L" fx | fy | force | couple` (ou `liaison n`) : force de la liaison sur son second corps au dernier pas (N/m ; sur
    le premier, l'opposée), son module, et son couple autour du centre de masse de ce corps (N) ; une liaison ne travaille pas ;
  - `ressort "R" longueur | angle | tension | couple | énergie` (ou `ressort n`, cordes et amortisseurs compris) : longueur (m),
    ou angle relatif (°) d'un ressort de torsion ; tension (N/m, > 0 : il tire) ou couple (N), amortissement compris ; énergie
    élastique ½ k (L − L0)² ou ½ k (Δθ − a0)² (J/m ; d'une corde, au-delà de L0 seulement) ;
  - `vilebrequin n angle | tours | rotation | couple | puissance` (ou `vilebrequin "gauche" …`, par son nom) : angle du n-ième
    vilebrequin depuis le point mort haut (°, de 0 à 360 : `quand vilebrequin 1 angle > 180 : …` mène une soupape à chaque tour),
    tours depuis le départ, rotation (°/s), couple des forces du fluide et des poids ramené au vilebrequin (N), puissance qu'il lui
    donne (W/m) ; `mécanisme "X" …` (ou `mécanisme n`, vilebrequins compris), les mêmes pour tout mécanisme. Une roue ou une pièce
    se relève comme un corps (`corps "R" rotation`) ;
  - `force x | y sur <zone>` : force du fluide sur les mailles SOLIDES de la zone (N par mètre de profondeur), celles qui y sont au
    moment du relevé : la contrainte normale de chaque maille fluide voisine — sa pression, ramenée par l'hydrostatique au centre de
    la face commune, et sa contrainte visqueuse normale ; plus, contre une surface adhérente (`solide … adhérent`), le frottement
    visqueux (une surface qui glisse librement ne frotte pas) ; plus, pour un solide `lisse` dont le centre est dans la zone, la
    force de sa frontière immergée. Elle s'accorde au bilan de quantité de mouvement d'une boîte qui entoure l'obstacle (cylindre à
    Re = 20 : 1 à 3 %). Une face contre le bord du domaine ne reçoit rien (un solide posé sur le fond y est plaqué par la pression
    d'au-dessus) ;
  - `débit [massique] ["fluide"] à travers ligne (x1, y1) (x2, y2)` : débit volumique (m²/s, soit m³/s par mètre de profondeur)
    ou massique (kg/(m·s)) d'un fluide pur, ou de tout ce qui passe (fluides et grains), à travers une ligne verticale (même x aux
    deux bouts) ou horizontale (même y). Elle suit la ligne de faces des mailles la plus proche, sur les faces dont le milieu est
    entre ses extrémités. Positif vers +x (ligne verticale) ou +y (horizontale). C'est le débit MOYEN depuis le relevé précédent,
    compté par le solveur lui-même : transport des phases, chute des grains dans le fluide, percolation, fluide chassé par un corps.
    Débit × durée, sommé sur les intervalles des relevés, donne donc exactement ce qui a passé (au bit près sur le CPU, à la
    précision du f32 sur le GPU). Au premier relevé, faute d'intervalle, c'est une estimation instantanée : vitesse des faces ×
    contenu de la maille amont ;
  - `stats` : dt, itérations de pression, pas refaits, masse de chaque fluide, énergies cinétique et interne, T et p extrêmes,
    vitesse maximale, chaleur injectée, et, s'il y a de la chimie, chaleur de réaction, puissance chimique, énergie rayonnée et
    mailles où la chimie a atteint son plafond de sous-pas (« chimie tronquée », signalée aussi au journal la première fois).
    Suivent les garde-fous numériques, nuls dans un calcul sain (AUDIT.md § 5 ; comptés par le CPU depuis le début du calcul ou
    la reprise d'un état complet) : plancher d'énergie (mailles, énergie ajoutée), travail de pression borné (mailles, énergie
    créée), quantité de mouvement écrêtée (faces), diffusion des espèces limitée (flux) et sous-pas plafonnés, pas refaits pour un
    état invalide et pour le nombre de Courant.
- **Libellés** : `comme "nom"` donne le titre de la colonne. Deux mesures du même nom (majuscules comprises : « T » n'est pas
  « t ») sont refusées, avec la ligne de l'autre : leurs colonnes ne se distingueraient que par l'unité, ou pas du tout. Les noms
  `t` et `pas` sont pris par le temps et le numéro du pas, et avec `stats`, ceux de ses colonnes (`dt`, `p max`…).
- **Moments des relevés** : au premier `simuler`, puis à chaque période, puis à la fin.

### Balayage

```
balayage T = 330 K, 350 K, 370 K
chauffer rect (0.1, 0) (0.2, 0.01) à $T pendant 3 s
```

- Le protocole est rejoué pour chaque valeur, `$T` remplacé dans le texte. Chaque variante a son dossier de résultats
  (`résultats/chauffage/T=330_K/`…).
- Il y a un seul balayage par protocole. Si les valeurs contiennent des virgules, séparez-les par `;`.

### Composants

Un **composant** est un fichier `.exp` qui pose un montage — un cylindre de moteur, un réservoir, une soupape, une suite d'actions
— et qu'une expérience inclut, autant de fois qu'elle veut, chaque fois avec ses valeurs :

```
inclure "composants/moteur_2t.exp" avec NOM = "gauche", X = 0.075
inclure "composants/moteur_2t.exp" avec NOM = "droite", X = 0.225, AVANCE = 330
```

- **Paramètres** : le composant déclare les siens avec leur valeur par défaut, `paramètre X = 0.075`, `paramètre NOM = "moteur"`
  (sans valeur, `paramètre NOM` : l'« inclure » doit la donner). `avec NOM = valeur, …` les remplace ; un nom que le composant ne
  déclare pas est une erreur. Un paramètre peut se calculer à partir des précédents (`paramètre HAUT = $(Y + RAYON + BIELLE)`).
- **Valeurs** : `$X` est remplacé par la valeur telle qu'écrite (`5 cm`, `"acier"`, et aussi une zone `rect (0, 0) (0.1, 0.1)` ou
  un point `(0.15, 0.1)`), sans ses guillemets entre guillemets (`"$NOM.piston"`). `$(expression)` est remplacé par la valeur d'une
  formule (+ − × / ^, parenthèses, fonctions des formules) où les paramètres valent leur valeur SI (`5 cm` : 0.05 ; angles et
  vitesses de rotation en degrés, comme leurs relevés) et les nombres s'écrivent en SI : `rect ($(X - ALESAGE/2), 0.1) …`,
  `couple "-$(FREIN)*rotation"`. Tout est remplacé à la lecture, avant le reste ; les valeurs calculées pendant l'expérience
  restent les `{…}`.
- **Le protocole aussi** a ses paramètres (`paramètre T0 = 300 K`, puis `$T0`, `$(T0 + 20)`), et un `balayage T0 = …` en remplace
  la valeur : une variante par valeur, qu'un `avec T0 = $T0` passe aux composants. Le balayage reste dans le protocole.
- **Fichiers** : cherchés depuis le dossier du fichier qui les inclut (`composants/…` depuis le protocole, `cylindre.exp` depuis un
  composant de `composants/`). Un composant peut en inclure d'autres (16 niveaux au plus ; pas d'inclusion circulaire).
- **Noms** : un composant posé deux fois ne doit pas nommer deux fois la même chose ; ses objets prennent son `NOM` :
  - zones nommées `zone "$NOM.chambre" = …`, dont l'expérience se sert ensuite (`vanne zone "réservoir.sortie" ouverte`) ;
  - corps et vilebrequins nommés : option `nom "X"` de `corps` et de `vilebrequin`, relevés `corps "X" y`, `vilebrequin "X" angle`
    (pièces d'un vilebrequin « X » : `corps "X.piston" fy`). Un nom que rien ne pose est une erreur de lecture (sauf au départ
    d'un état enregistré, qui apporte ses propres corps) ; un nom posé deux fois, une erreur à la pose ;
  - variables (`soit compte_$NOM = 0`) et colonnes (`comme "$NOM rotation"`). Ses colonnes s'ajoutent par `mesurer : …`, à la
    période de l'expérience (`mesurer toutes les 2 ms`).
- **Lignes** : une erreur dans un composant est signalée à la ligne de son « inclure », avec sa place dans le composant
  (`ligne 9 : « composants/moteur_2t.exp » ligne 31 : …`) ; le journal situe de même ses règles et ses actions, et la fenêtre montre
  la ligne du composant en cours (« Vérifier » relit aussi les composants). Un bloc (`si`, `tant que`, `quand` … `fin`) s'ouvre et
  se ferme dans le même fichier.
- **Copie** : `protocole.exp`, dans le dossier des résultats, est le protocole développé — paramètres remplacés, composants à leur
  place entre deux commentaires — qui se relance seul.

Composants fournis (`experiences/composants/` ; leurs paramètres et leurs noms sont décrits dans leur en-tête) :

| Composant | Ce qu'il pose | Utilisé par |
|---|---|---|
| `cylindre.exp` | vilebrequin libre et volant, bielle, piston, cylindre, lumière de culasse fermée ; zones « NOM.chambre », « NOM.lumière », « NOM.culasse » | `moteur_2t.exp`, `moteur_air.exp` |
| `moteur_2t.exp` | moteur à explosion à deux temps : le cylindre, sa charge, échappement, balayage, étincelle à AVANCE degrés, frein de banc ; ses colonnes | `moteur_explosion.exp`, `deux_moteurs.exp` (deux moteurs, deux avances), `avance.exp` (balayage de l'avance) |
| `moteur_air.exp` | moteur à air comprimé : le cylindre, la lumière menée par l'angle ; ses colonnes | `moteur.exp` |
| `reservoir.exp` | réservoir ouvert, sortie au fond fermée par une vanne ; zones « NOM.intérieur », « NOM.sortie » ; la masse de son fluide | `chasse.exp`, `bachees.exp` |
| `soupape.exp` | soupape de sécurité à deux seuils, sur une lumière et un capteur donnés | `soupape.exp` |
| `compresseur_regle.exp` | pompe réversible dans une paroi, dont un régulateur PI règle la vitesse pour tenir une pression ; la commande en variable | `pression_reglee.exp` |
| `paliers.exp` | une suite d'actions : chauffe par paliers de consigne croissante, compteur de paliers en variable | `rampe.exp` |
| `roue_a_aubes.exp` | roue à aubes sur son arbre, menée ou libre (volant, frein) ; ses colonnes | `moulin.exp` (libre, sous un jet), `agitateur.exp` (menée, balayage de la vitesse) |
| `excentrique.exp` | came excentrique et poussoir (deux pièces en formules) ; ses colonnes | `came.exp` (batteur à houle), `plage.exp` (bassin à houle et sa plage) |
| `roue_a_rayons.exp` | roue à rayons d'un seul tenant (corps composé : jante, quatre rayons en croix, moyeu), libre sur son axe, menée ou fixe ; ses colonnes | `roue_a_rayons.exp` (libre, sous un jet) |
| `pendule.exp` | pendule d'acier : bras libre sur un pivot à son bout, lâché à ANGLE degrés, dans le groupe de contact GROUPE ; relevé `corps "NOM" angle` | `pendules_croises.exp` (deux pendules du même groupe se heurtent, deux de groupes différents se croisent) |
| `maillon.exp` | bille d'acier libre au bout d'une tige sans masse, accrochée au décor ou au corps précédent (DE) : des maillons à la suite font un pendule multiple ; relevés `corps "NOM" …`, `liaison "NOM" force` | `pendule_double.exp` (deux doubles pendules lâchés à 0.1° d'écart : le chaos), `triple_pendule.exp` (dans l'eau) |
| `soufflerie_supersonique.exp` | soufflerie supersonique : air à Mach MACH (T et P statiques) qui entre par la gauche (entrée supersonique), sortie libre à droite, murs glissants ; Euler (sans viscosité ni conduction), borne acoustique du pas ; le domaine rempli de l'écoulement amont | `diedre.exp` (choc oblique d'une rampe de 15° à Mach 3), `marche_mach3.exp` (marche de Woodward & Colella) |
| `roue_suspendue.exp` | roue libre sous une caisse : moyeu sur un pivot glissant vertical, ressort amorti ; relevés `corps "NOM" y`, `ressort "NOM" longueur \| tension` | `suspension.exp` (une voiture suspendue et une voiture rigide passent une arête de 1 cm) |
| `lit_grille.exp` | lit de grains tassé (champ de fraction) sur une grille ; zone « NOM.grains », colonnes « NOM.haut », « NOM.masse » | `filtre_a_sable.exp`, `lit_eau.exp` |
| `plaque_chauffante.exp` | plaque d'acier chauffante (W/m³) ; colonne : sa température moyenne | `casserole.exp`, `deux_panaches.exp` |
| `flotteur.exp` | bloc libre de masse volumique donnée ; colonne : l'altitude de son centre | `flotteurs_densites.exp`, `houle_flotteur.exp` |
| `cloison_percee.exp` | cloison horizontale ou verticale percée d'un orifice ; zone « NOM.orifice » | `sablier.exp`, `vases_communicants.exp` |

## 4. La fenêtre d'expérience

- **Onglet « Protocole »** :
  - éditeur du texte ;
  - « Vérifier » : relit le texte et reconstruit l'aperçu ; les erreurs s'affichent avec leur ligne ;
  - « Insérer… » : modèles de commandes ;
  - résumé : nombre de conditions initiales et d'actions, mesures, fin prévue ;
  - dossier des résultats.
- **Onglet « Conditions initiales »**, comme les pinceaux de la fenêtre multiphasique :
  - remplir, solide (passif, isotherme, chauffant), corps rigide (disque au clic, rectangle tiré : ligne `corps`), température,
    effacer, allumer, et toutes les cellules spéciales : puits, émetteur, grille, vanne (ouverture réglable), pompe, clapet
    anti-retour (sens d'une flèche, seuil d'ouverture), accélérateur (ligne `accélérer`, qui agit dès le départ), téléporteur
    (destination choisie d'un clic sur l'image), éponge (temps d'amortissement au fond ; ligne `éponge`, avec sa rampe) ;
  - le corps est fixe, à mouvement imposé (vitesse, rotation, oscillation de période donnée) ou libre (vitesse et rotation de
    départ, masse volumique propre, rebond, frottement, axes bloqués), dans un groupe de contact (son contour prend la couleur du
    groupe), éventuellement sur un pivot au milieu d'un côté de sa boîte
    (sur un pivot, seule la rotation compte), à sa température propre ou à celle du fluide ;
  - au pinceau rond (rayon en mailles, affiché en mètres) ou au rectangle tiré à la souris.
- **Chaque geste devient une ligne du protocole**, insérée avant le premier `simuler`, par exemple
  `remplir trait (0.055, 0.055) (0.155, 0.085) rayon 0.02 avec "eau" à 293.15 K`.
  - Le geste se voit tout de suite.
  - À son relâchement, l'aperçu est reconstruit depuis le texte : ce que l'on voit est ce que la ligne de commande rejouera (testé
    au bit près).
  - « Annuler le dernier geste » retire la ligne.
  - **Pendant une expérience** (en cours ou en pause), un geste dans l'onglet « Conditions initiales » est fait tout de suite sur la
    simulation, et inscrit comme action datée `à t s : <ligne>`, avant le premier `simuler` : le protocole rejoue le geste à l'heure
    pile (testé). Un trait de pinceau compte à son relâchement.
- **« Charger un champ de valeurs »** : grandeur, formule ou fichier CSV / PNG, sens des rangées, niveaux de l'image, dans le
  dernier rectangle tracé ou partout. Le bouton ajoute la ligne `champ …` correspondante.
- **Exécution** :
  - « ▶ Lancer » exécute le protocole depuis son départ, avec toutes les variantes d'un balayage ;
  - Pause et Reprendre (aussi la touche Espace), « Arrêter » (mesures et journal écrits) ;
  - « Conditions initiales » revient à l'aperçu ;
  - case « GPU ».
- **Panneau de droite** :
  - état, progression, ligne en cours ;
  - dernières mesures et courbe d'une colonne en fonction du temps ;
  - maille sous le curseur, avec ses coordonnées en mètres ; un **clic droit les copie** ;
  - journal et bilan.
- **Sur l'image**, les zones du protocole sont tracées : actions en blanc, actions à durée en orange, sondes de mesure en cyan.

## 5. Ligne de commande

```
phasme experience protocole.exp [--gpu | --cpu] [--sortie dossier] [--fils n]
cargo run --release -- experience experiences/chauffage.exp
```

La commande affiche le journal et la progression toutes les deux secondes. Le code de sortie est 0 si toutes les variantes sont
allées au bout. `--sortie` change la racine des résultats ; `--fils` fixe le nombre de fils du CPU, sans effet sur les résultats.

## 6. Comment c'est fait

| Fichier | Rôle |
|---|---|
| `simulation/multi/mp_experiment.rs` | modèle du protocole, zones, application des actions, déroulement (`Runner`), mesures, sorties, `run_cli` |
| `simulation/multi/mp_compose.rs` | composants : paramètres, `$NOM` et `$(…)`, inclusions développées, lignes numérotées d'après leur fichier (`Includes`) |
| `simulation/multi/mp_script.rs` | lecture du texte (unités, erreurs avec leur ligne), balayage, zones nommées, objets nommés (vérifiés en fin de lecture), écriture des zones (`zone_text`), insertion des lignes de conditions initiales |
| `simulation/multi/mp_fields.rs` | champs de valeurs : CSV, PNG (crate `png`), formules, étalement sur la zone |
| `simulation/multi/mp_video.rs` | vidéos (GIF) : une image tous les dt de temps simulé, palette par image, légende |
| `window/experiment_window.rs` | la fenêtre egui |

- **Les conditions initiales** sont le départ et les actions instantanées d'avant le premier `simuler` (`initial_state`). La fenêtre
  les montre et les complète. L'expérience, elle, repart toujours du texte : départ reconstruit, puis toutes les lignes, comme la
  ligne de commande.
- **Le déroulement** (`Runner::advance`) traite le travail par tranches de temps réel, ce qui laisse la fenêtre fluide.
  - Les actions consécutives sont appliquées d'un bloc : sur le GPU, une relecture et un envoi de l'état par bloc.
  - Le prochain pas vise la plus proche échéance : fin du `simuler` ou fin d'une action à durée. Sur le CPU, il s'appuie sur le pas
    prévu par `choose_dt`.
  - Sur le GPU, des séries de pas sont soumises, bornées pour s'arrêter avant l'échéance.
  - Les actions posent ce que le solveur sait déjà faire, sur le CPU comme sur le GPU :
    - le chauffage vers une température passe par les cibles du pinceau « Chauffer » ;
    - la puissance imposée passe par des chauffe-fluides ;
    - l'accélération passe par des cellules « accélérateur ».
- **Tests** (`mp_experiment_tests.rs`, et ceux de la fenêtre) :
  - lecture et erreurs ;
  - balayage ;
  - zones (un disque redonne exactement le pinceau) ;
  - champs CSV, PNG et formules, la fermeture restant juste ;
  - échéances exactes ; mesurer sans effet sur le résultat (débit compris) ; même résultat avec 1 et 3 fils ;
  - sondes interpolées (champs linéaires rendus exactement) ; débit à travers une ligne : valeurs exactes sur un champ uniforme,
    débit intégré égal à la masse passée (rupture de barrage, sable qui sédimente ; CPU au bit près, GPU) ;
  - chauffage tenu puis relâché ;
  - sorties ; reprise depuis un état enregistré au bit près ;
  - ligne de commande avec balayage ; protocoles d'exemple ;
  - composants : paramètres et valeurs calculées, erreurs situées (inclusions imbriquées ou circulaires, paramètre inconnu ou
    manquant, bloc à cheval sur deux fichiers), copie qui se relit seule ; zones et objets nommés ; les exemples refaits en
    composants redonnent les mêmes relevés qu'avant, au bit près ; un moteur posé deux fois tourne sur ses propres règles ;
  - mécanismes : engrenage aux rapports exacts, sans dent dans une autre ; roue libre sous un couple (ω = Γ t / I) ; pendule en
    formules (période à 2e-5 près) ; poulie et crémaillère sur un vilebrequin ; erreurs de lecture et de pose ;
  - GPU, mêmes échéances et résultats proches ;
  - fenêtre : trait de pinceau, ligne et aperçu identiques, rectangle et champ, expérience menée au bout avec une pause.

## 7. Limites et suites

- Composants : le texte est développé avant la lecture (des modèles, pas des objets isolés). Un composant ne voit que ses
  paramètres, mais ses zones nommées, ses variables, ses règles et ses colonnes s'ajoutent à celles du protocole : d'où les noms
  préfixés par `$NOM`. Les fichiers qu'il nomme (état, matériaux, champs) se cherchent depuis le dossier du protocole. Dans `$(…)`,
  les nombres s'écrivent en SI, sans unité.
- Blocs : `tant que`, `répéter n fois`, `si … sinon si … sinon` et les règles `quand` en bloc, fermés par `fin` (qui s'écrit aussi
  `fin tant que`, `fin répéter`, `fin si`, `fin quand`). Les répétitions (`toutes les T : <action>`) et les actions datées portent
  sur une action. Les valeurs calculées `{…}` vont dans les actions, les durées, les nombres de tours, les seuils, les repères et
  `soit`, pas dans les autres commandes (période d'une répétition, instant d'une action datée, départ, mesures). Au-delà du
  troisième tour d'une boucle ou de la troisième fois d'une règle, le journal se tait (les comptes sont notés à la fin).
- Son et vidéos : `micro` relève à chaque pas sur le CPU seulement (sur le GPU, `son` sur une mesure) ; `bord … absorbant` et
  `réglage theta` font passer la scène au CPU ; les vidéos sont en MP4 si ffmpeg est trouvé (PATH, winget, `FLUIDSIM_FFMPEG`), en
  GIF sinon.
- Une ligne de débit est horizontale ou verticale (elle suit les faces des mailles) ; un débit à travers une ligne oblique se
  mesure en ligne brisée, par plusieurs mesures.
- La commande `corps` pose des corps fixes, à mouvement imposé ou libres. Exemples : `experiences/piston.exp`,
  `experiences/vagues.exp`, `experiences/obstacles.exp`, `experiences/flotteurs.exp`, `experiences/clapet.exp`,
  `experiences/rebonds.exp`, `experiences/bille_chaude.exp`. Les corps libres rebondissent et frottent contre les bords du domaine,
  les solides et les autres corps (SOLID.md § 6.3) ; un corps posé reste à environ 0.3 maille de ce qui le porte (peau de contact).
  Deux corps de groupes de contact différents se traversent, mais restent dans le même plan pour le fluide : l'air pris entre eux
  se comprime ou s'échappe, un liquide ne passe que par les côtés — un bloc qui tombe à plat dans l'eau sur un bloc d'un autre
  groupe reste porté par la lame qu'il emprisonne, deux bras qui se croisent dans l'eau en chassent l'eau et sont très freinés.
  Chaque corps a une température, qui échange avec le fluide qui le borde (SOLID.md § 6.4) ; quand la couche limite est plus fine
  que la maille, l'échange prend une loi de paroi (corrélations du cylindre) : à 10 mailles par diamètre, 20 à 30 % sous la
  corrélation (4 à 6 fois avant le 2026-12-18). La traînée d'un corps n'est
  qu'approchée à 10 mailles par diamètre (disque à Re = 20 : −3 % fixe, −4 % tiré, SOLID.md § 8).
