# Fait

Ce que le simulateur sait faire, par thème : une ligne par chantier, dans l'ordre où ils ont été faits. Les validations chiffrées
sont dans MESURES.md, les défauts corrigés en route dans BUGFIXES.md, les lois dans PHYSICS.md, le détail dans les documents de
conception et l'historique git. Le monophasique (`src/simulation/mono/`), figé depuis le 2026-11-26, n'apparaît que dans la
première section.

## Solveur, numérique, performances

- Solveur Red-Black Gauss-Seidel, SOR ; sous-pas adaptatifs CFL ; advection semi-lagrangienne, upwind et MacCormack ; viscosité
  (faible) : le monophasique.
- Grille MAC ; solides immobiles ; température fluide & solide ; équation low-Mach pour les gaz, Tait pour les liquides ;
  diagnostics. (les deux solveurs)
- Multiphasique : interface PLIC conservative, pression implicite (Newton + PCG multigrille), tension de surface, advection MUSCL de
  la composition et de la température, quantité de mouvement conservative.
- Tension entre deux liquides (matériaux `huile_et_eau` : huile–eau 0.025 N/m) : décomposition des tensions de paire par milieu,
  ligne triple selon le triangle de Neumann ; saut de Laplace d'une goutte d'huile dans l'eau à 0.6 % ;
  `experiences/huile_sur_eau.exp`. CPU seulement.
- Filet de sécurité : pas refait à dt/4 (NaN, T aberrante, vitesses), pause au lieu de NaN ; chauffage au pinceau progressif.
- Fermeture : l'erreur de remplissage n'est plus corrigée deux fois (barrage réaliste, flammes justes).
- CPU parallèle (`mp_par.rs`) : résultat identique au bit près quel que soit le nombre de fils, réglage automatique du nombre de
  fils.
- GPU résident (f32) : tout ce que fait le CPU (sauf les corps rigides libres), accord pas à pas à l'arrondi f32 près ; un seul
  périphérique par processus (fuite de mémoire corrigée).
- Audit numérique (2026-12-09) et ses corrections (2026-12-10, AUDIT.md § 5), CPU et GPU : flux de masse et d'énergie cohérents aux
  fronts thermiques, flux des bords, courbure par fonctions de hauteur, force capillaire de l'état transporté, viscosité
  harmonique et déviatorique, chauffage visqueux, pesanteur aux interfaces, bords ouverts transparents au cisaillement, normales
  MYC ; fermeture cohérente avec e(T) ; garde-fous numériques comptés ; pression −22 à −38 % d'itérations, frottement préconditionné
  par multigrille, référence de pression du GPU recentrée.

## Changements d'état et chimie

- Ébullition, condensation, cavitation ; évaporation à la pression partielle (Dalton), diffusion propre à chaque espèce.
- Ébullition en film (Leidenfrost) : un liquide très chaud (lave, huile) dans l'eau s'entoure d'un film de vapeur dès que la
  température de contact dépasse T_MFB = 27/32 T_crit (546 K pour l'eau) ; la chaleur ne passe plus que par lui (Berenson et
  rayonnement, ≈ 300 W/(m²·K)). Goutte de lave dans l'eau : 1.3 bar au plus au lieu de 51. CPU et GPU.
- Dissolution des gaz dans les liquides (loi de Henry, matériaux `gaz_dissous` : CO2 dans l'eau) : interface à l'équilibre c =
  H(T) p_g, flux k_L (c_s − c) vers le liquide (diffusion et renouvellement de la surface), puis diffusion ; dégazage d'un liquide
  sursaturé par sa surface. Absorption par l'eau calme à 3 % de la théorie de la pénétration (maille de 0.05 mm) ;
  `experiences/bulle_co2.exp`. CPU seulement.
- Radicaux OH, H, O en option (matériaux `combustion_radicaux`) : dissociations réversibles à l'équilibre dans les gaz brûlés ;
  explosion H2–air fermée à l'équilibre à 0.1 K près (2891 K au lieu de 3070 K), flamme de méthane à 2219 K (référence 2226 K).
- Cinétique chimique : Arrhenius, ordres partiels, réactions réversibles vers l'équilibre (dissociation de CO2 / H2O) ;
  thermochimie (enthalpies de formation, entropies, cp(T) calé sur JANAF).
- Flammes et explosions : flamme épaissie (vitesse juste quelle que soit la maille), rayonnement des gaz chauds, outil « Allumer »,
  4 scénarios ; flammes justes au dt par défaut (S_L = 0.382 m/s).
- Une température par groupe de phases dans les cellules mixtes (échange implicite entre groupes, énergie conservée).

## Grains, poudres et feux (2026-11-22 → 24)

Voir GRANULAIRE.md.

- Grains : transport sans interface, chute (Ferguson–Church, Richardson–Zaki), échange thermique par leur surface ; portage GPU.
- Frottement (Drucker–Prager implicite) : le sable forme des tas ; avalanches, étagères, chaleur de frottement ; viscosité implicite
  (miel).
- Réactions de surface, charbon (CO, CO2, Boudouard), flamme de CO ; percolation (Ergun dans la projection) et grilles ; feu de
  charbon sur grille.
- Pyrolyse du bois et feu de bois ; houille ; rayonnement dans le tas ; braséro à grande flamme qui tient.
- Poudre noire : combustion sans air, tas qui fuse en fumée blanche.
- Solidification eau ↔ glace (méthode enthalpique, Stefan) ; surfusion et front de dendrites ; cire et lave.
- Fluidisation des lits de 1 mm et plus ; lits de grains fins perméables à deux pressions (fluide des pores, contacts).
- Jet de méthane dont la flamme tient à l'air libre (bords ouverts à pression hydrostatique, combustion au rythme du mélange).
- Lit fluidisé selon Ergun (2026-12-18) : exposant de Rowe juste, pas de dérive dans le squelette d'un lit qui percole ; au-delà
  de U_mf, la perte de charge vaut le poids du lit et le lit gonfle de 12 % à 1.3 U_mf (`lit_fluidise.exp`, `lit_eau.exp`).

## Corps rigides et mécanismes (2026-11-24 → 12-17)

Voir SOLID.md.

- Étude et architecture (domaine fictif à une vitesse, repli monolithique), choix validés le 2026-11-24.
- Étape 0 : corps rigides préparés (géométrie exacte, fractions de maille, contraintes, rendu), aucun résultat changé.
- Étape 1 : corps FIXES, l'eau les contourne sans y entrer ; commande `corps` et outil de la fenêtre d'expérience.
- Étape 2 : mouvement IMPOSÉ (vitesse, rotation, oscillation, pivot) : piston, palette, batteur à vagues.
- Étape 3 : corps LIBRES (axes bloqués, pivot, masse volumique propre), pression et corps résolus ensemble, force du fluide
  mesurable ; traînée des corps en mouvement corrigée (le fluide collé au corps comptait deux fois) ; mouvement intégré par
  saute-mouton à pas variable : un pendule libre ne perd que le travail de l'air, quel que soit le pas (2026-12-16).
- Étape 4 : contacts (bords, solides fixes, autres corps ; restitution et frottement ; peau de contact). Choc de deux corps libres
  amorti sur leur vitesse relative (2026-12-17) : restitution 0.799 pour 0.8 ; vitesses relevées à l'instant de la position.
- Étape 5, chaleur : une température par corps, échangée avec le fluide qui le borde (option `à T`, mesure `corps n température`).
- Étape 5, GPU : les corps FIXES se calculent sur le GPU (place du fluide, ouvertures des faces, glissement des faces coupées,
  chaleur des corps, force relue), accord CPU / GPU à l'arrondi f32 près (2026-12-16).
- Étape 5, GPU : les corps à mouvement IMPOSÉ et les corps menés aussi (découpage hybride : le CPU déplace les corps au milieu de
  chaque pas du GPU), même accord (2026-12-16) ; les corps libres, sur le CPU. Au milieu du pas, seule une bande de mailles
  autour des corps est relue et renvoyée (même état au bit près que tout relire, 2026-12-16).
- Outil « Corps » de la fenêtre d'expérience : corps fixes, à mouvement imposé (vitesse, rotation, oscillation) ou libres
  (masse volumique propre, rebond, frottement, axes bloqués), pivot au milieu d'un côté, température.
- Corps : lois en formules (variables t, x, y, vx, vy, ax, ay, angle, rotation, x0, y0) — `position | vitesse | accélération
  formule`, `angle | rotation formule` pour un mouvement imposé (Runge–Kutta 4), `force | couple formule` ajoutés à un corps libre
  (ressort, amortisseur, moteur).
- Corps : mesures `corps n fx | fy | couple contact | loi | total` (force des contacts, d'une loi en formule, ou bilan avec le
  poids : M a au pas près, vérifié à 2e-14) ; disque fixe immergé : Archimède à 4e-6 près ; disque posé au fond : le fond porte
  son poids moins la poussée à 0.3 % près.
- Corps : système bielle-manivelle `vilebrequin (x, y) rayon r bielle l …` (manivelle, bielle et piston menés par l'angle du
  vilebrequin, cylindre en option ; mené à vitesse imposée, ou libre sous les forces du fluide, les poids, un volant et un couple
  appliqué), mesures `vilebrequin n angle | tours | rotation | couple | puissance` ; exemple `experiences/moteur.exp` (moteur à
  air comprimé).
- Moteur à explosion : `experiences/moteur_explosion.exp`, cycle à deux temps idéalisé (échappement par une lumière, balayage au
  point mort bas, étincelle à 355° dans le mélange hydrogène–air comprimé ≈ 9 atm ; combustion jusqu'à ≈ 44 atm, 3000 K ; ≈ 615
  tr/min tenus par un frein de banc d'essai) ; un remplissage dans une maille à demi couverte par un corps laisse au corps sa
  place.
- Corps : mécanismes à un degré de liberté — `mécanisme "X"` (mené ou libre), roues `roue … sur "X" | engrène "R"` (dents en
  développante de cercle calées sur la roue d'en face, ou pales), pièces en formules de la rotation `pièce … sur "X" position "…"
  "…" angle "…"` (crémaillère, came, pendule) ; un vilebrequin est un mécanisme (ses roues tournent avec lui) ; relevés `mécanisme
  "X" …` ; exemples `engrenages.exp`, `moulin.exp` et `agitateur.exp` (composant `roue_a_aubes.exp`), `came.exp` (composant
  `excentrique.exp`) ; pendule en formules à 2e-5 près de sa période.
- Corps composés : formes ajoutées et retirées, `corps rect … moins disque … plus …` (plaque percée, anneau, équerre, roue à
  rayons — composant `roue_a_rayons.exp`), outil « Percer » de la fenêtre ; morceaux convexes disjoints, aire, centre et inertie
  exacts, l'eau d'un trou appuie sur son bord (SOLID.md § 8).
- Liaisons et ressorts entre corps libres (2026-12-16, SOLID.md § 8) : mécanismes à plusieurs degrés de liberté, boucles fermées
  comprises. `liaison articulation | glissière | pivot glissant | soudure | tige | engrenage | courroie | rapport entre X et Y …`
  (deux corps, ou un corps et le décor), `ressort | corde | amortisseur | ressort de torsion entre X et Y …` ; relevés
  `liaison "L" fx | fy | force | couple`, `ressort "R" longueur | angle | tension | couple | énergie`, `corps n fx liaisons`.
  Coordonnées maximales et multiplicateurs de Lagrange, chaque groupe de corps reliés résolu avec la pression comme un seul
  corps (masse ajoutée implicite), cible de vitesse prédictive (SHAKE) et positions ramenées sur les liaisons. Pendule sur une
  tige et double pendule à 0.1 % de leurs périodes exactes, quadrilatère articulé qui ne perd que le travail de l'air, masse sur
  un ressort à 0.04 %, décrément d'un ressort amorti à 1.5 %. Exemples `pendule_double.exp` (le chaos ; composant
  `maillon.exp`), `triple_pendule.exp` (dans l'eau), `suspension.exp` (voiture suspendue et voiture rigide ; composant
  `roue_suspendue.exp`), `volet.exp` (ressort de torsion dans un courant d'eau) ; état version 31. Contacts : une roue légère
  qui porte une caisse reste dans sa peau de contact (masse effective du groupe relié), une étagère d'une maille rend un corps
  par le dessus.
- Groupes de contact `corps … groupe 2 [et 3]` (aussi `vilebrequin`, `roue`, `pièce` ; 32 groupes, le 1 par défaut) : deux corps
  sans groupe commun se traversent, comme dans deux plans ; les bords et les solides les arrêtent toujours. Le fluide voit leur
  union : aire exacte des mailles où ils se recouvrent (inclusion–exclusion, à 1e-15 près), bord caché d'un corps dans un autre à
  la pression du fluide le plus proche et hors du bilan de volume. Un bloc du groupe 2 traverse un bloc posé au fond d'une cuve
  d'air fermée et se pose au sol, dans lui : masse d'air gardée à 1e-14 près, l'air se détend de la place rendue (pression
  × 0.9707, l'adiabatique 0.9706 ; l'isotherme 0.9789). Deux pendules lâchés à ±40° se croisent et remontent à 39.9° (de
  groupes différents) ou se heurtent vers 22° (du même groupe) ; exemple `experiences/pendules_croises.exp` (composant
  `pendule.exp`), outil de la fenêtre d'expérience (contour coloré par groupe) ; état version 26.
- Bilan de volume des mailles balayées par les corps (2026-12-03, SOLID.md § 8) : le fluide qui avance avec un corps passe chaque
  face avec lui, moins l'aire exacte du corps qui la traverse pendant le pas ; la projection tient la divergence du mélange fluide +
  corps. Disque tiré à Re = 20 : C_D 2.06 et 2.11 à 10 et 20 mailles par diamètre (2.68 et 1.61 avant ; Dennis & Chang 2.05) ;
  disque qui suit le courant sans force (−12 à +10 ½ρU²d avant) ; cuve fermée d'eau où coule un disque à ±1 kPa (±26 kPa) ; un
  bloc aligné sur la grille traverse à plat un bloc d'un autre groupe.
- Glissement des faces coupées au bord des corps (2026-12-04, SOLID.md § 8) : le fluide des faces au moins à moitié ouvertes garde
  son glissement par rapport au corps d'un pas à l'autre. Masse ajoutée d'un disque lâché dans l'eau stable, 0.95 à 1.02 après le
  premier pas (elle croissait jusqu'à 1.15 au 40e) ; disque fixe à Re = 20 et 40 : C_D 1.99 et 1.51 (1.89 et 1.42 avant ; Dennis &
  Chang 2.05 et 1.52).
- Commandes des liaisons (2026-12-17, SOLID.md § 8) : moteur à vitesse imposée (rotation ou vérin de glissière, exact au 1e-9),
  couple ou force imposés, frottement sec collé-glissé (tient exactement sous f), butées et course (ressort unilatéral réglé sur
  le pas, rebond choisi), rupture au-delà d'une force et `défaire liaison` (aussi dans une règle) ; exemple `trebuchet.exp`.
- Loi de paroi de l'échange de chaleur des corps (2026-12-18) : quand la couche limite est plus fine qu'une demi-maille,
  corrélations du cylindre (Churchill–Chu, Churchill–Bernstein) ; disque chaud dans l'eau, h ≈ 1000 W/(m²·K) au lieu de 250 à
  10 mailles par diamètre ; CPU et GPU.

## Bords et cellules spéciales

Lois : PHYSICS.md §§ 3 et 9.

- Téléporteur réparé, destination de taille réglable, sources groupées (CPU et GPU).
- Bords : `bord … sortie (vx, vy)`, sortie à vitesse imposée (pompe, vidange ; débit ρ v L exact, CPU et GPU).
- Cellules spéciales : `vanne <zone> fermée | ouverte [f | n %]`, vanne à guillotine (faces fermées sur la part fermée, fluide
  gardé ; CPU et GPU), à ouvrir et fermer par des actions répétées.
- Cellules spéciales : `pompe <zone> (vx, vy)` (ou `compresseur`), débit volumique fixé à travers la zone (vitesse imposée sur ses
  faces) ; en aval fermé, le gaz se comprime (CPU et GPU).
- Cellules spéciales : `téléporteur <zone> vers (x, y) [v] [rayon r]` en protocole ; vanne, pompe, accélérateur et téléporteur
  (destination choisie d'un clic) posables dans la fenêtre d'expérience, vanne et pompe dans la fenêtre multiphasique.
- Cellules spéciales : couche éponge `éponge <zone> [temps τ] [vers (vx, vy)] [uniforme]` (bord absorbant : vitesse ramenée vers le
  repos par −σ (u − u_cible), implicite, σ en rampe depuis l'entrée de la zone jusqu'à 1/τ au fond ; l'eau au repos le reste, à
  1e-7 m/s près) : les vagues d'une bosse d'eau reviennent d'une éponge de 0.5 m avec un quart de la hauteur que renvoie un mur,
  un dixième sur 1 m ; exemple `experiences/plage.exp` (bassin à houle et sa plage) ; CPU et GPU, au pinceau dans les deux fenêtres.
- Bords : parois adhérentes et mobiles `bord … mur adhérent | mur mobile (vx, vy)` (non-glissement à la vitesse de la paroi, en
  viscosité explicite et implicite, CPU et GPU ; les grains y adhèrent aussi à sa vitesse) : canal fermé à couvercle mobile (profil
  exact à 0.7 % de U), Poiseuille (0.4 %), cavité entraînée à Re = 100 (solutions de référence à 2 % près en 40 × 40, 0.6 % en
  80 × 80) ; exemple `experiences/cavite.exp` ; case « Murs adhérents » de la fenêtre multiphasique.
- Solides : surfaces adhérentes et mobiles `solide … adhérent | mobile (vx, vy) | rotation ω [autour de (x, y)]` (non-glissement
  le long des parois en mailles et à leurs coins saillants, viscosité explicite et implicite, CPU et GPU ; frottement compté par
  `force x | y sur <zone>`) : Poiseuille entre deux rangées solides (0.4 %, frottement de paroi à 0.4 %), tapis (0.7 %) ; allée de
  Kármán derrière un cylindre en mailles à Re = 100 (Strouhal 0.175 pour 0.164) ; option des outils « Solide » des deux fenêtres.
- Solides lisses (bords coupés) `solide <disque | rect | polygone> … lisse` : le solide garde sa forme exacte et non l'escalier de ses mailles
  — frontière immergée par forçage direct (Fadlun et al. 2000, `mp_ib.rs`) : non-glissement à la vraie paroi, à la vitesse de sa
  surface (immobile, qui glisse, qui tourne). Une paroi qui coupe ses mailles en leur milieu reste à sa place (canal : 1.85 % de U,
  4.6 % en escalier) ; allée de Kármán à Re = 100 au bon rythme (Strouhal 0.168 pour 0.164, portance ± 0.33), exemple
  `experiences/karman.exp` ; enregistré avec la scène (état version 24) ; CPU seulement (le GPU passe la main au CPU). La mesure
  `force x | y sur <zone>` compte la contrainte visqueuse normale (elle manquait : BUGFIXES.md) et la force du forçage ; elle suit
  le bilan de quantité de mouvement d'une boîte qui entoure l'obstacle à 1–3 % près. Polygones (2026-12-17) : zone
  `polygone (x1, y1) (x2, y2) (x3, y3) …` pour tous les outils, et solide lisse de 16 sommets au plus (rampe, coin) ; le choc
  oblique d'un dièdre à Mach 3 y gagne (p₂ +2.3 %, +3.7 % en corps) ; état version 36.
- Cellules spéciales : clapet anti-retour `clapet <zone> vers <sens> [seuil Δp]` (faces ouvertes dans un seul sens ; ouverture au
  seuil, poids du fluide déduit ; fermeture anticipée quand une contre-pression inverserait l'écoulement, filet après la
  projection) : rien ne repasse (ballottement d'une rupture de barrage pompé à 87 % d'un côté), une chambre gonflée à 18 kPa
  garde sa pression quand la pompe s'arrête (sans clapet, elle retombe à 0 en quelques ms), un clapet de 10 kPa s'ouvre vers
  10.8 kPa ; CPU et GPU, enregistré avec la scène et l'état (version 25), au pinceau dans les deux fenêtres.
- Protocoles : `ventilateur <zone> (vx, vy) pression Δp₀` (2026-12-04) : saut de pression Δp₀ (1 − u/U) à travers la zone, le
  débit s'ajuste au circuit (`MpEffect::Fan` : force explicite, exacte en régime établi, pas borné à 1/σ ; CPU et GPU) ;
  `experiences/ventilateur.exp`.
- Protocoles : `évent <zone> [p]` (2026-12-04) : mailles ouvertes sur le dehors au milieu du domaine, comme un bord ouvert
  (cheminée, prise d'air) ; à la pression du dehors à leur hauteur par défaut (`MpEffect::Vent` : mailles épinglées au fluide
  ambiant, pression totale du dehors pour le fluide qui en sort, faces hors de l'advection ; CPU et GPU) ;
  `experiences/cheminee.exp` (tirage d'une cheminée, égal à la perte d'entrée plus l'accélération à 0.4 % près).
- Protocoles : `chauffer <zone> à P W/m3` (2026-12-06) : chauffe-fluide, puissance imposée au fluide de la zone
  (`MpEffect::FluidHeater`, partagée entre les fluides au prorata de leur capacité calorifique ; CPU et GPU) ; seuil de
  Rayleigh–Bénard à flux imposé retrouvé à 0.4 % près ; `experiences/rayleigh_benard.exp`.
- Protocoles : `membrane <zone> [trous d] [ouverte f]` (2026-12-07) : membrane sélective, grille que le gaz seul traverse
  (`MpEffect::Membrane` : conductance de Darcy × part de gaz de la maille amont, seul le gaz transporté ; CPU et GPU) ; débit
  d'Ergun à 1e-3, colonne d'eau gardée à 1e-6 ; `experiences/flacon_respirant.exp`. La grille filtre déjà les poudres.
- Émetteurs : des SOURCES, qui ajoutent du fluide sans jamais en avaler (2026-12-10). Buse (avec une vitesse) : fluide créé à la
  pression du lieu. Réserve (sans vitesse) : à sa pression, `émetteur <zone> "fluide" à p` (celle du lieu sans p), ses faces en
  clapets vers le dehors ; une boîte fermée monte jusqu'à p. Pression des fluides dans les protocoles : `remplir … à p` (p en haut
  de la zone, le poids du fluide en dessous). CPU et GPU ; état version 28.

## Protocoles d'expérience

Voir EXPERIENCES.md.

- Fenêtre d'expérience, protocoles reproductibles `.exp`, ligne de commande `phasme experience` (2026-11-24, voir
  EXPERIENCES.md) : actions à l'heure pile, mesures sans effet sur le résultat, CPU reproductible au bit près, balayages, champs de
  valeurs (CSV, PNG, formules), exemples dans `experiences/`.
- Protocoles : `simuler jusqu'à ce que <relevé> < <seuil> [et | ou …] [au plus d]` (condition d'arrêt sur une ou plusieurs
  mesures reliées par « et » ou par « ou », CPU et GPU).
- Protocoles : sondes interpolées (`T en (x, y)` interpole entre les centres des mailles voisines, les vitesses entre les faces ; au
  centre d'une maille, sa valeur).
- Protocoles : `débit [massique] ["fluide"] à travers ligne (x1, y1) (x2, y2)` ; le solveur compte, par phase, ce qui passe par les
  faces suivies (transport PLIC, chute des grains, percolation, fluide chassé par un corps ; CPU et GPU) : le débit intégré redonne
  exactement la masse passée.
- Protocoles : `toutes les T [à partir de t0] [jusqu'à t1] : <action>`, action répétée en parallèle du déroulement, à l'heure
  pile (vanne, impulsions de chauffage) ; un bord qui redevient un mur arrête tout de suite l'écoulement de ses faces.
- Protocoles et fenêtre : action datée `à t : <action>` ; un geste fait pendant une expérience (en cours ou en pause) est fait tout
  de suite et inscrit ainsi, rejoué à l'heure pile.
- Les solides immobiles subissent des forces : mesure `force x | y sur <zone>` (force du fluide sur les mailles solides ; un corps
  fixe la mesurait déjà).
- Protocoles : `sauver image "nom" [affichage]` (image PNG d'un champ dans le dossier des résultats) et `images toutes les d
  [affichage]` (série d'images pour une animation).
- Protocoles : règles `quand <condition> : <action>` (faite chaque fois que la condition devient vraie, relevée après chaque pas ;
  aussi `pause`) : soupape de sécurité (`experiences/soupape.exp` : pression tenue entre 102.2 et 104.1 kPa, au lieu de monter de
  49 kPa/s), thermostat tout ou rien. CPU et GPU au même pas : le GPU relève pas à pas près d'un seuil (tendance prise aussi depuis
  le relevé le plus éloigné, qu'une sonde qui oscille ne trompe pas) et après chaque action ; les conditions d'arrêt en profitent.
- Protocoles : boucles `tant que <condition> [au plus d]` … `fin` (imbriquées ; le corps doit faire avancer le temps, une boucle
  qui tourne sans que le temps avance arrête l'expérience), `attendre <durée> | jusqu'à <t> | [que] <condition> [au plus d]`,
  relevé `temps` ; une règle ou une répétition écrite dans une boucle n'est posée qu'une fois ; exemple `experiences/bachees.exp`
  (vidange par bâchées).
- Protocoles : `répéter n fois … fin`, `si <condition> … sinon si … sinon … fin`, règles `quand <condition> … fin` en bloc (ses
  lignes, attentes comprises, se déroulent en parallèle du protocole chaque fois que la condition devient vraie ; une suite à la
  fois par règle) ; exemple `experiences/chasse.exp` (chasse d'eau automatique) ; journal muet au-delà du troisième tour.
- Protocoles : conditions avec parenthèses (« et » et « ou » mêlés : `(A et B) ou C`) ; variables `soit <nom> = <relevé |
  nombre | "formule">` (relevés, seuils recalculés à chaque relevé, colonnes de mesure, repères `{nom}`) ; exemple
  `experiences/compteur.exp` (rebonds comptés par une règle).
- Protocoles : valeurs calculées `{formule}` (en t et en variables) à la place d'un nombre — dans les actions (relues chaque fois
  qu'elles sont faites, aussi dans une règle ou une répétition), les durées, le nombre de tours de `répéter`, les seuils, `soit` et
  les repères ; exemple `experiences/rampe.exp` (chauffe par paliers calculés).
- Protocoles : composants réutilisables — `inclure "fichier.exp" avec NOM = valeur, …` (inclusions imbriquées), `paramètre NOM =
  valeur`, valeurs `$NOM` et `$(expression)` remplacées à la lecture (aussi dans le protocole, et par un balayage) ; erreurs et
  journal situés dans le composant ; copie développée dans les résultats ; zones nommées `zone "nom" = …` ; corps et vilebrequins
  nommés (`nom "X"`, relevés `corps "X" y`, `vilebrequin "X" angle`) ; `mesurer : …` sans période. Composants
  `experiences/composants/` (cylindre, moteur à deux temps, moteur à air, réservoir, soupape, chauffe par paliers) : les exemples
  refaits avec eux (mêmes relevés au bit près), un moteur posé deux fois (`deux_moteurs.exp`), un balayage passé à un composant
  (`avance.exp`).
- Protocoles : régulateur PI `réguler <relevé> à <consigne> par u gain K [intégrale Tᵢ] [entre a et b] [départ u₀] [toutes les T]
  [jusqu'à t1] [: <action>]` (commande u = u₀ + K (e + ∫e dt / Tᵢ) bornée, intégration conditionnelle contre l'emballement,
  consigne variable) et actionneur `chauffage <zone> P W/m³` (puissance des solides chauffants, température gardée) : plaque
  chauffante tenue à 0.002 K de sa consigne avec la puissance que demande la conduction (à 0.02 % près ; le proportionnel seul
  garde 1.65 K d'écart), chauffage coupé à la mise à jour qui suit une consigne abaissée après 3 s de saturation ; pression d'une
  cuve tenue par une pompe réversible, CPU et GPU d'accord à quelques Pa près, exemple `experiences/pression_reglee.exp` (composant
  `compresseur_regle.exp` : la pompe compense un consommateur sans écart restant).
- Protocoles : `vidéo "nom" <dt> [affichage] [zones] [cellules spéciales]` (2026-12-04 ; MP4 par ffmpeg le 2026-12-17, GIF à
  défaut ou par `"nom.gif"`) : GIF animé, une image tous les dt de
  temps simulé lue à 25 images/s, plusieurs vidéos à la fois, zones et contours des corps tracés, sans effet sur le calcul
  (`mp_video.rs`). Bandeau de légende sous l'image (2026-12-04) : temps simulé, grandeur affichée et barre de couleurs avec
  ses bornes et son unité, couleurs exactes (`sans légende` l'enlève).
- Protocoles : deux mesures du même nom refusées, avec la ligne de l'autre (2026-12-04), comme deux vidéos du même nom.
- Protocoles : mesure `front "fluide" [vers droite | gauche | haut | bas] [dans <zone>]` (2026-12-04) : point le plus avancé
  de la ligne α = ½ d'un fluide, interpolé dans la maille ; rupture de barrage de Martin & Moyce (1952) dans
  `experiences/martin_moyce.exp`, comparée à l'expérience dans MESURES.md.
- Protocoles : `réglage <nom> = <valeur>` (2026-12-17) : les 39 réglages du solveur, au départ ou en cours de route (action datée,
  règle, valeur calculée) — nombres de Courant de l'écoulement, des flammes, des corps libres, des grains, capillaire et de refus,
  pas par période d'un ressort, pas maximal, limite de vitesse, tolérance et itérations de la pression, lois actives, transport,
  flammes, ébullition, chauffage. Une table (`mp_settings.rs`) donne nom, unité, bornes, CPU ou GPU et champ du solveur ; la
  fenêtre multiphasique en fait sa section « Tous les réglages » (et copie en lignes `réglage` ceux qui diffèrent des défauts).
  Nom inconnu, valeur hors bornes refusés à la lecture ; `réglages.exp`, dans les résultats, donne tous les réglages du premier
  `simuler` et se relit. Les Courant des corps libres et des grains et les pas par période d'un ressort, jusque-là des constantes,
  sont devenus des réglages ; l'énergie cinétique du schéma (`chaleur_cinétique`) est gardée dans les états enregistrés.
- Borne acoustique du pas, en option (`réglage cfl_acoustique = C`, 2026-12-17, FORLATER.md S2) : (u_max + c_max) dt/dx ≤ C,
  CPU et GPU, la vitesse du son du schéma tirée de κ_eff de la projection. Les tubes à choc de Sod, Lax et Mach 3 suivent leur
  solution exacte (plateaux à 0.04 % près, chocs à moins d'une maille, MESURES.md).
- Chocs forts et bords supersoniques (2026-12-17, FORLATER.md S3 et S4), CPU et GPU : bornes de température réglables
  (`température_min`, `température_max`) ; avec la borne acoustique, un écrêtage du travail de pression hors d'une maille presque
  vide refait le pas (une compression qu'un pas ne résout pas) ; entrée supersonique (`bord … entrée (vx, vy) à T à p` : tout
  l'état entrant imposé) et sortie libre (`bord … sortie libre` : rien d'imposé). Choc réfléchi de Mach 10 à 0.3 % de
  Rankine–Hugoniot (6000 K derrière le choc), problème « 1-2-3 » à 1.4 % (L1) — 0.07 % et 0.5 % avec la pression aux faces.
- Validations 2D des écoulements rapides (2026-12-17, FORLATER.md S5) : composant `soufflerie_supersonique.exp` ; choc oblique
  d'un dièdre (β à 1° de θ–β–M à 3.125 mm, premier ordre), marche à Mach 3 de Woodward & Colella (pression d'arrêt à −2.6 %),
  tuyère de Laval plane (débit bloqué, Mach de sortie 2.19 extrapolé pour 2.20), jet plan sous-détendu (exemple).
- Acoustique (2026-12-17, FORLATER.md A1 à A5), CPU : schéma θ du couple transport–pression (`réglage theta`, 1 par défaut :
  à θ = ½ une onde stationnaire garde 1.00000 de son amplitude par période, à 0.51, Crank–Nicolson décalé, elle perd 0.2 % à 200 pas par période contre 9 %
  à θ = 1) ; bord ouvert non réfléchissant (`bord … absorbant` : impédance ρ c, 1.5 % d'une impulsion revient) ; `son "colonne"`
  (spectre, niveau en dB SPL, fichier WAV d'une sonde, `mp_sound.rs`) et `micro (x, y)` (la pression relevée à chaque pas : le
  son de la simulation en WAV) ; son dans l'eau à la célérité de Tait (741.48 Hz pour 741.48) ; résonateur de Helmholtz plan
  (`experiences/resonateur_helmholtz.exp` : 315.7 Hz, correction d'extrémité d'une largeur de col de chaque côté) ; grille chaude
  sous-maille `grille chaude <zone> à T [fils d] [écart e]` (loi de King, retard thermique des fils ; `experiences/tube_rijke.exp`,
  tube qui tire mais reste muet en 2D) ; viscosité de mélange qui ne laisse pas une trace dominer (loi des émulsions de Taylor).
- Pression reconstruite aux faces (2026-12-17, FORLATER.md S5 b), CPU et GPU, `réglage pression_aux_faces` (oui par défaut) : la
  masse volumique transportée est celle de l'état de face, ρ(p_f, T_f), p_f reconstruite comme T_f (van Leer) ; problème
  « 1-2-3 » à 0.5 % en L1 (1.4 % avant), choc réfléchi de Mach 10 à 0.07 % de Rankine–Hugoniot (0.3 %).

- Vingt et une expériences et quatre composants de plus (2026-12-18) : lit de grains sur une grille, plaque chauffante,
  flotteur, cloison percée ; lits fluidisés, filtre à sable, casserole, panaches, flotteurs, houle, vidange de Torricelli,
  Rayleigh–Taylor, goutte, bulle, Kelvin–Helmholtz, marche descendante, conduction, pendules dans l'air et l'eau, plan incliné,
  balance instable, chute dans l'huile, sablier, jet parabolique, vases communicants (EXPERIENCES.md).

## Interface, matériaux, état

- Fenêtre multiphasique : toutes les fonctionnalités de l'ancienne fenêtre monophasique (cellules spéciales, solides chauffants /
  isothermes, bords en direct, raccourcis, scènes), panneaux rabattables.
- Matériaux solides, liquides et gazeux ajoutables et personnalisables (défauts supprimables et restaurables), miscibilité par
  paire, export/import JSON ; mélanges nommés (air sec, prémélanges) comme pinceaux et fluide ambiant.
- Sauvegarde de l'ÉTAT COMPLET (`mp_state`) : exacte au bit près, versionnée ; « Géométrie seule » garde l'ancien format JSON.
- Affichage « Vorticité » (rotationnel ∂v/∂x − ∂u/∂y rapporté à son maximum), dans les fenêtres, les images et les séries d'images
  des protocoles ; CPU et GPU.

## Documentation et organisation (2026-11-26 ; 2026-12-17)

- Documentation élaguée le 2026-12-17 : journaux et analyses d'étapes faites (SOLID.md § 8, AUDIT.md, anciennes corrections de
  BUGFIXES.md, feuille de route générique de FORLATER.md) ramenés à leur résultat, le détail dans l'historique git.
- TODO trié et élagué ; MESURES.md (la simulation face aux références) et BUGFIXES.md (défauts connus et corrigés) ; documents
  rangés dans `docs/` ; README refait.
- Code rangé en deux dossiers : `src/simulation/mono/` (monophasique) et `src/simulation/multi/` (multiphasique), lois de propriétés
  communes dans `src/simulation/materials.rs` ; anciens fichiers WGSL et `build_wgsl.py`, inutilisés depuis le 2026-11-19, retirés.
- Fenêtre monophasique retirée (elle ne sert plus) : l'écran de départ lance le multiphasique ; le solveur monophasique reste pour
  ses essais.
