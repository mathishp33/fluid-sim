# TODO — Simulation de fluide en Rust

Tous les points portent sur le solveur multiphasique : le monophasique n'est plus suivi depuis le 2026-11-26, il reste tel quel.
Mis à jour le 2026-12-11. Ce qui est fait : FEATURES.md.
À lire avec : PHYSICS.md (les lois de la simulation et l'architecture du solveur), MESURES.md (la simulation face aux références),
BUGFIXES.md (défauts connus et corrigés), et les documents de conception SOLID.md (solides mobiles), GRANULAIRE.md (grains),
MULTIPHASE.md (solveur), EXPERIENCES.md (protocoles).

---

## 1. Prioritaire

### Bords du domaine
- Bords périodiques : les bords sont écrits en dur dans une quinzaine de modules du CPU et dans les noyaux du GPU, sans couche
  fantôme ; il faut une fonction de voisinage partagée par tous (étendue relevée dans BUGFIXES.md). La sortie convective a été
  essayée et écartée (mesures, BUGFIXES.md). Existent : mur glissant, adhérent ou mobile, bord ouvert à pression imposée
  (hydrostatique de l'ambiant), entrées et sorties à vitesse imposée ; une couche éponge (cellules spéciales) absorbe les ondes.

### Solides mobiles (voir SOLID.md ; étapes 0 à 4 et chaleur faites)
- Une physique des corps meilleure, suites du bilan de volume des mailles balayées (2026-12-03) et du glissement des faces
  coupées (2026-12-04, SOLID.md § 8 : disque fixe à Re = 20 à C_D 1.99 pour 2.05, disque tiré à 1.96, masse ajoutée d'un disque
  lâché stable d'un pas à l'autre) : le disque libre sédimente 3.7 % trop vite (traînée 1.91 d'après sa vitesse) — piste : le
  frottement près du bord, ou les faces surtout couvertes, qui gardent le non-glissement étalé sur une maille ; la masse ajoutée
  du premier pas, 0.91 pour 1 (la force prend la pression de la maille voisine, une demi-maille au-delà du bord). La prolonger
  jusqu'au bord (essai du 2026-12-04, écarté, SOLID.md § 8) donne 1.04 au premier pas et une traînée plus juste (C_D 2.02,
  sédimentation à +2.0 %), mais découvre la croissance apparente du corps aux pas suivants (C_a 1.08 à 1.15 au lieu de 0.95 à
  0.99) : les deux sont à reprendre ensemble, avec les faces surtout couvertes ; à grands pas, écart de température entre les
  rangées du gaz qu'un piston comprime (537 et 569 K).
- GPU : les scènes avec des corps se calculent sur le CPU. Porter fractions et ouvertures des faces, couplage monolithique
  pression–corps, fluide balayé, contacts et chaleur des corps (fin de l'étape 5) ; accord CPU / GPU.
- Convection naturelle autour d'un corps sous-résolue à 10 mailles par diamètre (h ≈ 250 W/(m²·K) pour ≈ 1400 selon
  Churchill–Chu) : mesurer à 20 mailles, revoir les ouvertures prudentes des faces pour le fluide chauffé au contact.
- Rebond dans un liquide selon le nombre de Stokes (Gondret et al. 2002) : à mesurer ; le film entre deux surfaces n'est pas
  résolu (pas de lubrification).
- Grains : leur sédimentation ignore les corps (la fermeture les pousse hors du corps, mais ils n'y voient pas une paroi).
- Groupes de contact (faits, SOLID.md § 8), suites : la chaleur entre deux corps qui se recouvrent ; la lame de liquide prise
  entre deux corps qui se traversent à plat — un bloc qui tombe dans l'eau sur un bloc d'un autre groupe s'arrête dessus, le
  liquide ne s'échappe que par les côtés (dans l'air, il le traverse) ; l'engrenage composé (deux roues sur un même axe, dont le
  fluide voit maintenant l'union) est à essayer.
- Pendules articulés (double, triple pendule) : il manque les mécanismes à plusieurs degrés de liberté. Aujourd'hui un
  mécanisme a un seul angle θ (pendule simple : période à 2e-5 près, SOLID.md § 8) et un corps libre ne tourne qu'autour d'un point
  fixe (`pivot (x, y)`). À faire : des angles θ1 … θn ; une articulation entre deux pièces (le bras i tourne autour d'un point du
  bras i − 1 : `pièce rect … articulée sur "P.bras1" en (x, y)`) ; les équations de Lagrange M(θ) θ̈ + termes de Coriolis = Q, de
  matrice de masse n × n (aujourd'hui l'inertie ramenée à l'arbre, un nombre) ; pas de contact entre deux bras à leur charnière
  (groupes de contact, faits). À comprendre d'abord : un pendule libre sur un pivot dans l'air ne garde pas son amplitude (bras
  d'acier de 12 × 1 cm, maille de 1 cm, lâché à 40°) — il remonte à 40.7° puis 41.8° au bout de deux périodes à pas de 2.5 ms,
  mais redescend à 39.5° puis 38.2° à pas de 1 ms ; bilan d'énergie du couplage d'un corps libre sur un pivot. Couplage au
  fluide explicite comme aujourd'hui (forces de la dernière projection) : un bras léger dans
  l'eau demandera peut-être le couplage monolithique des corps libres (masse ajoutée). Validation : petites oscillations d'un
  double pendule aux deux fréquences propres (ω² = (2 ± √2) g/l pour deux masses égales au bout de bras égaux), énergie presque
  gardée dans l'air ; triple pendule chaotique (deux départs écartés de 1e-6 rad qui divergent) ; amorti dans l'eau. Exemple
  `experiences/triple_pendule.exp`.
- Plus tard : bloc de glace qui fond, bûche qui brûle, autres liaisons (glissière entre deux corps, câble), butées, ressorts,
  température non uniforme dans un corps (nombre de Biot élevé).

### Poudres, grains et feux (voir GRANULAIRE.md)
- Lit fluidisé trop agité : au-delà de la vitesse minimale de fluidisation (juste, voir MESURES.md), le lit gonfle trop (×2 au lieu
  de ~×1.2), s'agite trop (4–6 m/s, même à 1.11 U_mf) et sa perte de charge dépasse son poids de 2 à 3× ; dans une colonne étroite
  il monte en bouchons qui sortent par le haut. Une seule vitesse par cellule : les paquets denses décollés de leur appui, étanches
  (perméables, la percolation y laissait le mélange se resserrer sans limite), sont poussés comme des pistons. Essayés sans effet
  notable : place des receveuses de la sédimentation comptée sur le bilan des cellules (un paquet décollé « pleut » d'un bloc),
  viscosité de la phase dense fluidisée jusqu'à 2 Pa·s. Il faut un modèle à deux vitesses (gaz et grains, traînée entre les deux),
  gros chantier.
- Solidification : une seule température de fusion (pas d'intervalle liquidus–solidus : lave, cire) ; scénario « coulée de
  lave dans la mer » toujours écarté : le film de vapeur existe (2026-12-11), mais les traces de lave chauffées par la viscosité
  (voir « Robustesse ») font des jets ; la neige fondante d'une eau
  surfondue est faite de cristaux libres (pas de réseau de dendrites soudé : elle flotte et s'étale en courant de gravité, le front
  court deux fois plus vite le long de la surface) ; les liquides ne rayonnent pas (une lave à l'air refroidit bien trop lentement).
- Allumer une charge FROIDE : le rayonnement du tas chauffe vite du bois (ou de la houille) froid posé sur les braises (1000 K au
  contact en 4 s), mais dans le braséro ouvert, sans cheminée, le tirage est trop faible : une grosse charge étouffe les braises (O2
  du tas à 1 %, braises à 1250 K en 14 s) avant que ses gaz ne s'enflamment ; les scénarios partent donc d'un feu établi. Pistes :
  cheminée au-dessus du foyer (tirage), charge plus petite ou petit bois (morceaux de 5 mm : τ = 4 s au lieu de 66), séchage du
  bois.
- Poches de combustible et d'air qui s'enflamment d'un coup dans une maille (braséro, feu de bois : pointes de 3000–3600 K,
  ponctuelles) : le mélange froid hors de la flamme garde la cinétique globale ; il faudrait l'allumer progressivement (flamme
  épaissie dans la poche) plutôt que d'un bloc.
- Poudre noire : délai d'allumage d'un grain baigné de gaz chaud (aujourd'hui immédiat dès que le fluide dépasse 580 K ; vraie
  surface chauffée en ~1 ms à quelques dizaines de ms selon l'écoulement, nombre de Nusselt fonction de la vitesse) ; poudre dans un
  canon (charge confinée, jet à la bouche).
- Lits perméables à deux pressions : σ' résolue deux fois par pas (avant le frottement, puis après la première itération de
  Newton) ; seuil de perméabilité K/μ ≥ 5e-7 m²/(Pa·s) (sable de 0.1 mm et plus dans l'air, de 0.6 mm et plus dans l'eau) ; plus de
  dilatation d'un squelette tassé au-delà de α_max (le frottement l'empêchait et σ' s'accumulait) — à surveiller sur de longues
  durées.
- Réactions avec les solides : un solide (paroi, obstacle) qui brûle, fond ou se consume (bois, métal) ; aujourd'hui seules les
  phases granulaires réagissent.

### Robustesse : contacts très chauds ↔ froids
- Traces très visqueuses chauffées par la viscosité : μ de la maille = Σ α_k μ_k et Φ = μ |D|² partagée au prorata de α_k μ_k ;
  une trace de lave (α = 2e-6) rend une maille d'air 750 fois plus visqueuse et prend presque toute sa chaleur visqueuse (traces à
  3907 K, jets à 35 m/s, `hot_drop_into_water_diag`). Remède : une viscosité de mélange qui ne laisse pas une phase dispersée
  dominer (Einstein : μ_air (1 + 2.5 α)) ; il touche toutes les mailles mixtes, à mesurer avec soin. C'est ce qui bloque la coulée
  de lave dans la mer.
- Ébullition en FILM (Leidenfrost) : faite dans une maille (2026-12-11, BUGFIXES.md). Reste entre mailles voisines (conduction
  harmonique, ≈ 460 W/(m²·K) à 2 mm, du même ordre que h_FB), et contre un corps rigide ou une paroi chaude.
- Échange de chaleur entre groupes d'une cellule mixte : conduction de part et d'autre d'une interface supposée PLANE dans la
  cellule (G = λ·2k/(α·dx²)). Pour des gouttes / bulles dispersées sous la maille, l'aire d'échange est sous-estimée : modèle d'aire
  interfaciale + corrélations (Ranz–Marshall ; c'est déjà le cas des grains : échange par leur surface, Nu = 2). λ est réglable dans
  la fenêtre (curseur « Échange de chaleur entre phases », case « Une seule température par cellule » = ancien modèle).
- Couplage du pas χ = max_g a_g/(1 + a_g) (heuristique) : une petite phase non négligeable (eau à α ~ 1e-4 dans du gaz) fait
  traiter toute la cellule « à une température » (fermeture, travail de pression, chaleur latente) ; seules les traces (< 1e-9 de la
  capacité de la cellule) sont exclues. À remplacer par un couplage par paire de groupes.
- Vapeur « verrouillée » sur son liquide (couplage parfait) dès qu'elle fait plus de 50 % de la masse de son groupe : seuil
  arbitraire, à remplacer par une conductance d'interface vapeur ↔ liquide (évaporation / condensation à l'interface).
- Contact liquide ↔ liquide (huile / eau, liquides non miscibles) maintenant hors équilibre aussi : à valider sur une expérience
  (temps de mise en équilibre d'une couche d'huile chaude sur l'eau).
- Les poches de gaz très détendues (quelques centaines de Pa) refroidissent par détente jusqu'au plancher de 60 K : physique dans
  le modèle, mais c'est la conduction des voisines qui devrait les réchauffer plus vite.

### Performances (GPU et CPU)
- **GPU : fusionner des noyaux** — mesuré sur une vraie carte (AMD Radeon intégrée, Vulkan ; `cargo test --release
  gpu_speed_benchmark -- --ignored --nocapture`) : le GPU va jusqu'à 19× plus vite que le CPU f64 en 320 × 240, 8× en 80 × 60,
  autant que lui sur une petite explosion H₂-air (MESURES.md § 7). Mais les
  petites grilles sont limitées par le COÛT DE LANCEMENT (~15–20 µs par noyau, 285 à 1446 noyaux par pas) : ×16 cellules de 80×60 à
  320×240 ne donne que ×4–7 en temps. La relecture de contrôle par pas coûte peu (séries de 8 ≈ pas à pas, sauf l'explosion H₂).
  Gains à chercher : moins de noyaux par pas (fusion, moins d'itérations Newton / PCG / sous-pas lancées une à une), pas des noyaux
  plus rapides. À remesurer sur une carte dédiée (NVIDIA / AMD), et avec des grains (le frottement implicite et la percolation
  ajoutent des noyaux à chaque pas).
- Suite de tests : environ 20 min sur la machine de développement libre (338 essais le 2026-12-11, exécutable de test en
  release, le monophasique écarté : `--skip simulation::mono` ; jusqu'à 70 min la nuit, mémoire juste). Les comparaisons GPU
  calculent leur référence CPU sans tenir de jeton GPU. Le plus long : feu de charbon (référence CPU 84 s + GPU 49 s sur 1 s
  simulée), puis feu de bois, gel et fonte, colonne de sable, sable sur étagère (35 à 55 s chacun). La raccourcir encore : durées
  ou grilles plus courtes pour ceux-là, ou série rapide séparée des longues.
- GPU : contournements de bogues de lavapipe — tampons de commandes de ≤ 400 lancements : **coût nul mesuré** sur la Radeon
  (`MP_GPU_BATCH_OPS=1000000` : mêmes temps à ±10 % près), à garder. Restent non mesurés (en dur dans le WGSL) : dans les noyaux par
  groupe, boucles à borne uniforme (P.np / P.ng, appartenance au groupe par sélection) plutôt que sur les membres lus dans la table,
  pas de `continue` ni de tableau privé dans une branche divergente, pas de sortie anticipée avant une boucle (sinon plantage du
  code JIT de lavapipe, selon les données). La chimie (au moins une itération par fil) ne s'active que sur adaptateur logiciel.
  Diagnostics : `MP_GPU_SYNC=1` soumet chaque lancement seul et affiche son nom (repère le noyau qui plante) ; `MP_GPU_BATCH_OPS=n`
  change la taille max des tampons.
- GPU f32 : une boîte FERMÉE entièrement remplie de liquide (eau pure 6×60, aucun gaz) diverge en ~10 pas (Newton au plafond de 4
  itérations, p jusqu'à 1e9 Pa, cavités comblées → masse d'eau qui croît), grains ou non (`gpu_closed_water_box_trace`, ignoré) ; le
  CPU f64 tient. La moindre poche de gaz suffit à stabiliser. Piste : même que ci-dessous (masses en écart à une référence), ou
  critère d'arrêt de Newton adapté au f32.
- GPU f32 : limites de précision connues — la fermeture volumique 1 − Σ m/ρ n'est connue qu'à ~1e-7 près (masses stockées en
  f32) : dans une cellule presque pleine de liquide, la vapeur produite par pas est bruitée de ~1 % et la pression du liquide de
  quelques Pa. Piste : stocker les masses des liquides en écart à une référence (m − ρ₀α).
- Advection PLIC : les flux sont appliqués face par face dans l'ordre des indices (la donneuse est lue après ses flux entrants
  pour un écoulement vers +x, avant pour −x). La forme « flux pure » (tout évalué sur l'état d'avant le balayage, indépendante de
  l'ordre) a été essayée : elle diverge sur un jet d'eau entrant dans l'air (écarts de remplissage m/α ≠ ρ transportés sans
  amortissement). À creuser, puis à reporter sur le GPU (qui reproduit aujourd'hui exactement l'ordre du CPU).
- CPU : parties encore séquentielles (forces, quantité de mouvement, pas de temps, niveaux grossiers du multigrille,
  sédimentation, percolation, cavités) ; sur un portable qui bride les charges sur plusieurs cœurs, elles ralentissent quand les
  autres cœurs travaillent. Le multigrille sur 160×120 et moins reste limité par la taille des régions (~10–20 µs).

### Cellules spéciales
- Existent : puits, émetteur, accélérateur, téléporteur, grille, vanne à guillotine (fermée, ouverte, ouverture en fraction ou en
  %), pompe / compresseur, clapet anti-retour, couche éponge ; toutes posables par protocole et au pinceau dans la fenêtre
  d'expérience (vanne, pompe, clapet et éponge aussi dans la fenêtre multiphasique). Ventilateur à courbe Δp(Q), évent intérieur,
  chauffe-fluide et membrane sélective : par protocole seulement (à ajouter aux outils des fenêtres). Une porte sur charnière se
  fait avec un corps libre sur pivot (`experiences/clapet.exp`, SOLID.md) ; une soupape de sécurité ou un thermostat tout ou rien,
  avec deux règles `quand` aux seuils écartés (`experiences/soupape.exp`) ; une grandeur tenue à sa consigne, avec un régulateur PI
  (`réguler`, `experiences/pression_reglee.exp`). À ajouter :
- Régulateur : un exemple thermique (bain-marie, couveuse) qui tourne vite — chauffer 6 cm d'eau de 20 K par une plaque prend
  deux minutes simulées (108 s de calcul en 36 × 26) et la plaque monte à 370 °C, l'échange paroi–eau se faisant par conduction
  sur une demi-maille.
- Solides lisses (`solide … lisse`, bords coupés par frontière immergée, mp_ib.rs) — à compléter :
  - sur le GPU : aujourd'hui, une scène qui en a un passe au CPU ;
  - un tapis ou un tambour lisse : la rangée de faces coupée par la paroi porte sa vitesse sur toute la hauteur de sa maille (canal
    sous un tapis lisse : 4.75 % de U, 8.55 % en escalier ; paroi immobile : 1.85 %) — tenir compte de la part ouverte de chaque
    face coupée (bord coupé au sens des volumes finis) ;
  - la chaleur passe encore par l'escalier : les mailles coupées restent fluides (fluide « mort », au repos, dans la forme), la
    conduction et l'échange avec le solide se font sur ses mailles entières ;
  - d'autres formes (polygone, forme d'un corps), et un solide lisse qui se déplace (aujourd'hui, seule sa surface glisse ou
    tourne).
- Trémie : émetteur de grains à débit massique et à fraction choisie (sablier, charbon qui alimente un feu) ; l'émetteur
  remplit sa maille d'une seule phase, ce qui ne convient pas à une poudre (à vérifier).

### Bilans d'énergie et numérique (BUGFIXES.md § 1, « Numérique »)
- Boîte emplie par une réserve à 3 bar : +0.2 % d'énergie (+531 J/kg en maille de 1 cm, +594 en 0.5 cm ; GPU +929 et +589),
  indépendant de la maille et de l'énergie cinétique du schéma ; cause non trouvée. À 1.5 bar, l'écart tombe à +59 J/kg.
- Évent de 2 × 2 mailles qui emplit une boîte : alterne ±100 m/s d'un pas à l'autre (79 % de la masse de ses mailles sort en un
  pas) ; bilan h₀ Δm inutilisable comme référence.
- Jet d'une réserve un peu lent : 213 m/s au plus pour une réserve d'air à 1.5 bar dans 1 atm (Bernoulli : 234).
- Chaleur de la dissipation : à grand pas, le découpage viscosité implicite / projection perd jusqu'à 13 % de la puissance des
  parois près des bouts d'un canal (dt = 1 ms, ν dt/dx² = 20).

### Protocoles
- Protocole : pouvoir modifier TOUS les paramètres de la simulation dans le protocole. Aujourd'hui, un protocole règle la grille,
  la maille, la gravité, les matériaux, le calcul (CPU ou GPU), les bords, l'ambiant et le pas maximal (`pas max`) ; les autres
  réglages du solveur ne se changent que dans la fenêtre multiphasique ou dans le code : nombres de Courant (`cfl`, `cfl_flame`),
  tolérance et itérations de la pression et du frottement, lois actives (tension de surface, viscosité, conduction, changements
  d'état, chimie, rayonnement, percolation), échange de chaleur entre phases, viscosité implicite, multigrille,
  prédicteur-correcteur, nucléation, flamme épaissie et sous-pas de la flamme, limite de vitesse, énergie cinétique du schéma, …
  Pistes : une commande `réglage <nom> = <valeur>` (au départ, et en action datée pour ceux qui peuvent changer en cours de
  route), avec une table des réglages (nom en français, champ du solveur, unité, bornes, CPU / GPU) partagée avec la fenêtre ; un
  nom inconnu ou une valeur hors bornes refusés à la lecture ; les réglages écrits dans la copie développée du protocole. Un
  réglage n'est pas gardé dans un état sauvé (`kinetic_heat`, `#[serde(skip)]`) : à revoir en même temps.

### Fenêtre d'expérience
- Filmer depuis la fenêtre d'expérience : un bouton qui enregistre la vue affichée, sans écrire de ligne (les protocoles ont
  `vidéo "nom" <dt> …` : GIF animé, FEATURES.md) ; MP4 par ffmpeg s'il est installé (fichiers bien plus petits que le GIF).

---

## 2. Moins prioritaire

### Physique multiphasique
- Tension liquide–liquide (matériaux `huile_et_eau`) et dissolution des gaz (loi de Henry, `gaz_dissous`), faites le 2026-12-10 :
  sur le GPU (aujourd'hui, ces scènes passent au CPU).
- Angle de contact : 90° seulement, aux parois de la courbure.
- Diffusivité dépendant de la **paire** de fluides (au lieu d'une valeur par fluide).
- Enthalpie de mélange.
- Advection de Raessi–Pitsch (l'advection de quantité de mouvement cohérente avec les flux de masse VOF, idée de Rudman, est déjà
  en place).

### Combustion (limites connues du modèle actuel)
- Flamme épaissie : écart en temps restant ~7 % au dt par défaut (prémélange du test GPU, 64×12, dx = 1 mm, 0.02 s : chaleur 252
  contre 270.5 à dt ≤ 5e-6 ; 269 à dt ≤ 2e-5). Deux parts du 1er ordre : découpage de Lie diffusion ↔ réaction (raide : Strang perd
  son ordre ; réduit par les sous-pas `flame_thermo_substeps`) et couplage avec l'écoulement. Leviers : `cfl_flame` (borne de pas
  des flammes) et le prédicteur-correcteur.
- Ondes de choc / détonations : le solveur de pression ne les gère pas, les explosions restent des déflagrations.
- Dérive d'énergie pendant une explosion (jusqu'à ~5 % de la chaleur dégagée) : schéma en énergie interne, travail de pression
  discret. À remesurer depuis que l'énergie cinétique du schéma est rendue à l'énergie interne (2026-12-11).
- Radicaux (OH, H, O) : en option (matériaux `combustion_radicaux`, 2026-12-10) ; sans eux, +28 K (H2–air) et +12 K (CH4–air)
  à l'équilibre adiabatique.
- Suie : flammes de diffusion sans leur couleur jaune ni leur rayonnement.
- Auto-allumage seulement approximatif (mécanismes globaux à une étape, facteurs A recalés sur la vitesse de flamme).
- Jet de méthane : le pied de la flamme s'étale sur le fond à ~4 cm de la buse au lieu de s'accrocher à son bord.

### Matériaux
- Plus d'exemples de matériaux : miel (il existe dans le monophasique, pas dans la bibliothèque multiphasique), cuivre (solide :
  corps et parois très conducteurs), …

### Mesures à compléter (voir MESURES.md, « À mesurer »)
- Lit fluidisé face à l'expansion de Richardson–Zaki. (Front du barrage face à Martin & Moyce : fait, MESURES.md § 1.)

### Autre
- FLIP/PIC ?

---

## 3. Pas prioritaire (limites assumées du modèle)
- Option 3D. En 2D, la turbulence diffère (cascade inverse) et il n'y a pas de modèle de sous-maille.
- Une seule vitesse par cellule : les grains n'ont pas d'inertie propre (un grain lourd projeté par un jet ne file pas plus loin que
  le gaz qui le porte ; à l'inverse, le souffle d'un tas de poudre noire emporte ses grains avec les gaz, à plusieurs centaines de
  m/s : la moitié du tas sort du domaine avant d'avoir brûlé) ; un modèle à deux vitesses serait bien plus lourd.

---