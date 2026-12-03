# TODO — Simulation de fluide en Rust

Tous les points portent sur le solveur multiphasique (**[M]**) : le monophasique n'est plus suivi depuis le 2026-11-26, il reste
tel quel. Mis à jour le 2026-12-03. Ce qui est fait : FEATURES.md.
À lire avec : PHYSICS.md (les lois de la simulation), MESURES.md (la simulation face aux références), BUGFIXES.md (défauts connus
et corrigés), et les documents de conception SOLID.md (solides mobiles), GRANULAIRE.md (grains), MULTIPHASE.md (solveur),
EXPERIENCES.md (protocoles).

---

## 1. Prioritaire

### Bords du domaine
- [M] Plus de types de bords : périodiques, sortie convective. Existent : bord ouvert à pression imposée (hydrostatique de
  l'ambiant, colonne compressible : le vent parasite des côtés ouverts est corrigé, 7.6e-8 m/s après 5 s au lieu de 4 mm/s), entrées
  et sorties à vitesse imposée, parois adhérentes et mobiles ; une couche éponge (cellules spéciales) absorbe les ondes qui arrivent
  à un bord.

### Solides mobiles (voir SOLID.md ; étapes 0 à 4 et chaleur faites)
- [M] Une physique des corps meilleure (aujourd'hui médiocre) : traînée d'un corps en mouvement trop forte (disque tiré à Re = 20 :
  2.68 au lieu de 2.05), disque libre qui sédimente 23 % trop lentement, bruit de pression dans l'eau (ci-dessous) — piste commune :
  le bilan de volume d'une maille balayée (SOLID.md § 8).
- [M] GPU : les scènes avec des corps se calculent sur le CPU. Porter fractions et ouvertures des faces, couplage monolithique
  pression–corps, fluide balayé, contacts et chaleur des corps (fin de l'étape 5) ; accord CPU / GPU.
- [M] Convection naturelle autour d'un corps sous-résolue à 10 mailles par diamètre (h ≈ 250 W/(m²·K) pour ≈ 1400 selon
  Churchill–Chu) : mesurer à 20 mailles, revoir les ouvertures prudentes des faces pour le fluide chauffé au contact.
- [M] Rebond dans un liquide selon le nombre de Stokes (Gondret et al. 2002) : à mesurer ; le film entre deux surfaces n'est pas
  résolu (pas de lubrification).
- [M] Bruit de pression des corps en mouvement dans l'eau : une fonction de la place du corps dans sa maille (±10 ½ρU²d sur un
  disque qui suit le courant), ni le routage du fluide balayé ni l'ouverture des faces ; anticiper le volume balayé par un corps
  imposé le divise par cinq mais le compte en partie deux fois (traînée à Re = 20 : 3.44 au lieu de 2.68) — refaire le bilan de
  volume d'une maille balayée (SOLID.md § 8), qui expliquerait aussi le disque libre qui sédimente 23 % trop lentement ; niveau de
  pression d'une cuve fermée pleine de liquide qui oscille de quelques kPa sous un corps libre ; masse ajoutée apparente jusqu'à
  1.4 quand le pas double au démarrage.
- [M] Grains : leur sédimentation ignore les corps (la fermeture les pousse hors du corps, mais ils n'y voient pas une paroi).
- [M] Groupes de contact (faits, SOLID.md § 8), suites : la vitesse donnée au fluide d'une maille couverte par deux corps qui
  bougent différemment (celle du corps qui la couvre le plus) ; la chaleur entre deux corps qui se recouvrent ; la lame de liquide
  prise entre deux corps qui se traversent à plat — un bloc qui tombe dans l'eau sur un bloc d'un autre groupe s'arrête dessus,
  le liquide ne s'échappe que par les côtés (dans l'air, il le traverse) ; l'engrenage composé (deux roues sur un même axe, dont
  le fluide voit maintenant l'union) est à essayer ; le coup de pression asymétrique de l'air pincé quand un corps dont les côtés
  tombent pile sur des lignes de la grille entre à plat dans un autre (bloc de 3 × 2 cm : couple vingt fois plus fort que décalé
  de 0.1 mm, il retombe sur un coin et peut basculer), cause à trouver.
- [M] Corps sur mesure : formes composées de formes simples, par union et par différence — extruder un disque dans un rect (rect
  percé), anneau, L, bras percé à ses charnières, roue à rayons : `corps rect (0.1, 0.1) (0.3, 0.2) moins disque (0.2, 0.15)
  rayon 0.03 "acier"`. Aujourd'hui un corps est convexe (disque, rect, polygone convexe : `Shape`, mp_bodies.rs). Pistes : fraction
  de maille et ouvertures des faces par morceaux convexes signés (A − B, c'est A moins A ∩ B, et A ∩ B est convexe : le découpage
  de Sutherland–Hodgman suffit) ; contacts par découpe en morceaux convexes (SAT par paire de morceaux) ; masse, centre et inertie
  sommés ; le contour pour le dessin, et un outil « percer » dans la fenêtre.
- [M] Pendules articulés (double, triple pendule) : il manque les mécanismes à plusieurs degrés de liberté. Aujourd'hui un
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
- [M] Plus tard : bloc de glace qui fond, bûche qui brûle, autres liaisons (glissière entre deux corps, câble), butées, ressorts,
  température non uniforme dans un corps (nombre de Biot élevé).

### Poudres, grains et feux (voir GRANULAIRE.md)
- [M] Lit fluidisé trop agité : au-delà de la vitesse minimale de fluidisation (juste, voir MESURES.md), le lit gonfle trop (×2 au
  lieu de ~×1.2), s'agite trop (4–6 m/s, même à 1.11 U_mf) et sa perte de charge dépasse son poids de 2 à 3× ; dans une colonne
  étroite il monte en bouchons qui sortent par le haut. Une seule vitesse par cellule : les paquets denses décollés de leur appui,
  étanches (perméables, la percolation y laissait le mélange se resserrer sans limite), sont poussés comme des pistons. Essayés sans
  effet notable : place des receveuses de la sédimentation comptée sur le bilan des cellules (un paquet décollé « pleut » d'un bloc),
  viscosité de la phase dense fluidisée jusqu'à 2 Pa·s. Il faut un modèle à deux vitesses (gaz et grains, traînée entre les deux),
  gros chantier.
- [M] Solidification : une seule température de fusion (pas d'intervalle liquidus–solidus : lave, cire) ; lave qui entre dans l'eau :
  explosions de vapeur trop violentes (pointes à ~200 m/s, 4 % de la lave projetée hors du domaine en 1.5 s : pas de film de vapeur
  de Leidenfrost, voir « Robustesse ») — scénario « coulée de lave dans la mer » écarté pour cela ; la neige fondante d'une eau
  surfondue est faite de cristaux libres (pas de réseau de dendrites soudé : elle flotte et s'étale en courant de gravité, le front
  court deux fois plus vite le long de la surface) ; les liquides ne rayonnent pas (une lave à l'air refroidit bien trop lentement).
- [M] Allumer une charge FROIDE : le rayonnement du tas chauffe vite du bois (ou de la houille) froid posé sur les braises (1000 K au
  contact en 4 s), mais dans le braséro ouvert, sans cheminée, le tirage est trop faible : une grosse charge étouffe les braises (O2
  du tas à 1 %, braises à 1250 K en 14 s) avant que ses gaz ne s'enflamment ; les scénarios partent donc d'un feu établi. Pistes :
  cheminée au-dessus du foyer (tirage), charge plus petite ou petit bois (morceaux de 5 mm : τ = 4 s au lieu de 66), séchage du bois.
- [M] Poches de combustible et d'air qui s'enflamment d'un coup dans une maille (braséro, feu de bois : pointes de 3000–3600 K,
  ponctuelles) : le mélange froid hors de la flamme garde la cinétique globale ; il faudrait l'allumer progressivement (flamme
  épaissie dans la poche) plutôt que d'un bloc.
- [M] Poudre noire : délai d'allumage d'un grain baigné de gaz chaud (aujourd'hui immédiat dès que le fluide dépasse 580 K ; vraie
  surface chauffée en ~1 ms à quelques dizaines de ms selon l'écoulement, nombre de Nusselt fonction de la vitesse) ; poudre dans un
  canon (charge confinée, jet à la bouche).
- [M] Lits perméables à deux pressions : σ' résolue deux fois par pas (avant le frottement, puis après la première itération de
  Newton) ; seuil de perméabilité K/μ ≥ 5e-7 m²/(Pa·s) (sable de 0.1 mm et plus dans l'air, de 0.6 mm et plus dans l'eau) ; plus de
  dilatation d'un squelette tassé au-delà de α_max (le frottement l'empêchait et σ' s'accumulait) — à surveiller sur de longues
  durées.
- [M] Réactions avec les solides : un solide (paroi, obstacle) qui brûle, fond ou se consume (bois, métal) ; aujourd'hui seules les
  phases granulaires réagissent.

### Robustesse : contacts très chauds ↔ froids
- [M] Huile à 2000 K qui atteint l'eau chaude (cuve fermée, 80×60, `hot_oil_on_hot_water_violence`) : depuis la correction de
  fermeture, contact calme — CPU p max 1.9 bar, |u| max 15 m/s, 2 pas refaits, 1 720 pas en 35 s (avant : 56 bar, 60 m/s, 10, 9 220
  pas en 370 s) ; GPU 1.5 bar, 14 m/s, 0 pas refait, 13 s (avant 45 bar, 93 m/s). Reste la physique : ébullition en FILM
  (Leidenfrost) — la vapeur isole l'huile de l'eau, la conductance d'échange ne le voit pas (corrélation de Bromley, ou couche de
  vapeur sous-maille).
- [M] Échange de chaleur entre groupes d'une cellule mixte : conduction de part et d'autre d'une interface supposée PLANE dans la
  cellule (G = λ·2k/(α·dx²)). Pour des gouttes / bulles dispersées sous la maille, l'aire d'échange est sous-estimée : modèle d'aire
  interfaciale + corrélations (Ranz–Marshall ; c'est déjà le cas des grains : échange par leur surface, Nu = 2). λ est réglable dans
  la fenêtre (curseur « Échange de chaleur entre phases », case « Une seule température par cellule » = ancien modèle).
- [M] Couplage du pas χ = max_g a_g/(1 + a_g) (heuristique) : une petite phase non négligeable (eau à α ~ 1e-4 dans du gaz) fait
  traiter toute la cellule « à une température » (fermeture, travail de pression, chaleur latente) ; seules les traces (< 1e-9 de la
  capacité de la cellule) sont exclues. À remplacer par un couplage par paire de groupes.
- [M] Vapeur « verrouillée » sur son liquide (couplage parfait) dès qu'elle fait plus de 50 % de la masse de son groupe : seuil
  arbitraire, à remplacer par une conductance d'interface vapeur ↔ liquide (évaporation / condensation à l'interface).
- [M] Contact liquide ↔ liquide (huile / eau, liquides non miscibles) maintenant hors équilibre aussi : à valider sur une expérience
  (temps de mise en équilibre d'une couche d'huile chaude sur l'eau).
- [M] Les poches de gaz très détendues (quelques centaines de Pa) refroidissent par détente jusqu'au plancher de 60 K : physique dans
  le modèle, mais c'est la conduction des voisines qui devrait les réchauffer plus vite.

### Performances (GPU et CPU)
- **[M] GPU : fusionner des noyaux** — mesuré sur une vraie carte (AMD Radeon intégrée, Vulkan ; `cargo test --release
  gpu_speed_benchmark -- --ignored --nocapture`) : le GPU est 8 à 25× plus rapide que le CPU f64 (voir MESURES.md § 7). Mais les
  petites grilles sont limitées par le COÛT DE LANCEMENT (~15–20 µs par noyau, 285 à 1446 noyaux par pas) : ×16 cellules de 80×60 à
  320×240 ne donne que ×4–7 en temps. La relecture de contrôle par pas coûte peu (séries de 8 ≈ pas à pas, sauf l'explosion H₂).
  Gains à chercher : moins de noyaux par pas (fusion, moins d'itérations Newton / PCG / sous-pas lancées une à une), pas des noyaux
  plus rapides. À remesurer sur une carte dédiée (NVIDIA / AMD), et avec des grains (le frottement implicite et la percolation
  ajoutent des noyaux à chaque pas).
- [M] Suite de tests : 8.5 à 12 min sur la machine de développement libre (236 essais le 2026-12-02, exécutable de test en
  release, le monophasique écarté : `--skip simulation::mono` ; jusqu'à 65 min la nuit, mémoire juste). Les comparaisons GPU
  calculent leur référence CPU sans tenir de jeton GPU. Le plus long : feu de charbon (référence CPU 84 s + GPU 49 s sur 1 s
  simulée), puis feu de bois, gel et fonte, colonne de sable, sable sur étagère (35 à 55 s chacun). La raccourcir encore : durées
  ou grilles plus courtes pour ceux-là, ou série rapide séparée des longues.
- [M] GPU : contournements de bogues de lavapipe — tampons de commandes de ≤ 400 lancements : **coût nul mesuré** sur la Radeon
  (`MP_GPU_BATCH_OPS=1000000` : mêmes temps à ±10 % près), à garder. Restent non mesurés (en dur dans le WGSL) : dans les noyaux par
  groupe, boucles à borne uniforme (P.np / P.ng, appartenance au groupe par sélection) plutôt que sur les membres lus dans la table,
  pas de `continue` ni de tableau privé dans une branche divergente, pas de sortie anticipée avant une boucle (sinon plantage du code
  JIT de lavapipe, selon les données). La chimie (au moins une itération par fil) ne s'active que sur adaptateur logiciel.
  Diagnostics : `MP_GPU_SYNC=1` soumet chaque lancement seul et affiche son nom (repère le noyau qui plante) ; `MP_GPU_BATCH_OPS=n`
  change la taille max des tampons.
- [M] GPU f32 : une boîte FERMÉE entièrement remplie de liquide (eau pure 6×60, aucun gaz) diverge en ~10 pas (Newton au plafond de 4
  itérations, p jusqu'à 1e9 Pa, cavités comblées → masse d'eau qui croît), grains ou non (`gpu_closed_water_box_trace`, ignoré) ; le
  CPU f64 tient. La moindre poche de gaz suffit à stabiliser. Piste : même que ci-dessous (masses en écart à une référence), ou
  critère d'arrêt de Newton adapté au f32.
- [M] GPU f32 : limites de précision connues — la fermeture volumique 1 − Σ m/ρ n'est connue qu'à ~1e-7 près (masses stockées en
  f32) : dans une cellule presque pleine de liquide, la vapeur produite par pas est bruitée de ~1 % et la pression du liquide de
  quelques Pa. Piste : stocker les masses des liquides en écart à une référence (m − ρ₀α).
- [M] Advection PLIC : les flux sont appliqués face par face dans l'ordre des indices (la donneuse est lue après ses flux entrants
  pour un écoulement vers +x, avant pour −x). La forme « flux pure » (tout évalué sur l'état d'avant le balayage, indépendante de
  l'ordre) a été essayée : elle diverge sur un jet d'eau entrant dans l'air (écarts de remplissage m/α ≠ ρ transportés sans
  amortissement). À creuser, puis à reporter sur le GPU (qui reproduit aujourd'hui exactement l'ordre du CPU).
- [M] CPU : parties encore séquentielles (forces, quantité de mouvement, pas de temps, niveaux grossiers du multigrille,
  sédimentation, percolation, cavités) ; sur un portable qui bride les charges sur plusieurs cœurs, elles ralentissent quand les
  autres cœurs travaillent. Le multigrille sur 160×120 et moins reste limité par la taille des régions (~10–20 µs).

### Cellules spéciales
- [M] Existent : puits, émetteur, accélérateur, téléporteur, grille, vanne à guillotine (fermée, ouverte, ouverture en fraction ou
  en %), pompe / compresseur, clapet anti-retour, couche éponge ; toutes posables par protocole et au pinceau dans la fenêtre
  d'expérience (vanne, pompe, clapet et éponge aussi dans la fenêtre multiphasique). Une porte sur charnière se fait avec un corps
  libre sur pivot (`experiences/clapet.exp`, SOLID.md) ; une soupape de sécurité ou un thermostat tout ou rien, avec deux règles
  `quand` aux seuils écartés (`experiences/soupape.exp`) ; une grandeur tenue à sa consigne, avec un régulateur PI (`réguler`,
  `experiences/pression_reglee.exp`). À ajouter :
- [M] Régulateur : un exemple thermique (bain-marie, couveuse) qui tourne vite — chauffer 6 cm d'eau de 20 K par une plaque prend
  deux minutes simulées (108 s de calcul en 36 × 26) et la plaque monte à 370 °C, l'échange paroi–eau se faisant par conduction
  sur une demi-maille.
- [M] Solides lisses (`solide … lisse`, bords coupés par frontière immergée, mp_ib.rs) — à compléter :
  - sur le GPU : aujourd'hui, une scène qui en a un passe au CPU ;
  - un tapis ou un tambour lisse : la rangée de faces coupée par la paroi porte sa vitesse sur toute la hauteur de sa maille (canal
    sous un tapis lisse : 4.75 % de U, 8.55 % en escalier ; paroi immobile : 1.85 %) — tenir compte de la part ouverte de chaque
    face coupée (bord coupé au sens des volumes finis) ;
  - la chaleur passe encore par l'escalier : les mailles coupées restent fluides (fluide « mort », au repos, dans la forme), la
    conduction et l'échange avec le solide se font sur ses mailles entières ;
  - d'autres formes (polygone, forme d'un corps), et un solide lisse qui se déplace (aujourd'hui, seule sa surface glisse ou tourne).
- [M] Ventilateur à courbe Δp(Q) : saut de pression imposé à travers la zone, qui baisse quand le débit monte (Δp = Δp₀ (1 −
  Q/Q_max)), au lieu du débit fixé de la pompe : le débit s'ajuste aux pertes du circuit.
- [M] Membrane sélective : faces ouvertes à une seule phase — évent qui laisse passer le gaz et retient le liquide, filtre qui
  retient une poudre.
- [M] Chauffe-fluide à puissance imposée (W/m³ dans le fluide : résistance plongée, effet Joule, micro-ondes) : « chauffer » vise
  une température ; une puissance connue sert aux essais de convection à flux imposé (Rayleigh–Bénard).
- [M] Trémie : émetteur de grains à débit massique et à fraction choisie (sablier, charbon qui alimente un feu) ; l'émetteur
  remplit sa maille d'une seule phase, ce qui ne convient pas à une poudre (à vérifier).
- [M] Évent intérieur : maille à pression imposée au milieu du domaine (cheminée, prise d'air), comme un bord ouvert.

### Fenêtre d'expérience
- [M] Filmer une expérience : dans la fenêtre d'expérience, enregistrer une vidéo de la vue, une image tous les « dt de la vidéo »
  de temps simulé, réglé par l'utilisateur et indépendant du pas de la simulation (qui varie, souvent bien plus court) — une image
  toutes les 10 ms simulées lue à 25 images/s donne un ralenti ×4. Les protocoles ont déjà `images toutes les d [affichage]` (série
  d'images PNG, même rendu que `sauver image`). À voir : le format (MP4 par ffmpeg s'il est installé, sinon GIF animé ou série de
  PNG), ce qu'on filme (champ affiché, contours des corps, zones, temps simulé incrusté), et un pas plus long que le dt de la vidéo
  (image répétée, ou pas raccourci pour tomber sur l'instant de l'image).

---

## 2. Moins prioritaire

### Physique multiphasique
- [M] Tension de surface **liquide / liquide** (aujourd'hui σ seulement liquide ↔ gaz).
- [M] Dissolution d'un gaz dans un liquide (loi de Henry). C'est l'usage naturel du cas « gaz + liquide miscibles », aujourd'hui
  seulement signalé par un avertissement.
- [M] Diffusivité dépendant de la **paire** de fluides (au lieu d'une valeur par fluide).
- [M] Enthalpie de mélange.
- [M] Advection de Raessi–Pitsch (l'advection de quantité de mouvement cohérente avec les flux de masse VOF, idée de Rudman, est déjà
  en place).

### Combustion (limites connues du modèle actuel)
- [M] Flamme épaissie : écart en temps restant ~7 % au dt par défaut (prémélange du test GPU, 64×12, dx = 1 mm, 0.02 s : chaleur 252
  contre 270.5 à dt ≤ 5e-6 ; 269 à dt ≤ 2e-5). Deux parts du 1er ordre : découpage de Lie diffusion ↔ réaction (raide : Strang perd
  son ordre ; réduit par les sous-pas `flame_thermo_substeps`) et couplage avec l'écoulement. Leviers : `cfl_flame` (borne de pas des
  flammes) et le prédicteur-correcteur.
- [M] Ondes de choc / détonations : le solveur de pression ne les gère pas, les explosions restent des déflagrations.
- [M] Dérive d'énergie pendant une explosion (jusqu'à ~5 % de la chaleur dégagée) : schéma en énergie interne, travail de pression
  discret.
- [M] Radicaux (OH, H, O) : sans eux les flammes sont ~50–90 K trop chaudes.
- [M] Suie : flammes de diffusion sans leur couleur jaune ni leur rayonnement.
- [M] Auto-allumage seulement approximatif (mécanismes globaux à une étape, facteurs A recalés sur la vitesse de flamme).
- [M] Jet de méthane : le pied de la flamme s'étale sur le fond à ~4 cm de la buse au lieu de s'accrocher à son bord.

### Matériaux
- [M] Plus d'exemples de matériaux : miel (il existe dans le monophasique, pas dans la bibliothèque multiphasique), cuivre (solide :
  corps et parois très conducteurs), …

### Mesures à compléter (voir MESURES.md, « À mesurer »)
- [M] Front du barrage face aux expériences de Martin & Moyce (1952) ; lit fluidisé face à l'expansion de Richardson–Zaki.

### Autre
- [M] FLIP/PIC ?

---

## 3. Pas prioritaire (limites assumées du modèle)
- Option 3D. En 2D, la turbulence diffère (cascade inverse) et il n'y a pas de modèle de sous-maille.
- [M] Une seule vitesse par cellule : les grains n'ont pas d'inertie propre (un grain lourd projeté par un jet ne file pas plus loin
  que le gaz qui le porte ; à l'inverse, le souffle d'un tas de poudre noire emporte ses grains avec les gaz, à plusieurs centaines de
  m/s : la moitié du tas sort du domaine avant d'avoir brûlé) ; un modèle à deux vitesses serait bien plus lourd.

---