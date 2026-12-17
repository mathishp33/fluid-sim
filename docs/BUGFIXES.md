# Défauts — connus et corrigés

Les défauts du simulateur : d'abord ceux qui restent (symptôme, cause connue ou supposée, parade), puis ceux qui ont été corrigés,
du plus récent au plus ancien (symptôme → cause → correction, avec le commit). Les chiffres de validation sont dans MESURES.md, les
tâches à venir dans TODO.md. Mis à jour le 2026-12-16 ; le détail des corrections de l'audit numérique (constats A1 à P7, N1 à
N8 : méthodes comparées, mesures, essais) est dans AUDIT.md § 12.

## 1. Défauts connus

### Fluide et changements d'état
- **Traces très visqueuses chauffées par la viscosité** : μ de la maille = Σ α_k μ_k, et Φ = μ |D|² partagée au prorata de α_k μ_k.
  Une trace de lave (α = 2e-6) rend une maille d'air 750 fois plus visqueuse et prend presque toute sa chaleur visqueuse : traces à
  3907 K dans le sillage d'une goutte de lave à 1400 K qui tombe dans l'eau, puis l'air de la maille chauffé d'un coup (jets jusqu'à
  35 m/s, `hot_drop_into_water_diag`). Le remède touche toutes les mailles mixtes : une viscosité de mélange qui ne laisse pas une
  phase dispersée dominer (Einstein : μ_air (1 + 2.5 α)). Partage au prorata des capacités essayé et écarté (§ 2, « Leidenfrost »).
- **Ébullition en film** (Leidenfrost) : dans une maille seulement. Pas entre mailles voisines (conduction harmonique,
  ≈ 460 W/(m²·K) à 2 mm, du même ordre que h_FB), ni contre un corps rigide ou une paroi chaude.
- Scénario « coulée de lave dans la mer » : toujours écarté (traces visqueuses ci-dessus).
- **Couplage du pas χ heuristique** : une petite phase non négligeable (eau à α ~ 1e-4 dans du gaz) fait traiter toute la cellule à
  une température (fermeture, travail de pression, chaleur latente).
- **Vapeur « verrouillée » sur son liquide** au-delà de 50 % de la masse de son groupe : seuil arbitraire.
- **Poches de gaz très détendues** (quelques centaines de Pa) refroidies jusqu'au plancher de 60 K ; la conduction des voisines
  devrait les réchauffer plus vite.
- **Types de bords** : mur (glissant, adhérent ou mobile), ouvert à pression imposée (hydrostatique), entrée et sortie à vitesse
  imposée ; ni bords périodiques, ni sortie convective (une couche éponge absorbe les ondes qui arrivent à un bord).
- **Cuve vide ouverte en haut** (pas un défaut, un piège) : de l'eau qui l'emplit jusqu'au bord en sort en se dilatant, avec son
  énergie comptée depuis 0 K ; les bilans d'énergie le voient (laisser une couche d'air en haut).

### Combustion
- **Dérive d'énergie pendant une explosion** : jusqu'à ~5 % de la chaleur dégagée (schéma en énergie interne, travail de pression
  discret).
- **Flammes un peu trop chaudes** : pas de radicaux (OH, H, O). Équilibre adiabatique stœchiométrique à 1 atm calculé avec la
  thermochimie du modèle (2026-12-10) : H2–air 2418 K sans radicaux, 2379 K avec (référence 2390 K) ; CH4–air 2238 K, 2224 K avec
  (référence 2226 K) : +28 K et +12 K (et non 50–90 K). Radicaux en option : matériaux `combustion_radicaux` ; **pas de suie**
  (flammes de diffusion sans couleur ni rayonnement).
- **Flamme épaissie au dt par défaut** : ~7 % d'écart en temps (découpage de Lie diffusion ↔ réaction, couplage avec l'écoulement).
- **Poches de combustible et d'air qui s'enflamment d'un coup** dans une maille (braséro, feu de bois : pointes de 3000–3600 K).
- **Charge FROIDE posée sur des braises** : dans le braséro sans cheminée, le tirage est trop faible, elle étouffe les braises ; les
  scénarios partent d'un feu établi.
- **Jet de méthane** : le pied de la flamme s'étale sur le fond à ~4 cm de la buse au lieu de s'accrocher à son bord.
- **Poudre noire** : allumage immédiat au contact du gaz chaud (au lieu de ~1 à quelques dizaines de ms) ; le souffle d'un tas
  emporte ses grains avec les gaz (une seule vitesse par maille), la moitié du tas sort du domaine avant d'avoir brûlé.

### Grains
- **Lit fluidisé trop agité** au-delà de U_mf : il gonfle ×2 au lieu de ~×1.2, s'agite à 4–6 m/s, sa perte de charge dépasse son
  poids de 2 à 3× ; dans une colonne étroite il monte en bouchons. Une seule vitesse par maille.
- **Lits perméables** : seuil K/μ ≥ 5e-7 m²/(Pa·s) (sable de 0.1 mm et plus dans l'air, de 0.6 mm et plus dans l'eau) ; en dessous,
  le lit est étanche.

### Corps rigides
- **Convection naturelle sous-résolue autour d'un corps** à 10 mailles par diamètre : échange thermique 3 à 6 fois trop faible
  (h ≈ 250 W/(m²·K) pour ≈ 1400).
- **Traînée d'un corps à 10 mailles par diamètre** : un disque fixe traîne 3 % trop peu à Re 20 (1.99 pour 2.05), un disque tiré
  4 % (1.96, MESURES.md) ; un disque libre qui sédimente dans l'huile va donc 3.7 % trop vite (traînée 1.91 d'après sa vitesse,
  ≈ 2.02 attendu à Re 20.7).
- **Masse ajoutée du premier pas** : 0.91 pour 1 (disque lâché dans l'eau, 10 mailles par diamètre ; 0.96 à 20), puis 0.95 à
  1.02 : chaque morceau du bord prend la pression de la maille voisine du côté du fluide, une demi-maille au-delà du bord, où celle
  d'un cylindre accéléré ne vaut plus que R/(R + dx/2) de la sienne (SOLID.md § 8). 1.42 au premier pas d'un mouvement imposé qui
  part du repos : le débit du fluide prend d'un coup le demi-pas d'avance qu'il garde ensuite.
- **Écart de température entre les rangées du gaz qu'un piston comprime à grands pas** : vilebrequin en 49 pas, 537 et 569 K près
  du piston (551 et 553 K à pas de 0.1 ms).
- **Pressions des mailles couvertes à plus de 99.99 %** : quelques dizaines de Pa, hors résolution, sans force sur les corps.
- **Choc de deux corps libres** : la vitesse de l'autre corps est celle du pas précédent (restitution 0.777 pour 0.8).
- **Liaisons et ressorts** (2026-12-16 ; commandes le 2026-12-17) : un engrenage ne lie que les rotations (sans dents, les roues
  ne se touchent pas). Le frottement sec décolle un pas après que la charge a dépassé f ; le rebond sur une butée suit le rebond
  demandé à ±0.1 (il dépend de l'entrée dans le choc, 3 à 5 pas). Les ressorts sont explicites : le pas descend à 1/20 de la
  période d'un ressort raide. Une liaison entre deux corps ne laisse pas de contact entre eux. Le contact entre deux corps libres
  reste réglé sur leurs poids (la charge qu'un ressort ajoute à l'un d'eux n'y entre pas).
- **Mailles à remplir près des corps fixes** (`carry_fluid`) : le filet qui remplit une maille coupée dont le fluide n'occupe plus
  la moitié de sa place passe sur les mailles de tous les corps, fixes compris, mais seulement quand un corps bouge (sans corps en
  mouvement, `move_bodies` ne tourne pas) : la même maille coupée d'un corps fixe n'est remplie que s'il y a un corps en
  mouvement ailleurs. Sans effet mesuré ; à trancher (filet réservé aux corps en mouvement, ou toujours actif).
- **Corps composés** (union et différence de formes convexes, 2026-12-10) : un côté commun à deux morceaux d'un même corps peut
  donner une normale de contact de plus, qui sépare encore les corps mais peut freiner un corps qui glisse sur la jointure. Un
  corps posé reste à ~0.3 maille de ce qui le porte (peau de contact, voulu).

### GPU (f32)
- **Fermeture connue à ~1e-7 près** (masses en f32) : vapeur bruitée de ~1 % dans une cellule presque pleine de liquide.
- **Température en f32 : 3e-5 K de résolution vers 293 K.** La conduction d'écarts de l'ordre de 1e-4 K se fait à quelques pas de
  résolution près : dans deux couches d'eau et d'huile à peine chauffées par la viscosité, la rangée d'huile contre l'interface
  prend 4.5 à 9 % de chaleur de moins qu'au CPU (`gpu_two_layer_heat_spread`, sans conduction ±3 %). Piste : conduire T − T_ref.
- **Corps libres** (et mécanismes libres) : pas encore sur le GPU (une scène qui en a un se calcule sur le CPU). Les corps fixes et
  à mouvement imposé y sont (2026-12-16) ; leur force relue est celle de la fin du pas, à un ordre dt de celle du CPU
  (SOLID.md § 8).
- **Corps en mouvement sur le GPU : une synchronisation par pas.** Au milieu de chaque pas, le CPU relit la bande de mailles
  autour des corps, déplace les corps et renvoie ce qu'ils ont changé (~1.2 ms en 120 × 80, 4.1 ms en relisant tout), pendant
  que le GPU attend ; s'y ajoutent deux attentes par pas (dt, puis la fin du pas). Le GPU est à peu près aussi rapide que le CPU
  en 120 × 80, 25 % plus rapide en 240 × 160, et 1.7 fois plus lent en 60 × 50 (SOLID.md § 8).
- **Garde-fous numériques** (planchers, écrêtages, chimie tronquée, pas refaits par cause) : comptés sur le CPU seulement ; le
  frottement implicite du GPU reste préconditionné en Jacobi (multigrille sur le CPU).

### Numérique
- **Son amorti** : par défaut (θ = 1), pour une onde sonore, le schéma est exactement un Euler implicite (mesuré à 4 chiffres) :
  9 % d'amplitude perdue par période à c dt/dx = 1 sur 200 mailles par longueur d'onde, 61 % à c dt/dx = 10. Le son perdu devient
  de la chaleur (énergie totale à 1e-15). `réglage theta` (FORLATER.md A1) : sans perte à θ = ½, 0.2 % par période à 0.51.
- **Schéma θ = ½ neutre en 2D** (2026-12-17) : Crank–Nicolson n'amortit AUCUN mode, ceux de l'échelle de la maille compris
  (\|λ\| = 1 pour tout a). Le bruit que font les coins vifs du col d'un résonateur de Helmholtz s'y accumule : la vitesse du col
  monte de 3 à 16 m/s en 6 ms, à pas constant, boîte ouverte ou fermée, puis le calcul diverge (2.5 mm ; à 5 mm, il tient 30 ms).
  Le pas variable n'y est pour rien. Remède retenu : Crank–Nicolson décalé, θ = ½ + ε. À θ = 0.51, un mode de la maille
  (a ≫ 1) perd 1 − (1 − θ)/θ = 4 % par pas, le son résolu 2π ε a par période (0.2 % à 200 pas par période : 0.99802 mesuré,
  0.99803 prévu) ; le résonateur tient 30 ms et décroît comme à 0.52. θ = ½ reste exact pour une onde plane dans un tube.
- **Tube de Rijke muet** (2026-12-17) : tube vertical de 80 cm × 4 cm, ouvert, grille de barreaux d'une maille (5 mm) isothermes
  à 900 – 1500 K au quart de la hauteur, θ = 0.51, bords absorbants. Le tirage s'établit (0.6 – 0.8 m/s), aucun son ne naît
  (p′ ≈ 0.02 Pa sur 4 s). La grille, résolue en mailles, cède trop peu de chaleur (~240 W/m par conduction sur quelques faces :
  le gaz ne gagne que 35 K) et presque sans dépendre de la vitesse, alors que le moteur du Rijke est la réponse retardée du
  transfert d'une grille fine aux fluctuations de vitesse. À faire : une grille chaude sous-maille (loi de King,
  q ∝ (T_s − T)(a + b √|u|), avec le retard thermique des fils).
- **Compression d'une maille en un pas bornée à γ/(γ − 1)** (2026-12-17, FORLATER.md S2) : le travail de pression du pas,
  −p^(n+1) ΔV, chauffe un gaz comprimé linéairement en p ; son volume ne descend pas sous (R/c_p) V₀, V₀ le volume, à la
  pression de la maille, de ce que le transport y a mis. À une discontinuité forte du départ (membrane d'un tube à choc à 60 bar
  contre 1), le gaz qui entre dans la première maille d'en face y occupe 7 fois sa place : aucune pression ne ferme le volume,
  Newton s'emballe (90 bar, 1660 m/s), le pas est refusé et refait au quart. Le calcul reste juste. Avec la borne acoustique, le
  refus ne tient plus à la limite de vitesse : l'écrêtage du travail de pression qui l'accompagne rend le pas invalide (S3). Sans
  elle, l'écrêtage agit en silence, compté dans `pw_clipped`.
- **Problème « 1-2-3 »** (deux détentes, quasi-vide au milieu) : 228 Pa au milieu pour 190.5 (+20 %, sur les 2 à 3 mailles où
  p ≈ 0.005 p₀ ; −12 % avant la pression aux faces, FORLATER.md S5 b), pour des écarts L1 de 0.5 % ailleurs.
- **Parois inclinées sur la grille, écoulements rapides** : couche de paroi du premier ordre. Le choc oblique d'un dièdre à Mach 3
  sort 2.3° trop ouvert à 6.25 mm, 1° à 3.125 mm, avec une rampe en corps comme en escalier de mailles ; un col de tuyère perd
  6 à 7 % de débit. Le polygone lisse réduit l'écart sur une rampe (p₂ +2.3 %, +3.7 % en corps), mais sa paroi adhère et
  rétrécit un col (−16 %). Paroi lisse glissante essayée, divergente sans ouvertures de faces (FORLATER.md S5 b, S7).
- **Boîte emplie par une réserve : écart de quelques 1e-4 h₀** (`a_reserve_gives_a_closed_box_its_total_enthalpy`) : à 1.5 bar
  −284 J/kg en maille de 1 cm, −74 en 0.5 cm ; à 3 bar −117 ; sur le GPU −284 et +277 (h₀ = 295 kJ/kg). Avant que l'énergie
  cinétique entrée dans les faces des murs ne soit rendue en chaleur (§ 2, 2026-12-17), +531 à 3 bar (+929 sur le GPU), cause
  non trouvée alors : elle en expliquait l'essentiel. Le reste, de signe variable, est ouvert.
- **Évent qui emplit une boîte** : le bilan h₀ Δm n'y est pas une référence. Un évent de 2 × 2 mailles à 1 atm au milieu d'une
  boîte d'air à 0.9 bar alterne ±100 m/s d'un pas à l'autre : 79 % de la masse de ses mailles sort en un pas, puis l'air de la
  boîte y rentre, et ressort avec une autre enthalpie. Écart à h₀ Δm, sans l'énergie cinétique du schéma : +3.9, +0.16 et
  +11 kJ/kg (boîte à 0.3, 0.6 et 0.9 bar) ; avec : −2.5, +8.7 et +10.8 kJ/kg.
- **Jet d'une réserve un peu lent** : 213 m/s au plus pour une réserve d'air à 1.5 bar dans 1 atm (Bernoulli : 234) ; la boîte
  s'emplit 10 % moins vite, sans changer l'état final.
- **Advection PLIC** : flux appliqués face par face dans l'ordre des indices ; la forme « flux pure » diverge sur un jet d'eau dans
  l'air. Dans un écoulement rapide vers +x, une détente s'étale en aval bien plus que vers −x (problème « 1-2-3 » : −5e-5 à
  12 mailles de la sortie de droite contre −1e-13 à gauche ; −3e-3 et −6e-5 sans la pression aux faces). Une maille qui se vide peut garder une énergie hors des températures en jeu (limiteur essayé et écarté, § 2,
  « Leidenfrost »).
- **Bord ouvert** : la face normale du bord ne reçoit pas de force visqueuse (décalage de pression d'une demi-maille, en O(dx/L),
  dans un Poiseuille qui sort).
- **Chaleur de la dissipation** : à grand pas, le découpage viscosité implicite / projection perd jusqu'à 13 % de la puissance
  des parois près des bouts d'un canal (dt = 1 ms, ν dt/dx² = 20 ; 2 % à 0.3 ms).
- **Bords périodiques** : absents. Les bords sont écrits en dur dans une quinzaine de modules du CPU (advection PLIC, MUSCL et
  quantité de mouvement, projection, multigrille, frottement, forces, espèces, thermique, cellules, percolation, grains) et dans
  les noyaux du GPU, sans couche fantôme : un bord périodique demande une fonction de voisinage partagée par tous.
- **Angle de contact** : 90° seulement, aux parois de la courbure. Tension liquide–liquide (matériaux `huile_et_eau`) et
  dissolution des gaz : CPU seulement (le GPU refuse ces scènes).
- **Suite de tests** : environ 20 min en release sur la machine de développement libre (`--skip simulation::mono` ; 339 essais
  le 2026-12-16), jusqu'à 70 min quand elle est chargée ; essais GPU un par un, mémoire juste (8 Go pour les essais).

## 2. Défauts corrigés

### Vitesse relevée d'un corps libre (2026-12-17)
- **Demi-pas d'avance** (`corps n vx | vy | rotation`) : le saute-mouton des corps libres garde dans `vel` la vitesse de dérive du
  pas qui vient, V^{n+1} = V^n + h_n a_n ; relevée telle quelle, elle avait ½ a dt d'avance sur l'instant du relevé (chute libre
  dans l'air à 0.2 s, pas de 0.8 ms : −1.9697 m/s pour −1.9665).
- **Corrigé** : les relevés (et les conditions qui les lisent) prennent la vitesse de l'instant de la position, la moyenne des deux
  dérives qui l'entourent, V^{n+1} − ½ h_n a_n (`synced_velocity`) : −1.96593 m/s, l'écart restant (2.7e-4) est la traînée de
  l'air. Le calcul ne change pas.

### Énergie cinétique entrée dans une face fixe (2026-12-17)
- **Énergie perdue contre les murs** (numérique, `advect_momentum`, `k_mom`) : 1e-11 – 1e-9 de l'énergie totale dans les tubes à
  choc au schéma θ < 1 (5e-13 à θ = 1). Bilan pas à pas (tube de Lax) : transport des masses et de l'énergie interne exact
  (1e-16), travail de pression exact, projection exacte ; l'écart était dans le transport de la quantité de mouvement, quatre pas
  du début (jusqu'à 1.5e-8 de K par pas).
- **Cause** : le volume de contrôle d'une face s'arrête au centre des mailles voisines, où passe le flux de masse ½ (f_g + f_d).
  Ce qui en part vers une face FIXE — la face d'un mur du domaine, la face d'un solide — y entre et s'y arrête (sa vitesse reste
  nulle) : Σ D = K_n − K_{n+1} − ½ Σ F c² de ces bords, et cette énergie cinétique quittait le bilan. Au schéma θ < 1, la masse
  est transportée par une autre vitesse que celle transportée, et ces flux sont plus fréquents.
- **Corrigé** : arrêt inélastique, l'énergie cinétique qui entre dans une face fixe est rendue en chaleur à cette face (à sa
  maille fluide). CPU : chaque face garde ses quatre flux, une passe séquentielle les verse ; GPU : chaque face fixe recalcule
  ceux de ses voisines. Énergie des tubes à choc : Lax 1.5e-14 à θ = 1 (5.5e-13 avant), 1.8e-14 à θ = 0.6 (3.5e-10) ; Mach 10
  sur le GPU au plateau du CPU (1.1635e7 des deux côtés). Les bords ouverts, les entrées, les mailles épinglées (puits, émetteurs)
  et les évents n'y entrent pas : le fluide qui y va part avec son énergie cinétique (rendue en chaleur à la maille d'un puits
  au fond d'une cuve, elle y faisait 2e-5 Pa d'écart de pression).

### Solides lisses : bord droit sur les centres des faces (2026-12-17)
- **Premier pas qui diverge** (numérique, `apply_smooth_forcing`) : un rectangle lisse de (0.1, 0.075) à (0.145, 0.125) sur des
  mailles de 1 cm ne passait pas le premier pas (pression de 3e14 Pa, gradient conjugué au plafond, « le pas de temps
  s'effondre »). Ses bords haut et bas passent par les centres des faces u (y = (j + ½) dx). Pour une telle face, φ ≈ −1e-18 :
  dans la tolérance (φ ≥ −1e-9 dx), elle allait à l'interpolation, où sa voisine sur le même bord a le même φ — la distance
  d = φ/(φ − φ_n) dx valait 0/0, la vitesse forcée NaN, et le NaN (invisible à un maximum de |u|) passait à la projection.
- **Corrigé** : |φ| ≤ 1e-9 dx, la face est SUR la paroi et prend sa vitesse U_b — la limite d → 0 de l'interpolation, que
  donnait déjà φ = 0 exactement. Essai : `polygon_zones_and_smooth_polygons` (rectangle et polygone aux bords sur les centres).

### GPU, corps en mouvement : bande de mailles et relecture complète (2026-12-16)
- **Mailles loin des corps réécrites au milieu du pas** (informatique, `move_bodies_mid_step`) : le CPU renvoyait au GPU toute
  maille dont p, e, la masse ou une énergie de groupe avait changé après `move_bodies`, `refresh` compris. Or `refresh` réaligne
  en f64 l'énergie des traces de groupe (`sync_calc`), que le GPU réaligne lui-même en f32 juste après (`k_refresh`) : des mailles
  sans rapport avec les corps pouvaient être réécrites, à l'arrondi f32 près de ce que le GPU en calcule. Bruit sans effet sur la
  physique, mais que la relecture de la seule bande ne peut pas reproduire. Correction : les mailles changées sont relevées avant
  `refresh` (seul le fluide porté par les corps compte), puis les propriétés refaites.
- **Corps fixes hors de la bande** (informatique) : le filet des mailles à remplir de `carry_fluid` passe aussi sur les mailles
  coupées des corps fixes ; la bande ne couvrait que les corps en mouvement. Dans `obstacles.exp` dont le disque oscille, quand
  l'eau atteignait le bloc fixe (96e pas), la relecture complète remplissait une maille coupée que la bande ne voyait pas, et la
  pression de tout le domaine différait dès ce pas ; avec la première version de la bande, les deux calculs s'écartaient ensuite
  (2 s : 4265 pas contre 4315).
  Correction : les corps fixes entrent dans la bande, à une maille de leur boîte (`FIXED_REACH`).
- Essai : `gpu_band_of_cells_around_moving_bodies_gives_the_full_readback_state`, étendu à cette scène (150 pas : l'eau atteint
  les corps) ; l'essai de 40 pas sur des scènes sans corps fixe ne voyait ni l'un ni l'autre.

### Contacts : étagère d'une maille, roues qui portent une caisse (2026-12-16)
- **Un corps entré dans une étagère d'une maille d'épaisseur y restait, ou la traversait** (informatique, `contacts`) : un sommet
  dans une maille solide en sortait par la face exposée la plus LOINTAINE (la plus grande profondeur au lieu de la plus petite).
  Un bloc posé 1 mm dans une étagère d'une maille était poussé vers le dessous, et y restait enfoncé de 2.4 mm ; dans
  `suspension.exp`, la voiture rigide de l'étagère s'y enfonçait de 7.6 mm et s'arrêtait. Une paroi épaisse, dont seule une face
  est exposée, n'était pas touchée. Correction : la face la plus proche ; le bloc ressort et se pose à sa place (0.21300 m).
- **Roue légère qui porte une caisse, enfoncée hors de la peau de contact** (numérique, `update_contact_springs`) : le ressort d'un
  contact est réglé pour qu'un corps posé s'enfonce de δ_max (0.1 maille) sous son poids, k = m ω², ω² = g/δ_max, m la masse
  effective au point de contact — celle du corps seul. Une roue de 1.4 kg/m sous une caisse de 9 kg/m porte 4.2 fois son poids :
  son ressort s'enfonçait de 4.2 δ_max, au-delà de la peau (0.4 maille). Dans `suspension.exp` (version de travail), les roues de
  la voiture du bas restaient 2.4 mm sous leur place, 0.2 mm dans le sol.
  - Écarté : raidir le ressort quand il s'enfonce, ou d'après la charge du pas précédent. À force égale, chaque raidissement
    enfonce son décalage δ0, et la charge suit le rebond de la caisse : la roue s'enfonçait peu à peu, jusqu'à 3 mm dans le sol.
  - Retenu : la masse effective d'un corps relié par des liaisons est celle de son groupe, 1/(eᵀ W e), W = M⁻¹ sous les liaisons
    (la mobilité de `assemble_group` avec K = M) : une roue articulée sous une caisse pousse la caisse. Et la charge des forces
    explicites (poids, ressorts à la pose actuelle, loi en formule, fluide) règle la raideur à la naissance du contact et le
    plancher de sa détente : une roue que pousse un ressort de suspension (pivot glissant) porte la force du ressort, que sa
    masse effective ne voit pas. Elle ne raidit pas un contact en cours (c'était l'écueil ci-dessus).
  - Résultat : roues posées à 0.03295 m au sol, 0.23295 m sur l'étagère, 0.03299 m suspendues, pour 0.03300 ; la caisse se pose
    en 127 pas au lieu de 260.
- Essais : `a_shelf_one_cell_thick_holds_a_dropped_disc_and_pushes_out_a_block_set_into_it` (échoue avec l'ancienne face :
  bloc à 0.20758 m), `light_wheels_that_carry_a_heavy_body_stay_in_their_contact_skin`.

### Chocs : une seule masse de face (2026-12-16)
- **Quantité de mouvement et énergie non conservées à la traversée d'un choc** (numérique, FORLATER.md S1) : tube de Sod en 400,
  800 et 1600 mailles, plateau de pression à −0.69, −0.72 et −0.73 %, choc 1.1 % trop rapide, quantité de mouvement 0.7 à 0.9 %
  au-dessus de l'impulsion des parois, énergie totale +4e-4. Les écarts ne diminuaient pas en raffinant : le schéma convergeait
  vers une mauvaise solution faible.
  - Cause : la quantité de mouvement est transportée avec la masse de la face, Σ m (`advect_momentum`), mais la projection et les
    forces divisaient par `rho_mix` = Σ m / V (V : volume des masses à la pression du début de la projection). Hors des chocs,
    V − 1 est d'ordre dt² ; à un choc, dt ∇·u ne dépend pas de dx, et la force de pression y agissait comme V ∇p.
  - Remède : `rho_mix` = Σ m, rapportée à la place que les corps laissent au fluide (`fluid_room`), sur le CPU (`refresh_props`)
    et le GPU (`k_refresh`) : un schéma décalé à correction de pression conservatif (Herbin, Kheriji & Latché 2014).
  - Résultat, 400 mailles : plateau à 2e-5, ρ derrière le choc à 1e-4, choc à 0.1 mm de la solution exacte, quantité de
    mouvement à 7e-16, masse à 1e-14, énergie totale à 3e-16 ; à pas libre ((|u| + c) dt/dx jusqu'à 1.2), plateau à +0.02 %.
    L'onde sonore ne change pas (acoustique linéaire).
- Deux essais GPU, à la limite du f32, revus en même temps :
  - **série de pas** (`gpu_step_batch_equals_single_steps`) : le temps d'une série s'additionnait en f32 sur le GPU (jusqu'à ½ ulp
    par pas), quand les pas un par un s'ajoutent en f64 sur l'hôte. Avec S1, le pas varie un peu d'un pas à l'autre et la somme
    f32 n'était plus exacte (2e-8 relatif). Somme compensée (`k_batch_acc`, reste dans `D_B_TLO`) ;
  - **deux couches cisaillées** (`gpu_shears_two_viscous_layers_like_the_cpu`) : la chaleur de l'huile au GPU s'écartait de
    −1.0 à −2.4 % de celle du CPU selon une perturbation de 1e-6 des vitesses des parois (−0.5 à −2.2 % avant S1 : l'essai
    passait par chance). Cause : la conduction entre les couches, à 1e-4 K d'écart, en température f32 (§ 1, GPU). L'essai, qui
    vise la chaleur visqueuse, coupe la conduction : huile −0.99 %, eau −0.18 % ;
  - l'outil `clone_sim` des essais GPU ne recopiait pas les parois mobiles (`no_slip`).
- Essais : `a_shock_tube_conserves_momentum_and_energy_and_matches_the_exact_solution` (nouveau), `sod_shock_tube_probe` (sonde) ;
  diagnostics ignorés `gpu_two_layer_heat_spread`, `gpu_two_layer_heat_one_step`.

### Corps libres : pendule qui gagnait de l'amplitude (2026-12-16)
- **Pendule libre sur un pivot qui remontait plus haut qu'il n'était parti** (numérique, `move_bodies`) : bras d'acier de
  12 × 1 cm dans l'air, maille de 1 cm, lâché à 40° : 40.3° puis 41.9° au bout de deux périodes à pas ≤ 5 ms ; rien à pas
  constant (≤ 1.5 ms).
  - Cause : le corps avançait à la vitesse de la projection précédente, puis la projection le poussait de h_n a_n là où il
    arrivait (Euler symplectique). Cette poussée vaut pour les (h_n + h_{n+1})/2 qui entourent la position ; or le pas suit le
    mouvement (`FREE_BODY_CFL` le raccourcit au bas de la course) : la descente était trop poussée, la remontée trop peu
    freinée. Bilan E − E₀ − W (W le travail de l'air, le même à tous les pas) : +3 % de l'énergie du lâcher par demi-période à
    5 ms, +0.85 % à 2.5 ms, 0 à pas constant.
  - Remède : saute-mouton à pas variable (Störmer–Verlet) : le pas suivant complète la poussée de ½ (h_{n+1} − h_n) a_n (rien à
    pas constant). Départ : la demi-poussée ½ h_0 a_0 que le premier pas n'a pas faite, au troisième pas, a_0 = minmod des deux
    premières poussées (celle de la première projection a un transitoire qui change de signe), avec le déplacement qui manque.
    L'accélération lue par les formules (`acc`) suit : écart des vitesses de dérive sur (h_n + h_{n+1})/2. État en version 30.
  - Résultat : E − E₀ − W ≤ 0.2 % aux extrémités à pas ≤ 1, 5 et 10 ms, amplitudes à 0.03° près d'un pas à l'autre ; chute
    libre à 2.5e-5 m près au bout de 0.2 s (2.8 mm de retard avant) ; deux pendules qui se croisent remontent à 39.9° (40.4°).
- Essais : `a_free_pendulum_on_a_pivot_loses_only_the_work_of_the_air_whatever_the_step` (nouveau),
  `a_steel_disc_falls_freely_in_air` (resserré : position, accélération lue),
  `a_free_plate_on_the_grid_lines_neither_sinks_nor_jumps` et `a_wooden_block_floats_at_the_archimedes_draft` (sensibles au
  départ), `the_forces_on_a_body_split_into_fluid_contacts_law_and_weight` (le bilan des forces est M aₙ, aₙ la poussée de la
  projection, à 1.3e-14 près ; la vitesse change de cette poussée et du complément de la précédente, à 3e-14 près).

### Énergie cinétique du schéma rendue à l'énergie interne (2026-12-11)
- **Énergie cinétique perdue ou créée par le schéma, sans contrepartie** (numérique, AUDIT.md D4) → `mp_kinetic.rs`, et
  `k_kh_*` du GPU. Mesuré sur un pas du jet d'une réserve d'air à 1.5 bar dans une boîte close (40 × 40, 1 cm) :
  - l'advection de la quantité de mouvement en dissipe D = ½ (ρ_n u_n² − Σ F c² − ρ_{n+1} u_{n+1}²) par face (F flux de masse,
    c vitesse transportée ; ≥ 0 en décentré amont, inégalité de Jensen) : −1.7 J/m. Σ D est exactement la perte (208.22 J/m
    sur 208.26 pour tout le remplissage) ;
  - les forces et la projection en dissipent ½ Σ ρ_f (u_{n+1} − u_a)², u_a la vitesse transportée : −2.2 J/m. Pas la seule
    projection, ½ ρ_f (u_{n+1} − u*)² : dans l'eau au repos, la pesanteur ajoute g dt que la projection retire, et cette chaleur
    faisait naître des courants de 1.7e-5 m/s sous des évents ;
  - la remise à zéro de la réserve en crée +5.3 J/m : la masse ajoutée prend la vitesse des faces voisines (½ Δρ u²).

  Ils se compensaient presque (+193 J/kg à 1.5 bar, −122 J/kg à 3 bar), mais pas en raffinant : +937 J/kg en maille de
  0.5 cm, l'énergie cinétique du jet y étant 2.5 fois plus grande.
- **Remède** : les trois termes ensemble, chaque face reçoit sa chaleur pendant le pas, rendue à la fin.
  - D et ½ ρ_f Δu² sont rendus en chaleur ; l'énergie cinétique de la remise à zéro est prise à l'énergie interne (le jet sort
    à la température statique).
  - Une source rend aussi son travail d'écoulement au volume réellement sorti, p_R (Δm/ρ_R − dt ∇·u_{n+1}) : la projection
    compte p_R dt ∇·u_{n+1}, le transport sort la masse à ½ (u_n + u*).
  - Partage entre les deux mailles d'une face au prorata de leurs masses. À parts égales, une maille presque vide qu'un piston
    venait de libérer recevait la moitié de la chaleur d'une face pleine : +1e7 K, et un quart de la charge du moteur ne brûlait
    pas. Dans une maille, entre ses groupes au prorata de leurs capacités ; une perte bornée à la moitié de Σ C T.
  - Les faces entre mailles épinglées (réserve de 2 × 2 mailles) vont aux voisines du domaine au prorata du débit qui sort vers
    elles : les omettre défaisait 69 J/m sur 208.
  - Sources seulement (émetteurs, destinations de téléporteurs) : le fluide qui entre dans un puits part au dehors avec son
    énergie cinétique ; la rendre en chaleur aux voisines faisait 2.5e-5 Pa d'écart dans la cuve qu'un puits vide à 1 m/s.
  - Évents : l'énergie cinétique que leurs faces gardées apportent est prise à l'énergie interne (l'air du dehors est au repos) ;
    leur remise à zéro et leur travail d'écoulement non. Une remise à zéro y jette l'air de la boîte rentré dans l'évent, avec
    son énergie cinétique ; et le travail d'écoulement, avec les ±100 m/s d'un évent (§ 1), valait −12 kJ/m.
  - Réglage `kinetic_heat` (vrai ; faux : comportement d'avant, pour comparer).
- **Résultat** (boîte emplie par une réserve, écart à h₀ Δm) : 1.5 bar, −153 J/kg (1 cm), +59 (0.5 cm ; +937 sans) ; 3 bar,
  +531 et +594, indépendants du remède (§ 1). GPU : −160 et +929 en 1 cm.
- **Essai du moteur à hydrogène chaotique** (`a_spark_in_the_compressed_charge_drives_the_crank`) : étincelle à 355°, le noyau
  allumait de justesse, et 0.5 K sur la charge décidait de la combustion (20.5 °C : pic de 1.46 MPa ; 21 °C : presque rien).
  Étincelle à 340° : toute la charge brûle de 19.5 à 21 °C (3.0 à 3.35 MPa).
- **Chaleur visqueuse dans une maille couverte par un corps** (numérique, `apply_implicit_viscosity`, `add_viscous_heat`).
  - Cause : la viscosité implicite part de la vitesse qui équilibre la pression du pas précédent, u* − dt ∇p/ρ_f. Autour d'une
    maille couverte à 1 − 2e-6, ρ_f (masse du fluide par volume de maille) tend vers 0 : 7.8e3 m/s. Sa chaleur visqueuse
    portait une maille voisine couverte à 1 − 6e-15, qui gardait 1.2e-6 kg/m³ d'air, à 6e6 K (pas refait, poche de gaz du
    moteur ; le remède ci-dessus changeait juste assez la trajectoire pour y tomber).
  - Remède : la vitesse de la projection, A (u* − dt ∇p/ρ_f) + A (1 − A) V_corps (A l'ouverture de la face) ; et la chaleur
    visqueuse au prorata de la part fluide de la maille, (1 − β) Φ (un mouvement rigide ne déforme pas). 293 K au lieu de 6e6.
- Essais : `a_reserve_gives_a_closed_box_its_total_enthalpy` (cas en 0.5 cm : échoue sans le remède),
  `air_and_water_at_rest_stay_at_rest_under_vents_at_several_heights` (eau au repos sous des évents),
  `a_gas_pocket_pinched_between_engine_parts_keeps_a_sane_pressure`, `a_spark_in_the_compressed_charge_drives_the_crank`.

### Leidenfrost : film de vapeur, gel (2026-12-11)
- **Goutte de lave à 1400 K qui tombe dans l'eau** (8 mm, maille de 2 mm, `hot_drop_into_water_diag`) : jets à 82 m/s, 3.6 bar.
- **Pas de film de vapeur** (physique) → ébullition en film dans une maille mixte (`mp_film.rs`).
  - Cause : l'eau prise dans une maille de lave était portée à 600 K en un pas, puis vaporisée d'un coup avec la chaleur de la
    lave (χ ≈ 0.7) ; sans le film, 51 bar et 71 m/s.
  - Modèle : film dès que la température de contact T_c = (e_h T_h + e_l T_l)/(e_h + e_l), e = √(k ρ c), dépasse
    T_MFB = 27/32 T_crit (Spiegler 1963 ; 546 K pour l'eau, T_crit dans les matériaux, `t_crit`). Il est placé en série avec la
    conduction du groupe chaud vers l'interface : h_FB = h_c + ¾ h_r (Bromley), h_c de Berenson, h_r à ε = 0.85 ; 295 W/(m²·K) à
    1400 K, 204 à 600 K. Le liquide chaud ne prend plus part à la chaleur latente : l'eau ne bout qu'avec ce qui traverse le film.
  - Conductivité de la vapeur d'eau : constante (0.0248 W/(m·K)) → Sutherland, S = 848 K (IAPWS : 0.0248 à 373 K, 0.0435 à
    600 K, 0.064 à 887 K), comme les autres gaz ; h_FB valait 213 W/(m²·K) à 1400 K. Dans les gaz brûlés (0.14 W/(m·K) à 2200 K
    au lieu de 0.0248), la flamme de méthane passait de 0.390 à 0.439 m/s : A de son mécanisme global recalé sur S_L = 0.38,
    1.5e10 → 1.12e10 (S_L ∝ √A), 0.382 m/s. Celui de H2 (calé sur 2.2 m/s) n'a pas d'essai de vitesse : non remesuré.
  - Lave à 1400 K contre l'eau à 99 °C, en 1 ms : 1.28e5 J/m³ cédés (le film seul en laisserait passer 1.51e5 ; sans film,
    8.3e5) ; huile à 450 K : pas de film. GPU : même modèle (`thermo.wgsl`, `film_cond`).
- **Gel qui laissait un déficit d'énergie au liquide** (informatique) → `fusion_step` (et `k_fusion` du GPU).
  - Cause : une trace de lave refroidie à 618 K par l'air gelait toute ; le reste de son énergie (négatif : sa chaleur latente
    ne suffisait pas à la ramener à T_f) ne passait au solide qu'après le test de fusion. Le solide, lu sans ce déficit, refondait
    un peu, et le liquide qui renaissait en héritait : lave à −1316 K, pas refusé à tout dt, divergence à t = 0.018 s (vu avec le
    limiteur écarté ci-dessous).
  - Remède : liquide tout gelé, son reste d'énergie passe au solide avant le test de fusion, lu sur l'énergie du solide.
- **Résultat** (goutte de lave) : 35 m/s et 1.25 bar au plus, lave à 1392 K à 0.3 s ; sans le film, 71 m/s et 51 bar. Les pointes
  qui restent ne sont pas de l'ébullition : traces de lave chauffées par la viscosité (§ 1, « Traces très visqueuses »).
- Écarté : un limiteur de l'énergie sortante de l'advection (`plic_sweep`), pour le principe du maximum. Les faces d'une ligne
  sont appliquées l'une après l'autre : une donneuse presque vide qui reçoit par une face du fluide plus chaud, puis en perd
  presque toute la masse par l'autre à sa température du début du balayage, garde tout l'écart d'énergie. L'énergie spécifique
  de la bande, ε_f, était rapprochée de celle du contenu courant, ε_c + w (ε_f − ε_c), w ∈ [0, 1] le plus grand qui garde le
  reste entre les énergies aux températures extrêmes en jeu (conservatif). Sur la goutte de lave il ne changeait presque rien
  (43 m/s au lieu de 35, traces à 3452 K au lieu de 3907) ; il faisait refaire un pas à la poche de gaz du moteur (état
  invalide), écartait le CPU du GPU dans un lit de charbon percolé, et aucun essai court ne reproduisait le dépassement sans lui.
- Écarté : la chaleur visqueuse d'une maille mixte au prorata des capacités (même élévation de température pour tous les groupes)
  au lieu de α_k μ_k. Les traces de lave restaient bien plus froides, mais pas les pointes de vitesse (48 m/s). Le GPU s'écartait
  du CPU dans les mailles mixtes, en f32 : chaleur de l'huile de deux couches cisaillées −2.4 % au lieu de −1.3 %. Et la chaleur
  vient de la viscosité que la trace donne à la maille.
- Essais : `film_boiling_coefficient_of_water_has_the_textbook_size`, `a_vapour_film_keeps_lava_from_heating_water_at_once`,
  `a_frozen_trace_of_lava_hands_its_energy_deficit_to_the_basalt` (sans le correctif : lave refondue),
  `gpu_freezes_water_wax_and_lava_like_the_cpu` (film sur le GPU), `methane_air_laminar_flame_speed_and_adiabatic_temperature`.

### Corps : plaque libre posée sur les lignes de la grille (2026-12-10)
- **Une plaque libre de la densité de l'eau, ses côtés sur les lignes de la grille, coulait d'un coup** (14 × 8 cm, maille de
  1 cm : immobile à 2e-7 m près pendant 0.75 s, puis 0.16 m/s vers le bas ; plus légère de 4e-3 kg/m³, elle coulait dès le
  départ) → dès que son côté du bas passait la ligne de 5e-9 m vers le haut, la rangée de mailles qu'il borde était couverte au-delà
  de 1 − FLUID_TRACE : maille hors de la projection, toutes ses faces fermées. Le morceau du bord y gardait SA pression
  (`body_couplings`), celle d'une maille isolée, dans la force et dans la jacobienne du couplage monolithique : la force du fluide
  tombait à −1.7 fois le poids. Le morceau est en fait posé sur la ligne (à moins de FLUID_TRACE·dx) et compte maintenant pour la
  maille fluide de l'autre côté (`push_target`), comme un morceau posé exactement sur elle ; la maille couverte garde sa pression
  seulement quand le morceau est caché dans un autre corps (sa pression y est prolongée, `refresh_hidden_pressure`).
- Après : plaque neutre déplacée de 3.3e-7 m en 1 s ; plus légère de 4e-6 de sa densité, elle monte sans à-coup, 6.4e-6 m en 1 s
  et 1.38e-5 m/s, soit (Δρ/ρ) g/(1 + C_a) avec C_a ≈ 1.8 dans la cuve (15 cm de large de part et d'autre). Essai :
  `a_free_plate_on_the_grid_lines_neither_sinks_nor_jumps`.

### Bords ouverts : sortie convective essayée et écartée (2026-12-10)
- **Essai** : sortie convective sur la pression, ∂δp/∂t + w (δp − δp_c)/(dx/2) = −δp/τ (Orlanski 1976, rappel vers l'ambiant comme
  Rudy et Strikwerda 1980), implicite, τ = temps de passage ; la pression du bord reste imposée, le bilan de masse aussi.
- **Mesure** : tourbillon écranté (v_θ = 117 r e^(−r²/a²), a = 1 cm, 0.5 m/s au plus) porté à 1 m/s vers un bord droit ouvert,
  domaine de 240 × 120 mm, maille de 2 mm. Bord ouvert actuel : après sa sortie, |vy| < 3.5e-6 m/s à 0.3 s et vx de sortie à 1 ±
  1e-4. Sortie convective : |vy| 0.013 m/s et vx de sortie à 0.978 à 0.3 s — la dépression emportée par le tourbillon reste au
  bord pendant τ (0.24 s) et freine la sortie. Une impulsion acoustique de 675 Pa sur un bord ouvert ne laisse pas d'écho
  mesurable (l'implicite l'amortit).
- **Écartée** : le bord ouvert actuel (Bernoulli à l'entrée et à la sortie, hydrostatique de l'ambiant, do-nothing tangentiel)
  laisse déjà sortir les tourbillons sans réflexion visible ; une vitesse convectée d'Orlanski aurait en plus besoin d'une
  correction de flux (bilan de masse d'un domaine liquide).

### Réserves : énergie du fluide sorti sur le GPU (2026-12-10)
- **GPU : une réserve apportait 8.6 % d'énergie de trop** (boîte rigide de 40 × 40 cm emplie d'air par une réserve à 1.5 bar :
  +25.6 kJ/kg au-delà de l'enthalpie d'arrêt h₀, boîte 7 K trop chaude, jet à 296 m/s) → le GPU traitait les faces d'une réserve
  comme celles d'un évent, sans advection de la quantité de mouvement : son fluide, à T0, sortait avec ½ w² en plus de h₀ → faces
  advectées comme sur le CPU (k_mom, `is_vent`) : le fluide de la réserve entre au repos, le jet naît du travail de la pression ;
  +374 J/kg (0.13 %) à 1.5 bar, +215 J/kg à 3 bar, comme le CPU (+194 et −122).
- Écartés, mesurés sur le CPU : faces non advectées et fluide sorti à sa température statique T0 − w²/(2 cp) (juste en principe,
  e(T_s) + p_s/ρ_s + ½ w² = h₀) : −1.2 kJ/kg à 1.5 bar, mais −10.4 kJ/kg à 3 bar (et +7 % de pression au-delà de la réserve), et
  un évent qui emplit une boîte de 0.6 bar à 1 atm la laisse 11 K trop froide au lieu de 3 K : l'advection dissipe une partie de
  l'énergie cinétique des jets rapides sans la rendre en chaleur (défaut connu, § 1) ; faces advectées et réserve à sa pression
  d'arrêt p0 : jet supersonique (479 m/s à 3 bar), boîte à 1.62 bar pour une réserve à 1.5.
- Essai : `a_reserve_gives_a_closed_box_its_total_enthalpy` (CPU et GPU, à 1.5 et 3 bar).

### Réserves : fuite par diffusion (2026-12-10)
- **Une réserve de gaz faisait monter une boîte fermée au-dessus de sa pression** (collecteur fermé de
  `experiences/vrai_moteur_4_temps.exp`, réserves à 1 atm : 1.02 → 1.05 bar en 0.14 s entre deux admissions) → la diffusion de
  Fick échange des masses égales (Σ_k J_k = 0), pas des volumes : l'hydrogène sorti de la réserve emportait 14.5 fois plus de
  moles que l'air qui y entrait, cet air était détruit à la remise à zéro de sa composition, et l'excès de volume ne pouvait pas
  revenir par des faces qui ne laissent rien entrer → les faces d'une source (émetteur, destination d'un téléporteur :
  `is_source`) ne diffusent plus, sur le CPU et le GPU ; un évent, à faces libres, diffuse toujours.
- Réserve d'hydrogène de 4 × 4 cm dans 20 × 20 cm d'air, 0.5 s : la boîte montait de 1.7 % (101 325 → 103 075 Pa, 1.6e-5 kg/m
  d'hydrogène sorti), CPU et GPU ; elle reste à 101 325 Pa (GPU : à 0.004 Pa près, 4e-11 kg/m).
- Moteur 4 temps, 1.5 s : collecteur au plus à 1.019 bar au lieu de 1.055 (réserves à 1 atm), à 1.20 bar en régime au lieu de
  1.11 à 1.25 (réserves à 1.2 bar).
- Essai : `a_gas_reserve_does_not_leak_by_diffusion_into_a_closed_box`.

### Audit : constats N1, N2 et N4 (2026-12-10)
- **Corps libres : Newton linéaire**, souvent au plafond de 4 itérations (clapet flottant : 100 projections sur 109 ;
  flotteurs : toutes), résidu final jusqu'à 1e-3 du premier → la force du fluide sur un corps (morceaux de son bord, J) et le
  volume qu'il déplace (faces, F) ne sont pas discrétisés par le même opérateur : le système couplé prenait F W Fᵀ pour la
  jacobienne F W Jᵀ → jacobienne exacte, non symétrique, résolue par GMRES préconditionné à droite par le même V-cycle :
  2 itérations de Newton par projection, 2.1 à 2.8 fois moins d'itérations internes, résidu final au plus 5e-9 (clapet) et
  2.4e-8 (flotteurs) du premier (AUDIT.md N1).
- **Poche de gaz pincée entre les pièces d'un mécanisme** (moteur à air comprimé : p jusqu'à 3e8 Pa, 30 pas refaits pour un état
  invalide en 1 s, dt de 2.3e-7 s) → la place que la projection prévoyait de voir prendre aux corps, linéaire en leurs vitesses,
  dépassait celle des mailles presque couvertes où des pièces se recouvrent dans des plans différents (jusqu'à 220 fois) → bornée
  par la place de la maille (`body_room_rate`) dans la projection, le travail de pression et la place prévue ; le fluide en trop
  d'une maille presque fermée est pris à la plus basse des deux pressions : aucun pas refait pour un état invalide, p max
  4.3e5 Pa, dt min 1.1e-5 s (AUDIT.md N2).
- **GPU : une boîte fermée pleine de liquide, sans gaz, divergeait** au pas par défaut (p jusqu'à 4e12 Pa, masse d'eau +28 %) →
  opérateur de pression f32 sous forme diagonale, d x_c − Σ a x_nb : l'arrondi de d = s + Σ a perdait s = κ/dt, et l'opérateur
  devenait indéfini au-delà de c dt/dx ≈ 1 000 → forme différence s x_c + Σ a (x_c − x_nb) et gradient conjugué flexible
  (Notay 2000) : la même boîte tient à 5 ms, avec moitié moins d'itérations à 1 ms (AUDIT.md N4).
- Essais : `newton_converges_in_two_iterations_with_free_bodies`,
  `a_gas_pocket_pinched_between_engine_parts_keeps_a_sane_pressure`, `gpu_keeps_a_closed_box_of_water_at_rest_at_large_steps`.

### Émetteurs : des sources qui ajoutent du fluide (2026-12-10)
- **Un émetteur sans vitesse remplaçait le fluide au lieu d'en ajouter** : maille épinglée à faces libres, réservoir à deux sens à
  la pression de sa pose, qui avalait ce qu'on poussait vers lui (une buse et une telle réserve dans une boîte fermée : la boîte
  restait à 1 atm, la réserve avalant tout ce que la buse ajoutait) → réserve à sa pression (protocole `à p`, sinon celle du
  lieu), faces en clapets sans seuil vers le dehors : la même boîte garde 1.3 bar à 1e-9 près, une réserve à 1.5 bar emplit une
  boîte fermée jusqu'à 1.52 bar et s'arrête. Une pression qui suivrait celle des voisines pompait : avec des faces à sens unique,
  le bruit acoustique ouvrait une face à chaque pas (boîte à 1.5 bar montée à 1.65 bar en 0.4 s).
- **Une buse gardait la pression de sa pose** (1 atm dans une boîte fermée montée à 1.05 bar : l'air créé avait la masse
  volumique d'1 atm) → les mailles épinglées sans pression propre (buses, puits, téléporteurs) prennent la moyenne de leurs
  voisines fluides non épinglées.
- **La réserve n'agissait qu'au second pas** (ses clapets décidés sur la pression d'avant sa pose : un pas entier de 10 ms faces
  fermées) → sa maille est mise à sa pression dès la pose.
- **GPU : évents et réserves perdaient des recentrages de pression** : leur pression, relative à la référence p_ref, était dans la
  partie statique de l'état ; une série de pas refusée rendait l'ancienne référence sans annuler les recentrages des pas acceptés
  de la série (une réserve à 1.5 bar perdait 15 kPa en trois retours arrière : boîte arrêtée à 1.39 bar, 1.52 sur le CPU) → dans
  la partie persistante, rendue avec l'instantané : 1.52 bar.
- Essais : `a_nozzle_adds_its_fluid_at_the_local_pressure_and_fills_a_closed_box`,
  `a_reserve_fills_a_closed_box_up_to_its_pressure_and_never_swallows`,
  `on_the_gpu_a_reserve_fills_a_closed_box_up_to_its_pressure_too`,
  `a_fluid_filled_at_a_pressure_has_it_at_the_top_of_the_zone_and_its_weight_below`,
  `the_pressure_of_a_fluid_is_read_next_to_its_temperature_and_checked`.
- Effet sur les exemples : `experiences/ecoulement.exp` (réserve d'eau dans un domaine ouvert) donne 35.5 kg/m d'eau à 1 s au
  lieu de 32.8, à 2.7 m/s au plus au lieu de 7.3 (la chute libre de 26 cm donne 2.3 m/s), en 639 pas au lieu de 1 087 ; la chambre
  fermée de `experiences/valve.exp` ne s'emplit plus (0.1 kg/m d'eau au lieu de 4.3 : la réserve en avalait l'air).

### Audit numérique : corrections (2026-12-10)
Détail, méthodes comparées et essais : AUDIT.md § 12.
- **Vitesse parasite aux fronts thermiques** (+7.5 % à un front 293 → 600 K, +14 % → 1200 K, sans convergence en dt) → la masse
  d'une bande de gaz était lue à la masse volumique moyenne de la donneuse, son énergie à la température reconstruite à la face
  → masse prise à cette température : vitesse exacte à 1e-5 m/s près (A1).
- **Vitesse tangentielle figée au bord ouvert de sortie** (rangée du bord environ 100 fois trop rapide, 1 s pour l'oublier au
  lieu de 0.02) → flux de quantité de mouvement des bords omis → flux décentré : 1e-2 → 2.6e-8 m/s (A2).
- **Cisaillement parasite à un bord ouvert** (Couette ouvert : vitesse du bout à 15 % de U, |v| 16 % de U, 1400 Pa/m de gradient
  parasite) → traction nulle aux nœuds du bord → partie tangentielle de la condition « do-nothing », τxy = μ ∂u_t/∂n : 2.9e-3 U
  au bout, comme au milieu (N6).
- **Ballottement qui gagnait de l'énergie** (jusqu'à +40 %, air à 1 m/s au-dessus de la surface) → la pesanteur d'une face
  d'interface prenait le potentiel au centre de la face : dans la rangée d'une surface inclinée, accélération g s/(2ā) au lieu de
  g s → potentiel pris sur le segment PLIC (pesanteur « réduite ») : énergie à 3 % près, période à 0.8 % de la théorie. Avec lui,
  un clapet fermé sous une surface libre ne reçoit plus 24.4 Pa de poussée parasite (N3).
- **Courants parasites d'une goutte au repos qui croissaient sans fin** (6.8e-2 m/s en 0.43 s) → force capillaire de l'état
  d'avant le transport : Euler explicite du couple (interface, vitesse) → force de l'état transporté (Euler symplectique) :
  bornés à 4–9e-3 m/s à tout pas, saut de Laplace à 0.44 % (B2). Courbure : hauteurs sans contrôle, une bulle sous-maille sous
  une surface plane la courbait (1.27 /maille) → fonctions de hauteur de Popinet, d'ordre 2, parois à 90° (B1).
- **Air trop entraîné par un liquide visqueux** (Couette à deux couches à 5 % de ΔU) → viscosité des nœuds en moyenne
  arithmétique → harmonique, et terme −⅔ μ ∇·u : 4e-5 (B3). **Gaz très visqueux qui divergeait en viscosité explicite**
  (538 m/s en 200 pas) → pas borné à 0.2 ρ dx²/μ, au-dessus de la borne de von Neumann du tenseur complet (0.1875) → 0.15 (B4).
- **Interdiffusion H₂–N₂ à 3 % de la solution exacte, limiteur actif** → moyenne arithmétique des masses aux faces (une maille
  d'hydrogène voisine de l'air échangeait comme si elle était 8 fois plus dense) → moyenne harmonique de m D, borne par maille :
  2e-4, limiteur jamais actif ; flamme de méthane 0.384 → 0.390 m/s (D2).
- **Cellule d'air dans l'eau sortie des températures de ses voisines** (274.5–305.8 K entre 300 et 303 K) → borne des sous-pas
  de conduction sans le facteur 2 de la moyenne harmonique → borne de Gershgorin par nœud : 300.0–303.0 K (D1).
- **Fermeture des liquides incohérente avec leur énergie** (échauffement par compression prévu 1300 fois trop grand, son de
  l'eau à 1487 m/s) → compressibilité isentropique thermodynamique, alors que e ne dépend que de T → fermeture tirée de e(T) :
  1482 m/s, celle des coefficients de Tait (C5).
- **Énergie dissipée par la viscosité perdue** → Φ = τ : D rendue à l'énergie interne (D4).
- **Transport** : normales de Youngs du premier ordre → MYC, d'ordre 2 (A6) ; aire PLIC, annulation à 1.2e-7 près → forme
  linéaire, 1e-16 (A7) ; quantité de mouvement antidiffusive, écrêtée 3.9 fois par pas dans un barrage → facteur ½(1 − ξ) et
  pente MC : 1.2 (A3).
- **GPU** : pression f32 bruitée dans les gaz loin de 1 atm (lit de sable sous l'air : 1e-2 K d'écart au CPU par pas) →
  référence de pression recentrée (N5) ; pilote AMD qui perdait une valeur absolue (cavité entraînée : 3.8e-4 m/s d'écart au CPU
  en un pas) → réécrit, 1.9e-7 ; Newton non convergé accepté → pas refait ; borne de la viscosité explicite appliquée sans
  viscosité ; petites chaleurs absorbées par l'arrondi f32 → somme compensée (N7).
- **Rendu de la vorticité** : bruit d'arrondi affiché à 6 % de l'échelle (flamme plane) → plancher relatif (N8).
- **Coûts** (résultats identiques au bit près, sauf C1, C3 et P4, qui changent les itérés sous la même tolérance) : pression −22 à
  −38 % d'itérations (C1, C2, C3) ; frottement préconditionné par multigrille (lit fluidisé 320 × 240 : 1314 → 620 ms par pas) ;
  diffusion des espèces réécrite (flamme : 1111 → 869 ms) ; boucles parallèles, tampons persistants (P2, P5, P6). Pas complet
  à 320 × 240, médiane de 4 passes : −1 à −33 % sur 1 fil, −8 à −27 % sur 8 fils (flamme −29 et −23 %, feu de charbon −33 et
  −27 %) ; les corrections ajoutent du travail aux postes des forces (B3, D4, N3) et de la conduction (D1).

### Percolation : grilles d'une maille, maille en amont (2026-12-07)
- **Air chauffé de 9.6 K juste en amont d'une grille, débit à travers elle 10 % au-dessus d'Ergun** (gaine d'air, grille d'une
  maille à trous de 1 mm sous 20 Pa : 0.126 m/s pour 0.114 ; flux de Darcy de 0.109 et 0.118 m/s sur ses deux faces en régime
  établi) → deux causes. (1) La correction d'Ergun (terme en q²) était évaluée au gradient Δp/dx de la face, alors qu'entre une
  maille poreuse et une maille libre toute la chute se fait sur la demi-maille poreuse : gradient 2 Δp/dx. (2) `percolate` lisait
  le fluide de la maille amont en m/α, α étant celui d'avant l'advection du pas : en amont d'une grille, où le mélange entre sans
  pouvoir sortir, la maille est trop pleine (m/α 12 % au-dessus de ρ) et le volume q dt emportait 12 % de masse de trop ; la
  projection compensait en abaissant q, d'où une divergence parasite de part et d'autre de la grille, que le travail de pression
  changeait en chaleur → gradient doublé sur les faces poreuse–libre ; fluide de la donneuse mesuré par son volume
  Σ m_k / ρ_k(p, T_k) (CPU et GPU) : 0.11402 m/s pour 0.11402 (Ergun), air en amont à 0.0002 K
  (`a_membrane_lets_gas_through_at_the_ergun_rate_of_a_grille`). Lits de grains : chiffres de MESURES.md inchangés à 0.5 % près.

### Corps : masse ajoutée qui croissait d'un pas à l'autre (2026-12-04)
- **Masse ajoutée apparente qui croissait d'un pas à l'autre** (disque lâché dans l'eau : C_a 0.91 au premier pas, 1.08 au 8e,
  1.15 au 40e, au même rythme à tout pas de temps) → la projection donne au fluide d'une face partiellement couverte la vitesse du
  mélange transporté : son glissement par rapport au corps perdait à chaque pas la part 1 − A (A l'ouverture de la face), quels
  que soient le pas et la viscosité, et le fluide des faces coupées suivait peu à peu le corps, qui paraissait grossir d'une
  demi-maille → les faces au moins à moitié ouvertes gardent le glissement de leur fluide, ajouté au débit prédit
  (`cut_face_slip`) ; les faces surtout couvertes gardent le non-glissement étalé sur une maille, sans quoi leurs petites mailles
  se vident ou débordent (canal autour d'un disque fixe fermé à 8 % près, barrage contre deux corps à 5.8 m/s)
  (`a_disc_dropped_in_water_keeps_its_added_mass_from_step_to_step` : C_a 0.95 à 1.02 du 2e au 40e pas).
- Traînées remesurées (SOLID.md § 8) : disque fixe à Re = 20 et 40, C_D 1.89 → 1.99 et 1.42 → 1.51 (Dennis & Chang : 2.05 et
  1.52) ; disque tiré, 1.93 → 1.96 dans un domaine de 45 × 15 diamètres, 2.06 → 2.09 dans un canal de 10 diamètres (2.11 →
  2.17 à 20 mailles par diamètre ; le canal relève la traînée d'environ 0.13) ; disque qui sédimente dans l'huile, +6.0 % →
  +3.7 % ; disque accéléré, C_a aux pas 2 à 8 à pas de 0.25 ms, 0.98–1.06 → 0.95.
- Essai du temps moteur : pression relevée toutes les 0.25 ms au lieu de 1 ms, le pic, bref, pouvant tomber entre deux relevés
  (2.24 MPa relevés pour 2.38) ; à relevé égal, 2.50 → 2.38 MPa au plus, vilebrequin relancé jusqu'à 4093 → 4069 °/s.

### Corps : poches de mailles vides, traces des mailles couvertes (2026-12-03)
- **Poche de mailles presque vides au bord d'un corps en mouvement** → seule une voisine remplissait une maille dont le fluide
  n'occupe plus la moitié de sa place ; au fond d'une poche, presque vide elle aussi, elle ne lui donnait presque rien (moteur
  4 temps : 48 000 sous-pas de conduction demandés) → la remplit la maille du côté du fluide la plus proche qui soit remplie au
  moins à moitié, de proche en proche à travers la poche ; une donneuse cède au plus la moitié de son fluide, partagée au prorata
  du manque et comptée aux débits de chaque face du chemin (`a_pocket_of_nearly_empty_cells_beside_a_moving_body_is_refilled` :
  maille du fond remplie à 0.36 de sa place, 2e-9 avant).
- **Pas refusés, trace d'une maille couverte sous zéro kelvin** (moteur 4 temps : −31 K à 0.012 s) → chaque corps échangeait sa
  chaleur avec les mailles qu'il borde à partir de leur température du début du pas : une trace que bordent le vilebrequin et sa
  bielle, de capacité quasi nulle, était tirée deux fois jusqu'à l'acier (577 K → −31 K) → chaque corps part de la température que
  lui laissent les précédents (`a_trace_between_two_bodies_takes_their_temperature_without_overshooting` : 600 K → 300.02 K,
  0.06 K avant).
- **Trace à 2316 K après le transport** (même moteur, 0.088 s ; l'échange avec l'acier la passait ensuite sous zéro) → le
  balayage reconstruit à la face (ordre 2) la température et la composition du fluide qui part ; une maille presque couverte que
  le balayage vide à 99.9 % gardait l'écart, quelques kelvins, multiplié par mille → une maille qu'un corps couvre en partie et
  que le balayage vide de plus de moitié envoie son fluide à sa température et à sa composition ; sans corps, rien ne change
  (`a_cell_drained_by_the_transport_keeps_its_temperature` : 350 K gardés, 22 828 K avant).
- Moteur 4 temps sur 5 s (relevé `stats`) : 12 pas refaits → 7, tous à l'ouverture de la lumière d'échappement (jet de 15 m/s
  au-delà du nombre de Courant d'un pas choisi lumière fermée, repris à dt/4) ; allumé à chaque cycle, 6 → 6, tous à la lumière
  (avant : deux traces). Les poches n'en causaient aucun.

### Pas refusé : retour au bit près (2026-12-03)
- **Chaleur du frottement des grains comptée par les essais refusés** → ce relevé cumulé gagnait celle de chaque essai refait, et en
  prédicteur-correcteur celle du prédicteur (deux fois par pas) ; après une divergence, les itérations de Newton et du frottement
  affichées étaient celles du dernier essai raté → elles reviennent avec l'état, comme le volume du changement de phase. Un pas
  refusé à tous ses essais rend l'état au bit près, forces des corps, ressorts des contacts et débits suivis compris, dans les 18
  scénarios et deux scènes à corps (contacts, corps chaud, vilebrequin dans une flamme)
  (`a_refused_step_leaves_the_state_exactly_as_it_was`). Le GPU garde son état dans ses tampons et ne pose ces relevés qu'au pas
  accepté.

### Tas de poudre sur un bas ouvert : bords ouverts et changements d'état (2026-12-03)
- **Tas de poudre noire qui diverge dès le lancement dans la fenêtre multiphasique**, pas dans la fenêtre d'expérience : l'écran de
  départ y ouvrait le bas (« Outlet »), et le gaz qui sortait par ce bord au pied du tas accélérait sans fin — 1000 m/s en 18 pas,
  puis pas effondré (1e-12 s) et divergence au 29e, à toute taille de grille (16 × 16 mailles pour 100 × 100 pixels en précision 10,
  comme 100 × 100), avec les matériaux de l'utilisateur comme avec ceux par défaut → l'advection de la quantité de mouvement ne
  touche pas les faces du bord : la seule pression accélérait celle où le fluide sort, tant que la maille voisine restait au-dessus
  de la pression du dehors (gaz produit sur place) → à une face où il SORT plus vite que le centre de la maille, sa pression
  statique gagne ½ ρ (w² − w_c²) (Bernoulli depuis le centre ; vitesses prédites, fixes pendant la résolution ; CPU et GPU). Sortie
  sous 500 m/s ; sans sol, le souffle chasse 92 % du tas par le bas avant qu'il brûle
  (`a_gunpowder_heap_on_an_open_bottom_has_no_runaway_jet`).
- **Pas refaits en série** (100 × 100 à bas ouvert, dès 7 ms : 291 sur 1400 pas) → une trace d'eau de masse dénormale (3e-321 kg/m³)
  a, dans l'échange entre groupes, une capacité plafonnée à 1e-300 J/K : a = dt G/C débordait, (T + a T_i)/(1 + a) = ∞/∞ = NaN, que
  l'échange avec les grains propageait à la maille puis à la projection → T_g = T_i au-delà de a = 1e300 (le GPU écrivait déjà
  T + (T_i − T) a/(1 + a)) (`a_denormal_trace_group_takes_the_interface_temperature_without_nan`).
- **Pas refusé à tout dt** (100 × 100 à bas ouvert, 11 ms : eau liquide à −35 K) → la chaleur latente d'une évaporation se partage
  entre le liquide et les groupes qui lui sont couplés au prorata de leurs capacités, mais celle du liquide, prise d'avant le
  transfert, n'était portée que par le liquide qui reste : 97 % d'une eau évaporée d'un coup (Dalton), les autres groupes refroidis
  de 10 K, le reste d'eau de 330 K → capacité du liquide qui reste (C_l − dm c_l), dans le partage comme dans l'équilibre de
  Dalton ; CPU et GPU (`the_last_drops_of_an_evaporating_liquid_cool_no_more_than_the_air_around_them`).
- **Pas refusé à tout dt** (100 × 100 à bas ouvert, 18 ms : poudre à 39 K dans des fumées à 2000 K) → les grains prenaient leur part
  χ C_g de la chaleur latente de l'eau qui s'évaporait à côté d'eux, comme le gaz, mais ne la regagnaient que par leur surface
  (`exchange_grains`, ~1 s) : 22 K de moins à chaque évaporation → les groupes granulaires restent hors du partage (λ fini), comme
  `exchange_heat` les laisse déjà ; CPU et GPU (`grains_beside_evaporating_water_give_it_no_latent_heat`). Le 100 × 100 à bas ouvert
  tient désormais 1400 pas (62 ms) sans pas refait. Le bas fermé non plus (1400 pas, 20 ms).

### Corps et mécanismes : moteur 4 temps (2026-12-03)
- **« Divergence » sans que le pas baisse** (`vrai_moteur_4_temps.exp`, 0.09 s) → le transport avait vidé de sa trace une maille
  entièrement couverte ; sa masse volumique nulle donnait un pas nul à la borne de viscosité près des corps, nul aussi à dt/1024 →
  les mailles entièrement couvertes, aux faces fermées, n'entrent plus dans cette borne.
- **NaN dans tout le domaine** (même moteur, vers 0.4 s) → une pièce découvrait une maille qu'une autre couvrait sans qu'une face y
  porte de fluide (4e-11 de fluide pour 8e-3 de place) : capacité quasi nulle derrière des faces ouvertes, 890 000 sous-pas de
  conduction demandés, bornés à 2000 → sa voisine du côté du fluide la remplit (`carry_fluid`) ; au plafond de sous-pas, les liens
  des nœuds trop raides sont ralentis au rapport que permet le sous-pas (`conduct`).
- **Mécanisme perdu après un pas refait** (même moteur, 2.41 s : mesures du vilebrequin vides jusqu'à la fin, le fluide continuait
  sans moteur) → le retour en arrière ne rendait pas les forces du fluide sur les corps ; refait à dt/4, le pas faisait avancer le
  vilebrequin libre avec celles, NaN, du pas raté → elles reviennent avec l'état ; un corps ou un mécanisme non fini rend l'état
  invalide.

### Corps : symétrie (2026-12-03)
- **Disque qui sédimente au milieu d'une cuve, qui tourne et dérive** (0.25 rad/s et 1.1 mm sur 28 cm ; 0.15 rad/s avant le bilan de
  volume) → sur la diagonale d'un disque centré sur un nœud, deux voisines du côté du fluide sont à égalité exacte, et l'arrondi des
  fractions départageait une maille et sa symétrique différemment (`push_target`) : poussé de biais dès le premier pas (5.6e-4 N/m),
  le disque tournait → à égalité près de 1e-9, la première direction l'emporte des deux côtés : 1e-12 m sur 28 cm, 6e-9 rad/s.

### Corps : bilan de volume des mailles balayées (2026-12-03)
- **Bruit de pression des corps en mouvement dans l'eau, traînée fausse, sédimentation trop lente** : un disque qui suit le courant
  (où toute force est un défaut) recevait de −12 à +10 ½ρU²d d'un pas à l'autre selon sa place dans sa maille ; un disque tiré à
  Re = 20 traînait C_D 2.68 à 10 mailles par diamètre et 1.61 à 20 (2.05) ; un disque libre sédimentait 23 % trop lentement ; le
  niveau de pression d'une cuve fermée d'eau où coule un disque oscillait de ±26 kPa → le fluide balayé dans une maille passait
  aussitôt à UNE voisine (`push_fluid`) : juste en somme, faux maille par maille, la projection corrigeait l'écart à chaque pas →
  le fluide qui avance avec le corps passe chaque face, moins l'aire exacte du corps qui la traverse pendant le pas
  (`carry_fluid`) ; la projection tient la divergence du mélange fluide + corps : C_D 2.06 et 2.11 (1.93 dans un domaine ouvert,
  comme un disque fixe), disque qui suit le courant à moins de 0.001 ½ρU²d, cuve fermée à ±1 kPa, saut de pression d'une sonde
  près d'un disque tiré 9.87 → 0.23 Pa.
- **Fausse source où deux corps de groupes différents se croisent** (15 % d'une maille par pas, pointes de 50 kPa dans l'air entre
  deux pendules) : le mélange d'une face partagée prenait la vitesse du seul corps qui couvrait le plus la maille la plus couverte →
  chaque corps prend sa part au prorata de la longueur de la face qu'il couvre seul (`for_face_shares`), la place que prend l'union
  où un corps passe le bord d'un autre entre dans la projection (`body_overlap_source`).
- **Masse emportée trop faible dans les mailles coupées** : le balayage PLIC lisait la masse volumique de la donneuse en m/α avec α
  rapporté au fluide de la maille, et comptait en fractions de maille (une maille à moitié couverte que l'écoulement traverse
  gardait la moitié de ce qui y entrait) → α de travail α (1 − α_c) ; disque fixe à Re = 20 : C_D 1.83 → 1.89.
- **Bloc aligné sur la grille qui basculait en entrant à plat dans un bloc d'un autre groupe** (couple de 0.4 à 3.6 N·m/m en un pas,
  16°, il retombait sur un coin) : l'air pincé entre leurs faces restait dans des mailles presque fermées (2.5 bar) → une maille
  dont la place de fluide passe sous 0.1 % donne le fluide qui n'a pas pu en sortir à sa voisine du côté du fluide : il traverse
  à plat (0.04°).
- **Travail de la place balayée** : au seul p^{n+1}, que la projection anticipe, le gaz qu'un vilebrequin comprime en 49 pas
  chauffait trop (p × 9.80 pour 9.52 adiabatique) → pression moyenne du pas, plus l'écart entre la place balayée et celle que la
  projection précédente avait prévue (`body_planned_room`) : × 9.42 ; plus de travail dans les mailles entièrement couvertes, dont
  la trace chauffait sans fin dans un bloc entré dans un autre.

### Mesures (2026-12-02)
- **Force sur un solide en mailles trop faible** (`force x | y sur <zone>`) : un cylindre de mailles adhérentes à Re = 20 traînait
  C_D = 1.91 (10 mailles par diamètre) quand le bilan de quantité de mouvement d'une boîte qui l'entoure en donnait 2.23 ; on en
  avait conclu qu'un bord courbe en escalier frotte moins qu'un cercle (le fluide « piégé dans les marches »), et l'allée de Kármán
  traînait 1.24 → la mesure ne comptait, aux faces contre le solide, que la pression des mailles fluides voisines, et non leur
  contrainte visqueuse normale (σ = −p + τ : τxx ou τyy, que le schéma applique à la maille par la face fermée contre le solide),
  15 % de la traînée à Re = 20 → elle est comptée : 2.256 pour un bilan de 2.231. Un cylindre en escalier traîne autant qu'un
  cylindre lisse (C_D 2.26 et 2.30 à 10 mailles par diamètre, 2.05 en milieu libre ; MESURES.md) ; l'allée de Kármán, 1.36.

### Interface (2026-11-26)
- **« Launch Simulation » muet, case « Multiphase solver » décochée** : depuis le 2026-11-19, `app.rs` ne lançait plus que la
  fenêtre multiphasique ; la fenêtre monophasique (`FluidWindow`, `main_window.rs`) et le choix entre les deux (`SimWindow`)
  restaient → fenêtre monophasique retirée (elle ne sert plus), avec la case et les réglages du monophasique de l'écran de départ
  (fluide, viscosité, conductivités, itérations de pression, couleur et traceur des bords) ; `popups.rs`, inutilisé depuis le
  2026-11-08, retiré. Le solveur monophasique reste, avec ses essais.

### Bords ouverts, pas de temps (2026-11-27)
- **Air aspiré par un bord ouvert qui s'emballe** (multiphasique, CPU et GPU) : une roue à aubes sous un jet, dans une cuve ouverte
  en haut vidée par un puits fort (2 m/s) — une face du bord haut, contre la paroi gauche, aspirait l'air de plus en plus vite (30
  m/s, puis 1000 m/s en 15 ms) ; même derrière un simple obstacle, la vitesse la plus grande montait sans fin (3.4 à 4.7 m/s en 2
  s). Le bord imposait au fluide qui entre la pression statique du dehors : un filet plus rapide, à la pression plus basse en dedans
  (Bernoulli), recevait plus d'énergie que ses voisins → à une face où le fluide du dehors ENTRE, sa pression totale est celle du
  dehors : p = p_bord − ½ ρ v² (Bernoulli depuis le repos), v la vitesse de la face au début du pas (la vitesse prédite porte la
  pesanteur du pas, que l'hydrostatique compense : avec elle, de l'air au repos sous des côtés ouverts se mettait à 0.1 m/s). L'air
  aspiré à 1 m/s a en dedans la pression du dehors moins 0.602 Pa (½ ρ v²), l'écoulement derrière l'obstacle s'établit à 3.815 m/s,
  l'air au repos sous des côtés ouverts reste à 5e-8 m/s, la roue sous le puits fort va au bout.
- **Simulation figée sans message** : une vitesse qui monte vers la limite (1000 m/s) fait accepter des pas toujours plus courts
  sans jamais d'état invalide — dt tombait à 1e-20 s, le temps n'avançait plus → sous 1e-12 s (quand ce n'est pas l'échéance qui
  borne le pas), la simulation s'arrête : « le pas de temps s'effondre à t = … (dt = …) : une vitesse s'emballe (… m/s, la limite
  est de 1000 m/s) ».

### Bords ouverts (2026-11-26)
- **Vent parasite des bords ouverts** (multiphasique) : de l'air au repos dans une cuve aux côtés ouverts se mettait en mouvement,
  de plus en plus vite (4 mm/s après 5 s, sans fin). Le bord suivait l'hydrostatique d'une colonne d'air à masse volumique
  constante, l'air intérieur celle de ρ(p), compressible : 1e-4 Pa d'écart au pied d'une colonne de 40 cm, qui ne s'annule jamais →
  colonne compressible au second ordre, p = po + ρ_a Φ (1 + ½ ρ' Φ), plus le décalage de la demi-maille du haut de l'intérieur
  (⅛ ρ_a ρ' (g dx)²), sur le CPU et le GPU : 7.6e-8 m/s après 5 s, au niveau des arrondis.

### Corps et mécanismes (2026-11-27)
- **Remplir une maille à demi couverte par un corps** (`remplir`, `allumer`, champs, pinceaux, cellules épinglées) la remplissait en
  entier, comme si le corps n'y était pas : Σ m/ρ dépassait 1 − α_corps, d'où un pic de pression au pas suivant (la charge fraîche
  d'un cylindre, posée contre le piston) → le remplissage prend la place que les corps laissent (`fill_pure`, `fill_mixture`).

### Solides mobiles (2026-11-24 → 26)
- **Raideur de contact qui suivait le pas** → le ressort ne rendait pas à la détente l'énergie de la compression (rebond à 0.29 pour
  e = 0.8) → ressort figé pendant le contact, puis un ressort par contact réglé sur la vitesse d'approche (367bbc6).
- **Amortisseur de contact explicite** : au-delà de ζ ≈ 0.5, il renvoyait le corps plus vite qu'il n'arrivait (1.9 → 11 m/s) →
  implicite (367bbc6).
- **Calibrage de l'amortisseur hors de l'ordre du calcul** : le corps entrait d'un pas entier dans l'obstacle avant toute force ; à
  8 pas par période, cette entrée seule le renvoyait à e ≈ 0.85, ζ partait en butée et le rebond dépendait de l'instant d'entrée
  (0.01 à 0.82 pour 0.8) → calibrage dans l'ordre du calcul, ressort qui part de zéro là où le contact est vu (367bbc6).
- **Seize ressorts en parallèle sous un bloc posé sur des mailles solides** (tous les coins de mailles) → coins saillants
  seulement ; **contact en coin trop rapide** (masse effective sans la rotation) → masse effective au point de contact (367bbc6).
- **Eau qui fuyait à travers les bords du domaine** par le débit collé à un corps sur les faces de bord → faces intérieures
  (367bbc6).
- **Deux blocs empilés qui s'agitaient** : le contact entre les blocs prenait la raideur du contact bloc-sol (une raideur par corps
  au lieu d'une par contact) ; signe de l'amortisseur inversé sur le second corps d'une paire ; détendre un ressort en gardant sa
  force rendait de l'énergie (+20 % par détente au fond d'un rebond) (367bbc6).
- **Film de fluide de quelques microns sous un bloc posé à plat** : à chaque frémissement du bloc, son volume variait de plusieurs
  fois le sien en un pas, la détente y rendait la température négative (pas refaits sans fin, bloc relancé à 0.8 m/s, deux blocs
  empilés non calculés en 25 minutes) → peau de contact de 0.4 maille (367bbc6).
- **Traînée d'un corps en mouvement 2× trop forte et non convergente** (C_D 4.3 → 6.7 en raffinant) : le fluide collé au corps
  comptait deux fois (déplacé et transporté) → débits relatifs, vitesse du mélange transportée (08a746e).
- **Masse ajoutée comptée deux fois** (C_a 1.4–1.9) → frottement calculé sur la vitesse du mélange, linéarisé implicitement ;
  **viscosité implicite qui explosait avec des corps en mouvement** (6000 m/s) → explicite près des corps (8b381c9).
- **Cuve fermée d'huile où coule un disque** : le volume déplacé, anticipé par la projection, était pris pour une erreur de
  fermeture (niveau à ±5 kPa) → `push_src` ; la pression des mailles entièrement couvertes tombait au plancher, la cavité partait
  dans le sillage → `body_trace` (8b381c9).

### Grains, lits, feux (2026-11-22 → 24)
- **Jet de méthane qui s'éteignait en moins d'une seconde** (cuve fermée sur les côtés, la buse baignait dans les fumées) → côtés
  ouverts, combustion au rythme du mélange (c440fef).
- **Braséro dont la flamme s'éteignait en 1.3 s** : flamme décollée du lit, cinétique globale du méthane à la température moyenne
  d'une maille de 1 cm (15 % brûlé) ; une boîte d'air ouverte sur les côtés à pression constante se mettait à 9 m/s → recharge au
  centre, flammes de diffusion au rythme du mélange (`diffusion_mixing`), bords ouverts à pression HYDROSTATIQUE (d0b8017).
- **Lits à deux pressions** : cellules quasi vides (σ' de 1e7 Pa sous une flamme), cellules de surface dont le poids poussait l'air
  dans le tas, dilatation d'un squelette surtassé accumulée dans σ', frottement qui figeait σ', grilles posées après
  l'initialisation, banc GPU qui ne copiait pas σ' ; pas fixé par des traces de grains (braséro en 14 600 pas au lieu de 6 500)
  (b4c64e4).
- **Suite de tests figée** (dix essais GPU, ou les deux essais de fenêtre, bloqués pour toujours) : plusieurs fils sur le
  périphérique partagé → verrou `GPU_IO` (b4c64e4).
- **Lit poussé par la traînée sans que son poids s'y oppose** (la pression du mélange portait tout le poids) ; une cellule tassée
  décollée de son appui restait poreuse (le mélange s'y resserrait sans limite) (b7dd08f).
- **Grain plus léger que l'eau qui remontait dans l'air** et y retombait (va-et-vient à 0.4 m/s, pas borné à 1.5 ms) ; **viscosité
  explicite d'un liquide très visqueux contre l'air** (celle de la lave appliquée à des faces d'air : 100 m/s en quelques pas)
  (7240465).
- **Inversion e → T d'une trace de 1e-165 kg à −802 K** (capacité au carré hors de la plage f64, CPU) → forme adimensionnée
  (162bda5).
- **Pyrolyse 1 − e^(−k dt) en f32 avec annulation** (0.17 % d'écart en un pas pour la houille, GPU) (a08b55d).
- **Pic à 3786 K après un pas court imposé par la chimie** : les vitesses de la projection vidaient une maille au pas suivant →
  croissance du pas bornée à ×2 (a62145b).
- **Couche de surface d'un lit qui le scellait** ; **reste d'énergie de la chimie donné à une trace** (7000 K sur le GPU) (46ede4f).
- **Tas qui fluaient sans fin** (u* portait dt·g sur les faces de paroi, le frottement cisaillait la couche du fond) ; `tau_from`
  d'une trace hors plage (T = −490 K, GPU) (310507f).
- **Aire PLIC f32 instable** (~1 % perdu près d'un axe) ; **échange d'une trace qui débordait** (T = ∞, pas refait) (d51a6d4).

### Solveur, flammes, GPU (2026-11-21 → 23)
- **Fuite de mémoire GPU** : chaque solveur créait son instance et son périphérique, que le pilote ne rendait pas (30 solveurs : 82
  → 440 Mo réservés) ; la suite s'arrêtait net (0xc0000409, « Not enough memory left ») → un périphérique par processus (5bfd344).
- **CPU plus lent sur 16 fils que sur un seul**, résultats non reproductibles au-delà de 16 384 cellules (sommes de rayon) → groupe
  de fils propre, sommes par blocs fixes : identique au bit près quel que soit le nombre de fils (a1d0c3e).
- **Erreur de remplissage corrigée deux fois** (oscillateur neutre de 6 pas) : barrage de 1.9 kPa à 93 bar, vapeur à l'impact ;
  flammes trop rapides (0.47–0.49 m/s) et boucle thermoacoustique → correction sur l'erreur qui restera après l'advection (de2a84a).
- **Débits chimiques fantômes** (réactif absent avec un ordre négatif, traces qui bornaient les sous-pas) : coût ÷5 à ÷70 (8693448).
- **Flammes non convergées en temps** : capteur de flamme dans les gaz brûlés, bloc thermique en sous-pas, borne de pas des flammes,
  prédicteur-correcteur en option (bb33cf3, 4aaa624).
- **Huile à 2000 K sur l'eau chaude** (670 pas refaits, 300 m/s, pause du GPU) : la cavité de vapeur comblait tout le déficit de
  volume quel que soit dt ; borne de chaleur latente sur le seul liquide ; le p·ΔV d'une vapeur qui se condense allait à l'air
  voisin (porté à 5000 K) (7cd112f).
- **Une température par cellule mixte** : air des cellules mixtes porté à ~1900 K par de l'huile à 2000 K, vaporisation éclair
  d'huile à 600 K sur l'eau → une température par groupe de phases ; en route, trace de liquide portée à 560 K par la condensation,
  trace de vapeur de 1e-17 kg qui imposait χ = 1 à toute la cellule.
- **Huile chaude au pinceau dans une cuve fermée** : Newton de pression linéarisé (poche recomprimée devenue puits, puis p < 0),
  vitesses produites jamais contrôlées, cavités vides dans l'huile, T < 0 à la détente, chaleur latente extrapolée négative au-delà
  de 1450 K, vaporisation d'un bloc quel que soit dt, grosse erreur de fermeture corrigée en un pas.
- **Téléporteur** : seule la première source d'un bloc était servie, les autres détruisaient le fluide ; composition de la dernière
  source ; GPU plafonné à 256 sources (1132f69).
- **NaN du scénario « barrage »** → filet de sécurité (pas refait à dt/4, pause au lieu de NaN).
