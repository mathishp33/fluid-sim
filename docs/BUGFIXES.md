# Défauts — connus et corrigés

Les défauts du simulateur : d'abord ceux qui restent (symptôme, cause connue ou supposée, parade), puis ceux qui ont été corrigés,
du plus récent au plus ancien (symptôme → cause → correction, avec le commit). Les chiffres de validation sont dans MESURES.md,
les tâches à venir dans TODO.md. Mis à jour le 2026-12-17 ; les corrections d'avant le 2026-12-10 sont résumées en index ; le
détail des corrections de l'audit numérique (constats A1 à P7, N1 à N8 : méthodes comparées, mesures, essais) est dans AUDIT.md §
5.

## 1. Défauts connus

### Fluide et changements d'état
- **Ébullition en film** (Leidenfrost) : dans une maille seulement. Pas entre mailles voisines (conduction harmonique,
  ≈ 460 W/(m²·K) à 2 mm, du même ordre que h_FB), ni contre un corps rigide ou une paroi chaude.
- Scénario « coulée de lave dans la mer » : toujours écarté. Les traces de lave ne sont plus surchauffées (§ 2), mais deux sauts
  de vitesse de 17 m/s restent dans le sillage d'une goutte de lave tombée dans l'eau, 13 pas refaits (`hot_drop_into_water_diag` ;
  3 sauts jusqu'à 31 m/s et 16 pas refaits avant le 2026-12-18). Cause trouvée : la vitesse prédite saute dans la viscosité
  implicite sur des faces d'air légères (ρ ≈ 0.35, de −0.2 à 770 m/s). Celle-ci part de u* − dt ∇p_n/ρ_f (prédiction de pression)
  et la projection remet le nouveau gradient ; quand la lave quitte la maille, la pression change de ~1 kPa en un pas, et l'écart
  dt Δ∇p/ρ_f d'une face d'air est énorme. Atténué en élargissant la loi des traces (§ 2) ; le remède serait de résoudre viscosité
  et pression ensemble (Stokes couplé) sur ces faces.
- **Couplage du pas χ heuristique** : une petite phase non négligeable (eau à α ~ 1e-4 dans du gaz) fait traiter toute la cellule à
  une température (fermeture, travail de pression, chaleur latente).
- **Vapeur « verrouillée » sur son liquide** au-delà de 50 % de la masse de son groupe : seuil arbitraire.
- **Poches de gaz très détendues** (quelques centaines de Pa) refroidies jusqu'au plancher de 60 K ; la conduction des voisines
  devrait les réchauffer plus vite.
- **Types de bords** : mur (glissant, adhérent ou mobile), ouvert à pression imposée (hydrostatique), ouvert non réfléchissant
  (impédance ρ c), entrée et sortie à vitesse imposée, entrée et sortie libre supersoniques ; ni bords périodiques, ni sortie
  convective (essayée et écartée, § 2).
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
- **Charge FROIDE posée sur des braises** : dans le braséro sans cheminée, le tirage est trop faible, elle étouffe les braises ; les
  scénarios partent d'un feu établi.
- **Jet de méthane** : le pied de la flamme s'étale sur le fond à ~4 cm de la buse au lieu de s'accrocher à son bord
  (`methane_jet_anchor_diag`, mailles de 4 mm). Au bord de la buse, il n'y a pas d'oxygène (CH4 0.22–0.26, O2 0.00, 870–1060 K) :
  l'air qui arrive le long du fond brûle au pied de la flamme avant d'atteindre la buse. Une buse en tube surélevé de 4 mailles
  (essai du 2026-12-18, retiré) laisse monter l'air jusqu'à un bord, mais le mélange riche qui y est (CH4 0.2, O2 0.06) reste à
  560–700 K sans s'allumer et la flamme penche d'un côté : le pied d'une flamme accrochée se tient à 1–2 mm de la lèvre (distance
  de coincement) et la chauffe par conduction, à une échelle que des mailles de 4 à 6 mm ne résolvent pas.
- **Poudre noire** : allumage immédiat au contact du gaz chaud (au lieu de ~1 à quelques dizaines de ms) ; le souffle d'un tas
  emporte ses grains avec les gaz (une seule vitesse par maille), la moitié du tas sort du domaine avant d'avoir brûlé.

### Grains
- **Lits perméables** : seuil K/μ ≥ 5e-7 m²/(Pa·s) (sable de 0.1 mm et plus dans l'air, de 0.6 mm et plus dans l'eau) ; en dessous,
  le lit est étanche.

### Corps rigides
- **Échange d'un corps chaud par convection naturelle** : h ≈ 1000 W/(m²·K) pour 1230 à 1400 (disque d'acier dans l'eau, 10 mailles
  par diamètre, loi de paroi depuis le 2026-12-18, § 2) : la température de référence est celle des mailles du bord, corrigée par
  celle des mailles à deux de plus — pas le fluide lointain de la corrélation. **À 20 mailles par diamètre, l'échange retombe à
  409 W/(m²·K)** (`hot_disc_exchange_diag`) : la couche limite (≈ D/Nu = 0.5 mm) y vaut juste une demi-maille, la loi de paroi
  s'efface (seuil Nu > 2 D/dx) et la grille seule ne la résout pas encore — il lui faudrait plusieurs mailles dans la couche.
  Le seuil est trop strict ; l'élargir (couche de moins de 2 à 3 mailles) demande de ne pas l'appliquer aux corps où la
  corrélation du cylindre n'a pas de sens (piston dans un tube : γ tombait à 1.374).
- **Traînée d'un corps à 10 mailles par diamètre** : un disque fixe traîne 3 % trop peu à Re 20 (1.99 pour 2.05), un disque tiré
  4 % (1.96, MESURES.md) ; un disque libre qui sédimente dans l'huile va donc 3.7 % trop vite (traînée 1.91 d'après sa vitesse,
  ≈ 2.02 attendu à Re 20.7).
- **Masse ajoutée du premier pas** : 0.91 pour 1 (disque lâché dans l'eau, 10 mailles par diamètre ; 0.96 à 20), puis 0.97 à
  1.02 : chaque morceau du bord prend la pression de la maille voisine du côté du fluide, une demi-maille au-delà du bord, où celle
  d'un cylindre accéléré ne vaut plus que R/(R + dx/2) de la sienne (SOLID.md § 8). 1.42 au premier pas d'un mouvement imposé qui
  part du repos : le débit du fluide prend d'un coup le demi-pas d'avance qu'il garde ensuite.
  Essayé et écarté (2026-12-18) : prolonger linéairement la pression jusqu'au bord depuis cette maille et la suivante (part
  dynamique seulement, l'hydrostatique restant exacte). Premier pas 1.02, traînée du disque fixe à Re 20 2.024 (−1.3 %) et du
  disque tiré 2.007 ; mais la masse ajoutée des pas suivants monte à 1.09–1.13, quand la force de Basset n'y ajoute que 1 à 4 %
  (couche de Stokes de 0.06 mm au 40e pas pour un rayon de 1 cm) : le prolongement corrige deux fois l'écart que le glissement
  des faces coupées (`cut_face_slip`) compense déjà après le premier pas.
- **Écart de température entre les rangées du gaz qu'un piston comprime à grands pas** : vilebrequin en 49 pas, 537 et 569 K près
  du piston (551 et 553 K à pas de 0.1 ms).
- **Pressions des mailles couvertes à plus de 99.99 %** : quelques dizaines de Pa, hors résolution, sans force sur les corps.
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
- **Tube de Rijke muet en 2D** (2026-12-17, `experiences/tube_rijke.exp`) : tube vertical de 80 cm × 4 cm, ouvert, grille chaude
  sous-maille (loi de King, retard des fils) au quart de sa hauteur. Le tirage s'établit (1.5 m/s, gaz à +60 K), le mode de 215 Hz
  (c/2L) est dans le spectre du micro, mais au niveau du bruit (3e-4 Pa) : rien ne naît, à θ = 0.55 comme à θ = 0.53 et pas de
  0.05 ms (moins de 1 % d'amortissement numérique par période), avec des fils de 0.3 ou 1 mm (ωτ de 0.05 à 0.25). Cause probable :
  en 2D le tube est une fente, dont les bouts rayonnent bien plus qu'un tube rond — pertes d'ordre k D ≈ 0.16 par réflexion au lieu
  de (k a)²/2 ≈ 0.003 —, plus que la grille ne fournit. À reprendre en axisymétrique (FORLATER.md S7). À θ = 0.51, le bruit des
  coins de la sortie fait diverger le calcul quand le panache chaud sort du tube (θ = ½ neutre, plus haut).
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
- **Jet d'une réserve trop lent** : 217 m/s au plus pour une réserve d'air à 1.5 bar dans 1 atm (isentropique : 250 ; Bernoulli
  à la masse volumique de la réserve : 237) ; la boîte s'emplit 10 % moins vite, sans changer l'état final. Plus net dans un tube
  alimenté par une réserve sur toute sa largeur (`reserve_tube_diag`) : 181 m/s établis pour 250, T = T0 − u²/(2 c_p) juste
  (enthalpie d'arrêt conservée) mais pression totale tombée de 150 à 123 kPa. Raffiner n'y change rien (217, 223, 195 m/s de 1 à
  0.25 cm, `reserve_jet_diag`). Cause (bilan pas à pas, 2026-12-18) : la réserve impose dans sa maille la pression statique
  p0 − ½ ρ w² d'une entrée à pression totale, où le fluide entre avec la vitesse w de la face ; mais le volume de contrôle de la
  face de sortie déborde d'une demi-maille dans la réserve, où le flux de masse est la moyenne de la face et de la face intérieure
  (nulle) et la vitesse transportée celle de l'intérieur (nulle) : la face reçoit moins de quantité de mouvement que n'en demande
  la pression qu'on lui impose (perte de Borda). Essayé et écarté :
  - entrée à la vitesse de la face (flux et vitesse de la face, demi-maille de la réserve tenue pleine, son énergie cinétique prise
    à l'énergie interne, CPU et GPU) : 209 m/s établis dans le tube (pression totale 133 kPa ; la face de sortie, poussée de trop
    par la forme incompressible p0 − ½ ρ w², monte à 271 m/s avant de se recomprimer), 226 m/s dans la boîte ; mais l'écart à
    l'enthalpie d'arrêt de la boîte passe de −284 à −1337 J/kg (1.5 bar) et de −117 à −1965 J/kg (3 bar), au-delà des tolérances —
    écarté, la conservation passant d'abord ; les flux de coin de la demi-maille tenue retirés en plus : +7.4 kJ/kg ;
  - pression statique isentropique p0 [1 − (γ−1)/γ · ρ w²/(2 p0)]^(γ/(γ−1)), même bornée à la vitesse critique : instable (1000 m/s
    en 11 ms).
  Il faudrait refaire ensemble l'entrée de la quantité de mouvement et le travail d'écoulement de la réserve (`flow_work`).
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
- **Suite de tests** : environ 26 min en release sur la machine de développement libre (`--skip simulation::mono` ; 395 essais
  le 2026-12-17), jusqu'à 70 min quand elle est chargée ; essais GPU un par un, mémoire juste (8 Go pour les essais).

## 2. Défauts corrigés

### Poches de combustible qui s'enflammaient d'un coup : plus reproduit (2026-12-18)
- Pointes de 3000–3600 K notées dans le braséro et le feu de bois : plus vues. Feu de bois 24 × 24 (`wood_fire_hottest_cell`,
  0.15–0.4 s) : 2023 K au plus, flamme médiane 1917 K ; braséro 40 × 40 (`coal_brasero_hot_spot_diag`, 0.3–2 s) : 2125 K au plus.
  Corrigées en route par les retours sur les traces (énergie de la chimie donnée à une trace, pas court imposé par la chimie).

### Lit fluidisé : exposant de Rowe, dérive hors des lits qui percolent (2026-12-18)
- **Symptôme** : au-delà de U_mf, un lit de sable de 2 mm soufflé à 1.3 U_mf gonflait de la rangée 17 à 45 (×2 au lieu de ~×1.12),
  s'agitait à 4–6 m/s (18.5 m/s au plus), et sa perte de charge allait de −0.3 à 7 fois son poids (`fluidized_bed_diag`) : des
  paquets denses étaient poussés comme des pistons.
- **Causes** (mathématique, puis de modèle) :
  - l'exposant de Rowe (1987) de l'entravement de Richardson–Zaki était faux, n = (4.7 + 0.1175 Re^0.75)/(1 + 0.0175 Re^0.75) au lieu
    de (4.7 + 0.41 Re^0.75)/(1 + 0.175 Re^0.75) : n → 6.7 en régime de Newton au lieu de 2.35 ;
  - corrigé seul, le lit ne se soulevait plus : dans un lit tassé qui percole (à deux pressions), le fluide le traverse par la
    percolation avec la traînée d'Ergun, et la dérive y ouvrait un second chemin au même écoulement. Une traînée d'Ergun dans la
    dérive des lits denses (vitesse de glissement d'équilibre d'Ergun, raccordée à Richardson–Zaki entre ε 0.7 et 0.8) n'y changeait
    rien : le lit était tenu par les contacts.
- **Corrigé** (`settling_velocity`, `settle_grains`, CPU et GPU) : exposant de Rowe juste ; pas de dérive depuis une maille du
  squelette d'un lit qui percole. À 1.3 U_mf, le lit gonfle de deux rangées (Ergun : 12 %, ε de 0.40 à 0.46), α des grains 0.52 à
  0.56, perte de charge 2330 à 2460 Pa pour un poids de 2340 Pa, |u| au plus 3.6 m/s ; à 1.11 U_mf, centre de masse monté de
  5.3 mm en 0.5 s (Ergun : ~4 mm ; 5 cm avant) ; sous U_mf, rien ne change (0.00 mm à 0.85 U_mf). GPU : 4.8 mm pour 5.5 sur le CPU.

### Échange des corps : loi de paroi sous-maille (2026-12-18)
- **Symptôme** : un disque d'acier à 80 °C dans l'eau à 20 °C, 10 mailles par diamètre, cédait sa chaleur avec h ≈ 250 W/(m²·K)
  au lieu de ≈ 1400 (Churchill–Chu) : la couche limite thermique (≈ 0.5 mm) est plus fine que la demi-maille de conduction de la
  grille (k/(dx/2) au plus), et la maille voisine, trop chaude (48 °C), n'est pas emportée assez vite par un panache qu'elle ne
  résout pas.
- **Corrigé** (`body_wall_h`, `body_wall_nodes`, `exchange_body_heat`, k_body_heat) : quand la couche limite est plus fine qu'une
  demi-maille (Nu > 2 D/dx), la conductance prend la loi de paroi Nu k/D du cylindre — Churchill & Chu (1975) en convection
  naturelle, Churchill & Bernstein (1977) en convection forcée, mixte (Nu_n³ + Nu_f³)^⅓ ; D = périmètre/π ; propriétés du fluide
  pondérées par la longueur du bord et la part libre des mailles —, en série avec la demi-maille du corps, et multipliée par
  (T_b − T_∞)/(T_b − T_bord) (au plus 10, raccordé jusqu'à Nu = 4 D/dx), T_∞ celle des mailles à deux de plus. Toujours implicite :
  une maille ne dépasse jamais la température du corps. h ≈ 1000 W/(m²·K) (la corrélation donne 1230 à 1400 aux écarts du moment),
  énergie à 1.2e-4 ; GPU identique au CPU (350.188 K après 1 s). Un piston qui comprime de l'air sans pesanteur garde γ = 1.402
  (couche limite résolue : grille seule).
- En route : les masses d'une maille bordée par un corps sont rapportées à la maille entière (ramenées à 1 − α_corps) ; une
  première version prenait ρ et ρ c_p par maille et donnait Pr = 3.2 pour l'eau à 20 °C ; et les mailles couvertes, qui n'en
  gardent qu'une trace, faisaient monter Re à 1.7e9 autour du piston, avant la pondération par la part libre.

### Traces très visqueuses chauffées par la viscosité (2026-12-17)
- **Symptôme** : une trace de lave (α = 2e-6, μ ≈ 7000 Pa·s) rendait une maille d'air 750 fois plus visqueuse (μ = Σ α_k μ_k) et
  prenait presque toute sa chaleur visqueuse (partage au prorata de α_k μ_k) : traces à 4400 K dans le sillage d'une goutte de
  lave tombée dans l'eau, jets jusqu'à 34 m/s, 32 pas refaits (`hot_drop_into_water_diag`).
- **Corrigé** (`mix_viscosity`, CPU et GPU) : pour une trace (fraction minoritaire sous 1 % depuis le 2026-12-18, 0.1 % avant), la loi des émulsions diluées de
  Taylor, μ = μ_c [1 + Σ α_k (μ_c + 2.5 μ_k)/(μ_c + μ_k)] (Einstein, 1 + 2.5 α, pour des inclusions bien plus visqueuses), et toute
  la chaleur visqueuse à la phase continue, où le cisaillement se dissipe ; aux interfaces (10 % et plus ; 1 % avant le
  2026-12-18), la moyenne arithmétique de toujours ; un raccord continu entre les deux. Goutte de lave : plus aucune trace
  surchauffée, 16 pas refaits. Restaient des sauts de vitesse (11 à 31 m/s) : une trace de lave de 1 ‰ figeait encore une face
  d'air par la viscosité implicite ; seuils élargis le 2026-12-18 (1 % et 10 %) : 2 sauts de 17 m/s, 13 pas refaits (§ 1).

### Choc de deux corps libres (2026-12-17)
- **Restitution 0.777 pour 0.8** (`contact_forces`) : l'amortisseur d'un contact est implicite sur la vitesse du corps, la vitesse
  de l'autre corps d'une paire libre explicite (celle du pas précédent), et plafonné à c dt = m pour que leurs vitesses ne
  s'échangent pas d'un pas à l'autre : la paire ne suivait pas la loi de restitution réglée pour un corps contre un mur.
- **Corrigé** : chaque corps de la paire relaxe vers la vitesse normale de leur centre de masse, V_c = (i_l v_k + i_k v_l)/(i_k
  + i_l) (i : inverse de la masse effective au point de contact), avec c_k = c (i_k + i_l)/i_k. Alors v_k' − V_c = (v_k −
  V_c)/(1 + c dt/μ) pour chacun : la vitesse relative s'amortit exactement comme celle d'un corps de masse μ contre un mur, et la
  quantité de mouvement de la paire est gardée ; le plafond n'a plus lieu d'être. Choc frontal de deux disques : e = 0.799,
  quantité de mouvement ×0.9996 (la traînée de l'air). Deux corps d'un même groupe de liaisons gardent l'ancien traitement.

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
  qui restaient venaient en partie des traces de lave chauffées par la viscosité (corrigé le 2026-12-17, « Traces très visqueuses »).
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
Détail, méthodes comparées et essais : AUDIT.md § 5.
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

### Plus anciens (2026-11-21 → 2026-12-07) : index

Une ligne par sujet : les défauts corrigés, sans leur analyse (causes, mesures avant / après, essais : `git log -p --
docs/BUGFIXES.md`).

- **Percolation : grilles d'une maille, maille en amont (2026-12-07)** : Air chauffé de 9.6 K juste en amont d'une grille, débit à
  travers elle 10 % au-dessus d'Ergun.
- **Corps : masse ajoutée qui croissait d'un pas à l'autre (2026-12-04)** : Masse ajoutée apparente qui croissait d'un pas à
  l'autre.
- **Corps : poches de mailles vides, traces des mailles couvertes (2026-12-03)** : Poche de mailles presque vides au bord d'un
  corps en mouvement ; Pas refusés, trace d'une maille couverte sous zéro kelvin ; Trace à 2316 K après le transport.
- **Pas refusé : retour au bit près (2026-12-03)** : Chaleur du frottement des grains comptée par les essais refusés.
- **Tas de poudre sur un bas ouvert : bords ouverts et changements d'état (2026-12-03)** : Tas de poudre noire qui diverge dès le
  lancement dans la fenêtre multiphasique ; Pas refaits en série ; Pas refusé à tout dt ; Pas refusé à tout dt.
- **Corps et mécanismes : moteur 4 temps (2026-12-03)** : « Divergence » sans que le pas baisse ; NaN dans tout le domaine ;
  Mécanisme perdu après un pas refait.
- **Corps : symétrie (2026-12-03)** : Disque qui sédimente au milieu d'une cuve, qui tourne et dérive.
- **Corps : bilan de volume des mailles balayées (2026-12-03)** : Bruit de pression des corps en mouvement dans l'eau, traînée
  fausse, sédimentation trop lente ; Fausse source où deux corps de groupes différents se croisent ; Masse emportée trop faible
  dans les mailles coupées ; Bloc aligné sur la grille qui basculait en entrant à plat dans un bloc d'un autre groupe ; Travail de
  la place balayée.
- **Mesures (2026-12-02)** : Force sur un solide en mailles trop faible.
- **Interface (2026-11-26)** : « Launch Simulation » muet, case « Multiphase solver » décochée.
- **Bords ouverts, pas de temps (2026-11-27)** : Air aspiré par un bord ouvert qui s'emballe ; Simulation figée sans message.
- **Bords ouverts (2026-11-26)** : Vent parasite des bords ouverts.
- **Corps et mécanismes (2026-11-27)** : Remplir une maille à demi couverte par un corps.
- **Solides mobiles (2026-11-24 → 26)** : Raideur de contact qui suivait le pas ; Amortisseur de contact explicite ; Calibrage de
  l'amortisseur hors de l'ordre du calcul ; Seize ressorts en parallèle sous un bloc posé sur des mailles solides ; contact en
  coin trop rapide ; Eau qui fuyait à travers les bords du domaine ; Deux blocs empilés qui s'agitaient ; Film de fluide de
  quelques microns sous un bloc posé à plat ; Traînée d'un corps en mouvement 2× trop forte et non convergente ; Masse ajoutée
  comptée deux fois ; viscosité implicite qui explosait avec des corps en mouvement ; Cuve fermée d'huile où coule un disque.
- **Grains, lits, feux (2026-11-22 → 24)** : Jet de méthane qui s'éteignait en moins d'une seconde ; Braséro dont la flamme
  s'éteignait en 1.3 s ; Lits à deux pressions ; Suite de tests figée ; Lit poussé par la traînée sans que son poids s'y oppose ;
  Grain plus léger que l'eau qui remontait dans l'air ; viscosité explicite d'un liquide très visqueux contre l'air ; Inversion e
  → T d'une trace de 1e-165 kg à −802 K ; Pyrolyse 1 − e^(−k dt) en f32 avec annulation ; Pic à 3786 K après un pas court imposé
  par la chimie ; Couche de surface d'un lit qui le scellait ; reste d'énergie de la chimie donné à une trace ; Tas qui fluaient
  sans fin ; Aire PLIC f32 instable ; échange d'une trace qui débordait.
- **Solveur, flammes, GPU (2026-11-21 → 23)** : Fuite de mémoire GPU ; CPU plus lent sur 16 fils que sur un seul ; Erreur de
  remplissage corrigée deux fois ; Débits chimiques fantômes ; Flammes non convergées en temps ; Huile à 2000 K sur l'eau chaude ;
  Une température par cellule mixte ; Huile chaude au pinceau dans une cuve fermée ; Téléporteur ; NaN du scénario « barrage ».
