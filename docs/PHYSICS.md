# Lois physiques, mathématiques et chimiques de la simulation

Ce document recense les lois qu'emploie le solveur MULTIPHASIQUE (`src/simulation/multi/`, celui de l'application) et dit
brièvement à quoi chacune sert. Le CPU calcule en f64 et le GPU (`mp_gpu/*.wgsl`) applique les mêmes formules en f32. Le solveur
monophasique (`src/simulation/mono/`) n'est plus suivi : il n'est pas décrit ici.

Les §§ 1 à 10 donnent les lois et les méthodes ; le § 11 dit comment le solveur est construit et pourquoi (état, ordre d'un pas,
pression, transport, cellules spéciales, grains, corps, CPU parallèle, GPU, protocoles).

Pour aller plus loin : MULTIPHASE.md (solveur), GRANULAIRE.md (grains), SOLID.md (corps rigides), EXPERIENCES.md (protocoles et
mesures) ; la simulation comparée aux références : MESURES.md.

Notations : m_k masse partielle de la phase k (kg par m³ de maille), α_k fraction volumique, ρ masse volumique, p pression,
T température, u = (u, v) vitesse, e énergie interne (J/m³), g pesanteur, dx taille de maille, dt pas de temps.
Constantes : R = 8.314 J/(mol·K) ; σ_SB = 5.670374e-8 W/(m²·K⁴) ; g = 9.81 m/s² par défaut ; P° = 1 atm.

---

## 1. Équations de conservation (le cadre)

| Loi | Forme | À quoi elle sert |
|---|---|---|
| Masse de chaque phase | ∂m_k/∂t + ∇·(m_k u) = sources (changement d'état, réactions, cellules spéciales) | transport de chaque fluide et des grains ; les masses sont les variables conservées, à l'arrondi près |
| Quantité de mouvement du mélange (Navier–Stokes compressible) | ρ (∂u/∂t + u·∇u) = −∇p + ∇·[μ (∇u + ∇uᵀ)] + ρ g + f_σ + accélérateurs − ρ σ (u − u_cible) (éponges) | une seule vitesse par maille pour toutes les phases qui s'y trouvent |
| Énergie interne, par groupe de phases | ∂e_g/∂t + ∇·(e_g u) = ∇·(k ∇T) − p ∇·u + échanges + sources | une température par groupe miscible (air, eau, huile… ont chacun la leur) |
| Fermeture volumique | Σ_k m_k / ρ_k(p, T_k) + α_corps = 1 dans chaque maille | c'est elle qui fixe la pression : le fluide remplit exactement la maille (`mp_pressure.rs`) |
| Fractions volumiques | α_k = (m_k/ρ_k) / Σ_j (m_j/ρ_j) | dérivées des masses, jamais transportées seules |

Chaque maille a une seule pression (équilibre mécanique) et, par groupe de phases, une seule température.

## 2. Matériaux : équations d'état et propriétés (`phases.rs`, `materials.rs`)

| Loi | Forme | À quoi elle sert |
|---|---|---|
| Gaz parfait | ρ = p / (R_s T) ; c_v = c_p − R_s ; c² = γ R_s T | masse volumique et compressibilité des gaz (dilatation, compression d'un piston, explosions) |
| Équation de Tait (liquides) | (p + B)/(p₀ + B) = (ρ/ρ_T(T))ⁿ — eau : B = 3.07e8 Pa, n = 7.15 (c = 1482 m/s) | compressibilité des liquides : coup de bélier, eau confinée chauffée, cavitation |
| Masse volumique de l'eau selon Kell | polynôme de Kell (1975), maximum à 4 °C, valable de −30 à 150 °C | convection naturelle de l'eau, eau surfondue |
| Dilatation à β constant (autres liquides) | ρ_T(T) = ρ₀ / (1 + β (T − T₀)) | convection des huiles, de la cire fondue, de la lave |
| Capacité thermique | c_p(T) = c_p + pente (T − T_réf) ; e(T) = e₀ + ∫ c_v dT | énergie interne ; les décalages e₀ portent chaleurs latentes et enthalpies de formation |
| Viscosité de Sutherland (gaz) | μ = μ_réf (T/T_réf)^{3/2} (T_réf + S)/(T + S) — air : S = 110.4 K ; conductivité de la vapeur d'eau : S = 848 K (IAPWS, 0.0248 → 0.064 W/(m·K) de 373 à 887 K) | viscosité et conductivité des gaz qui montent avec T |
| Viscosité de Vogel–Fulcher–Tammann (Andrade) | μ = μ_réf 10^{b [1/(T − c) − 1/(T_réf − c)]} — eau : b = 247.8 K, c = 140 K ; lave (Giordano 2008) | viscosité de l'eau et de la lave, qui chutent avec T |
| Viscosité d'Arrhenius | μ = μ_réf exp[E/R (1/T − 1/T_réf)] | huiles, cire fondue, liquides très visqueux |
| Conductivité linéaire | k = k_réf [1 + pente (T − T_réf)] | conductivité de l'eau (+0.35 %/K) |
| Diffusivité moléculaire | gaz : D ∝ T^1.75 / p (Fuller, Chapman–Enskog) ; liquides : D ∝ T / μ(T) (Stokes–Einstein) | mélange des gaz et des liquides miscibles, flammes |
| Compressibilité d'un mélange (réponse adiabatique du modèle d'énergie e(T)) | κ_eff = Σ V_i κ_T,i − (Σ V_i β_i) dT/dp, dT/dp = p Σ V_i κ_T,i / (C + p Σ V_i β_i), C = Σ m_i de_i/dT (par groupe thermique) : C dT = −p dV, le travail réversible que l'énergie interne recevra | réponse de la pression d'une maille mixte, cohérente avec e(T) : gaz parfait → V/(γ p) exactement ; liquide de Tait → ≈ κ_T (son de l'eau 1482 m/s) ; bulle dans l'eau → quasi isotherme |
| Solides | ρ, c_p, k constants | parois, obstacles, corps rigides |

## 3. Écoulement

| Loi | Forme | À quoi elle sert |
|---|---|---|
| Pesanteur et hydrostatique | ∇p = ρ g au repos ; la pression et les forces utilisent le même ρ aux faces ; aux interfaces liquide–gaz, ρ_f g + (φ_f − φ̃_f)(ρ_b − ρ_a)/dx, φ = g·x, φ̃_f pris au milieu du segment PLIC (pesanteur « réduite », Wroniszewski et al. 2014) | un liquide au repos reste au repos (courants résiduels 2e-11 m/s, surface au milieu d'une rangée comprise) ; poussée d'Archimède ; ondes de surface sans gain d'énergie (ballottement à 3 % près) |
| Viscosité (tenseur des contraintes de Stokes) | τ = μ (∇u + ∇uᵀ) − ⅔ μ (∇·u) I, μ variable, aux nœuds en moyenne harmonique des mailles ; explicite sous μ dt < 0.15 ρ dx² (borne de von Neumann du tenseur complet : 0.1875), implicite au-delà (`mp_friction.rs`) | traînée, couches limites ; cisaillement à travers une interface (Couette à deux couches à 4e-5 près) ; le miel ne réduit plus le pas de temps |
| Viscosité d'une maille mixte (`mix_viscosity`) | aux interfaces, Σ α_k μ_k ; pour une trace (fraction minoritaire sous 1 %), la loi des émulsions de Taylor (1932), μ_c [1 + Σ α_k (μ_c + 2.5 μ_k)/(μ_c + μ_k)], toute la chaleur visqueuse à la phase continue ; raccord continu jusqu'à 10 % | une trace de lave (α = 2e-6) ne rend plus une maille d'air 750 fois plus visqueuse ni ne prend sa chaleur (traces à 4400 K avant) |
| Tension de surface, CSF (Brackbill, Kothe et Zemach 1992) | f_σ = σ κ ∇α ; courbure κ par fonctions de hauteur (Popinet 2009 : hauteurs contrôlées, sinon ajustements paraboliques ; angle de contact de 90° aux parois, `mp_curvature.rs`) ; force tirée de l'état transporté et divisée par la même masse volumique de face que la pression | gouttes, bulles, ménisques ; saut de Laplace Δp = σ/R (vérifié à 0.44 %) ; courants parasites bornés (Ca < 1e-4) |
| Tension entre deux liquides (N milieux) | σ_GH = s_G + s_H pour chaque paire de milieux (groupes de liquides, gaz) ; force Σ_M s_M κ_M ∇α_M, une CSF équilibrée par milieu sur son marqueur (Smith, Solis et Chopp 2002) ; exacte pour trois milieux (triangle de Neumann à la ligne triple), moindres carrés au-delà ; un seul liquide : la CSF ci-dessus | goutte d'huile dans l'eau (saut de Laplace à 0.6 %), lentille d'huile qui s'étale sur l'eau ; CPU seulement |
| Pression faiblement compressible implicite (Helmholtz) | −∇·(dt/ρ_f ∇δp) + (κ_eff/dt) δp = (V − 1)/dt − ∇·(Ũ − uⁿ), uⁿ⁺¹ = Ũ − dt/ρ_f ∇δp | projection qui rend la vitesse compatible avec la fermeture ; l'acoustique implicite ne limite pas dt par la vitesse du son |
| Parois | glissement libre : vitesse normale nulle, pas de frottement tangentiel | mailles solides et bords du domaine, par défaut |
| Paroi adhérente ou mobile (bords du domaine, surfaces des solides) | non-glissement à la vitesse U de la paroi : τxy = 2 μ (u − U) / dx sur la rangée de faces qui la longe, à une demi-maille ; au coin saillant d'un solide, le schéma intérieur μ (∂u/∂y + ∂v/∂x), ses deux faces prenant la vitesse de sa surface (viscosité explicite et implicite ; les grains y adhèrent à cette vitesse) | profils de Couette et de Poiseuille, couches limites, cavité entraînée (solutions de référence à 2 % près en 40 × 40), allée de Kármán (Strouhal à 7 % en escalier) |
| Solide lisse (bord coupé : frontière immergée par forçage direct, Fadlun, Verzicco, Orlandi et Mohd-Yusof 2000 ; `mp_ib.rs`) | forme exacte (distance signée d'un disque, d'un rectangle ou d'un polygone) ; les mailles qu'elle couvre entièrement sont solides, les autres fluides ; avant la projection, une face dont le centre est dedans est mise au repos, une face sur le bord (\|φ\| ≤ 1e-9 dx) prend U_b, la première face dehors prend u = U_b + (u_suivante − U_b) d / (d + dx), d sa distance à la paroi le long de la grille, U_b la vitesse de la surface ; force sur le solide : contraintes sur ses mailles plus Σ ρ (u* − u_forcée) dx² / dt (moyenne sur 6 pas) | non-glissement à la vraie paroi et non sur l'escalier : canal dont la paroi coupe les mailles à 1.85 % de U (4.6 % en escalier) ; allée de Kármán à Re = 100, Strouhal à 2.4 % |
| Bord ouvert, colonne compressible | p = p_o + ρ_a Φ (1 + ½ ρ′ Φ) + ⅛ ρ_a ρ′ (g dx)², Φ potentiel de pesanteur depuis le haut, ρ′ = dρ/dp | un côté ouvert suit l'hydrostatique de l'air extérieur, sans vent parasite (7.6e-8 m/s après 5 s) |
| Bord ouvert, fluide qui entre | à une face où le fluide du dehors entre à v : p = p_bord − ½ ρ v² (sa pression totale est celle du dehors au repos, Bernoulli) | l'air aspiré par un bord ouvert ne s'emballe pas : un filet plus rapide ne reçoit pas plus d'énergie que ses voisins |
| Bord ouvert, fluide qui sort | à une face où le fluide sort à w quand le centre de la maille sort à w_c < w : p = p_bord + ½ ρ (w² − w_c²) (Bernoulli depuis le centre de la maille : la convection que l'advection de la quantité de mouvement ne donne pas aux faces du bord ; vitesses prédites) | un jet qui sort par un bord ouvert ne s'emballe pas (tas de poudre posé sur un bas ouvert : moins de 500 m/s, au lieu de 1000 m/s et d'une divergence) |
| Bord ouvert, cisaillement | partie tangentielle de la condition « do-nothing » (Heywood, Rannacher et Turek 1996) : ∂u_t/∂n = 0, soit τxy = μ ∂u/∂y sur un côté, μ ∂v/∂x en bas ou en haut, tirée des faces du bord (donnée de bord, fluides seulement) | un écoulement cisaillé sort sans force parasite : Couette ouvert à 2.9e-3 U au bord de sortie, comme au milieu (15 % avec une traction nulle) |

## 4. Chaleur

| Loi | Forme | À quoi elle sert |
|---|---|---|
| Conduction (Fourier) | q = −k ∇T, k harmonique entre deux mailles ; sous-pas explicites sous la borne de Gershgorin de chaque nœud, ds ≤ 0.9 C / Σ K_f (principe du maximum) | conduction dans les fluides, les solides et de l'un à l'autre ; une maille presque vide reste entre les températures de ses voisines |
| Travail de pression | −p ∇·u, après la projection | refroidissement d'un gaz qui se détend, chauffage d'un gaz comprimé ; restitue la chaleur latente exacte |
| Chauffage visqueux | Φ = τ : D ≥ 0 (tenseur déviatorique), rendu à l'énergie interne des groupes de la maille, en viscosité explicite et implicite | l'énergie mécanique que dissipe la viscosité revient en chaleur (Couette : τ ΔU par unité de surface, à 1e-4 près) ; dans une maille couverte en partie par un corps, au prorata de sa part fluide |
| Grille chaude sous-maille (`HotGauze`, tube de Rijke) | fils de diamètre d espacés de e à T_s : par maille π k Nu (T_s − T)/(e dx) W/m³, Nu = 0.24 + 0.56 Re^0.45 au Reynolds du fil ρ \|u\| d/μ (Collis & Williams 1959, loi de King) ; coefficient qui suit la vitesse avec le retard des fils τ = 0.2 d/\|u\| (Lighthill 1954) ; chauffe implicite C (T_s − T)(1 − e^(−h dt/C)) | la chaleur d'une grille suit l'écoulement, avec retard : le moteur d'un tube de Rijke |
| Énergie cinétique du schéma (`mp_kinetic.rs`) | par face : D = ½ (ρ_n u_n² − Σ F c² − ρ_{n+1} u_{n+1}²) du transport et ½ ρ_f (u_{n+1} − u_a)² des forces et de la projection rendus en chaleur ; ½ Δρ_f u² de la remise à zéro d'une source, et l'énergie cinétique qu'apportent les faces gardées d'un évent, pris à l'énergie interne ; travail d'écoulement d'une source p_R (Δm/ρ_R − dt ∇·u_{n+1}) ; l'énergie cinétique ½ F c² qu'un volume de contrôle envoie dans une face fixe (mur, solide) y est rendue en chaleur (arrêt inélastique) ; aux deux mailles au prorata des masses | ce que le schéma perd ou crée d'énergie cinétique revient à l'énergie interne là où il le fait : énergie totale d'un tube à choc fermé à 1e-14 ; une boîte emplie par une réserve reçoit h₀ à quelques 1e-4 près |
| Échange entre groupes d'une maille mixte | G_g = λ 2 k_g / (α_g dx²), en série avec le film de vapeur s'il y en a un ; T_i = Σ G_g T_g/(1 + a_g) / Σ G_g/(1 + a_g), a_g = dt G_g / C_g, implicite exact | équilibre thermique progressif entre phases non miscibles (huile à 2000 °C au contact de l'eau) |
| Ébullition en film (Leidenfrost, `mp_film.rs`) | film dès que T_c = (e_h T_h + e_l T_l)/(e_h + e_l) > T_MFB = 27/32 T_crit (Spiegler), e = √(k ρ c) ; conductance h_FB/dx, h_FB = h_c + ¾ h_r (Bromley), h_c = 0.425 [k_v³ ρ_v g Δρ h'/(μ_v ΔT λ_c)]^¼ (Berenson), h' = L + 0.4 c_p,v ΔT, λ_c = √(σ/(g Δρ)), h_r à ε = 0.85 ; le liquide chaud hors du partage de la chaleur latente | lave ou huile très chaude dans l'eau : 295 W/(m²·K) à 1400 K, la vapeur isole le liquide chaud au lieu d'une vaporisation d'un coup |
| Échange grains ↔ fluide (Ranz–Marshall) | aire volumique 6 α_s/d, Nu = 2 : G = 12 α_s k_f / d² | une poudre se met en quelques millisecondes à la température du gaz qui la baigne |
| Rayonnement des gaz chauds (optiquement mince, TNF Workshop) | q = 4 σ_SB Σ_k p_k a_P,k(T) (T⁴ − T_amb⁴), coefficients moyens de Planck de H₂O et CO₂ (RADCAL) | refroidissement des fumées et des gaz brûlés |
| Rayonnement dans un tas de grains (Damköhler, Schotte) | k_rad = 4 σ_SB ε_r d T_m³, ε_r = ε/(2 − ε), T_m³ = (T_a² + T_b²)(T_a + T_b)/4 | des braises chauffent le bois voisin à travers un lit chaud |
| Solides thermiques | isotherme (T imposée) ou chauffant (puissance volumique, W/m³) | plaques chauffantes, parois froides |
| Chauffage d'une zone | T tend vers la cible avec τ = 0.2 s, à la puissance maximale près | pinceau « Chauffer », action `chauffer` des protocoles |
| Chaleur d'un corps rigide (capacité localisée) | une température par corps, capacité M c_p (nombre de Biot faible) ; conductance L k_h / dx avec k_h harmonique du corps et du fluide | une bille chaude qui réchauffe l'eau qui l'entoure |
| Chaleur de frottement des grains | Φ = τ : D, rendue aux grains | énergie dissipée par un tas qui s'écoule |

## 5. Changements d'état (`mp_thermo.rs`)

| Loi | Forme | À quoi elle sert |
|---|---|---|
| Clausius–Clapeyron, chaleur latente de Kirchhoff | L(T) = L_réf + (c_p,v − c_p,l)(T − T_réf) ; p_sat(T) intégrée analytiquement ; h_v − h_l = L(T) exactement | courbe de vapeur saturante (±4 % des tables de 20 à 150 °C), cohérente avec le bilan d'énergie |
| Ébullition et condensation à l'interface (Hardt–Wondra) | la maille d'interface est ancrée à T_sat(p) : dm = C (T − T_sat) / L(T), limité par la masse disponible | ébullition sur une plaque chaude, condensation sur une paroi froide |
| Germes dans le liquide (Schnerr–Sauer) | taux de création de vapeur des bulles sous-maille, plafonné par l'énergie disponible | nucléation dans un liquide surchauffé |
| Cavitation | vapeur créée là où p < p_sat(T), la pression étant relâchée à p_sat | un liquide tiré se vaporise au lieu de supporter une traction |
| Évaporation dans un gaz mélangé (Dalton) | équilibre à la PRESSION PARTIELLE de la vapeur : x_v p = p_sat(T) | évaporation dans l'air humide, condensation dans les fumées |
| Dissolution d'un gaz (loi de Henry) | interface (maille mixte, ou maille de liquide voisine d'une maille de gaz) à l'équilibre avec la pression partielle du gaz, c_s = H(T) x_g p, H(T) = H_ref exp(c (1/T − 1/T_ref)) ; le liquide de la maille s'en approche au flux k_L (c_s − c) : relaxation exponentielle vers l'équilibre de la maille, λ = k_L / (V_L dx), jamais au-delà ; k_L = 2D/(V_L dx) (diffusion depuis l'interface, Dirichlet en volumes finis) + √(D S) (renouvellement de la surface, divergence de surface, S taux de déformation) ; le gaz dissous D, fluide miscible avec le liquide, s'y répand par diffusion (Fick) ; e0 de D tel que h_D − h_g = −R c / M (chaleur de dissolution cohérente avec van 't Hoff) | CO2 dans l'eau (1.45 g/L sous 1 atm à 25 °C) ; absorption par l'eau calme : m = 2 c_s √(D t/π) à −5.9 % (maille de 0.1 mm), −2.7 % (0.05 mm), ordre 1 (`still_water_absorbs_carbon_dioxide_as_the_penetration_theory_says`) ; bulle de CO2 de 8 mm qui monte : 17 % dissous en 0.6 s, k_L ≈ 6.5e-4 m/s pour 2.3e-4 (Higbie) ; pas de germination de bulles dans le liquide sursaturé |
| Partage de la chaleur latente | prise au liquide qui RESTE (C_l − dm c_l) et aux autres groupes au prorata de χ C_g (χ, couplage thermique du pas), hors vapeur liée à son liquide et hors grains (λ fini) : ils changent de température d'autant | une eau qui s'évapore refroidit d'autant son reste et l'air qui l'entoure ; les grains ne le ressentent que par leur surface |
| Gel et fusion, méthode enthalpique | à T_f, la chaleur latente L_f ramène le liquide (ou le solide) à T_f : il gèle (ou fond) juste assez ; un liquide tout gelé donne le reste de son énergie au solide avant le test de fusion | glace qui fond, eau qui gèle sur une paroi froide (front de Stefan à 0.2 %) |
| Surfusion et front de dendrites | gel seulement sur un germe ou au-delà de ΔT_n de surfusion ; front v = a (ΔT / 1 K)^b (revue de Libbrecht 2014) | une eau surfondue qui gèle d'un coup en neige fondante (10 % de glace à −8 °C) |

## 6. Chimie et combustion (`mp_species.rs`, `phases.rs`)

| Loi | Forme | À quoi elle sert |
|---|---|---|
| Arrhenius modifiée et action de masse | k(T) = A Tᵇ exp(−E_a/(R T)) ; r = k Π c_i^{o_i} (1 − Q/K_c si réversible), c = m/M | vitesse de toutes les réactions en phase gazeuse |
| Équilibre thermodynamique | K_c = exp(−ΔG°/(R T)) (P°/(R T))^Δn, ΔG° tiré des h_f°, s° et c_p(T) des espèces | réactions réversibles : dissociation de CO₂ et de H₂O dans les flammes |
| Radicaux à l'équilibre (option `combustion_radicaux`) | OH, H, O (h_f°, s° JANAF/ATcT, c_p(T) linéaire ajusté sur h(2000 K) − h(298 K)) ; H₂O ⇌ ½ H₂ + OH, H₂ ⇌ 2 H, O₂ ⇌ 2 O réversibles, Ea = Δh, k_f(2400 K) = 1e4 /s : à l'équilibre en quelques µs dans les gaz brûlés, gelées dans les gaz frais ; ce ne sont pas des cinétiques mesurées (pas de chaînes ni de chocs à trois corps), seul l'équilibre compte | explosion H₂–air fermée depuis 1000 K : 2891.1 K pour l'équilibre 2891 K (3070 K sans radicaux) ; flamme de méthane 2219 K (référence 2226 K, 2234 K sans) |
| Chaleur de réaction | portée par les enthalpies de formation (décalages e₀) : e inchangée par la réaction, T monte d'elle-même | dégagement de chaleur cohérent avec la thermochimie |
| Mécanismes globaux | Westbrook–Dryer (CH₄, CO), Marinov (H₂) | flammes de méthane, d'hydrogène, explosions |
| Diffusion des espèces (Fick, correction de Hirschfelder–Curtiss) | J_k = −ρ D_k ∇Y_k + Y_k Σ_j ρ D_j ∇Y_j (Σ J_k = 0) ; coefficient de face en moyenne harmonique de ρ D_k (exacte pour deux couches en série), sous-pas explicites sous une borne par maille | mélange des gaz ; chaque espèce a sa diffusivité (H₂ diffuse 3 à 4 fois plus vite que O₂) ; interdiffusion H₂–N₂ à 2e-4 de la solution exacte |
| Flamme épaissie dynamique (TFM, Colin et al. 2000 ; Légier et al. 2000) | diffusivités × F, vitesse de réaction ÷ F dans la flamme : S_L ∝ √(D ω) conservée | une flamme de 0.4 mm résolue sur quelques mailles (vitesse de flamme du méthane : 0.390 m/s) |
| Flammes de diffusion | dans une maille chaude où combustible et comburant arrivent de part et d'autre (indice de Takeno négatif), avancement au moins au rythme du mélange τ = √(2Δ/g) | un jet de méthane brûle à l'air libre sans décrocher |
| Réactions de surface des grains | r = S_v C_ox / (1/k_s + 1/k_d), S_v = 6 α_s/d, k_s Arrhenius, k_d = Sh D_ox/d avec Sh = 2 | combustion du charbon (C + O₂ → CO₂, C + ½ O₂ → CO) et réaction de Boudouard (C + CO₂ → 2 CO), limitées par la cinétique puis par la diffusion de l'oxygène |
| Réactions en volume des grains (pyrolyse) | premier ordre en quantité de grains, Arrhenius, à la température du grain | bois → charbon de bois + gaz ; houille → charbon + méthane |
| Loi de Vieille (poudre noire) | la surface des grains régresse à r = a (p / 1 atm)ⁿ dès l'allumage ; produits à la température adiabatique | déflagration d'un tas de poudre, plus vive sous pression |
| Allumage | noyau de gaz brûlés à 2200 K | allumer un mélange (pinceau « Allumer », action `allumer`) |

## 7. Grains (`mp_granular.rs`, `mp_friction.rs`, `mp_percolation.rs`)

| Loi | Forme | À quoi elle sert |
|---|---|---|
| Vitesse terminale d'un grain (Ferguson et Church 2004) | w_t = R g d² / (18 ν + √(0,75 C₂ R g d³)), R = (ρ_s − ρ_f)/ρ_f, C₂ = 0.4 | sédimentation, du régime de Stokes à celui de Newton ; un grain plus léger remonte |
| Entravement (Richardson–Zaki, exposant de Rowe 1987) | w = w_t (1 − α_s)ⁿ, n = (4.7 + 0.41 Re^0,75)/(1 + 0.175 Re^0,75) (4.7 → 2.35) ; pas de dérive dans le squelette d'un lit qui percole (la percolation y porte déjà l'écoulement, avec Ergun) | un nuage dense tombe moins vite qu'un grain seul ; lit fluidisé qui gonfle selon Ergun (+12 % à 1.3 U_mf) |
| Tassement | α_s ≤ α_max (0.6 environ) | un tas se forme au fond |
| Frottement de Coulomb continu (Drucker–Prager régularisé) | μ_g = tan φ · p_s / (2 √(\|D\|² + δ²)), p_s pression de contact | un tas tient sous son angle de talus et s'effondre au-delà |
| Loi d'Ergun (Darcy–Forchheimer) | −∂p/∂n + ρ_f g_n = (μ/K) q + b \|q\| q, K = d² ε³ / (150 (1 − ε)²) (Kozeny–Carman), b = 1.75 ρ_f (1 − ε)/(ε³ d) | un fluide qui traverse un lit de grains ou une grille (tirage d'un feu, infiltration) |
| Pression de contact (Terzaghi), lits à deux pressions | p fluide des pores, σ′ ≥ 0 multiplicateur du squelette incompressible ; σ′ = 0 : le lit se soulève | lit fluidisé : vitesse minimale de fluidisation d'Ergun |

## 8. Corps rigides (`mp_bodies.rs`, `mp_contacts.rs`, `mp_body_heat.rs`, `mp_links.rs`)

| Loi | Forme | À quoi elle sert |
|---|---|---|
| Domaine fictif | fraction exacte de chaque maille couverte (découpage de Sutherland–Hodgman), Σ m/ρ + α_corps = 1, faces ouvertes à 1 − α | un corps aux bords lisses dans une grille carrée, sans marches d'escalier |
| Mouvement d'un solide rigide (Newton–Euler 2D) | v(p) = V + ω × (p − G) ; M dV/dt = F, I dω/dt = Γ ; axes bloqués, pivot (Huygens : I_q = I + M \|G − q\|²) | corps libres, clapets, palettes |
| Intégration en temps d'un corps libre | saute-mouton à pas variable (Störmer–Verlet) : le corps avance à la vitesse du demi-pas, la projection le pousse de h_n a_n à la position atteinte, le pas suivant complète de ½ (h_{n+1} − h_n) a_n ; au départ, demi-poussée ½ h_0 a_0 au troisième pas, a_0 = minmod(a_1, a_2) | un pendule libre ne perd que le travail du fluide, quel que soit le pas (Euler symplectique : +3 % d'énergie par demi-période à pas ≤ 5 ms) |
| Couplage monolithique pression–corps (Causin, Gerbeau et Nobile 2005) | pression et vitesse du corps résolues ensemble : masse ajoutée implicite | un corps plus léger que l'eau reste stable (bouchon, flotteur) |
| Non-glissement au bord d'un corps | face surtout couverte (A < ½) : fluide à la vitesse du mélange, A (W* − dt ∇p/ρ), non-glissement étalé sur une maille ; face au moins à moitié ouverte : le fluide garde son glissement w − V d'un pas à l'autre, freiné par la viscosité (`cut_face_slip`) | bord effectif du fluide au milieu des faces coupées, là où passe celui du corps : masse ajoutée stable d'un pas à l'autre, traînée d'un disque à quelques % près à 10 mailles par diamètre |
| Poussée d'Archimède exacte | p(x) ≈ p_m + ρ_m g·(x − x_m) intégrée le long du bord ; force exacte (linéaire), couple par Simpson | un corps flotte à sa juste hauteur, où qu'il soit dans ses mailles |
| Contact souple (éléments discrets) | F_n = k (δ − δ₀) − c v_n, k = m ω², ω = max(√(g/δ_max), v_n/δ_max), m la masse effective au point de contact (rotation comprise ; pour un corps relié, celle de son groupe sous les liaisons, 1/(eᵀ W e)) ; au repos, au moins la raideur où la charge des forces explicites (ressorts compris) le comprime de δ_max ; frottement de Coulomb \|F_t\| ≤ μ F_n ; amortisseur implicite, et pour une paire de corps libres sur leur vitesse relative : chacun relaxe vers la vitesse normale de leur centre de masse, c_k = c (i_k + i_l)/i_k (i : inverse de la masse effective) | rebonds et frottements contre les bords, les solides et les autres corps ; une roue légère qui porte une caisse reste dans sa peau de contact |
| Coefficient de restitution | amortissement c réglé (dichotomie sur le schéma réel) pour que la vitesse de rebond vaille e fois celle d'arrivée | rebond réglable de 0 (choc mou) à 1 |
| Mouvements imposés | vitesse constante + oscillation sinusoïdale intégrée exactement ; ou lois en formules (position, vitesse, accélération, angle, rotation) | piston, batteur à vagues, agitateur, bielle–manivelle |
| Forces en formules | force et couple ajoutés à un corps libre, explicites | ressort F = −k (x − x₀), amortisseur, moteur |
| Mécanisme à un degré de liberté (bielle-manivelle, roues, engrenages, pièces en formules) | l'angle θ de l'arbre ; pour un vilebrequin, axe du piston à s(θ) = r cos θ + √(l² − r² sin² θ) ; libre, M(θ) θ̈ + ½ M′(θ) θ̇² = Q (Lagrange), M = I_volant + Σ (m \|dG/dθ\|² + I (dφ/dθ)²), Q = Σ (F·dG/dθ + Γ dφ/dθ) + couple appliqué | vilebrequin, bielle et piston menés ensemble : compresseur à vitesse imposée, moteur poussé par le gaz ; roues dentées (dents en développante, rapport des rayons), roues à aubes, cames et poussoirs |
| Liaisons (coordonnées maximales, multiplicateurs de Lagrange) | équations C(x) = 0 entre les poses de deux corps (ou d'un corps et du décor), Ċ = G V ; articulation (2 équations), glissière (2), pivot glissant (1), soudure (3), tige sans masse (1), rapport de rotation ω_B = k ω_A (1) ; vitesse de fin de pas du groupe de corps reliés : min ½ Vᵀ K V − Vᵀ b sous G V = g, dans les mouvements permis V = B y : y = H⁻¹ (Bᵀ b + G_rᵀ μ), μ = S⁺ (g − G_r H⁻¹ Bᵀ b), H = Bᵀ K B, S = G_r H⁻¹ G_rᵀ (pseudo-inverse : liaisons redondantes) ; cible g = G V̂ − (C(x̃) − C(x))/h (x̃ : la pose après h à la vitesse actuelle V̂ ; C tenu au second ordre, comme SHAKE) ; positions ramenées sur C = 0 après le pas (Gauss–Newton, métrique de la masse) | chaînes et boucles de corps libres : pendules multiples, quadrilatère articulé, bielle-manivelle libre, glissières, trains d'engrenages, corps soudés ; les forces de liaison (μ/h) ne travaillent pas |
| Ressorts entre corps | linéaire F = k (L − L0) + c L̇ le long de la ligne (corde : seulement si L > L0) ; de torsion Γ = k (Δθ − a0) + c Δω ; raideur explicite (saute-mouton, h ≤ T/20, T = 2π/√(k Σ g·M⁻¹g)), amortisseur implicite (K += h c g gᵀ) | ressorts, cordes, amortisseurs, rappels de torsion : suspensions, oscillateurs, volets |
| Bilan des forces d'un corps | M (Vⁿ⁺¹ − Vⁿ)/dt = F_fluide + F_contacts + F_loi + M g, au pas près (Vⁿ : la vitesse qui a déplacé le corps pendant le pas, complément du saute-mouton compris ; amortisseur des contacts à la vitesse obtenue) | mesures `corps n fx \| fy \| couple [contact \| loi \| liaisons \| total]` : ce que subit un corps, poste par poste (+ F_liaisons) |
| Échange de chaleur corps–fluide (`exchange_body_heat`, `body_wall_h`) | conductance du bord L k_h/dx (deux demi-mailles, implicite) ; couche limite plus fine qu'une demi-maille (Nu > 2 D/dx) : loi de paroi Nu k/D, Churchill & Chu (1975) en convection naturelle, Churchill & Bernstein (1977) en forcée, (Nu_n³ + Nu_f³)^⅓, D = périmètre/π, rapportée au fluide à deux mailles du bord | un corps chaud dans l'eau cède sa chaleur à h ≈ 1000 W/(m²·K) à 10 mailles par diamètre (250 sans la loi, 1230–1400 selon la corrélation) |

## 9. Bords et cellules spéciales (`mp_cells.rs`)

| Élément | Loi | À quoi il sert |
|---|---|---|
| Faces à vitesse imposée | vitesse normale fixée, condition de Neumann avec flux dans la pression | entrées et sorties de bord, émetteurs, puits, pompes |
| Entrée supersonique | entrée à vitesse et température imposées dont le fluide entre à ρ(p, T), p imposée (sinon : la pression de la maille du bord) : tout l'état entrant est donné, les trois caractéristiques entrent | écoulement plus rapide que le son qui entre (soufflerie supersonique, choc réfléchi) |
| Sortie libre | faces du bord à vitesse imposée, prise au début du pas sur la face intérieure voisine (sa part sortante) : rien d'imposé au fluide, δp à gradient nul, masse et énergie sortent par le transport | écoulement supersonique qui sort (tuyère, jet, détente) ; une sortie subsonique est un bord ouvert |
| Cellules épinglées | composition remise à une cible à chaque pas, δp = 0 (Dirichlet) ; leur pression : celle d'un évent ou d'une réserve, sinon la moyenne de leurs voisines fluides non épinglées (le fluide d'une buse est créé à la pression du lieu) | puits (aspirent), émetteurs (créent un fluide), téléporteurs, évents |
| Puits | aspire le fluide voisin à une vitesse donnée sur chaque face ouverte et le fait disparaître (compté dans les bilans de bord) | vidange, aspiration |
| Émetteur | SOURCE : ajoute une phase à une température donnée sans jamais en avaler. Buse : l'expulse à (v_x, v_y) par les faces qui sortent (débit massique ρ(p_lieu, T) v A). Réserve (sans vitesse) : maille épinglée à sa pression p, faces vers le fluide voisin en clapets sans seuil vers le dehors, pression totale p à la sortie (p − ½ ρ w²) ; une boîte fermée monte jusqu'à p | jet, source de fumée, bulleur ; alimentation à pression donnée (bouteille, réseau) |
| Téléporteur | aspire à une vitesse donnée ; le fluide absorbé (composition, T) réapparaît autour de sa destination avec le même débit volumique ; les sources d'une même destination additionnent leurs débits et mélangent leurs fluides | boucle de recirculation, circuit fermé |
| Évent intérieur | maille épinglée sur un réservoir de fluide ambiant à la pression p : le fluide qui en sort vers le domaine a p pour pression totale (statique p − ½ ρ w²), celui qui y entre disparaît ; faces libres | ouverture au milieu du domaine, tirage d'une cheminée |
| Accélérateur | accélération de volume ajoutée aux faces, comme la pesanteur | ventilateur, agitation |
| Grille | faces fermées au mélange, le fluide passe par percolation (Ergun, trous de taille d) | sole d'un foyer, tamis |
| Vanne | faces fermées sur la part fermée, le fluide reste | vanne à guillotine, réglable de 0 à 100 % |
| Pompe (compresseur) | vitesse imposée sur les faces de la zone : débit volumique fixé | pompe, compresseur (en aval fermé, la pression monte) |
| Clapet anti-retour | faces de la zone dans le sens permis σ, libres ou fermées (vitesse imposée nulle) ; les autres fermées. Au début du pas, poussée Δ = σ (p_a − p_b + ρ̄ g dx) (poids du fluide déduit) : une face fermée s'ouvre si Δ dépasse le seuil (porté par la face de sortie de chaque rangée) ; une face ouverte, de vitesse w > 0 dans le sens permis, se ferme si Δ < −10⁻³ p et w + dt Δ / (ρ̄ dx) < 0 (la contre-pression l'inverserait pendant le pas). Après la projection, une face où la vitesse s'inverse malgré tout est remise à zéro et fermée, avant le travail de pression (`close_reversed_check_valves`, k_cv_close) | clapet : une chambre gonflée garde sa pression quand la pompe s'arrête (la fermeture anticipée évite la détente de 2.4 % que prévoyait la projection) |
| Ventilateur | force ρ σ ((u_x, u_y) − u) par unité de volume, explicite, pas borné à 1/σ ; en régime établi, saut de pression ρ σ L (\|v\| − u) à travers la zone de longueur L : une courbe Δp(Q) linéaire, réglée par la pression à débit nul et le débit à pression nulle ; composante transverse ramenée à 0 (redresseur) | ventilateur, soufflante, extracteur |
| Chauffe-fluide | puissance volumique imposée (W/m³) apportée au fluide de la maille, répartie entre ses groupes au prorata de leur capacité calorifique (ils chauffent au même rythme) ; le fluide traverse | résistance plongée, effet Joule ; Rayleigh–Bénard à flux imposé |
| Membrane sélective | grille (faces fermées au mélange, arrête les grains) qui ne laisse percoler que le GAZ : conductance de Darcy du gaz de la membrane, multipliée par la part de gaz du fluide de la maille amont ; seul le gaz est transporté | évent respirant, membrane hydrophobe : le liquide reste, le gaz passe |
| Couche éponge | force de volume −σ (u − u_cible) aux faces (σ moyenne des deux mailles, 0 hors de l'éponge), implicite : −σ dt (u_n − u_cible) / (1 + σ dt) avec u_n la vitesse du début du pas — seule, la vitesse devient (u_n + σ dt u_cible) / (1 + σ dt) ; la pesanteur n'est pas amortie, l'équilibre hydrostatique reste. Taux en rampe quadratique depuis l'entrée de la zone | bord absorbant : plage d'un bac à houle, ondes de pression d'une explosion à l'air libre (vitesses amorties en exp(−σ t) à 1 % près, CPU et GPU) |

## 10. Méthodes mathématiques et numériques

| Méthode | Forme | À quoi elle sert |
|---|---|---|
| Grille décalée (MAC) | p, T, m_k aux centres ; u sur les faces verticales, v sur les horizontales | couplage pression–vitesse sans oscillations en damier |
| Volumes finis conservatifs | flux échangés face par face | masse et énergie conservées à l'arrondi près |
| Projection (Chorin), implicite en pression | vitesse prédite, puis corrigée par ∇p | incompressibilité approchée et compressibilité ensemble |
| Méthode de Newton | 2 à 4 itérations sur la fermeture V(p) ≈ V(p_k) − κ_eff (p − p_k) ; inexact : les résolutions suivantes d'un pas visent le résidu absolu de la première | pression d'une maille dont les fluides ont des équations d'état non linéaires |
| Gradient conjugué préconditionné par multigrille (MGPCG, McAdams et al. 2010) | V-cycle : agrégation 2×2, opérateur grossier rediscrétisé, Gauss–Seidel rouge-noir ; hiérarchie gardée d'une itération de Newton à l'autre (seule la diagonale change) ; ou Cholesky incomplet IC(0). Avec des corps libres, GMRES préconditionné à droite par le même V-cycle (jacobienne exacte, non symétrique) ; sur le GPU, opérateur sous forme différence et gradient conjugué flexible | système de pression symétrique défini positif, en 10 à 30 itérations quelle que soit la grille |
| VOF géométrique PLIC | normale MYC (Aulisa et al. 2007), d'ordre 2, formules analytiques de Scardovelli et Zaleski (2000), balayages directionnels, limiteur de sortie | interface nette entre fluides non miscibles, volumes exacts |
| Quantité de mouvement conservative | ρ u transportée avec les mêmes flux de masse que le VOF ; valeur transportée u₀ + ½(1 − ξ) σ, pente MC, ξ le nombre de Courant de la frontière ; flux des bords décentrés (sortie : vitesse de la face ; entrée : vitesse tangentielle du dehors) | stabilité des grands rapports de densités (eau/air = 1000) |
| Semi-lagrangien MacCormack limité | remontée des caractéristiques, correction d'erreur bornée | transport de la vitesse (option) |
| Schéma θ du couple transport–pression (`theta`, FORLATER.md A1) | transport par wⁿ = θ uⁿ + (1 − θ) uⁿ⁻¹ ; la fermeture anticipe la part θ du transport suivant, θ (θ uⁿ⁺¹ + (1 − θ) uⁿ) (matrice (κ/dt) δp − θ² ∇·(dt/ρ ∇δp)) ; travail de pression −p ∇·uⁿ⁺¹ plus la divergence du flux p̄_f Δ_f, Δ = uⁿ⁺¹ − ŵ, ŵ = (1 − θ) wⁿ + θ² uⁿ⁺¹ + θ (1 − θ) uⁿ — isentropique au premier ordre (∇·ŵ est la compression réalisée), énergie totale exacte | son sans perte à θ = ½ (\|λ\|² = (1 + (1 − θ)² a²)/(1 + θ² a²), a = ω dt), modes raides amortis de (1 − θ)/θ par pas |
| Bord ouvert non réfléchissant (`bord … absorbant`, FORLATER.md A3) | p_b = p_dehors + ρ c u_sortant à la face du bord, à une demi-maille : sa vitesse est celle du bord ouvert divisée par 1 + 2 c dt/dx, son couplage dans la matrice de même (condition de Robin) | une onde plane qui sort ne revient pas (1.5 % d'une impulsion) |
| MUSCL, limiteur de van Leer | température et pression reconstruites aux faces (T_f, p_f = p_d + ½ (1 − ξ) φ_vL) ; la masse de face prend ρ(p_f, T_f) (`pression_aux_faces`), l'énergie e(T_f) | transport de la chaleur peu diffusif sans oscillations ; chocs et détentes au second ordre, contacts sans pression parasite (p_f = p à un contact) |
| Viscosité implicite | gradient conjugué préconditionné par un V-cycle multigrille par composante (Jacobi sur le GPU) sur l'opérateur symétrique (ρ/dt) − ∇·μ(∇ + ∇ᵀ) | fluides très visqueux et frottement des grains sans réduire le pas |
| Intégration de la chimie | sous-pas adaptatifs : point milieu pour les réactions irréversibles, Euler implicite (Newton) pour les réversibles | chimie raide près de l'équilibre |
| Runge–Kutta d'ordre 4 | intégration sur un pas des lois de vitesse et d'accélération des corps | mouvements imposés en formules |
| Bornes du pas de temps | CFL dt ≤ cfl dx/\|u\| ; pesanteur dt ≤ ½ √(dx/g) ; capillarité dt ≤ √((ρ_min + ρ_max) dx³ / (4π σ)) ; viscosité explicite ; chimie, flammes, grains (½ maille), corps (0.15 maille), contacts (8 pas par période), ressorts (20 pas par période) ; croissance ≤ ×2 ; en option, borne acoustique (u_max + c_max) dt/dx ≤ C_ac, c² = place/(ρ κ_eff) (κ_eff de la dernière projection). Nombres réglables par protocole (`réglage`, EXPERIENCES.md) | stabilité sans limite acoustique ; le son et les chocs résolus en temps avec C_ac |
| Filet de sécurité | un pas qui donne un état invalide est refait avec dt divisé, jusqu'à dt/1024 | robustesse face aux chocs thermiques violents |
| Interpolation bilinéaire | entre les centres de mailles (vitesses : entre les faces) | sondes « T en (x, y) » des protocoles |
| Comptage des flux | volume et masse de chaque phase passés par les faces suivies, comptés par le transport lui-même | débits exacts à travers une ligne |
| Calcul parallèle déterministe | tranches de lignes, ordre des sommes fixé | même résultat au bit près quel que soit le nombre de fils |

## 11. Architecture : ce qui a été choisi, et pourquoi

### 11.1 Un seul mélange, une vitesse par maille

- **État** (`multiphase.rs`), sur une grille décalée (MAC) :
  - par maille, la masse partielle m_k de chaque phase (fluides, vapeurs, espèces chimiques, grains), l'énergie interne e_g de
    chaque groupe thermique et la pression p ;
  - par face, la vitesse normale u ou v.
- **Grandeurs dérivées** (α, ρ, T, μ, k) : recalculées depuis l'état par `refresh`, jamais transportées.
- **Pourquoi des masses.** Elles sont les variables conservées : chaque flux sort d'une maille et entre dans sa voisine, les bilans
  tombent juste à l'arrondi près. Un changement d'état, une réaction, une cellule spéciale ne sont que des transferts de masse et
  d'énergie entre phases d'une même maille.
- **Une vitesse par maille** (modèle de mélange) : un seul système de pression pour toutes les phases, et le même schéma pour une
  goutte, une flamme ou un tas de sable. Le prix : pas de glissement entre phases d'une même maille (souffle d'un tas de poudre
  qui emporte ses grains, BUGFIXES.md § 1). Les grains glissent quand même par leur vitesse de
  sédimentation et par la percolation (§ 11.6).
- **Groupes thermiques.**
  - Les phases miscibles (air, vapeur d'eau, gaz brûlés) forment un groupe et partagent une température.
  - Deux groupes non miscibles d'une même maille gardent chacun la leur et s'échangent de la chaleur par une conductance (§ 4).
  - Une huile à 2000 K posée sur l'eau ne se met donc pas à l'équilibre en un pas, et la vapeur suit le liquide dont elle vient.

### 11.2 La pression vient de la fermeture

- Pas de contrainte ∇·u = 0 : la pression est celle qui fait remplir exactement chaque maille,
  Σ m_k/ρ_k(p, T_k) + α_corps = 1.
- La projection de Helmholtz (§ 3) la résout implicitement :
  - itérations de Newton sur la fermeture, avec la compressibilité du mélange κ_eff ;
  - gradient conjugué préconditionné par multigrille (MGPCG) pour le système linéaire (`mp_pressure.rs`, `mp_mg.rs`) ; GMRES,
    préconditionné par le même V-cycle, quand des corps libres le rendent non symétrique (§ 11.7).
- **Pourquoi.** Un même schéma tient les gaz (explosions, piston), les liquides raides (Tait : coup de bélier) et leurs mélanges, et
  l'acoustique implicite ne borne pas le pas par la vitesse du son. Un changement d'état devient une source de volume, absorbée par
  la même résolution.
- **Correction de fermeture.**
  - L'écart de fermeture hérité du pas précédent, err0, est corrigé dans le second membre.
  - On corrige f = err0 − dt ∇·uⁿ, l'erreur qui restera après l'advection du pas, et non err0 lui-même.
  - Raison : la vitesse uⁿ porte déjà la correction décidée au pas précédent. Corriger err0 la refaisait, et l'on obtenait un
    oscillateur neutre de période 6 pas : rupture de barrage avec ε jusqu'à 45 % dans l'eau pure et des pressions de 93 bar.
- **Masse volumique de la projection** : `rho_mix` = Σ m, la masse que transporte la quantité de mouvement, rapportée à la place que
  les corps laissent au fluide — et non Σ m / V. Le schéma est alors un schéma décalé à correction de pression conservatif (Herbin,
  Kheriji & Latché 2014) : quantité de mouvement et énergie sont conservées à la traversée d'un choc, et le tube de Sod est exact.
  Avec Σ m / V, la force de pression agissait comme V ∇p là où la fermeture n'est pas tenue (choc : V − 1 ne dépend pas de dx) :
  choc 1.1 % trop rapide (FORLATER.md S1).
- **κ_eff et l'échauffement dT/dp** de la fermeture sont ceux que réalisera le modèle d'énergie e(T) (§ 2) : la fin du pas ne
  contredit pas la projection. La forme thermodynamique κ_T − T β²/(ρ c_p) supposait un échauffement isentropique que e(T) ne
  produit pas : l'écart revenait chaque pas dans err0 (AUDIT.md C5).
- **Newton inexact.** La première résolution d'un pas fixe le résidu absolu visé, `pressure_tol` ‖b₁‖ ; les suivantes, dont le
  second membre est 1e3 à 1e6 fois plus petit, s'arrêtent au même résidu absolu au lieu de reprendre la même précision relative.
  Gradient conjugué −22 à −38 % par pas, résidu final du même ordre (AUDIT.md C1). La hiérarchie du multigrille est gardée
  d'une itération à l'autre : seule la diagonale κ/dt change (C2).

### 11.3 Le pas : un découpage d'opérateurs

`step_raw` (mp_step.rs), dans l'ordre :

1. **Préparation.**
   - `refresh` ;
   - cellules spéciales : faces à vitesse imposée, mailles épinglées remises à leur cible ;
   - choix du pas, avec les bornes du § 10.
2. **Corps en mouvement.** Glissement des faces coupées et débit collé au corps.
3. **Prédiction.**
   - Forces de volume, sur l'état n : pesanteur, viscosité explicite, accélérateurs, éponges, ventilateurs.
   - Transport des masses et des énergies par PLIC avec uⁿ (débit relatif aux corps).
   - Transport de la quantité de mouvement avec les mêmes flux de masse, d'où u*.
4. **Corps, percolation, téléporteurs.**
   - Les corps avancent ; le fluide qu'ils emportent passe les faces avec eux (`carry_fluid`).
   - La percolation transporte le débit de Darcy du pas précédent.
   - Les téléporteurs déplacent ce qu'ils ont absorbé.
5. **Thermique et chimie, sur l'état transporté.**
   - Grains : sédimentation, pyrolyse.
   - Sources de chaleur, facteur d'épaississement des flammes.
   - En sous-pas : conduction, diffusion des espèces, chimie.
   - Chaleur des corps, rayonnement, changements d'état.
   - Échanges entre groupes et avec les grains, fusion.
6. **Avant la projection**, sur l'état transporté.
   - `refresh` ;
   - tension de surface et pesanteur des interfaces, divisées par la masse volumique de face de la projection ;
   - viscosité implicite, puis la chaleur de la dissipation visqueuse du pas (parts explicite et implicite) ;
   - forçage des solides lisses.
7. **Projection.**
   - Elle donne pⁿ⁺¹ et uⁿ⁺¹, avec la percolation et les corps libres dans le même système (§§ 11.6 et 11.7).
   - Puis fermeture des clapets dont l'écoulement s'inverse.
8. **Fin du pas.**
   - Travail de pression −p ∇·(u + q), avec la vitesse et le débit de Darcy finaux.
   - Comblement des cavités, `refresh` final.

**Pourquoi cet ordre.**
- La thermique vient après le transport : la conduction et les changements d'état voient le fluide là où il est.
- La projection vient après tout ce qui change les volumes : dilatation, changement d'état, réactions. Elle les absorbe dans la même
  résolution.
- Le travail de pression vient en dernier, avec la vitesse qui a réellement déplacé le fluide : la détente d'un gaz et la chaleur
  latente sont rendues exactement.
- La tension de surface et la pesanteur des interfaces sont tirées de l'état transporté, juste avant la projection.
  - Elles voient la même interface et la même masse volumique de face que le gradient de pression : une interface au repos est
    en équilibre discret exact (« balanced force », Francois et al. 2006).
  - L'interface avance avec uⁿ : tirée de xⁿ, la force ferait un Euler explicite du couple (x, u), qui amplifie chaque onde
    capillaire de √(1 + ω² dt²) par pas. Tirée de xⁿ⁺¹, c'est un Euler symplectique, neutre tant que ω dt < 2, la borne capillaire
    du pas (AUDIT.md B2).

**Filet de sécurité** (`step`).
- Un pas qui donne un état invalide (NaN, température aberrante, nombre de Courant dépassé) repart de l'instantané du début du pas,
  à dt/4, jusqu'à cinq fois.
- Les forces sur les corps et les ressorts des contacts reviennent avec l'état.
- Un prédicteur-correcteur, qui transporte avec (uⁿ + uⁿ⁺¹)/2, existe en option. Il est désactivé : la correction de fermeture du
  § 11.2 a ôté la boucle qu'il amortissait.

### 11.4 Transport

- **PLIC conservatif à balayages directionnels** (`mp_advect.rs`, `vof.rs`).
  - Un balayage en x puis un en y, l'ordre alternant d'un pas à l'autre.
  - Chaque phase non miscible a son interface reconstruite (normale MYC, d'ordre 2) ; la masse d'une bande de fluide se lit dans
    la maille donneuse en m/α.
  - Une bande de gaz part à la température reconstruite à la face, T_f : sa masse est celle de son volume à T_f,
    m/α · ρ(p, T_f)/ρ(p, T̄). Prise en m/α seul, un gaz qui part plus chaud que sa maille emportait trop de volume : vitesse
    parasite de 7.5 % à un front 293 → 600 K, sans convergence en dt (AUDIT.md A1).
  - Les flux sont appliqués face par face, dans l'ordre des indices.
  - α n'est remis à jour qu'au `refresh` suivant.
- **Quantité de mouvement** : ρu transportée avec les MÊMES flux de masse.
- **Pourquoi.**
  - L'interface reste nette et les volumes exacts.
  - Avec des flux de masse et de quantité de mouvement différents, une face d'air qui reçoit un peu d'eau prenait des vitesses
    absurdes : rapport de densité 1000.
  - La forme « flux pure » (sans balayages) diverge sur un jet d'eau dans l'air (BUGFIXES.md § 1).

### 11.5 Cellules spéciales : deux mécanismes partagés

Toutes les cellules spéciales (`mp_cells.rs`, § 9) reposent sur l'un de deux mécanismes, plus des forces ou des sources.
- **Faces imposées.** La vitesse normale d'une face est fixée ; la pression y voit un flux connu (Neumann).
  - Utilisées par les pompes, les clapets, les vannes, les bords à vitesse imposée et les émetteurs.
  - Les grilles et les membranes ont leurs faces fermées au mélange.
- **Mailles épinglées.** La composition d'une maille est remise à une cible à chaque pas, et δp = 0 (Dirichlet).
  - Utilisées par les puits, les émetteurs, les téléporteurs et les évents.
  - La réserve d'un émetteur sans vitesse joint les deux : maille épinglée à sa pression, faces en clapets vers le dehors. Une
    maille épinglée à faces libres est un réservoir à deux sens : elle avale autant qu'elle donne.
  - Une source (émetteur, destination d'un téléporteur) ne diffuse pas les espèces par ses faces : la diffusion de Fick échange
    des masses égales, pas des volumes égaux. L'hydrogène qui sortait d'une réserve emportait 14.5 fois plus de moles que l'air
    qui y entrait, et cet air était détruit à la remise à zéro : une boîte fermée montait au-dessus de la pression de sa réserve.
    Une source n'alimente que par l'écoulement ; un évent, à faces libres, diffuse.
  - Les faces d'une réserve sont advectées, celles d'un évent non (comme un bord ouvert). Le fluide de la réserve entre au repos,
    à sa température : une boîte rigide emplie reçoit l'enthalpie d'arrêt de la réserve à 0.1 % près. Sans advection, il sortait
    avec ½ w² en plus (GPU jusqu'au 2026-12-10 : +8.6 % d'énergie). L'énergie cinétique du jet est prise à l'énergie interne là
    où la remise à zéro la crée, et ce que le transport et la projection en dissipent revient en chaleur (`mp_kinetic.rs`).
- **Forces de volume** (accélérateurs, éponges, ventilateurs) et **sources de chaleur** (solides chauffants, chauffe-fluides).
- **Pourquoi.** Un nouvel élément réutilise un mécanisme que la projection, le transport, les bilans et le GPU connaissent déjà ; il
  ne reste qu'à décrire ce qu'il impose.

### 11.6 Grains et milieux poreux

- **Grains : une phase eulérienne dispersée** (`mp_granular.rs`, GRANULAIRE.md). Ce sont des fractions de maille, pas des
  particules : un tas de millions de grains coûte une phase de plus.
  - Ils suivent le mélange, plus une vitesse de dérive (Ferguson–Church, entravement de Richardson–Zaki), jusqu'au tassement.
  - Leur frottement de Coulomb est une viscosité qui dépend de la pression de contact (`mp_friction.rs`).
  - Leur chaleur passe par une conductance grain–fluide (§ 4).
- **Percolation** (`mp_percolation.rs`). Le fluide traverse un squelette tassé, une grille ou une membrane selon Darcy–Forchheimer
  (Ergun), DANS la projection :
  - la conductance C/dx² de chaque face poreuse s'ajoute au stencil de la pression, et ∇·q au second membre ;
  - le débit q de chaque face est gardé et transporté au pas suivant ;
  - un lit tassé a deux pressions : celle du fluide de ses pores et σ′ ≥ 0, celle de son squelette incompressible (Terzaghi).
    Quand σ′ s'annule, le lit se soulève.
- **Pourquoi dans la projection.** Un débit de Darcy explicite serait instable : la pression diffuse dans un lit à D ~ 500 m²/s.
  Implicite, le lit, son fluide et l'écoulement autour sont résolus ensemble, et la fermeture comme le travail de pression comptent
  ∇·(u + q).

### 11.7 Corps rigides

Détails : SOLID.md § 6.
- **Domaine fictif à fractions exactes.** La fraction de chaque maille couverte par un corps est recalculée depuis sa position
  (découpage exact de polygones convexes) : aucun champ « corps » n'est transporté, il n'y a pas de marches d'escalier.
  - Chaque face est ouverte au fluide à 1 − α.
  - Le fluide qu'un corps emporte passe les faces avec lui, à l'aire exacte du corps qui les traverse.
- **Couplage monolithique.** Les vitesses des corps libres sont des inconnues de la projection : un terme de rang faible
  (dt/dx²) F W Jᵀ, trois inconnues par corps.
  - La masse ajoutée est donc implicite : un liège quatre fois plus léger que l'eau reste stable, quand le couplage explicite
    essayé diverge.
  - La force du fluide est sommée sur les morceaux du bord (J), le volume que le corps déplace passe par les faces (F) : le terme
    est la jacobienne exacte du système couplé, non symétrique. GMRES, préconditionné à droite par le même V-cycle (Saad 2003),
    la résout ; Newton converge en deux itérations, comme sans corps. Le terme symétrique F W Fᵀ, qui gardait le gradient
    conjugué, faisait converger Newton linéairement, souvent au plafond de 4 itérations (AUDIT.md N1).
  - La place que les corps prennent à une maille pendant le pas, telle que la projection la prévoit (linéaire en leurs vitesses),
    est bornée par la place de la maille : là où des pièces d'un mécanisme se recouvrent, la prévision la dépassait jusqu'à
    220 fois, et la projection chassait un volume que la maille n'avait pas (jusqu'à 3e8 Pa ; AUDIT.md N2).
- **Contacts souples** (ressort-amortisseur par contact), explicites, avec la pesanteur ; amortisseur implicite.
- **Saute-mouton à pas variable** (Störmer–Verlet) pour le mouvement des corps libres : le corps avance à la vitesse du
  demi-pas, la projection le pousse de h_n a_n à la position atteinte, et le pas suivant complète cette poussée de
  ½ (h_{n+1} − h_n) a_n, car elle vaut pour les (h_n + h_{n+1})/2 qui entourent la position. Sans ce complément (Euler
  symplectique), le pas, qui suit le mouvement, pesait trop la descente d'un pendule et trop peu sa remontée : +3 % d'énergie
  par demi-période à pas ≤ 5 ms (SOLID.md § 8).
- **Mécanismes** (`mp_mechanism.rs`) : des corps menés, dont la pose découle de l'angle d'un arbre, et une équation de Lagrange à
  un degré de liberté.
- **Liaisons et ressorts** (`mp_links.rs`) : mécanismes à plusieurs degrés de liberté entre corps libres, boucles fermées
  comprises.
  - Coordonnées maximales : chaque corps garde ses trois mouvements, chaque liaison les contraint par des équations, résolues par
    multiplicateurs de Lagrange au niveau des vitesses (comme Box2D ou Bullet). Les coordonnées réduites (un angle par
    articulation, comme `mécanisme`) demandent une écriture par topologie et ferment mal les boucles ; les liaisons en ressorts
    raides demandent un pas minuscule ou un amortissement numérique.
  - Les corps reliés forment un groupe, résolu avec la pression comme un seul corps : sa mobilité
    B (H⁻¹ − H⁻¹ G_rᵀ S⁺ G_r H⁻¹) Bᵀ remplace celles des corps dans le terme de rang faible de la projection. La masse ajoutée
    reste implicite, et les forces des liaisons sont celles que la projection demande, sans itération entre le fluide et le
    mécanisme.
  - Cible de vitesse prédictive (SHAKE ; Ryckaert, Ciccotti et Berendsen 1977) : viser G V = 0, la tangente à la pose du début du
    pas, laissait le pas sortir de la liaison d'ordre h² V²/R ; la projection des positions reprenait cet écart sans toucher la
    vitesse, et la part de vitesse hors de la liaison était retirée au pas suivant : une perte d'énergie relative (ω h)² par pas
    (un quadrilatère articulé perdait 30 % de son énergie en 1.5 s). La cible g = G V̂ − (C(x̃) − C(x))/h donne la corde du pas.
  - Ressorts explicites, comme les forces des contacts, avec une borne du pas ; amortisseurs implicites.
  - Les deux corps d'une liaison ne se touchent pas (une articulation recouvre ses deux pièces).
- **Sur le GPU, les corps fixes** : la place du fluide de chaque maille y est un tableau statique, codé pour garder la précision
  f32 dans les mailles presque couvertes, et la température d'un corps tient en deux f32.
- **Sur le GPU, les corps à mouvement imposé** : découpage hybride. Le CPU garde la géométrie, la mécanique et le fluide porté
  des corps, le GPU le fluide. À chaque pas, le GPU s'arrête après le transport ; le CPU relit l'état d'une bande de mailles
  autour des corps, déplace les corps (`move_bodies`) et renvoie la place du fluide, la vitesse des corps aux faces et les mailles
  qu'ils ont touchées ; puis le GPU finit le pas. La géométrie exacte (découpage des polygones, aires balayées) n'existe ainsi
  qu'une fois : ce qu'elle change au fluide passe au GPU par deux grandeurs par face, la vitesse du corps et l'ouverture. Les
  corps libres restent sur le CPU (SOLID.md § 8).
- **Pourquoi.** C'est ce qui change le moins le solveur, sans maillage mobile ni intégrale de surface à part, et c'est stable
  quelle que soit la densité du corps.
- **Solides lisses** (`mp_ib.rs`) : une méthode à part, une frontière immergée par forçage direct, pour des parois fixes qui
  coupent les mailles.

### 11.8 Calcul parallèle sur le CPU

- `mp_par.rs` découpe le travail en tranches de lignes (`for_rows`, `for_ranges`). Chaque maille n'est écrite que par sa ligne, et
  les sommes se font dans un ordre fixé.
- **Pourquoi.** Le résultat est identique au bit près quel que soit le nombre de fils. Les empreintes de non-régression
  (`cpu_physics_fingerprints`) et le filet de sécurité (refaire un pas, au bit près) en dépendent.

### 11.9 GPU résident

`gpu_multiphase.rs`, `mp_gpu/*.wgsl`.
- **L'état reste sur le GPU** d'un pas à l'autre, dans un seul tampon de stockage découpé en zones (décalages `O_*`). Les tables
  des matériaux et des réactions sont dans un tampon en lecture seule.
- **Les noyaux WGSL sont les miroirs des fonctions du CPU** : mêmes formules, en f32. Pour garder la précision, l'énergie est
  relative à 298.15 K et la pression à une référence p_ref.
  - Le gradient d'une face porte un bruit de vitesse dt · ulp(p − p_ref)/(ρ dx) : grand dans un gaz loin de p_ref.
  - p_ref est donc recentrée à la fin de chaque pas accepté sur le centre pondéré qui minimise max |p − p_ref|/ρ, quand le gain
    dépasse un tiers. Le déplacement est borné à ±p_ref/2 pour que la soustraction reste exacte (lemme de Sterbenz), et les
    pressions des bords ouverts, absolues, passent en deux f32 (hi + lo) (AUDIT.md N5).
  - L'opérateur de pression est appliqué sous forme différence, s x_c + Σ a (x_c − x_nb), s la part propre de la diagonale
    (κ/dt, couplages de Dirichlet) : sous la forme d x_c − Σ a x_nb, l'arrondi f32 de d = s + Σ a perdait s, et l'opérateur
    d'une région fermée toute liquide devenait indéfini au-delà de c dt/dx ≈ 1 000. Le V-cycle f32 n'étant pas exactement
    symétrique, le gradient conjugué est flexible, FCG(1) (Notay 2000 ; AUDIT.md N4).
- **Tout se décide sur le GPU** : le pas, les itérations de Newton et du gradient conjugué, les sous-pas de conduction, le filet de
  sécurité. Ces décisions passent par des réductions dans un ordre fixé (`wg_reduce`).
  - Environ 256 octets sont relus par pas.
  - L'image est rendue sur place.
  - L'état complet n'est relu que sur demande : statistiques, outils, sauvegarde.
- **Ce que le GPU ne fait pas** (corps rigides libres, solides lisses, plus de phases qu'il n'en gère) : la scène se calcule
  sur le CPU, et la fenêtre dit pourquoi (`gpu_unsupported_reason`).
- **Pourquoi.** Une seule physique, deux exécutions. Les essais d'accord CPU / GPU (`mp_gpu_tests.rs`) valident l'une par l'autre,
  et le GPU va jusqu'à vingt fois plus vite sur les grandes grilles (MESURES.md § 7).

### 11.10 Protocoles d'expérience et état complet

- **Un protocole est une chaîne de traitement** (EXPERIENCES.md) :
  - un texte en français, lu par `mp_script.rs` ;
  - une liste d'actions typées (`Action`, `mp_experiment.rs`) ;
  - un `Runner` qui les applique au temps simulé et écrit les mesures.
  - La fenêtre d'expérience et la ligne de commande passent par le même chemin.
  - Les montages réutilisables sont des composants inclus avec leurs valeurs (`inclure`).
- **L'état complet** (`mp_state.rs`, version 27) enregistre tout ce qu'il faut pour reprendre un calcul au bit près : champs,
  corps, mécanismes, cellules spéciales, compteurs des bilans. Il est vérifié au chargement.
- **Pourquoi.** Une expérience se rejoue à l'identique, et les essais rejouent les exemples de `experiences/`.
