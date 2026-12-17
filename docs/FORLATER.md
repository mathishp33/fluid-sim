# Pour plus tard

- Ajouter l'acoustique
- Permettre Ma > 1

## Plan : acoustique et Ma > 1 (2026-12-16)

Plan tiré de mesures du solveur actuel : essais `mp_acoustic_tests.rs` (onde stationnaire, tube à choc de Sod avec sa solution
exacte), `cargo test --release -- --ignored --nocapture acoustic_standing_wave_probe sod_shock_tube_probe`. La feuille de route
générique plus bas reste pour mémoire ; le § 6 dit ce qui s'en applique ici.

### 1. Où en est le solveur (mesuré)

**Ce qui est déjà là.**
- La pression vient de la fermeture Σ m/ρ(p, T) = 1, résolue implicitement (PHYSICS.md § 11.2). Sa compressibilité κ_eff est la
  réponse adiabatique du modèle d'énergie : pour un gaz parfait, κ_eff = (V/p)(1 − R/c_p) = 1/(γ p) exactement. La vitesse du son
  c² = 1/(ρ κ_eff) est donc juste ; dans un mélange, c'est celle du mélange de la maille (Wood, ou plus basse quand ses phases
  partagent leur température).
- Masse, énergie interne et quantité de mouvement sont transportées par les mêmes flux. L'énergie cinétique que le schéma perd est
  rendue à l'énergie interne (`mp_kinetic.rs`), et le travail −p ∇·u est le dual exact du gradient de pression sur la grille MAC.
- Lois d'état des gaz parfaits, des mélanges réactifs et des liquides (Tait), chimie, changements d'état, couche éponge, sondes.

**Une onde sonore** (tube d'air fermé de 1 m, 100 mailles, mode 1 de 171.6 Hz, 100 Pa ; C = c dt/dx) :

| C    | pas par période | amplitude gardée par période, mesurée | Euler implicite | fréquence mesurée (Hz) |
|------|-----------------|---------------------------------------|-----------------|------------------------|
| 0.1  | 2000            | 0.9902                                | 0.9902          | 171.567                |
| 1    | 200             | 0.9060                                | 0.9061          | 171.510                |
| 3    | 67              | 0.7450                                | 0.7447          | 171.060                |
| 10   | 20              | 0.3900                                | 0.3902          | 166.224                |

- Le schéma est exactement un Euler implicite pour le son. La fermeture anticipe le transport du pas suivant,
  κ pⁿ⁺¹ = σⁿ⁺¹ − dt D uⁿ⁺¹ (σ : excès relatif de masse, D : divergence, G : gradient). Avec les masses décalées d'un pas,
  τⁿ = σⁿ⁺¹, on a
  τⁿ⁺¹ = τⁿ − dt D uⁿ⁺¹ et uⁿ⁺¹ = uⁿ − dt c² G τⁿ⁺¹.
  - Facteur d'amplification par pas : λ = 1/(1 ± i a), a = ω dt.
  - Par période : (1 + a²)^(−π/a) ≈ e^(−π a), mesuré à 4 chiffres.
- L'énergie totale est gardée à 1e-15 : le son perdu devient de la chaleur.
- Garder 90 % d'une onde après 10 périodes demanderait a ≤ 0.0034, soit près de 1900 pas par période. Il faut un schéma en temps
  qui ne dissipe pas (A1).

**Un choc, avant S1** (tube de Sod : 1 bar et 1.2 kg/m³ contre 0.1 bar et 0.15 kg/m³, 0.55 ms, (|u| + c) dt/dx = 0.5) :

| mailles | plateau p (exact 30316 Pa) | choc (exact 0.7782 m) | quantité de mouvement / impulsion des parois | énergie totale |
|---------|----------------------------|-----------------------|----------------------------------------------|----------------|
| 400     | −0.69 %                    | 0.7823                | +0.92 %                                      | +4.7e-4        |
| 800     | −0.72 %                    | 0.7813                | +0.79 %                                      | +4.1e-4        |
| 1600    | −0.73 %                    | 0.7813                | +0.71 %                                      | +3.6e-4        |

- Les écarts ne diminuent pas quand on raffine : le schéma converge vers une mauvaise solution faible (choc 1.1 % trop rapide).
- **Cause trouvée.**
  - La quantité de mouvement est transportée avec la masse de la face, Σ m. La projection, elle, divise le gradient de pression par
    `rho_mix` = Σ m / V, où V est le volume des masses à la pression du début de la projection.
  - Hors des chocs, V − 1 reste petit (second ordre en dt ∇·u à pas constant). À un choc, dt ∇·u ne dépend pas de dx : la force
    de pression y agit comme V ∇p, et ni la quantité de mouvement ni l'énergie ne sont conservées localement.
- **Corrigé (S1, 2026-12-16)** : `rho_mix` = Σ m, rapportée à la place que laissent les corps, sur le CPU et le GPU.
  - À 400 mailles : plateau à 2e-5, choc à 0.1 mm de la solution exacte, ρ derrière le choc à 1e-4 (Rankine–Hugoniot) ; à 800
    mailles, choc à 0.7782 m.
  - Quantité de mouvement à 7e-16, masse à 1e-14, énergie totale à 3e-16
    (`a_shock_tube_conserves_momentum_and_energy_and_matches_the_exact_solution`).
  - Le schéma devient un schéma décalé à correction de pression conservatif, de la famille de Herbin, Kheriji & Latché (2014) et
    Herbin, Latché & Nguyen (2018) : quand ses solutions convergent, c'est vers une solution faible des équations d'Euler
    (théorème de type Lax–Wendroff).
- Pas libre du solveur, borné par l'advection seule : le premier pas est refait trois fois (nombre de Courant), puis (|u| + c) dt/dx
  monte à 1.2. Plateau à +0.02 % (−0.86 % avant S1), choc à 0.7779 m. À (|u| + c) dt/dx = 2, avant S1 : plateau à −0.96 %, et le
  travail de pression est déjà écrêté.

**Limites qu'un choc fort ou un écoulement rapide rencontreront** (pas encore essayées) :
- Vitesses : `speed_limit` = 1000 m/s (`state_is_sane`), un écoulement d'air à Mach 3 est refusé.
- Températures : T ∈ [50 ; 5000] K. Au-delà de Mach 9, un choc dans l'air à 293 K dépasse 5000 K ; une forte détente (sortie
  de tuyère) descend sous 50 K.
- Travail de pression écrêté par pas (AUDIT.md D5) :
  - dt ∇·u ∈ ±0.5, ΔT ∈ [−50 % ; +100 %] ;
  - elles agissent déjà sur Sod à (|u| + c) dt/dx = 2, et un choc fort les atteindra aussi à petit pas : la température y est
    multipliée par 2.1 à Mach 2.5 et par 5.8 à Mach 5, plus de +100 % par pas pour une maille traversée en moins de trois pas ;
  - là où elles agissent, l'énergie n'est plus conservée (comptée dans `pw_clip_energy`).
- Planchers : `P_FLOOR` = 10 Pa, `T_PW_MIN` = 60 K.
- Pas de temps : CFL 0.4 sur |u| seulement.
  - Dans une zone supersonique, c dt/dx ≤ 0.4/Ma : le pas y résout déjà le son.
  - Dans la zone subsonique derrière un choc, rien ne borne c dt/dx : c'est stable (implicite), mais le choc s'étale sur c dt/dx
    mailles.
- Bords : le bord ouvert impose la pression. Il convient à une sortie subsonique (un jet qui débouche loin dans l'air), pas à une
  sortie supersonique sur le bord : la pression implicite y remonterait vers l'amont.

### 2. Architecture : quatre voies comparées

| Voie | Pour | Contre |
|------|------|--------|
| A. Étendre le schéma actuel (recommandée) | conservatif et Rankine–Hugoniot exact une fois la masse de face unique (mesuré) ; un seul schéma de Ma ≈ 0 à Ma > 1, liquides raides compris ; chimie, grains, corps, GPU gardés | premier ordre en temps (A1 pour le son), choc étalé sur 2 à 3 mailles |
| B. Second solveur « à densité » (Godunov : HLLC, MUSCL-Hancock, explicite, CFL sur \|u\| + c) | chocs nets, méthode classique | toute la physique et le GPU à doubler ; faux à bas Mach sans préconditionnement (AUSM+-up) ; liquides hors de portée (pas ÷ 100 à 1000) ; interfaces : modèle à 5 équations (Allaire, Clerc & Kokh 2002) |
| C. Acoustique linéarisée à part (LEE) ou analogie de Lighthill / Ffowcs Williams–Hawkings | son lointain à bas coût, sans petit pas dans l'écoulement | ne voit pas les ondes de l'écoulement lui-même (thermoacoustique, couplages) : un complément |
| D. Bascule entre A et B selon le Mach local | chaque zone son schéma | raccord délicat, deux solveurs à tenir |

Recommandé : A ; C plus tard, en complément ; B seulement comme référence de validation (la solution exacte du problème de
Riemann est déjà dans les essais).

### 3. Étapes : Ma > 1

- **S1 — Une seule masse de face. Fait le 2026-12-16** (§ 1 ; BUGFIXES.md § 2).
  - La projection (matrice, vitesses de face, forces divisées par ρ_f) et l'énergie cinétique prennent la masse Σ m (divisée par la
    place que laissent les corps), celle du transport de la quantité de mouvement ; CPU (`refresh_props`) et GPU (`k_refresh`).
  - Suite complète : rien n'a bougé hors des chocs, cavités, pistons et vapeur qui naît compris. Deux essais GPU à la limite du
    f32 ont été revus (somme des pas d'une série, conduction entre deux couches à 1e-4 K d'écart).
  - Validation : Sod en essai, plateau et ρ derrière le choc à 1e-4, choc à une maille, quantité de mouvement, masse et énergie à
    1e-12.
- **S2 — Borne acoustique du pas. Faite le 2026-12-17**, en option (`réglage cfl_acoustique = C`, 0 par défaut), CPU et GPU :
  (u_max + c_max) dt/dx ≤ C, c² = place/(ρ κ_eff), κ_eff de la dernière projection (avant elle : celui de la fermeture à l'état
  présent, chaque groupe adiabatique, envoyé au GPU avec l'état).
  - Tubes à choc à C = 0.5, 400 mailles par mètre (`mp_acoustic_tests.rs`) :

    | tube | plateau p | plateau u | ρ derrière le choc | ρ du gaz détendu | choc | contact | pas refaits |
    |------|-----------|-----------|--------------------|------------------|------|---------|-------------|
    | Sod | +0.002 % | −0.02 % | −0.01 % | −0.53 % | 0.2 maille | 0.4 maille | 0 |
    | Lax | −0.01 % | −0.002 % | −0.002 % | −0.04 % | 0.2 maille | 0.4 maille | 0 |
    | Mach 3 (60 bar à 1172 K contre 1 bar) | +0.04 % | +0.01 % | +0.01 % | −0.95 % | 0.5 maille | — | 1 (départ) |

    Masse et énergie à l'arrondi (1e-13), quantité de mouvement égale à l'impulsion des parois (3e-9 pour Lax). GPU : Sod de
    200 mailles en 142 pas (CPU 141), plateau à −0.02 %.
  - **Une limite trouvée** (pour S3) : le travail de pression du pas, −p^(n+1) ΔV, chauffe un gaz comprimé linéairement en p, et
    borne la compression d'une maille en un pas à γ/(γ − 1) ≈ 3.5 (le volume d'un gaz parfait tend vers (R/c_p) V₀ quand p
    croît). À la membrane du tube de Mach 3 (60 bar contre 1), le gaz moteur qui entre dans la première maille d'air y occupe,
    à sa pression, 7 fois sa place : aucune pression ne ferme le volume, Newton s'emballe (90 bar, 1660 m/s), le pas est refusé
    (vitesse aberrante) et refait au quart. Le résultat final reste juste.
- **S3 — Chocs forts. Fait le 2026-12-17**, CPU et GPU.
  - Bornes réglables : `limite_vitesse` (1000 m/s par défaut), `température_min` et `température_max` (50 et 5000 K).
  - Borne acoustique active, un écrêtage du travail de pression (dt ∇·u au-delà de ±50 %, T de −50 % / +100 % en un pas) hors
    d'une maille presque vide (capacité sous 1e-3 de celle de l'ambiant) rend le pas invalide : il est refait au quart au lieu
    de perdre de l'énergie. C'est la compression d'une maille en un pas, bornée à γ/(γ − 1) (S2), qui ne se résout pas ; les
    mailles presque vides (traces, cavités) gardent leurs bornes. Sans borne acoustique, rien ne change.
  - Newton reste à 4 itérations : à pas acoustique, il converge (aucun plafond atteint dans les essais).
  - Essais (400 mailles par mètre, C = 0.5) :
    - choc réfléchi de Mach 10 : air à 2830 m/s (Mach 8.3) qui entre par une entrée supersonique et frappe une paroi ; derrière le
      choc, 116 bar et 5958 K (exact 5960) : plateau de pression −0.34 %, masse volumique −0.26 %, choc à 0.2 maille, masse entrée
      comptée à 1e-14, aucun pas refait ;
    - problème « 1-2-3 » (Toro, essai 2, à 0.25 kg/m³ et 0.4 bar : deux détentes à ±1265 m/s, p* = 190 Pa au milieu) : écarts L1
      de 1.4 % (p) et 0.8 % (u), milieu à 167 Pa (schéma du premier ordre), masse sortie comptée à 1e-15.
  - GPU : mêmes essais à 200 mailles, plateaux et quasi-vide comme sur le CPU (Mach 10 : 1.1620e7 Pa contre 1.1630e7, 5985 K).
- **S4 — Bords supersoniques. Fait le 2026-12-17**, CPU et GPU :
  - entrée : `bord … entrée (vx, vy) à T à p` — la pression fixe la masse volumique ρ(p, T) du fluide entrant, tout l'état est
    imposé ;
  - sortie : `bord … sortie libre` — chaque face du bord prend la vitesse sortante de sa voisine intérieure au début du pas, rien
    d'imposé (δp à gradient nul, masse et énergie sortent par le transport) ;
  - le bord ouvert (subsonique) reste tel quel ; le choix entre les deux est laissé au protocole (un choix maille par maille d'après
    le Mach normal demanderait des conditions mêlées Dirichlet / Neumann sur un même côté, jusque dans le multigrille) ;
  - essais : canal à Mach 2 parti de 0.9 bar qui prend et garde l'état de l'entrée (1e-7), sorties libres du « 1-2-3 » (l'écart
    décroît jusqu'au bord, rien n'est réfléchi ; la détente de droite s'étale en aval par le balayage PLIC dans l'ordre des
    indices, −3e-3 à 12 mailles du bord contre −6e-5 à gauche).
- **S5 — Validations 2D. Faites le 2026-12-17**, sur des protocoles d'exemple bâtis sur le composant
  `composants/soufflerie_supersonique.exp` (entrée supersonique, sortie libre, Euler, borne acoustique) :
  - choc oblique sur un dièdre (`diedre.exp`, Mach 3, rampe de 15° en corps fixe aux bords lissés) : β = 34.44° et p₂ +3.5 % à
    6.25 mm, 33.24° et +1.5 % à 3.125 mm, pour 32.24° et 2.82 p₁ (θ–β–M, Rankine–Hugoniot) : l'écart diminue de moitié avec la
    maille (premier ordre) ;
  - marche à Mach 3 (`marche_mach3.exp`, Woodward & Colella 1984, 40 mailles sur la hauteur) : au point d'arrêt devant la
    marche, 11.74 p₁ pour la pression d'arrêt de Rayleigh, 12.06 p₁ (−2.6 %) ;
  - tuyère de Laval plane (`tuyere_laval.exp`, réservoir à 10 bar, col de 2 cm, sortie de 4 cm, parois en corps fixes) : débit
    −6.3 % et Mach de sortie 1.96 à 2 mm, −5.1 % et 2.07 à 1 mm, pour 47.2 kg/s/m et 2.20 en écoulement unidimensionnel ;
    extrapolés (Richardson) : −3.8 % — le coefficient de décharge d'un col plan à angle vif, ~0.96 — et Mach 2.18 ;
  - jet plan sous-détendu (`jet_sous_detendu.exp`, réservoir à 5 bar, fente de 1 cm) : exemple seulement ; les cellules de choc
    se voient à la sortie de la fente. La relation du disque de Mach, x/D ≈ 0.67 √(p0/pa) (Crist, Sherman & Glass 1966), est
    celle d'un jet rond : à reprendre avec l'axisymétrique (S7).
- **S5 b — Pression reconstruite aux faces. Faite le 2026-12-17**, CPU et GPU (`réglage pression_aux_faces`, oui par défaut) :
  - Le flux de masse d'une face vaut m_f = f_k (m/α)_d q, q = ρ(p_f, T_f)/ρ(p_d, T̄_d) : la masse volumique de l'état reconstruit
    à la face. T_f l'était déjà (MUSCL, van Leer) ; p_f restait celle de la donneuse, au premier ordre. Désormais
    p_f = p_d + ½ (1 − ξ) φ_vL(p_d − p_u, p_r − p_d), même limiteur et même facteur de Courant que T_f, dans la branche « lisse »
    du balayage (donneuse, amont et receveuse d'un seul groupe à 99 %). Hors d'elle, p_f = p_d.
  - Le flux d'énergie m_f e_k(T_f) suit la même masse : la cohérence masse–énergie (AUDIT.md A1) reste exacte. L'état de face
    (p_f, T_f) est borné par ses voisins (TVD), ρ(p_f, T_f) > 0.
  - Comparé : (a) donneuse, premier ordre ; (b) ρ reconstruite directement (MUSCL sur ρ) ; (c) p et T reconstruites, retenue.
    (b) casse l'équilibre de pression d'un contact (ρ et T sautent ensemble, p non : reconstruire ρ seule y crée une pression de
    face fausse, Abgrall 1996). (c) garde p uniforme à un contact (φ_vL = 0 sur p) et ne change que ce qui varie : la masse
    volumique de face dans une onde de pression.
  - Mesuré (400 mailles par mètre, borne acoustique 0.5) : « 1-2-3 », écarts L1 p 0.52 % et u 0.36 % (1.44 et 0.84 avant) ;
    bords libres −1e-13 et −5e-5 (−6e-5 et −3e-3) ; Mach 10 réfléchi, plateau à −0.00 % et ρ à −0.07 % (−0.34 et −0.26) ; Lax,
    écarts L1 ρ, u, p 0.53, 0.73, 0.47 % (0.58, 0.88, 0.58) ; Mach 3, 0.34, 0.53, 0.30 % (0.45, 0.82, 0.40), gaz moteur détendu
    −0.53 % (−0.95), contact 1.4 cm plus près ; Sod, plateau à 4e-5 (2e-5). Le milieu du « 1-2-3 », un quasi-vide, passe de
    167 Pa à 228 Pa pour 190.5 : l'écart s'y inverse (−12 % → +20 %), sur 2 à 3 mailles où p ≈ 0.005 p₀.
  - En 2D, rien ne change : dièdre β 34.55°, p₂ +3.66 % à 6.25 mm (34.44°, +3.5 %), 33.28° et +1.54 % à 3.125 mm ; tuyère
    −7.4 % et Mach 1.97 à 2 mm, −6.0 % et 2.08 à 1 mm (−6.3 et −5.1 % avant : la donneuse surestimait ρ u dans la détente du col).
    L'erreur y est la couche de paroi du premier ordre le long d'une paroi inclinée sur la grille : une rampe en escalier de mailles
    solides donne le même β (34.32°) que la rampe en corps aux bords lissés. Une rampe en polygone lisse (frontière immergée) la
    réduit à 34.30° et +2.3 %, mais sa paroi adhère : dans une tuyère, le col rétrécit (−16 %). Une paroi lisse GLISSANTE (seule la
    vitesse normale imposée) a été essayée : elle diverge (mailles coupées en pointillés vivantes / mortes le long de la paroi,
    dont la projection dissipe la vitesse tangentielle en chaleur, 5000 K). Il faudrait des ouvertures de faces dans la projection
    et le transport (mailles coupées de Cartésien, comme les corps) : S7.
- **S6 — Miroir GPU** de chaque étape, avec les essais d'accord CPU / GPU comme aujourd'hui (le f32 suffit aux chocs).
- **S7 — Plus tard** :
  - 2D axisymétrique : tuyères et fusées, vrai gain de réalisme ; termes de métrique dans tous les opérateurs, gros chantier ;
  - loi d'état NASG pour les chocs dans les liquides (AUDIT.md C5 c) ;
  - gaz réel et dissociation au-delà de 3000 K (l'option des radicaux existe) ;
  - parois inclinées du second ordre : solides lisses glissants à ouvertures de faces (mailles coupées, S5 b).

### 4. Étapes : acoustique

- **A1 — Schéma θ du couple transport–pression. Fait le 2026-12-17** (CPU ; `réglage theta`, 1 par défaut). Mesuré : onde
  stationnaire à θ = ½, 1.00000 par période sur 40 périodes à c dt/dx = 1 et 10 ; fréquence 2 atan(a/2)/dt au chiffre près ;
  énergie à 1e-15. Ajout au plan : le travail de pression −p ∇·uⁿ⁺¹ n'est plus celui de la compression que la fermeture réalise,
  ∇·ŵ, ŵ = (1 − θ) wⁿ + θ² uⁿ⁺¹ + θ (1 − θ) uⁿ ; l'écart, au premier ordre de l'onde (p₀ ∇·Δ), amortissait le son (0.28 % par
  période à θ = ½) — corrigé par la divergence du flux p̄_f Δ_f, conservative (aux faces du bord : la pression de la maille ;
  sans elle un résonateur ouvert divergeait à 0.55). Limites : θ = ½ est neutre, et en 2D le bruit à l'échelle de la maille d'un
  résonateur y grandit — θ = 0.51, Crank–Nicolson décalé, conseillé (BUGFIXES.md) ; énergie des tubes à choc exacte depuis la chaleur des faces
  fixes (BUGFIXES.md § 2) ; corps en mouvement et
  prédicteur-correcteur : θ = 1 ; GPU : la scène passe au CPU. Pas variable : poids constants (non refait).
  Plan d'origine :
  - **Le schéma.**
    - Le transport prend θ uⁿ + (1 − θ) uⁿ⁻¹ (masses, énergie, quantité de mouvement).
    - La fermeture anticipe la part θ du transport suivant : κ pⁿ⁺¹ = σⁿ⁺¹ − θ dt D (θ uⁿ⁺¹ + (1 − θ) uⁿ).
    - Matrice : (κ/dt) δp − θ² ∇·(dt/ρ ∇δp). Second membre : (V − 1)/dt − θ² ∇·Ũ − θ (1 − θ) ∇·uⁿ, correction de fermeture
      inchangée.
  - **Facteur d'amplification** (calculé, système à trois états σ, uⁿ, uⁿ⁻¹) :

    | θ    | a = 0.5 | a = 1  | a = 5  | a → ∞             | stabilité                      |
    |------|---------|--------|--------|-------------------|--------------------------------|
    | 1    | 0.8944  | 0.7071 | 0.1961 | 0                 | inconditionnelle (actuel)      |
    | 0.55 | 0.9883  | 0.9608 | 0.8414 | (1 − θ)/θ = 0.818 | inconditionnelle               |
    | ½    | 1       | 1      | 1      | 1                 | inconditionnelle, sans perte   |

    Le mode qu'ajoute uⁿ⁻¹ a λ = 0. θ = ½ est Crank–Nicolson. Il n'amortit plus les modes raides (liquide à grand c dt/dx), d'où
    θ = 1 par défaut et ½ à 0.55 avec A2.
  - **Coût** : une vitesse de face de plus (uⁿ⁻¹), même structure de matrice ; un tampon de plus sur le GPU.
  - **À refaire** : le bilan d'énergie (travail de pression et chaleur cinétique avec la vitesse du transport), les poids à pas
    variable ; le prédicteur-correcteur devient inutile.
  - **Autres voies comparées.**
    - BDF2 : L-stable, ordre 2, amortissement en a⁴ ; deux états passés.
    - Sous-pas explicites saute-mouton de l'acoustique : sans perte, C ≤ 1/√2, pas de système linéaire, mais des centaines de
      sous-pas dans un liquide.
    - Garder θ = 1 et réduire le pas : près de 1900 pas par période (§ 1).
- **A2 — Borne acoustique du pas** (S2). Avec θ = ½, l'erreur de fréquence vaut −a²/12 (arg λ = 2 atan(a/2)) : a ≤ 0.35, soit au
  moins 18 pas par période, pour 1 %. En espace, la grille MAC donne ω_h = (2c/dx) sin(k dx/2) : −1.6 % à 10 mailles par
  longueur d'onde, −0.4 % à 20.
- **A3 — Bord ouvert non réfléchissant. Fait le 2026-12-17** (CPU ; `bord … absorbant`) : impulsion plane, 1.5 % revient
  (−0.98 par le bord ouvert, +0.99 par le mur).
  - Impédance p′ = ρ c u_n (Engquist & Majda 1977, premier ordre), implicite dans la projection comme le bord ouvert actuel
    (condition de Robin sur δp). Le bord à pression imposée d'aujourd'hui réfléchit une onde avec R = −1.
  - En incidence oblique φ, il reste (1 − cos φ)/(1 + cos φ) de réflexion : la couche éponge existe pour cela.
  - Mesure : impulsion envoyée sur le bord.
- **A4 — Mesures. Faites le 2026-12-17** : `son "colonne"` (`mp_sound.rs`) — spectre (FFT sous fenêtre de Hann, amplitude et dB
  SPL), niveau global, pic, WAV à 44.1 kHz ; les sondes sont les colonnes des mesures, à la période des mesures ; `micro (x, y)`,
  la pression relevée à chaque pas (CPU).
  - Sondes relevées à chaque pas (existent).
  - Spectre d'une sonde (FFT) dans les sorties du protocole : fréquences de résonance.
  - Niveau sonore en dB.
  - Export WAV d'une sonde, rééchantillonné à 44.1 kHz : écouter la simulation.
- **A5 — Validations. En partie le 2026-12-17** : onde stationnaire (essai), résonateur de Helmholtz plan (exemple et essai :
  315.8 Hz, δ = 1.00 W), son dans l'eau (célérité de Tait au chiffre près). Restent : eau bulleuse, surface eau–air, tube de
  Rijke (muet avec une grille résolue en mailles : il faut une grille chaude sous-maille, BUGFIXES.md).
  - Onde stationnaire : la sonde actuelle devient un essai, ≥ 0.999 gardé par période avec θ = ½.
  - Résonateur de Helmholtz.
  - Vitesse du son dans l'eau (1480 m/s) et dans l'eau bulleuse (quelques dizaines de m/s).
  - Réflexion à une surface eau–air (R ≈ +1 vu de l'eau).
  - Tube de Rijke : chauffe à L/4 dans un tube vertical, le son naît de la thermoacoustique ; la vitrine (les chauffes existent).
- **A6 — Plus tard** : son lointain par Ffowcs Williams–Hawkings ou Kirchhoff depuis une surface de contrôle (voie C), micros hors
  du domaine.

### 5. Ordre proposé

1. S1 (une masse de face), avec Sod en essai : fait le 2026-12-16.
2. S2 / A2 (borne acoustique), puis les tubes de Lax et de Mach 3 en essais : fait le 2026-12-17.
3. A1, A3, A4 (schéma θ, bord à impédance, spectre et WAV), et A5 en partie : faits le 2026-12-17.
4. S3, S4 (chocs forts, bords supersoniques), puis S5 (dièdre, marche, tuyère, jet), S5 b (pression aux faces) : faits le
   2026-12-17.
5. Le miroir GPU à chaque étape.
6. Plus tard : axisymétrie, NASG, Ffowcs Williams–Hawkings.

### 6. La feuille de route générique (ci-dessous), appliquée à ce solveur

- **Déjà là** :
  - § 1.3, lois d'état : gaz parfaits, mélanges, Tait, tables de matériaux ;
  - § 6, multiphasique : VOF/PLIC, tension de surface, changements d'état, grains ;
  - § 7, combustion : espèces, cinétique, sous-pas raides, radicaux ;
  - § 8.4, parois chaudes : conduction dans les solides, rayonnement ;
  - § 10, la validation : MESURES.md.
- § 1.1–1.2 (énergie totale, conservation) : faits avec S1 (transport et projection conservatifs).
- § 3 (Godunov, solveurs de Riemann, WENO) : voie B, écartée (§ 2) ; MUSCL existe.
- § 5 (CFL acoustique, schémas en temps) : S2, A1.
- § 9.3 (bords compressibles) : S4, A3.
- § 9.1 : l'axisymétrique est en S7 ; la 3D est hors de portée (tout le code est en 2D).
- § 6.2 (une vitesse par phase, gouttes en Euler–Lagrange) : sans lien avec le Mach (voir le TODO, lit fluidisé).
- § 12, turbulence (RANS, LES) : hors de ce plan.

## Exemple de RoadMap par ChatGPT: 

# Roadmap --- Évolution de la simulation multiphasique vers la CFD compressible et les moteurs-fusées

Cette roadmap recense les étapes de développement et les différentes
options numériques et physiques envisageables. **Aucune architecture
n'est imposée** : les choix restent ouverts.

## 0. Définir les objectifs de simulation

Avant le développement, déterminer les phénomènes que le moteur devra
reproduire.

-   **Régimes d'écoulement :**
    -   Incompressible et faiblement compressible.
    -   Subsonique : (Ma\<1).
    -   Transsonique : (Ma`\approx1`{=tex}).
    -   Supersonique : (Ma\>1).
    -   Hypersonique : (Ma`\gg1`{=tex}).
-   **Phénomènes physiques :**
    -   Propagation des ondes acoustiques.
    -   Ondes de compression et de détente.
    -   Chocs et discontinuités.
    -   Combustion et réactions chimiques.
    -   Transfert thermique et rayonnement.
    -   Changements de phase.
    -   Instabilités de combustion et acoustiques.
-   **Types de moteurs :**
    -   Moteur à ergols liquides.
    -   Moteur à propergol solide.
    -   Moteur hybride.
-   **Dimensionnalité :**
    -   2D cartésien.
    -   2D axisymétrique.
    -   3D.

------------------------------------------------------------------------

## 1. Ajouter un modèle physique compressible

### 1.1. Équations de conservation

Introduire les équations compressibles de conservation de la masse, de
la quantité de mouvement et de l'énergie.

**Équations d'Euler :** - Conservation de la masse. - Conservation de la
quantité de mouvement. - Conservation de l'énergie totale.

**Équations de Navier-Stokes compressibles :** - Équations d'Euler. -
Viscosité. - Contraintes visqueuses. - Dissipation visqueuse. -
Conduction thermique.

### 1.2. Variables d'état

Plusieurs représentations sont possibles.

Grandeur                     Variable
  ---------------------------- -------------------------------
Masse volumique              (`\rho`{=tex})
Quantité de mouvement        (`\rho`{=tex}`\vec{u}`{=tex})
Énergie totale volumique     (`\rho `{=tex}E)
Énergie interne spécifique   \(e\)
Pression                     \(p\)
Température                  \(T\)

L'énergie totale spécifique doit prendre en compte l'énergie interne et
l'énergie cinétique :

\[ E=e+`\frac{1}{2}`{=tex}\|`\vec{u}`{=tex}\|\^2 \]

Il faudra notamment étudier le passage entre variables conservatives et
variables primitives.

### 1.3. Équations d'état

Prévoir plusieurs modèles possibles :

-   Gaz parfait.
-   Gaz thermiquement parfait avec (c_p(T)) et (c_v(T)) variables.
-   Gaz réel.
-   Mélanges de gaz avec plusieurs espèces chimiques.
-   Équations d'état tabulées.
-   Modèles thermodynamiques adaptés aux phases liquides et solides.

La vitesse du son doit être calculée à partir de l'équation d'état :

\[ c=`\sqrt{\left(\frac{\partial p}{\partial\rho}\right)_s}`{=tex} \]

Pour un gaz parfait calorifiquement parfait :

\[ c=`\sqrt{\gamma R_sT}`{=tex} \]

------------------------------------------------------------------------

## 2. Déterminer le fonctionnement du solveur

Plusieurs possibilités sont envisageables pour intégrer la
compressibilité à la simulation existante.

  -----------------------------------------------------------------------
Possibilité                         Principe
  ----------------------------------- -----------------------------------
Solveurs séparés                    Conserver le solveur multiphasique
actuel et ajouter un solveur
compressible.

Solveur unifié                      Utiliser un même solveur pour les
régimes d'écoulement
incompressibles, faiblement
compressibles et compressibles.

Approche hybride                    Combiner plusieurs formulations
selon le régime d'écoulement.

Architecture modulaire              Mutualiser les modèles physiques
tout en conservant plusieurs
méthodes numériques.
  -----------------------------------------------------------------------

Le solveur actuel utilise une grille MAC, une projection de pression
implicite et une compressibilité effective. Il permet de traiter
certains effets de compressibilité sans imposer de CFL acoustique, mais
cela ne revient pas à résoudre explicitement la propagation des ondes
acoustiques et les chocs.

------------------------------------------------------------------------

## 3. Mettre en place une méthode numérique adaptée aux chocs

### 3.1. Discrétisation spatiale

Options envisageables :

-   Méthode des volumes finis.
-   Méthodes de différences finies.
-   Méthodes de Galerkin discontinu (DG).
-   Maillage uniforme ou adaptatif.

Une approche volumes finis de type Godunov constitue une famille de
méthodes particulièrement adaptée à la conservation des grandeurs et au
traitement des discontinuités.

### 3.2. Flux numériques et solveurs de Riemann

Étudier les différentes méthodes de calcul des flux aux interfaces des
cellules.

  -----------------------------------------------------------------------
Méthode                             Caractéristique
  ----------------------------------- -----------------------------------
HLLE                                Robuste, adaptée aux discontinuités
fortes.

HLLC                                Permet de mieux représenter les
discontinuités de contact.

Roe                                 Résolution approchée plus précise
de certaines structures d'ondes ;
nécessite notamment un traitement
entropique.
  -----------------------------------------------------------------------

Il est également possible d'étudier un solveur de Riemann exact pour des
cas simples servant de référence.

### 3.3. Reconstruction des variables

Différents ordres de précision sont envisageables :

-   Premier ordre : robuste, mais diffusif.
-   MUSCL d'ordre 2.
-   MUSCL-Hancock.
-   Reconstruction avec limiteurs TVD.
-   Reconstruction van Leer.
-   WENO5 pour une précision d'ordre supérieur.

L'objectif est de limiter les oscillations numériques tout en conservant
une bonne résolution des chocs et des gradients.

### 3.4. Conservation et traitement des chocs

À prévoir :

-   Conservation stricte de la masse.
-   Conservation de la quantité de mouvement.
-   Conservation de l'énergie totale.
-   Respect des relations de Rankine-Hugoniot.
-   Condition d'entropie.
-   Traitement des oscillations numériques près des discontinuités.
-   Détection et suivi des fronts de choc.

------------------------------------------------------------------------

## 4. Ajouter la propagation acoustique

Deux grandes approches, qui peuvent également être combinées, sont
envisageables.

### 4.1. Acoustique directement résolue

Les ondes acoustiques sont calculées directement avec les équations
compressibles.

Phénomènes accessibles :

-   Propagation des ondes de pression.
-   Ondes longitudinales.
-   Réflexion sur les parois.
-   Réfraction.
-   Interférences.
-   Résonances.
-   Couplage avec la combustion.
-   Instabilités thermoacoustiques.

### 4.2. Acoustique découplée ou complémentaire

Ajouter un modèle acoustique spécifique :

-   Acoustique linéarisée.
-   Équations d'Euler linéarisées.
-   Modèles de propagation acoustique dans un milieu moyen.
-   Analogie acoustique de Ffowcs Williams-Hawkings (FW-H) pour estimer
    le rayonnement sonore à partir de l'écoulement.

### 4.3. Conditions aux limites acoustiques

Prévoir plusieurs types de conditions :

-   Parois réfléchissantes.
-   Parois absorbantes.
-   Conditions non réfléchissantes.
-   Conditions d'impédance acoustique.
-   Entrées et sorties acoustiques.

### 4.4. Analyse acoustique

Ajouter des outils de diagnostic :

-   Pression acoustique.
-   Amplitude et fréquence des ondes.
-   Spectres FFT.
-   Analyse des résonances.
-   Modes propres acoustiques.
-   Fréquences de combustion instable.

------------------------------------------------------------------------

## 5. Adapter le calcul du pas de temps

Le solveur compressible explicite doit tenir compte de la vitesse du
son.

### 5.1. CFL acoustique

En une dimension :

\[
`\Delta `{=tex}t`\leq `{=tex}C\_`\mathrm{CFL}`{=tex}`\frac{\Delta x}{|u|+c}`{=tex}
\]

En deux dimensions, une formulation possible est :

\[ `\Delta `{=tex}t`\leq`{=tex} `\frac{C_\mathrm{CFL}}`{=tex}
{`\dfrac{|u|+c}{\Delta x}`{=tex}+`\dfrac{|v|+c}{\Delta y}`{=tex}} \]

### 5.2. Méthodes temporelles possibles

-   Méthodes explicites.
-   Runge-Kutta explicite.
-   Méthodes implicites.
-   Méthodes IMEX (implicite-explicite).
-   Pseudo-temps pour la convergence vers un état stationnaire.

**Point important :** une méthode implicite peut réduire les contraintes
de stabilité numérique, mais ne permet pas de supprimer la résolution
temporelle nécessaire lorsqu'on souhaite reproduire fidèlement des ondes
acoustiques physiques.

------------------------------------------------------------------------

## 6. Adapter le modèle multiphasique

Il faudra étudier la compatibilité des méthodes compressibles avec les
fonctionnalités déjà présentes.

### 6.1. Gestion des phases

-   Gaz.
-   Liquides.
-   Solides.
-   Grains.
-   Mélanges multiphasiques.
-   Changements de phase.

### 6.2. Quantité de mouvement

Plusieurs modèles sont possibles :

-   Vitesse unique partagée entre les phases.
-   Vitesses distinctes par phase.
-   Modèle multifluide avec échange de quantité de mouvement.
-   Modèle Euler-Lagrange pour les particules et gouttelettes.

La formulation actuelle utilise une vitesse de mélange commune. Pour
simuler correctement le glissement des gouttelettes liquides par rapport
au gaz, il faudra envisager des vitesses distinctes ou un modèle
particulaire Lagrangien.

### 6.3. Interface entre phases

Conserver ou faire évoluer les méthodes existantes :

-   VOF.
-   PLIC.
-   Reconstruction géométrique des interfaces.
-   Transport conservatif de masse et d'énergie.
-   Tension superficielle.
-   Changements de phase.

------------------------------------------------------------------------

## 7. Adapter la combustion et la thermochimie

Les moteurs-fusées nécessitent un modèle réactif compressible.

### 7.1. Espèces chimiques

-   Conservation de la masse de chaque espèce.
-   Transport des espèces.
-   Diffusion moléculaire.
-   Réactions chimiques.
-   Production et consommation des espèces.
-   Modèles de cinétique chimique.

### 7.2. Énergie et température

-   Énergie totale.
-   Énergie interne.
-   Chaleur de réaction.
-   Chaleur spécifique variable.
-   Conduction thermique.
-   Dissipation visqueuse.
-   Rayonnement thermique.

### 7.3. Résolution des réactions

Comparer les différentes possibilités :

-   Intégration explicite.
-   Intégration implicite.
-   Solveurs adaptés aux systèmes raides.
-   Couplage fort avec les équations de conservation.
-   Couplage séparé par opérateurs (*operator splitting*).

------------------------------------------------------------------------

## 8. Ajouter les phénomènes propres aux moteurs-fusées

### 8.1. Chambre de combustion

-   Injection des ergols.
-   Atomisation.
-   Formation des gouttelettes.
-   Vaporisation.
-   Mélange des réactifs.
-   Allumage.
-   Propagation de la combustion.
-   Formation des gaz chauds.
-   Pression et température dans la chambre.

### 8.2. Injecteurs

-   Injection liquide ou gazeuse.
-   Jets.
-   Mélange des réactifs.
-   Instabilités hydrodynamiques.
-   Couplage entre injection et combustion.

### 8.3. Tuyère

-   Accélération des gaz.
-   Écoulement transsonique.
-   Écoulement supersonique.
-   Ondes de choc.
-   Détente.
-   Séparation de l'écoulement.
-   Poussée.

### 8.4. Parois et refroidissement

-   Transfert thermique gaz-paroi.
-   Conduction dans les solides.
-   Rayonnement.
-   Échauffement des parois.
-   Refroidissement régénératif.
-   Écoulement des ergols dans les canaux de refroidissement.
-   Couplage fluide-structure.

### 8.5. Instabilités de combustion

-   Couplage pression-combustion.
-   Oscillations de pression.
-   Résonances de la chambre.
-   Instabilités thermoacoustiques.
-   Couplage entre injecteurs, chambre et tuyère.

------------------------------------------------------------------------

## 9. Adapter le maillage et les conditions aux limites

### 9.1. Dimensionnalité

Étudier les trois possibilités :

-   2D cartésien : géométrie plane.
-   2D axisymétrique : adapté à certaines géométries de moteurs-fusées.
-   3D : géométrie complète et phénomènes tridimensionnels.

### 9.2. Raffinement spatial

-   Maillage uniforme.
-   Raffinement local.
-   Adaptation en fonction des gradients.
-   Raffinement autour des chocs.
-   Raffinement autour des interfaces multiphasiques.
-   Raffinement dans les zones de combustion.

### 9.3. Conditions aux limites compressibles

Prévoir notamment :

-   Entrée subsonique.
-   Entrée supersonique.
-   Sortie subsonique.
-   Sortie supersonique.
-   Paroi avec adhérence.
-   Paroi avec glissement.
-   Paroi thermiquement isolante.
-   Paroi à température imposée.
-   Conditions non réfléchissantes.

Les conditions de sortie doivent notamment tenir compte du régime local
: en sortie supersonique, les caractéristiques physiques sont orientées
vers l'extérieur du domaine.

------------------------------------------------------------------------

## 10. Validation numérique et physique

Chaque nouvelle fonctionnalité doit être validée indépendamment avant de
l'associer aux autres.

  -----------------------------------------------------------------------
Test                                Objectif
  ----------------------------------- -----------------------------------
Tube à choc de Sod                  Vérifier les flux compressibles,
les chocs et les discontinuités de
contact.

Tube à choc de Lax                  Vérifier le traitement des
discontinuités plus fortes.

Onde acoustique                     Vérifier la propagation et la
vitesse du son.

Réflexion acoustique                Vérifier les conditions aux
limites.

Choc oblique                        Vérifier les écoulements
supersoniques.

Tuyère de Laval                     Vérifier les écoulements
transsoniques et supersoniques.

Écoulement réactif                  Vérifier le couplage entre
combustion et écoulement.

Transfert thermique paroi-fluide    Vérifier les échanges thermiques.

Chambre acoustique                  Vérifier les fréquences propres et
les résonances.
  -----------------------------------------------------------------------

Pour chaque test, étudier :

-   La conservation de la masse.
-   La conservation de la quantité de mouvement.
-   La conservation de l'énergie.
-   La convergence spatiale.
-   La convergence temporelle.
-   La sensibilité au maillage.
-   La stabilité numérique.
-   La comparaison avec des solutions analytiques ou des résultats de
    référence.

------------------------------------------------------------------------

## 11. Ordre de développement possible

Cet ordre constitue une proposition de progression, pas une architecture
imposée.

  -----------------------------------------------------------------------
Phase                   Développement           Résultat recherché
  ----------------------- ----------------------- -----------------------
1                       Équations compressibles Résolution de
conservatives           l'écoulement
compressible.

2                       Flux numériques et      Traitement des chocs et
solveurs de Riemann     discontinuités.

3                       Reconstruction MUSCL et Amélioration de la
WENO                    précision spatiale.

4                       CFL acoustique et       Résolution des
intégration temporelle  phénomènes rapides.

5                       Propagation acoustique  Ondes, réflexions et
résonances.

6                       Conditions aux limites  Gestion des entrées,
compressibles           sorties et parois.

7                       Couplage multiphasique  Gaz, liquides, solides
compressible            et gouttelettes.

8                       Combustion compressible Réactions chimiques
dans un écoulement
compressible.

9                       Géométrie de            Chambre, injecteurs et
moteur-fusée            tuyère.

10                      Transferts thermiques   Interaction entre les
et refroidissement      gaz chauds et les
parois.

11                      Instabilités            Analyse des
thermoacoustiques       oscillations et de la
stabilité de
combustion.

12                      Optimisation et passage Amélioration des
en 3D                   performances et
généralisation du
moteur.
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 12. Synthèse des grandes décisions architecturales à prendre

Ces décisions peuvent être prises indépendamment les unes des autres.

Domaine                     Possibilités à étudier
  --------------------------- ---------------------------------------------------
Organisation des solveurs   Séparés, unifiés, hybrides, modulaires
Équations                   Euler, Navier-Stokes compressibles
Variables                   Primitives, conservatives
Discrétisation              Volumes finis, différences finies, DG
Flux                        HLLE, HLLC, Roe, solveur exact
Reconstruction              Premier ordre, MUSCL, MUSCL-Hancock, WENO
Temps                       Explicite, implicite, IMEX, pseudo-temps
Acoustique                  Directe, linéarisée, FW-H, combinée
Phases                      Vitesse commune, multifluide, Euler-Lagrange
Interfaces                  VOF, PLIC et autres méthodes de suivi d'interface
Thermodynamique             Gaz parfait, gaz réel, mélange réactif
Combustion                  Cinétique simplifiée, détaillée, modèles réduits
Géométrie                   2D, axisymétrique, 3D
Maillage                    Uniforme, adaptatif
Turbulence                  Laminaire, RANS, LES, DNS

**Le point fondamental :** ajouter le nombre de Mach (Ma\>1) et
l'acoustique ne consiste pas simplement à modifier l'équation de
pression. Il faut introduire une formulation capable de conserver
l'énergie totale et de résoudre les caractéristiques acoustiques et les
discontinuités de l'écoulement. Le reste de ta simulation multiphasique
pourra ensuite être étudié comme un ensemble de modèles à coupler à
cette formulation.
