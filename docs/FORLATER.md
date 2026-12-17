# Pour plus tard

Plans des chantiers longs, avec ce qui en est fait. Aujourd'hui : l'acoustique et les écoulements rapides (Ma > 1), faits pour
l'essentiel le 2026-12-16 et le 2026-12-17 ; restent les points marqués « reste » (§ 3, § 4, § 5). Mesures : MESURES.md ;
défauts : BUGFIXES.md.

## Plan : acoustique et Ma > 1 (2026-12-16)

### 1. Point de départ (2026-12-16)

- La pression vient de la fermeture Σ m/ρ(p, T) = 1, résolue implicitement (PHYSICS.md § 11.2) ; sa compressibilité est la réponse
  adiabatique du modèle d'énergie (κ_eff = 1/(γ p) pour un gaz parfait) : la vitesse du son est juste, celle du mélange dans une
  maille mixte. Masse, énergie interne et quantité de mouvement suivent les mêmes flux, le travail −p ∇·u est le dual exact du
  gradient de pression.
- Ce qui manquait : le schéma était un Euler implicite pour le son (9 % d'amplitude perdue par période à c dt/dx = 1, 61 % à 10),
  la masse de face n'était pas unique (tube de Sod : plateau −0.73 %, choc 1.1 % trop rapide), ni borne acoustique du pas, ni
  bords supersoniques. Les mesures d'avant et d'après sont dans MESURES.md et BUGFIXES.md § 2.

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

### 5. Ordre suivi, et ce qui reste

1. S1 (une masse de face) : fait le 2026-12-16.
2. S2 / A2 (borne acoustique), S3, S4, S5, S5 b (chocs forts, bords supersoniques, validations 2D, pression aux faces) : faits le
   2026-12-17, CPU et GPU.
3. A1, A3, A4 (schéma θ, bord à impédance, son d'une sonde et micro), A5 en partie : faits le 2026-12-17, CPU.
4. Reste :
   - miroir GPU de θ, du bord absorbant, du micro et des solides lisses (S6) ;
   - parois inclinées du second ordre (solides lisses glissants à ouvertures de faces) ;
   - A5 : eau bulleuse, surface eau–air ; tube de Rijke (la grille chaude sous-maille est faite, le tube reste muet en 2D :
     ses bouts rayonnent trop, BUGFIXES.md ; à reprendre en axisymétrique) ;
   - S7 : 2D axisymétrique (tuyères, fusées), loi d'état NASG (chocs dans les liquides), gaz réel au-delà de 3000 K ;
   - A6 : son lointain (Ffowcs Williams–Hawkings ou Kirchhoff).
