# Audit numérique du solveur multiphasique (2026-12-09)

Audit du solveur CPU f64 (`src/simulation/multi`) et de son miroir GPU f32, opérateur par opérateur : équations, discrétisation,
stabilité, conservation et performances. Chaque suspicion importante a été vérifiée par une expérience en ligne de commande, sans
modifier le code (protocoles et résultats en annexe, § 11). Ce document **ne corrige rien** : il propose des corrections, les
justifie et les classe. Les corrections ont suivi (2026-12-10) : leur suivi, mesures avant / après comprises, et les constats
faits en chemin sont au § 12.

- **Classes** :
  - **physique** : modèle ;
  - **mathématique** : équation ou formule fausse ;
  - **numérique** : discrétisation, stabilité, consistance ;
  - **informatique** : code, bilans, performance.
- **Gravité** :
  - **élevée** : résultat faux de plusieurs % dans des cas courants ;
  - **moyenne** : faux dans des cas ciblés, ou coût important ;
  - **faible** : marge théorique, cas limite, comptabilité.

## 1. Résumé

L'architecture tient. Les propriétés de fond sont vérifiées par l'analyse, et en partie par la mesure (§ 2.2) :

- la masse est conservée exactement : aucune dérive mesurable en 2 000 pas ;
- la correction de fermeture f = err0 − dt∇·uⁿ converge sans osciller ;
- la matrice de pression et le V-cycle sont symétriques définis positifs ;
- l'équilibre hydrostatique est exact au niveau discret ;
- le travail de pression ne crée pas d'énergie : il en dissipe, en O(dt²).

Deux défauts réels ont été mesurés :

- **A1** : au passage d'un front de température, le flux de masse est calculé avec la densité moyenne de la maille donneuse
  (premier ordre), alors que le flux d'énergie prend la température reconstruite à la face (MUSCL). À pression constante, il en
  résulte une vitesse parasite :
  - +7,5 % à un front 293 → 600 K, +14 % à un front 293 → 1200 K ;
  - indépendante du pas de temps ;
  - qui ne décroît qu'en dx^½.
- **A2** : la quantité de mouvement tangentielle qui sort par un bord ouvert n'est pas transportée. Une rangée contre le bord y
  garde une vitesse environ 100 fois trop grande, et met 1 s à l'oublier au lieu de 0,02 s.

Le reste porte sur :

- deux bornes de stabilité explicites (conduction, diffusion des espèces) prises sur la diffusivité maximale plutôt que sur le
  vrai opérateur ;
- la comptabilité de l'énergie (planchers, écrêtages, pas de chauffage par dissipation) ;
- la tension de surface ;
- les performances. La pression prend 37 à 50 % d'un pas hors flammes. Le recalcul des propriétés en prend 11 à 21 %, la
  diffusion des espèces 41 à 51 % d'un pas de flamme, le frottement des grains 32 à 34 %. Huit fils n'accélèrent que 2,1 à
  2,5 fois.

| #          | Constat                                                                                                                               | Classe               | Gravité                           | Effort         |
|------------|---------------------------------------------------------------------------------------------------------------------------------------|----------------------|-----------------------------------|----------------|
| A1         | Flux de masse (densité de la donneuse) incohérent avec le flux d'énergie (température MUSCL) : vitesse parasite aux fronts thermiques | numérique            | **élevée**                        | faible         |
| A2         | Flux de quantité de mouvement omis aux bords du domaine : vitesse tangentielle figée au bord ouvert de sortie                         | numérique            | **moyenne**                       | faible         |
| D2         | Diffusion des espèces : borne de sous-pas sans le rapport des densités, plafond de 500 sous-pas, instabilité masquée par un limiteur  | numérique            | moyenne                           | faible         |
| B1         | Courbure : hauteurs sans contrôle de cohérence, repli non convergent, murs sans angle de contact                                      | numérique            | moyenne                           | moyen          |
| B2         | Force capillaire divisée par la densité d'avant l'advection, pression par celle d'après : équilibre exact au repos seulement          | numérique            | faible à moyenne                  | faible         |
| B3         | Viscosité des nœuds en moyenne arithmétique ; terme −⅔ μ ∇·u absent                                                                   | numérique / physique | faible à moyenne                  | faible         |
| D1         | Conduction : borne de sous-pas sans le facteur 2 de la moyenne harmonique, principe du maximum perdu (stable, non monotone)           | numérique            | faible                            | faible         |
| A3         | Reconstruction de la quantité de mouvement sans facteur (1 − ξ) ; écrêtage non conservatif                                            | numérique            | faible                            | faible         |
| B4         | VISC_EXPLICIT = 0,2 au-dessus de la borne 0,125 des modes irrotationnels du tenseur complet                                           | numérique            | faible                            | faible         |
| C5         | Liquides de Tait : e(T) indépendante de p, alors que la fermeture suppose l'échauffement isentropique                                 | physique             | faible                            | faible         |
| D4         | Énergie mécanique dissipée non rendue en chaleur (pas de chauffage visqueux)                                                          | physique             | faible (moyenne à grande vitesse) | moyen          |
| A4, D3, D5 | Planchers d'énergie, troncature de la chimie, écrêtages du travail de pression : non comptés                                          | informatique         | faible                            | faible         |
| A5–A7      | Balayages alternés sans terme de dilatation, normales de Youngs, annulation dans `vof::area`                                          | numérique            | faible                            | moyen à élevé  |
| C1–C3      | Pression : critère de Newton absolu, multigrille reconstruit à chaque résolution, mailles couvertes actives dans le multigrille       | informatique         | coût                              | faible         |
| P1–P7      | Recalcul des propriétés, diffusion explicite des espèces, frottement en Jacobi-PCG, boucles séquentielles, allocations                | informatique         | coût                              | faible à moyen |

Ordre de correction recommandé : § 10. Suivi des corrections et constats nouveaux (N1 à N8) : § 12.

## 2. Architecture et propriétés vérifiées

### 2.1 Ordre du pas (`mp_step.rs`, `step_raw`)

1. `refresh` ; cellules spéciales ; pas de temps (`choose_dt`) ; erreur de fermeture héritée err0 = Σ m/ρ(pⁿ, Tⁿ) − 1.
2. Forces sur l'état n (`add_forces`), puis advection PLIC des masses et énergies (`advect_mass_energy_rel`), puis advection
   conservative de la quantité de mouvement avec les MÊMES flux de masse (`advect_momentum`), forces ajoutées ensuite.
3. Corps, percolation, téléporteurs ; `refresh`.
4. Thermique en sous-pas (conduction, diffusion, chimie), rayonnement, changement de phase, échanges entre groupes.
5. Viscosité implicite ; projection de Helmholtz (Newton + MGPCG) ; travail de pression ; cavités ; `refresh`.

### 2.2 Propriétés établies

- **(V1) Masse.** Chaque flux de phase est retiré de la donneuse et ajouté à la receveuse
  (`mp_advect.rs:474-497`), plafonné à la masse présente. La masse est conservée à l'arrondi près. Mesure (§ 11.4) : rupture
  de barrage en boîte fermée, 2 000 pas, aucune dérive de la masse d'eau ni de celle d'air à la précision du relevé.
- **(V2) Fermeture.** L'équation de pression (`mp_pressure.rs:832`) s'écrit, une fois linéarisée :
  dt ∇·uⁿ⁺¹ = dt ∇·uⁿ + (V(m*, pⁿ⁺¹) − 1) − err0 + corr. Avec f = err0 − dt ∇·uⁿ (erreur qui restera après la prochaine
  advection), on a f_{n+1} = f_n − corr(f_n), et `closure_correction` donne |corr| ≤ |f|, de même signe. En l'absence d'erreur
  nouvelle, |f_n| décroît donc de façon monotone, sans l'oscillateur de période 6 de l'ancienne forme.
  - Avec corr = f : dt ∇·uⁿ⁺¹ = V(m*, pⁿ⁺¹) − 1. La prochaine advection exporte exactement l'excès de volume.
  - L'erreur de fermeture qui subsiste en fin de pas vaut dt ∇·uⁿ⁺¹. Elle biaise la pression d'un gaz en détente d'environ
    dt ∇·u en relatif : premier ordre en dt, cohérent.
- **(V3) Projection.** La matrice −∇·(dt/ρ_f ∇) + κ/dt est symétrique, à diagonale dominante, définie positive (κ > 0).
  - Le V-cycle (`mp_mg.rs`) lisse en rouge-noir dans l'ordre inverse à la remontée. Sa restriction est la transposée de sa
    prolongation (somme / injection par agrégat 2×2). Le préconditionneur est donc symétrique défini positif, comme le gradient
    conjugué l'exige.
  - L'opérateur grossier est rediscrétisé, comme chez McAdams et al. (2010). Avec l'agrégation constante 2×2, il vaut la
    moitié de l'opérateur de Galerkin Pᵀ A P, qui surestime les couplages d'un facteur 2 en 2D : c'est la bonne échelle.
- **(V4) Hydrostatique.** La pesanteur est une accélération des faces. Trois termes utilisent la même densité de face, moyenne
  arithmétique de `rho_mix` : la projection, la masse du volume de contrôle de la quantité de mouvement et l'initialisation
  (trapèzes, `finalize_init`). À l'équilibre, ∇p = ρ_f g exactement.
- **(V5) Travail de pression.** e −= dt p ∇·uⁿ⁺¹ (`mp_thermo.rs:934`).
  - Sur le maillage décalé, Σ_c p_c (∇·u)_c = −Σ_f u_f (∇p)_f pour un domaine fermé (sommation par parties exacte). D'où
    Δ(Ec + Ei) = −½ Σ_f ρ_f (dt ∂p/ρ_f)² ≤ 0 : la projection dissipe en O(dt²), elle ne crée jamais d'énergie.
  - Le travail est apparié au volume que u^{n+1} transportera au pas suivant, à pⁿ⁺¹ (Euler implicite).
  - La répartition entre groupes reprend le modèle dT/dp de la fermeture (`cell_closure_g`). Vérifié par le calcul sur une
    détente uniforme de gaz parfait : ΔT = −(γ − 1) T dt ∇·u, la valeur adiabatique exacte au premier ordre.
- **(V6) Échange entre groupes** (`mp_groups.rs:299`) : résolution implicite exacte, conservative, inconditionnellement stable.
- **(V7) Diffusion des espèces** (`mp_species.rs:279`) : Σ_k J_k = 0 (vitesse de correction de Hirschfelder–Curtiss).
  L'énergie suit chaque espèce, décentrée ; le flux est antisymétrique, donc conservatif.
- **(V8) Quantité de mouvement** (`mp_advect.rs:627`) : à l'intérieur, la masse du volume de contrôle vérifie
  ρ_new = ρ_old − (fr − fl) − (ft − fb) exactement (cohérence de Rudman). Le bord fait exception (A2).

## 3. Transport des masses et de l'énergie (`mp_advect.rs`, `vof.rs`)

### A1. Flux de masse incohérent avec le flux d'énergie aux fronts thermiques

- **Classe** : numérique (consistance des flux). **Gravité** : élevée.
- **Où** :
  - température de face MUSCL : `mp_advect.rs:353` ;
  - densité de la donneuse : `:474` ;
  - flux d'énergie : `:487` ;
  - miroir GPU : `mp_gpu/flow.wgsl:727` (température de face), `:813-815` (densité de la donneuse), `:824` (énergie).
- **Origine.**
  - Pour la phase k, le flux de masse vaut m_f = f_k ρ̄_d, où f_k est le volume qui passe et ρ̄_d = m_d/α_d la densité moyenne de
    la donneuse : premier ordre.
  - Le flux d'énergie vaut m_f e_k(T_f), avec T_f = T_d + ½(1 − ξ) φ_vanLeer : second ordre.
  - Pour un gaz parfait à pression uniforme, le volume est V = (R/(c_v p)) E. Une face apporte donc le volume f_k T_f/T_d au
    lieu de f_k.
  - Dans un front où la pente φ ≠ 0, l'erreur de fermeture par pas de la maille i vaut (écoulement de gauche à droite) :
    ε_i = ξ · ½(1 − ξ) · [φ_{i−1}/T_{i−1} − φ_i/T_i].
  - C'est une source dans le corps du front et un puits à son avant (côté froid). La projection suivante la convertit en
    divergence, d'où une vitesse parasite δu/u ≈ ε/ξ = ½(1 − ξ) Δ(φ/T) = O(ΔT_maille/T) :
    - indépendante du pas de temps ;
    - décroissante seulement avec la largeur du front en mailles.
  - Le critère d'Abgrall (1996) n'est pas respecté : un front de contact à pression et vitesse uniformes doit rester à pression
    et vitesse uniformes.
- **Impact (mesuré, § 11.1 à 11.3).** Canal 1D, air à 293 K poussé à 1 m/s, air chaud à l'entrée, sortie ouverte, sans pesanteur.
  La vitesse devrait rester à 1 m/s : la conduction ne crée qu'un dipôle d'environ 5e-4 m/s, de signe opposé. Mesuré :
  - écart maximal de u : +0,25 % (front de 7 K), **+7,5 %** (front 293 → 600 K), **+14 %** (front 293 → 1200 K). L'écart est
    toujours positif et localisé au front : u = 1 m/s avant et après, conformément au signe prévu ;
  - pas de temps divisé par 8 (Courant 0,38 → 0,05) : 7,5 % → 6,2 %, et 2,2 % → 2,1 % à t = 0,8 s. **Pas de convergence en dt.**
  - maille de 10 puis 5 puis 2,5 mm : 3,0 → 2,1 → 1,45 % vers t = 0,5 s. Décroissance en dx^½ seulement : la conduction élargit le
    front, sans quoi il n'y aurait aucune convergence.

  Cas touchés : flammes (300 → 2000 K), panaches, jets chauds, cheminée, toute entrée d'air chaud. L'erreur s'ajoute à la vraie
  dilatation et bruite la vitesse, donc le transport, à chaque front.
- **Correction proposée, et méthodes comparées.**

  | Méthode | Consistance (front isobare) | Ordre | Coût | Remarque |
  |---|---|---|---|---|
  | (a) densité de face tirée de l'équation d'état à T_f : ρ_f = ρ̄_d · ρ_k(p_d, T_f) / ρ_k(p_d, T_d) | exacte (gaz parfait, c_v constant) | 2 | +1 appel d'EOS par face et par phase | **recommandée** |
  | (b) T_f = T_d (premier ordre) | exacte | 1 | nul | diffusion numérique ≈ u dx/2, la raison même de l'ajout du MUSCL |
  | (c) MUSCL indépendant sur ρ et ρe (variables conservatives) | non : oscillations de pression aux contacts (Abgrall 1996) | 2 | faible | à écarter |
  | (d) reconstruction de variables primitives (p, T, Y) puis flux | exacte | 2 | moyen | Johnsen & Colonius 2006 ; (a) en est la forme la plus simple ici |

  Avec (a), le volume apporté vaut f_k · (ρ̄_d/ρ_k(p_d, T_d)) · (ρ_k(T_f) R T_f/p) = f_k (ρ̄_d/ρ_k(p_d, T_d)), soit f_k pour une
  maille fermée. Le flux d'énergie redevient (p c_v/R) f_k, indépendant de T_f : à pression uniforme, la reconstruction porte alors
  sur la densité (sur 1/T), ce qui est cohérent.
  - Bornes : T_f est entre les températures voisines et ρ est monotone en T, donc ρ_f reste entre les densités voisines.
  - Plafond : le plafond existant m_f ≤ m_d garde la positivité.
  - Liquides : le facteur vaut 1 − β ΔT, à peine différent de 1.
  - Le résidu dû à c_v(T) (pente `cp_slope`) est du second ordre.
- **Compromis.** Un appel d'EOS de plus par face transportée (Tait : un `powf`). Aucun changement de conservation : les flux
  restent antisymétriques. Le GPU doit suivre (E2).
- **Tests.**
  - Protocoles A1 à A3 : |u − 1| ≤ 1e-3 m/s quels que soient T_entrée, dt et dx.
  - Bilans de masse et d'énergie inchangés au bit près.
  - Vitesse de flamme (essais de flamme de prémélange), seuil de Rayleigh–Bénard, tirage de la cheminée : inchangés à leur
    tolérance.
  - Mêmes protocoles en `--gpu`.

### A2. Flux de quantité de mouvement omis aux bords du domaine

- **Classe** : numérique (condition aux limites). **Gravité** : moyenne.
- **Où** : `mp_advect.rs:665` (composante u, bords haut et bas) et `:689` (composante v, bords gauche et droit) ;
  GPU `mp_gpu/flow.wgsl:905` et `:930` (`k_mom`).
- **Origine.**
  - Pour le volume de contrôle d'une face u de la rangée du haut (j = ny − 1), `ft` est le flux de masse à travers le bord. Il
    entre dans ρ_new, puisque m^{n+1} contient ce qui est sorti, mais son flux de quantité de mouvement est mis à 0
    (`ft_ = 0`). D'où u_new = (ρ_old u − …)/ρ_new.
  - En sortie, ρ_new < ρ_old : u est multiplié par environ 1 + ξ_v à chaque pas, puis écrêté au maximum de ses voisins. La
    rangée du bord garde la vitesse tangentielle extrême de son voisinage, comme un filtre « maximum ».
  - En entrée, le fluide qui entre n'apporte aucune quantité de mouvement tangentielle. C'est juste pour un dehors au repos,
    faux pour une `entrée (vx, vy)` à composante tangentielle.
- **Impact (mesuré, § 11.5).** Écoulement montant uniforme de 0,5 m/s, bord haut ouvert, bande de vitesse horizontale de
  0,2 m/s lâchée en bas. À t = 2 s, la perturbation est sortie depuis plus de 1 s :
  - rangée du bord : |u| = 1,0e-2 m/s ;
  - trois rangées plus bas : 1,3e-4 m/s ;
  - au milieu : 7e-5 m/s.

  À t = 4 s, il reste 1,3e-3 contre 1,2e-5. La rangée du bord oublie en environ 1 s ce que l'écoulement emporte en 0,02 s (une
  maille). Cas touchés : sorties obliques, panache par vent de travers, tourbillons qui sortent du domaine.
- **Correction.** Garder le flux de bord avec une valeur décentrée :
  - sortie : la vitesse de la face elle-même (gradient nul, la condition de sortie usuelle) ;
  - entrée : la vitesse tangentielle du dehors, 0 pour un bord ouvert, la composante tangentielle de l'entrée pour une
    `entrée (vx, vy)` ;
  - mur : le flux de masse y est nul de toute façon.

  Cela rétablit exactement ρ_new = ρ_old − Σ flux dans le volume de contrôle du bord. Les faces d'évent (`keep_vent_faces`)
  restent à part.
- **Compromis.** Aucun : c'est la consistance de Rudman étendue au bord. L'écrêtage reste comme garde-fou.
- **Tests.**
  - Protocole B : la rangée du bord s'éteint comme l'intérieur (rapport < 2 à t = 2 s).
  - Écoulement oblique uniforme à travers deux bords ouverts : uniforme à 1e-12 près.
  - Essais d'évents, de cheminée et de bords ouverts existants inchangés.
  - Miroir GPU.

### A3. Reconstruction de la quantité de mouvement sans facteur (1 − ξ)

- **Classe** : numérique. **Gravité** : faible. **Où** : `mp_advect.rs:652-668` (`carry_x`, `carry_y`, écrêtage).
- **Origine.**
  - La valeur transportée vaut u_d + ½ minmod(…), sans le facteur (1 − |ξ|) que la masse et la température utilisent.
  - Avec Euler explicite, c'est l'extrapolation complète : le schéma n'est pas à variation totale décroissante dès que ξ > 0
    (antidiffusion en ξ/2).
  - L'écrêtage aux extrêmes des 5 voisins rattrape les dépassements, mais il est localement non conservatif là où il agit.
- **Correction.** Extrapoler de ½(1 − |ξ_f|), ξ_f le nombre de Courant de la face du volume de contrôle (flux/(ρ_f dx)) : schéma
  de Fromm limité, TVD sous CFL ≤ 1. L'écrêtage devient un garde-fou rarement actif. Compter ses activations.
- **Compromis.** Un peu plus de diffusion numérique aux grands nombres de Courant.
- **Tests.**
  - Nombre d'écrêtages par pas (nouveau relevé).
  - Bilan Σ ρ_f u_f dans une boîte fermée sans pesanteur (il ne doit varier que par les parois).
  - Allée de Kármán (Strouhal 0,168) et cavité entraînée inchangées.

### A4. Plancher d'énergie de l'advection non compté

- **Classe** : informatique (bilan). **Gravité** : faible.
- **Où** : `mp_advect.rs:536-560` (T_g ≥ T_PW_MIN) ; GPU `k_temp_update`.
- **Origine.** De l'énergie est ajoutée sans être enregistrée.
- **Correction.** L'accumuler dans un compteur « énergie des planchers », relevé par `stats` comme « chaleur injectée ».
- **Tests.** Le compteur reste ≈ 0 dans les essais ordinaires ; sa valeur s'ajoute exactement au bilan d'énergie.

### A5. Balayages alternés sans terme de dilatation ; ordre des faces

- **Classe** : numérique. **Gravité** : faible.
- **Origine.** Directions alternées selon la parité du pas, α de travail renormalisé, faces appliquées dans l'ordre des indices.
  La symétrie miroir n'est pas exacte quand la densité varie. L'erreur de volume des balayages est laissée à la fermeture, ce qui
  est voulu : la forme « flux pur » divergeait.
- **Correction (si une symétrie exacte devient nécessaire).**
  - Schéma divisé conservatif et borné de Weymouth & Yue (2010) : terme c ∇·u avec un indicateur c figé au début du pas.
  - Ou schéma non divisé (Owkes & Desjardins 2014).
- **Compromis.** Réécriture du cœur du transport, pour un gain surtout de forme.
- **Tests.** Disque de Zalesak, tourbillon renversé de Rider–Kothe (erreur de forme L1, masse), symétrie gauche-droite d'une
  rupture de barrage double.

### A6. Normales de Youngs

- **Classe** : numérique. **Gravité** : faible.
- **Origine.** La normale de Youngs est du premier ordre : une droite n'est pas reconstruite exactement.
- **Méthodes comparées** :
  - MYC (Aulisa et al. 2007) : presque l'ordre 2 pour un coût voisin ;
  - ELVIRA (Pilliod & Puckett 2004) : exacte pour une droite, ordre 2, six normales candidates par maille.
- **Tests.** Cercle en translation ou en rotation : erreur L1 de forme en fonction de dx (ordre attendu proche de 2 avec MYC).

### A7. Annulation numérique dans `vof::area`

- **Classe** : numérique (arrondi). **Gravité** : faible. **Où** : `vof.rs:76-79`.
- **Origine.** Les normales presque alignées sur un axe ne sont traitées à part que sous 1e-9. Juste au-dessus, l'inclusion-
  exclusion des triangles Σ ± s²/(2 m_x m_y) perd ses chiffres significatifs (erreur absolue d'aire jusqu'à environ 1e-7). En
  f32, le GPU le note déjà (`flow.wgsl:522`, environ 1 % sur une bande étroite).
- **Correction.**
  - Seuil relatif, de l'ordre de √ε, avec la formule linéaire en dessous.
  - Ou les formes polynomiales réduites de Scardovelli & Zaleski (2000), qui supposent m₁ ≤ m₂.

  La conservation n'en dépend pas : les flux sont antisymétriques.
- **Tests.** Essai unitaire de `area(m, α)` contre une référence en précision étendue, normales balayées près des axes.

## 4. Quantité de mouvement, forces, viscosité (`mp_force.rs`, `mp_friction.rs`)

### B1. Courbure par fonctions hauteur

- **Classe** : numérique. **Gravité** : moyenne pour les écoulements capillaires (gouttes et bulles de quelques mailles).
- **Où** : `mp_force.rs:24-90`.
- **Origine.**
  - Hauteurs sur 3×7 mailles, mais la seule validation est |premier − dernier| ≥ 0,5. Une colonne non monotone ou une hauteur
    hors du support passe.
  - Contre un solide, la maille centrale est recopiée (`marker_at`) : il n'y a pas d'angle de contact.
  - Repli : divergence d'une normale lissée 1-2-1. Ce repli ne converge pas, l'erreur de courbure reste O(1) quand dx → 0
    (Cummins et al. 2005).
  - Pas de tension entre deux liquides.
- **Correction (Popinet 2009).**
  - Contrôles de cohérence des hauteurs : colonne monotone, hauteur dans le support, choix de la meilleure direction.
  - Repli par ajustement parabolique des positions d'interface (hauteurs mixtes) au lieu de la normale lissée.
  - Aux murs : hauteurs fantômes tirées de l'angle de contact (Afkhami & Bussmann 2008).
- **Compromis.** Code plus long. Le repli parabolique coûte plus cher, mais n'est utilisé que rarement.
- **Tests.**
  - Goutte au repos : saut de Laplace σ/R à 1 % près pour R = 8 mailles ; courants parasites max|u| μ/σ décroissants dans le temps.
  - Oscillation d'une goutte : fréquence de Rayleigh, en 2D ω² = (n³ − n) σ/((ρ_l + ρ_g) R³).
  - Onde capillaire amortie (Prosperetti).

### B2. Force capillaire et pression divisées par des densités différentes

- **Classe** : numérique. **Gravité** : faible à moyenne.
- **Où** : `mp_step.rs:410-430` (forces sur l'état n, ajoutées après l'advection) ; `mp_force.rs` (division par `face_rho`).
- **Origine.** La propriété « balanced-force » (Francois et al. 2006) demande que σ κ ∇l et ∇p soient divisés par la même
  densité de face. Or l'accélération capillaire est calculée avec ρ_fⁿ, et la projection avec ρ_f après advection. L'égalité
  n'est exacte qu'au repos.
- **Correction.** Garder σ κ_f (l_b − l_a)/dx de l'état n comme force volumique. La diviser par la densité d'après l'advection, au
  moment de l'ajouter à u. La viscosité explicite peut suivre la même règle.
- **Tests.** Goutte en translation uniforme (test galiléen de Popinet 2009) : courants parasites rapportés à la vitesse.

### B3. Viscosité : moyenne des nœuds et terme de dilatation

- **Classe** : numérique (moyenne) et physique (terme absent). **Gravité** : faible à moyenne.
- **Où** : `mp_force.rs:304` (τxx = 2 μ ∂u/∂x) ; `:323` (μ du nœud = moyenne arithmétique de 4 mailles).
- **Origine.**
  - Le tenseur de Stokes est τ = μ(∇u + ∇uᵀ) − ⅔ μ (∇·u) I. Le second terme manque : il ne compte que là où ∇·u ≠ 0 (flammes,
    ébullition), et reste faible devant la pression.
  - Pour un cisaillement à travers une interface, la continuité de la contrainte demande la moyenne harmonique (résistances en
    série). L'arithmétique surestime le couplage : l'air est trop entraîné par l'eau à leur interface.
- **Correction.**
  - Ajouter −⅔ μ ∇·u à τxx et τyy.
  - μ des nœuds en moyenne harmonique, éventuellement pondérée par les fractions.
- **Compromis.** L'harmonique est exacte pour des couches en série (cisaillement à travers l'interface), l'arithmétique pour
  des couches en parallèle. L'harmonique est le choix courant pour τxy (Tryggvason et al. 2011).
- **Tests.** Couette à deux couches (profil linéaire par morceaux exact) ; amortissement du ballottement.

### B4. Borne de la viscosité explicite

- **Classe** : numérique. **Gravité** : faible.
- **Où** : `mp_friction.rs:37` (VISC_EXPLICIT = 0,2).
- **Origine (von Neumann sur le tenseur complet).**
  - Modes solénoïdaux : λ = 8ν/dx², d'où dt ≤ dx²/(4ν).
  - Modes irrotationnels : avec (u, v) = ∇φ et μ constant, ∂x(2μ ∂x u) + ∂y(μ(∂y u + ∂x v)) = 2μ ∇² u. Ces modes diffusent à
    2ν : λ = 16ν/dx², d'où dt ≤ dx²/(8ν) = 0,125 dx²/ν.

  Le facteur 0,2 dépasse donc d'un facteur 1,6 la borne de ces modes. Dans la pratique, la projection les retire à chaque pas :
  rien n'a été observé.
- **Correction.** 0,125, ou garder 0,2 et le documenter.
- **Compromis.** Avec 0,125, plus de viscosité passe à l'implicite, donc plus d'itérations de Jacobi-PCG.
- **Tests.** Colonne de gaz très visqueux comprimée : pas de damier croissant.

## 5. Pression et fermeture (`mp_pressure.rs`, `mp_mg.rs`)

L'analyse de fond est au § 2.2 (V2 à V5). Les points ci-dessous portent sur le coût et sur un détail de modèle.

### C1. Critère d'arrêt de Newton

- **Classe** : informatique (coût). **Où** : `mp_pressure.rs:906` ; tolérance du gradient conjugué `pressure_tol` = 1e-10, relative.
- **Origine.**
  - Newton s'arrête quand max|δp| < 1e-3 Pa : il faut donc une résolution de plus pour constater la convergence.
  - Cette résolution est relative à ‖b‖ : un second membre déjà petit coûte autant d'itérations que le premier.
  - Rupture de barrage (80 × 60, § 11.4) : 35 à 47 itérations de gradient conjugué par pas, soit environ 2 à 3 résolutions.
- **Correction.**
  - Évaluer le résidu non linéaire de la fermeture AVANT de relancer une résolution.
  - Arrêter quand il est sous une tolérance en volume, τ_V. Par exemple τ_V = 5e-13 : c'est ce que 1e-3 Pa représente dans l'eau
    (κ_T = 4,6e-10 Pa⁻¹). Le critère reste donc aussi strict, exprimé en unités physiques.
  - Tolérance absolue du gradient conjugué alignée sur τ_V/dt, ou forçage d'Eisenstat–Walker pour les premières itérations.
- **Compromis.** Ne pas relâcher τ_V : la tolérance est déplacée, pas abaissée. L'erreur de fermeture restante est de toute façon
  reprise par f au pas suivant (V2).
- **Tests.**
  - Itérations par pas (`stats`) et nombre de Newton (relevé à ajouter).
  - Hydrostatique et rupture de barrage inchangées à 1e-6 près ; statistiques de err0 inchangées.

### C2. Multigrille reconstruit à chaque résolution

- **Classe** : informatique (coût). **Où** : `mp_pressure.rs:382-383` (`Multigrid::new`).
- **Origine.** Copie des coefficients et agrégation de tous les niveaux, à chaque itération de Newton.
- **Correction.** Entre deux itérations de Newton, seuls changent les termes diagonaux κ/dt : garder la hiérarchie et ne refaire
  que les diagonales grossières.
- **Tests.** Mêmes itérates au bit près.

### C3. Mailles couvertes par les corps actives dans le multigrille

- **Classe** : informatique (convergence). **Où** : `mp_pressure.rs:380`.
- **Origine.**
  - Le masque par défaut n'exclut que solides et mailles épinglées. Une maille `body_trace` (ligne identité, diagonale 1) ajoute
    donc 1 à la diagonale de son agrégat grossier.
  - Dans l'eau, les couplages valent dt/(ρ dx²) ≈ 1e-2 : la correction grossière y est étouffée près des corps.
  - Le résultat reste juste (préconditionneur toujours symétrique défini positif) ; seule la convergence souffre.
- **Correction.** Ajouter `|| self.body_trace(c)` au masque.
- **Tests.** Itérations dans les essais à corps (pendules, moteur) en baisse ; solution identique à la tolérance.

### C4. Filet de sécurité

- **Classe** : informatique (diagnostic). **Gravité** : faible. **Où** : `mp_step.rs:311-317`.
- **Origine.** Un pas refait l'est à dt/4 **et** avec une correction de fermeture ×0,25 : c'est un autre schéma. Ce n'est pas
  une tolérance abaissée, et les pas refaits sont comptés.
- **Correction.** Garder, mais relever séparément les deux causes, pour ne pas lire un pas refait comme une convergence en dt.

### C5. Liquides de Tait : énergie indépendante de la pression

- **Classe** : physique (cohérence thermodynamique). **Gravité** : faible. **Où** : `phases.rs:200` (e(T)), `:231` (ρ(p, T)).
- **Origine.**
  - e = c_e T + … ne dépend pas de p, alors que ρ(p, T) est de Tait. La relation de Maxwell (∂e/∂v)_T = T(∂p/∂T)_v − p n'est
    pas satisfaite.
  - La fermeture utilise la compressibilité isentropique κ_T − T β²/(ρ c_p), avec l'échauffement dT/dp = T β/(ρ c_p). Le
    modèle d'énergie, lui, ne le produit pas : 0,015 K/MPa pour l'eau.
  - L'écart (0,7 % de κ pour l'eau) revient dans err0, et f le corrige.
- **Méthodes comparées** :
  - (a) garder et documenter ;
  - (b) κ_T dans la fermeture pour les phases de Tait : cohérent avec e(T) ;
  - (c) loi d'état thermodynamiquement complète, de type NASG (Le Métayer & Saurel 2016) : utile seulement pour les chocs et
    l'implosion de cavités.

  Recommandé : (a), ou (b) si l'on veut l'exacte cohérence.

## 6. Énergie, thermique, espèces, chimie (`mp_thermo.rs`, `mp_species.rs`)

### D1. Conduction : borne des sous-pas

- **Classe** : numérique. **Gravité** : faible.
- **Où** : `mp_thermo.rs:52-97` (`amax` = max k α/C) et `:103` (sous-pas ≤ 0,2 dx²/amax).
- **Origine.**
  - La conductance d'une face est harmonique : 2 k_a k_b/(k_a + k_b), qui peut atteindre 2 min(k_a, k_b).
  - Un nœud peu conducteur entouré de nœuds très conducteurs voit une somme de coefficients jusqu'à 8 k/(C dx²) : poche de gaz
    dans l'eau ou dans l'acier, gaz dont k/C est la plus grande.
  - Au sous-pas permis, ds Σ/C atteint 1,6 : au-dessus de 1 le principe du maximum est perdu (dépassement de température qui
    oscille) ; sous 2, cela reste stable.
  - Concerne les grilles fines, ou les pas longs où les sous-pas sont actifs.
- **Correction.** Borne exacte par nœud (Gershgorin) : ds ≤ 0,9 · min C/Σ_faces K_f, calculée dans la même passe.
- **Tests.** Bulle d'air d'une maille dans l'eau, dx = 0,2 mm, sous-pas actifs : T reste entre ses valeurs initiales extrêmes.

### D2. Diffusion des espèces : borne des sous-pas et limiteur

- **Classe** : numérique. **Gravité** : moyenne (flammes d'hydrogène).
- **Où** : `mp_species.rs:305` (nsub = ⌈dt D_max/(0,2 dx²)⌉, plafonné à 500) et `:349-357` (limiteur à 25 % de la masse de la
  donneuse).
- **Origine.**
  - Le coefficient effectif d'une maille vaut m̄ D/(m_c dx²) : il croît avec le rapport des densités des voisines. Hydrogène
    contre air : m̄/m_c ≈ 8, d'où un facteur ds Σ/m ≈ 6 au sous-pas permis. Explicite, c'est instable.
  - Le limiteur à 25 % empêche les masses négatives, mais il transforme cette instabilité en ralentissement non linéaire de la
    diffusion, invisible.
  - Au-delà de 500 sous-pas, la borne est dépassée sciemment.
- **Correction.**
  - Borne exacte par maille, comme en D1.
  - Compter les activations du limiteur : elles doivent être nulles en usage normal.
  - Diffusion implicite ou super-pas (P3).
- **Tests.** Interdiffusion H2–air 1D contre la solution en erf ; compteur du limiteur à 0.

### D3. Chimie : troncature du pas

- **Classe** : informatique. **Gravité** : faible. **Où** : `mp_species.rs:927`.
- **Origine.** À MAX_CHEM_SUBSTEPS = 4 000 sous-pas, la boucle s'arrête : le temps restant du pas est perdu sans signal. L'arrêt
  sur la limite d'expansion (`chem_volume_limit`), lui, est voulu et repris par le pas suivant.
- **Correction.** Compteur et avertissement au journal.

### D4. Dissipation mécanique non rendue en chaleur

- **Classe** : physique (modèle). **Gravité** : faible ; moyenne à grande vitesse.
- **Origine.** Ni la dissipation visqueuse Φ = τ : ∇u, ni la dissipation numérique de la quantité de mouvement ne reviennent dans
  l'énergie interne.
- **Mesure (§ 11.4).** Rupture de barrage fermée : l'énergie cinétique atteint 61 J/m puis retombe à 10 J/m. L'énergie interne
  ne gagne que 0,47 J/m.
  - Dans l'eau, c'est négligeable : 2e-4 K.
  - Dans un jet ou une explosion à 300 m/s, ½u² = 45 kJ/kg, soit environ 45 K d'air.
- **Correction.**
  - Ajouter Φ calculé avec les contraintes de `add_forces`. Positif si le tenseur est déviatorique, ce qui suppose B3.
  - Ne pas passer à une formulation en énergie totale : celle-ci donne des températures fausses aux interfaces (problème connu
    des schémas conservatifs multi-fluides).
- **Tests.** Couette établi : échauffement μ (U/h)² par unité de volume.

### D5. Écrêtages du travail de pression

- **Classe** : informatique (bilan). **Gravité** : faible. **Où** : `mp_thermo.rs:973-1050`.
- **Origine.** dt ∇·u est borné à ±0,5, la variation de T à −50 %/+100 % et au plancher T_PW_MIN. Ces bornes servent aux
  cellules presque vides et sont non conservatives là où elles agissent.
- **Correction.** Les compter, avec A4.

## 7. GPU (`mp_gpu/*.wgsl`, f32)

- **E1 — Précision f32** (numérique, faible).
  - Σ m/ρ − 1 a une résolution absolue d'environ 6e-8 (un ulp de 1).
  - Dans l'eau, cela représenterait 6e-8/κ_T ≈ 130 Pa si l'écart passait en compression. En fait la projection le convertit en
    divergence : vitesse parasite d'environ ε dx/dt, soit 6e-7 m/s à dx = 1 cm et dt = 1 ms.
  - Les tolérances propres au GPU sont documentées : Newton arrêté à max(0,1 Pa, 2e-6 p). Énergie et pression relatives
    (ε = e − Σ m e(T0), p − 101 325 Pa) : bon conditionnement.
  - Piste : sommation compensée (TwoSum) de Σ m/ρ.
- **E2 — Miroir** : A1, A2, A3, B2, B3 et D1 ont leur équivalent WGSL (`k_mom` en `flow.wgsl:887-940` pour A2). Toute
  correction doit être portée et validée par `mp_gpu_tests.rs` et par les protocoles en `--gpu`.

## 8. Performances

Profil mesuré (`cpu_profile_benchmark`, 320 × 240, ms par pas ; postes principaux, 1 fil / 8 fils) :

| Scénario | 1 fil | 8 fils | Pression | Propriétés (`refresh`) | PLIC | Autres postes lourds |
|---|---|---|---|---|---|---|
| Rupture de barrage | 214 | 103 (×2,1) | 46 % / 42 % | 21 % / 12 % | 17 % / 21 % | conduction 8 % ; forces et quantité de mouvement 5 % / 12 % (séquentielles) |
| Ébullition | 244 | — | 50 % | 20 % | 15 % | conduction 7 % |
| Flamme de prémélange | 1 087 | 428 (×2,5) | 14 % / 18 % | 8 % / 6 % | 7 % / 9 % | **diffusion des espèces 51 % / 41 %**, conduction 9 % / 12 %, chimie 9 % / 10 % |
| Colonne de sable | 566 | 267 (×2,1) | 37 % / 38 % | 13,5 % / 11 % | 8 % / 10 % | **forces (frottement des grains) 34 % / 32 %** |

Les gains ci-dessous ne touchent ni la stabilité, ni la conservation : mêmes opérateurs, mêmes tolérances en unités physiques.

- **P1 — Pression** : C1, C2, C3.
- **P2 — Propriétés (`refresh`, 11 à 21 % hors flammes).**
  - Quatre à six appels par pas (`mp_step.rs:377`, `:384`, `:481`, `:487`, `:530`, `:593`).
  - Celui de la fin d'un pas et celui du début du suivant calculent la même chose tant que le protocole n'agit pas entre les
    deux : un indicateur « sale » suffit.
  - Séparer :
    - la synchronisation thermique et α, ρ (pour le transport et la fermeture) ;
    - μ et k, qui ne servent qu'à la viscosité et à la conduction, une fois par pas.
  - Tait appelle `powf` à chaque évaluation (`phases.rs:234`) : garder ρ_k(p) par maille entre deux projections.
  - Résultat toujours indépendant du nombre de fils : aucune réduction n'est introduite.
- **P3 — Diffusion des espèces (41 à 51 % d'un pas de flamme).** Explicite, jusqu'à 500 sous-pas fixés par le maximum global de
  D·F.

  | Méthode | Stabilité | Ordre | Positivité | Coût pour nsub = 100 |
  |---|---|---|---|---|
  | explicite actuel | sous-pas | 1 | limiteur | 100 évaluations |
  | RKL2, super-pas de Legendre (Meyer, Balsara & Aslam 2014) | s étages couvrent ≈ (s² + s − 2)/4 pas | 2 | non garantie (RKL1 : oui) | ≈ 20 évaluations |
  | Euler implicite par espèce (Fick implicite, correction de Hirschfelder–Curtiss retardée), MGPCG existant | inconditionnelle | 1 | oui (matrice M) | 1 résolution par espèce |

  Recommandé : Fick implicite avec le multigrille existant, puis comparaison avec RKL2 sur la vitesse de flamme.
- **P4 — Frottement des grains (32 à 34 %).**
  - `solve_viscous` est un gradient conjugué préconditionné par Jacobi : son conditionnement croît avec μ_max/μ_min et la taille.
  - Préconditionneur multigrille par composante (blocs diagonaux u et v ; V-cycle symétrique comme pour la pression).
  - Les termes croisés restent dans l'opérateur, pas dans le préconditionneur.
- **P5 — Parallélisme (×2,1 à ×2,5 sur 8 fils).**
  - `advect_momentum` et `add_forces` sont séquentielles : 12 % d'un pas à 8 fils dans la rupture de barrage (10,2 ms à 1 fil,
    11,5 ms à 8).
  - Chaque face y est indépendante : passer à `for_rows`, résultat identique au bit près.
  - Le reste est surtout limité par la bande passante mémoire.
- **P6 — Allocations.**
  - `plic_sweep` (`mp_advect.rs:123-230`) : `miscible_groups()` recalculé, copies `aw.clone()` et `tg.clone()`, vecteurs de flux
    à chaque balayage.
  - `add_forces` : marqueur, courbure et σ alloués à chaque pas.
  - `step_guarded` : copie complète de l'état à chaque pas (`mp_step.rs:302`).
  - Remède : tampons persistants (`clone_from`).
- **P7 — Préconditionneur en f32** (évalué : écarté, § 12). Un V-cycle en f32 dans un gradient conjugué en f64 divise le trafic
  mémoire du noyau dominant. Les arrondis rendent toutefois le préconditionneur légèrement non symétrique : gradient conjugué
  flexible (Notay 2000), ou garder le f64.

## 9. Limites des méthodes (rappel)

- **Mélange à une vitesse.** Pas de glissement entre phases non granulaires : bulles et gouttes sous la maille vont à la vitesse
  du mélange. Un modèle de dérive (drift-flux) serait l'extension naturelle.
- **Premier ordre en temps.** Découpage de Lie, prédicteur-correcteur désactivé (PHYSICS.md § 11.3) : dispersion et
  amortissement des ondes en O(dt).
- **Pression « bas Mach ».** L'acoustique est implicite, sans limite c dt/dx : un Euler implicite qui amortit le son
  (FORLATER.md § 1). Les chocs ont des sauts de Rankine–Hugoniot approchés à 1 % près. Mesuré le 2026-12-16 sur le tube de
  Sod, la cause n'est pas la forme de l'énergie, conservative depuis D4 : la projection pèse ses faces avec Σ m / V, le
  transport de la quantité de mouvement avec Σ m (BUGFIXES.md, FORLATER.md S1).
- **Plus de deux groupes par maille** : PLIC séquentiel heuristique (points triples).
- **Tension de surface** : liquide–gaz seulement, angle de contact de 90° seulement (B1).
- **Pas explicites** :
  - capillaire : dt ∝ dx^{3/2} (Brackbill) ;
  - conduction et diffusion : ∝ dx², en sous-pas ;
  - CFL 0,4.
- **GPU f32** : tolérances distinctes, documentées (E1).

## 10. Ordre de correction recommandé

Cohérence physique d'abord, puis stabilité garantie, puis coût :

1. **A1** : un front thermique ne doit pas créer de vitesse. Correction (a), protocoles A1 à A3, miroir GPU.
2. **A2** : flux de bord décentré ; protocole B.
3. **D1, D2** : bornes de sous-pas exactes et compteur du limiteur. Ce sont des garanties (principe du maximum, positivité)
   presque gratuites.
4. **A4, D3, D5, C4** : compteurs de bilan dans `stats`, pour que toute énergie ajoutée ou retirée hors physique soit visible.
5. **C1, C2, C3** : coût de la pression. Les tolérances sont déplacées en unités physiques, jamais abaissées.
6. **P3** : diffusion implicite des espèces, le plus gros gain dans les flammes.
7. **P2, P5, P6** : propriétés, boucles séquentielles, allocations.
8. **B2, B3, B1** : équilibre capillaire, moyenne harmonique, courbure. À entreprendre si les écoulements capillaires
   deviennent un objectif.
9. **P4, A3, B4, A5 à A7, C5, D4, P7** : à la demande.

## 11. Annexe : protocoles et résultats

Les protocoles se lancent avec `fluid-sim experience <fichier>.exp --cpu`. Mesures relevées toutes les 10 ms (50 ms pour B et C).

### 11.1 A1 — front de température advecté à pression constante

```
balayage T = 300 K, 600 K, 1200 K
départ scénario "cuve vide" grille 100 x 4 maille 1 cm gravité 0
bord haut mur
bord gauche entrée (1, 0) m/s à $T "air"
bord droite ouvert
champ vx formule "1"
pas max 4 ms
mesurer toutes les 10 ms : stats, max vx dans partout comme "vxmax", min vx dans partout comme "vxmin"
mesurer : max vy dans partout comme "vymax", vx en (0.5, 0.015) comme "vx milieu", p en (0.5, 0.015) comme "p milieu"
simuler 0.8 s
```

| T entrée | ΔT/T | max u − 1 (crête) | à x = 0,5 m (passage du front) | à t = 0,8 s | min u − 1 |
|---|---|---|---|---|---|
| 300 K | 0,024 | +0,25 % | +0,10 % | +0,08 % | −3e-5 |
| 600 K | 1,05 | **+7,5 %** | +3,0 % | +2,2 % | −1e-6 |
| 1200 K | 3,1 | **+14 %** | +5,7 % | +4,2 % | −1e-6 |

La pression reste à 101 325 Pa à moins de 1 Pa près. v reste < 3e-11 m/s.

### 11.2 A2 — même front (600 K), pas de temps imposé (`balayage D = 0.5 ms, 1 ms, 4 ms` ; `pas max $D`)

| dt | Courant ξ | max u − 1 (crête) | à t = 0,8 s |
|---|---|---|---|
| 0,5 ms | 0,05 | +6,2 % | +2,11 % |
| 1 ms | 0,10 | +6,4 % | +2,16 % |
| 3,1 à 3,9 ms | 0,31 à 0,39 | +7,5 % | +2,18 % |

### 11.3 A3 — même front (600 K), maille raffinée (grille 100, 200, 400 × 4 ; Courant 0,4)

| dx | max u − 1 (crête) | de t = 0,45 à 0,55 s |
|---|---|---|
| 10 mm | +7,5 % | +2,9 à +3,2 % |
| 5 mm | +5,9 % | +2,0 à +2,2 % |
| 2,5 mm | +4,4 % | +1,4 à +1,5 % |

### 11.4 C — bilans d'une rupture de barrage en boîte fermée

```
départ scénario "Rupture de barrage" grille 80 x 60 maille 1 cm
bord haut mur
bord gauche mur
bord droite mur
bord bas mur
mesurer toutes les 50 ms : stats
simuler 2 s
```

- 1 998 pas, aucun pas refait.
- Masses d'eau (59,8923 kg/m) et d'air (0,505746 kg/m) : aucune variation relative visible au relevé (< 1e-9 : dix chiffres
  significatifs identiques).
- Énergie cinétique : 61 J/m au plus fort, 10 J/m à 2 s. Énergie interne : +0,47 J/m.

### 11.5 B — vitesse tangentielle au bord ouvert de sortie

```
départ scénario "cuve vide" grille 40 x 40 maille 1 cm gravité 0
bord bas entrée (0, 0.5) m/s à 293.15 K "air"
champ vy formule "0.5"
champ vx formule "0.2*exp(-((x-0.2)^2)/0.03^2)*step(y-0.05)*step(0.2-y)"
pas max 4 ms
mesurer toutes les 50 ms : max vx dans rect (0, 0.39) (0.4, 0.4) comme "vxmax haut", …
simuler 4 s
```

| t | rangée du bord (y = 0,395 m) | 3 rangées plus bas | milieu (0,05 à 0,3 m) |
|---|---|---|---|
| 0,4 s | 2,3e-2 | 4,5e-2 | 4,3e-2 |
| 0,8 s | 4,9e-2 | 3,2e-3 | 4,9e-4 |
| 2 s | **1,0e-2** | 1,3e-4 | 7e-5 |
| 4 s | **1,3e-3** | 1,2e-5 | 5e-6 |

Valeurs : max |vx| en m/s.

## 12. Suivi des corrections (2026-12-10)

Les corrections ont suivi l'ordre du § 10. Chacune a été faite sur le CPU puis sur le GPU (miroir WGSL), et validée par une mesure
avant / après et par les essais de `cargo test --release` cités. Les réécritures de coût C2, P2, P3, P5 et P6 ne changent pas un
bit du résultat : l'empreinte de l'état complet après quelques pas, sur 18 scénarios à deux tailles (`cpu_state_fingerprints`),
est identique avant et après, et ne dépend pas du nombre de fils ; C1, C3 et P4 changent les itérés, sous la même tolérance.
Suite complète : 314 essais passés, aucun échec, 46 ignorés, en 17,3 min (`--skip simulation::mono`, 2026-12-10) ; après N1, N2
et N4 (§ 12.2) : 322 passés, aucun échec, 48 ignorés, en 20,2 min.

Statuts :
- **corrigé** : comme proposé, ou autrement (la colonne dit comment, et pourquoi) ;
- **compté** : garde-fou relevé par `stats`, nul dans un calcul sain ;
- **écarté** : essayé ou mesuré, sans gain ;
- **documenté** : limite gardée, avec son critère.

### 12.1 Constats de l'audit

| # | Statut | Ce qui a été fait | Avant → après | Essais |
|---|---|---|---|---|
| A1 | corrigé, méthode (a) | masse d'une bande de gaz prise à sa température de face : m_f = f_k · (m/α) · ρ(p, T_f)/ρ(p, T̄), T̄ la température du groupe dans la donneuse (son écart de remplissage est gardé) | vitesse parasite au front +0,25 / +7,5 / +14 % (293 → 300, 600, 1 200 K) → u − 1 ≤ 1e-5 m/s, à tout dt ; restent les creux, physiques, de la dilatation par conduction (−9,5e-4 et −4,2e-3 m/s ; prévus −1,0e-3 et −3,6e-3) ; GPU identique | protocoles § 11.1 à 11.3 |
| A2 | corrigé comme proposé | flux de bord décentré : à la sortie la vitesse de la face, à l'entrée la vitesse tangentielle du dehors (0 au bord ouvert, celle de l'entrée sinon) | rangée du bord de sortie à 2 s : 1,0e-2 → 2,6e-8 m/s (3e-12 à 4 s) ; GPU 1,3e-7 | protocole § 11.5 |
| A3 | corrigé | valeur transportée u₀ + ½(1 − ξ) σ, ξ = \|f\|/m, pente MC minmod(2Δ−, ½(Δ− + Δ+), 2Δ+) (van Leer 1977), TVD du second ordre pour ξ ≤ 1 (Sweby 1984) ; écrêtages comptés (`momentum_clamped`) | écrêtages par pas : goutte lancée 2,40 → 1,10, barrage 3,89 → 1,23 ; cavité à Re 100 inchangée (extrema à −2,0 / −2,1 / −2,1 %). Minmod écarté : 0,12 et 1,78 écrêtages, mais plus diffusif (cavité à −2,6 / −3,1 %) | `a_launched_drop_rarely_needs_the_momentum_clamp` |
| A4 | compté | énergie ajoutée par le plancher et nombre de mailles (`energy_floor_*`, colonnes « plancher d'énergie ») | nul dans les 13 expériences recensées | `the_energy_floor_of_the_advection_counts_what_it_adds` |
| A5 | écarté | terme de dilatation de Weymouth & Yue (2010) sur l'α de travail : il dégrade la forme (cet α donne aussi le m/α des donneuses) | tourbillon simple 128² : T = 2, 1,41e-4 → 7,3e-4 (ordre 1,1) ; T = 8, 1,7e-3 → 9,1e-3. Double barrage : asymétrie 1,4e-5 à 0,1 s, 0,41 à 0,7 s après l'impact, chaotique et non un défaut | — |
| A6 | corrigé | normales MYC, « mixed Youngs-centered » (Aulisa et al. 2007 ; `mycs` de Basilisk), CPU et GPU | disque translaté, erreur L1 de forme à 256² : 1,77e-4 → 1,32e-5, ordre ≈ 0,9 → ≈ 2 ; tourbillon simple, T = 2 : 3,05e-3 / 6,72e-4 / 1,41e-4 (32², 64², 128²) | `a_translated_disk_keeps_its_shape_to_second_order`, `the_single_vortex_brings_the_disk_back_with_a_second_order_shape_error` |
| A7 | corrigé | sous un seuil relatif ≈ √ε, forme linéaire de l'aire (CPU et GPU) | erreur relative jusqu'à 1,2e-7 (m = 1e-9) → 1,1e-16 | `area_is_exact_to_rounding_for_normals_near_the_axes` |
| B1 | corrigé (Popinet 2009) | `mp_curvature.rs` et `k_curv` : hauteur retenue si sa colonne contient toute l'interface (bouts plein et vide, fractions monotones) ; sinon ajustement parabolique sur les hauteurs mixtes, sinon moyenne des voisines, sinon ajustement sur les centres des segments ; parois : angle de contact de 90° | erreur max (1/maille) : disque R = 2, 0,386 → 0,117 ; R = 4, 2,7e-2 → 1,2e-2 ; demi-goutte, rangée contre le sol, 8,9e-2 → 7,7e-4 ; surface plane au-dessus d'une bulle sous-maille, 1,27 → 0. Ordre 2 : 4,9e-2, 1,4e-2, 4,9e-3 en relatif à R = 4, 8, 16 | `height_functions_converge_on_a_circle` et trois autres (`mp_curvature.rs`) |
| B2 | corrigé autrement | force capillaire tirée de l'état TRANSPORTÉ, juste avant la projection, et divisée par la même masse volumique de face. Tirée de xⁿ, le couple (x, u) était un Euler explicite, qui amplifie chaque onde capillaire de √(1 + ω²dt²) par pas ; tirée de xⁿ⁺¹, c'est un Euler symplectique, neutre tant que ω dt < 2 | goutte au repos (R = 8 mailles) : courants de 1,1e-3 à 6,8e-2 m/s en 0,43 s, croissants → bornés à 4–9e-3 m/s (Ca ≤ 9e-5) à tout dt, Δp à +0,8 % ; Laplace (R = 12,8 mailles) : 3,656 Pa pour 3,640 (+0,44 %) | `a_resting_drop_keeps_its_spurious_currents_bounded`, `laplace_pressure_of_a_cylindrical_droplet` |
| B3 | corrigé | −⅔ μ ∇·u dans τxx et τyy ; μ des nœuds en moyenne harmonique des viscosités totales, partagée ensuite entre parts explicite et implicite | Couette à deux couches (rapport 10) : 5,0e-2 → 3,9e-5 ΔU (implicite), 2,8e-5 (explicite), GPU 4,8e-5 ; contraintes normales déviatoriques à 4e-12 ; lave dans l'air, \|u\| max 3,63 → 3,06 m/s | `two_sheared_layers_take_the_exact_piecewise_linear_profile`, `the_viscous_normal_stresses_are_deviatoric`, `gpu_shears_two_viscous_layers_like_the_cpu` |
| B4 | corrigé | VISC_EXPLICIT 0,2 → 0,15. Avec le terme de B3, la borne de von Neumann du tenseur complet est 3/16 = 0,1875 (modes irrotationnels, λ = (32/3) ν/dx² ; 0,125 sans ce terme) ; 0,15 garde λ dt ≤ 1,6 | gaz de 10 Pa·s, viscosité tout explicite : à 0,2, 538 m/s en 200 pas ; à 0,19, ×80 en 400 pas ; à 0,18, amorti (le seuil mesuré encadre 0,1875) ; à 0,15, bruit 5e-4 → 1,25e-5 m/s | `a_very_viscous_gas_with_explicit_viscosity_damps_its_noise` |
| C1 | corrigé autrement | Newton inexact : chaque résolution d'un pas vise le résidu absolu `pressure_tol` ‖b₁‖ de la première ; critère de Newton inchangé. Le τ_V = 5e-13 proposé était mal calibré : dans l'eau, le laplacien domine (résidu 8,8e-5 → δp de 0,06 Pa ; gaz : 3,5e-7 → 6,6e-3 Pa), et la résolution de confirmation reste nécessaire | gradient conjugué par pas −22 à −38 % (barrage 18,98 → 11,72 ; clapet 49,20 → 35,52 ; flotteurs 57,18 → 43,63) ; résidu final du même ordre (barrage, médiane 1,5e-12 → 2,4e-12 ; soupape, max 6,1e-11 → 2,1e-10) | suite complète |
| C2 | corrigé | hiérarchie gardée entre les itérations de Newton, seule la diagonale κ/dt refaite (`update_diag`) ; agrégation parallèle par lignes grossières | construction 0,8–1,0 V-cycle → mise à jour 0,19–0,32 V-cycle ; au bit près | `the_parallel_coarsening_and_the_diagonal_update_give_the_same_hierarchy_to_the_bit` |
| C3 | corrigé comme proposé | mailles couvertes par un corps hors du masque du multigrille (trace des corps découplée du masque) | gradient conjugué par pas : vagues 32,68 → 27,88, clapet 56,05 → 49,18, autres scènes à corps −1 à −5 % ; résultats inchangés à la tolérance près | suite complète |
| C4 | compté | pas refaits pour un état invalide et pour le nombre de Courant, séparément (`rollback_state`, `rollback_courant`) | soupape : 25 pas refaits, tous pour le Courant ; moteur à explosion : 2 et 3 | `the_safety_net_counts_why_it_redoes_a_step` |
| C5 | corrigé autrement | fermeture tirée du modèle d'énergie lui-même : C dT = −p dV, dV = −κ_T V dp + β V dT, d'où dT/dp = p ΣVκ_T/(C + p ΣVβ) et κ_eff = ΣVκ_T − ΣVβ dT/dp. Gaz parfait : V/(γp) exact ; Tait : ≈ κ_T, la méthode (b) en est la limite | identité à 2e-16 ; échauffement prévu 1 300 fois trop grand avant ; son dans l'eau 1 487 → 1 482 m/s, celui de ses coefficients de Tait (calés sur la vitesse du son, donc déjà adiabatiques) | `the_closure_compresses_like_the_internal_energy_model` |
| D1 | corrigé comme proposé | borne de Gershgorin par nœud, ds ≤ 0,9 · min C/Σ K_f (mailles isothermes exclues) | cellule d'air dans l'eau, entre 300 et 303 K : 274,50–305,84 K → 300,00–303,00 K | `conduction_keeps_a_lone_air_cell_between_its_neighbours_temperatures` et son miroir GPU |
| D2 | corrigé | coefficient de face en moyenne harmonique de m D (exacte pour deux couches en série, bornée par 2 min(m D)) ; borne par maille ; limiteur et plafond comptés | interdiffusion H₂–N₂ : erreur 3,09e-2 → 1,95e-4, limiteur jamais actif ; flamme de méthane 0,384 → 0,390 m/s | `hydrogen_and_nitrogen_interdiffuse_like_the_two_layer_solution_without_the_limiter` |
| D3 | compté | mailles tronquées (`chem_truncated`), avertissement au journal la première fois, colonne « chimie tronquée » | — | — |
| D4 | corrigé | dissipation Φ = τ : D (≥ 0 avec le tenseur déviatorique de B3) rendue à l'énergie interne, en viscosité explicite et implicite, total `viscous_heat` ; GPU en somme compensée. La dissipation numérique du transport n'est pas rendue | Couette à deux couches : chaleur du milieu τ ΔU à 1e-4 près, 10/11 dans l'eau ; sur tout le canal, 0,869 de la puissance des parois à dt = 1 ms (découpage viscosité implicite / projection, près des bouts), 0,980 à 0,3 ms, 0,9995 à 0,1 ms | `two_sheared_layers_are_heated_by_their_viscous_dissipation` |
| D5 | compté | mailles et énergie créée par les bornes du travail de pression (`pw_clip*`, colonnes « travail de pression borné ») | moteur à explosion : 200 mailles, +297,5 J/m (3e-4 de l'énergie interne) ; soupape : −69,8 J/m (1e-5) ; nul ailleurs | `the_pressure_work_bounds_count_the_energy_they_create` |
| E1 | écarté | TwoSum sur Σ m/ρ : au plus un ulp gagné, dans les mailles mixtes seulement | — | — |
| E2 | fait | toutes les corrections ont leur miroir WGSL, sauf les compteurs (CPU seulement) et les réécritures de coût P2 à P6 (le frottement du GPU reste en Jacobi) | — | `mp_gpu_tests.rs` |
| P1 | corrigé | C1, C2, C3 | — | — |
| P2 | en partie | μ et k recalculés seulement pour la viscosité et la conduction (`refresh_props(with_mu, with_k)`) ; ρ_k(p) de Tait gardé par maille. L'indicateur « sale » n'est pas fait : protocoles, interface et essais écrivent directement dans les champs | propriétés, colonne de sable 320 × 240 : 101,9 → 85,3 ms par pas ; au bit près | empreintes |
| P3 | corrigé autrement | diffusion explicite gardée : 2 sous-pas par appel et 4 appels par pas en moyenne, un Fick implicite ou RKL2 n'avait rien à gagner. Réécrite : facteurs de diffusivité par maille calculés une fois, flux par face sans recalcul | flamme de prémélange 320 × 240, 1 fil : diffusion 497 → 287 ms, pas 1 111 → 869 ms ; au bit près | empreintes |
| P4 | corrigé comme proposé | préconditionneur multigrille par composante (blocs diagonaux u, v ; un balayage rouge-noir avant et après) au lieu de Jacobi | colonne de sable 320 × 240, 1 fil : 81,8 → 12,0 itérations, 621 → 520 ms par pas ; lit fluidisé : 384,8 → 16,5 itérations, 1 314 → 620 ms ; poudre noire, le pire cas : +3 % | suite complète |
| P5 | corrigé comme proposé | `advect_momentum` et `add_forces` en lignes parallèles, puis les boucles qu'ajoutent B2, D4 et N3 (marqueur liquide, forces des faces, chaleur visqueuse) | barrage 320 × 240 à 8 fils : quantité de mouvement 11,5 → 2,9 ms ; poste des forces, après B2, D4 et N3, 12,2 → 7,4 ms ; au bit près | `results_do_not_depend_on_the_number_of_cpu_threads`, empreintes sur 1 et 8 fils |
| P6 | corrigé | tampons persistants du PLIC (`PlicScratch`) et de l'instantané du filet ; `add_forces` laissé (< 1 % d'un pas) | barrage 320 × 240 : PLIC 36 → 30 ms (1 fil), 24 → 13 ms (8 fils) ; instantané 5,1–8,0 → 1,9–3,0 ms ; au bit près | empreintes |
| P7 | écarté | mesuré, ci-dessous | — | — |

**P7, mesure.** Les V-cycles prennent 29 à 53 % de la résolution de pression (rupture de barrage et ébullition, de 80 × 60 à
640 × 480). Leur coût par maille fine et par itération est de 30 à 35 ns sur 1 fil, que la grille tienne dans le cache L2
(80 × 60) ou non (640 × 480), et de 13 à 14 ns sur 8 fils quelle que soit la taille : le V-cycle n'est pas limité par la bande
passante mémoire, et un V-cycle en f32 gagnerait au plus 2 % d'un pas ; il lui faudrait de plus la forme différence de
l'opérateur (N4) : le f64 est gardé.

**Profil, avant → après.** `cpu_profile_benchmark` à 320 × 240 (3 pas de mise en route, 6 pas mesurés), ms par pas,
médiane de 4 passes alternées entre le commit de l'audit (18bd70a) et l'état corrigé (les passes s'écartent de quelques %,
avec des passes isolées jusqu'à 40 % plus lentes, d'où la médiane) :

| Scène | 1 fil | 8 fils |
|---|---|---|
| Rupture de barrage | 213 → 212 (−1 %) | 116 → 107 (−8 %) |
| Ébullition sur plaque chauffante | 252 → 236 (−7 %) | 124 → 101 (−19 %) |
| Flamme de prémélange (méthane–air) | 1 135 → 807 (−29 %) | 474 → 367 (−23 %) |
| Effondrement d'une colonne de sable | 578 → 488 (−16 %) | 287 → 261 (−9 %) |
| Feu de charbon sur grille | 1 661 → 1 110 (−33 %) | 737 → 537 (−27 %) |

Gains : pression −15 à −25 % du poste sur 1 fil (C1 à C3) ; diffusion des espèces −53 % dans la flamme, −32 % dans le feu
(P3, D2) ; forces du feu de charbon et de la colonne de sable −72 et −31 % (frottement préconditionné, P4) ; transport PLIC
−3 à −12 % sur 1 fil, −15 à −37 % sur 8 (P6) ; quantité de mouvement sur 8 fils (P5). Coûts ajoutés : viscosité
déviatorique et harmonique, chaleur visqueuse et pesanteur des interfaces (B3, D4, N3), +11 ms au poste des forces du barrage
et de l'ébullition sur 1 fil, +1 à +2 ms sur 8 ; conduction +15 à +36 % sur 1 fil, car la borne de Gershgorin (D1) est plus
stricte dans les mailles mixtes (8,5 dt κ/dx² sous-pas pour l'air au contact de l'eau, au lieu de 5 ; 4,4 au lieu de 5 dans
l'air seul) et se calcule à chaque appel ; quantité de mouvement +4 ms sur 1 fil (A2, A3). Le poste des propriétés, inchangé
ou plus rapide sur 1 fil, prend 2,6 et 5,3 ms de plus sur 8 fils dans le barrage et la colonne de sable, sans cause trouvée :
aucune boucle séquentielle n'y a été ajoutée.

### 12.2 Constats nouveaux

Faits pendant les corrections, avec la même méthode (mesure, cause, correction comparée).

- **N1 — Corps libres : jacobienne de Newton incohérente** (numérique, moyenne ; **corrigé**).
  - La force du fluide sur un corps est sommée sur les morceaux de son bord (J : 24 à 32 mailles), le volume qu'il déplace passe
    par les faces (F : 57 à 101 mailles), et Σ|J − F| ≈ Σ|J|. Le système couplé prenait F W Fᵀ pour F W Jᵀ : Newton ne
    convergeait que linéairement (facteur 0,06 à 0,15 par itération), souvent au plafond NEWTON_MAX = 4 ; l'écart de fermeture
    restant (résidu final des flotteurs jusqu'à 3,7e-5, 2e-12 sans corps) était repris par f au pas suivant.
  - Correction : la jacobienne exacte, A + (dt/dx²) F W Jᵀ (`BodyLowRank` : F et J des mailles actives, W la mobilité du corps
    dans ses mouvements permis), non symétrique, de rang 3 par corps en plus. GMRES redémarré la résout (60 directions,
    Gram–Schmidt modifié, rotations de Givens ; Saad 2003, § 9.3.2), préconditionné À DROITE par le même V-cycle ou IC(0) : il
    minimise le résidu du système même, celui que suit le gradient conjugué, et garde son critère d'arrêt. Un terme de rang k
    coûte au plus k itérations de plus (polynôme minimal). Sans corps libre, le gradient conjugué reste.
  - Mesures (`free_body_newton_diag`, 1 s), terme symétrique → jacobienne exacte :

    | Scène | Newton par projection | Au plafond | Itérations internes par projection | ‖b‖ final / premier : médiane, max |
    |---|---|---|---|---|
    | Clapet flottant | 3,89 → 2,00 | 100 sur 109 → 0 | 37,0 → 13,7 | 4,1e-5, 1,1e-3 → 2,0e-9, 4,8e-9 |
    | Flotteurs (plaque, disque) | 4,00 → 2,01 | 101 sur 101 → 0 | 44,1 → 15,9 | 2,0e-5, 1,1e-3 → 3,0e-9, 2,4e-8 |
    | Disque lâché dans l'eau (40 pas) | 3,00 → 2,00 | — | 24,7 → 11,5 | — |

    Temps de calcul, machine libre : clapet 0,60 → 0,43 s, flotteurs 1,53 → 1,05 s. Positions des corps à 1 s identiques à
    6 chiffres ; masse ajoutée du disque, pas par pas, au chiffre (0,909 au premier pas, 0,980 au 40e).
  - Méthodes comparées : (a) jacobienne exacte et GMRES, retenue ; (b) force tirée des faces (J = F, l'adjointe, système exactement
    symétrique) : elle s'écarte de la force du bord, d'où un coup de 2,75 mm/s au premier pas d'un corps aussi dense que l'eau et
    un tirant d'eau à −4,5 % (deux essais cassés) ; (c) formule de Woodbury autour du gradient conjugué : 3 résolutions de plus
    par corps et par itération de Newton ; (d) Newton mené plus loin (40 itérations) : 4,50 et 5,13 itérations par projection,
    la convergence reste linéaire.
  - Essais : `newton_converges_in_two_iterations_with_free_bodies` (0,5 s de clapet et de flotteurs : moins de 2,5 itérations
    par projection, aucune au plafond, ‖b‖ final sous 1e-6 du premier) ; diagnostic `free_body_newton_diag`.
- **N2 — Poche de gaz pincée entre les pièces d'un mécanisme** (numérique, moyenne ; **corrigé**).
  - Constat de l'audit, dans le moteur à air comprimé : l'incrément de Newton brut croît (1,2e5 → 4e6 Pa) et bute sur le plafond
    4× de `gas_newton_update` ; p monte jusqu'à 5,5e7 Pa et dt tombe de 1e-3 à 2,4e-7 s.
  - Cause : la place que la projection prévoit de voir prendre aux corps dans une maille, div((1 − A) V) − H/dx² (parts des
    faces, `body_mixture_extra` ; source des recouvrements H, `body_overlap_source`), est linéaire en leurs vitesses et ignore la
    place de la maille. Là où la manivelle, la bielle et le piston, dans des plans différents, se recouvrent dans une maille presque
    couverte, chacun y prend ou rend jusqu'à 4,5e-4 de maille par pas quand leur union n'en change presque pas. Maille (15, 18) :
    place 2,02e-6, prévu −4,47e-4 ; maille (14, 9) : place 2,38e-6, prévu −4,23e-5, source de recouvrement −3,41e-4. La
    projection chassait ce volume, que la maille n'avait pas, par des faces ouvertes à 6e-6 et 7e-6 : 1,0e5 → 1,7e6 Pa en un
    pas, 1,25e7 Pa dans l'autre maille ; jusqu'à 3,1e8 Pa en 1 s.
  - Correction : la borne géométrique exacte. Pendant le pas, les corps ne peuvent prendre à une maille plus que sa place, et
    elle garde sa trace τ = FLUID_TRACE = 1e-6 : taux ≥ −(1 − α_c − τ)/dt (`body_room_rate`). La même borne sert au second
    membre de la projection, au travail de pression et à la place prévue des mailles (`body_planned_room`), qui restent ainsi
    d'accord ; là où la prévision tient dans la maille, rien ne change.
  - Mailles presque fermées (`carry_fluid`) : le volume en trop est celui du fluide à la plus basse des deux pressions, la maille
    et sa receveuse, et la maille prend cette pression. Une poche déjà comprimée par la projection rend ainsi son fluide : évalué
    à sa propre pression, son volume restait sous le double de sa place. Sur 3 s, avec la borne : pas refaits pour un état
    invalide 8 → 1, dt minimal 3,9e-6 → 1,08e-5 s, incréments de Newton plafonnés 67 → 35. Une recherche en largeur de la maille
    ouverte la plus proche, pour une poche au fond d'un recoin, a été essayée : jamais utilisée une fois la borne en place, elle
    a été retirée.
  - Mesures (`crushed_gas_pocket_diag`, moteur à air comprimé, 1 s ; le calcul est chaotique, d'où des grandeurs robustes) :

    | | Sans la borne | Avec |
    |---|---|---|
    | Pas refaits : état invalide, Courant | 30, 4 | 0, 3 |
    | dt minimal | 2,27e-7 s | 1,08e-5 s |
    | p max | 3,09e8 Pa | 4,26e5 Pa |
    | Incréments de Newton plafonnés | 94 | 16 |
    | Pas dont la dernière itération de Newton bouge p de ≥ 1 Pa, dont ≥ 1 kPa | 131, 45 | 79, 6 |
    | Temps de calcul | 26,8 s | 21,8 s |
    | Vilebrequin à 1 s : angle, ω | 7 797,3°, 128,19 rad/s | 7 808,4°, 124,90 rad/s |

    La vitesse moyenne du vilebrequin est la même à 0,14 % près. Les 3 pas refaits qui restent sont des refus de Courant vers
    152°, au jet de l'ouverture de la lumière.
  - Essais : `a_gas_pocket_pinched_between_engine_parts_keeps_a_sane_pressure` (0,15 s ; sans la borne, 3 pas refaits pour un
    état invalide et 3,1e6 Pa ; avec, aucun et 4,3e5 Pa) ; diagnostic `crushed_gas_pocket_diag` (`MP_N2_T` la durée,
    `MP_N2_NOBOUND` sans la borne, `MP_N2_QUIET` le bilan seul).
- **N3 — Pesanteur aux interfaces liquide–gaz** (numérique, élevée pour les ondes de surface ; **corrigé**, CPU et GPU).
  - Dans la rangée d'une interface de pente s, la face horizontale entre deux mailles remplies à ā reçoit la différence de
    pression hydrostatique de leurs colonnes, ½ ρ_l g s dx, quel que soit ā, mais n'a que la masse ρ_l ā dx² : accélération
    g s/(2ā) au lieu de g s.
  - Correction : F_f = ρ_f g + (φ_f − φ̃_f)(ρ_b − ρ_a)/dx, φ = g·x, φ̃_f le potentiel au milieu du segment PLIC. C'est la
    pesanteur « réduite » de Wroniszewski et al. (2014) et de Basilisk (`reduced.h`), gardée ici sur la pression totale. Sans
    interface, la force est inchangée ; une surface plane au repos reste en équilibre discret exact. L'état initial
    (`finalize_init`) et la poussée des clapets (terme gap(ρ_b − ρ_a)) en tiennent compte.
  - Ballottement : énergie mécanique jusqu'à 1,395 E₀ (1,372 avec les normales de Youngs : le défaut précédait A6) → 0,97 à
    1,03 E₀ ; air au-dessus 1,0 → 0,13 m/s ; période 1,1908 s (théorie linéaire 1,1818 s). Eau au repos : 2,1e-11 m/s ;
    surface plane au milieu d'une rangée : 2,4e-11 m/s. Δp entre centres à l'initialisation 73,5 → 97,92 Pa = ρ_w g dx. Clapet
    fermé sous une surface libre : 24,4 Pa de poussée parasite au repos → 0, |u| 1,6e-11 m/s.
  - Essais : `sloshing_frequency_matches_linear_wave_theory`, `a_flat_free_surface_inside_a_cell_row_stays_at_rest`,
    `a_closed_valve_under_a_free_surface_stays_closed_at_rest`, `gpu_sloshes_like_the_cpu_and_keeps_its_energy`.
- **N4 — GPU : opérateur de pression en f32 sous forme diagonale** (numérique, moyenne ; **corrigé**).
  - `apply_a` (`mg.wgsl`) calculait d x_c − Σ a x_nb, avec la diagonale d = s + Σ a stockée en f32 (s = κ/dt, a = dt/(ρ dx²)).
    L'arrondi de d déplace la plus petite valeur propre, ≈ s dans une région fermée, de ≈ 16 a u (u = 6e-8) : 2 κ_A u en
    relatif, κ_A ≈ 8 c² dt²/dx² le conditionnement.
  - Eau, dx = 1 mm, dt = 1 ms : κ_A ≈ 1,8e7, 2 κ_A u ≈ 2 : l'opérateur peut devenir indéfini.
  - Seules les régions FERMÉES et toutes liquides sont exposées : le gaz (κ 1e4 fois plus grand) ou un bord ouvert relèvent la
    plus petite valeur propre. Borne du pire cas : 2 κ_A u ≤ 1, soit c dt/dx ≤ ≈ 1 000 (eau à dx = 1 mm : dt ≤ 0,69 ms).
  - Mesure (`gpu_closed_water_box_trace`, eau seule 6 × 60, fermée, pas maximal fixé par `MP_DTMAX`) : au pas par défaut,
    1,26 ms (c dt/dx ≈ 1 870, 2 κ_A u ≈ 3,3), le GPU divergeait en une dizaine de pas (Newton au plafond, p jusqu'à 4e12 Pa,
    masse d'eau +28 % par les cavités comblées) ; à 1 ms (c dt/dx ≈ 1 480, 2 κ_A u ≈ 2,1), 0,5, 0,3, 0,2 et 0,1 ms, 2 s ou
    3 000 pas sans dérive. Le seuil, entre 2 κ_A u = 2,1 et 3,3, est au-dessus de la borne, comme attendu d'arrondis qui ne
    s'ajoutent pas tous dans le même sens. Le CPU (u = 1,1e-16) n'en approche pas.
  - Correction : forme différence partout, (A x)_c = s x_c + Σ a (x_c − x_nb). La case de la diagonale ne garde que s (κ/dt,
    couplages de Dirichlet et des bords ouverts), à tous les niveaux du multigrille (`k_stencil`, `k_sk_stencil`, agrégation :
    s grossier = Σ s fins), et d = s + Σ a n'est formée qu'à l'usage, dans le lisseur (`mg_diag`). L'erreur d'arrondi de A x
    est alors relative à chacun de ses termes, ≈ u (s |x_c| + Σ a |x_c − x_nb|) : un mode presque constant, celui de la plus
    petite valeur propre, ne perd plus s dans l'arrondi de d. Le V-cycle en f32 n'étant pas exactement symétrique, le gradient
    conjugué est flexible, FCG(1) (Notay 2000) : α = p·r / p·Ap, β = −z·Ap_préc / p·Ap_préc au lieu de r·z / r·z_préc, avec
    autant de réductions par itération.
  - Méthodes comparées : (a) forme différence et FCG(1), retenue ; (b) pas borné à c dt/dx ≤ 1 000 dans les régions fermées
    toutes liquides : il fallait les reconnaître, et le pas de l'eau tombait sous 0,7 ms à dx = 1 mm ; (c) diagonale en double
    f32 (hi + lo) : l'arrondi de Σ a x_nb resterait ; (d) f64 : non portable en WGSL.
  - Mesures (même boîte) :

    | Pas | Forme diagonale | Forme différence et FCG(1) |
    |---|---|---|
    | Par défaut | 1,26 ms : diverge | 5,05 ms (c dt/dx ≈ 7 500) : 350 pas en 1,8 s, masse au chiffre (0,3593535), p max 102 007 → 101 962 Pa, \|u\| ≤ 4,2e-7 m/s ; 59 itérations de gradient conjugué par pas, 15 au plus par résolution |
    | 1 ms | stable : 106 à 122 itérations par pas, 33 à 35 au plus ; 1 132 à 1 180 lancements | stable : 50 à 54, 14 à 15 ; 604 à 724 lancements |

    4 itérations de Newton par pas, avant comme après.
  - Essais : `gpu_keeps_a_closed_box_of_water_at_rest_at_large_steps` (100 pas, plus de 0,2 s : masse à 1e-5 près, p à 500 Pa,
    |u| sous 1e-5 m/s) ; toute la suite GPU, aux mêmes tolérances.
- **N5 — GPU : quantification de la pression f32** (numérique, moyenne dans les gaz ; **corrigé**).
  - p est stockée en f32 relativement à une référence p_ref ; le gradient d'une face donne un bruit de vitesse
    δu = dt · ulp(p − p_ref)/(ρ dx), grand dans un gaz loin de p_ref (sous une colonne d'eau, par exemple).
  - Correction : p_ref recentrée à la fin de chaque pas accepté sur le centre pondéré qui minimise max |p − p_ref|/ρ (8 classes
    de masse volumique de rapport 4, poids 2^(4−2b)) ; seulement si le gain dépasse un tiers (f₀ > 1,5 f_opt + w_max) ;
    déplacement borné à ±p_ref/2, pour que la soustraction p − p_ref reste exacte (lemme de Sterbenz) ; pressions des bords
    ouverts absolues, envoyées en hi + lo ; un pas refusé ne recentre pas.
  - Lit de sable 6 × 70 sous l'air (dx = 1 mm, dt = 5 ms, p de 101 325 à 101 999 Pa), écart au CPU après un pas :

    | p_ref (Pa) | écart de T (K) | écart de v (m/s) |
    |---|---|---|
    | 101 325 | 5,1e-5 | 3,3e-5 |
    | 101 335 | 2,4e-3 | 3,0e-4 |
    | 101 425 | 1,9e-2 | 2,2e-3 |
    | 101 662 (milieu des extrêmes) | 9,8e-3 | 1,5e-3 |
    | 101 900 | 1,6e-1 | 1,4e-2 |
    | 101 325,67 (centre pondéré) | 4,5e-4 | 4,0e-5 |

  - Poiseuille dans l'air sur le GPU : écart au profil 0,0054 → 0,0040 U, celui du CPU.
  - Méthodes comparées : (A) centre pondéré, retenu ; (B) pression double-float hi + lo, indépendante de la référence, mais toutes
    les différences et écritures de p à reprendre, et sensible aux réassociations du compilateur ; (C) pression de perturbation
    p − p̄(x, y) (atmosphère au repos) ; (D) f64, non portable en WGSL.
- **N6 — Bords ouverts : traction tangentielle nulle** (numérique, moyenne ; **corrigé**, CPU et GPU).
  - τxy = 0 aux nœuds d'un bord ouvert est la condition sans traction, qui n'est pas transparente pour un cisaillement. Couette
    ouvert (μ = 0,5 Pa·s) : vitesse de la rangée du bout à 15 % de U du profil, |v| jusqu'à 16 % de U, gradient de pression
    parasite de 1 400 Pa/m (2,1e4 à μ = 20 Pa·s).
  - Correction : partie tangentielle de la condition « do-nothing » (Heywood, Rannacher & Turek 1996), ∂u_t/∂n = 0 :
    τxy = μ ∂u/∂y sur un côté gauche ou droit, μ ∂v/∂x en bas ou en haut, tirées des faces du bord. C'est une donnée de bord :
    au second membre seulement de la viscosité implicite, sans dissipation comptée (son travail sort par le bord), pour les
    fluides seulement (les grains gardent la traction nulle). Les entrées, murs à vitesse imposée, sont inchangées.
  - Méthodes comparées : (0) traction nulle (avant) : force ±τ/dx sur la rangée du bord ; (a) do-nothing tangentiel, retenu ;
    (b) τ prolongé à gradient nul : exact aussi pour un écoulement parallèle, mais non local ; (c) forme variationnelle : elle ne
    forcerait que les faces du bord.
  - Couette ouvert : rangée de sortie 0,152 → 2,86e-3 U (milieu : 2,87e-3), |v| 0,162 → 4,9e-6 U (μ = 0,5, explicite) ;
    0,151 → 7,24e-5 U (μ = 20, implicite) ; GPU au même chiffre. Reste, du côté de l'entrée, le déficit de Bernoulli ½ ρ U²
    (1,25 Pa prévu, −1,04 à −1,10 Pa mesurés), voulu : un bord ouvert est un réservoir au repos.
  - Reste aussi : la face u du bord ne reçoit pas de force visqueuse, d'où un décalage de pression d'une demi-maille, en
    O(dx/L), dans un Poiseuille.
  - Essais : `a_couette_flow_leaves_through_an_open_end_without_spurious_shear` (sorties horizontale et verticale, viscosité
    explicite et implicite), `gpu_lets_a_couette_flow_leave_through_an_open_end_like_the_cpu`.
- **N7 — GPU : écarts au CPU trouvés en chemin** (informatique ; **corrigés**).
  - Pilote AMD (Radeon intégrée, 32.0.21030, Vulkan) : `min(abs(f)/m, 1.0)` sous `if (m > 0.0)` perdait la valeur absolue (ou la
    négation de `-f`), d'où le facteur ½(1 + |f|/m) pour f < 0 dans le transport de la quantité de mouvement (A3). Écrit
    ½ max(m − |f|, 0)/m, |f| pris dans la branche de l'appelant : cavité entraînée, écart d'un pas au CPU 3,77e-4 → 1,9e-7 m/s,
    extrema au chiffre du CPU (−0,2098, +0,1758, −0,2484).
  - Newton non convergé accepté (budget de 3 itérations contre 4 sur le CPU) : le pas est refait jusqu'à NEWTON_MAX = 4 (poudre
    noire : écart de T d'un pas au CPU 0,417 K → sous les 0,05 K de `gpu_burns_gunpowder_like_the_cpu`).
  - `k_red_dt` appliquait la borne de la viscosité explicite sans viscosité : condition F_VISC.
  - Petites sources de chaleur absorbées par l'arrondi f32 de l'énergie (chaleurs visqueuse et de frottement) : somme compensée
    (huile cisaillée : 0,0013 → 0,988 de la chaleur du CPU).
- **N8 — Rendu de la vorticité** (informatique ; **corrigé**). Plancher absolu de l'échelle à 1e-9 : une flamme plane montrait
  sa vorticité d'arrondi (5,9e-11 m/s par maille en f64) à 6 % de l'échelle. Plancher relatif, 1e-6 |u|max par maille (CPU et
  GPU).

## Références

- R. Abgrall, *How to prevent pressure oscillations in multicomponent flow calculations: a quasi conservative approach*, J. Comput.
  Phys. 125 (1996).
- S. Afkhami, M. Bussmann, *Height functions for applying contact angles to 2D VOF simulations*, Int. J. Numer. Meth. Fluids 57
  (2008).
- E. Aulisa et al., *Interface reconstruction with least-squares fit and split advection in three-dimensional Cartesian
  geometry*, J. Comput. Phys. 225 (2007).
- S. J. Cummins, M. M. Francois, D. B. Kothe, *Estimating curvature from volume fractions*, Comput. Struct. 83 (2005).
- M. M. Francois et al., *A balanced-force algorithm for continuous and sharp interfacial surface tension models within a volume
  tracking framework*, J. Comput. Phys. 213 (2006).
- J. G. Heywood, R. Rannacher, S. Turek, *Artificial boundaries and flux and pressure conditions for the incompressible
  Navier–Stokes equations*, Int. J. Numer. Meth. Fluids 22 (1996).
- E. Johnsen, T. Colonius, *Implementation of WENO schemes in compressible multicomponent flow problems*, J. Comput. Phys. 219
  (2006).
- O. Le Métayer, R. Saurel, *The Noble-Abel Stiffened-Gas equation of state*, Phys. Fluids 28 (2016).
- A. McAdams, E. Sifakis, J. Teran, *A parallel multigrid Poisson solver for fluids simulation on large grids*, SCA (2010).
- C. D. Meyer, D. S. Balsara, T. D. Aslam, *A stabilized Runge–Kutta–Legendre method for explicit super-time-stepping of
  parabolic and mixed equations*, J. Comput. Phys. 257 (2014).
- Y. Notay, *Flexible conjugate gradients*, SIAM J. Sci. Comput. 22 (2000).
- M. Owkes, O. Desjardins, *A computational framework for conservative, three-dimensional, unsplit, geometric transport with
  application to the volume-of-fluid (VOF) method*, J. Comput. Phys. 270 (2014).
- J. E. Pilliod, E. G. Puckett, *Second-order accurate volume-of-fluid algorithms for tracking material interfaces*, J. Comput.
  Phys. 199 (2004).
- S. Popinet, *An accurate adaptive solver for surface-tension-driven interfacial flows*, J. Comput. Phys. 228 (2009).
- S. Popinet et al., *Basilisk* (basilisk.fr) : `myc2d.h` (normales MYC), `reduced.h` (pesanteur réduite).
- Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2e éd., SIAM (2003).
- R. Scardovelli, S. Zaleski, *Analytical relations connecting linear interfaces and volume fractions in rectangular grids*,
  J. Comput. Phys. 164 (2000).
- P. H. Sterbenz, *Floating-Point Computation*, Prentice-Hall (1974).
- P. K. Sweby, *High resolution schemes using flux limiters for hyperbolic conservation laws*, SIAM J. Numer. Anal. 21 (1984).
- G. Tryggvason, R. Scardovelli, S. Zaleski, *Direct Numerical Simulations of Gas–Liquid Multiphase Flows*, Cambridge (2011).
- B. van Leer, *Towards the ultimate conservative difference scheme. IV. A new approach to numerical convection*, J. Comput.
  Phys. 23 (1977).
- G. D. Weymouth, D. K.-P. Yue, *Conservative volume-of-fluid method for free-surface simulations on Cartesian grids*, J. Comput.
  Phys. 229 (2010).
- P. A. Wroniszewski, J. C. G. Verschaeve, G. K. Pedersen, *Benchmarking of Navier–Stokes codes for free surface simulations by
  means of a solitary wave*, Coastal Eng. 91 (2014).
