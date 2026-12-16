# Mesures — la simulation face aux valeurs de référence

Ce que vaut le simulateur, chiffres à l'appui : chaque ligne compare une grandeur calculée à une valeur de référence (solution
exacte, corrélation, expérience publiée, bilan). Les chiffres viennent des essais de `cargo test --release` (solveur multiphasique
CPU f64, sauf mention), dont le nom est donné quand il aide à les refaire ; le détail est dans MULTIPHASE.md, GRANULAIRE.md et
SOLID.md. Mis à jour le 2026-12-16 (tube de Sod : masse de face unique).

Légende de la colonne « Écart » : **exact** = au chiffre imprimé ou à l'arrondi près ; un pourcentage = écart relatif à la
référence ; « sous-résolu » = résultat connu pour dépendre de la maille (voir la colonne « Conditions »).

## 1. Fluide au repos, ondes, interfaces

| Grandeur                                                           | Simulé                              | Référence                                                          | Écart         | Conditions                                                                                          |
|--------------------------------------------------------------------|-------------------------------------|--------------------------------------------------------------------|---------------|-----------------------------------------------------------------------------------------------------|
| Courants parasites d'une cuve d'eau au repos | 2e-11 m/s | 0 | — | hydrostatique ; pression au fond exacte ; surface libre au milieu d'une rangée de mailles : 2.4e-11 m/s (`a_flat_free_surface_inside_a_cell_row_stays_at_rest`) |
| Poussée de l'eau sur un bloc de mailles solides immergé (6 × 4 cm) | 23.5017 N/m vers le haut, 0 de côté | Archimède ρ g A : 23.5017 N/m                                      | exact         | mesure `force y sur <zone>`                                                                         |
| Poussée de 10 cm d'eau sur un muret de mailles solides             | 48.921 N/m                          | ½ (ρ_eau − ρ_air) g H² : 48.903 N/m                                | +0.04 %       | mesure `force x sur <zone>`                                                                         |
| Air au repos dans une cuve aux côtés ouverts                       | 7.6e-8 m/s après 5 s                | 0                                                                  | —             | 60 × 40, maille 1 cm ; avant la colonne compressible du bord : 4 mm/s, croissant sans fin           |
| Montée de pression d'une eau confinée chauffée                     | Δp = β/κ ΔT                         | β/κ ΔT (dilatation / compressibilité)                              | 0.25 %        | boîte fermée pleine d'eau                                                                           |
| Période du ballottement d'une surface libre | 1.1908 s ; énergie mécanique entre 0.97 et 1.03 E₀ | 2π / √(g k tanh(k h)) = 1.1818 s | +0.8 % | mode fondamental ; air au-dessus ≤ 0.13 m/s ; CPU et GPU (avant la pesanteur des interfaces du 2026-12-10 : énergie jusqu'à +40 %, air à 1 m/s ; `sloshing_frequency_matches_linear_wave_theory`) |
| Saut de pression d'une goutte (Laplace) | 3.656 Pa | σ / R = 3.640 Pa | +0.44 % | goutte de 2 cm de rayon (12.8 mailles), 120 pas ; goutte de 8 mailles : +0.84 %, courants parasites bornés à Ca < 1e-4 (`a_resting_drop_keeps_its_spurious_currents_bounded` ; ils croissaient sans fin avant le 2026-12-10) |
| Courbure d'un cercle (fonctions de hauteur) | erreur relative 4.9e-2, 1.4e-2, 4.9e-3 | 1/R | ordre 2 | rayons de 4, 8 et 16 mailles (`height_functions_converge_on_a_circle`) ; demi-goutte posée sur un sol solide, à 90° : 7.7e-4 /maille contre le sol |
| Forme d'un disque translaté (VOF PLIC) | erreur L1 1.32e-5 à 256 × 256 | forme initiale | ordre ≈ 2 | normales MYC (Youngs, avant le 2026-12-10 : 1.77e-4, ordre 0.9) ; masse à 4e-14 (`a_translated_disk_keeps_its_shape_to_second_order`) |
| Disque étiré par un tourbillon puis ramené (T = 2) | erreur L1 3.05e-3, 6.72e-4, 1.41e-4 | forme initiale | ordre ≈ 2 | 32², 64², 128² (`the_single_vortex_brings_the_disk_back_with_a_second_order_shape_error`) |
| Pression de l'eau d'un barrage qui frappe la paroi                 | 1.010–1.132 bar                     | 1.1–1.4 bar (mesures de cette taille : 0.1–0.4 bar de surpression) | dans la plage | barrage 74 × 120, jusqu'à 0.8 s ; aucune vapeur (avant la correction de fermeture : jusqu'à 93 bar) |
| Front d'un barrage qui s'effondre (Martin & Moyce 1952) : vitesse en fin de course | dZ/dT = 1.32 entre Z = 2 et 4 | 1.33 (expérience) | −1 % | colonne a × 2a, a = 2¼ po, fond sec, dans l'air ; Z = front / a, T = t √(2g/a) ; 1.32 de a/12 à a/48 ; `experiences/martin_moyce.exp`, `a_dam_break_front_runs_like_martin_and_moyce_…` |
| Front de ce barrage : instant de passage                            | 0.14 à 0.23 plus tôt en T (+5 à +15 % en Z) | série de Martin & Moyce, a = 2¼ po | avance connue | sauf au premier point (T = 0.41 : 0.08 plus tard) ; même avance de a/12 à a/48 (à 0.06 près) : celle que les calculs ont sur cette expérience (ouverture de la vanne, frottement du fond). Série reprise des validations qui la citent, pas relue sur le scan du tableau 2 |
| Point de fonctionnement d'un ventilateur (Δp₀ = 20 Pa, U = 2 m/s) dans une gaine ouverte, contre +10, 0, −10 Pa en aval | u = 0.9461, 1.8040, 2.5948 m/s | ½ ρ u² + Δp₀ u/U = Δp₀ − p_aval : 0.9461, 1.8040, 2.5947 | 1e-4 | gaine d'air 40 × 4 mailles ; saut à travers le ventilateur sur sa courbe à 0.002 Pa près ; aval fermé : débit nul, saut 20.0014 Pa ; CPU et GPU au même chiffre ; `a_fan_sets_its_pressure_jump_…` |
| Gaine fermée de murs, un évent à chaque bout, même ventilateur | u = 1.8030 m/s ; entrée à −1.9636 Pa | 1.8041 m/s (bords ouverts) ; −½ ρ u² = −1.9571 Pa | −0.06 % ; +0.3 % | l'advection de la quantité de mouvement aux faces d'un évent comptait une perte de plus (1.25 ½ ρ u² à l'entrée, u = 1.765 m/s) : elle ne les touche plus, comme au bord ouvert ; CPU et GPU au même chiffre ; `vents_at_both_ends_of_a_duct_…` |
| Air et eau au repos sous des évents à trois hauteurs (cuve fermée, eau au fond) | 4e-8 m/s après 1 s | 0 | exact | évents à la pression du dehors à leur hauteur, celle de l'air au repos ; GPU (f32) : 8e-5 m/s, le bruit des arrondis sans évent (2e-4) ; `air_and_water_at_rest_stay_at_rest_…` |
| Tirage d'une cheminée : colonne d'air de 12 × 60 cm, chauffée à 400 K dans le bas, évents en bas et en haut | ½ ρ_a u_e² + ρ_a u_e (u_s − u_e) = 0.6197 Pa (u_e = 0.918, u_s = 1.020 m/s) | tirage g ∫ (ρ_a − ρ) dz = 0.6224 Pa | −0.4 % | régime établi en 2 s : pression dynamique de l'entrée et accélération de l'air qui se dilate, l'air chaud sort en jet ; CPU et GPU au même chiffre ; `a_chimney_draws_as_much_as_its_draft`, `experiences/cheminee.exp` |
| Erreur de remplissage de l'eau pure (barrage)                      | ≤ 0.28 %                            | 0                                                                  | —             | même calcul                                                                                         |
| Onde sonore stationnaire (mode 1, tube d'air fermé de 1 m, 100 mailles) : amplitude gardée par période | 0.9902, 0.9060, 0.3900 à c dt/dx = 0.1, 1, 10 | Euler implicite (1 + a²)^(−π/a), a = ω dt : 0.9902, 0.9061, 0.3902 | 4 chiffres | le schéma est un Euler implicite pour le son ; fréquence 171.510 Hz à c dt/dx = 1 (grille : 171.564) ; énergie totale à 1e-15 (`acoustic_standing_wave_probe`, FORLATER.md) |
| Tube à choc de Sod (1 bar / 0.1 bar), plateau de pression et choc | plateau à 2e-5 près ; choc à 0.7781 m | solution exacte du problème de Riemann : 30316 Pa, choc à 0.7782 m (505.7 m/s) | 1e-4 (ρ derrière le choc) ; choc à une maille | 400 mailles, (\|u\| + c) dt/dx = 0.5 ; quantité de mouvement à 7e-16, masse à 1e-14, énergie à 3e-16. Avant la masse de face unique (S1, 2026-12-16) : plateau −0.73 %, choc 1.1 % trop rapide, quantité de mouvement +0.7 %, sans converger en raffinant (`a_shock_tube_conserves_momentum_and_energy_and_matches_the_exact_solution`, BUGFIXES.md § 2) |
| Masse d'eau d'un barrage, d'une éclaboussure                       | conservée                           | —                                                                  | exact         |                                                                                                     |

### Viscosité contre les parois (parois adhérentes et mobiles des bords)

| Grandeur                                                        | Simulé                                               | Référence                                                                                       | Écart       | Conditions                                                                                                                                                                            |
|-----------------------------------------------------------------|------------------------------------------------------|-------------------------------------------------------------------------------------------------|-------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Profil d'un canal fermé dont le couvercle glisse à U            | U (3η² − 2η) à 0.7 % de U près (0.15 % à 20 mailles) | U (3η² − 2η), débit nul, η = y/H                                                                | 0.7 % de U  | air, 10 mailles dans la hauteur ; de même pour un gaz très visqueux en viscosité implicite, pas 80 fois la borne explicite, CPU et GPU (`a_moving_wall_drags_a_very_viscous_fluid_…`) |
| Profil de Poiseuille entre deux parois adhérentes               | 1.496 U au milieu, tout le profil à 0.4 % de U       | 6 U η (1 − η) : 1.5 U au milieu                                                                 | 0.4 % de U  | air entré à U = 5 cm/s, Re = 33, 20 mailles dans la hauteur, à 3.5 cm de l'entrée                                                                                                     |
| Cavité entraînée à Re = 100 : extrema des vitesses sur les axes | u_min −0.2098 U, v_max +0.1758 U, v_min −0.2484 U    | solutions fines −0.2140, +0.1796, −0.2538 (Ghia, Ghia et Shin 1982 : −0.2109, +0.1753, −0.2453) | 2.0 à 2.1 % | 40 × 40 mailles, CPU et GPU au même chiffre ; 80 × 80 (avant le 2026-12-10) : −0.2130, +0.1787, −0.2520 (0.5 à 0.7 %, ordre 2) ; `experiences/cavite.exp`                                                   |
| Couette à deux couches (eau, huile 10 fois plus visqueuse) sous un couvercle mobile | profil linéaire par morceaux à 3.9e-5 ΔU (viscosité implicite), 2.8e-5 (explicite) ; GPU 4.8e-5 | contrainte continue à l'interface | exact | viscosité des nœuds en moyenne harmonique (en arithmétique, avant le 2026-12-10 : 5e-2) ; `two_sheared_layers_take_the_exact_piecewise_linear_profile` |
| Chaleur de la dissipation visqueuse de ce Couette | τ ΔU au milieu, à 1e-4 près ; 10/11 dans l'eau | τ ΔU ; part τ²/μ par couche | exact | sur tout le canal, puissance des parois rendue à 0.9995 à dt = 0.1 ms, 0.869 à 1 ms (découpage viscosité implicite / projection, près des bouts) ; `two_sheared_layers_are_heated_by_their_viscous_dissipation` |
| Couette qui sort par un bord ouvert | rangée de sortie à 2.86e-3 U du profil (milieu : 2.87e-3) ; \|v\| 4.9e-6 U | profil linéaire | comme au milieu | μ = 0.5 Pa·s, viscosité explicite ; μ = 20 Pa·s implicite : 7.2e-5 U ; sorties horizontale et verticale, CPU et GPU (traction nulle au bord, avant le 2026-12-10 : 15 % de U) ; `a_couette_flow_leaves_through_an_open_end_without_spurious_shear` |

### Viscosité contre les solides (surfaces adhérentes des mailles solides, solides lisses)

| Grandeur | Simulé | Référence | Écart | Conditions |
|---|---|---|---|---|
| Profil de Poiseuille entre deux rangées de mailles solides adhérentes | tout le profil à 0.40 % de U (GPU : 0.40 %) | 6 U η (1 − η) | 0.4 % de U | air, Re = 33, 20 mailles dans la hauteur |
| Frottement de cet écoulement sur 2 cm de paroi (mesure `force x sur <zone>`) | 1.0813e-5 N/m | 6 μ U / H × 2 cm : 1.0860e-5 N/m | −0.4 % | même calcul |
| Profil d'un canal fermé sous un tapis (rangée solide qui glisse à U) | U (3η² − 2η) à 0.7 % de U | U (3η² − 2η) | 0.7 % de U | air, 10 mailles dans la hauteur ; de même en viscosité implicite, CPU et GPU |
| Traînée d'un cylindre à Re = 20 (mesure `force x sur <zone>`) | lisse : C_D 2.302 à 10 mailles par diamètre, 2.189 à 20 ; en escalier adhérent : 2.262, 2.247 | 2.05 en milieu libre (Dennis & Chang 1970, Fornberg 1980) ; ≈ 2.09 dans ce canal | lisse +10 %, puis +5 % ; escalier +8 %, presque sans changer en raffinant | domaine de 30 × 15 diamètres, à 5 s ; le confinement compte pour 2 % (40 diamètres de haut au lieu de 15) ; `smooth_cylinder_drag_diag`. Avant la correction de la mesure (contrainte visqueuse normale, BUGFIXES.md) : 1.91 en escalier |
| Force mesurée sur un obstacle face au bilan de quantité de mouvement d'une boîte qui l'entoure | cylindre à Re = 20 en escalier : 2.256 pour 2.231 ; lisse : à 1–3 % | égalité | 1 à 3 % | 10 et 20 mailles par diamètre ; `the_force_on_a_solid_is_the_drag_its_wake_shows` (au bout de 5 s, à 5 % près) |
| Profil d'un canal fermé au-dessus d'une paroi qui coupe ses mailles en leur milieu | lisse : à 1.85 % de U ; en escalier : 4.6 % | U (3η² − 2η) entre la VRAIE paroi et le couvercle | 1.85 % de U | air, couvercle qui glisse à U = 5 cm/s, paroi immobile à y = 1.25 mm, mailles de 0.5 mm (en escalier, elle est à 1.5 mm) ; `a_wall_that_cuts_through_cells_keeps_its_true_place_when_smooth` |
| Même canal, fermé en haut par un tapis lisse (5 cm/s) qui coupe lui aussi ses mailles | lisse : à 4.75 % de U ; en escalier : 8.55 % | U (3η² − 2η) | 4.75 % de U | la rangée coupée sous le tapis porte sa vitesse sur toute la hauteur de sa maille (TODO.md) |
| Allée de Kármán derrière un cylindre à Re = 100 : nombre de Strouhal | lisse : 0.168 ; C_L ± 0.33, C_D moyen 1.66 ; en escalier adhérent : 0.175 ; ± 0.22, 1.36 | 0.164 (Williamson 1989) ; en milieu libre, C_L ≈ ± 0.33, C_D ≈ 1.33 | lisse +2.4 % ; escalier +6.7 % | 10 mailles par diamètre, canal de 10 diamètres de haut (le confinement relève la traînée) ; `experiences/karman.exp` (lisse) |

## 2. Chaleur et changements d'état

| Grandeur                                      | Simulé                                               | Référence                                                        | Écart          | Conditions                                                      |
|-----------------------------------------------|------------------------------------------------------|------------------------------------------------------------------|----------------|-----------------------------------------------------------------|
| Énergie d'une ébullition en boîte fermée      | bilan                                                | L Δm                                                             | 0.4 %          | masse conservée à 1e-14                                         |
| Front de température advecté à pression constante (air, 293 → 600 et 1200 K) | vitesse 1 m/s à 1e-5 près | 1 m/s | exact | masse des bandes de gaz prise à leur température de face (avant le 2026-12-10 : +7.5 et +14 %, sans convergence en dt) ; restent les creux, physiques, de la dilatation par conduction (−9.5e-4 et −4.2e-3 m/s) ; protocoles d'AUDIT.md § 11 |
| Cellule d'air isolée dans l'eau, voisines à 300 et 303 K | entre 300.00 et 303.00 K | principe du maximum | exact | borne des sous-pas de Gershgorin par nœud (avant le 2026-12-10 : 274.5 à 305.8 K) ; CPU et GPU |
| Cavitation                                    | p relâchée à p_sat, volume de vapeur = volume retiré | —                                                                | exact          |                                                                 |
| Pression de vapeur saturante                  | Clausius–Clapeyron / Kirchhoff                       | tables (20–150 °C)                                               | ±4 %           |                                                                 |
| Fraction gelée d'une eau à −10 °C             | 12.5498 %                                            | c ΔT / L_f                                                       | exact          | méthode enthalpique                                             |
| Croissance de la glace sur une paroi à −10 °C | épaisseur(t)                                         | solution exacte de Stefan                                        | 0.2 %          | GPU : 0.007 % sur 5 s                                           |
| Eau surfondue à −8 °C qui gèle sur un germe   | 10.04 % gelés                                        | c ΔT / L_f                                                       | exact          |                                                                 |
| Front de dendrites dans un canal à −10 °C     | 7.82 cm/s                                            | 7.94 cm/s (loi imposée v = 1 mm/s × ΔT^1.9 ; mesures : 7.7 cm/s) | −1.5 %         | la dilatation du gel pousse un peu d'eau à 0 °C devant le front |
| Eau chauffée par un chauffe-fluide (1 MW/m³, cuve ouverte) | 0.23933 K/s (GPU 0.23934) | P / (ρ c_p) = 0.23932 K/s | exact | énergie apportée P × aire × durée à 1e-9 près ; `a_fluid_heater_gives_its_power_to_the_fluid` |
| Seuil de Rayleigh–Bénard à flux imposé par le fond, plaque isotherme en haut, parois adhérentes | Ra_c = 1301.3 (GPU 1301.5) | 1295.8 (Sparrow, Goldstein & Jonsson 1964) | +0.4 % | couche d'air de 20 mailles sous une plaque d'acier, chauffe-fluide dans la rangée du bas, Ra = g β q H⁴ / (k ν κ) ; zéro du taux de croissance d'un rouleau (a ≈ 2.5), −0.029 /s à Ra = 1200, +0.028 /s à 1400 ; conduction : pente q/k à 0.1 % près ; `a_layer_heated_from_below_…` |
| Couche d'huile chaude dans l'air              | équilibre en ~4 s                                    | —                                                                | énergie à 1e-6 | une température par groupe de phases                            |

## 3. Combustion

| Grandeur                                                     | Simulé                             | Référence                                       | Écart                  | Conditions                                                     |
|--------------------------------------------------------------|------------------------------------|-------------------------------------------------|------------------------|----------------------------------------------------------------|
| Vitesse de flamme CH4–air stœchiométrique | 0.382 m/s | 0.36–0.40 m/s (mesures ; cible du calage 0.38) | dans la plage | flamme épaissie, quelle que soit la maille ; A recalé le 2026-12-11 avec la conductivité de Sutherland de la vapeur d'eau (0.439 m/s sans recalage, 0.390 avant) |
| Température des gaz brûlés de cette flamme | 2232 K | 2226 K (adiabatique) | +0.4 % | sans radicaux, les flammes réelles sont ~50–90 K plus froides |
| Interdiffusion H₂–N₂ de deux couches | écart de Y au plus 1.95e-4 | solution exacte à deux couches | exact | limiteur jamais actif (avant le 2026-12-10 : 3.1e-2, limiteur actif) ; `hydrogen_and_nitrogen_interdiffuse_like_the_two_layer_solution_without_the_limiter` |
| Chaleur dégagée par la flamme de prémélange au dt par défaut | 252                                | 270.5 (à dt ≤ 5e-6)                             | −7 %                   | 64 × 12, dx = 1 mm, 0.02 s (convergence en temps du 1er ordre) |
| Jet de méthane à l'air libre                                 | 2.2e5 W/m                          | 2.0e5 W/m (combustion complète du méthane émis) | +10 %                  | 3 s, mailles de 6 mm (de même à 4 mm)                          |
| Chaleur d'explosion de la poudre noire                       | 3.02 MJ/kg                         | 3.04 MJ/kg (Noble & Abel)                       | −0.7 %                 | 75/15/10, 42 % de gaz                                          |
| Poudre noire en vase clos                                    | 2846.6 K, 32.49 bar                | état isochore attendu                           | exact (énergie à 1e-9) |                                                                |
| Vitesse de combustion des grains                             | r = 1.1 cm/s (p / 1 atm)^0.15      | loi de Vieille                                  | exact                  | sous 1 et 10 atm                                               |
| Fumée laissée par la poudre                                  | 0.5804 de la masse brûlée          | 0.5804 (composition)                            | exact                  | GPU à 0.2 %                                                    |
| Carbone d'un feu de charbon, de bois, d'un braséro           | conservé                           | —                                               | 1e-6                   |                                                                |
| Dérive d'énergie pendant une explosion                       | jusqu'à ~5 % de la chaleur dégagée | 0                                               | défaut connu           | schéma en énergie interne (BUGFIXES.md)                        |

## 4. Grains, lits, tas

| Grandeur                                                | Simulé                                 | Référence                               | Écart           | Conditions                                                                    |
|---------------------------------------------------------|----------------------------------------|-----------------------------------------|-----------------|-------------------------------------------------------------------------------|
| Front d'eau claire d'une suspension à 10 %              | 1.00 cm descendu                       | 0.97 cm (Richardson–Zaki)               | +3 %            |                                                                               |
| Couche de sable tassée                                  | α = 0.6 sur 10 mailles, rien au-dessus | α_max = 0.6                             | exact           | masses exactes, énergie à 1e-6                                                |
| Air soufflé à travers un lit de morceaux de 1 cm        | 0.3001 m/s, 223.7 Pa/m                 | Ergun : 223.7 Pa/m                      | exact           | percolation (Darcy dans la projection)                                        |
| Sable de 0.3 mm dans l'air à 0.5 U_mf (U_mf = 8.9 cm/s) | 1507 Pa ; contact 1454 Pa              | Ergun 1495 Pa ; poids − traînée 1466 Pa | +0.8 % ; −0.8 % | deux pressions (fluide des pores, contacts)                                   |
| Même sable à 1.4 U_mf                                   | +7.5 mm en 1 s, contacts à 0           | Kozeny : ~7 mm à l'équilibre            | +7 %            |                                                                               |
| Sable de 2 mm dans l'eau à 0.84 U_mf (U_mf = 2.4 cm/s)  | contact 417 Pa                         | 411 Pa                                  | +1.5 %          | perte de charge à 0.5 %                                                       |
| Air à travers une grille d'une maille (trous de 1 mm, 40 % ouverte) sous 20 Pa | 0.11402 m/s ; air en amont à 0.0002 K de l'ambiante | Ergun : 0.11402 m/s | exact | grille et membrane identiques, CPU et GPU (avant le 2026-12-07 : 0.126 m/s, air en amont +9.6 K, voir BUGFIXES.md) |
| 15 cm d'eau posés sur une membrane, air dessous à 1 atm | eau gardée à 1e-6 près pendant 1 s | membrane étanche au liquide | — | une grille la laisse toute passer en 1 s ; CPU et GPU |
| Sable de 2 mm dans l'air à 0.5 et 0.9 m/s               | 2073 et 732 Pa                         | 2074 et 768 Pa                          | 0 et −5 %       | U_mf = 1.08 m/s ; à 0.85 U_mf immobile, à 1.11 U_mf il monte de 4 cm en 0.5 s |
| Lit au repos                                            | contact 1523 Pa                        | poids au-dessus : 1523 Pa               | exact           |                                                                               |
| Lit fluidisé au-delà de U_mf                            | gonfle ×2, 4–6 m/s                     | ~×1.2, agitation modérée                | défaut connu    | une seule vitesse par maille (BUGFIXES.md)                                    |
| Effondrement d'une colonne de sable 4 × 8 cm (φ = 32°)  | flancs à 17°, 3.0 cm de haut           | Lube et al. (2005) : ~17°, 3.5 cm       | 0° ; −14 %      | l'élan réel étale davantage le dépôt                                          |
| Tas trop raide (50°)                                    | avalanche jusqu'à 28.9°                | sous l'angle de frottement (32°)        | —               | tas à 20° stable (\|u\| < 1e-4 m/s)                                           |
| Conductivité de rayonnement à travers un tas de braises | 3.18 W/(m·K)                           | k_rad = 3.10 W/(m·K) (Damköhler)        | +2.6 %          | GPU à 0.2–0.3 %                                                               |
| Miel (viscosité implicite)                              | décroissance d'un tourbillon           | loi visqueuse exacte                    | 1e-4            | 30 pas au lieu de 70                                                          |

## 5. Corps rigides (solides mobiles, SOLID.md)

| Grandeur                                                       | Simulé                                                     | Référence                                        | Écart               | Conditions                                                                                                                                                      |
|----------------------------------------------------------------|------------------------------------------------------------|--------------------------------------------------|---------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Aire couverte par un corps, quels que soient position et angle | Σ α dx²                                                    | aire exacte                                      | 1e-12               | fractions exactes de maille                                                                                                                                     |
| Eau au repos autour de deux corps fixes                        | 1.8e-7 m/s                                                 | 0                                                | —                   | pression à 3 mPa près                                                                                                                                           |
| Débit dans les passages d'un canal autour d'un disque          | 0.282 m/s                                                  | 0.273 m/s                                        | +3 %                | débit identique entrée / disque / sortie                                                                                                                        |
| Piston qui comprime un tube d'air                              | γ = 1.402 (pression), 1.396 (température)                  | 1.40 (adiabatique)                               | +0.1 % ; −0.3 %     | pression et énergie anticipent la place du pas suivant : à la position d'un pas plus loin, 1.394 l'un et l'autre ; le piston d'acier prend un peu de la chaleur |
| Corps de la densité de l'eau                                   | 2 µm en 1 s ; force du fluide = poids                      | immobile                                         | 6 chiffres          |                                                                                                                                                                 |
| Chute libre dans l'air                                         | vitesse                                                    | g t                                              | 0.1 %               |                                                                                                                                                                 |
| Masse ajoutée d'un disque lâché ou accéléré dans l'eau         | C_a 0.91 au premier pas, puis 0.95–1.02 (lâché, pas 2 à 40) ; 0.95 (accéléré) | 1 (cylindre) | −9 %, puis −5 % à +2 % ; −5 % | stable d'un pas à l'autre depuis le 2026-12-04 (1.15 au 40e pas avant : le fluide des faces coupées suivait peu à peu le corps, SOLID.md § 8) ; à 20 mailles par diamètre, 0.96 puis 0.98–1.01 (lâché), 0.98–1.00 (accéléré) ; premier pas : pression prise une demi-maille au-delà du bord, R/(R + dx/2) = 0.91 ; 1.42 au premier pas d'un mouvement imposé |
| Tirant d'eau d'un flotteur (bois 0.6, liège 0.24)              |                                                            | Archimède                                        | ±0.7 mm             | oscillation qui s'amortit                                                                                                                                       |
| Période d'un pendule dans l'air                                |                                                            | pendule pesant                                   | 0.03 %              |                                                                                                                                                                 |
| Énergie d'un pendule libre sur un pivot dans l'air             | E − E₀ − W ≤ 0.2 % de l'énergie du lâcher (pas ≤ 1, 5, 10 ms)| 0 (W : travail de l'air)                         | 0.2 %               | bras d'acier de 12 × 1 cm lâché à 40°, maille de 1 cm ; +3 % par demi-période à pas ≤ 5 ms avant le saute-mouton à pas variable (2026-12-16)                    |
| Disque sur une tige sans masse (pendule, air)                  | période 0.6355 s ; écart à la tige 4e-17 m ; amplitude × 0.99920 en 1 s | point matériel : 0.6356 s | −0.02 % | maille 1 cm ; amplitude × 0.99287 avec la cible de vitesse tangente (avant la cible prédictive, SOLID.md § 8) |
| Double pendule (deux disques, deux tiges, air)                 | modes 0.8291 s et 0.3460 s ; rapports d'amplitude ±1.41    | double pendule idéal, non linéaire (RK4) : 0.8292 s, 0.3464 s ; ±√2 | −0.01 % ; −0.1 % | lâché à 4° sur chaque mode ; mode rapide −0.113, −0.019, +0.005, +0.011 % aux pas ≤ 10, 5, 2.5, 1.25 ms : ordre 2 jusqu'à l'écart de l'air |
| Masse sur un ressort (air ; eau)                               | période 0.2499 s ; masse ajoutée apparente C_a 0.88       | 2π √(m/k) = 0.2500 s ; 1 (cylindre)              | −0.04 % ; −12 %     | disque de 3 cm ; dans l'eau, C_a 0.68, 0.88, 0.98 à 3, 6, 12 mailles par diamètre |
| Ressort amorti (ζ = 0.05)                                      | décréments logarithmiques 0.319, 0.311, 0.313               | 2πζ/√(1 − ζ²) = 0.3146                           | ±1.5 %              | amortisseur implicite                                                                                                                                             |
| Bloc sur une glissière inclinée de 30°                         | 0.22109 m parcourus ; hors de l'axe 2e-16 m                 | g sin α t²/2 = 0.22117 m                         | −0.04 %             | l'air freine un peu                                                                                                                                               |
| Bras sur un pivot glissant horizontal                          | période 0.2867 s ; force du pivot en x : 0                  | équation exacte (RK4) 0.2872 s                   | −0.2 %              | lâché à 6° ; centre de masse déplacé de 2.9e-5 m en x (l'air) ; petits angles : 0.2847 s                                                                          |
| Quadrilatère articulé libre (air)                              | E − E₀ − W ≤ 2.8e-3 de l'amplitude d'énergie ; écart aux articulations 9.5e-12 m | 0 (W : travail de l'air) | 0.3 %   | cible tangente : −0.13 au premier rebroussement, −0.43 en 2 s                                                                                                     |
| Engrenage −1/2 (deux disques sur des pivots)                   | rapport à 3e-15 près ; énergie de rotation × 0.99998        | ω_B = −ω_A/2 ; conservée                         | —                   |                                                                                                                                                                   |
| Deux plaques soudées qui tombent                               | pose relative à 1e-11 près ; chute 0.19645 m                | solidaires ; g t²/2 = 0.19687 m                  | −0.2 % (l'air)      |                                                                                                                                                                   |
| Traînée d'un disque FIXE, Re = 20 et 40                        | C_D 1.99 et 1.51                                           | Dennis & Chang (1970) : 2.05 et 1.52             | −3 % ; −1 %         | 10 mailles par diamètre, domaine de 45 × 15 diamètres ; frottement 0.66 et 0.37, pression 1.33 et 1.14 ; 1.89 et 1.42 avant le 2026-12-04 (le fluide des faces coupées était freiné à chaque pas, SOLID.md § 8) |
| Traînée d'un disque TIRÉ, Re = 20                              | C_D 2.09 (10 mailles/D), 2.17 (20)                         | 2.05                                             | +2 % ; +6 %         | canal de 10 diamètres, qui relève la traînée : à 10 mailles, 2.09 contre 1.96 dans un domaine de 45 × 15 diamètres (+0.13, surtout la pression ; disque fixe : 1.99) ; rapportés à 2.05 + 0.13, −4 % et −0.5 % ; frottement 0.75 et 0.80, pression 1.34 et 1.37 ; 2.06 et 2.11 avant le 2026-12-04 |
| Disque qui suit le courant (eau, huile)                        | force < 0.001 ½ρU²d, pressions < 1.3 Pa                    | 0                                                | —                   | 10 mailles par diamètre ; −12 à +10 ½ρU²d avant le bilan de volume du 2026-12-03                                                                                |
| Vitesse limite d'un disque qui sédimente dans l'huile          | 0.147 m/s                                                  | 0.142 m/s (Re visé 20)                           | +3.7 %              | traînée ≈ 1.91 à Re 20.7 (≈ 2.02 attendu), proche de celle d'un disque fixe à la même maille ; 0.151 m/s avant le 2026-12-04 ; dérive de 2e-12 m sur 28 cm (1.1 mm avant le 2026-12-03) |
| Rebond d'un disque d'acier dans l'air                          | e = 0.803                                                  | e = 0.8 (consigne)                               | +0.4 %              | contacts souples                                                                                                                                                |
| Choc frontal de deux disques                                   | restitution 0.777 ; quantité de mouvement × 0.999          | 0.8 ; 1                                          | −3 % ; 0.1 %        |                                                                                                                                                                 |
| Disque posé au fond, blocs empilés, bloc sur une étagère       | 2.6e-6 m/s ; 1e-5 m/s ; 0.00°                              | immobiles, à plat                                | —                   | aucun pas refait                                                                                                                                                |
| Corps chaud et même carré en mailles solides d'acier           | refroidissements                                           | identiques                                       | 0.38 %              | 10 s, conduction seule ; énergie à 2.7e-4                                                                                                                       |
| Échange d'un disque d'acier à 80 °C dans l'eau                 | h ≈ 250 W/(m²·K)                                           | Churchill–Chu (cylindre, régime établi) : ≈ 1400 | sous-résolu         | 10 mailles par diamètre : couche limite thermique (≈ 0.5 mm) plus fine que la maille                                                                            |

## 6. GPU (f32) face au CPU (f64)

Le GPU refait les mêmes formules en f32 ; on compare un pas parti du même état, puis des durées entières.

| Scène                                      | Accord d'un pas                                                                     | Sur la durée                                                                |
|--------------------------------------------|-------------------------------------------------------------------------------------|-----------------------------------------------------------------------------|
| Nuage de sable qui tombe dans l'eau        | 1e-5                                                                                | 1 s : 92 % du sable sous la surface des deux côtés                          |
| Suspension, poudre chaude                  | 5e-8 ; 1e-7                                                                         | 3 s : mêmes colonnes ; écart grains − air à t = τ : 80.108 K des deux côtés |
| Lit fluidisé, lit à deux pressions         | 1.5e-7 ; 5e-3 Pa sur p et σ'                                                        | même perte de charge                                                        |
| Glace (Stefan), glace pilée, eau surfondue | 1e-7                                                                                | 0.007 % sur 5 s ; 0.15 % ; front à 1.4 %                                    |
| Poudre noire, braséro, feu de bois         | au chiffre imprimé près                                                             | 0.2 % ; 0.04–0.3 % ; 0.1–3 %                                                |
| Explosion H2 confinée                      | 2e-2 (une cellule qui s'enflamme franchit un seuil chimique d'un côté de l'arrondi) | ~1e-6 ailleurs                                                              |
| Chauffage à 2000 °C, ébullition sur plaque | 5e-3 ; 5e-4 (bulles sous-maille à un seuil d'arrondi)                               | ordre de grandeur (le CPU contre lui-même, perturbé de 1e-9, varie autant)  |
| Corps fixes, rupture de barrage            | masses 9e-7 ; T 2e-3 K ; p 0.05 Pa                                                  | 0.3 s : centre de masse de l'eau à 1e-7 m, énergie cinétique à 1.4e-5       |
| Corps d'acier chauds dans l'eau            | —                                                                                   | 0.3 s : températures des corps à 1e-4 K, énergie conservée à 9e-5           |
| Disque fixe immergé                        | —                                                                                   | poussée 27.6873 N/m des deux côtés (ρ g A = 27.6873)                        |

## 7. Vitesse de calcul

Machine de développement : Ryzen 7 (8 cœurs, 16 fils), Radeon intégrée (Vulkan). Les deux premiers tableaux datent du
2026-11-26, avant l'audit numérique.

| Scène                          | CPU f64 (ms/pas) | GPU f32 (ms/pas)                            |
|--------------------------------|------------------|---------------------------------------------|
| Barrage 80 × 60 / 320 × 240    | 40 / 469         | 5.2 / 24.6 (4.5 / 19.9 par séries de 8 pas) |
| Ébullition 80 × 60 / 320 × 240 | 41 / 597         | 9.3 / 31.3                                  |

| Explosion confinée H2-air | CPU f64 (ms/pas) | GPU f32 (ms/pas) |
|---------------------------|------------------|------------------|
| 100 × 100                 | 4.6              | 4.5              |
| 200 × 200                 | 10.5             | 5.2              |
| 300 × 300                 | 15.3             | 7.6              |
| 400 × 400                 | 21.3             | 9.9              |

Le CPU va 1.5 à 2.3 fois plus vite sur 8 fils quand la machine ne bride pas les cœurs (barrage 160 × 120 : 48 ms sur 1 fil, 33 sur
8), avec un résultat identique au bit près quel que soit le nombre de fils.

Pas du CPU avant → après les corrections de l'audit numérique (AUDIT.md § 12, détail par poste) : `cpu_profile_benchmark` à
320 × 240, ms par pas, médiane de 4 passes alternées entre le commit de l'audit (18bd70a) et l'état corrigé, 2026-12-10.

| Scène | 1 fil | 8 fils |
|---|---|---|
| Rupture de barrage | 213 → 212 (−1 %) | 116 → 107 (−8 %) |
| Ébullition sur plaque chauffante | 252 → 236 (−7 %) | 124 → 101 (−19 %) |
| Flamme de prémélange (méthane–air) | 1135 → 807 (−29 %) | 474 → 367 (−23 %) |
| Effondrement d'une colonne de sable | 578 → 488 (−16 %) | 287 → 261 (−9 %) |
| Feu de charbon sur grille | 1661 → 1110 (−33 %) | 737 → 537 (−27 %) |

Corps fixes sur le GPU (2026-12-16) : `experiences/obstacles.exp` (rupture de barrage en 120 × 80 contre deux corps fixes, 2 s),
88.9 s sur 8 fils CPU (4195 pas, 21 ms/pas), 58.5 s sur la Radeon intégrée (4236 pas, 14 ms/pas) ; mêmes relevés à quelques %
près (eau au-delà du muret au bout de 2 s : 11.26 et 11.39 kg/m).

Corps à mouvement imposé sur le GPU (2026-12-16) : la même scène, le disque oscillant (0.1 m/s, période 1 s), 99.9 s sur 8 fils
CPU (4235 pas, 24 ms/pas), 95.9 s sur la Radeon intégrée (4403 pas, 22 ms/pas) ; eau au-delà du muret au bout de 2 s : 11.05 et
11.08 kg/m. La synchronisation du milieu de chaque pas (~3.7 ms de CPU, GPU à l'arrêt ; SOLID.md § 8) mange presque tout le
gain. En 240 × 160 (0.25 s) : 63.1 s sur le CPU (934 pas, 68 ms/pas), 56.9 s sur le GPU (931 pas, 61 ms/pas), eau au-delà du
muret 1.1536 et 1.1538 kg/m. En 60 × 50 (`agitateur.exp`, 120 tr/min) : 6.7 s sur le CPU, 8.9 s sur le GPU.

Bande de mailles autour des corps (2026-12-16, SOLID.md § 8) : au milieu du pas, le CPU ne relit et ne renvoie plus que les
mailles autour des corps (486 sur 9600 en 120 × 80), et le travail du CPU pendant que le GPU attend passe de 4.1 à 1.2 ms par
pas. Mêmes relevés au bit près qu'en relisant tout. La machine (portable, mode d'alimentation équilibré) varie d'une heure à
l'autre — le même calcul CPU de 2 s a pris 76 et 96 s — d'où des mesures alternées : 120 × 80, 2 s (4315 pas), 69.8, 72.5 et
78.2 s avec la bande, 78.4, 82.1 et 97.2 s sans (−12 % en médiane) ; 240 × 160, 0.25 s : 38.1 s contre 39.2 (CPU 51.4 s) ;
60 × 50 : 8.7 s contre 8.9 (CPU 5.1 s). Le relevé « eau au-delà du muret » devient chaotique passé ~0.6 s (rejaillissements) :
à 0.4 s, CPU et GPU, avant et après la masse de face unique (S1), sont à 0.4 % les uns des autres ; à 2 s, le CPU avant et après
S1 diffère autant (11.05 et 11.47 kg/m) que le CPU et le GPU (11.47 et 10.71).

## À mesurer

- Rebond d'une sphère dans un liquide selon le nombre de Stokes (Gondret et al. 2002).
- Convection naturelle autour d'un corps chaud à 20 mailles par diamètre (Churchill–Chu).
- Lit fluidisé : expansion de Richardson–Zaki au-delà de U_mf.
