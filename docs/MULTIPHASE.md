# Solveur multiphasique — fichiers, utilisation, interface

Le solveur de l'application (`src/simulation/multi/`). Ses lois sont dans PHYSICS.md (§§ 1 à 10) et son architecture, avec les
raisons de chaque choix, dans PHYSICS.md § 11 ; les chiffres de validation dans MESURES.md ; les défauts connus dans BUGFIXES.md.
Le CPU calcule en f64 (référence), le GPU en f32.

## Fichiers (`src/simulation/multi/`)

- Cœur :
  - `multiphase.rs` (état `MultiphaseSim`), `phases.rs` (phases, réactions, registre), `vof.rs` (géométrie PLIC) ;
  - `mp_step.rs` (pas de temps, filet de sécurité), `mp_advect.rs` (transport) ;
  - `mp_pressure.rs` et `mp_mg.rs` (pression implicite, multigrille, bords ouverts non réfléchissants), `mp_force.rs` (forces),
    `mp_curvature.rs` (courbure de l'interface), `mp_kinetic.rs` (énergie cinétique du schéma rendue en chaleur) ;
  - `mp_thermo.rs` (conduction, changements d'état, travail de pression), `mp_film.rs` (ébullition en film), `mp_groups.rs`
    (une température par groupe de phases), `mp_species.rs` (diffusion, chimie) ;
  - `mp_cells.rs` (cellules spéciales), `mp_ib.rs` (solides lisses : frontière immergée), `mp_settings.rs` (réglages du solveur,
    `réglage`), `mp_par.rs` (calcul parallèle).
- Grains (GRANULAIRE.md) : `mp_granular.rs`, `mp_friction.rs`, `mp_percolation.rs`.
- Corps rigides (SOLID.md) : `mp_bodies.rs`, `mp_contacts.rs`, `mp_body_heat.rs`, `mp_mechanism.rs` (mécanismes), `mp_links.rs`
  (liaisons et ressorts entre corps).
- Expériences (EXPERIENCES.md) : `mp_script.rs` (lecture), `mp_compose.rs` (paramètres, composants inclus), `mp_experiment.rs`
  (actions, mesures, `Runner`), `mp_fields.rs` (champs de valeurs), `mp_video.rs` (vidéos MP4 par ffmpeg ou GIF), `mp_sound.rs`
  (spectre, niveau et WAV d'une sonde ou d'un micro).
- Scénarios, pinceaux et rendu, sans egui : `mp_view.rs` ; état complet : `mp_state.rs` ; bibliothèque de matériaux :
  `mp_materials.rs`.
- GPU : `gpu_multiphase.rs` (hôte wgpu) et `mp_gpu/*.wgsl` (noyaux, assemblés à la compilation).
- Essais : `mp_tests.rs`, `mp_chem_tests.rs`, `mp_gpu_tests.rs`, `mp_experiment_tests.rs`, `mp_acoustic_tests.rs` (son, chocs,
  écoulements rapides), `mp_perf_tests.rs`, et les `mod tests`
  des modules.
- Les lois de propriétés (`PropertyLaw`, `materials.rs`) sont communes avec le solveur monophasique (`src/simulation/mono/`, figé),
  dont le multiphasique est indépendant.

## Utilisation

```rust
let (reg, air, eau, vapeur) = Registry::water_air_steam();   // ou Registry::new() + add_phase / add_solid / add_phase_change
let mut sim = MultiphaseSim::new(128, 96, 0.005, reg, air);  // dx = 5 mm
sim.bc[3] = Bc::Open { p: 101325.0 };                        // haut ouvert (gauche, droite, bas, haut)
sim.paint_phase(|x, y| if y < 0.2 { Some(eau) } else { Some(air) });
sim.paint_solid(|x, y| if (x - 0.3).abs() < 0.02 && y < 0.1 { Some(0) } else { None });   // si reg.solids non vide
sim.finalize_init(|_, _| 293.15);                            // T, pression hydrostatique, masses, énergie
loop { sim.step(); /* lire sim.alpha[eau], sim.temp, sim.p, sim.u, sim.v */ }
```

Convention : j croît vers le **haut** (gravité (0, −9.81)) ; l'affichage inverse l'axe y.

Le plus souvent, une scène se décrit plutôt par un protocole d'expérience (EXPERIENCES.md), qui pose les fluides, les solides, les
bords, les cellules spéciales et les corps, et relève les mesures.

## Quantité de mouvement conservative (défaut : `conservative_momentum = true`)

ρ_f u est transportée sur des volumes de contrôle centrés sur les faces, avec les MÊMES flux de masse que le VOF (moyennés aux faces
des volumes de contrôle). La valeur transportée est u₀ + ½(1 − ξ) σ, pente MC, ξ le nombre de Courant de la frontière (AUDIT.md
A3), puis u = q/ρ_new est borné par les voisins (écrêtages comptés, rares).
Éclaboussure : énergie +0.4 % (MacCormack : +10 à 78 %). `maccormack` reste désactivé : il n'est pas conservatif avec
ρ_eau/ρ_air = 1000.

## GPU (wgpu / WGSL, f32)

- Résident : voir PHYSICS.md § 11.9. Un seul tampon de stockage `S` (tranches aux décalages `O_*` générés par l'hôte) et un
  uniforme de paramètres : pas de limite du nombre de tampons.
- Mêmes formules que le CPU, en f32 :
  - jusqu'à 32 fluides, groupes de phases, chimie et flammes épaissies, rayonnement, Dalton ;
  - ébullition, cavitation, gel et fusion ;
  - cellules spéciales, bords ouverts, adhérents et à vitesse imposée ;
  - grains (frottement, percolation, lits à deux pressions).
- Se calculent sur le CPU, la raison affichée (`gpu_unsupported_reason`) : les corps rigides, les solides lisses, plus de 32
  fluides, les réactions à plus de 6 réactifs ou produits.
- Accord avec le CPU vérifié par `mp_gpu_tests.rs` : un pas parti du même état, puis des durées entières (MESURES.md § 6).
- Un seul périphérique wgpu par processus (`shared_gpu`), accès un fil à la fois (`GPU_IO`).

## Interface (egui, `src/window/`)

- `starting_window.rs` : réglages, scénario, matériaux.
- `multiphase_window.rs` : scénarios, pinceaux de matériaux, cellules spéciales, bords en direct, options physiques, bascule
  CPU / GPU, fils CPU, profil du pas, état complet.
- `material_editor.rs` : matériaux, mélanges, réactions, paires de fusion.
- `experiment_window.rs` : protocoles d'expérience (édition, outils de pose, exécution, courbes).
- Le rendu et les scénarios sont dans `mp_view.rs`, sans egui (testés).

## Limites de modélisation

Les défauts mesurés (écarts, instabilités) sont dans BUGFIXES.md § 1. Ce qui n'est pas modélisé :
- une seule vitesse par maille : pas de glissement entre les phases d'une même maille, hors sédimentation et percolation ;
- une seule pression par maille (équilibre mécanique instantané) ;
- angle de contact de 90° seulement (parois de la courbure) ; pas de tension liquide–liquide (seulement liquide–gaz) ;
- la dissipation visqueuse revient en chaleur, pas la dissipation numérique du transport ; c_v ≈ c_p pour les liquides ; B de Tait
  indépendant de T (c(80 °C) ≈ 1500 m/s au lieu de 1555) ;
- p_sat de Clausius–Clapeyron et Kirchhoff : ±4 % des tables de 20 à 150 °C ;
- l'hydrostatique initiale suppose la pesanteur selon −y, les colonnes partant du bord haut ;
- bords : mur (glissant ou adhérent, mobile), ouvert à pression imposée, entrée ou sortie à vitesse imposée ; pas de bords
  périodiques ni de sortie convective.
