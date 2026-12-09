# fluid-sim — simulateur de fluides 2D en Rust

Deux solveurs sur une grille MAC 2D, avec une interface egui :

- **monophasique** : un fluide (gaz low-Mach ou liquide), température, solides immobiles, sur CPU ou GPU (wgpu) ; sans fenêtre
  depuis le 2026-11-26 (le multiphasique fait tout ce qu'elle faisait), il reste avec ses essais ;
- **multiphasique** : plusieurs fluides à interfaces nettes (PLIC), pression implicite (Newton + gradient conjugué multigrille),
  tension de surface, ébullition, condensation, cavitation, évaporation, gel et fusion, chimie et flammes, poudres et grains (tas,
  lits, feux de charbon et de bois), solides mobiles (corps qui flottent, coulent, rebondissent et échangent leur chaleur ;
  mécanismes), cellules spéciales (pompes, clapets, ventilateurs, grilles, membranes…). Le CPU calcule en f64 (référence), le GPU
  en f32 (wgpu / WGSL), avec les mêmes formules.

## Lancer

```
cargo run --release
```

La fenêtre de départ lance le simulateur multiphasique (scénarios préréglés, pinceaux de matériaux, cellules spéciales, éditeur de
matériaux) et la fenêtre d'expérience.

Une expérience reproductible (protocole `.exp` en français, voir docs/EXPERIENCES.md) se rejoue sans fenêtre :

```
cargo run --release -- experience experiences/rebonds.exp [--gpu] [--sortie dossier]
```

Les résultats (mesures en CSV, journal, états) vont dans `experiences/résultats/`.

## Commandes de la fenêtre de simulation

| Touche | Effet |
|---|---|
| clic gauche maintenu | peint le matériau, l'outil choisi |
| espace | pause / reprise |
| flèche droite / flèche haut | en pause : avance d'un pas / de dix pas |
| V | change l'affichage (matériaux, température, pression, vitesse…) |
| C (Maj + C) | rayon du pinceau plus grand (plus petit) |
| M | pinceau rond / carré |
| I | solides en blanc |
| H | rabat ou rouvre les panneaux |
| S / L | sauve / charge la scène |
| R (Maj + R) | remet l'écoulement à zéro (toute la scène) |
| Échap | retour aux réglages |

## Tests

```
cargo test --release -- --skip simulation::mono
```

Près de 300 essais : bilans exacts, solutions analytiques, corrélations et expériences publiées, accord GPU / CPU. Comptez un quart
d'heure sur la machine de développement (les essais GPU passent un par un) ; le solveur monophasique, figé, est sauté. Une
quarantaine de diagnostics longs sont ignorés par défaut (`cargo test --release -- --ignored nom_du_diagnostic`).

## Code

- `src/simulation/mono/` — solveur monophasique (`fluid.rs`, `cpu/`, `gpu/`), figé ;
- `src/simulation/multi/` — solveur multiphasique (`multiphase.rs`, `mp_*.rs`, GPU : `gpu_multiphase.rs` et `mp_gpu/*.wgsl`) ;
- `src/simulation/materials.rs` — lois de propriétés communes aux deux ;
- `src/window/` — interface egui ;
- `experiences/` — protocoles d'expérience d'exemple, et leurs composants réutilisables (`experiences/composants/`).

## Documentation (`docs/`)

- **PHYSICS.md** — toutes les lois physiques, mathématiques et chimiques de la simulation, à quoi chacune sert, et l'architecture
  du solveur (§ 11 : ce qui a été choisi, et pourquoi) ;
- **MESURES.md** — la simulation face aux valeurs de référence, chiffres à l'appui ;
- **BUGFIXES.md** — défauts connus et défauts corrigés ;
- **FEATURES.md** — ce que le simulateur sait faire, par thème ;
- **TODO.md** — ce qui reste à faire, par priorité ;
- **MULTIPHASE.md** — le solveur multiphasique (fichiers, utilisation, GPU, interface, limites de modélisation) ;
- **GRANULAIRE.md** — poudres et grains (transport, chute, frottement, réactions, solidification) ;
- **SOLID.md** — solides mobiles (corps rigides : couplage, contacts, chaleur) ;
- **EXPERIENCES.md** — format des protocoles d'expérience et ligne de commande ;
- **AUDIT.md** — audit numérique du solveur multiphasique : défauts mesurés, corrections proposées et tests associés.
