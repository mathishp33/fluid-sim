# Solides mobiles — problèmes, méthodes, architecture proposée

Objectif : des objets NETS qui bougent avec l'écoulement et le font bouger — un bloc de glace ou un bouchon qui flotte, une pierre
qui coule, un projectile, un piston, une palette qui fait des vagues, un clapet ou une porte sur charnière (la « porte / vanne » des
cellules spéciales du TODO), un agitateur qui tourne. Ce ne sont pas des poudres : la phase granulaire (GRANULAIRE.md) ne rend ni
leur forme ni leur inertie propre.

Document de conception (2026-11-24), puis journal de ce qui a été fait (§ 8).
- **Fait** :
  - étape 0, préparation (aucun résultat changé) ;
  - étape 1, corps FIXES : l'eau les contourne sans y entrer ;
  - étape 2, mouvement IMPOSÉ : piston, palette, batteur à vagues ;
  - étape 3, corps LIBRES : flotteur, clapet, pendule, corps qui coule ;
  - étape 4, CONTACTS : rebonds, frottement, empilements ;
  - étape 5 en partie : la CHALEUR des corps (une température par corps), les corps FIXES et à mouvement IMPOSÉ sur le GPU ;
  - puis les mécanismes (bielle-manivelle, roues, engrenages, pièces en formules), les groupes de contact, le bilan de volume des
    mailles balayées et le glissement des faces coupées.
- **Code** : `mp_bodies.rs`, `mp_contacts.rs`, `mp_body_heat.rs`, `mp_mechanism.rs`.
- **Reste** : le GPU pour les corps LIBRES et les mécanismes libres (étape 5, § 7). Une scène qui en a un se calcule sur le CPU.
- **Comment lire ce document.** Les §§ 1 à 6 posent le problème et la méthode. Là où la mise en œuvre s'en est écartée, le § 6.2
  le dit (« Ce que l'étape n a changé »).
- **Ailleurs** : les chiffres au § 7 et dans MESURES.md, les défauts qui restent dans BUGFIXES.md § 1, l'architecture d'ensemble
  dans PHYSICS.md § 11.7.

**En bref — la recommandation de départ**

- Corps **rigides** seulement (pas de déformation), en 2D : trois degrés de liberté (DDL) x, y, θ.
- Mouvement **libre, bloqué axe par axe, autour d'un pivot, ou imposé** : un masque de DDL et une loi de mouvement par corps, pas
  une architecture à part (§ 5). On commence par le mouvement imposé.
- Formes simples : disque, rectangle, polygone convexe. À chaque pas, la position exacte donne la FRACTION de chaque maille occupée
  par le corps : pas de marches d'escalier, pas de saut de pression quand une maille change de camp.
- Couplage par **domaine fictif à une vitesse** (Patankar ; « Rigid fluid » de Carlson et al. en image de synthèse) : le corps est
  une « phase » rigide du mélange ; la projection actuelle pousse le fluide hors du volume qu'il balaie, puis la vitesse dans le
  corps est ramenée à un mouvement rigide. C'est le cousin direct du modèle actuel (une vitesse par maille, fermeture Σ α = 1).
  Repli si les corps plus légers que l'eau posent problème : couplage monolithique dans la projection (Batty et al. 2007, Gibou &
  Min 2012).
- Contacts souples (ressort-amortisseur) contre les parois et entre corps ; une température par corps au début ; corps inertes (ni
  fusion ni combustion) au début.
- Les solides fixes actuels (mailles pleines) restent tels quels.
- Ce qui a changé en route :
  - les faces s'ouvrent au fluide à 1 − α, comme en porosité FAVOR (étape 1) ;
  - les corps libres sont couplés de façon monolithique dès l'étape 3 (§ 6.2).

## 1. Ce qu'il faut simuler

| Cas                                      | Mouvement                                    | Ce qui compte                                                                           |
|------------------------------------------|----------------------------------------------|-----------------------------------------------------------------------------------------|
| bloc de glace, bouchon, bûche qui flotte | libre                                        | poussée d'Archimède ; corps plus léger que l'eau (masse ajoutée) ; surface libre autour |
| pierre ou bille qui coule, projectile    | libre                                        | traînée ; arrivée au fond (contact, rebond)                                             |
| piston, seringue                         | translation sur un axe, souvent imposée      | volume balayé (compression d'un gaz) ; étanchéité                                       |
| palette à vagues, agitateur, hélice      | imposé (translation ou rotation)             | entraînement du fluide                                                                  |
| clapet, porte, vanne sur charnière       | rotation autour d'un pivot, libre ou imposée | couple du fluide ; butées ; ouverture réglable = angle imposé                           |
| plusieurs objets qui s'entrechoquent     | libre                                        | contacts entre corps                                                                    |

Hors champ : corps déformables (élasticité, tissus), ruptures, corps plus minces que ~2 mailles (une feuille), 3D.

## 2. Les solides aujourd'hui

- Un solide est une maille PLEINE : `solid[c]` = indice du matériau dans `reg.solids` (−1 = fluide), avec ρ, cp, k propres, une
  énergie et une température (conduction fluide ↔ solide), et un comportement thermique `thermal[c]` (passif, isotherme, chauffant).
- Les faces d'une maille solide sont fermées : `face_velocities` (mp_pressure.rs) met la vitesse à 0 dès qu'une des deux mailles est
  solide ; glissement libre pour la viscosité, non-glissement pour le frottement des grains (mp_friction.rs).
- `is_solid(c)` est testé partout : ~130 endroits côté CPU (transport PLIC, pression, forces, thermique, espèces, grains,
  percolation, rendu) et ~80 dans le WGSL. Une maille ne change de camp que par un outil (pinceau), entre deux pas.
- Pour des solides mobiles, cela pose quatre problèmes :
  1. En tout ou rien, un corps qui avance d'une maille fait disparaître d'un coup le fluide de la maille couverte. Dans un liquide
     raide (Tait), c'est un pic de pression.
  2. La vitesse de paroi vaut partout 0.
  3. Rien ne calcule la force du fluide sur un solide.
  4. La chaleur d'un solide est attachée à ses mailles, pas à l'objet.

## 3. Les problèmes à résoudre

1. **Représentation** : où est le corps à l'intérieur d'une maille ? En tout ou rien (escalier), ou en fraction de volume (et
   d'aire des faces).
2. **Mailles qui changent de camp.** Elles sont « fraîches » quand le corps les découvre, « mortes » quand il les couvre. D'où vient
   le fluide d'une maille fraîche (masse, énergie, composition) ? Où va celui d'une maille morte ? C'est la première source
   d'oscillations de pression parasites des méthodes à interface nette (Lee et al. 2011). Seo & Mittal (2011) les réduisent d'un
   ordre de grandeur en rétablissant la conservation locale de la masse.
3. **Condition à la paroi** : le fluide colle au corps (vitesse V + ω × r), et le volume balayé par le corps doit sortir de la
   maille. La projection doit le savoir.
4. **Force et couple du fluide sur le corps** : on peut intégrer la pression et le frottement sur sa surface, ou les déduire de
   l'échange de quantité de mouvement.
5. **Intégration du mouvement et masse ajoutée.** Un corps léger dans un fluide dense (bouchon dans l'eau) accélère avec le fluide
   qu'il déplace. Un couplage explicite (forces du pas d'avant) devient instable quand ρ_corps / ρ_fluide descend sous ~1 (Causin,
   Gerbeau & Nobile 2005). La limite est d'environ 1.2 pour le forçage direct d'Uhlmann (2005), et d'environ 0.3 avec les
   améliorations de Kempe & Fröhlich (2012). Dans l'air, tout solide est des centaines de fois plus dense, sans souci ; dans l'eau,
   le bois (~0.6), la glace (0.92) et le liège (~0.24) sont sous la barre.
6. **Contraintes de mouvement** : axes bloqués, pivot, mouvement imposé, butées, ressorts.
7. **Contacts** : corps ↔ parois et solides fixes, corps ↔ corps. Le film de fluide qui se vide entre deux surfaces qui se
   rapprochent (lubrification) n'est pas résolu à l'échelle de la maille.
8. **Chaleur** : le corps emporte sa chaleur et échange avec le fluide qu'il traverse.
9. **Le reste du simulateur.** Il faut aussi traiter :
   - les interfaces PLIC (surface libre autour d'un flotteur) ;
   - les grains (un corps pousse le sable, le sable frotte sur lui) ;
   - la percolation et les grilles ;
   - la chimie et les changements de phase (corps qui fond ou brûle : plus tard) ;
   - les cellules spéciales ;
   - le GPU (tout doit avoir son miroir WGSL) ;
   - la sauvegarde de l'état, l'interface, les protocoles d'expérience.

## 4. Comment font les autres

**Maillage qui suit le corps.** C'est l'approche d'OpenFOAM (maillage déformable, maillages superposés « overset »), de Fluent et
de STAR-CCM+. Le maillage épouse le corps et se déforme ou glisse avec lui, et un solveur à 6 DDL avec contraintes intègre le corps.
C'est très précis à la paroi, mais hors de portée ici (grille cartésienne fixe, VOF, GPU).

**Frontières immergées (forçage).** La grille est fixe ; le corps agit par une force de volume qui impose sa vitesse au fluide dans
une couche de mailles autour de sa surface (Peskin 2002 ; forçage direct : Fadlun et al. 2000, Uhlmann 2005 ; revue de Mittal &
Iaccarino 2005).
- C'est le standard des simulations de suspensions résolues (des milliers de sphères).
- Le couplage est explicite, d'où la limite de densité du § 3, repoussée par Kempe & Fröhlich (2012) et par Breugem (2012).
- Une variante pondère le forçage par la fraction de solide de la maille (Kajishima et al. 2001) : simple et lisse.

**Interface nette, mailles coupées.** Les mailles traversées par la paroi sont découpées (volumes et aires partiels) ou complétées
par des mailles fantômes (Udaykumar et al. 2001 ; Gerris et Basilisk de Popinet, pour des parois fixes).
- La précision est d'ordre 2 à la paroi.
- C'est délicat : les petites mailles coupées bornent le pas de temps, et les mailles fraîches ou mortes font osciller la pression
  (§ 3).

**Porosité FAVOR, objets mobiles généraux (FLOW-3D).** Chaque maille porte la fraction de volume ouverte au fluide, chaque face sa
fraction d'aire ouverte, et les équations sont écrites avec ces fractions (Hirt & Sicilian 1985).
- Pour un objet mobile (modèle GMO de FLOW-3D), les fractions sont recalculées à chaque pas depuis la position de l'objet.
- Le mouvement est imposé ou couplé à l'écoulement : libre à 6 DDL, autour d'un point fixe ou d'un axe fixe ; plusieurs objets.
- C'est l'approche industrielle la plus proche de ce simulateur (grille fixe, VOF).

**Domaine fictif : le corps est du fluide rendu rigide.** Tout le domaine, corps compris (avec sa masse volumique), est traité comme
un fluide ; la vitesse dans le corps est ensuite contrainte à un mouvement rigide.
- La contrainte passe par un multiplicateur de Lagrange distribué (Glowinski, Pan, Hesla & Joseph 1999), ou directement : on
  projette la vitesse sur le mouvement rigide de même quantité de mouvement et de même moment cinétique (Patankar et al. 2000 ;
  Sharma & Patankar 2005 ; Apte, Martin & Patankar 2009).
- L'image de synthèse fait la même chose : « Rigid fluid » (Carlson, Mucha & Turk 2004) simule le corps comme du fluide puis le rend
  rigide, pour un surcoût proportionnel au nombre de corps.
- La force du fluide n'a pas à être intégrée sur la surface : elle est dans la quantité de mouvement.
- Apte et al. signalent des difficultés quand la masse volumique saute fortement sur une maille ; ce simulateur traite déjà des
  sauts eau / air de 1000 sur une maille.

**Pénalisation.** Le corps devient un milieu poreux de perméabilité quasi nulle (terme de Brinkman ; Angot, Bruneau & Fabrie 1999).
C'est très simple, mais raide, et la précision dépend du paramètre de pénalisation. La percolation d'Ergun existe déjà ici : un
corps « grille très fermée » serait une pénalisation.

**Couplage monolithique dans la projection.** Les vitesses des corps deviennent des inconnues de la projection.
- C'est l'approche de Batty, Bertails & Bridson (2007 : cadre variationnel avec fractions d'aire, écoulement sous la maille), de
  Robinson-Mosher, Shinar & Fedkiw (2008) et de Gibou & Min (2012).
- Gibou & Min obtiennent un système symétrique défini positif, résolu par gradient conjugué préconditionné, inconditionnellement
  stable et comparé à l'expérience.
- C'est stable quelle que soit la densité du corps.
- En revanche, chaque corps ajoute à la matrice un bloc dense (de rang 3 en 2D), qui ralentit le gradient conjugué quand les corps
  sont nombreux (Batty).

**Méthodes particulaires.**
- SPH : DualSPHysics calcule les forces du fluide sur les objets flottants et confie leur mouvement, leurs liaisons (charnières,
  glissières, ressorts) et leurs collisions à Project Chrono, une bibliothèque de dynamique multicorps, avec un couplage dans les
  deux sens (Martínez-Estévez et al.).
- Lattice Boltzmann : rebond sur les parois mobiles et échange de quantité de mouvement (Ladd 1994).

**Moteurs de corps rigides.** Box2D (2D) et Rapier (Rust, 2D et 3D) gèrent les collisions, les liaisons et le blocage des axes un
par un (`LockedAxes` : translation en x, en y, rotation ; en 2D seuls x, y et la rotation comptent). OpenFOAM fait de même pour ses
corps à 6 DDL : contraintes `axis`, `line`, `orientation`, `plane` et `point`.

| Méthode                        | Exemples            | Paroi              | Corps légers                               | Ce qu'il faudrait changer ici                                 |
|--------------------------------|---------------------|--------------------|--------------------------------------------|---------------------------------------------------------------|
| maillage mobile                | OpenFOAM, Fluent    | exacte             | stable (couplage implicite)                | tout : hors de portée                                         |
| frontières immergées (forçage) | Uhlmann, Breugem    | diffuse, ordre 1–2 | ρ/ρ_f ≳ 0.3 à 1.2                          | une force par maille + forces de surface                      |
| mailles coupées                | Basilisk, Udaykumar | nette, ordre 2     | selon le couplage                          | transport, pression, thermique, GPU : lourd                   |
| porosité FAVOR mobile          | FLOW-3D GMO         | lisse, ordre 1     | selon le couplage                          | fractions d'aire et de volume partout                         |
| domaine fictif (une vitesse)   | Patankar, Carlson   | lisse, ordre 1     | inertie vue par la projection (à vérifier) | une « phase » rigide dans le mélange + projection de rigidité |
| monolithique                   | Batty, Gibou & Min  | ordre 1–2          | inconditionnel                             | matrice de pression avec les blocs des corps                  |

## 5. Faut-il restreindre les mouvements ?

**Pas dans l'architecture.** Tous les codes cités offrent le mouvement général, avec des contraintes par-dessus :
- OpenFOAM : `axis`, `line`, `plane`, `point`, `orientation` ;
- FLOW-3D : 6 DDL, point fixe, axe fixe ;
- Rapier : axes verrouillés un par un ;
- Chrono : charnières, glissières, ressorts.

Une contrainte ne coûte presque rien. En 2D, le mouvement du corps est (V_x, V_y, ω) :
- bloquer un axe, c'est mettre sa composante à zéro et ne pas l'intégrer ;
- un pivot, c'est une rotation pure autour d'un point fixe, avec le moment d'inertie I_G + M d² ;
- un mouvement imposé, c'est une loi x(t), y(t), θ(t) donnée.

**La restriction ne simplifie pas** les vrais problèmes du § 3 : géométrie, mailles qui changent de camp, couplage avec la pression,
contacts. Ce sont les mêmes pour un piston et pour un bouchon libre.

**Elle apporte** des cas utiles (piston, clapet, flotteur qui ne fait que monter et descendre) et des validations plus propres (un
seul DDL à comparer à une solution connue).

**Proposition.** Chaque corps a :
- un masque de DDL (x, y, rotation : libres ou bloqués) ;
- un pivot optionnel (le point fixe autour duquel il tourne) ;
- un mode : **libre** (couplé à l'écoulement), **imposé** (loi de mouvement : vitesse constante, oscillation, table temps →
  position) ou **fixe** ;
- plus tard : des butées (angle mini et maxi d'un clapet), des ressorts et des amortisseurs (amarrage).

Pour garder la simplicité, c'est l'ORDRE de mise en œuvre qui compte, plus que la restriction : d'abord le mouvement imposé (le
corps pousse le fluide, en sens unique : piston, palette, agitateur), puis le mouvement libre avec le masque.

## 6. Ce que je propose pour ce simulateur

### 6.1 Corps et géométrie

```rust
pub struct RigidBody {
    pub shape: Shape,                      // Disque { r } | Rectangle { w, h } | Polygone { sommets dans le repère du corps }
    pub material: usize,                   // indice dans reg.solids : ρ, cp, k, couleur
    pub pos: [f64; 2], pub angle: f64,     // centre de masse, orientation
    pub vel: [f64; 2], pub omega: f64,
    pub dof: Dof,                          // x, y, rotation : libres ou bloqués
    pub pivot: Option<[f64; 2]>,
    pub motion: Motion,                    // Libre | Fixe | Imposé(loi)
    pub temp: f64,                         // une température par corps au début
}
```

- La masse et l'inertie se déduisent de la forme et de ρ.
- À chaque pas, la position donne pour chaque maille la fraction **α_c** occupée par le corps, calculée exactement : polygone
  découpé par le carré de la maille ; pour le disque, polygone fin ou formule exacte. On a Σ α_c dx² = aire du corps, sans escalier.
- Aucun champ « corps » n'est advecté : la forme est recalculée depuis la position, sans diffusion numérique.

### 6.2 Couplage : une phase rigide dans le mélange (domaine fictif)

Le modèle actuel a déjà une vitesse par maille et la fermeture Σ m_k/ρ_k = 1. Le corps y entre comme une phase de plus, rigide et
incompressible. À chaque pas :

1. **Fermeture** : Σ_k m_k/ρ_k(p, T) + α_c = 1.
   - Quand le corps avance, α_c croît dans les mailles devant lui. L'écart de fermeture entre dans le second membre de la
     projection, comme aujourd'hui l'erreur de fermeture héritée, et la projection pousse le fluide hors de la maille. Derrière le
     corps, le fluide revient.
   - Il n'y a pas de maille « fraîche » ni « morte » : la fraction change continûment, et le transport conserve la masse et
     l'énergie du fluide.
2. **Quantité de mouvement** : sur les faces du corps, la masse volumique est celle du mélange, corps compris. La prédiction part de
   la vitesse rigide du pas précédent, plus la gravité.
3. **Projection** : inchangée. Le corps y est un « fluide » dense (ou léger) : la pression voit son inertie, donc la masse ajoutée
   est prise en compte sans itérer.
4. **Rigidification**, sur les faces couvertes par le corps (fraction α_f) :
   - quantité de mouvement P = Σ ρ_c α_f u_f dA et moment cinétique L = Σ ρ_c α_f (r × u)_f dA ;
   - V = P/M et ω = L/I, en mettant à zéro les axes bloqués (pivot : rotation pure) ;
   - puis u_f ← u_f + α_f (V + ω × r − u_f), une pondération par la fraction comme chez Kajishima et al. (2001) ;
   - en mouvement imposé, V et ω sont donnés par la loi.
5. **Mouvement** : la position et l'angle avancent avec (V, ω), plus les forces de contact (§ 6.3). La force du fluide, à afficher
   et à mesurer, vaut M dV/dt − M g − contacts.
6. **Pas de temps** : la vitesse de surface du corps, |V| + |ω| r_max, entre dans le CFL.

**Pourquoi cette méthode.**
- C'est celle qui change le moins le solveur : pas de nouvelle condition à la limite dans la projection, pas d'intégrale de surface,
  pas de terme dans la matrice.
- Elle est lisse (fractions).
- Elle traite la masse ajoutée par la projection.

**Ses limites.**
- Le non-glissement est étalé sur une maille, et la traînée est d'ordre 1 : il faudra une dizaine de mailles ou plus dans le
  diamètre pour une traînée juste à quelques pour cent (à mesurer).
- Les corps minces sont mal rendus.
- La rigidification après la projection laisse une petite erreur de volume à la paroi, que la fermeture corrige au pas suivant.

**À vérifier tôt** : un corps nettement plus léger que l'eau (liège). Si ce n'est pas stable, on se replie sur le couplage
monolithique (Gibou & Min 2012) : les vitesses des corps deviennent des inconnues de la projection (trois par corps).

**Ce que l'étape 1 a changé à ce schéma : les ouvertures des faces.** La limite ci-dessus (rigidifier APRÈS une projection qui ne
voit pas le corps laisse une erreur de volume à la paroi) est grave ici. Dans l'eau, très raide (Tait), une erreur de volume de 1e-6
fausse la pression de 2 kPa. La projection sait donc où est le corps :
- chaque face est ouverte au fluide à A = 1 − α (α de la plus couverte de ses deux mailles ; 0 si l'une est entièrement couverte) ;
- la vitesse corrigée de la face est A (u* − dt/ρ ∇p) + (1 − A) V_corps (avec V_corps = 0 pour un corps fixe), et la matrice de
  pression a les mêmes coefficients A dt/ρ ;
- la fermeture Σ m/ρ + α = 1 est donc exacte autour des corps, comme en porosité FAVOR. Le « une seule place où la face est fermée
  et à quelle vitesse » écarté à l'étape 0 revient sous cette forme fractionnaire.

La vitesse de face est alors la vitesse débitante : le flux de volume par unité de face. Le transport (PLIC), la percolation, la
conduction et la diffusion passent par les mêmes ouvertures. Comme une maille couverte à 1 − φ a toutes ses faces ouvertes au plus à
φ, conductance et capacité y diminuent ensemble, et les schémas explicites gardent le pas du fluide pur (sans cela, la conduction
s'emballait sur la trace d'une maille couverte).

**Ce que l'étape 2 a ajouté : déplacer le fluide balayé.** Pour un corps qui avance, l'ouverture 1 − α a un défaut : la face par
laquelle le fluide d'une maille presque couverte doit sortir se ferme à mesure que la maille se couvre. Le dernier fluide passait
donc par une fente de plus en plus étroite, et la pression nécessaire tendait vers l'infini : Δp ≈ ρ V dx / (A dt), déjà 6 kPa
dans l'air pour une fente A = 1e-5, un piston à 5 cm/s, des mailles de 1 cm et un pas de 10 ms (estimation).
- **Ouvertures exactes, essayées et écartées.** On a d'abord essayé la part exacte de chaque face hors du corps (segment découpé par
  le corps). Mais une petite maille dont une face reste grande ouverte voit passer plus de fluide qu'elle n'en contient : erreurs de
  fermeture jusqu'à 6 % autour d'un disque fixe. On garde donc 1 − α.
- **Fluide porté par les faces (depuis le 2026-12-03).** Le fluide qui avance avec le corps passe chaque face au débit du mélange
  fluide + corps, moins l'aire exacte du corps qui la traverse pendant le pas (`carry_fluid`, § 8 « Bilan de volume des mailles
  balayées ») : la place que le corps prend ou rend à une maille est compensée face par face, et la projection ne tient que la
  divergence de la vitesse du mélange. Une maille que les corps ferment presque entièrement donne le fluide qui n'a pas pu en sortir
  à sa voisine du côté du fluide. (Avant, le fluide balayé dans une maille passait aussitôt à UNE voisine, celle du côté opposé au
  corps, comme en redistribution des « petites mailles » des méthodes à mailles coupées : juste en somme, faux maille par maille,
  d'où un bruit de pression sur les corps en mouvement.)
- **Travail du corps.** La place que le corps balaie travaille avec la compression du fluide (`pressure_work`), à la pression
  moyenne du pas, ½ (p avant + p après la projection), plus l'écart entre la place balayée pendant le pas et celle que la
  projection précédente avait prévue. Sans travail, le gaz qu'un piston comprime ne chauffait que de 5 % au lieu de 15 %.
- **Entraînement.** Sur une face bordée par une maille couverte, le fluide est entraîné à la vitesse du corps :
  vitesse débitante A (u* − dt/ρ ∇p) + A (1 − A) V_corps (non-glissement étalé sur une maille). Depuis le 2026-12-04, sur les
  faces au moins à moitié ouvertes, le fluide garde son glissement par rapport au corps d'un pas à l'autre : (1 − A) (u/A − V_corps)
  s'ajoute au débit prédit (`cut_face_slip`, § 8 « Glissement des faces coupées »).
- **Pas de temps.** La vitesse de surface des corps entre dans le CFL.

**Ce que l'étape 3 a ajouté : les corps libres, en couplage MONOLITHIQUE.** La rigidification après coup (domaine fictif) ne
convenait plus : la projection ne voit pas l'intérieur des corps (ouvertures 1 − α). La vitesse d'un corps libre est donc une
inconnue de la projection, comme chez Batty et al. (2007) et Gibou & Min (2012).
- **Volume balayé anticipé.** Le volume que le corps balaiera au pas suivant, dt J·V, entre dans le bilan des mailles. J est la
  sensibilité de la divergence du mélange fluide + corps à la vitesse du corps, sur les faces dont il porte une part
  (`body_face_sensitivities` ; avant le 2026-12-03, celle du volume de chaque maille, routée vers la maille qui recevait le fluide
  déplacé).
- **Force de pression.** −Σ p_m J_bord,m : chaque morceau du bord (normale × longueur, et son moment) compte pour la maille m du
  côté du fluide (travail virtuel), plus l'écart hydrostatique ρ_m g·(x − x_m) entre le centre de cette maille et le bord, intégré
  exactement le long du bord : la poussée d'Archimède est exacte où que soit le corps dans ses mailles. (Une force comptée par les
  faces, J_bord = J, système exactement symétrique, s'écartait de 2.4 % de la force exacte du bord : un corps aussi dense que l'eau
  recevait un coup au premier pas.)
- **Système résolu.** Matrice A + (dt/dx²) J W J_bordᵀ (W : mobilité du corps dans ses mouvements permis), la jacobienne exacte
  du système couplé : le volume que le corps apporte aux mailles dépend de sa vitesse par J, sa vitesse de la pression par
  W J_bordᵀ. De rang 3 par corps en plus, non symétrique (J ≠ J_bord) : GMRES, préconditionné à droite par le même V-cycle, la
  résout (`gmres`, mp_pressure.rs) avec quelques itérations de plus, et Newton converge en deux itérations, comme sans corps.
  Jusqu'au 2026-12-10, la matrice était A + (dt/dx²) J W Jᵀ, symétrique, résolue par le gradient conjugué : Newton ne rattrapait
  l'écart entre J et J_bord que linéairement, souvent au plafond de ses 4 itérations (AUDIT.md N1). La masse ajoutée est
  implicite : un corps quatre fois plus léger que l'eau (liège) est stable, alors que le couplage explicite, essayé en
  comparaison, diverge.
- **Frottement.** Les contraintes visqueuses sont calculées sur la vitesse du MÉLANGE fluide + corps des faces, u + (1 − A) V_corps
  (l'intérieur d'un corps qui bouge n'est pas un fluide au repos), et intégrées sur la part du corps des faces qu'il porte ; leur
  dépendance linéaire en V est implicite. Un premier essai faisait payer au corps la quantité de mouvement que la projection donne
  au fluide qu'il entraîne : c'était compter deux fois l'inertie de ce fluide, déjà dans la masse ajoutée (C_a mesuré 1.4 à 1.9).
- **Conditions de pas.** La surface d'un corps libre parcourt au plus 0.15 maille par pas. Près d'un corps qui bouge, la viscosité
  reste explicite : la viscosité implicite ne voit pas sa vitesse, et un disque dans l'huile faisait exploser les pas plus longs.
- **Fluide collé au corps (tout corps en mouvement, imposé ou libre).** Le transport des masses ne voit que le débit relatif
  u − A V_corps (`body_attached_flux`) ; le fluide qui avance avec le corps passe ensuite les faces avec lui (`carry_fluid` depuis
  le 2026-12-03, le déplacement géométrique `push_fluid` jusque-là), et les bilans de volume (divergence de la projection, travail
  de pression) voient la vitesse du mélange. Avant la correction du 2026-11-25, ce fluide sortait deux fois de la maille qu'il
  quitte, une fois transporté et une fois déplacé, et la projection le freinait devant le corps. Révélateur : un disque qui avance
  à la vitesse du courant, où toute force est un défaut, avait le fluide qui le borde à 0.8 V et une traînée de 2.4 ½ρU²d.
- **Quantité de mouvement du mélange.** Le transport de la quantité de mouvement porte la vitesse du mélange w = u + (1 − A)
  V_corps, régulière (rigide dans les corps) ; le débit s'en déduit ensuite avec la position des corps après leur pas
  (`mixture_to_flux`). Le débit, nul dans le corps et réduit à A V au bord, ne se transporte pas comme une vitesse.

### 6.3 Contacts

Fait à l'étape 4 (`mp_contacts.rs`, § 8).
- Contact SOUPLE, comme dans la méthode des éléments discrets : force normale F_n = k (δ − δ0) − c v_n, jamais attractive, et
  frottement de Coulomb régularisé |F_t| ≤ μ F_n, contre les bords du domaine, les solides fixes (sommets du corps dans une maille
  solide ou près d'elle, coins SAILLANTS des mailles solides dans le corps ou près de lui) et les autres corps (axes séparateurs
  pour les polygones convexes, distance exacte entre deux disques).
- **Peau de contact** : la répulsion commence dès que l'écart passe sous 0.4 maille, δ = 0.4 maille − écart. Un corps posé repose
  donc à environ 0.3 maille de ce qui le porte, et le film de fluide entre deux surfaces garde au moins cette épaisseur. Les
  méthodes à domaine fictif font de même (zone de répulsion d'une maille environ, Glowinski et al. 1999). Sans peau, le film sous un
  bloc posé à plat ne faisait que quelques microns, et la température y devenait négative (§ 8).
- **Un ressort par contact** (corps, obstacle), réglé au début du contact sur la vitesse d'approche : k = m ω², avec
  ω = max(√(g/δ_max), v_n/δ_max) et δ_max = 0.1 maille ; m est la masse effective au point de contact, rotation comprise (et celle
  des deux corps s'ils sont libres). La pénétration reste de l'ordre de δ_max, au repos sous la pesanteur comme à l'impact. Le
  ressort est gardé tant que le contact dure : il est raidi si l'approche s'accélère (un bloc posé qu'un autre vient frapper) et
  détendu vers √(g/δ_max) une fois le corps posé. Aucun changement ne rend d'énergie au corps : la force est continue quand on
  raidit, l'énergie du ressort ne croît pas quand on détend (décalage δ0). Le ressort part de zéro là où le contact est vu.
- **Pas de temps** : au moins 8 pas par période de contact, à l'approche (pénétration bornée avant que le contact ne commence)
  comme pendant le contact (`contact_dt_bound`). Pas de sous-pas : le corps reste résolu avec la pression.
- **Amortisseur** implicite, à l'approche seulement, réglé pour donner le coefficient de restitution e du corps au schéma réel
  (`damping_for_restitution`, dans l'ordre du calcul) ; le fluide amortit en plus.
- Le ressort et le frottement sont explicites ; ils entrent dans l'équation des corps libres avec la pesanteur, résolue avec la
  pression (§ 6.2). L'amortisseur s'ajoute à l'inertie du corps. Pour deux corps libres, la vitesse de l'autre est celle du pas
  précédent.
- Plus tard, si les contacts se compliquent (liaisons entre corps, grands empilements) : Rapier (`rapier2d`, en Rust) pour les
  corps, le fluide restant ici.

### 6.4 Chaleur

- Au début, une température par corps (capacité M cp). Elle échange avec le fluide des mailles qu'il couvre, par une conductance
  proportionnelle à la longueur de paroi dans la maille (k du fluide sur une demi-maille). C'est valable pour un corps métallique,
  dont le nombre de Biot est faible.
- Fait à l'étape 5 (`mp_body_heat.rs`, § 8) : à travers le morceau de bord de longueur L dans la maille c, conductance L k_h / dx,
  k_h moyenne harmonique des conductivités du corps et du fluide (une demi-maille de chaque côté : la même qu'entre une maille
  solide et sa voisine fluide), partagée entre les groupes de fluide de la maille au prorata de leur volume. Résolu implicitement,
  corps et mailles ensemble, en forme close : la trace de fluide d'une maille presque couverte prend la température du corps sans
  sous-pas, et l'énergie que cède le corps est exactement celle que reçoit le fluide. Les corps échangent l'un après l'autre : une
  maille que bordent plusieurs corps (pièces d'un mécanisme qui se chevauchent) part, pour chacun, de la température que lui ont
  laissée les précédents.
- Plus tard : un champ de température attaché au corps (une grille dans son repère) et la conduction interne.

### 6.5 Avec le reste

- **Surface libre** : les fractions des fluides sont renormalisées sur la partie ouverte de la maille, comme pour les grains
  (`agn`).
- **Grains** : la fermeture les pousse hors du corps comme le fluide. Pour le frottement, le corps est une paroi mobile
  (non-glissement à sa vitesse).
- **Cellules spéciales, percolation, chimie** : pas dans les mailles d'un corps au début ; les corps sont inertes (ni fusion ni
  combustion).
- **GPU** : la même logique que le CPU, comme pour le reste. Un noyau recalcule les fractions (formes simples), des réductions (une
  par corps) font la rigidification, et le mouvement des corps tient en quelques nombres.
- **État, interface, protocoles** : l'état complet passe en version 12 ; il faudra des scénarios, un outil « Corps » dans la
  fenêtre, et des commandes dans le protocole d'expérience (EXPERIENCES.md), par exemple :
  - `corps disque (0.2, 0.3) rayon 2 cm "Glace" libre`
  - `corps rect … "Acier" pivot (x, y)`
  - `corps … imposé vitesse (0.1, 0) m/s`

## 7. Étapes et validation

| Étape             | Contenu                                                                                                                                                                                                                                      | Validation                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
|-------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 0 (faite)         | préparer (§ 8) : géométrie exacte, fractions, contraintes, fermeture, état, rendu ; aucun résultat changé                                                                                                                                    | Σ α dx² = aire (1e-12) quels que soient la position et l'angle ; empreintes physiques des 18 scénarios identiques au bit près                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| 1 (faite)         | corps fixes : poser un corps chasse le fluide (trace dans les mailles couvertes) ; ouvertures des faces dans la projection, le transport, la percolation, la conduction et la diffusion ; commande `corps`, outil de la fenêtre d'expérience | fermeture à 1e-9 après la pose ; eau au repos autour de deux corps : 1.8e-7 m/s, pression à 3 mPa près ; canal autour d'un disque : débit identique entrée / disque / sortie, passages à 0.284 m/s (0.273 attendus), rien n'entre dans le corps ; barrage contre un muret et un disque : masse d'eau à 4e-16, aucun pas refait                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| 2 (faite)         | mouvement imposé : vitesse et rotation constantes, oscillation sinusoïdale, pivot ; fluide balayé déplacé, travail p·dV, entraînement                                                                                                        | piston dans un tube d'air fermé : γ = 1.4014 par la pression et 1.3990 par la température (attendu : 1.40), masse de gaz à 2e-7 ; disque tiré dans l'eau : la pression d'une sonde saute de 1.5 Pa au plus quand il traverse les mailles, masse d'eau à 2e-16 ; palette sur pivot : eau brassée à 0.11 m/s près des bouts (ω r = 0.11) ; lois intégrées exactement (une oscillation revient pile à son départ)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| 3 (faite)         | mouvement libre + masque de DDL et pivot ; couplage monolithique pression–corps ; force du fluide sur tout corps (mesurable)                                                                                                                 | corps de la densité de l'eau immobile (2 µm en 1 s, force du fluide = poids à 6 chiffres) ; chute dans l'air : vitesse à 0.1 % ; masse ajoutée d'un disque lâché dans l'eau : C_a = 0.91 au premier pas, puis 0.95 à 1.02 jusqu'au 40e (1 attendu ; 1.15 au 40e avant le 2026-12-04), d'un disque accéléré : 0.95 après 1.42 au premier pas ; flotteurs : tirant d'eau à 0.7 mm près (bois 0.6, liège 0.24), oscillation qui s'amortit ; pendule dans l'air : période à 0.03 % ; clapet flottant redressé à la verticale ; traînée d'un disque FIXE à Re 20 / 40 : −3 % / −1 % de Dennis & Chang (1970) ; disque TIRÉ à Re 20 : C_D 1.96 dans un domaine de 45 × 15 diamètres, 2.09 et 2.17 à 10 et 20 mailles par diamètre dans un canal de 10 diamètres, qui relève la traînée d'environ 0.13 (Dennis & Chang : 2.05) ; disque qui suit le courant : force < 0.001 ½ρU²d ; disque qui sédimente dans l'huile : vitesse limite à +3.7 %, sans dérive (bilan de volume refait le 2026-12-03, glissement des faces coupées le 2026-12-04 ; avant : C_D 2.68 et 1.61, ±10 ½ρU²d, −23 %) |
| 4 (faite)         | contacts contre les bords, les solides fixes et les autres corps ; ressort par contact, peau de contact ; restitution et frottement par corps                                                                                                | rebond d'un disque d'acier dans l'air : e = 0.803 (0.8 visé) ; choc frontal de deux disques : restitution 0.777 (0.8), quantité de mouvement à 0.1 % ; disque posé au fond d'une cuve d'eau : 2.6e-6 m/s ; bloc lâché penché sur une étagère solide : à plat (0.00°), immobile ; petit bloc lâché sur un grand : empilement immobile (1e-5 m/s) et à plat ; aucun pas refait. Pas fait : rebond dans un liquide selon le nombre de Stokes (Gondret et al. 2002, sphères)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| 5 (en partie)     | chaleur des corps (une température par corps), GPU, protocole                                                                                                                                                                                | corps chaud aligné sur la grille et même carré en mailles solides d'acier, dans l'eau sans pesanteur : refroidissements identiques à 0.4 % près pendant 10 s, énergie conservée à 3e-4 de la chaleur échangée ; disque d'acier à 80 °C dans l'eau sous la pesanteur : l'eau chauffée monte, énergie à 3e-5. corps fixes et à mouvement imposé sur le GPU : accord CPU / GPU à l'arrondi f32 près (§ 8) ; corps libres sur le GPU : à faire                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| plus tard         | fonte d'un bloc de glace, combustion d'une bûche, liaisons, butées, ressorts, formes non convexes                                                                                                                                            |                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |

## 8. Journal de ce qui est fait (2026-11-24 → 12-16)

**Étape 0 (préparer l'architecture sans changer un résultat, faite le 2026-11-24).**

1. **`mp_bodies.rs`**, testé à part (6 tests) :
   - corps rigide `RigidBody` (forme, matériau, position, angle, vitesses, axes libres `Dof`, pivot, mode `Motion` : libre, fixe,
     imposé ; température) ;
   - formes convexes : disque (polygone régulier de 96 côtés, de même aire : écart au cercle < 0.04 % du rayon), rectangle,
     polygone convexe (vérifié, recentré sur son centre de masse) ;
   - aire et moment d'inertie exacts ;
   - fraction de chaque maille couverte, par découpage exact du polygone par le carré de la maille (Sutherland–Hodgman) :
     Σ α dx² = aire à 1e-12 près, quels que soient la position et l'angle ;
   - vitesse d'un point du corps, mouvement permis (`constrained_velocity` : axes bloqués, pivot avec le théorème de Huygens,
     imposé, fixe), avance (rotation exacte autour d'un pivot).
2. **`MultiphaseSim`** : `bodies` (vide), `body_frac` (nul), recalculée par `update_body_fractions` ; état complet en version 12
   (corps et fractions enregistrés et vérifiés au chargement) ; instantané du pas (retour arrière du filet de sécurité).
3. **Point d'entrée du domaine fictif dans le solveur** : la fraction de corps compte dans la fermeture, Σ m/ρ + α_c = 1. Elle
   entre dans `cell_volume` (erreur héritée, changement de phase, cavités) et dans `cell_closure_g` (itérations de Newton),
   seulement s'il y a des corps.
4. **Rendu** : la part de chaque maille couverte par un corps prend la couleur de son matériau (ou de sa température), bords
   lissés par la fraction. Les infos de maille donnent la fraction.
5. **GPU** : `gpu_unsupported_reason` refuse les scènes avec des corps (calcul sur le CPU, la raison est affichée). Depuis le
   2026-12-16, seulement celles qui ont un corps libre ou un mécanisme libre (§ 8, « Corps fixes sur le GPU » et « Corps à
   mouvement imposé sur le GPU »).

**Écart au plan d'origine.** Le point « un seul endroit qui dit si une face est fermée et à quelle vitesse » n'a pas été fait : il
ne sert pas le domaine fictif retenu au § 9. Dans un corps, les faces restent ouvertes et portent sa vitesse rigide ; c'est la
rigidification (étape 1) qui l'impose. Ce point ne reviendrait qu'avec le repli monolithique.

**Non-régression.** Les empreintes de l'état PHYSIQUE (masses, énergies, températures, pression, vitesses, grains, flammes, bilans)
des 18 scénarios, en 80 × 60 et 160 × 120 après 20 pas (`cpu_physics_fingerprints`), sont identiques avant et après au bit près.
Les empreintes de l'état complet (`cpu_state_fingerprints`), elles, changent forcément : l'état a deux champs de plus.

**Étape 1 (corps fixes, faite le 2026-11-24).**
- `add_body` chasse le fluide du volume du corps : masses et énergies ramenées à 1 − α, composition et température gardées, une
  trace de 1e-6 dans les mailles entièrement couvertes. `clear_bodies` rend le fluide.
- Les ouvertures des faces (§ 6.2) entrent dans la projection, le transport, la percolation, la conduction et la diffusion des
  espèces.
- La commande `corps disque | rect | polygone … "matériau" [angle a]` des protocoles (EXPERIENCES.md) et l'outil « Corps rigide
  fixe » de la fenêtre d'expérience (disque au clic, rectangle tiré) posent les corps.
- La « masse du corps dans ρ » prévue au départ n'est pas utile pour un corps fixe : la part couverte ne bouge pas, seule l'inertie
  du fluide compte. Elle reviendra avec les corps libres.
- Le corps n'échangeait pas encore de chaleur avec le fluide (fait à l'étape 5 : il échange avec le fluide qui le borde ; la trace
  des mailles entièrement couvertes reste isolée). Les grains ne le voient pas encore : leur sédimentation ignore les corps.
- Tests (`mp_bodies.rs`) : fermeture après la pose, eau au repos, canal autour d'un disque, barrage contre deux corps ; commande et
  outil ; empreintes physiques des 18 scénarios toujours identiques au bit près.

**Étape 2 (mouvement imposé, faite le 2026-11-24).**
- Loi `Motion::Imposed` : vitesse et rotation constantes plus une oscillation sinusoïdale de période donnée, éventuellement autour
  d'un pivot. `move_imposed` l'intègre exactement : l'oscillation revient pile à son point de départ, quel que soit le pas.
- À chaque pas, après le transport, les corps avancent (`move_bodies`), le fluide balayé est déplacé avec le travail du corps
  (`push_fluid`, § 6.2 ; depuis le 2026-12-03, porté par les faces, voir « Bilan de volume des mailles balayées » plus bas), et la
  vitesse du corps aux faces bordées par une maille couverte sert à l'entraînement dans la projection.
  Le retour arrière du filet de sécurité remet les corps à leur place.
- Commande `corps … vitesse (vx, vy) | rotation ω | oscillation (vx, vy) période T | oscillation rotation ω période T | pivot (x,
  y)` (EXPERIENCES.md). Exemples : `experiences/piston.exp` (adiabatique), `experiences/vagues.exp` (batteur à vagues). État complet
  en version 13.
- Depuis l'étape 3, la force du fluide sur un corps imposé est calculée et mesurable, et le mouvement imposé profite des corrections
  du fluide collé au corps (§ 6.2). Effets : disque tiré dans l'eau, saut de pression d'un pas 9.9 Pa au lieu de 1.5 (le routage du
  fluide balayé vers une seule voisine fait encore du bruit, § 8) ; palette 0.119 m/s au lieu de 0.114 ; piston identique au bit
  près. Depuis le bilan de volume du 2026-12-03 : saut de 0.23 Pa, palette 0.118 m/s.

**Étape 3 (corps libres, faite le 2026-11-25).**
- Corps `Motion::Free` : axes bloqués un par un (`Dof`), pivot, masse volumique propre (`rho`, état complet en version 14).
  `move_bodies` les avance à la vitesse de la projection précédente (saute-mouton à pas variable depuis le 2026-12-16, plus bas).
  Un corps libre s'arrêtait net contre un bord du domaine ou un solide ; depuis l'étape 4, les contacts le repoussent, et l'arrêt
  net ne sert plus que de sécurité (au-delà d'une demi-maille).
- Projection (`mp_pressure.rs`, `BodyCoupling`, `BodyLowRank`) : voir § 6.2. La force du fluide sur chaque corps est dans
  `body_force` (le frottement à part dans `body_force_visc`), celle des contacts dans `body_contact` (amortisseur évalué à la
  vitesse obtenue), celle d'une loi en formule dans `body_applied`. Mesures : `corps n x | y | angle | vx | vy | rotation | fx |
  fy | couple`, les forces suivies au choix de `contact`, `loi` ou `total` (avec le poids : M a, au pas près).
- Commande `corps … libre [bloqué x | y | rotation] [pivot (x, y)] [vitesse …] [masse volumique ρ]` (EXPERIENCES.md). Exemples :
  `experiences/flotteurs.exp` (bois et liège), `experiences/clapet.exp`.
- Deux défauts trouvés en route, sur une cuve FERMÉE pleine d'huile où coule un disque (son niveau de pression ne tient qu'à la
  compressibilité) :
  - le volume que le corps vient de déplacer, anticipé par la projection précédente, était pris pour une erreur de fermeture
    héritée et seulement en partie corrigé au-delà de 10 % : le niveau oscillait de ±5 kPa ;
  - la pression des mailles ENTIÈREMENT couvertes, qui ne tient qu'à la trace de fluide, bondissait au moindre écart de volume et
    tombait au plancher ; la cavité, comblée de gaz, partait dans le sillage et le calcul divergeait.
  Corrigés : `push_src`, et `body_trace` (pression non résolue, reprise de la voisine quand le corps découvre la maille). Il restait
  un niveau qui oscillait de quelques kPa dans une cuve fermée pleine de liquide (±26 kPa au départ dans l'eau) ; depuis le
  2026-12-03, la place balayée est compensée face par face, ce n'est plus une erreur de fermeture (`push_src` disparaît) : ±1 kPa.
- Validations : § 7. Diagnostics (`--ignored`) : `added_mass_of_a_disc_diag`, `imposed_acceleration_force_diag`,
  `drag_of_a_fixed_disc_diag`, `towed_drag_resolution_diag`, `co_moving_disc_diag`, `settling_disc_diag`.
- **Traînée d'un corps EN MOUVEMENT (corrigée le 2026-11-25).** Dans la première version, même disque, Re = 20, 10 mailles par
  diamètre : fixe dans un courant C_D = 1.83 (frottement 0.57, pression 1.25 ; Dennis & Chang : 2.05), mais tiré dans le fluide au
  repos C_D = 4.3, et l'écart croissait quand on raffinait (6.7 à 20 mailles) et quand le pas diminuait. Cause : le fluide collé au
  corps comptait deux fois (§ 6.2). Après correction :
  - disque tiré à Re = 20 : C_D = 2.68 à 10 mailles par diamètre (frottement 0.80, pression 1.88), 1.61 à 20 mailles (frottement
    0.35, pression 1.26) — l'écart décroît maintenant avec la maille, la pression rejoint Dennis & Chang (≈ 1.24) ;
  - disque tiré, domaine de 45 × 15 diamètres : C_D = 2.47 à Re = 20 et 2.36 à Re = 40 (fixe : 1.83 et 1.38) ;
  - disque qui sédimente dans l'huile (Re visé 20) : 0.109 m/s pour 0.142 (−23 %, Re 15), au lieu de 0.065.
  Restent : le frottement, trop faible à 20 mailles (non-glissement étalé sur une maille), et un bruit de pression sur les corps en
  mouvement dans l'eau (force d'un disque qui suit le courant qui varie de plusieurs ½ρU²d d'un pas à l'autre). Répartir le volume
  balayé entre les voisines, au prorata du débit collé qui sort par chaque face, améliorait la traînée (2.36) mais cassait un
  flotteur à la ligne d'eau (mailles mêlées d'eau et d'air) : écarté. Diagnostic : `co_moving_disc_diag` (disque qui suit le
  courant), `co_moving_steps_diag` (le même, pas à pas). Depuis le 2026-12-03 (« Bilan de volume des mailles balayées », plus bas) :
  frottement 0.74 à 20 mailles, plus de bruit.
- Ce bruit, examiné le 2026-11-27 : ce n'est pas du hasard mais une fonction de la place du disque dans sa maille (dans l'eau, à
  10 mailles par diamètre : ≈ −10 ½ρU²d quand son centre est à 0.1–0.2 maille, +8 à 0.45 maille, et ainsi à chaque maille
  traversée), avec des pressions de ±100 Pa, de l'ordre de ρ U dx / dt — le volume que le corps vient de balayer, chassé en un pas.
  - Ni le routage vers UNE voisine : réparti entre les voisines au prorata de −∇α_corps·e (un bord oblique à 45° pousse moitié par
    moitié), le fluide balayé donne les mêmes écarts (−7 à +11 ½ρU²d) ;
  - ni l'ouverture des faces 1 − max(α_a, α_b) : la part géométrique de chaque face hors du corps donne aussi −12 à +9.
  - Ce qui le réduit : anticiper, pour un corps à mouvement imposé (et une pièce menée), le volume qu'il balaiera au pas suivant,
    comme pour un corps libre (dt J·V dans le second membre, `push_src` pour ne pas le compter comme une erreur) — écarts de −2 à +1
    ½ρU²d, cinq fois moins. Mais une partie du volume est alors comptée deux fois : le disque qui suit le courant subit en moyenne
    −1 ½ρU²d, et la traînée du disque tiré à Re = 20 passe de 2.68 à 3.44 : écarté. Piste : le même double compte (débit collé,
    volume anticipé, `push_src`) expliquerait le disque libre qui sédimente 23 % trop lentement ; il faut refaire le bilan de volume
    d'une maille que le corps balaie. Fait le 2026-12-03 : voir « Bilan de volume des mailles balayées » plus bas (C_D 2.06 et 2.11
    à 10 et 20 mailles, disque qui suit le courant à moins de 0.001 ½ρU²d, disque libre à +7 %).
- Pas encore : grains, GPU. La masse ajoutée apparente d'un disque lâché croissait d'un pas à l'autre (0.91 au premier pas, 1.15
  au 40e) : corrigé le 2026-12-04, voir « Glissement des faces coupées » plus bas.

**Étape 4 (contacts, faite le 2026-11-25).**
- `mp_contacts.rs` (§ 6.3) : détection (`contacts`) contre les bords, les solides fixes et les autres corps ; un ressort par contact
  (`ContactSpring`, gardé dans l'instantané du pas pour le retour arrière) ; forces (`contact_forces`) ; borne du pas
  (`contact_dt_bound`). Dans `body_couplings`, le ressort et le frottement s'ajoutent à la pesanteur, l'amortisseur à l'inertie.
- Commande `corps … libre rebond e frottement μ` (0.5 et 0.3 par défaut ; entre deux corps, la moyenne des deux), EXPERIENCES.md.
  État complet en version 15. Exemple : `experiences/rebonds.exp` (disques qui rebondissent dans l'air et dans l'eau).
- Défauts trouvés en route :
  - une raideur qui suivait le pas ne rendait pas à la détente l'énergie de la compression (rebond à 0.29 pour e = 0.8) → ressort
    figé pendant le contact ;
  - un amortisseur explicite renvoyait le corps plus vite qu'il n'arrivait au-delà de ζ ≈ 0.5 (arrivé à 1.9 m/s, reparti à
    11 m/s) → amortisseur implicite ;
  - le premier calibrage de l'amortisseur faisait entrer le corps d'un pas entier dans l'obstacle avant toute force : à 8 pas par
    période, l'énergie de cette seule entrée renvoyait le corps à e ≈ 0.85, l'amortisseur partait en butée, et le rebond dépendait
    de l'instant d'entrée (de 0.01 à 0.82 pour 0.8) → calibrage dans l'ordre du calcul, ressort qui part de zéro là où le contact
    est vu ;
  - sous un bloc posé à plat sur des mailles solides, seize ressorts en parallèle (tous les coins de mailles le long de la surface)
    → coins saillants seulement ; sans la rotation dans la masse effective, un contact en coin oscillait deux à trois fois trop vite
    et le ressort explicite s'emballait ;
  - de l'eau fuyait à travers les bords du domaine par le débit collé au corps sur les faces de bord → faces intérieures seulement ;
  - deux blocs empilés : le contact entre les blocs prenait la raideur du contact bloc-sol (une raideur par corps au lieu d'une par
    contact) ; le signe de l'amortisseur sur le second corps d'une paire était inversé (le bloc du dessus relancé quand celui du
    dessous s'enfonçait) ; détendre un ressort en gardant sa force rendait de l'énergie (+20 % par détente au fond d'un rebond) ;
  - le film de fluide sous un bloc posé à plat ne faisait que quelques microns ; à chaque frémissement du bloc, son volume variait
    de plusieurs fois le sien en un pas, et la détente y rendait la température négative (pas refaits sans fin, bloc relancé jusqu'à
    0.8 m/s, deux blocs empilés non calculés en 25 minutes) → peau de contact. Les blocs empilés se calculent maintenant en 199 pas
    (5 s).
- Validations : § 7.
- Limites : formes convexes seulement ; un corps posé reste à ~0.3 maille de ce qui le porte (peau) ; la vitesse de l'autre corps
  d'une paire libre est celle du pas précédent (choc de deux disques à 0.777 pour 0.8) ; le film de fluide entre deux surfaces
  n'est pas résolu (pas de lubrification : le rebond dans un liquide ne faiblit que par la traînée, comparaison avec Gondret et al.
  à faire).

**Étape 5, chaleur des corps (faite le 2026-11-26).**
- `mp_body_heat.rs` (§ 6.4) : `exchange_body_heat`, après la conduction du pas, pour tous les corps (fixes, imposés, libres). La
  température du corps (`RigidBody::temp`, déjà dans l'état complet) colore son rendu.
- Commande `corps … à T` (température de départ, sinon celle du fluide ambiant) et mesure `corps n température` (EXPERIENCES.md).
  Exemple : `experiences/bille_chaude.exp` (disque d'acier chaud qui coule dans l'eau froide).
- Validations (§ 7, `mp_body_heat.rs`) :
  - un corps carré d'acier de 1 cm aligné sur la grille, et le même carré en mailles solides d'acier, à 80 °C dans l'eau à 20 °C
    sans pesanteur (conduction seule) : refroidissements identiques à 0.38 % près pendant 10 s (60 → 36.8 K au-dessus de l'eau ; le
    bloc a sa conduction interne, Biot ≈ 0.07), énergie totale conservée à 2.7e-4 de la chaleur échangée ;
  - disque d'acier fixe à 80 °C dans l'eau sous la pesanteur : il refroidit sans jamais se réchauffer (72.5 °C après 8 s), l'eau
    chauffée monte (la chaleur reçue est centrée 3 mm au-dessus du disque), énergie à 2.6e-5.
- Bilans : la « cuve vide » est OUVERTE en haut ; de l'eau qui l'emplit jusqu'au bord en sort en se dilatant, avec son énergie
  (comptée depuis 0 K) : les essais laissent une couche d'air en haut.
- Effet sur le piston de l'étape 2 : γ = 1.394 par la pression et 1.392 par la température (1.401 et 1.399 avant) ; le piston
  d'acier, à 20 °C, prend un peu de la chaleur de compression.
- Limite : la convection naturelle autour d'un corps est sous-résolue à 10 mailles par diamètre. Le disque à 80 °C échange
  h ≈ 250 W/(m²·K) de 4 à 8 s, quand la corrélation de Churchill–Chu donne ≈ 1400 en régime établi : la couche limite thermique
  (≈ 0.5 mm) est plus fine que la maille (2 mm), et les ouvertures prudentes des faces freinent l'eau chauffée au contact du corps.
  La conduction, elle, est exacte (même échange qu'une paroi solide).

**Mécanismes : bielle-manivelle (fait le 2026-11-27).**
- `mp_mechanism.rs` : un vilebrequin (manivelle autour d'un axe fixe), une bielle et un piston qui glisse le long de l'axe de son
  cylindre. Les trois pièces sont des corps MENÉS (`Motion::Driven`, état complet en version 18) : leur pose découle exactement de
  l'angle θ du vilebrequin (axe du piston à s(θ) = r cos θ + √(l² − r² sin² θ)) ; le fluide les voit comme des corps à mouvement
  imposé, et la force qu'il exerce sur chacune est relevée à chaque projection.
- Mené à vitesse imposée (compresseur), ou libre (moteur) : M(θ) θ̈ + ½ M′(θ) θ̇² = Q (Lagrange, un degré de liberté), M(θ) =
  I_volant + Σ (m |dG/dθ|² + I (dφ/dθ)²), Q = Σ (F · dG/dθ + Γ dφ/dθ) + couple appliqué (formule), les forces du fluide gardées sur
  le pas (couplage décalé, sûr pour un gaz) ; point milieu en sous-pas d'au plus 0.005 rad.
- Cylindre (option) : parois et culasse en mailles solides, alésage d'un nombre entier de mailles et axe recalé au milieu : le
  piston couvre des rangées entières, sans passage autour de lui.
- Validations (mp_experiment_tests.rs) : cinématique exacte (1e-9 m) ; vilebrequin libre lancé à 300 tr/min, énergie conservée à
  0.24 % sur 0.8 tour ; compression du point mort bas au point mort haut (ε = 5) à 600 tr/min : p × 9.36 pour 9.52 adiabatique,
  aucune fuite ; moteur à air comprimé : énergie cinétique gagnée = travail de la force du fluide et de la pression à 1.2 % près.
  Exemple : `experiences/moteur.exp` (lumière de culasse menée par l'angle : admission, échappement ; ≈ 1300 tr/min).
- Limites : une seule bielle par vilebrequin, cylindre suivant la grille ; pas de liaisons générales entre corps libres
  (plusieurs cylindres sur un vilebrequin).

**Mécanismes généraux : roues, engrenages, pièces en formules (fait le 2026-11-27).**
- Un mécanisme est un arbre d'angle θ et ses pièces, corps menés dont la pose est une fonction de θ ; la bielle-manivelle en est un
  (état complet en version 20). Pièces : roues — disque, avec ses dents ou ses pales, solidaires d'un plateau d'angle phase + k θ :
  sur l'arbre (k = 1, ou le rapport d'une courroie), ou qui en engrènent une autre (k = −k′ r′/r, sens inverse) ; pièces quelconques
  dont la position et l'angle sont des formules de la rotation (crémaillère, came et poussoir, levier, pendule). Même équation de
  Lagrange ; dérivées exactes pour les pièces d'une roue, en différences centrées pour les autres.
- Dents : en développante de cercle (angle de pression 20°, module m = 2r/n), un polygone convexe par dent, calées pour qu'une dent
  tombe dans un creux de la roue d'en face (la place des dents au point de contact se garde en roulant) ; jeux d'au moins une
  maille, une et demie au pied, pour que le fluide pris entre les dents s'échappe ; module d'au moins trois mailles. Des dents
  trapézoïdales, essayées d'abord, se chevauchaient dans l'engrènement et coinçaient l'air dans des poches plus fines qu'une
  maille : pointes de 35 kPa, divergence en 6 ms.
- Validations (mp_experiment_tests.rs) : engrenage 12/24 mené à 300 tr/min : rapports exacts, aucune dent dans une autre sur un pas
  de dent (aire commune < 1e-12 m²), air entre les dents à ±0.4 kPa ; roue libre sous un couple constant : ω = Γ t / I à 0.5 % ;
  pendule (pièce en formules au bout d'un bras de 10 cm, lâchée à 0.2 rad) : période 0.63595 s pour 0.63596 s ; vilebrequin : mêmes
  relevés qu'avant, au bit près. Exemples : `experiences/engrenages.exp`, `moulin.exp` (roue à aubes sous un jet),
  `agitateur.exp`, `came.exp` (batteur à houle).
- Limites : un degré de liberté par mécanisme (deux roues qui engrènent sont un seul mécanisme) ; pas d'engrenage composé (deux
  roues sur un même axe se recouvrent en 2D) ; les pièces menées ne se touchent pas entre elles ; un corps libre rebondit sur une
  pièce menée sans que le mécanisme sente le choc.

**Groupes de contact (fait le 2026-12-02).**
- Chaque corps a ses groupes de contact (`RigidBody::contact_groups`, un masque de 32 bits, le groupe 1 par défaut ; état complet
  en version 26). Deux corps sans groupe commun ne se touchent pas : `contacts` et `contact_dt_bound` (mp_contacts.rs) sautent la
  paire ; les bords du domaine et les solides arrêtent tous les corps. Commande `corps … groupe 2 [et 3]`, aussi pour les pièces
  d'un vilebrequin, d'une roue et les pièces en formules ; outil de la fenêtre d'expérience (contour d'une couleur par groupe).
- En 2D, des corps qui se traversent restent dans le même plan : le fluide voit leur union.
  - Fraction de maille (`body_fractions_owned`) : là où des corps se recouvrent, l'aire exacte de leur union, par
    inclusion–exclusion (intersections de convexes par la découpe de Sutherland–Hodgman) ; sans recouvrement, la somme, au bit
    près comme avant.
  - Bord d'un corps caché dans un autre : il ne balaie aucun fluide. Dans une maille entièrement couverte, hors de la résolution,
    sa pression est celle du fluide le plus proche plus l'écart hydrostatique (`refresh_hidden_pressure`) ; dans une maille où
    reste du fluide, la partie cachée d'un morceau de bord d'un corps libre (découpe de Cyrus–Beck) sort du bilan de volume — qui
    suit alors l'union — et sa force reste, explicite, à la pression de sa maille. Le bord reste fermé : une
    pression uniforme n'exerce aucune force.
- Validations (mp_bodies.rs, mp_experiment_tests.rs, experiment_window.rs) :
  - aire couverte égale à l'aire de l'union à 1e-15 près (rectangle tourné, disque et carré qui se recouvrent, sept décalages) ;
    des corps côte à côte gardent la somme au bit près ;
  - un bloc d'acier du groupe 2 tombe sur un bloc posé au fond d'une cuve d'air fermée, le traverse et se pose au sol, dans lui :
    masse d'air gardée à 1e-14 près, et l'air se détend de la place rendue (pression × 0.9726, entre l'isotherme 0.9789 et
    l'adiabatique 0.9706) ;
  - deux pendules d'acier lâchés à ±40° : de groupes différents, ils se croisent et remontent à 40.4° (39.9° depuis le
    saute-mouton du 2026-12-16, plus bas) ; du même groupe, ils se heurtent vers 22° et repartent en arrière. En maille de 1 cm
    (`experiences/pendules_croises.exp`), croiser l'autre pendule coûte 0.03° d'amplitude au premier passage et 0.4° au quatrième
    (0.07° et 0.25° depuis), devant un pendule seul dans la même cuve ;
  - deux blocs d'acier l'un dans l'autre au fond de l'eau : la partie cachée du bord hors du bilan de volume rend leurs forces deux
    à trois fois moins bruitées.
- Limites : l'air pris entre deux corps qui se traversent se comprime ou s'échappe, mais un liquide ne passe que par les côtés —
  un bloc qui tombe à plat dans l'eau sur un bloc d'un autre groupe reste porté par la lame qu'il emprisonne et s'arrête dessus,
  deux bras qui se croisent dans l'eau en chassent l'eau et sont très freinés. Chaque corps n'échange de chaleur qu'avec le fluide
  que touche son bord, pas avec un corps qui le recouvre. (Corrigés le 2026-12-03, « Bilan de volume des mailles balayées » : le
  coup de pression asymétrique de l'air pincé entre les faces d'un corps dont les côtés tombent pile sur des lignes de la grille et
  d'un autre où il entre à plat — bloc de 3 × 2 cm : couple de 0.43 N·m/m pendant un pas, vingt fois celui du même bloc décalé de
  0.1 mm, il retombait sur un coin — ; la face d'une maille couverte par deux corps qui bougent différemment, qui prenait la
  vitesse de celui qui la couvre le plus.)

**Bilan de volume des mailles balayées (fait le 2026-12-03).**
- Constat. Le fluide qu'un corps balayait dans une maille passait aussitôt à UNE voisine, celle du côté opposé au corps
  (`push_fluid`, étape 2) : juste en somme, faux maille par maille, et la projection corrigeait l'écart à chaque pas. À 10 mailles
  par diamètre, un disque qui suit le courant dans l'eau (où toute force est un défaut) recevait de −12 à +10 ½ρU²d selon sa place
  dans sa maille, avec des pressions de ±100 Pa ; un disque tiré à Re = 20 traînait C_D = 2.68 (1.61 à 20 mailles ; Dennis &
  Chang : 2.05) ; un disque libre sédimentait 23 % trop lentement ; le niveau de pression d'une cuve fermée d'eau où coule un
  disque oscillait de ±26 kPa.
- **Fluide porté par les faces** (`carry_fluid`, mp_bodies.rs). Le transport des masses fait passer le débit relatif u − A V
  (`body_attached_flux`) ; le fluide qui avance avec le corps passe ensuite chaque face intérieure : P = dt dx V̄ − B, V̄ la vitesse
  normale moyenne du corps sur le pas au centre de la face, B l'aire EXACTE du corps qui a passé la face pendant le pas. Les points
  du corps qui passent le côté a → b d'une maille remplissent le quadrilatère (a, b, T b, T a), T le mouvement rigide du pas à
  l'envers ; ces chaînes pavent la différence entre la maille et son image par T, et leur somme sur les quatre côtés est exactement
  la place que le corps rend à la maille. Le débit total d'une face est celui du mélange fluide + corps moins celui du corps : la
  place prise ou rendue est compensée face par face, et il ne reste au bilan de volume que la divergence de la vitesse du mélange
  u + (1 − A) V (`body_mixture_extra`), que la projection tient. Dans un écoulement qui suit le corps, il n'y a plus rien à
  corriger. Masses et énergies passent de la maille amont à l'autre, en proportion ; une maille ne donne pas plus que son fluide
  moins la trace. `push_fluid`, `push_src` et le travail p·Δα ajouté à la voisine disparaissent.
- **Mailles presque fermées.** Une maille que les corps ferment presque entièrement (place de fluide sous 0.1 %) et qui garde plus
  du double de sa place en fluide donne l'excès à sa voisine du côté du fluide, comme une maille entièrement couverte : c'est le
  fluide qui n'a pas pu sortir par des faces qui se fermaient. Sans cela, l'air pincé entre deux blocs de groupes différents dont
  les faces se rejoignent d'un coup sur toute leur largeur (côtés pile sur des lignes de la grille) montait à 2.5 bar dans une
  maille : couple de 3.6 N·m/m en un pas, bloc basculé de 16°. Ce fluide est compté à la plus basse des deux pressions, la
  maille et sa voisine, et la maille prend cette pression : une poche que la projection a déjà comprimée rend aussi son fluide
  (comptée à sa propre pression, elle restait sous le double de sa place ; AUDIT.md N2).
- **Projection** (mp_pressure.rs). Elle tient la divergence du mélange à la position des corps après leur pas, à leur vitesse du
  début de la projection. Pour un corps libre, l'écart à sa vitesse de fin de pas passe par J, la sensibilité de cette divergence
  à sa vitesse sur les faces qu'il porte (`body_face_sensitivities`), et par le terme de rang faible (dt/dx²) J W J_bordᵀ ; la
  force reste celle des morceaux du bord (§ 6.2). La place que les corps prennent à une maille pendant le pas, telle que la
  projection la prévoit (parts des faces et source des recouvrements, linéaires en leurs vitesses), est bornée par la place de
  la maille, qui en garde au moins la trace (`body_room_rate`) ; la même borne vaut dans le travail de pression et la place
  prévue des mailles. Là où des pièces d'un mécanisme se recouvrent dans une maille presque couverte, la prévision linéaire
  dépassait cette place jusqu'à 220 fois : la projection chassait un volume que la maille n'avait pas, jusqu'à 3e8 Pa (moteur
  à air comprimé, AUDIT.md N2).
- **Corps qui se recouvrent** (groupes de contact). Sur une face partagée, chaque corps prend sa part du mélange au prorata de la
  longueur de la face qu'il couvre seul, et la partie commune n'a pas de vitesse (`for_face_shares`). Avant, la face prenait la
  vitesse du seul corps qui couvrait le plus la plus couverte de ses deux mailles : là où deux pendules se croisaient, le mélange
  devenait une fausse source de 15 % d'une maille par pas (pointes de 50 kPa dans l'air). La place que prend l'union là où la
  matière d'un corps passe le bord d'un autre, que les faces ne voient pas, entre dans la projection comme une source
  (`body_overlap_source`) et, pendant le pas, dans l'erreur de fermeture.
- **Masse volumique des mailles coupées dans le transport** (mp_advect.rs). α est la part de chaque phase dans le FLUIDE de la
  maille, mais le balayage PLIC compte en fractions de MAILLE et lit la masse volumique de la donneuse en m/α : dans une maille
  couverte à α_c, une bande de fluide emportait (1 − α_c) fois trop peu de masse (une maille à moitié couverte que l'écoulement
  traverse gardait la moitié de ce qui y entrait ; l'air pincé entre deux blocs qui se rapprochent restait sur place). α de
  travail : α (1 − α_c). Les corps fixes en profitent aussi : disque fixe à Re = 20, C_D 1.83 → 1.89.
- **Travail** (`pressure_work`). La place que les corps balaient travaille avec la compression du fluide, mais la projection
  l'anticipe : p^{n+1} est la pression une fois le corps passé, au pas suivant. Elle travaille donc à la pression moyenne du pas,
  ½ (p avant + p après la projection), et l'écart entre la place réellement balayée pendant le pas et celle que la projection
  précédente avait prévue (pas qui change, corps qui accélère : `body_planned_room`) travaille aussi. Au seul p^{n+1} et sans
  l'écart, le gaz qu'un vilebrequin comprime en 49 pas chauffait trop : p × 9.80 pour 9.52 adiabatique. Les mailles entièrement
  couvertes n'ont plus de travail : leur trace n'est pas résolue, et dans un bloc entré dans un autre, une fausse compression la
  chauffait sans fin.
- Mesures, avant → après (10 mailles par diamètre, sauf mention) :
  - disque qui suit le courant (`co_moving_disc_diag`, `co_moving_steps_diag`) : force moyenne −0.27 (huile) et −0.51 (eau)
    ½ρU²d → 0.000 ; d'un pas à l'autre dans l'eau, de −12 à +10 → moins de 0.001 ; pressions de ±100 Pa → moins de 1.3 Pa (sauf
    deux pas où une maille couverte à plus de 99.99 % monte à 17 et 40 Pa, sans force sur le disque) ;
  - disque tiré à Re = 20 (`towed_drag_resolution_diag`, canal de 10 diamètres) : C_D 2.68 → 2.06 (frottement 0.73, pression
    1.33) ; à 20 mailles, 1.61 → 2.11 (0.74 et 1.37) : l'écart à la maille disparaît, frottement compris ;
  - disque fixe et disque tiré dans un domaine de 45 × 15 diamètres (`drag_of_a_fixed_disc_diag`) : à Re = 20, fixe 1.83 →
    1.89, tiré 2.47 → 1.93 ; à Re = 40, fixe 1.38 → 1.42, tiré 2.36 → 1.47 (Dennis & Chang : 2.05 et 1.52) — le disque tiré
    traîne maintenant comme le disque fixe, à 2.5 et 3.6 % près (+35 % et +71 % avant) ;
  - disque qui sédimente dans l'huile (Re visé 20, cuve de 15 diamètres) : 0.109 → 0.152 m/s pour 0.142 (−23 % → +7 %) ;
  - disque tiré dans l'eau : plus grand saut d'un pas de la pression d'une sonde, 9.87 → 0.23 Pa ;
  - cuve fermée d'eau où coule un disque : niveau de pression à ±26 kPa puis ±8 kPa → ±1.0 kPa ; le disque y coule à 0.160 m/s au
    lieu de 0.128 au bout de 0.6 s ;
  - masse ajoutée d'un disque accéléré : C_a aux pas 2 à 4, 0.86–1.01 → 0.98–1.04, mais 1.42 au premier pas (0.35 avant) ; d'un
    disque lâché, sur ses six premiers pas : 0.87 → 0.97 (ρ 500), 0.94–1.01 → 1.05–1.08 (ρ 2000), 1.01 → 1.16 à pas libre (le
    pas y décroît de 7 à 3 ms et le disque va déjà à 0.1 m/s ; relevé pas à pas : « Symétrie, masse ajoutée » plus bas) ;
  - piston dans un tube d'air : γ 1.394 / 1.392 (pression / température) → 1.402 / 1.396 au moment de la mesure — pression et
    énergie anticipent maintenant la place du pas suivant : à la position d'un pas plus loin, 1.394 l'un et l'autre ;
  - vilebrequin, compression à 600 tr/min : p × 9.36 → 9.42 (adiabatique 9.52) ; moteur à air comprimé : énergie cinétique
    26.2 → 25.1 J/m en 15 ms, égale au travail du fluide à 1.2 % près (inchangé) ; temps moteur : 0.918 → 0.936 MPa à
    l'étincelle, au plus 3.01 → 2.63 MPa (relevé toutes les 1 ms), vilebrequin relancé de 1088 → 1110 °/s ;
  - bloc d'un autre groupe qui traverse un bloc posé dans une cuve d'air fermée : détente × 0.9726 → 0.9707 (adiabatique
    0.9706) ; aligné sur la grille, il traverse à plat (0.04°) et se pose à 0.35 mm de son axe, au lieu de retomber sur un coin ;
  - les autres essais des corps passent, leurs relevés bougent à peine (palette 0.119 → 0.118 m/s, tirants d'eau de 0.1 mm, à
    0.6 mm au plus de ceux d'Archimède, pendules qui se croisent 40.4° → 40.3°).
- Limites :
  - la masse ajoutée apparente d'un disque lâché croissait d'un pas à l'autre (0.91 au premier pas, 1.15 au 40e) : corrigé le
    2026-12-04, voir « Glissement des faces coupées » plus bas ;
  - le disque libre sédimente 6 % trop vite : sa traînée (≈ 1.83 d'après sa vitesse, à Re 21.2) est celle d'un disque FIXE à
    la même maille, −8 % de Dennis & Chang (non-glissement étalé sur une maille). Il dérivait de 1.1 mm sur 28 cm en tournant à
    0.25 rad/s (3.6 µm et 0.15 rad/s avant le 2026-12-03) : corrigé, voir « Symétrie, masse ajoutée ». Depuis le 2026-12-04,
    +3.7 % (traînée 1.91 à Re 20.7) : voir « Glissement des faces coupées » plus bas ;
  - à grands pas, le gaz qu'un piston comprime garde un écart de température entre ses rangées (vilebrequin en 49 pas : 537 et
    569 K près du piston, 551 et 553 K à pas de 0.1 ms) ;
  - les mailles couvertes à plus de 99.99 % gardent des pressions de quelques dizaines de Pa (hors résolution, sans force).

**Symétrie, masse ajoutée (fait le 2026-12-03).**
- **Maille du côté du fluide à égalité** (`push_target`). Chaque morceau du bord d'un corps prend la pression de la voisine du côté
  du fluide, dans la direction −∇α_corps. Sur la diagonale d'un disque centré sur un nœud (bord à 45°), deux directions sont à
  égalité exacte, et l'arrondi des fractions (1e-11) départageait une maille et sa symétrique différemment (une sur 32). Au premier
  pas, le disque qui sédimente au milieu de sa cuve (`settling_disc_diag`) était poussé de biais (5.6e-4 N/m, pour 0.79 N/m vers le
  haut), puis tournait et dérivait. À égalité près de 1e-9, la première direction de la liste l'emporte des deux côtés : la force de
  biais reste à l'échelle de l'arrondi (1e-10 N/m). Sur 28 cm, dérive de 1.1 mm → 1e-12 m, rotation de 0.25 → 6e-9 rad/s ;
  vitesse limite 0.151 m/s (+6 %). Trouvé en suivant la symétrie miroir de chaque champ après chaque étape du pas : l'écart naissait
  dans la projection du premier pas.
- **Masse ajoutée apparente.** Relevée pas à pas (`added_mass_of_a_disc_diag`, le fluide mis d'abord seul en équilibre), celle d'un
  disque lâché dans l'eau croissait de pas en pas : C_a 0.91 au premier pas, 1.03 au 4e, 1.08 au 8e, 1.11 au 16e, 1.15 au 40e à 10
  mailles par diamètre (0.96 → 1.09 à 20), au même rythme à des pas de 0.1, 0.25 et 1 ms tant que la traînée ne compte pas, sans
  viscosité comme avec, pour un disque léger (ρ 500) comme pour un lourd. C'est le non-glissement étalé sur une maille : à chaque
  pas, la vitesse du fluide d'une face partiellement couverte devient A w_f + (1 − A) V − dt ∇p/ρ (le mélange transporté,
  `face_velocities`), ramenée d'une part 1 − A vers celle du corps quels que soient le pas et la viscosité ; le fluide du bord suit
  peu à peu le corps, qui paraît grossir. Sans ce rappel (essai), C_a reste à 0.80 d'un pas à l'autre (0.90 à 20 mailles : le corps
  paraît une demi-maille plus petit), mais la force sur un corps libre devient erratique (C_a de 0.46 à 1.56), son couplage
  supposant le rappel. Corrigé le 2026-12-04 en ne gardant ce rappel que sur les faces surtout couvertes : voir « Glissement des
  faces coupées » plus bas.
  - Ce n'est pas la place prévue : la prévoir avec le pas qui vient, ou ne pas compter son écart (`body_planned_room`), ne change
    aucun chiffre. On l'avait cru (« 1.16 quand le pas grandit au démarrage ») : c'était le relevé du 6e pas à pas libre, où le pas
    décroît de 7 à 3 ms et où le disque va déjà à 0.1 m/s.
  - C_a = 1.42 au premier pas d'un mouvement imposé qui part du repos (1.0 ensuite) : le débit du fluide sert au pas suivant, et la
    fermeture le tient à la vitesse moyenne de ce pas, V(t_{n+1}) + ½ a dt ; partir du repos coûte ce demi-pas d'un coup (1.5 en
    théorie). Prévoir la place à la vitesse moyenne du pas suivant fait passer ce décalage par la prévision plutôt que par la
    fermeture : 1.87 puis 0.49 aux deux premiers pas, écarté.

**Moteur à vilebrequin : mailles rouvertes, pas refaits (fait le 2026-12-03).** `experiences/vrai_moteur_4_temps.exp` (vilebrequin
libre lancé à 600 tr/min, lumières ouvertes et fermées par des règles, 5 s) s'arrêtait trois fois :
- **« Divergence » à 0.09 s sans que le pas baisse.** Le transport avait vidé de sa trace une maille entièrement couverte ; sa
  masse volumique nulle entrait dans la borne de viscosité explicite près des corps (`choose_dt`) : pas nul, refait à dt/4 …
  dt/1024, nul aussi. Les mailles entièrement couvertes (`body_trace`), aux faces fermées, n'entrent plus dans cette borne.
- **NaN dans tout le domaine vers 0.4 s.** Une pièce découvre une maille qu'une autre couvrait sans qu'une face y porte de fluide
  (`unseen` < 0) : 4e-11 de fluide pour 8e-3 de place. Sa capacité quasi nulle derrière des faces ouvertes demandait 890 000
  sous-pas de conduction explicite, bornés à 2000. Deux parades :
  - `carry_fluid` : une maille dont le fluide n'occupe plus la moitié de sa place reçoit de quoi la remplir de la maille du côté
    du fluide la plus proche qui soit remplie au moins à moitié — une voisine, ou, au fond d'une poche de telles mailles, la
    première atteinte de proche en proche à travers la poche. Une donneuse cède au plus la moitié de son fluide, partagée entre
    les mailles qu'elle remplit au prorata de leur manque ; le fluide compte aux débits de chaque face du chemin, et l'écart de
    place passe à la donneuse (fermeture et travail : c'est son gaz qui se détend) ;
  - `conduct` (mp_thermo.rs) : au plafond de 2000 sous-pas, les liens des nœuds plus raides que ne le permet le sous-pas sont
    ralentis au rapport k α / C qu'il permet (un lien, au plus lent de ses deux nœuds : la chaleur échangée reste la même des
    deux côtés). Sous le plafond, rien ne change.
- **Vilebrequin perdu à 2.41 s**, ses mesures vides jusqu'à la fin. Un pas raté (la conduction encore : une maille couverte à
  99.985 % que le remplissage n'atteignait pas, 48 000 sous-pas demandés) était refait à dt/4 avec les forces du fluide du pas
  raté, NaN : le retour en arrière (`restore`) ne les rendait pas, et le mécanisme libre avance avec elles. Ses pièces passaient
  en NaN et ne couvraient plus rien ; le fluide continuait sans moteur, l'état passant pour sain. Les forces sur les corps
  reviennent avec l'état, et un corps ou un mécanisme non fini rend l'état invalide (`state_is_sane`).
- Le moteur tient ses 5 s : 12 073 pas, 42.4 tours, rotation entre 1625 et 3600 °/s, aucun relevé vide (avant : 1296 relevés sur
  2500 sans vilebrequin). Essais : `an_emptied_covered_cell_does_not_stop_the_clock`,
  `a_half_empty_cell_beside_a_moving_body_is_refilled`, `a_nearly_empty_cell_does_not_blow_up_the_conduction`,
  `a_rejected_step_gives_back_the_forces_on_the_crank`.
- **Pas refaits** (relevé `stats` sur une copie, même jour) : 12 sur 12 073. Trois traces de mailles couvertes passées sous 50 K,
  par deux chemins :
  - deux pièces (vilebrequin et bielle) échangeaient leur chaleur avec la même trace, chacune à partir de sa température du début
    du pas, et la tiraient deux fois jusqu'à l'acier (`exchange_body_heat` : chaque corps part maintenant de la température que lui
    laissent les précédents) ;
  - le transport qui vidait une maille presque couverte à 99.9 % y laissait l'écart entre la température reconstruite à la face
    (ordre 2) et celle de la maille, multiplié par mille : trace à 2316 K, que l'échange avec l'acier passait sous zéro
    (`plic_sweep` : une maille qu'un corps couvre en partie et que le balayage vide de plus de moitié envoie son fluide à sa
    température et à sa composition).

  Les neuf autres, et les sept qui restent, viennent de l'ouverture de la lumière d'échappement : un jet de 15 m/s, au-delà du
  nombre de Courant d'un pas choisi lumière fermée, repris à dt/4. Allumé à chaque cycle (`soit temps_moteur = 5` à la fin de
  l'admission), le moteur en refait 6 sur 22 055, tous à la lumière (avant : deux traces sur 6). Les poches de mailles presque
  vides n'en causaient aucun ; elles sont maintenant remplies de proche en proche (`carry_fluid`, plus haut). Essais :
  `a_pocket_of_nearly_empty_cells_beside_a_moving_body_is_refilled`,
  `a_trace_between_two_bodies_takes_their_temperature_without_overshooting`,
  `a_cell_drained_by_the_transport_keeps_its_temperature`.

**Glissement des faces coupées (fait le 2026-12-04).**
- Constat. La masse ajoutée apparente d'un disque lâché dans l'eau croissait d'un pas à l'autre, au même rythme à tout pas de
  temps (« Symétrie, masse ajoutée » plus haut) : C_a 0.91 au premier pas, 1.08 au 8e, 1.15 au 40e. La projection donne au fluide
  d'une face partiellement couverte la vitesse du mélange transporté, A (W* − dt ∇p/ρ) (`face_velocities`) : à chaque pas, le
  glissement s = w − V de sa part fluide par rapport au corps devient A s, plus ce qu'y ajoutent le transport et la viscosité. Le
  fluide des faces coupées suit peu à peu le corps, qui paraît grossir d'une demi-maille : à 5 mailles de rayon, C_a tendrait vers
  (5.5/5)² ≈ 1.2. Les corps fixes aussi : le fluide d'une face coupée y est freiné d'une part 1 − A à chaque pas.
- **Glissement gardé** (`cut_face_slip`, mp_bodies.rs, ajouté au débit prédit dans `step_raw`). Au début du pas, chaque face au
  moins à moitié ouverte (A ≥ ½) relève le glissement de son fluide, (1 − A) (u/A − V), u son débit, V la vitesse normale du corps
  (0 s'il est fixe). Ajouté au débit prédit, il passe la projection : la part fluide de la face garde son glissement d'un pas à
  l'autre, que la viscosité du mélange freine à son rythme.
- Les faces surtout couvertes (A < ½) gardent le rappel, le non-glissement étalé sur une maille : leur fluide est une lame contre
  la paroi, qui suit le corps, et leurs mailles, surtout couvertes, sont petites ; un fluide qui y glisse les vide ou les déborde.
  Gardé sur toutes les faces (essai), le glissement tenait C_a à 0.91 d'un pas à l'autre, mais le canal autour d'un disque fixe ne
  se fermait plus qu'à 8 % près, l'eau du barrage contre deux corps montait à 5.8 m/s, l'oscillation d'un bloc de bois ne
  s'amortissait plus et le disque qui suit le courant recevait jusqu'à 1000 ½ρU²d. Le seuil met le bord effectif du fluide au
  milieu des faces coupées, là où passe le bord du corps.
- Le premier pas reste à 0.91 (0.96 à 20 mailles par diamètre) : chaque morceau du bord prend la pression de la maille voisine du
  côté du fluide (`push_target`), une demi-maille au-delà du bord. Autour d'un cylindre accéléré, la pression décroît en R/r :
  R/(R + dx/2) = 0.909 à 5 mailles de rayon, 0.952 à 10.
- Mesures, avant → après (10 mailles par diamètre, sauf mention) :
  - disque lâché dans l'eau, ρ 2000, pas de 0.25 ms (`added_mass_of_a_disc_diag`) : C_a aux pas 1, 2, 4, 8, 16 et 40, 0.909,
    0.979, 1.032, 1.078, 1.112, 1.154 → 0.909, 0.948, 0.964, 0.970, 0.992, 0.980 ; à 20 mailles par diamètre, 0.959 → 1.094 au
    40e pas → 0.959 → 1.009 ; disque léger (ρ 500), 1.134 → 1.010 au 40e pas. À pas de 1 ms, 1.149 → 1.009 au 16e pas et 1.278 →
    1.107 au 40e : ce qui croît encore croît avec le temps (traînée, force d'histoire ; le disque va à 0.13 m/s au bout de 40 ms),
    plus avec le nombre de pas. Essai `a_disc_dropped_in_water_keeps_its_added_mass_from_step_to_step` (C_a du 8e au 40e pas entre
    0.93 et 1.05) ;
  - disque fixe dans un domaine de 45 × 15 diamètres (`drag_of_a_fixed_disc_diag`) : C_D 1.89 → 1.99 à Re = 20 (Dennis & Chang :
    2.05), 1.42 → 1.51 à Re = 40 (1.52) ; disque tiré, 1.93 → 1.96 à Re = 20, 1.47 → 1.49 à Re = 40 ;
  - disque tiré à Re = 20 dans un canal de 10 diamètres (`towed_drag_resolution_diag`) : C_D 2.06 → 2.09 (frottement 0.73
    → 0.75, pression 1.33 → 1.34) ; à 20 mailles par diamètre, 2.11 → 2.17 (0.74 → 0.80, 1.37 → 1.37). Le canal relève la
    traînée : à 10 mailles, 2.09 contre 1.96 dans le domaine de 45 × 15 diamètres (+0.13, surtout la pression) ; rapportés à
    2.05 + 0.13, 2.09 et 2.17 sont à −4 % et −0.5 % ;
  - disque qui sédimente dans l'huile (`settling_disc_diag`) : vitesse limite 0.151 → 0.147 m/s pour 0.142 (+6.0 % → +3.7 %),
    traînée d'après sa vitesse 1.83 → 1.91 à Re 20.7 (Dennis & Chang : ≈ 2.02), toujours sans dérive (2e-12 m sur 28 cm) ;
  - masse ajoutée d'un disque accéléré (`imposed_acceleration_force_diag`, période 0.05 s) : C_a aux pas 2 à 8, 0.98 → 1.06 à
    pas de 0.25 ms et 0.99 → 1.13 à pas de 1 ms → 0.95 et 0.95 → 0.98 ; à 20 mailles par diamètre, 1.00 → 1.08 → 0.98 → 1.00 ;
    1.42 au premier pas, inchangé ;
  - disque qui suit le courant : force moyenne 0.001 ½ρU²d dans l'huile, 0.000 dans l'eau (inchangée) ; canal autour d'un disque
    fixe, barrage contre deux corps, flotteurs : inchangés à leurs seuils ;
  - temps moteur (`a_spark_in_the_compressed_charge_drives_the_crank`) : pression relevée toutes les 0.25 ms au lieu de 1 ms, son
    pic, bref, pouvant tomber entre deux relevés (2.24 MPa relevés pour 2.38, même calcul) ; à relevé égal, 2.50 → 2.38 MPa au
    plus, 2.67 → 2.54 fois celle de l'étincelle (seuil de l'essai : 2.5), vilebrequin relancé jusqu'à 4093 → 4069 °/s ;
  - moteur 4 temps (`experiences/vrai_moteur_4_temps.exp`, sur une copie, 5 s) : 11 839 pas, 41.9 tours, rotation entre 1761 et
    3600 °/s ; 9 pas refaits (7 avant), tous à 180°, quand une lumière s'ouvre ou se ferme.

**Pression prolongée jusqu'au bord (essai du 2026-12-04, écarté).**
- Essai. Chaque morceau du bord prend la pression p_m de la maille voisine du côté du fluide (`push_target`), plus l'écart
  hydrostatique. La partie dynamique de cette pression a été prolongée jusqu'au morceau par l'écart avec la maille suivante du
  même côté, m2 = m − e (e : de m vers la maille du morceau) : p(x) ≈ p_m + ρ_m g·(x − x_m) + s (p_m − p_m2 − ρ_f g·e dx),
  s = (x − x_m)·e / dx, ρ_f celle de leur face (au repos la parenthèse est nulle, la poussée d'Archimède reste exacte). Variante :
  vers la pression de la maille coupée elle-même, p_m + s (p_c − p_m − ρ_f g·e dx).
- Masse ajoutée (`added_mass_of_a_disc_diag`, `imposed_acceleration_force_diag` ; 10 mailles par diamètre, pas de 0.25 ms) :
  - disque lâché : 0.91 au premier pas, puis 0.95 à 0.99 → 1.04, puis 1.08 à 1.15 (variante : 1.06, puis 1.10 à 1.17) ;
  - à 20 mailles par diamètre : 0.96, puis 0.98 à 1.01 → 1.03, puis 1.06 à 1.08 ;
  - disque accéléré (mouvement imposé), du 2e au 8e pas : 0.95 → 1.08 à 1.09 (0.98 à 1.00 → 1.06 à 1.09 à 20 mailles) ;
  - référence : 1.01, cylindre dans une cuve de 15 diamètres.
- Traînée (10 mailles par diamètre) :
  - disque fixe : C_D 1.99 → 2.02 à Re = 20 (2.05), 1.51 → 1.50 à Re = 40 (1.52) ;
  - disque tiré : 1.96 → 2.02 et 1.49 → 1.51 ;
  - disque qui sédimente : vitesse limite à +3.7 % → +2.0 %.
- Deux erreurs se compensaient :
  - au premier pas, la pression est prise trop loin du bord : C_a ≈ R/(R + dx/2) ;
  - aux pas suivants, le fluide des faces surtout couvertes (A < ½, qui gardent le rappel vers le corps) suit le corps, qui paraît
    grossir, et C_a croît.
- Prolonger la pression ôte la première erreur et laisse la seconde : +8 à +10 % au lieu de −3 à −5 %, et +7 % à 20 mailles par
  diamètre où l'on était juste. La pente de la pression entre les deux mailles du bord est d'ailleurs plus raide que celle de
  l'écoulement potentiel (en 1/r) : le prolongement dépasse déjà au premier pas, avant que le corps ne grossisse, et la variante
  plus encore.
- Écarté : la masse ajoutée y perd plus (8 %, à toute résolution) que la traînée n'y gagne (2 à 3 %). L'essai
  `a_disc_dropped_in_water_keeps_its_added_mass_…` échoue (C_a jusqu'à 1.15). À reprendre avec la croissance apparente du corps
  (faces A < ½), les deux ensemble.

**Corps composés (faits le 2026-12-10).**
- Syntaxe : une forme simple puis d'autres ajoutées (`plus`) ou retirées (`moins`), dans l'ordre :
  `corps rect (0.05, 0.05) (0.15, 0.09) moins disque (0.08, 0.07) rayon 1 cm plus disque (0.15, 0.07) rayon 1.5 cm "acier"`.
  Plaque percée, anneau, équerre en L, bras percé, roue à rayons ; aussi pour les pièces d'un mécanisme. Outil « Percer » de la
  fenêtre : le disque ou le rectangle tracé est retiré du dernier corps du protocole.
- Représentation (`Shape::Compound`) : morceaux convexes DISJOINTS et contour orienté (matière à gauche).
  - Chaque ajout est diminué des morceaux déjà là, chaque retrait est ôté de tous les morceaux : différence de deux convexes A \ B
    en morceaux convexes, un par côté de B (ce qui reste de A du côté extérieur de ce côté, le reste réduit à son côté
    intérieur). Deux morceaux dont l'enveloppe convexe n'a pas plus d'aire qu'eux deux sont fondus.
  - Un trou rond de 96 côtés donne 96 morceaux : un convexe hors d'un trou convexe n'en touche qu'un côté, c'est le minimum.
  - Contour : les côtés des morceaux, coupés aux sommets des autres posés dessus, moins les parties communes à deux morceaux.
- Aire, centre et inertie : sommes exactes sur les morceaux, ce qui vaut puisqu'ils sont disjoints. Vérifié à 1e-12 près, ainsi
  que le contour (½ ∮ x × dx = aire, et la longueur du bord) et Σ α dx² à tous les angles
  (`compound_bodies_have_exact_area_inertia_and_a_closed_outline`).
- Ce qui demande un convexe se fait morceau par morceau :
  - fraction de maille : aires sommées par corps, et l'inclusion–exclusion des recouvrements saute les paires d'un même corps ;
  - aire balayée de `carry_fluid` ;
  - partie d'un segment dans le corps : intervalles des morceaux voisins mis bout à bout ;
  - contacts : axes séparateurs par paire de morceaux, distance signée du morceau le plus profond.
- Ce qui se fait sur le bord passe par le contour : forces de pression et de frottement (`body_couplings`), pression cachée,
  chaleur, recouvrements, tracé. L'eau d'un trou appuie sur son bord : une plaque percée de la densité de l'eau est en équilibre
  à 1e-5 près, poussée = ρ g × l'aire de la plaque sans le trou (`a_holed_body_as_dense_as_the_water_stays_where_it_is`).
- Contacts : un anneau pend à une cheville passée dans son trou (`a_ring_hangs_on_a_peg_through_its_hole`).
- Limite connue : un côté commun à deux morceaux d'un même corps peut donner, dans un contact, une normale de plus. Elle sépare
  encore les corps, mais un corps qui glisse sur la jointure peut en être freiné.

**Saute-mouton à pas variable des corps libres (fait le 2026-12-16).**
- Constat. Un pendule d'acier libre sur un pivot dans l'air (bras de 12 × 1 cm, maille de 1 cm, lâché à 40°) remontait à 40.3°
  puis 41.9° au bout de deux périodes à pas ≤ 5 ms ; à pas constant (≤ 1.5 ms), il ne gagnait rien. Bilan à chaque extrémité,
  E − E₀ − W, W le travail du fluide sur le bras (Σ dt (τ + r × F)·ω̄ autour du pivot), rapporté à l'énergie du lâcher : 0 à pas
  constant, +0.3 % par demi-période à 2 ms, +0.85 % à 2.5 ms, +3 % à 5 ms. Le travail de l'air, −0.3 % par demi-période, est le
  même à tous les pas : l'écart vient du schéma.
- Cause (numérique). `move_bodies` avançait le corps à la vitesse de la projection précédente, puis la projection le poussait de
  h_n a_n à la position atteinte : Euler symplectique, un saute-mouton dont la poussée pèse h_n au lieu des (h_n + h_{n+1})/2 qui
  entourent la position. À pas constant, c'est la même chose. Mais le pas suit le mouvement : `FREE_BODY_CFL` (la surface du
  corps avance de 0.15 maille au plus par pas) le raccourcit au bas de la course et le rallonge aux extrémités. La descente,
  poussée sur un pas plus long que le suivant, gagnait trop ; la remontée, freinée sur un pas plus court, ne perdait pas assez.
  L'erreur, ½ (h_{n+1} − h_n) a_n par pas, ne s'annule pas sur une demi-période (le pas et l'accélération y varient ensemble) :
  ordre 1 dès que le pas varie.
- Remède : saute-mouton à pas variable (Störmer–Verlet ; Hairer, Lubich et Wanner 2006). La projection garde l'accélération
  qu'elle a donnée, a_n = (V^{n+1} − V^n)/h_n (`RigidBody::kick`), et le pas suivant, h_{n+1} connu, complète la poussée de
  ½ (h_{n+1} − h_n) a_n avant d'avancer le corps : rien à pas constant, ordre 2 sinon. Le pas dépendant de l'état, le schéma
  n'est pas symplectique pour autant, mais l'erreur ne se cumule plus avec la phase.
  - Contacts : leur amortissement est réglé pour la restitution sur le schéma à pas constant (`damping_for_restitution`) ;
    pendant un contact, le pas est en général celui du ressort (`contact_dt_bound`, constant tant que le contact dure), et le
    complément y est nul. Les essais de rebond passent tels quels.
  - Départ (`KickStart`) : le premier pas avance le corps à sa vitesse de départ, sans la demi-poussée ½ h_0 a_0, a_0 étant
    inconnue avant la première projection. Sans elle, une chute libre gardait ½ (h_0 − h_n) g de retard de vitesse (2.3 % au
    bout de 0.2 s, le pas passant de 10 à 0.8 ms), et un pendule lâché à pas ≤ 10 ms 1 % d'énergie de trop. Elle est donnée au
    troisième pas, avec le déplacement ½ h_0 (h_0 + h_1) a_0 qui manque, rattrapé pendant ce pas (borné à `FREE_BODY_CFL`).
  - a_0 = minmod(a_1, a_2) : la plus petite des deux premières poussées, nulle si elles se contredisent. La première projection
    met la pression à l'équilibre autour du corps qui vient d'être posé, et ce transitoire change de signe d'un pas à l'autre
    (plaque libre aussi dense que l'eau, posée sur les lignes de la grille : −1.2e-3 puis +2.3e-3 m/s²). Avec a_0 = a_1, cette
    plaque allait jusqu'à −2.9e-6 m/s (l'essai demande au plus 1e-6), et le flotteur de bois s'enfonçait de 1.1 mm de moins
    qu'Archimède ne le dit (tolérance 1 mm). La pression du début du pas, essayée, ne dit rien de a_0 : −13 m/s² pour la même
    plaque.
  - Accélération lue par les formules (`acc`, variables ax, ay) : l'écart de deux vitesses de dérive successives, divisé par
    (h_n + h_{n+1})/2 au lieu de h_{n+1}, sans la demi-poussée de départ. Divisé par le seul pas, il donnait h_n/h_{n+1} fois
    l'accélération.
  - Bilan des forces (`corps n fx | fy | couple total`) : M aₙ, aₙ la poussée de la projection ; la vitesse d'un pas au suivant
    change en plus du complément, ce que l'essai du bilan vérifie aussi (à 3e-14 près).
  - État complet en version 30 (`kick`, `kick_dt`, `kick_start`).
- Validations :
  - `a_free_pendulum_on_a_pivot_loses_only_the_work_of_the_air_whatever_the_step` : à pas ≤ 1, 5 et 10 ms, E − E₀ − W ≤ 0.2 % de
    l'énergie du lâcher à chaque extrémité ; amplitudes −39.94°, +39.84°, −39.73°, +39.62° (à 0.03° près d'un pas à l'autre),
    que l'air seul amortit (−1.7 à −1.8 % de l'énergie du lâcher en deux périodes) ;
  - chute libre dans l'air (`a_steel_disc_falls_freely_in_air`) : position à 2.5e-5 m près au bout de 0.2 s (2.8 mm de retard
    avant), vitesse à son demi-pas d'avance près, accélération lue à 1.2e-2 m/s² de celle de la chute (la traînée de l'air) ;
  - plaque neutre, flotteurs, pendule pesant, contacts, mécanismes : inchangés (tirants d'eau du bois et du liège 2.316 et
    1.471 cm, les mêmes sans le saute-mouton à 0.05 mm près) ;
  - `experiences/pendules_croises.exp` : un pendule seul remonte à 39.95°, 39.85°, 39.74° puis 39.63° ; deux pendules de groupes
    différents qui se croisent, à 39.88°, 39.73°, 39.56° puis 39.38° (40.4° avant : le gain du schéma cachait l'amortissement).
    Croiser l'autre coûte 0.07° au premier passage, 0.25° au quatrième.

**Corps fixes sur le GPU (fait le 2026-12-16).**
- `gpu_unsupported_reason` ne refuse plus que les corps en mouvement (imposé, libre, mené) : une scène dont tous les corps sont
  fixes se calcule sur le GPU, avec la même logique que sur le CPU (étapes 1 et 5).
- Place du fluide : un tableau statique `room` par maille, envoyé avec l'état (depuis `body_frac`, recalculé s'il n'est pas à
  jour). Codage f32 : 1 sans corps ; 1 − α_c dans une maille couverte en partie (au plus 1 − 2⁻²⁴, pour qu'une fraction non
  nulle se voie) ; −(1 − α_c) ≤ 0 dans une maille couverte (`body_trace`). La fermeture compare Σ m/ρ à cette place : écrite
  Σ m/ρ + α_c − 1, elle perdait 6e-8 en f32, soit ~150 Pa dans une maille d'eau presque couverte.
- Miroirs WGSL de tout ce que les corps fixes changent sur le CPU :
  - ouvertures des faces (`open_u`, `open_v`) dans la vitesse de face, la matrice et les bords ouverts ; mailles couvertes en
    lignes identité ;
  - transport : poids α × place, donneurs vidés sans reconstruction ; glissement des faces coupées (`k_cut_slip`) ;
  - ouvertures dans la conduction, la diffusion des espèces et les conductances de Darcy ; frottement implicite ;
  - chaleur visqueuse × (1 − α_c) ; dissipation de la projection hors des faces des corps ;
  - cellules épinglées, cavités et changement de phase rapportés à la place du fluide.
- Chaleur : `k_body_heat` (un seul fil, corps après corps, comme `exchange_body_heat`) parcourt une table des mailles du bord de
  chaque corps, refaite à chaque envoi ; c'est la même que sur le CPU (`body_outline_cells`).
  - La température d'un corps tient en deux f32 (haut + bas). En un seul, au pas de 3e-5 K vers 330 K, C_b T_b + Σ w T puis la
    division perdaient ~10 % de la variation d'un pas (2e-3 K), toujours dans le même sens : le disque de l'essai ci-dessous
    refroidissait 3 % moins vite que sur le CPU.
  - L'écart T_b' − T_b = Σ w (T − T_b)/(C_b + Σ w) est calculé à part (T − haut est exact), puis ajouté sans perte (somme exacte
    de Dekker).
- Force du fluide sur les corps : calculée à la relecture (`refresh_fixed_body_forces`) sur l'état de la fin du pas, quand le CPU
  la prend pendant la projection : écart d'ordre dt dans un écoulement qui varie. La pression des mailles cachées sous plusieurs
  corps (`refresh_hidden_pressure`) n'est refaite qu'à la relecture.
- Rendu : l'image du GPU, puis les corps peints par le CPU à la température relue (`paint_bodies`).
- Corps ajoutés en cours de route (protocole, outil) : le solveur est recréé si ses tables n'ont plus la place (`bodies_fit`).
- Le glissement des faces coupées manquait au premier essai : 450 Pa et 0.37 K de trop en un pas dans les mailles d'air couvertes
  à 58 et 92 % au pied du bloc incliné, et le centre de masse de l'eau à 1.6 cm de celui du CPU au bout de 0.3 s (masses
  pourtant à 5e-7 près).
- Validations (`mp_gpu_tests.rs`, lavapipe) :
  - accord d'un pas (rupture de barrage en 60 × 40 contre un disque immergé, un bloc d'acier incliné de 20° et un disque dans
    l'air ; 20 pas CPU, puis 3 pas depuis le même état) : masses à 9e-7 près, températures à 2e-3 K (arrondi f32, loin des
    corps), pression à 0.05 Pa ;
  - la même rupture pendant 0.3 s (154 pas) : centre de masse de l'eau à 1e-7 m de celui du CPU, énergie cinétique à 1.4e-5
    près ; les mailles couvertes gardent leur seule trace de fluide (1e-6) ;
  - corps d'acier chauds dans l'eau sans pesanteur (bloc incliné à 80 °C, disque à 60 °C ; 0.3 s, 339 pas) : températures des
    corps à 1e-4 K de celles du CPU (refroidis de 0.92 et 0.64 K), énergie conservée à 9e-5 de la chaleur cédée, fluide à
    1.6e-4 K ; le disque a la même couleur à l'image ;
  - disque d'acier fixe dans l'eau au repos : poussée relue 27.6873 N/m (ρ g A = 27.6873, la même sur le CPU), force latérale
    3e-6 N/m ;
  - scènes sans corps : inchangées (essais GPU existants).

**Corps qui bougent sur le GPU : découpage hybride (choisi le 2026-12-16 ; corps libres à faire).**
- Principe : le CPU garde la géométrie et la mécanique des corps, le GPU garde le fluide, avec une synchronisation par pas, au
  moment où les corps avancent.
- Pourquoi ce partage :
  - Tout ce que les corps changent au fluide, face par face, est une formule locale de deux grandeurs : V, la vitesse normale du
    corps à la face (`body_vel_u`, `body_vel_v`), et A, l'ouverture (depuis la place `room`, déjà sur le GPU).
  - Ce sont la vitesse du mélange w = u + (1 − A) V, le débit collé A V, la part du corps (1 − A) V, le glissement
    (1 − A)(u/A − V) et le retour au débit u = w − (1 − A) V. Ils passent en WGSL sans peine.
  - La géométrie exacte reste sur le CPU : fractions (découpage des polygones), aires balayées du fluide porté
    (`carry_fluid`, 421 lignes), corps composés, mécanismes, contacts. La refaire en WGSL obligerait à tenir deux géométries
    exactes identiques (voie écartée).
- Déroulé d'un pas :
  1. GPU, début du pas :
     - `refresh` et pas de temps : la vitesse de surface des corps est passée en paramètre ; la borne de viscosité explicite
       près des corps est une réduction sur les mailles voisines d'un corps ;
     - forces, puis w, débit collé et glissement ;
     - transport des masses avec u − A V, de la quantité de mouvement avec w.
  2. Relecture : dt, et l'état d'une bande de mailles autour des corps. La bande compte les mailles couvertes au début ou à la
     fin du pas, plus deux mailles autour ; on relit masses, énergies de groupe, e, p, T et α.
  3. CPU : `move_bodies` tel quel, sur la simulation CPU tenue à jour dans la bande (cinématique, mécanismes, fractions,
     fluide porté, mailles à remplir). Puis V aux faces, place prévue (`body_planned_room`) et source des recouvrements.
  4. Envoi :
     - la bande, avec le fluide porté ;
     - `room`, et V aux faces de la bande ;
     - les débits portés (cu, cv), la place que les faces n'ont pas vue passer et la place prévue ;
     - la table des mailles du bord, pour la chaleur.
  5. GPU, fin du pas :
     - retour au débit avec la nouvelle position, glissement, thermique, chaleur des corps ;
     - projection : la part du corps (1 − A) V dans la divergence, la place rendue par les corps dans le second membre ;
     - travail de pression, avec la pression d'avant la projection et la place balayée ;
     - fin du pas.
- Corps libres, ensuite :
  - leur force se prend sur la pression relue au début du pas suivant, dans la même relecture ;
  - le couplage monolithique (terme de rang faible, GMRES sur le CPU) demande sur le GPU soit un GMRES, soit le terme symétrique
    dans le gradient conjugué (`BODY_NEWTON_SYMMETRIC`) : à comparer ;
  - les contacts restent sur le CPU.
- Coût attendu : une relecture et un envoi par pas, de la taille de la bande (quelques centaines de mailles), au lieu des séries
  de 8 pas sans synchronisation. Mesuré dans l'entrée suivante (la première version relit tout l'état, pas la bande).
- Débits comptés à travers une ligne : le fluide porté (`count_transfer`) est compté sur le CPU, à reporter sur les compteurs du
  GPU.
- Ordre de travail ((a) à (d) faits le 2026-12-16, entrée suivante) :
  - (a) V aux faces sur le GPU, et les noyaux de w, A V, (1 − A) V, du retour au débit et du glissement avec V ;
  - (b) pas en deux soumissions, bande relue et renvoyée, `move_bodies` sur le CPU ;
  - (c) projection et travail de pression ;
  - (d) essais d'accord CPU / GPU : piston dans l'air, disque tiré dans l'eau, palette sur pivot, vilebrequin ;
  - (e) corps libres.

**Corps à mouvement imposé sur le GPU (fait le 2026-12-16).**
- `gpu_unsupported_reason` ne refuse plus que les corps libres, les mécanismes libres et le prédicteur-correcteur avec des corps
  en mouvement. Un corps à vitesse, rotation, oscillation ou loi imposée, ou mené par un mécanisme, se calcule sur le GPU avec le
  découpage hybride de l'entrée précédente, étapes (a) à (d).
- GPU, première soumission (miroirs de `step_raw`) :
  - V aux faces (`bvu`, `bvv`, statiques, envoyés avec la géométrie) ; après les forces, `k_body_mix` passe à la vitesse du
    mélange, w = u + (1 − A) V, et garde le débit collé A V (`atu`, `atv`) ;
  - transport des masses avec u − A V (`adv_u`, `adv_v`), de la quantité de mouvement avec w (sans l'énergie cinétique perdue
    par le transport, comme sur le CPU) ; glissement des faces coupées avec V, (1 − A)(u/A − V) ;
  - pas de temps : la vitesse de surface des corps (paramètre `body_speed`) ; avec la viscosité implicite, la borne de viscosité
    explicite des mailles voisines d'un corps (`moving_visc_bound`), comme `choose_dt`.
- Milieu du pas (`move_bodies_mid_step`) :
  - relecture de dt et de la partie persistante de l'état, convertie comme par `download` ;
  - `move_bodies` tel quel sur le CPU (cinématique, mécanismes, fractions, fluide porté) ; place rendue par les corps moins la
    place prévue (`body_room`), place rendue par seconde (`body_room_rate`) ;
  - envoi de `room`, de V aux faces, de la table des mailles du bord, des débits portés et de la place que les faces n'ont pas vue
    passer ; les mailles où les corps ont porté du fluide sont reconverties comme par `upload` et renvoyées.
- GPU, seconde soumission :
  - `k_body_unmix` revient au débit avec la nouvelle position, u = w − (1 − A') V' ;
  - second membre de la projection : divergence des débits portés moins celle du débit collé, place rendue par seconde, place
    non vue ; vitesse de face a x + a (1 − a) V dans la projection et dans le frottement implicite ;
  - travail de pression avec la place balayée et la pression d'avant la projection (`p_start`).
- Pas refait (filet de sécurité, budgets) : corps, mécanismes et ressorts de contact remis à leur état du début du pas,
  géométrie renvoyée.
- Table des mailles du bord (échange de chaleur) : refaite à chaque pas, dans le double de la place qu'elle prenait à la
  création. Un bord qui la dépasse quand même est tronqué (ses mailles en trop n'échangent pas de chaleur pendant le pas) sans
  que `k_body_heat` lise hors de la table ; le solveur est recréé au prochain envoi (`bodies_fit`).
- Débits suivis : ce que les corps portent à travers une ligne est compté sur le CPU (`count_transfer`), puis ajouté aux
  compteurs du GPU quand le pas est accepté. Sans ce report, la relecture suivante l'effaçait, et le débit intégré ne redonnait
  plus la masse passée.
- Validations (`mp_gpu_tests.rs`) :
  - accord d'un pas (rupture de barrage en 60 × 40 traversée par une palette qui tourne sur son pivot dans l'eau, un disque tiré
    dans l'air et un bloc qui oscille au pied du mur ; 20 pas CPU, puis 3 pas depuis le même état) : masses à 8e-7 près,
    températures à 6e-4 K, pression à 0.02 Pa, vitesses à 5e-6 m/s ;
  - la même rupture pendant 0.3 s (127 pas) : centre de masse de l'eau à 1e-5 m de celui du CPU, énergie cinétique à 5e-5 près
    (3e-7 m et 8e-6 avant la masse de face unique, S1, pour le même accord d'un pas) ; les mailles couvertes gardent leur seule
    trace de fluide (1e-6) ;
  - piston à 5 cm/s dans un tube d'air fermé (2 s) : γ = 1.4022 par la pression (CPU 1.4020), 1.4007 par la température
    (1.4006) ; masse du gaz comprimé tenue à 3.5e-7 ;
  - disque tiré à 10 cm/s dans l'eau (1 s) : force de l'eau sur le disque (−0.5273, 27.755) N/m sur les deux, énergie cinétique
    à 3e-6 près, eau dans le disque ≤ 1e-3 ;
  - palette sur pivot dans l'eau (90°/s, 1 s) : énergie cinétique à 1e-4 près, masse d'eau à 3e-8 ;
  - disque poussé à 30 cm/s à travers une ligne de débit (`mp_experiment_tests.rs`) : débit intégré égal à la masse passée à
    8e-7 kg/m près ; au pas de 0.5 ms, plus grand écart de masse 0.6398 kg/m (CPU 0.6408). Au pas libre, le GPU ne relève
    qu'en fin de série de pas (10 relevés au lieu de 32) et en voit le maximum plus bas.
- Force relue : elle est recalculée sur l'état de la fin du pas (`refresh_fixed_body_forces`), pour les corps à mouvement imposé
  aussi. Sur le CPU seul, au pas de 1 ms (roue de `agitateur.exp` à 120 tr/min, 0.5 s), ce calcul suit le couple de la
  projection à 0.01 N près en moyenne (écart-type 0.24 N), pour un couple qui saute de 1.5 N d'un pas à l'autre (pointes à
  14 N quand une pale traverse les mailles). Relevé toutes les 5 ms, ce bruit fait des écarts-types de 0.8 à 1.6 N selon les
  pointes attrapées, sur le CPU comme sur le GPU : le couple se moyenne sur des tours entiers.
- Coût (Radeon intégrée contre 8 fils CPU ; `obstacles.exp` dont le disque oscille à 0.1 m/s, période 1 s) :
  - 120 × 80, 2 s : 95.9 s sur le GPU (4403 pas, 22 ms/pas), 99.9 s sur le CPU (4235 pas, 24 ms/pas) ; les deux corps fixes :
    58.5 s sur le GPU (14 ms/pas) ;
  - le milieu du pas coûte ~3.7 ms au CPU (relecture 1.0, conversion 0.6, `move_bodies` 1.1, place 0.3, renvoi 0.4), et le
    GPU attend pendant ce temps ;
  - 240 × 160, 0.25 s : 56.9 s (931 pas, 61 ms/pas) sur le GPU, 63.1 s sur le CPU (934 pas, 68 ms/pas) ;
  - petite grille (`agitateur.exp`, 60 × 50) : le GPU est ~35 % plus lent que le CPU (8.9 s contre 6.7 s à 120 tr/min).
- Écart au plan : toute la partie persistante est relue et les tranches touchées sont renvoyées entières, au lieu d'une bande
  de mailles autour des corps. La bande demande que le CPU ne garde hors d'elle que des mailles qu'il ne touchera pas, or le
  `refresh` de `carry_fluid` et la recherche des mailles à remplir parcourent tout le domaine : faite ensuite (entrée
  suivante).
- Reste : les corps libres, étape (e).

**Bande de mailles autour des corps (fait le 2026-12-16).** Au milieu du pas, le GPU ne relit et ne reçoit plus que les mailles
autour des corps.
- Méthodes comparées :
  - relire toute la partie persistante (entrée précédente) : simple, mais le coût suit la grille (33 tranches de n valeurs),
    alors que les corps ne touchent que leurs abords ;
  - copier la bande d'un tampon à l'autre, ligne par ligne et champ par champ : sans noyau, mais des centaines de copies par
    pas ;
  - un noyau qui range la bande dans une tranche contiguë, puis une seule copie et une seule relecture, de la taille de la
    bande : retenu.
- La bande :
  - la boîte de chaque corps en mouvement au début du pas (ses sommets, comme `carry_fluid`), élargie de 4 mailles
    (`BAND_MARGIN`) : ce que le corps parcourt en un pas (moins d'une maille, le pas suivant la vitesse de sa surface), la
    portée du fluide porté (deux mailles, `CARRY_REACH` : `carry_fluid` touche les faces jusqu'à une maille au-delà des boîtes
    du début et de la fin du pas, et les mailles de ces faces) et une maille de marge ;
  - la boîte de chaque corps fixe, élargie d'une maille (`FIXED_REACH`) : le filet des mailles à remplir de `carry_fluid` passe
    aussi sur leurs mailles coupées, et y prend leurs voisines.
- GPU : à la fin de la première soumission, `k_band_gather` range maille par maille les champs que le CPU lit et change (masses
  et fractions des phases, ε, énergies et températures des groupes, p − p_ref, T, ρ_mix : 2 n_p + 2 n_g + 4 valeurs), copiés
  derrière la soumission : leur relecture suit celle de dt sans autre attente. `k_band_scatter` les remet en place au début de la
  seconde soumission, si les corps ont changé une maille. Indices des mailles en f32 (exacts jusqu'à 2²⁴ mailles) ; une bande
  trop grande pour un seul envoi de groupes (65 535) est relue entière.
- CPU : `move_bodies_in` ne lit et ne change le fluide que dans la bande. Une maille à remplir n'y est cherchée que si elle et
  ses quatre voisines y sont. Les mailles à renvoyer sont celles où les corps ont porté du fluide, relevées avant `refresh`
  (après lui, le réalignement f64 des traces de groupe pouvait en ajouter loin des corps, BUGFIXES.md) ; `refresh` ne passe
  ensuite que sur la bande (`refresh_cells`, le même calcul maille par maille). Place rendue et place par seconde sont calculées
  sur la bande, nulles ailleurs, où les corps ne touchent pas le fluide. Hors de la bande, le CPU garde des copies périmées de
  l'état du GPU, qu'il ne lit pas.
- Garde-fou : après `move_bodies`, chaque corps en mouvement doit être resté dans la bande, portée du fluide porté comprise ;
  sinon le même pas est refait en relisant tout l'état (`band_overflows`). Aucun dans les essais (40 à 300 pas) avec la marge
  de 4.
  Diagnostic : `MP_GPU_NO_BAND=1` relit tout l'état à chaque pas.
- Validation :
  - `gpu_band_of_cells_around_moving_bodies_gives_the_full_readback_state` : avec la bande, sans elle et avec une bande sans
    marge, même état au bit près (masses, e, p, T, u, v, positions des corps) sur la rupture de barrage traversée par une
    palette, un disque et un bloc (40 pas, bande de 541 mailles sur 2400), une came et sa plaque menées dans l'eau (40 pas, 363
    sur 1800) et `obstacles.exp` dont le disque oscille (150 pas : l'eau atteint le bloc fixe ; 486 sur 9600). Sans marge, les
    corps sortent de la bande à chaque pas, et le pas refait en relisant tout l'état redonne le même état ;
  - expériences entières, avec et sans la bande : mêmes relevés au bit près (`obstacles.exp` dont le disque oscille, 2 s, 4315
    pas ; la même en 240 × 160, 0.25 s ; `agitateur.exp`, trois vitesses).
- Coût (portable : Ryzen 7 et Radeon intégrée, mode d'alimentation équilibré ; le même calcul CPU y a pris de 76 à 96 s d'une
  heure à l'autre, d'où des mesures alternées) :
  - milieu du pas (`gpu_moving_bodies_step_cost`, `obstacles.exp` dont le disque oscille, 120 × 80, pas 20 à 320) : 4.1 →
    1.2 ms (relecture 1.1 → 0.03, conversion 1.0 → 0.08, `move_bodies` 1.7 → 0.9, place 0.13 → 0.04, envoi 0.13 → 0.11) ;
    pas 16.6 → 13.4 ms ;
  - 120 × 80, 2 s (4315 pas), mesures alternées : 69.8, 72.5 et 78.2 s avec la bande ; 78.4, 82.1 et 97.2 s sans (−12 % en
    médiane, ~2 ms par pas) ; 76 à 96 s sur le CPU ;
  - 240 × 160, 0.25 s (une mesure chacun) : 38.1 s avec la bande, 39.2 s sans (932 pas), 51.4 s sur le CPU ;
  - 60 × 50 (`agitateur.exp`, 120 tr/min, une mesure chacun) : 8.7 s avec la bande, 8.9 s sans, 5.1 s sur le CPU : sur une
    petite grille, le calcul du GPU lui-même et les deux attentes de chaque pas (dt, puis la fin du pas) dominent.
- Reste : les deux synchronisations de chaque pas ; au milieu, `move_bodies` (fractions des corps, fluide porté) et l'envoi de
  tableaux de taille n (place, vitesse aux faces, débits portés), pendant que le GPU attend.

**Liaisons et ressorts (fait le 2026-12-16).** But : des mécanismes de toutes sortes entre corps libres — chaînes et boucles
articulées, glissières, corps soudés, tiges sans masse, engrenages et courroies, ressorts, cordes, amortisseurs, rappels de
torsion — et non plus les seuls mécanismes à un degré de liberté (`mécanisme`, corps menés par un angle).
- Méthodes comparées :
  - coordonnées réduites (un angle par articulation, équation de Lagrange du mécanisme) : exactes, mais à écrire pour chaque
    topologie ; une boucle fermée (quadrilatère, bielle-manivelle libre) y devient une équation algébrique à tenir à part ;
  - liaisons en ressorts raides (pénalité) : simples, mais le pas suit la raideur (le moindre écart à la liaison doit se
    corriger en quelques pas), ou il faut un amortissement numérique ; écarté (stabilité et conservation d'abord) ;
  - coordonnées maximales et multiplicateurs de Lagrange (Box2D, Bullet, ODE) : chaque corps garde ses trois mouvements,
    chaque liaison les contraint par des équations C(x) = 0 ; chaînes et boucles s'écrivent de la même façon. Retenu : le
    couplage avec la pression travaille déjà corps par corps (trois inconnues par corps libre dans le terme de rang faible).
- Liaisons (`mp_links.rs`, `Joint`) : articulation (2 équations), glissière (2), pivot glissant (1), soudure (3), tige sans
  masse (1), rapport de rotation ω_B = k ω_A (1 ; engrenage k < 0, courroie k > 0, sans dents), entre deux corps ou entre un
  corps et le décor. Jacobiennes exactes de C par rapport à (Vx, Vy, ω) de chaque corps, autour de son centre de masse.
- Vitesses : les corps libres reliés (liaisons et ressorts, composantes connexes) forment un GROUPE. Sa vitesse de fin de pas
  minimise ½ Vᵀ K V − Vᵀ b sous G V = g, K = M + dt D et b = M Vⁿ + dt F (ce que chaque corps apporte déjà à la projection),
  dans les mouvements permis de chaque corps (axes bloqués, pivot propre) V = B y :
  y = H⁻¹ (Bᵀ b + G_rᵀ μ), μ = S⁺ (g − G_r H⁻¹ Bᵀ b), H = Bᵀ K B, G_r = G B, S = G_r H⁻¹ G_rᵀ.
  - S⁺ : pseudo-inverse (Jacobi, valeurs propres sous 1e-10 de la plus grande écartées), pour les liaisons redondantes (une
    soudure doublée, un parallélogramme articulé) ; les lignes de G sont normées dans la métrique H⁻¹.
  - Dans la projection, la mobilité du groupe, W = B (H⁻¹ − H⁻¹ G_rᵀ S⁺ G_r H⁻¹) Bᵀ, remplace celle de chaque corps dans le
    terme de rang faible : la pression et le mécanisme se résolvent ensemble, la masse ajoutée reste implicite, sans itération
    entre le fluide et le mécanisme. La vitesse s'écrit V = v0 − dt W s (s : les forces de pression sur les corps), et les
    forces des liaisons, μ/dt le long de G, ne travaillent pas.
  - Cible de vitesse : g = G V̂ − (C(x̃) − C(x))/h, x̃ la pose qu'atteindrait chaque corps en un pas à sa vitesse actuelle V̂
    (`predicted_pose`, pivot propre compris) : la vitesse obtenue est la corde du pas qui vient, qui garde C au second ordre
    (SHAKE ; Ryckaert, Ciccotti et Berendsen 1977). Avec g = 0 (la tangente à la pose du début du pas), le pas sortait de la
    liaison d'ordre h² V²/R ; la projection des positions reprenait cet écart sans toucher la vitesse, et la part de vitesse
    hors de la liaison qui en restait était retirée au pas suivant : une perte d'énergie relative (ω h)² par pas (erreur
    numérique). Un quadrilatère articulé perdait ainsi 30 % de son énergie en 1.5 s, 5.07 J/m en 2 s hors du travail de
    l'air ; avec la cible prédictive, 0.03 J/m. L'écart C(x) n'entre pas dans g (il donnerait une vitesse C/h, une poussée
    à chaque pas) : la projection des positions le reprend.
- Positions (`project_links`) : après le déplacement des corps, les corps d'un groupe sont ramenés sur leurs liaisons par
  Gauss–Newton, la plus petite correction pour l'énergie cinétique (métrique de la masse, dans les mouvements permis), jusqu'à
  1e-9 maille (10 itérations au plus) ; avant le calcul des fractions de maille.
- Ressorts (`Spring`) : linéaires entre deux points, F = k (L − L0) + c L̇ le long de la ligne (une corde ne tire qu'au-delà de
  L0) ; de torsion, Γ = k (Δθ − a0) + c Δω. La raideur est explicite, comme les forces des contacts (saute-mouton : sans perte
  d'énergie), avec une borne du pas, h ≤ T/20, T = 2π/√(k Σ g·M⁻¹g) sur les corps libres de ses extrémités (sans la masse
  ajoutée ni les liaisons, qui allongent la période : borne prudente ; écart de période (ω h)²/24 ≈ 0.4 % au plus).
  L'amortisseur est implicite : K += dt c g gᵀ, stable quel que soit c.
- Contacts : les deux corps d'une liaison ne se touchent pas (les pièces d'une articulation se recouvrent). Un corps relié
  entraîne son groupe : la masse effective de ses contacts est celle du groupe sous les liaisons, 1/(eᵀ W e), et la charge des
  ressorts règle la raideur d'un contact qui naît. Une roue de 1.4 kg/m sous une caisse de 9 kg/m (4.2 fois son poids), réglée
  sur sa seule masse, s'enfonçait hors de la peau de contact ; elle se pose maintenant à 5e-5 m de sa place, articulée ou
  suspendue (BUGFIXES.md). Au passage, une maille solide rendait un sommet par sa face exposée la plus lointaine : un corps
  entré dans une étagère d'une maille y restait.
- Protocole : `liaison <type> entre X [(x, y)] et Y [(x, y)] …` et `ressort | corde | amortisseur | ressort de torsion entre …`
  (EXPERIENCES.md), relevés `liaison "L" fx | fy | force | couple`, `ressort "R" longueur | angle | tension | couple | énergie`,
  `corps n fx | fy | couple liaisons` ; état complet en version 31.
- Validations (`mp_links.rs`, `mp_experiment_tests.rs`), maille de 1 cm dans l'air sauf mention :
  - disque d'acier sur une tige sans masse : période 0.6355 s (point matériel 0.6356), écart à la tige 4e-17 m, amplitude
    × 0.99920 en 1 s (× 0.99287 avec la cible tangente) ;
  - double pendule (deux disques, deux tiges) lâché sur chacun de ses modes à 4° : 0.8291 et 0.3460 s, contre 0.8292 et
    0.3464 s pour le double pendule idéal intégré en RK4 avec ses équations non linéaires (à cette amplitude, la linéarisation
    s'écarte déjà de 0.9 % pour le mode rapide) ; rapports d'amplitude ±√2 à 5 % près. Mode rapide, aux pas ≤ 10, 5, 2.5,
    1.25 ms : −0.113, −0.019, +0.005, +0.011 % : ordre 2, jusqu'à l'écart que l'air y met ;
  - masse sur un ressort : 0.2499 s dans l'air (2π √(m/k) = 0.2500 s) ; dans l'eau, masse ajoutée apparente C_a 0.68, 0.88 et
    0.98 à 3, 6 et 12 mailles par diamètre (1 pour un cylindre) ;
  - ressort amorti à ζ = 0.05 : décréments logarithmiques 0.319, 0.311, 0.313 (2πζ/√(1 − ζ²) = 0.3146) ;
  - bloc sur une glissière inclinée de 30° : 0.22109 m parcourus (g sin α t²/2 = 0.22117), à 2e-16 m de l'axe ;
  - bras sur un pivot glissant horizontal : aucune force horizontale, il tourne autour de son centre de masse, période 0.2867 s
    contre 0.2872 s par l'équation exacte (RK4) ;
  - quadrilatère articulé libre : E − E₀ − W (W : travail de l'air) ≤ 2.8e-3 de son amplitude d'énergie aux rebroussements de
    la manivelle, écart aux articulations 9.5e-12 m ;
  - engrenage −1/2 entre deux disques sur des pivots : rapport tenu à 3e-15, énergie de rotation × 0.99998 ;
  - deux plaques soudées en équerre qui tombent : pose relative tenue à 1e-11, chute 0.19645 m (g t²/2 = 0.19687, l'air) ;
  - par le protocole : un bras articulé au décor, un disque au bout d'une tige, un ressort : l'articulation porte 101.19 N/m
    pour un poids de 101.20 N/m ; une soudure et une glissière posées sans point tiennent leurs corps tels qu'ils sont posés.
  - Diagnostics (essais ignorés) : le travail de l'air sur le quadrilatère ne dépend ni de l'épaisseur des barres ni de la
    maille ; un bras seul sur une articulation au décor et le même bras sur son pivot propre donnent le même mouvement, un bras
    fait de deux moitiés soudées aussi.
- Exemples : `pendule_double.exp` (deux doubles pendules lâchés à 0.1° d'écart : le chaos ; composant `maillon.exp`),
  `triple_pendule.exp` (dans l'eau, qui l'éteint ; pendue, la première tige porte le poids apparent des billes),
  `volet.exp` (plaque articulée retenue par un ressort de torsion dans un courant d'eau), `suspension.exp` (voiture suspendue
  et voiture rigide sur une arête de 1 cm : la caisse suspendue monte de 5 mm, la rigide saute de 11 mm et cale presque ;
  composant `roue_suspendue.exp`).
- Sur le GPU : les corps libres, donc les liaisons et les ressorts, restent sur le CPU.

**Commandes des liaisons (fait le 2026-12-17).** Moteurs, couples, frottement sec, butées et ruptures sur les liaisons : de quoi
faire des mécanismes qui travaillent (treuil, vérin, charnière qui freine, porte qui bute, fronde qui lâche). Elles portent sur
la coordonnée de la liaison : la rotation de B par rapport à A (articulation, pivot glissant ; c = θ_B − θ_A) ou le déplacement
de l'ancrage de B le long de l'axe (glissière ; et la course d'un pivot glissant).
- Moteur à vitesse imposée (`moteur ω` ou `moteur v`) : une équation de plus, c − c★(t) = 0, dont la cible avance de ω h au
  déplacement des corps (avant leur remise sur les liaisons) ; sa vitesse visée dans g reçoit ω. Le couple ou la force qu'il
  fournit est le multiplicateur de cette équation (relevé `liaison "L" couple`). Avancée à la projection, la cible avait un pas
  de retard (0.04 rad à 60 tr/min) : la pose du pas n est ramenée sur la cible du temps n + 1. Mesuré : un demi-tour en 0.5 s
  à 60 tr/min, à 1e-9 rad ; un vérin de glissière à 5 cm/s, à 1e-9 m.
- Couple ou force imposés (`couple τ`, `force F`) : un effort constant, comme la tension d'un ressort, dans b. Un volant libre
  sous 0.1 N : ω à +0.6 % de τ t / I.
- Frottement sec (`frottement f`), Coulomb, collé-glissé. Méthodes comparées :
  - amortisseur régularisé c = f / max(|ċ|, ε) : implicite, mais il met des pas à décoller (la vitesse croît d'un facteur
    charge/f par pas depuis ε : 0.5 % du glissement attendu en 30 ms à pas de 10 ms), et une charge sous f la fait ramper (à la
    vitesse ε × charge/f) ; écarté ;
  - collé-glissé (retenu) : collée, une équation tient la coordonnée (c − c_collée = 0) et son multiplicateur donne l'effort
    qui la tient ; s'il dépasse f, la liaison glisse au pas suivant sous l'effort constant f, dans le sens opposé à cet effort ;
    elle se recolle quand la vitesse relative s'annule ou s'inverse. Exact quand elle tient (barre chargée sous f : 1e-15°),
    un pas de retard au décollage ; en glissement, α = (Γ_poids − f)/I à −0.6 %.
- Butées (`butées a b` en degrés, `course a b` en mètres, depuis la pose ; `rebond e`) : un ressort unilatéral au-delà des
  limites, comme un contact (mp_contacts.rs) plutôt qu'une inégalité dans la résolution (qui demanderait une complémentarité
  couplée à la pression) :
  - raideur : huit pas par période sur la masse effective de la coordonnée — rotation de chaque corps autour de la liaison,
    I + m s², les deux corps en série — prise au premier pas du choc et gardée jusqu'à sa fin, le pas borné en conséquence ;
    à l'approche, le pas n'y fait pas entrer de plus de 0.01 rad (ou d'un quart de maille). Avec la masse du seul centre de
    masse (quatre fois trop petite pour une barre articulée au bout), la butée était molle (1.4° d'enfoncement) ; avec une
    raideur qui suit un pas qui double pendant le choc, l'énergie du ressort se perdait (rebond 0.28 pour 0.5) ;
  - amortissement implicite calé sur le schéma discret : c h / m = e^(−3/N) − 1 (N = 8), ajusté sur le choc d'un ressort
    explicite et d'un amortisseur implicite (la valeur continue 2 ζ ω m amortit davantage à ce pas). Le rebond obtenu dépend un
    peu de l'entrée dans le choc (3 à 5 pas) : barre articulée lâchée sur une butée à 10 rad/s, rebond 0.58 pour 0.5,
    enfoncement 0.42°.
- Rupture (`rupture F`, N/m) : au-delà de cette force, la liaison ne tient plus rien (et ses corps se touchent de nouveau) ;
  notée au journal. `défaire liaison "L"` (action, aussi dans une règle `quand`) fait de même.
- Pas refait : les liaisons sont dans l'instantané du pas (cible des moteurs, collé ou glissant, ruptures). État en version 35.
- Exemple : `trebuchet.exp` (bras de bois articulé, contrepoids articulé, fronde en tige défaite par une règle à −100°, butées) :
  le boulet monte à 2.3 m et retombe 5 m plus loin.

## 9. Choix (validés le 2026-11-24)

- Corps rigides seulement, en 2D, formes convexes (disque, rectangle, polygone), et leurs unions et différences (corps composés,
  2026-12-10).
- Couplage par domaine fictif (phase rigide dans le mélange), avec repli monolithique si les corps légers posent problème. Le repli
  a servi dès l'étape 3 : les vitesses des corps libres sont des inconnues de la projection.
- Ordre : corps fixes, puis mouvement imposé, puis mouvement libre, puis contacts (faits) ; une température par corps au début.
- Pas de corps de forme quelconque au début : plus tard, par décomposition en polygones convexes (faite le 2026-12-10 : corps
  composés, § 8).

## Références

- P. Angot, C.-H. Bruneau, P. Fabrie (1999), A penalization method to take into account obstacles in incompressible viscous flows,
  Numer. Math. 81, 497–520.
- S. V. Apte, M. Martin, N. A. Patankar (2009), A numerical method for fully resolved simulation (FRS) of rigid particle–flow
  interactions in complex flows, J. Comput. Phys. 228, 2712–2738.
- C. Batty, F. Bertails, R. Bridson (2007), A fast variational framework for accurate solid-fluid coupling, ACM Trans. Graph. 26(3)
  (SIGGRAPH) — [PDF](https://cs.uwaterloo.ca/~c2batty/papers/Batty07.pdf).
- W.-P. Breugem (2012), A second-order accurate immersed boundary method for fully resolved simulations of particle-laden flows,
  J. Comput. Phys. 231, 4469–4498.
- M. Carlson, P. J. Mucha, G. Turk (2004), Rigid fluid: animating the interplay between rigid bodies and fluid, ACM Trans. Graph.
  23(3), 377–384 — [PDF](https://faculty.cc.gatech.edu/~turk/my_papers/rigid_fluid.pdf).
- P. Causin, J.-F. Gerbeau, F. Nobile (2005), Added-mass effect in the design of partitioned algorithms for fluid–structure
  problems, Comput. Methods Appl. Mech. Engrg. 194, 4506–4527.
- S. C. R. Dennis, G.-Z. Chang (1970), Numerical solutions for steady flow past a circular cylinder at Reynolds numbers up to 100,
  J. Fluid Mech. 42, 471–489 (C_D = 1.522 à Re = 40, ≈ 2.05 à Re = 20).
- E. A. Fadlun, R. Verzicco, P. Orlandi, J. Mohd-Yusof (2000), Combined immersed-boundary finite-difference methods for
  three-dimensional complex flow simulations, J. Comput. Phys. 161, 35–60.
- Flow Science, A fixed mesh method for general moving objects in fluid flow (note technique TN73, modèle GMO de FLOW-3D) —
  [PDF](https://flow3d.co.kr/wp-content/uploads/A-Fixed-Mesh-Method-for-General-Moving-Objects-in-Fluid-Flow.pdf).
- F. Gibou, C. Min (2012), Efficient symmetric positive definite second-order accurate monolithic solver for fluid/solid
  interactions, J. Comput. Phys. 231, 3246–3263 —
  [PDF](https://me.ucsb.edu/sites/me.ucsb.edu/files/publications/Gibou/FG_Pub38.pdf).
- R. Glowinski, T.-W. Pan, T. I. Hesla, D. D. Joseph (1999), A distributed Lagrange multiplier/fictitious domain method for
  particulate flows, Int. J. Multiphase Flow 25, 755–794 —
  [PDF](https://dept.aem.umn.edu/people/faculty/joseph/archive/docs/IJMF-1999.25-DLM-FDM.pdf).
- R. Glowinski, T.-W. Pan, T. I. Hesla, D. D. Joseph, J. Périaux (2001), A fictitious domain approach to the direct numerical
  simulation of incompressible viscous flow past moving rigid bodies: application to particulate flow, J. Comput. Phys. 169,
  363–426.
- P. Gondret, M. Lance, L. Petit (2002), Bouncing motion of spherical particles in fluids, Phys. Fluids 14, 643–652.
- C. W. Hirt, J. M. Sicilian (1985), A porosity technique for the definition of obstacles in rectangular cell meshes, 4th Int. Conf.
  on Numerical Ship Hydrodynamics, Washington (méthode FAVOR).
- T. Kajishima, S. Takiguchi, H. Hamasaki, Y. Miyake (2001), Turbulence structure of particle-laden flow in a vertical plane channel
  due to vortex shedding, JSME Int. J. Ser. B 44, 526–535.
- T. Kempe, J. Fröhlich (2012), An improved immersed boundary method with direct forcing for the simulation of particle laden flows,
  J. Comput. Phys. 231, 3663–3684.
- A. J. C. Ladd (1994), Numerical simulations of particulate suspensions via a discretized Boltzmann equation. Part 1, J. Fluid
  Mech. 271, 285–309.
- J. Lee, J. Kim, H. Choi, K.-S. Yang (2011), Sources of spurious force oscillations from an immersed boundary method for
  moving-body problems, J. Comput. Phys. 230, 2677–2695.
- I. Martínez-Estévez et al., Coupling of an SPH-based solver with a multiphysics library (DualSPHysics + Project Chrono) —
  [arXiv:2104.00537](https://arxiv.org/abs/2104.00537).
- R. Mittal, G. Iaccarino (2005), Immersed boundary methods, Annu. Rev. Fluid Mech. 37, 239–261.
- OpenFOAM, contraintes des corps à 6 DDL —
  [sixDoFRigidBodyMotionConstraints](https://cpp.openfoam.org/v7/namespaceFoam_1_1sixDoFRigidBodyMotionConstraints.html).
- N. A. Patankar, P. Singh, D. D. Joseph, R. Glowinski, T.-W. Pan (2000), A new formulation of the distributed Lagrange
  multiplier/fictitious domain method for particulate flows, Int. J. Multiphase Flow 26, 1509–1524.
- C. S. Peskin (2002), The immersed boundary method, Acta Numerica 11, 479–517.
- Rapier (moteur physique en Rust), blocage des translations et rotations —
  [guide](https://rapier.rs/docs/user_guides/rust/rigid_bodies) ; Box2D : [box2d.org](https://box2d.org).
- A. Robinson-Mosher, T. Shinar, R. Fedkiw (2008), Two-way coupling of fluids to rigid and deformable solids and shells, ACM Trans.
  Graph. 27(3) (SIGGRAPH).
- J. H. Seo, R. Mittal (2011), A sharp-interface immersed boundary method with improved mass conservation and reduced spurious
  pressure oscillations, J. Comput. Phys. 230, 7347–7363 —
  [PDF](https://engineering.jhu.edu/fsag/wp-content/uploads/2014/06/JCP_Seo_Mittal_2011_2.pdf).
- N. Sharma, N. A. Patankar (2005), A fast computation technique for the direct numerical simulation of rigid particulate flows,
  J. Comput. Phys. 205, 439–457.
- D. J. Tritton (1959), Experiments on the flow past a circular cylinder at low Reynolds numbers, J. Fluid Mech. 6, 547–567.
- H. S. Udaykumar, R. Mittal, P. Rampunggoon, A. Khanna (2001), A sharp interface Cartesian grid method for simulating flows with
  complex moving boundaries, J. Comput. Phys. 174, 345–380.
- M. Uhlmann (2005), An immersed boundary method with direct forcing for the simulation of particulate flows, J. Comput. Phys. 209,
  448–476.
- D. Wan, S. Turek (2006), Direct numerical simulation of particulate flow via multigrid FEM techniques and the fictitious boundary
  method, Int. J. Numer. Meth. Fluids 51, 531–566.
