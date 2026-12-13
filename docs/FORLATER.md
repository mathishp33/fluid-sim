# Pour plus tard

- Ajouter l'acoustique
- Permettre Ma > 1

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
