//! Fenêtre d'EXPÉRIENCE (format des protocoles : EXPERIENCES.md). Un protocole écrit en français — départ, mesures, actions en temps
//! simulé — qu'on exécute pas à pas avec ses mesures et ses résultats (même moteur que la ligne de commande : `mp_experiment`), et
//! des conditions initiales faciles à poser :
//!
//!  * pinceaux et rectangles sur l'image, comme dans la fenêtre multiphasique : chaque geste devient une ligne du protocole
//!    (« remplir trait … avec "eau" à 293.15 K »), insérée avant le premier « simuler » ; l'aperçu est reconstruit depuis le texte,
//!    ce qu'on voit est donc exactement ce que la ligne de commande rejouera ;
//!  * champs de valeurs (température, vitesses, fraction d'un fluide, solides) lus dans un fichier CSV ou une image PNG, ou donnés
//!    par une formule en x, y.
//!
//! Clic droit sur l'image : copie les coordonnées (en mètres) de la maille, à coller dans le protocole.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use egui::{Color32, ColorImage, PointerButton, Pos2, Rect, Sense, Stroke, TextureHandle, TextureOptions};

use crate::simulation::multi::mp_experiment::{
    apply_action, fmt_num, fmt_point, initial_state, protocol_zones, results_dir, Action, Protocol, RunState, Runner, Step, Zone,
};
use crate::simulation::multi::mp_script::{insert_initial_line, parse_all, parse_all_in, zone_text};
use crate::simulation::multi::mp_view::{cell_info, compute_stats, render_rgba, MpDisplay, MpScenario, MpStats, RenderOpts};
use crate::simulation::multi::multiphase::MultiphaseSim;
use crate::window::WindowAction;
use crate::window::starting_window::SimulationSettings;

const FRAME_BUDGET: Duration = Duration::from_millis(14);
/// délai après la dernière frappe avant de reconstruire l'aperçu des conditions initiales
const REBUILD_DELAY: Duration = Duration::from_millis(600);

#[derive(Clone, Copy, PartialEq)]
enum Tab {
    Protocol,
    Initial,
}

/// Outil des conditions initiales (pinceau ou rectangle)
#[derive(Clone, Copy, PartialEq, Debug)]
enum CiTool {
    Fill,
    Solid,
    Body,
    Temperature,
    Clear,
    Ignite,
    Sink,
    Emitter,
    Grille,
    Valve,
    Pump,
    CheckValve,
    Accelerator,
    Teleporter,
    Sponge,
}

impl CiTool {
    const ALL: [CiTool; 15] = [
        CiTool::Fill,
        CiTool::Solid,
        CiTool::Body,
        CiTool::Temperature,
        CiTool::Clear,
        CiTool::Ignite,
        CiTool::Sink,
        CiTool::Emitter,
        CiTool::Grille,
        CiTool::Valve,
        CiTool::Pump,
        CiTool::CheckValve,
        CiTool::Accelerator,
        CiTool::Teleporter,
        CiTool::Sponge,
    ];
    fn name(self) -> &'static str {
        match self {
            CiTool::Fill => "Remplir d'un fluide ou d'un mélange",
            CiTool::Solid => "Solide",
            CiTool::Body => "Corps rigide (disque au clic, rectangle tiré)",
            CiTool::Temperature => "Température (composition gardée)",
            CiTool::Clear => "Effacer (solides, cellules spéciales)",
            CiTool::Ignite => "Allumer (noyau de gaz brûlés)",
            CiTool::Sink => "Puits",
            CiTool::Emitter => "Émetteur",
            CiTool::Grille => "Grille (arrête les grains)",
            CiTool::Valve => "Vanne (ouverture réglable)",
            CiTool::Pump => "Pompe / compresseur (débit imposé)",
            CiTool::CheckValve => "Clapet anti-retour (un seul sens)",
            CiTool::Accelerator => "Accélérateur (force de volume)",
            CiTool::Teleporter => "Téléporteur (aspire ici, rejette ailleurs)",
            CiTool::Sponge => "Éponge (bord absorbant : vagues et ondes amorties)",
        }
    }
}

/// mouvement d'un corps posé par l'outil « Corps »
#[derive(Clone, Copy, PartialEq, Debug)]
enum BodyMode {
    Fixed,
    Imposed,
    Free,
}

/// couleur du contour d'un corps selon son premier groupe de contact (bleu clair : le groupe 1, celui de tous les corps sauf mention)
fn body_outline(groups: u32) -> Color32 {
    let [r, g, b] = crate::simulation::multi::mp_view::body_outline_rgb(groups);
    Color32::from_rgb(r, g, b)
}

/// pivot d'un corps posé par l'outil : milieu d'un côté de sa boîte (charnière)
#[derive(Clone, Copy, PartialEq, Debug)]
enum PivotAt {
    None,
    Left,
    Right,
    Bottom,
    Top,
}

impl PivotAt {
    const ALL: [PivotAt; 5] = [PivotAt::None, PivotAt::Left, PivotAt::Right, PivotAt::Bottom, PivotAt::Top];
    fn name(self) -> &'static str {
        match self {
            PivotAt::None => "aucun",
            PivotAt::Left => "bord gauche",
            PivotAt::Right => "bord droit",
            PivotAt::Bottom => "bord bas",
            PivotAt::Top => "bord haut",
        }
    }
    /// point du pivot pour un corps de boîte (lo, hi)
    fn point(self, lo: [f64; 2], hi: [f64; 2]) -> Option<[f64; 2]> {
        let (mx, my) = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]));
        match self {
            PivotAt::None => None,
            PivotAt::Left => Some([lo[0], my]),
            PivotAt::Right => Some([hi[0], my]),
            PivotAt::Bottom => Some([mx, lo[1]]),
            PivotAt::Top => Some([mx, hi[1]]),
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Shape {
    Brush,
    Rect,
}

#[derive(Clone, Copy, PartialEq)]
enum FieldKind {
    T,
    Vx,
    Vy,
    Fraction,
    Solid,
}

#[derive(Clone, Copy, PartialEq)]
enum SolidThermal {
    Passive,
    Isothermal,
    Heater,
}

const SYNTAX_HELP: &str = "\
Une commande par ligne ; # commentaire ; noms entre guillemets ; point décimal ; unités facultatives (m, s, K par défaut).
Coordonnées en mètres, origine en bas à gauche, y vers le haut.

DÉPART (première ligne)
  départ scénario \"Rupture de barrage\" grille 160 x 120 maille 5 mm [gravité 9.81]
  départ état \"etat.mps\"                      (état complet enregistré)
  matériaux \"bibliotheque.json\"                (sinon matériaux par défaut)
  calcul gpu                                    (ou cpu)

ZONES
  partout · disque (x, y) rayon r · rect (x1, y1) (x2, y2) · point (x, y) · trait (x1, y1) (x2, y2) … rayon r
  zone \"cuve\" = rect (0.1, 0) (0.3, 0.2)   puis   zone \"cuve\" à la place d'une zone (d'un point : zone \"capteur\" = point (x, y))

CONDITIONS INITIALES ET ACTIONS (instantanées)
  remplir <zone> avec \"eau\" [à 20 °C] [à 2 bar]   (pression absolue en haut de la zone, le poids du fluide en dessous)
  température <zone> 350 K
  solide <zone> \"acier\" [isotherme 400 K | chauffant 1e6 W/m³] [à T]
        [adhérent | mobile (0.1, 0) m/s | rotation 60 tr/min [autour de (x, y)]]   (le fluide colle à sa surface, qui peut glisser ou tourner)
  corps disque (x, y) rayon r \"acier\" | corps rect (x1, y1) (x2, y2) \"verre\" [angle 30] | corps polygone (x1, y1) (x2, y2) (x3, y3) \"acier\"
        (corps rigide aux bords lissés ; angle en degrés) — fixe, ou mouvement imposé :
        vitesse (vx, vy) · rotation 90 (°/s, rad/s, tr/min) · oscillation (vx, vy) période 1 s · oscillation rotation 30 période 2 s · pivot (x, y)
        ou en formules (t, x, y, vx, vy, ax, ay, angle, rotation, x0, y0) : position | vitesse | accélération formule \"…\" \"…\" · angle | rotation formule \"…\"
        — ou libre, poussé par l'écoulement : libre [bloqué x | y | rotation] [pivot (x, y)] [vitesse (vx, vy)] [masse volumique 600 kg/m³]
          [rebond 0.5] [frottement 0.3] [force formule \"-100*(x - x0)\" \"0\"] [couple formule \"…\"]   (contacts contre les bords, les solides, les corps)
        — tout corps : à 80 °C   (température de départ ; il échange ensuite sa chaleur avec le fluide) · nom \"bille\"   (relevés corps \"bille\" y)
          · groupe 2 [et 3]   (groupes de contact, 1 par défaut : deux corps sans groupe commun se traversent ; aussi vilebrequin, roue, pièce)
  vilebrequin (x, y) rayon 2 cm bielle 6 cm \"acier\" [axe 90] [alésage 4 cm] [piston 1 cm] [cylindre] [chambre 1 cm] [angle 0]
        rotation 600 tr/min (mené) | libre [rotation …] [inertie 0.005] [couple \"-0.001*rotation\"]   (manivelle, bielle, piston)
        [nom \"gauche\"]   (relevés vilebrequin \"gauche\" angle ; pièces corps \"gauche.manivelle\" | \"gauche.bielle\" | \"gauche.piston\")
  mécanisme \"train\" rotation 300 tr/min | libre [inertie 0.01] [couple \"-0.01*rotation\"]   (un arbre ; roues et pièces s'y ajoutent)
  roue (x, y) rayon 3.6 cm [\"acier\"] sur \"train\" [rapport k] | engrène \"pignon\"   [dents 12 | pales 8 longueur 3 cm [épaisseur 1 cm]] [nom \"pignon\"]
        (dents en développante, module 2r/n d'au moins trois mailles ; engrène : sens inverse, rapport des rayons)
  pièce rect (x1, y1) (x2, y2) [\"acier\"] sur \"train\" position \"x0 + 0.02*theta\" \"y0\" [angle \"a0 + angle\"]   (formules de la rotation)
  liaison articulation entre \"bras\" et décor en (x, y)   (entre deux corps, ou un corps et le décor ; un corps : \"nom\" ou numéro ;
        au moins un corps libre) · liaison glissière | pivot glissant entre X et Y [en (x, y)] axe (1, 0) | angle 30   (pivot glissant : il tourne)
        · liaison soudure entre X et Y [en (x, y)]
        · liaison tige entre X [(x1, y1)] et Y [(x2, y2)] [longueur L]   (tige sans masse ; sans point, le centre du corps)
        · liaison engrenage | courroie | rapport entre X et Y rapport 0.5   (ω de Y = −0.5 | +0.5 | 0.5 × ω de X) — [nom \"L\"]
  ressort entre X [(x1, y1)] et Y [(x2, y2)] raideur 2000 [longueur 10 cm] [amortissement 5]   (N/m², N·s/m² : par mètre de profondeur ;
        longueur de repos : celle de la pose) · corde entre … raideur 1e5 [longueur L]   (ne tire qu'au-delà de L)
        · amortisseur entre … amortissement 20 · ressort de torsion entre X et Y raideur 2 [angle 30] [amortissement 0.1]   (N/rad) — [nom \"R\"]
  effacer <zone>     allumer <zone> [à 2200 K]    vitesse <zone> (vx, vy) m/s
  puits <zone> [0.2 m/s]   grille <zone> [trous 1 cm] [ouverte 0.6]
  émetteur <zone> \"eau\" (0, 1) m/s [à T]   (buse : ajoute son fluide au débit v·A, à la pression du lieu)
        · émetteur <zone> \"air\" [à T] [à 1.5 bar]   (réserve à sa pression, celle du lieu sans p : son fluide sort tant qu'elle
        l'emporte, rien n'y entre ; une boîte fermée monte jusqu'à p)
  vanne <zone> fermée | ouverte [0.4 | 40 %]   (vanne à guillotine : la part ouverte depuis la gauche ou le bas du plus grand côté)
  pompe <zone> (0.5, 0) m/s   (débit volumique fixé à travers la zone ; en aval fermé, compresseur ; (0, 0) la retire)
  ventilateur <zone> (2, 0) m/s pression 20 Pa   (saut de pression 20 Pa à débit nul, nul à 2 m/s : le débit s'ajuste au circuit)
  évent <zone> [p]   (maille ouverte sur le dehors au milieu du domaine, comme un bord ouvert ; sans p, à la pression du dehors
        à sa hauteur) · évent <zone> retiré
  clapet <zone> vers la droite|la gauche|le haut|le bas|(dx, dy) [seuil 500 Pa]   (anti-retour : ne laisse passer que dans ce sens ;
        s'ouvre quand l'amont dépasse l'aval du seuil, se referme quand l'écoulement s'inverse ; côtés fermés) · clapet <zone> retiré
  chauffage <zone> 2e5 W/m³   (puissance des mailles solides de la zone, leur température gardée : l'actionneur d'un régulateur)
  chauffer <zone> à 5000 W/m3   (chauffe-fluide : puissance apportée au fluide de la zone ; 0 W/m3 le retire)
  membrane <zone> [trous 1 mm] [ouverte 0.4]   (grille que le gaz seul traverse : évent respirant, le liquide reste)
  éponge <zone> [temps 0.1 s] [vers (vx, vy) m/s] [uniforme]   (bord absorbant : la vitesse ramenée au repos, en rampe jusqu'à 1/τ au fond)
  téléporteur <zone> vers (x, y) [0.5 m/s] [rayon 2 cm]   (aspire dans la zone, rejette le même débit autour de (x, y))
  bord gauche|droite|bas|haut  mur | ouvert [p] | entrée (vx, vy) [à T] [\"fluide\"] | sortie (vx, vy)   (vitesse vers l'extérieur)
        | mur adhérent | mur mobile (vx, 0) m/s   (le fluide y colle ; une paroi mobile l'entraîne le long du bord)
  champ T|vx|vy|fraction \"eau\"|solide \"acier\"  fichier \"f.csv|f.png\" [origine haut|bas] [valeurs a b]
        | formule \"300 + 50*exp(-((x-0.2)^2+(y-0.1)^2)/0.02^2)\"     [dans <zone>] [à T]
  gravité (0, -9.81) · pas max 1 ms

ACTIONS À DURÉE
  chauffer <zone> à 600 K [pendant 2 s]          accélérer <zone> de (5, 0) m/s² [pendant 0.5 s]

TEMPS, MESURES, SORTIES
  simuler 1 s · simuler jusqu'à 3 s · pause · marque \"texte\" · sauver état \"nom\" · sauver image \"nom\" [température | vitesse | …]
  images toutes les 50 ms [phases | température | vitesse | …]   (série d'images PNG dans images-<affichage>/)
  vidéo \"nom\" 10 ms [température | vitesse | …] [zones] [cellules spéciales]   (GIF animé nom.gif, une image tous les 10 ms simulés)
  simuler jusqu'à ce que max T dans partout < 400 K [ou corps 1 y < 5 cm] [au plus 10 s]   (relevé comme une mesure ; < <= > >= ; et | ou)
  attendre 0.5 s · attendre jusqu'à 2 s · attendre que T en (0.1, 0.1) > 350 K [au plus 5 s]   (comme « simuler »)
  tant que <condition> [au plus 10 s]   puis ses lignes, puis   fin   (boucle : condition relevée à chaque tour ; relevé « temps »)
  répéter 3 fois  …  fin    ·    si <condition>  …  sinon si <condition>  …  sinon  …  fin   (blocs, imbriquables)
  quand <condition>  …  fin   (règle en bloc : ses lignes, attentes comprises, se déroulent en parallèle du protocole)
  conditions : (A et B) ou C ; seuil : nombre et unité, variable, ou \"formule\" en t et variables
  soit n = 0 · soit p0 = p en (0.1, 0.1) · soit n = {n + 1}   (variable : relevé, nombre, formule ; marque \"{n} rebonds\")
  {formule} à la place d'un nombre : chauffer … à {300 + 20*k} K · attendre {d} s · répéter {n} fois   (relue quand l'action est faite)
  toutes les 0.5 s [à partir de 1 s] [jusqu'à 3 s] : chauffer rect (0, 0) (0.1, 0.02) à 600 K pendant 0.1 s   (action répétée, à l'heure pile)
  à 1.2 s : <action>   (action datée, une fois ; un geste fait pendant une expérience s'inscrit ainsi)
  quand p en (0.15, 0.1) > 104 kPa [et | ou …] : <action>   (règle : faite chaque fois que la condition devient vraie ; aussi « pause »)
  réguler p en (0.15, 0.1) à 110 kPa par u gain 2e-4 [intégrale 0.2 s] [entre -1 et 1] [départ 0] [toutes les 10 ms] [jusqu'à 5 s]
        [: pompe rect (0.05, 0.1) (0.06, 0.12) ({u}, 0) m/s]   (régulateur PI : u = départ + gain (écart + ∫ écart dt / intégrale),
        écart = consigne − relevé, borné ; puis l'action, qui lit u ; consigne : nombre, variable ou formule ; « mesurer : u »)
  mesurer toutes les 10 ms : stats, T en (x, y), moyenne|max|min|somme <grandeur> dans <zone>, masse \"eau\" [dans <zone>] [comme \"nom\"]
     grandeurs : T, p, vx, vy, vitesse, rho, fraction \"fluide\", chaleur ; temps (temps simulé, pour les conditions)
     corps 1 x|y|angle|vx|vy|rotation|fx|fy|couple|température   (position, vitesse, force du fluide, température du 1er corps posé)
     corps 1 fx|fy|couple contact|loi|liaisons|total   (force des contacts, de la loi en formule, des liaisons et ressorts, ou bilan avec le
        poids : M a d'un corps libre)
     liaison \"L\" fx|fy|force|couple   (force de la liaison sur son second corps) · ressort \"R\" longueur|angle|tension|couple|énergie
     vilebrequin 1 angle|tours|rotation|couple|puissance   (angle depuis le point mort haut, de 0 à 360°) · mécanisme \"train\" …
     corps \"bille\" y · vilebrequin \"gauche\" angle   (par leur nom)
  mesurer : <mesures>   (colonnes à la période d'une autre ligne : celles d'un composant) · mesurer toutes les 10 ms   (la période seule)
     force x|y sur <zone>   (force du fluide sur les mailles solides de la zone, N/m)
     débit [massique] [\"eau\"] à travers ligne (x, y1) (x, y2)   (ligne verticale ou horizontale ; m²/s ou kg/(m·s), vers +x ou +y)
     front \"eau\" [vers la droite|la gauche|le haut|le bas] [dans <zone>]   (point le plus avancé de sa ligne α = ½, m)
  balayage T0 = 300 K, 350 K, 400 K               ($T0 dans le texte : une expérience par valeur)

COMPOSANTS (fichiers .exp réutilisables, cherchés depuis le dossier du fichier qui les inclut ; « Vérifier » les relit)
  inclure \"composants/moteur_2t.exp\" [avec NOM = \"gauche\", X = 0.075, AVANCE = 330]   (le composant, développé à sa place)
  paramètre X = 0.075 · paramètre NOM   (valeur par défaut ; sans valeur : à donner par « avec »)
  $X   (la valeur telle qu'écrite : 5 cm, \"acier\", rect (…) (…)) · $(X + ALESAGE/2)   (formule, paramètres en SI)
  dans un composant posé deux fois : zone \"$NOM.sortie\" = … · nom $NOM · soit n_$NOM = 0 · comme \"$NOM rotation\"

Résultats : résultats/<nom du protocole>/ à côté du protocole (mesures.csv, journal.txt, états .mps, copie du protocole).
Ligne de commande : fluid-sim experience protocole.exp [--gpu] [--sortie dossier]";

/// Fenêtre d'expérience (écran à part, lancé depuis l'écran de démarrage).
pub struct ExperimentWindow {
    /// réglages de l'écran de démarrage (scénario, grille, gravité du protocole « Nouveau »)
    settings: SimulationSettings,
    text: String,
    path: Option<PathBuf>,
    saved_text: String,
    errors: Vec<String>,
    /// aperçu des conditions initiales et texte dont il vient
    preview: Option<MultiphaseSim>,
    preview_src: String,
    edited_at: Instant,
    /// première variante du protocole lu (zones affichées, résumé)
    parsed: Option<Protocol>,
    runner: Option<Runner>,
    /// variantes d'un balayage qui restent à exécuter
    queue: Vec<Protocol>,
    n_variants: usize,
    use_gpu: bool,
    /// racine des résultats (None : « résultats » à côté du protocole)
    pub out_root: Option<PathBuf>,
    last_out: Option<PathBuf>,

    texture: Option<TextureHandle>,
    rgba: Vec<u8>,
    display: MpDisplay,
    t_scale: f64,
    p_scale: f64,
    show_zones: bool,
    show_effects: bool,
    canvas: Rect,
    hovered: Option<(usize, usize)>,
    stats: MpStats,
    stats_age: usize,

    tab: Tab,
    tool: CiTool,
    shape: Shape,
    radius: usize,
    fluid: String,
    solid: String,
    temp: f64,
    thermal: SolidThermal,
    thermal_temp: f64,
    thermal_power: f64,
    /// outil Solide : surface adhérente (`solide … adhérent`)
    solid_adhering: bool,
    sink_rate: f64,
    emit_v: [f64; 2],
    grille_hole_mm: f64,
    grille_open: f64,
    /// vanne : part ouverte (0 fermée, 1 ouverte) ; pompe : vitesse imposée (m/s) ; accélérateur (m/s²)
    valve_open: f64,
    pump_v: [f64; 2],
    /// clapet anti-retour : sens permis (0 droite, 1 gauche, 2 haut, 3 bas), seuil d'ouverture (Pa)
    cv_dir: usize,
    cv_crack: f64,
    acc_a: [f64; 2],
    /// éponge : temps d'amortissement au fond de la zone (s)
    sponge_tau: f64,
    /// téléporteur : destination (m, choisie d'un clic sur l'image quand `tp_picking`), aspiration (m/s), rayon de la destination
    /// (mailles)
    tp_dest: Option<[f64; 2]>,
    tp_picking: bool,
    tp_speed: f64,
    tp_radius: usize,
    /// outil « Corps » : fixe, à mouvement imposé ou libre (poussé par l'écoulement, avec ses contacts) ; vitesse (m/s) et rotation
    /// (°/s) imposées ou de départ ; oscillation imposée (amplitudes, période) ; pivot sur le bord ; axes bloqués d'un corps libre (x,
    /// y, rotation) ; masse volumique propre (kg/m³, 0 : celle du matériau) ; rebond et frottement (corps libre) ; température de
    /// départ propre (sinon celle du fluide ambiant)
    body_mode: BodyMode,
    body_v: [f64; 2],
    body_omega: f64,
    body_osc: bool,
    body_osc_v: [f64; 2],
    body_osc_omega: f64,
    body_period: f64,
    body_pivot: PivotAt,
    body_locked: [bool; 3],
    body_rho: f64,
    /// outil « percer » : la forme tracée est retirée du dernier corps du protocole (`corps … moins …`) au lieu d'en poser un
    body_pierce: bool,
    body_rebound: f64,
    body_friction: f64,
    /// groupe de contact du corps (1 : celui de tous les corps, sauf mention)
    body_group: u32,
    body_own_temp: bool,
    stroke: Vec<[f64; 2]>,
    drag_start: Option<(usize, usize)>,
    drag_now: Option<(usize, usize)>,
    /// dernière ligne ajoutée par un geste (numéro, texte) : « Annuler »
    last_insert: Option<(usize, String)>,

    field_kind: FieldKind,
    field_name: String,
    field_file: Option<PathBuf>,
    field_formula: String,
    field_use_formula: bool,
    field_top: bool,
    field_range: bool,
    field_a: f64,
    field_b: f64,
    field_in_rect: bool,
    last_rect: Option<Zone>,

    plot_col: usize,
    status: String,
    show_help: bool,
}

/// taille de maille des réglages (f32) arrondie au micromètre
fn settings_dx(s: &SimulationSettings) -> f64 {
    ((s.dx as f64) * 1e6).round() / 1e6
}

impl ExperimentWindow {
    pub fn new(settings: &SimulationSettings) -> Self {
        let text = Self::template(settings);
        let mut w = ExperimentWindow {
            settings: settings.clone(),
            saved_text: String::new(),
            text,
            path: None,
            errors: vec![],
            preview: None,
            preview_src: String::new(),
            edited_at: Instant::now(),
            parsed: None,
            runner: None,
            queue: vec![],
            n_variants: 0,
            use_gpu: false,
            out_root: None,
            last_out: None,
            texture: None,
            rgba: vec![],
            display: MpDisplay::Phases,
            t_scale: 100.0,
            p_scale: 0.0,
            show_zones: true,
            show_effects: true,
            canvas: Rect::NOTHING,
            hovered: None,
            stats: MpStats::default(),
            stats_age: 0,
            tab: Tab::Protocol,
            tool: CiTool::Fill,
            shape: Shape::Brush,
            radius: 3,
            fluid: "eau".into(),
            solid: "acier".into(),
            temp: 293.15,
            thermal: SolidThermal::Passive,
            thermal_temp: 400.0,
            thermal_power: 1e6,
            solid_adhering: false,
            sink_rate: 0.2,
            emit_v: [0.0, 1.0],
            grille_hole_mm: 10.0,
            grille_open: 0.6,
            valve_open: 0.0,
            pump_v: [0.5, 0.0],
            cv_dir: 0,
            cv_crack: 0.0,
            acc_a: [0.0, 20.0],
            sponge_tau: 0.1,
            tp_dest: None,
            tp_picking: false,
            tp_speed: 0.5,
            tp_radius: 2,
            body_mode: BodyMode::Fixed,
            body_v: [0.0, 0.0],
            body_omega: 0.0,
            body_osc: false,
            body_osc_v: [0.0, 0.0],
            body_osc_omega: 0.0,
            body_period: 1.0,
            body_pivot: PivotAt::None,
            body_locked: [false; 3],
            body_rho: 0.0,
            body_pierce: false,
            body_rebound: crate::simulation::multi::mp_bodies::DEFAULT_RESTITUTION,
            body_friction: crate::simulation::multi::mp_bodies::DEFAULT_FRICTION,
            body_group: 1,
            body_own_temp: false,
            stroke: vec![],
            drag_start: None,
            drag_now: None,
            last_insert: None,
            field_kind: FieldKind::T,
            field_name: "eau".into(),
            field_file: None,
            field_formula: "293.15 + 50*exp(-((x - lx/2)^2 + (y - ly/2)^2)/0.03^2)".into(),
            field_use_formula: true,
            field_top: true,
            field_range: false,
            field_a: 0.0,
            field_b: 1.0,
            field_in_rect: false,
            last_rect: None,
            plot_col: 2,
            status: "Écrivez ou chargez un protocole ; l'onglet « Conditions initiales » le complète au pinceau.".into(),
            show_help: false,
        };
        w.rebuild_preview();
        w
    }

    /// protocole de départ : le scénario et la grille de l'écran de démarrage
    fn template(s: &SimulationSettings) -> String {
        let p = s.precision.max(1);
        let (nx, ny) = ((s.width / p).max(16), (s.height / p).max(16));
        let g = if s.gravity > 0.0 { s.gravity as f64 } else { 9.81 };
        let sc = MpScenario::from_index(s.mp_scenario);
        format!(
            "# Expérience — format : voir l'aide (bouton « Aide du format ») ou docs/EXPERIENCES.md\n\
             départ scénario \"{}\" grille {nx} x {ny} maille {} gravité {}\n\
             mesurer toutes les 10 ms : stats\n\
             # conditions initiales : onglet « Conditions initiales » (pinceaux, champs de valeurs), ou lignes remplir / champ…\n\
             simuler 1 s\n",
            sc.name(),
            fmt_num(settings_dx(s)),
            fmt_num(g)
        )
    }

    fn base_dir(&self) -> PathBuf {
        self.path.as_ref().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_else(|| std::env::current_dir().unwrap_or_default())
    }

    fn stem(&self) -> String {
        self.path.as_ref().and_then(|p| p.file_stem()).map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "sans_titre".into())
    }

    /// Relit le protocole et reconstruit l'aperçu des conditions initiales (départ + actions avant le premier « simuler »).
    fn rebuild_preview(&mut self) {
        self.preview_src = self.text.clone();
        self.errors.clear();
        let protos = match parse_all_in(&self.text, &self.base_dir()) {
            Ok(p) => p,
            Err(errs) => {
                self.errors = errs.iter().map(|e| e.to_string()).collect();
                self.parsed = None;
                return;
            }
        };
        let p = protos.into_iter().next().expect("au moins une variante");
        match initial_state(&p, &self.base_dir()) {
            Ok((sim, _, _)) => {
                let errs = crate::simulation::multi::mp_experiment::check_names(&p, &sim);
                self.errors = errs.iter().map(|(l, e)| format!("{} : {e}", p.includes.place(*l))).collect();
                self.stats = compute_stats(&sim);
                self.preview = Some(sim);
            }
            Err(e) => self.errors.push(e),
        }
        self.parsed = Some(p);
    }

    fn running(&self) -> bool {
        self.runner.as_ref().is_some_and(|r| matches!(r.state, RunState::Running | RunState::Paused(_)))
    }

    /// simulation affichée : celle de l'expérience en cours (ou finie), sinon l'aperçu
    fn shown(&self) -> Option<&MultiphaseSim> {
        match &self.runner {
            Some(r) => Some(&r.sim),
            None => self.preview.as_ref(),
        }
    }

    pub fn ui(&mut self, ctx: &egui::Context) -> WindowAction {
        let mut action = WindowAction::None;
        // aperçu reconstruit un instant après la dernière frappe (pas pendant une expérience)
        if self.text != self.preview_src && self.runner.is_none() && self.edited_at.elapsed() >= REBUILD_DELAY {
            self.rebuild_preview();
        }
        self.shortcuts(ctx, &mut action);
        self.tick_run();
        self.top_bar(ctx, &mut action);
        egui::TopBottomPanel::bottom("exp_status").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(&self.status);
            });
        });
        self.left_panel(ctx);
        self.right_panel(ctx);
        self.central(ctx);
        egui::Window::new("Format des protocoles").open(&mut self.show_help).default_width(760.0).show(ctx, |ui| {
            egui::ScrollArea::vertical().max_height(560.0).show(ui, |ui| {
                ui.add(egui::Label::new(egui::RichText::new(SYNTAX_HELP).monospace()).wrap());
            });
        });
        ctx.request_repaint();
        action
    }

    fn shortcuts(&mut self, ctx: &egui::Context, action: &mut WindowAction) {
        if ctx.wants_keyboard_input() {
            return;
        }
        let pressed = |k: egui::Key| ctx.input(|i| i.key_pressed(k));
        if pressed(egui::Key::Space) {
            self.toggle_pause();
        }
        if pressed(egui::Key::Escape) {
            *action = WindowAction::BackToSettings;
        }
    }

    // ------------------------------------------------------------------------------------------------ exécution

    fn start_run(&mut self) {
        if self.running() {
            return;
        }
        let protos = match parse_all_in(&self.text, &self.base_dir()) {
            Ok(p) => p,
            Err(errs) => {
                self.errors = errs.iter().map(|e| e.to_string()).collect();
                self.status = format!("Protocole à corriger : {}", self.errors[0]);
                return;
            }
        };
        self.n_variants = protos.len();
        self.queue = protos;
        self.queue.reverse();
        self.next_variant();
    }

    fn next_variant(&mut self) {
        let Some(p) = self.queue.pop() else { return };
        let base = self.base_dir();
        let root = self.out_root.clone().unwrap_or_else(|| base.join("résultats"));
        let dir = results_dir(&root, &self.stem(), &p.variant);
        let k = self.n_variants - self.queue.len();
        let label = p.variant.as_ref().map(|(n, v)| format!(" — variante {k}/{} : {n} = {v}", self.n_variants)).unwrap_or_default();
        match Runner::new(p, &base, Some(dir.clone()), Some(self.use_gpu)) {
            Ok(r) => {
                self.status = format!("Expérience lancée{label} ; résultats : {}", dir.display());
                self.last_out = Some(dir);
                self.plot_col = self.plot_col.min(r.columns.len().saturating_sub(1)).max(2.min(r.columns.len().saturating_sub(1)));
                self.runner = Some(r);
            }
            Err(e) => {
                self.queue.clear();
                self.errors = e.lines().map(String::from).collect();
                self.status = format!("Impossible de lancer : {}", self.errors.first().cloned().unwrap_or_default());
            }
        }
    }

    fn tick_run(&mut self) {
        let Some(r) = &mut self.runner else { return };
        if r.state == RunState::Running {
            r.advance(FRAME_BUDGET);
            match r.state.clone() {
                RunState::Finished => {
                    if self.queue.is_empty() {
                        self.status = format!(
                            "Terminé : t = {:.6} s, {} pas — résultats : {}",
                            r.sim.time,
                            r.sim.steps_done(),
                            self.last_out.as_ref().map(|d| d.display().to_string()).unwrap_or_default()
                        );
                    } else {
                        self.next_variant();
                    }
                }
                RunState::Failed(e) => self.status = format!("Échec : {e}"),
                RunState::Paused(why) => self.status = format!("En pause : {why} (Espace ou « Reprendre »)"),
                RunState::Running => {}
            }
        }
    }

    fn toggle_pause(&mut self) {
        if let Some(r) = &mut self.runner {
            match r.state {
                RunState::Running => {
                    r.pause("pause demandée");
                    self.status = "En pause".into();
                }
                RunState::Paused(_) => {
                    r.resume();
                    self.status = "Reprise".into();
                }
                _ => {}
            }
        }
    }

    fn stop_run(&mut self) {
        if let Some(r) = &mut self.runner {
            r.stop();
        }
        self.queue.clear();
        self.status = "Expérience arrêtée ; mesures déjà relevées et journal écrits".into();
    }

    /// quitte l'affichage de l'expérience : retour à l'aperçu des conditions initiales
    fn back_to_initial(&mut self) {
        if self.running() {
            self.stop_run();
        }
        self.runner = None;
        self.rebuild_preview();
    }

    // ------------------------------------------------------------------------------------------------ fichiers

    fn open(&mut self) {
        if let Some(p) = rfd::FileDialog::new().add_filter("Protocole d'expérience", &["exp", "txt"]).pick_file() {
            match std::fs::read_to_string(&p) {
                Ok(t) => {
                    self.text = t.clone();
                    self.saved_text = t;
                    self.path = Some(p.clone());
                    self.runner = None;
                    self.last_insert = None;
                    self.rebuild_preview();
                    self.status = format!("Protocole ouvert : {}", p.display());
                }
                Err(e) => self.status = format!("Erreur de lecture : {e}"),
            }
        }
    }

    fn save(&mut self, ask: bool) {
        let path = match (&self.path, ask) {
            (Some(p), false) => Some(p.clone()),
            _ => rfd::FileDialog::new().add_filter("Protocole d'expérience", &["exp"]).set_file_name(format!("{}.exp", self.stem())).save_file(),
        };
        if let Some(p) = path {
            match std::fs::write(&p, &self.text) {
                Ok(()) => {
                    self.saved_text = self.text.clone();
                    self.path = Some(p.clone());
                    self.status = format!("Protocole enregistré : {}", p.display());
                    // les fichiers nommés par le protocole se lisent maintenant par rapport à son dossier
                    self.rebuild_preview();
                }
                Err(e) => self.status = format!("Erreur d'enregistrement : {e}"),
            }
        }
    }

    fn top_bar(&mut self, ctx: &egui::Context, action: &mut WindowAction) {
        egui::TopBottomPanel::top("exp_top").show(ctx, |ui| {
            ui.add_space(2.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                let name = self.path.as_ref().and_then(|p| p.file_name()).map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "sans titre".into());
                let dirty = if self.text != self.saved_text { " •" } else { "" };
                ui.strong(format!("Expérience : {name}{dirty}"));
                ui.separator();
                ui.menu_button("Fichier", |ui| {
                    if ui.button("Nouveau protocole").clicked() {
                        ui.close_menu();
                        self.text = Self::template(&self.settings);
                        self.path = None;
                        self.saved_text.clear();
                        self.runner = None;
                        self.rebuild_preview();
                    }
                    if ui.button("Ouvrir…").clicked() {
                        ui.close_menu();
                        self.open();
                    }
                    if ui.button("Enregistrer").clicked() {
                        ui.close_menu();
                        self.save(false);
                    }
                    if ui.button("Enregistrer sous…").clicked() {
                        ui.close_menu();
                        self.save(true);
                    }
                    ui.separator();
                    if ui.add_enabled(self.last_out.is_some(), egui::Button::new("Ouvrir le dossier des résultats")).clicked() {
                        ui.close_menu();
                        if let Some(d) = &self.last_out {
                            open_folder(d);
                        }
                    }
                });
                ui.separator();
                let running = self.running();
                if ui.add_enabled(!running, egui::Button::new("▶ Lancer")).on_hover_text("Exécute le protocole depuis son départ (toutes les variantes d'un balayage)").clicked() {
                    self.start_run();
                }
                let paused = matches!(self.runner.as_ref().map(|r| &r.state), Some(RunState::Paused(_)));
                if ui.add_enabled(running, egui::Button::new(if paused { "Reprendre" } else { "Pause" })).on_hover_text("Espace").clicked() {
                    self.toggle_pause();
                }
                if ui.add_enabled(running, egui::Button::new("⏹ Arrêter")).clicked() {
                    self.stop_run();
                }
                if ui.add_enabled(self.runner.is_some(), egui::Button::new("Conditions initiales")).on_hover_text("Revenir à l'aperçu des conditions initiales").clicked() {
                    self.back_to_initial();
                }
                ui.add_enabled(!running, egui::Checkbox::new(&mut self.use_gpu, "GPU"))
                    .on_hover_text("Calcul GPU (f32) : plus rapide, sans garantie de résultats identiques au bit près (le CPU f64 la donne)");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Retour aux réglages").on_hover_text("Échap").clicked() {
                        *action = WindowAction::BackToSettings;
                    }
                    ui.toggle_value(&mut self.show_help, "Aide du format");
                });
            });
            ui.add_space(2.0);
        });
    }

    // ------------------------------------------------------------------------------------------------ panneau de gauche

    fn left_panel(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("exp_left").default_width(470.0).min_width(330.0).show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.tab, Tab::Protocol, egui::RichText::new("Protocole").strong());
                ui.selectable_value(&mut self.tab, Tab::Initial, egui::RichText::new("Conditions initiales").strong());
            });
            ui.separator();
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| match self.tab {
                Tab::Protocol => self.protocol_tab(ui),
                Tab::Initial => self.initial_tab(ui),
            });
        });
    }

    fn protocol_tab(&mut self, ui: &mut egui::Ui) {
        let running = self.running();
        let edit = egui::TextEdit::multiline(&mut self.text).code_editor().desired_rows(22).desired_width(f32::INFINITY).interactive(!running);
        if ui.add(edit).changed() {
            self.edited_at = Instant::now();
            self.last_insert = None;
        }
        ui.horizontal(|ui| {
            if ui.button("Vérifier").on_hover_text("Relit le protocole et reconstruit les conditions initiales").clicked() {
                self.rebuild_preview();
                self.status = if self.errors.is_empty() { "Protocole correct".into() } else { format!("{} erreur(s)", self.errors.len()) };
            }
            ui.menu_button("Insérer…", |ui| {
                for (label, line) in [
                    ("mesurer", "mesurer toutes les 10 ms : stats, T en (0.1, 0.1)"),
                    ("simuler", "simuler 1 s"),
                    ("chauffer", "chauffer disque (0.1, 0.1) rayon 1 cm à 400 K pendant 1 s"),
                    ("accélérer", "accélérer rect (0, 0) (0.1, 0.05) de (5, 0) m/s² pendant 0.5 s"),
                    ("vitesse", "vitesse rect (0, 0) (0.1, 0.05) (1, 0) m/s"),
                    ("bord", "bord haut ouvert"),
                    ("éponge", "éponge rect (0.8, 0) (1, 0.3) temps 0.1 s"),
                    ("clapet", "clapet rect (0.1, 0) (0.11, 0.1) vers la droite seuil 500 Pa"),
                    ("ventilateur", "ventilateur rect (0.1, 0) (0.12, 0.1) (2, 0) m/s pression 20 Pa"),
                    ("évent", "évent rect (0.2, 0.3) (0.22, 0.32)"),
                    ("chauffe-fluide", "chauffer rect (0, 0) (0.1, 0.01) à 5000 W/m3"),
                    ("membrane", "membrane rect (0.1, 0.2) (0.2, 0.21)"),
                    ("réguler", "réguler p en (0.15, 0.1) à 110 kPa par u gain 2e-4 intégrale 0.2 s entre -1 et 1 : pompe rect (0.05, 0.1) (0.06, 0.12) ({u}, 0) m/s"),
                    ("sauver état", "sauver état \"etat\""),
                    ("sauver image", "sauver image \"image\" température"),
                    ("images", "images toutes les 50 ms phases"),
                    ("vidéo", "vidéo \"film\" 10 ms température zones"),
                    ("marque", "marque \"repère\""),
                    ("pause", "pause"),
                    ("balayage", "balayage T0 = 300 K, 350 K, 400 K"),
                    ("zone nommée", "zone \"cuve\" = rect (0.1, 0) (0.3, 0.2)"),
                    ("inclure", "inclure \"composants/reservoir.exp\" avec NOM = \"cuve\""),
                ] {
                    if ui.button(label).clicked() {
                        ui.close_menu();
                        if !self.text.ends_with('\n') && !self.text.is_empty() {
                            self.text.push('\n');
                        }
                        self.text.push_str(line);
                        self.text.push('\n');
                        self.edited_at = Instant::now();
                    }
                }
            });
            if ui.button("Aide du format").clicked() {
                self.show_help = true;
            }
        });
        if !self.errors.is_empty() {
            ui.add_space(4.0);
            for e in &self.errors {
                ui.colored_label(Color32::from_rgb(235, 90, 80), format!("✖ {e}"));
            }
        } else if let Some(p) = &self.parsed {
            let acts = p.steps.iter().filter(|(s, _)| matches!(s, Step::Do(_))).count();
            let ci = p.initial_actions().0.len();
            ui.weak(format!(
                "{} conditions initiales, {} actions ensuite, {} mesure(s){}, fin prévue à t = {} s",
                ci,
                acts.saturating_sub(ci),
                p.measures.len(),
                p.period.map_or(String::new(), |t| format!(" toutes les {} s", fmt_num(t))),
                fmt_num(p.planned_end(0.0))
            ));
        }
        ui.add_space(6.0);
        let out = self.out_root.clone().unwrap_or_else(|| self.base_dir().join("résultats")).join(self.stem());
        ui.weak(format!("Résultats : {}", out.display()));
        ui.add_space(6.0);
        self.display_ui(ui);
    }

    fn display_ui(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new(egui::RichText::new("Affichage").strong()).default_open(true).show(ui, |ui| {
            egui::ComboBox::from_label("Champ").selected_text(self.display.name()).show_ui(ui, |ui| {
                for m in MpDisplay::ALL {
                    ui.selectable_value(&mut self.display, m, m.name());
                }
            });
            if self.display == MpDisplay::Temperature {
                ui.add(egui::Slider::new(&mut self.t_scale, 1.0..=1000.0).logarithmic(true).text("Échelle ΔT (K)"));
            }
            ui.checkbox(&mut self.show_zones, "Zones du protocole sur l'image").on_hover_text("Actions (blanc), actions à durée (orange), sondes de mesure (cyan)");
            ui.checkbox(&mut self.show_effects, "Couleurs des cellules spéciales");
        });
    }

    fn names(&self) -> (Vec<String>, Vec<String>) {
        match self.shown() {
            Some(s) => {
                let mut f: Vec<String> = s.reg.phases.iter().map(|p| p.name.clone()).collect();
                f.extend(s.mixtures.iter().map(|m| m.0.clone()));
                (f, s.reg.solids.iter().map(|s| s.name.clone()).collect())
            }
            None => (vec![], vec![]),
        }
    }

    fn initial_tab(&mut self, ui: &mut egui::Ui) {
        if self.runner.is_some() {
            ui.weak("Une expérience est affichée : « Conditions initiales » (en haut) revient à l'aperçu pour le modifier.");
            ui.add_space(6.0);
        }
        let (fluids, solids) = self.names();
        ui.label("Chaque geste sur l'image ajoute une ligne au protocole, avant le premier « simuler ».");
        ui.add_space(4.0);
        egui::ComboBox::from_label("Outil").width(260.0).selected_text(self.tool.name()).show_ui(ui, |ui| {
            for t in CiTool::ALL {
                ui.selectable_value(&mut self.tool, t, t.name());
            }
        });
        ui.horizontal(|ui| {
            ui.label("Forme");
            ui.selectable_value(&mut self.shape, Shape::Brush, "Pinceau");
            ui.selectable_value(&mut self.shape, Shape::Rect, "Rectangle (glisser)");
        });
        let dx = self.shown().map_or(0.01, |s| s.dx);
        if self.shape == Shape::Brush {
            let r_m = fmt_num(self.radius as f64 * dx);
            ui.add(egui::Slider::new(&mut self.radius, 0..=40).text(format!("Rayon (mailles) = {r_m} m")));
        }
        let pick = |ui: &mut egui::Ui, label: &str, cur: &mut String, list: &[String]| {
            egui::ComboBox::from_label(label).width(220.0).selected_text(cur.clone()).show_ui(ui, |ui| {
                for n in list {
                    ui.selectable_value(cur, n.clone(), n);
                }
            });
        };
        match self.tool {
            CiTool::Fill | CiTool::Emitter => pick(ui, "Fluide", &mut self.fluid, &fluids),
            CiTool::Solid | CiTool::Body => pick(ui, "Matériau", &mut self.solid, &solids),
            _ => {}
        }
        if self.tool == CiTool::Body {
            ui.checkbox(&mut self.body_pierce, "Percer : le disque ou le rectangle tracé est retiré du dernier corps posé (corps composé)");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.body_mode, BodyMode::Fixed, "Fixe");
                ui.selectable_value(&mut self.body_mode, BodyMode::Imposed, "Mouvement imposé");
                ui.selectable_value(&mut self.body_mode, BodyMode::Free, "Libre (poussé par l'écoulement)");
            });
            if self.body_mode != BodyMode::Fixed {
                egui::ComboBox::from_label("Pivot (charnière)").selected_text(self.body_pivot.name()).show_ui(ui, |ui| {
                    for p in PivotAt::ALL {
                        ui.selectable_value(&mut self.body_pivot, p, p.name());
                    }
                });
                let start = if self.body_mode == BodyMode::Free { " de départ" } else { "" };
                let pivot = self.body_pivot != PivotAt::None;
                if !pivot {
                    ui.add(egui::Slider::new(&mut self.body_v[0], -2.0..=2.0).text(format!("vx{start} (m/s)")));
                    ui.add(egui::Slider::new(&mut self.body_v[1], -2.0..=2.0).text(format!("vy{start} (m/s)")));
                }
                ui.add(egui::Slider::new(&mut self.body_omega, -720.0..=720.0).text(format!("Rotation{start} (°/s, + : sens trigonométrique)")));
                if self.body_mode == BodyMode::Imposed {
                    ui.checkbox(&mut self.body_osc, "Oscillation (sinusoïdale, s'ajoute ; retour au départ à chaque période)");
                    if self.body_osc {
                        if !pivot {
                            ui.add(egui::Slider::new(&mut self.body_osc_v[0], -2.0..=2.0).text("Amplitude vx (m/s)"));
                            ui.add(egui::Slider::new(&mut self.body_osc_v[1], -2.0..=2.0).text("Amplitude vy (m/s)"));
                        }
                        ui.add(egui::Slider::new(&mut self.body_osc_omega, -720.0..=720.0).text("Amplitude de rotation (°/s)"));
                        ui.add(egui::Slider::new(&mut self.body_period, 0.02..=10.0).logarithmic(true).text("Période (s)"));
                    }
                }
            }
            if self.body_mode == BodyMode::Free {
                ui.add(egui::Slider::new(&mut self.body_rho, 0.0..=20000.0).text("Masse volumique propre (kg/m³, 0 : celle du matériau)"));
                ui.add(egui::Slider::new(&mut self.body_rebound, 0.0..=1.0).text("Rebond (restitution)"));
                ui.add(egui::Slider::new(&mut self.body_friction, 0.0..=1.5).text("Frottement (Coulomb)"));
                ui.horizontal(|ui| {
                    ui.label("Bloqué :");
                    ui.checkbox(&mut self.body_locked[0], "x");
                    ui.checkbox(&mut self.body_locked[1], "y");
                    ui.checkbox(&mut self.body_locked[2], "rotation");
                });
            }
            ui.horizontal(|ui| {
                let max = crate::simulation::multi::mp_bodies::MAX_CONTACT_GROUP;
                ui.add(egui::DragValue::new(&mut self.body_group).range(1..=max).prefix("Groupe de contact : "));
                ui.weak("deux corps de groupes différents se traversent ; bords et solides arrêtent tous les corps");
            });
            ui.checkbox(&mut self.body_own_temp, "Température propre (sinon celle du fluide ambiant)");
            if self.body_own_temp {
                ui.add(egui::Slider::new(&mut self.temp, 100.0..=3000.0).text("T (K)"));
            }
            ui.weak("Corps net aux bords lissés (fraction exacte de chaque maille) ; pivot au milieu d'un côté de la boîte du corps ; sur un pivot, seule la rotation compte. Polygones et angles : commande « corps » du protocole (docs/EXPERIENCES.md).");
        }
        if matches!(self.tool, CiTool::Fill | CiTool::Temperature | CiTool::Emitter | CiTool::Solid) {
            ui.add(egui::Slider::new(&mut self.temp, 100.0..=3000.0).text("T (K)"));
        }
        match self.tool {
            CiTool::Solid => {
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.thermal, SolidThermal::Passive, "Passif");
                    ui.selectable_value(&mut self.thermal, SolidThermal::Isothermal, "Isotherme");
                    ui.selectable_value(&mut self.thermal, SolidThermal::Heater, "Chauffant");
                });
                match self.thermal {
                    SolidThermal::Isothermal => {
                        ui.add(egui::Slider::new(&mut self.thermal_temp, 100.0..=2000.0).text("T isotherme (K)"));
                    }
                    SolidThermal::Heater => {
                        ui.add(egui::Slider::new(&mut self.thermal_power, 1e2..=1e9).logarithmic(true).text("Puissance (W/m³)"));
                    }
                    SolidThermal::Passive => {}
                }
                ui.checkbox(&mut self.solid_adhering, "Surface adhérente (le fluide y colle)").on_hover_text(
                    "Non-glissement : la viscosité freine le fluide le long du solide (traînée d'un obstacle, couche limite) ; sinon il \
                     glisse librement. Dans le protocole : « mobile (vx, vy) » pour un tapis, « rotation ω » pour un tambour",
                );
            }
            CiTool::Ignite => {
                ui.add(egui::Slider::new(&mut self.temp, 1200.0..=3000.0).text("T du noyau (K)"));
            }
            CiTool::Sink => {
                ui.add(egui::Slider::new(&mut self.sink_rate, 0.0..=10.0).text("Aspiration (m/s)"));
            }
            CiTool::Emitter => {
                ui.add(egui::Slider::new(&mut self.emit_v[0], -10.0..=10.0).text("Vitesse x (m/s)"));
                ui.add(egui::Slider::new(&mut self.emit_v[1], -10.0..=10.0).text("Vitesse y (m/s)"));
            }
            CiTool::Grille => {
                ui.add(egui::Slider::new(&mut self.grille_hole_mm, 0.5..=50.0).logarithmic(true).text("Trous (mm)"));
                ui.add(egui::Slider::new(&mut self.grille_open, 0.1..=0.9).text("Fraction ouverte"));
            }
            CiTool::Valve => {
                ui.add(egui::Slider::new(&mut self.valve_open, 0.0..=1.0).text("Ouverture (0 fermée, 1 ouverte)"));
                ui.weak("Vanne à guillotine : la part ouverte part de la gauche ou du bas, le long du plus grand côté de la zone ; le reste est fermé à l'écoulement et garde son fluide. Le même geste pendant l'expérience l'ouvre ou la ferme à cet instant.");
            }
            CiTool::Pump => {
                ui.add(egui::Slider::new(&mut self.pump_v[0], -5.0..=5.0).text("Vitesse x (m/s)"));
                ui.add(egui::Slider::new(&mut self.pump_v[1], -5.0..=5.0).text("Vitesse y (m/s)"));
                ui.weak("Débit volumique imposé à travers la zone, fermée sur ses côtés ; en aval fermé, la pression monte (compresseur). (0, 0) retire la pompe.");
            }
            CiTool::CheckValve => {
                ui.horizontal(|ui| {
                    ui.label("Sens permis");
                    for (k, s) in ["→", "←", "↑", "↓"].iter().enumerate() {
                        ui.selectable_value(&mut self.cv_dir, k, *s);
                    }
                });
                ui.add(egui::Slider::new(&mut self.cv_crack, 0.0..=1e5).logarithmic(true).text("Seuil d'ouverture (Pa)"));
                ui.weak("Ne laisse passer l'écoulement que dans ce sens : s'ouvre quand l'amont dépasse l'aval du seuil, se referme quand l'écoulement s'inverse ; côtés fermés. « Effacer » le retire.");
            }
            CiTool::Sponge => {
                ui.add(egui::Slider::new(&mut self.sponge_tau, 0.001..=10.0).logarithmic(true).text("Temps d'amortissement au fond (s)"));
                ui.weak("Ramène l'écoulement au repos : les vagues et les ondes de pression qui y entrent s'y amortissent au lieu de se réfléchir sur le bord. Le taux monte en rampe depuis l'entrée de la zone jusqu'à 1/τ au fond ; un fluide au repos ne la sent pas. Pour des vagues : τ d'un cinquième de leur période environ, une zone d'au moins une longueur d'onde.");
            }
            CiTool::Accelerator => {
                ui.add(egui::Slider::new(&mut self.acc_a[0], -50.0..=50.0).text("Accélération x (m/s²)"));
                ui.add(egui::Slider::new(&mut self.acc_a[1], -50.0..=50.0).text("Accélération y (m/s²)"));
                ui.weak("Force de volume sur le fluide de la zone, dès le départ et jusqu'à la fin (« pendant <durée> » dans le protocole pour la limiter) ; elle agit au déroulement, l'aperçu n'en montre que la zone.");
            }
            CiTool::Teleporter => {
                let label = if self.tp_picking { "Cliquez la destination sur l'image…" } else { "Choisir la destination" };
                if ui.button(label).clicked() {
                    self.tp_picking = !self.tp_picking;
                }
                match self.tp_dest {
                    Some(d) => ui.label(format!("Destination : {}", fmt_point(d))),
                    None => ui.weak("Pas encore de destination"),
                };
                ui.add(egui::Slider::new(&mut self.tp_speed, 0.0..=10.0).text("Aspiration (m/s)"));
                let r_m = fmt_num(self.tp_radius as f64 * dx);
                ui.add(egui::Slider::new(&mut self.tp_radius, 0..=20).text(format!("Rayon de la destination (mailles) = {r_m} m")));
                ui.weak("Le fluide aspiré dans la zone peinte (composition, température) ressort avec le même débit autour de la destination.");
            }
            _ => {}
        }
        ui.horizontal(|ui| {
            if ui.add_enabled(self.last_insert.is_some(), egui::Button::new("Annuler le dernier geste")).clicked() {
                self.undo_last();
            }
        });

        ui.add_space(8.0);
        egui::CollapsingHeader::new(egui::RichText::new("Charger un champ de valeurs").strong()).default_open(true).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Grandeur");
                ui.selectable_value(&mut self.field_kind, FieldKind::T, "T");
                ui.selectable_value(&mut self.field_kind, FieldKind::Vx, "vx");
                ui.selectable_value(&mut self.field_kind, FieldKind::Vy, "vy");
                ui.selectable_value(&mut self.field_kind, FieldKind::Fraction, "fraction");
                ui.selectable_value(&mut self.field_kind, FieldKind::Solid, "solide");
            });
            match self.field_kind {
                FieldKind::Fraction => pick(ui, "Fluide", &mut self.field_name, &fluids),
                FieldKind::Solid => pick(ui, "Matériau", &mut self.field_name, &solids),
                _ => {}
            }
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.field_use_formula, true, "Formule");
                ui.selectable_value(&mut self.field_use_formula, false, "Fichier CSV / PNG");
            });
            if self.field_use_formula {
                ui.add(egui::TextEdit::singleline(&mut self.field_formula).code_editor().desired_width(f32::INFINITY));
                ui.weak("En x, y (m), lx, ly ; exp, sqrt, sin, min, max, step, si(c, a, b)… Températures en K, vitesses en m/s, fractions de 0 à 1.");
            } else {
                ui.horizontal(|ui| {
                    if ui.button("Choisir…").clicked() {
                        if let Some(p) = rfd::FileDialog::new().add_filter("Champ de valeurs", &["csv", "txt", "png"]).pick_file() {
                            self.field_file = Some(p);
                        }
                    }
                    ui.label(self.field_file.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "aucun fichier".into()));
                });
                ui.horizontal(|ui| {
                    ui.label("Première rangée du fichier :");
                    ui.selectable_value(&mut self.field_top, true, "en haut");
                    ui.selectable_value(&mut self.field_top, false, "en bas");
                });
                ui.checkbox(&mut self.field_range, "Image : niveaux 0 (noir) et 1 (blanc) → valeurs a et b");
                if self.field_range {
                    ui.horizontal(|ui| {
                        ui.add(egui::DragValue::new(&mut self.field_a).speed(0.1).prefix("a = "));
                        ui.add(egui::DragValue::new(&mut self.field_b).speed(0.1).prefix("b = "));
                    });
                }
                ui.weak("CSV : une rangée de valeurs par ligne, case vide = inchangé ; PNG : transparent = inchangé ; solide là où la valeur ≥ 0.5.");
            }
            ui.add_enabled(self.last_rect.is_some(), egui::Checkbox::new(&mut self.field_in_rect, "Dans le dernier rectangle tracé (sinon tout le domaine)"));
            if ui.add_enabled(self.runner.is_none(), egui::Button::new("Ajouter au protocole")).clicked() {
                self.add_field_line();
            }
        });
        ui.add_space(6.0);
        self.display_ui(ui);
    }

    // ------------------------------------------------------------------------------------------------ lignes des gestes

    fn temp_text(t: f64) -> String {
        format!("{} K", fmt_num(t))
    }

    /// options de la ligne `corps` de l'outil pour un corps de boîte (lo, hi) (vide pour un corps fixe à la température ambiante)
    fn body_options(&self, lo: [f64; 2], hi: [f64; 2]) -> String {
        use crate::simulation::multi::mp_bodies::{DEFAULT_FRICTION, DEFAULT_RESTITUTION};
        let r = |v: f64, k: f64| fmt_num((v * k).round() / k);
        let mut o = String::new();
        if self.body_mode != BodyMode::Fixed {
            // sur un pivot, seule la rotation compte
            let pivot = self.body_pivot.point(lo, hi);
            if pivot.is_none() && self.body_v != [0.0, 0.0] {
                o += &format!(" vitesse ({}, {})", r(self.body_v[0], 1e3), r(self.body_v[1], 1e3));
            }
            if self.body_omega != 0.0 {
                o += &format!(" rotation {}", r(self.body_omega, 10.0));
            }
            if self.body_mode == BodyMode::Imposed && self.body_osc {
                let lin = pivot.is_none() && self.body_osc_v != [0.0, 0.0];
                if lin {
                    o += &format!(" oscillation ({}, {})", r(self.body_osc_v[0], 1e3), r(self.body_osc_v[1], 1e3));
                }
                if self.body_osc_omega != 0.0 {
                    o += &format!(" oscillation rotation {}", r(self.body_osc_omega, 10.0));
                }
                if lin || self.body_osc_omega != 0.0 {
                    o += &format!(" période {} s", r(self.body_period, 1e3));
                }
            }
            if let Some(p) = pivot {
                o += &format!(" pivot {}", fmt_point([(p[0] * 1e4).round() / 1e4, (p[1] * 1e4).round() / 1e4]));
            }
        }
        if self.body_mode == BodyMode::Free {
            o += " libre";
            let axes: Vec<&str> = ["x", "y", "rotation"].iter().zip(self.body_locked).filter(|(_, l)| *l).map(|(a, _)| *a).collect();
            if !axes.is_empty() {
                o += &format!(" bloqué {}", axes.join(" et "));
            }
            if self.body_rho > 0.0 {
                o += &format!(" masse volumique {} kg/m3", fmt_num(self.body_rho.round()));
            }
            if (self.body_rebound - DEFAULT_RESTITUTION).abs() > 1e-9 {
                o += &format!(" rebond {}", fmt_num((self.body_rebound * 100.0).round() / 100.0));
            }
            if (self.body_friction - DEFAULT_FRICTION).abs() > 1e-9 {
                o += &format!(" frottement {}", fmt_num((self.body_friction * 100.0).round() / 100.0));
            }
        }
        if self.body_group != 1 {
            o += &format!(" groupe {}", self.body_group);
        }
        if self.body_own_temp {
            o += &format!(" à {}", Self::temp_text(self.temp));
        }
        o
    }

    /// ligne du protocole pour l'outil courant sur une zone
    fn tool_line(&self, zone: &Zone) -> String {
        let z = zone_text(zone);
        let t = Self::temp_text(self.temp);
        match self.tool {
            CiTool::Fill => format!("remplir {z} avec \"{}\" à {t}", self.fluid),
            CiTool::Temperature => format!("température {z} {t}"),
            CiTool::Solid => {
                let adh = if self.solid_adhering { " adhérent" } else { "" };
                match self.thermal {
                    SolidThermal::Passive => format!("solide {z} \"{}\"{adh} à {t}", self.solid),
                    SolidThermal::Isothermal => format!("solide {z} \"{}\"{adh} isotherme {}", self.solid, Self::temp_text(self.thermal_temp)),
                    SolidThermal::Heater => format!("solide {z} \"{}\"{adh} chauffant {} W/m³ à {t}", self.solid, fmt_num(self.thermal_power)),
                }
            }
            CiTool::Body => {
                let disc = |c: [f64; 2], r: f64| ([c[0] - r, c[1] - r], [c[0] + r, c[1] + r]);
                let (shape, (lo, hi)) = match zone {
                    Zone::Rect { a, b } => (
                        format!("corps rect {} {} \"{}\"", fmt_point(*a), fmt_point(*b), self.solid),
                        ([a[0].min(b[0]), a[1].min(b[1])], [a[0].max(b[0]), a[1].max(b[1])]),
                    ),
                    Zone::Disque { c, r } => (format!("corps disque {} rayon {} \"{}\"", fmt_point(*c), fmt_num(*r), self.solid), disc(*c, *r)),
                    Zone::Trait { pts, r } if !pts.is_empty() => {
                        (format!("corps disque {} rayon {} \"{}\"", fmt_point(pts[0]), fmt_num(*r), self.solid), disc(pts[0], *r))
                    }
                    _ => return format!("# corps : forme non prise en charge ({z})"),
                };
                format!("{shape}{}", self.body_options(lo, hi))
            }
            CiTool::Clear => format!("effacer {z}"),
            CiTool::Ignite => format!("allumer {z} à {t}"),
            CiTool::Sink => format!("puits {z} {} m/s", fmt_num(self.sink_rate)),
            CiTool::Emitter => format!("émetteur {z} \"{}\" {} m/s à {t}", self.fluid, fmt_point(self.emit_v)),
            CiTool::Grille => format!("grille {z} trous {} m ouverte {}", fmt_num(self.grille_hole_mm * 1e-3), fmt_num(self.grille_open)),
            CiTool::Valve => match (self.valve_open * 1000.0).round() / 10.0 {
                o if o <= 0.0 => format!("vanne {z} fermée"),
                o if o >= 100.0 => format!("vanne {z} ouverte"),
                o => format!("vanne {z} ouverte {} %", fmt_num(o)),
            },
            CiTool::Pump => format!("pompe {z} {} m/s", fmt_point(Self::rounded(self.pump_v))),
            CiTool::CheckValve => {
                let to = ["la droite", "la gauche", "le haut", "le bas"][self.cv_dir.min(3)];
                // (trois chiffres significatifs)
                let seuil = if self.cv_crack > 0.0 {
                    let m = 10f64.powf(self.cv_crack.log10().floor() - 2.0);
                    format!(" seuil {} Pa", fmt_num((self.cv_crack / m).round() * m))
                } else {
                    String::new()
                };
                format!("clapet {z} vers {to}{seuil}")
            }
            CiTool::Accelerator => format!("accélérer {z} de {} m/s²", fmt_point(Self::rounded(self.acc_a))),
            CiTool::Sponge => {
                // (trois chiffres significatifs)
                let m = 10f64.powf(self.sponge_tau.log10().floor() - 2.0);
                format!("éponge {z} temps {} s", fmt_num((self.sponge_tau / m).round() * m))
            }
            CiTool::Teleporter => match self.tp_dest {
                Some(d) => {
                    let dx = self.shown().map_or(0.01, |s| s.dx);
                    let r = fmt_num(self.tp_radius as f64 * dx);
                    format!("téléporteur {z} vers {} {} m/s rayon {r} m", fmt_point(d), fmt_num((self.tp_speed * 1000.0).round() / 1000.0))
                }
                None => "# téléporteur : choisissez d'abord sa destination".into(),
            },
        }
    }

    /// vecteur d'un curseur arrondi au millième (lignes lisibles)
    fn rounded(v: [f64; 2]) -> [f64; 2] {
        v.map(|x| (x * 1000.0).round() / 1000.0)
    }

    /// action d'une ligne, lue par le même analyseur que le protocole
    fn line_action(line: &str) -> Result<Action, String> {
        let probe = format!("départ scénario \"0\"\n{line}\n");
        match parse_all(&probe) {
            Ok(mut v) => match v.remove(0).steps.into_iter().next() {
                Some((Step::Do(a), _)) => Ok(a),
                _ => Err("ligne sans action".into()),
            },
            Err(e) => Err(e.iter().map(|e| e.msg.clone()).collect::<Vec<_>>().join(" ; ")),
        }
    }

    /// ajoute une ligne de conditions initiales et reconstruit l'aperçu depuis le texte
    /// Outil « percer » : retire le disque ou le rectangle `zone` du dernier corps du protocole — « moins disque … » ou « moins
    /// rect … » inséré avant son matériau (corps composé) —, puis refait l'aperçu. Pas pendant une expérience (un corps posé ne
    /// change pas de forme).
    fn pierce_last_body(&mut self, zone: &Zone, live: bool) {
        if live {
            self.status = "Percer : seulement sur l'état de départ (un corps posé ne change pas de forme)".into();
            return;
        }
        let cut = match zone {
            Zone::Rect { a, b } => format!("moins rect {} {}", fmt_point(*a), fmt_point(*b)),
            Zone::Disque { c, r } => format!("moins disque {} rayon {}", fmt_point(*c), fmt_num(*r)),
            _ => return,
        };
        let mut lines: Vec<String> = self.text.lines().map(str::to_string).collect();
        let Some(n) = lines.iter().rposition(|l| l.trim_start().starts_with("corps ")) else {
            self.status = "Percer : aucun corps dans le protocole".into();
            return;
        };
        let Some(q) = lines[n].find('"') else {
            self.status = format!("Percer : ligne {} sans matériau", n + 1);
            return;
        };
        let old = lines[n].clone();
        lines[n] = format!("{}{cut} {}", &old[..q], &old[q..]);
        let mut t = lines.join("\n");
        t.push('\n');
        self.text = t;
        self.last_insert = None;
        self.rebuild_preview();
        self.status = if self.errors.is_empty() {
            format!("Ligne {} percée : {}", n + 1, lines[n].trim())
        } else {
            format!("Ligne {} percée, mais : {}", n + 1, self.errors[0])
        };
    }

    fn commit_line(&mut self, line: String) {
        let (t, n) = insert_initial_line(&self.text, &line);
        self.text = t;
        self.last_insert = Some((n, line.clone()));
        self.rebuild_preview();
        self.status = if self.errors.is_empty() { format!("Ligne {n} ajoutée : {line}") } else { format!("Ligne {n} ajoutée, mais : {}", self.errors[0]) };
    }

    /// Geste pendant une expérience : fait tout de suite sur la simulation en cours, et inscrit au protocole (avant le premier
    /// « simuler ») comme action datée « à t s : … », que le protocole rejoue à l'heure pile.
    fn record_gesture(&mut self, line: String) {
        let a = match Self::line_action(&line) {
            Ok(a) => a,
            Err(e) => {
                self.status = format!("Geste refusé : {e}");
                return;
            }
        };
        let Some(r) = self.runner.as_mut() else { return };
        let t = r.sim.time;
        if let Err(e) = r.apply_now(&a) {
            self.status = format!("Geste refusé : {e}");
            return;
        }
        let dated = format!("à {} s : {line}", fmt_num(t));
        let (text, n) = insert_initial_line(&self.text, &dated);
        self.text = text;
        self.last_insert = Some((n, dated.clone()));
        self.status = format!("Geste fait à t = {} s, inscrit ligne {n} : {dated}", fmt_num(t));
    }

    fn undo_last(&mut self) {
        let Some((n, line)) = self.last_insert.take() else { return };
        let mut lines: Vec<&str> = self.text.lines().collect();
        if lines.get(n - 1) == Some(&line.as_str()) {
            lines.remove(n - 1);
            let mut t = lines.join("\n");
            t.push('\n');
            self.text = t;
            self.rebuild_preview();
            self.status = format!("Ligne {n} retirée");
        } else {
            self.status = "Le texte a changé depuis : rien à annuler".into();
        }
    }

    fn add_field_line(&mut self) {
        let q = match self.field_kind {
            FieldKind::T => "T".to_string(),
            FieldKind::Vx => "vx".into(),
            FieldKind::Vy => "vy".into(),
            FieldKind::Fraction => format!("fraction \"{}\"", self.field_name),
            FieldKind::Solid => format!("solide \"{}\"", self.field_name),
        };
        let src = if self.field_use_formula {
            if self.field_formula.contains('"') {
                self.status = "La formule ne doit pas contenir de guillemets".into();
                return;
            }
            format!("formule \"{}\"", self.field_formula.trim())
        } else {
            let Some(f) = &self.field_file else {
                self.status = "Choisissez d'abord un fichier".into();
                return;
            };
            // chemin relatif si le fichier est dans le dossier du protocole
            let base = self.base_dir();
            let shown = match f.strip_prefix(&base) {
                Ok(rel) => rel.display().to_string(),
                Err(_) => f.display().to_string(),
            };
            let mut s = format!("fichier \"{shown}\"");
            if !self.field_top {
                s.push_str(" origine bas");
            }
            if self.field_range {
                s.push_str(&format!(" valeurs {} {}", fmt_num(self.field_a), fmt_num(self.field_b)));
            }
            s
        };
        let zone = match (&self.last_rect, self.field_in_rect) {
            (Some(z), true) => format!(" dans {}", zone_text(z)),
            _ => String::new(),
        };
        self.commit_line(format!("champ {q} {src}{zone}"));
    }

    // ------------------------------------------------------------------------------------------------ panneau de droite

    fn right_panel(&mut self, ctx: &egui::Context) {
        egui::SidePanel::right("exp_right").default_width(330.0).min_width(250.0).show(ctx, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                ui.heading("Expérience");
                match &self.runner {
                    None => {
                        ui.weak("Aperçu des conditions initiales (rien ne tourne).");
                    }
                    Some(r) => {
                        let state = match &r.state {
                            RunState::Running => "en cours".to_string(),
                            RunState::Paused(w) => format!("en pause ({w})"),
                            RunState::Finished => "terminée".into(),
                            RunState::Failed(e) => format!("échec : {e}"),
                        };
                        ui.label(format!("État : {state}"));
                        ui.add(egui::ProgressBar::new(r.progress() as f32).text(format!("t = {:.4} s / {} s", r.sim.time, fmt_num(r.t_end))));
                        // (ligne d'un composant : la ligne de son « inclure », et la sienne dans le composant)
                        let line = match r.proto.includes.get(r.line) {
                            Some(o) => o.text.trim().to_string(),
                            None => self.text.lines().nth(r.line.saturating_sub(1)).unwrap_or("").trim().to_string(),
                        };
                        ui.label(format!("L{} : {line}", &r.proto.includes.place(r.line)[1..]));
                        ui.weak(format!("{} pas · dt {:.2e} s · {}", r.sim.steps_done(), r.sim.last_dt, if r.gpu.is_some() { "GPU f32" } else { "CPU f64" }));
                    }
                }
                ui.separator();
                self.measures_ui(ui);
                ui.separator();
                egui::CollapsingHeader::new(egui::RichText::new("Maille sous le curseur").strong()).default_open(true).show(ui, |ui| {
                    match (self.hovered, self.shown()) {
                        (Some((i, j)), Some(s)) => {
                            let (x, y) = ((i as f64 + 0.5) * s.dx, (j as f64 + 0.5) * s.dx);
                            ui.label(format!("({}, {}) m — clic droit : copier", fmt_num(x), fmt_num(y)));
                            egui::Grid::new("exp_cell").num_columns(2).striped(true).show(ui, |ui| {
                                for (a, b) in cell_info(s, i, j) {
                                    ui.label(a);
                                    ui.label(b);
                                    ui.end_row();
                                }
                            });
                        }
                        _ => {
                            ui.weak("Survolez l'image");
                        }
                    }
                });
                if let Some(r) = &self.runner {
                    egui::CollapsingHeader::new(egui::RichText::new("Journal").strong()).default_open(false).show(ui, |ui| {
                        for l in r.log.iter().rev().take(40) {
                            ui.label(egui::RichText::new(l).monospace().size(11.0));
                        }
                    });
                }
                egui::CollapsingHeader::new(egui::RichText::new("Bilan").strong()).default_open(false).show(ui, |ui| {
                    let st = &self.stats;
                    egui::Grid::new("exp_stats").num_columns(2).striped(true).show(ui, |ui| {
                        for (a, b) in [
                            ("T min / max (K)", format!("{:.2} / {:.2}", st.t_min, st.t_max)),
                            ("p min / max (Pa)", format!("{:.0} / {:.0}", st.p_min, st.p_max)),
                            ("Vitesse max (m/s)", format!("{:.3}", st.speed_max)),
                            ("Énergie interne (J/m)", format!("{:.5e}", st.internal)),
                        ] {
                            ui.label(a);
                            ui.label(b);
                            ui.end_row();
                        }
                        for (n, m, _) in &st.phases {
                            ui.label(format!("masse {n} (kg/m)"));
                            ui.label(format!("{m:.4e}"));
                            ui.end_row();
                        }
                    });
                });
            });
        });
    }

    fn measures_ui(&mut self, ui: &mut egui::Ui) {
        let Some(r) = &self.runner else {
            if let Some(p) = &self.parsed {
                if !p.measures.is_empty() {
                    ui.weak(format!("{} mesure(s) au lancement.", p.measures.len()));
                }
            }
            return;
        };
        if r.rows.is_empty() || r.columns.len() <= 2 {
            ui.weak("Pas de mesure (ligne « mesurer toutes les … : … »).");
            return;
        }
        ui.strong("Mesures");
        let last = r.rows.last().unwrap();
        egui::Grid::new("exp_meas").num_columns(2).striped(true).show(ui, |ui| {
            for (k, c) in r.columns.iter().enumerate().take(12) {
                ui.label(c);
                ui.label(if k == 1 { format!("{}", last[k]) } else { format!("{:.6e}", last[k]) });
                ui.end_row();
            }
        });
        if r.columns.len() > 12 {
            ui.weak(format!("… et {} autres colonnes (mesures.csv)", r.columns.len() - 12));
        }
        let mut col = self.plot_col.min(r.columns.len() - 1).max(2);
        egui::ComboBox::from_label("Courbe").width(220.0).selected_text(r.columns[col].clone()).show_ui(ui, |ui| {
            for (k, c) in r.columns.iter().enumerate().skip(2) {
                ui.selectable_value(&mut col, k, c);
            }
        });
        self.plot_col = col;
        plot(ui, &r.rows, col);
    }

    // ------------------------------------------------------------------------------------------------ image

    fn central(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default().show(ctx, |ui| {
            let avail = ui.available_size();
            let (outer, response) = ui.allocate_exact_size(avail, Sense::click_and_drag());
            let Some((nx, ny)) = self.shown().map(|s| (s.nx, s.ny)) else {
                ui.painter().rect_filled(outer, 0.0, Color32::from_gray(20));
                ui.painter().text(outer.center(), egui::Align2::CENTER_CENTER, "Pas d'aperçu : corrigez le protocole", egui::FontId::proportional(18.0), Color32::LIGHT_GRAY);
                return;
            };
            if outer.width() < 1.0 || outer.height() < 1.0 {
                return;
            }
            let scale = (outer.width() / nx as f32).min(outer.height() / ny as f32);
            let rect = Rect::from_center_size(outer.center(), egui::vec2(nx as f32 * scale, ny as f32 * scale));
            self.canvas = rect;
            self.mouse(ctx, &response, rect);
            self.stats_age += 1;
            if self.stats_age >= 20 {
                self.stats_age = 0;
                if let Some(r) = &mut self.runner {
                    r.sync_host();
                }
                if let Some(s) = self.shown() {
                    self.stats = compute_stats(s);
                }
            }
            self.update_texture(ctx);
            let painter = ui.painter_at(outer);
            painter.rect_filled(outer, 0.0, Color32::BLACK);
            if let Some(tex) = &self.texture {
                painter.image(tex.id(), rect, Rect::from_min_max(Pos2::ZERO, egui::pos2(1.0, 1.0)), Color32::WHITE);
            }
            if self.show_zones {
                self.draw_zones(&painter, rect);
            }
            self.draw_gesture(&painter, rect);
        });
    }

    fn update_texture(&mut self, ctx: &egui::Context) {
        let o = RenderOpts { display: self.display, t_scale: self.t_scale, p_scale: self.p_scale, show_effects: self.show_effects, solids_white: false };
        let (nx, ny) = match self.shown() {
            Some(s) => (s.nx, s.ny),
            None => return,
        };
        match &mut self.runner {
            Some(r) => match &mut r.gpu {
                Some(g) => g.render(&r.sim, &o, &mut self.rgba),
                None => render_rgba(&r.sim, o, &mut self.rgba),
            },
            None => {
                if let Some(s) = &self.preview {
                    render_rgba(s, o, &mut self.rgba);
                }
            }
        }
        if self.rgba.len() != nx * ny * 4 {
            return;
        }
        let image = ColorImage::from_rgba_unmultiplied([nx, ny], &self.rgba);
        match &mut self.texture {
            Some(t) => t.set(image, TextureOptions::NEAREST),
            None => self.texture = Some(ctx.load_texture("experience", image, TextureOptions::NEAREST)),
        }
    }

    /// maille sous un point de l'écran
    fn cell_at(&self, p: Pos2, rect: Rect) -> Option<(usize, usize)> {
        let s = self.shown()?;
        if !rect.contains(p) {
            return None;
        }
        let u = ((p.x - rect.min.x) / rect.width()).clamp(0.0, 0.9999);
        let v = ((p.y - rect.min.y) / rect.height()).clamp(0.0, 0.9999);
        Some(((u * s.nx as f32) as usize, s.ny - 1 - (v * s.ny as f32) as usize))
    }

    fn center_of(&self, c: (usize, usize)) -> [f64; 2] {
        let dx = self.shown().map_or(0.01, |s| s.dx);
        [(c.0 as f64 + 0.5) * dx, (c.1 as f64 + 0.5) * dx]
    }

    fn mouse(&mut self, ctx: &egui::Context, response: &egui::Response, rect: Rect) {
        let (pos, left_down, left_released) = ctx.input(|i| (i.pointer.latest_pos(), i.pointer.button_down(PointerButton::Primary), i.pointer.button_released(PointerButton::Primary)));
        let over = pos.filter(|&p| response.contains_pointer() && rect.contains(p));
        self.hovered = over.and_then(|p| self.cell_at(p, rect));
        // clic droit : coordonnées dans le presse-papiers
        if response.secondary_clicked() {
            if let Some(c) = self.hovered {
                let t = fmt_point(self.center_of(c));
                ctx.copy_text(t.clone());
                self.status = format!("Coordonnées copiées : {t}");
            }
        }
        // pendant une expérience (en cours ou en pause), un geste est fait tout de suite et inscrit au protocole comme action datée
        let live = self.tab == Tab::Initial && self.running();
        let editable = live || (self.tab == Tab::Initial && self.runner.is_none() && self.preview.is_some());
        if !editable {
            self.stroke.clear();
            self.drag_start = None;
            return;
        }
        // téléporteur : un clic choisit sa destination ; sans destination, pas de geste
        if self.tool == CiTool::Teleporter && (self.tp_picking || self.tp_dest.is_none()) {
            if self.tp_picking && left_released {
                if let Some(c) = self.hovered {
                    let d = self.center_of(c);
                    self.tp_dest = Some(d);
                    self.tp_picking = false;
                    self.status = format!("Destination du téléporteur : {} — peignez maintenant la zone qui aspire", fmt_point(d));
                }
            } else if !self.tp_picking && left_down && self.hovered.is_some() {
                self.status = "Téléporteur : choisissez d'abord sa destination (bouton du panneau, puis clic sur l'image)".into();
            }
            self.stroke.clear();
            self.drag_start = None;
            return;
        }
        if left_down {
            if let Some(c) = self.hovered {
                match self.shape {
                    Shape::Brush if self.tool == CiTool::Body => {
                        // corps : un disque au point d'appui (pas de trait)
                        if self.stroke.is_empty() {
                            let p = self.center_of(c);
                            self.stroke.push(p);
                        }
                    }
                    Shape::Brush => {
                        let p = self.center_of(c);
                        if self.stroke.last() != Some(&p) {
                            // retour immédiat : le segment depuis le point précédent est posé sur l'aperçu
                            let seg = match self.stroke.last() {
                                Some(&q) => vec![q, p],
                                None => vec![p],
                            };
                            self.stroke.push(p);
                            let r = self.radius as f64 * self.preview.as_ref().map_or(0.01, |s| s.dx);
                            let line = self.tool_line(&Zone::Trait { pts: seg, r });
                            let base = self.base_dir();
                            if !live {
                                if let (Ok(a), Some(sim)) = (Self::line_action(&line), self.preview.as_mut()) {
                                    let _ = apply_action(sim, &a, &base);
                                }
                            }
                        }
                    }
                    Shape::Rect => {
                        if self.drag_start.is_none() {
                            self.drag_start = Some(c);
                        }
                        self.drag_now = Some(c);
                    }
                }
            }
        }
        if left_released {
            match self.shape {
                Shape::Brush => {
                    if !self.stroke.is_empty() {
                        let dx = self.preview.as_ref().map_or(0.01, |s| s.dx);
                        let body = self.tool == CiTool::Body;
                        let r = if body { self.radius.max(1) } else { self.radius } as f64 * dx;
                        let pts = std::mem::take(&mut self.stroke);
                        let zone = if pts.len() == 1 || body { Zone::Disque { c: pts[0], r } } else { Zone::Trait { pts, r } };
                        if body && self.body_pierce {
                            self.pierce_last_body(&zone, live);
                            return;
                        }
                        let line = self.tool_line(&zone);
                        if live {
                            self.record_gesture(line);
                        } else {
                            self.commit_line(line);
                        }
                    }
                }
                Shape::Rect => {
                    if let (Some(a), Some(b)) = (self.drag_start.take(), self.drag_now.take()) {
                        let dx = self.preview.as_ref().map_or(0.01, |s| s.dx);
                        let (i0, i1) = (a.0.min(b.0), a.0.max(b.0));
                        let (j0, j1) = (a.1.min(b.1), a.1.max(b.1));
                        let zone = Zone::Rect { a: [i0 as f64 * dx, j0 as f64 * dx], b: [(i1 + 1) as f64 * dx, (j1 + 1) as f64 * dx] };
                        self.last_rect = Some(zone.clone());
                        if self.tool == CiTool::Body && self.body_pierce {
                            self.pierce_last_body(&zone, live);
                            return;
                        }
                        let line = self.tool_line(&zone);
                        if live {
                            self.record_gesture(line);
                        } else {
                            self.commit_line(line);
                        }
                    }
                }
            }
        }
    }

    fn to_screen(&self, rect: Rect, p: [f64; 2]) -> Pos2 {
        let (lx, ly) = self.shown().map_or((1.0, 1.0), |s| (s.nx as f64 * s.dx, s.ny as f64 * s.dx));
        egui::pos2(rect.min.x + (p[0] / lx) as f32 * rect.width(), rect.max.y - (p[1] / ly) as f32 * rect.height())
    }

    fn draw_zone(&self, painter: &egui::Painter, rect: Rect, z: &Zone, color: Color32) {
        let px = rect.width() / self.shown().map_or(1.0, |s| (s.nx as f64 * s.dx) as f32);
        let st = Stroke::new(1.5_f32, color);
        match z {
            Zone::Partout => {}
            Zone::Point(p) => {
                let c = self.to_screen(rect, *p);
                painter.line_segment([c - egui::vec2(5.0, 0.0), c + egui::vec2(5.0, 0.0)], st);
                painter.line_segment([c - egui::vec2(0.0, 5.0), c + egui::vec2(0.0, 5.0)], st);
            }
            Zone::Disque { c, r } => {
                painter.circle_stroke(self.to_screen(rect, *c), (*r as f32 * px).max(2.0), st);
            }
            Zone::Rect { a, b } => {
                painter.rect_stroke(Rect::from_two_pos(self.to_screen(rect, *a), self.to_screen(rect, *b)), 0.0, st, egui::StrokeKind::Middle);
            }
            Zone::Trait { pts, r } => {
                let line: Vec<Pos2> = pts.iter().map(|p| self.to_screen(rect, *p)).collect();
                painter.add(egui::Shape::line(line, Stroke::new((2.0 * *r as f32 * px).max(1.5), color.gamma_multiply(0.35))));
            }
            Zone::Polygone(pts) => {
                let line: Vec<Pos2> = pts.iter().map(|p| self.to_screen(rect, *p)).collect();
                painter.add(egui::Shape::closed_line(line, st));
            }
        }
    }

    fn draw_zones(&self, painter: &egui::Painter, rect: Rect) {
        let Some(p) = &self.parsed else { return };
        // corps rigides : leur contour à leur position courante (ils peuvent bouger pendant l'expérience)
        if let Some(s) = self.shown() {
            for b in &s.bodies {
                for l in b.outline_lines() {
                    let pts: Vec<Pos2> = l.iter().map(|p| self.to_screen(rect, *p)).collect();
                    painter.add(egui::Shape::line(pts, Stroke::new(1.5_f32, body_outline(b.contact_groups))));
                }
            }
        }
        // zones des actions, destinations des téléporteurs, relevés des mesures et des régulateurs (les mêmes que dans les vidéos)
        let dx = self.shown().map_or(0.01, |s| s.dx);
        for (z, [r, g, b]) in protocol_zones(p, dx) {
            self.draw_zone(painter, rect, &z, Color32::from_rgb(r, g, b));
        }
    }

    fn draw_gesture(&self, painter: &egui::Painter, rect: Rect) {
        let dx = self.shown().map_or(0.01, |s| s.dx);
        if let (Shape::Rect, Some(a), Some(b)) = (self.shape, self.drag_start, self.drag_now) {
            let z = Zone::Rect {
                a: [a.0.min(b.0) as f64 * dx, a.1.min(b.1) as f64 * dx],
                b: [(a.0.max(b.0) + 1) as f64 * dx, (a.1.max(b.1) + 1) as f64 * dx],
            };
            self.draw_zone(painter, rect, &z, Color32::YELLOW);
        }
        // destination du téléporteur en cours de réglage
        if self.tab == Tab::Initial && self.tool == CiTool::Teleporter {
            if let Some(d) = self.tp_dest {
                self.draw_zone(painter, rect, &Zone::Disque { c: d, r: (self.tp_radius as f64 + 0.5) * dx }, Color32::from_rgb(0, 230, 255));
            }
        }
        if self.tab == Tab::Initial && self.runner.is_none() && self.shape == Shape::Brush {
            if let Some(c) = self.hovered {
                self.draw_zone(painter, rect, &Zone::Disque { c: self.center_of(c), r: (self.radius as f64 + 0.5) * dx }, Color32::YELLOW);
            }
        }
    }
}

/// petite courbe valeur(t) d'une colonne des mesures
fn plot(ui: &mut egui::Ui, rows: &[Vec<f64>], col: usize) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 150.0), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, Color32::from_gray(25));
    let pts: Vec<(f64, f64)> = rows.iter().filter(|r| r[col].is_finite()).map(|r| (r[0], r[col])).collect();
    if pts.len() < 2 {
        return;
    }
    let (t0, t1) = (pts[0].0, pts[pts.len() - 1].0);
    let (mut v0, mut v1) = pts.iter().fold((f64::MAX, f64::MIN), |(a, b), p| (a.min(p.1), b.max(p.1)));
    if v1 - v0 < 1e-300 {
        v0 -= 0.5;
        v1 += 0.5;
    }
    let inner = rect.shrink2(egui::vec2(6.0, 16.0));
    let map = |t: f64, v: f64| {
        egui::pos2(
            inner.min.x + ((t - t0) / (t1 - t0).max(1e-300)) as f32 * inner.width(),
            inner.max.y - ((v - v0) / (v1 - v0)) as f32 * inner.height(),
        )
    };
    let line: Vec<Pos2> = pts.iter().map(|&(t, v)| map(t, v)).collect();
    painter.add(egui::Shape::line(line, Stroke::new(1.5_f32, Color32::from_rgb(90, 200, 255))));
    let font = egui::FontId::monospace(10.0);
    painter.text(rect.left_top() + egui::vec2(4.0, 2.0), egui::Align2::LEFT_TOP, format!("{v1:.4e}"), font.clone(), Color32::GRAY);
    painter.text(rect.left_bottom() + egui::vec2(4.0, -2.0), egui::Align2::LEFT_BOTTOM, format!("{v0:.4e}"), font.clone(), Color32::GRAY);
    painter.text(rect.right_bottom() + egui::vec2(-4.0, -2.0), egui::Align2::RIGHT_BOTTOM, format!("t = {} s", fmt_num(t1)), font, Color32::GRAY);
}

fn open_folder(d: &Path) {
    #[cfg(target_os = "windows")]
    let cmd = "explorer";
    #[cfg(target_os = "macos")]
    let cmd = "open";
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    let cmd = "xdg-open";
    let _ = std::process::Command::new(cmd).arg(d).spawn();
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{pos2, vec2, Event, Modifiers, RawInput};

    fn frame(ctx: &egui::Context, w: &mut ExperimentWindow, events: Vec<Event>) {
        let input = RawInput { screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(1600.0, 950.0))), events, ..Default::default() };
        let _ = ctx.run(input, |ctx| {
            w.ui(ctx);
        });
    }

    fn window(text: &str) -> ExperimentWindow {
        let mut w = ExperimentWindow::new(&SimulationSettings::default());
        w.text = text.into();
        w.rebuild_preview();
        assert!(w.errors.is_empty(), "{:?}", w.errors);
        w
    }

    /// centre écran de la maille (i, j)
    fn at(w: &ExperimentWindow, i: usize, j: usize) -> Pos2 {
        let s = w.preview.as_ref().unwrap();
        let r = w.canvas;
        pos2(r.min.x + (i as f32 + 0.5) / s.nx as f32 * r.width(), r.max.y - (j as f32 + 0.5) / s.ny as f32 * r.height())
    }

    fn drag(ctx: &egui::Context, w: &mut ExperimentWindow, path: &[Pos2]) {
        let b = |p: Pos2, pressed: bool| Event::PointerButton { pos: p, button: PointerButton::Primary, pressed, modifiers: Modifiers::default() };
        frame(ctx, w, vec![Event::PointerMoved(path[0])]);
        frame(ctx, w, vec![b(path[0], true)]);
        for &p in &path[1..] {
            frame(ctx, w, vec![Event::PointerMoved(p)]);
        }
        let last = *path.last().unwrap();
        frame(ctx, w, vec![b(last, false)]);
        frame(ctx, w, vec![]);
    }

    #[test]
    fn a_brush_stroke_becomes_a_protocol_line_and_the_preview_is_what_the_line_rebuilds() {
        let ctx = egui::Context::default();
        let mut w = window("départ scénario \"cuve vide\" grille 40 x 30 maille 1 cm\nsimuler 10 ms\n");
        w.tab = Tab::Initial;
        w.tool = CiTool::Fill;
        w.fluid = "eau".into();
        w.radius = 2;
        frame(&ctx, &mut w, vec![]);
        frame(&ctx, &mut w, vec![]);
        // trait rapide (des mailles sautées entre deux images) : la ligne couvre tout le trait
        let path = [at(&w, 5, 5), at(&w, 15, 8), at(&w, 30, 8)];
        drag(&ctx, &mut w, &path);
        let line = w.text.lines().nth(1).unwrap().to_string();
        assert!(line.starts_with("remplir trait (0.055, 0.055) (0.155, 0.085) (0.305, 0.085) rayon 0.02 avec \"eau\""), "{}", w.text);
        assert_eq!(w.text.lines().nth(2), Some("simuler 10 ms"));
        let eau = w.preview.as_ref().unwrap().reg.phases.iter().position(|p| p.name == "eau").unwrap();
        let shown = w.preview.as_ref().unwrap().mass.clone();
        assert!(shown[eau][w.preview.as_ref().unwrap().idx(22, 8)] > 900.0, "milieu du trait sans eau");
        // aperçu = protocole relu
        let p = parse_all(&w.text).unwrap().remove(0);
        let (s, _, _) = initial_state(&p, Path::new(".")).unwrap();
        assert_eq!(s.mass, shown);
        // annuler le geste
        w.undo_last();
        assert_eq!(w.text.lines().count(), 2);
        assert!(w.preview.as_ref().unwrap().mass[eau].iter().all(|&m| m == 0.0));
    }

    #[test]
    fn a_rectangle_and_a_value_field_are_added_as_lines() {
        let ctx = egui::Context::default();
        let mut w = window("départ scénario \"cuve vide\" grille 40 x 30 maille 1 cm\nsimuler 10 ms\n");
        w.tab = Tab::Initial;
        w.shape = Shape::Rect;
        w.tool = CiTool::Solid;
        w.solid = "acier".into();
        frame(&ctx, &mut w, vec![]);
        frame(&ctx, &mut w, vec![]);
        let path = [at(&w, 2, 3), at(&w, 9, 4)];
        drag(&ctx, &mut w, &path);
        assert!(w.text.contains("solide rect (0.02, 0.03) (0.1, 0.05) \"acier\""), "{}", w.text);
        let s = w.preview.as_ref().unwrap();
        assert_eq!(s.solid.iter().filter(|&&k| k >= 0).count(), 8 * 2);
        // champ de température dans ce rectangle (formule)
        w.field_kind = FieldKind::T;
        w.field_use_formula = true;
        w.field_formula = "500".into();
        w.field_in_rect = true;
        w.add_field_line();
        assert!(w.text.contains("champ T formule \"500\" dans rect (0.02, 0.03) (0.1, 0.05)"), "{}", w.text);
        let s = w.preview.as_ref().unwrap();
        assert_eq!(s.temp[s.idx(5, 3)], 500.0);
        assert!(s.temp[s.idx(20, 20)] < 400.0);
        assert!(w.errors.is_empty(), "{:?}", w.errors);
    }

    #[test]
    fn every_special_cell_tool_adds_its_line_and_lands_in_the_preview() {
        use crate::simulation::multi::mp_cells::MpEffect;
        let ctx = egui::Context::default();
        let mut w = window("départ scénario \"cuve vide\" grille 40 x 30 maille 1 cm\nsimuler 10 ms\n");
        w.tab = Tab::Initial;
        w.shape = Shape::Rect;
        frame(&ctx, &mut w, vec![]);
        frame(&ctx, &mut w, vec![]);
        let paint = |w: &mut ExperimentWindow, tool: CiTool, a: (usize, usize), b: (usize, usize)| {
            // (le panneau de l'outil change de taille : l'image se recale avant qu'on vise une maille)
            w.tool = tool;
            frame(&ctx, w, vec![]);
            frame(&ctx, w, vec![]);
            let path = [at(w, a.0, a.1), at(w, b.0, b.1)];
            drag(&ctx, w, &path);
        };
        let count = |w: &ExperimentWindow, kind: &str| w.preview.as_ref().unwrap().special.iter().filter(|e| e.map_or(false, |e| e.kind_name() == kind)).count();
        paint(&mut w, CiTool::Sink, (2, 2), (3, 3));
        assert!(w.text.contains("puits rect (0.02, 0.02) (0.04, 0.04) 0.2 m/s"), "{}", w.text);
        w.fluid = "eau".into();
        paint(&mut w, CiTool::Emitter, (6, 2), (7, 3));
        assert!(w.text.contains("émetteur rect (0.06, 0.02) (0.08, 0.04) \"eau\" (0, 1) m/s"), "{}", w.text);
        paint(&mut w, CiTool::Grille, (10, 2), (13, 2));
        assert!(w.text.contains("grille rect (0.1, 0.02) (0.14, 0.03) trous 0.01 m ouverte 0.6"), "{}", w.text);
        // vanne à demi ouverte : 2 mailles fermées sur 4, celles de droite
        w.valve_open = 0.5;
        paint(&mut w, CiTool::Valve, (16, 2), (19, 2));
        assert!(w.text.contains("vanne rect (0.16, 0.02) (0.2, 0.03) ouverte 50 %"), "{}", w.text);
        let s = w.preview.as_ref().unwrap();
        assert!(s.special[s.idx(16, 2)].is_none() && s.special[s.idx(19, 2)] == Some(MpEffect::Valve));
        w.pump_v = [0.5, 0.0];
        paint(&mut w, CiTool::Pump, (22, 2), (23, 3));
        assert!(w.text.contains("pompe rect (0.22, 0.02) (0.24, 0.04) (0.5, 0) m/s"), "{}", w.text);
        (w.cv_dir, w.cv_crack) = (2, 1234.5);
        paint(&mut w, CiTool::CheckValve, (34, 8), (35, 9));
        assert!(w.text.contains("clapet rect (0.34, 0.08) (0.36, 0.1) vers le haut seuil 1230 Pa"), "{}", w.text);
        let s = w.preview.as_ref().unwrap();
        assert_eq!(s.special[s.idx(35, 9)], Some(MpEffect::CheckValve { sx: 0, sy: 1, crack: 1230.0 }));
        w.acc_a = [0.0, 20.0];
        paint(&mut w, CiTool::Accelerator, (26, 2), (27, 3));
        assert!(w.text.contains("accélérer rect (0.26, 0.02) (0.28, 0.04) de (0, 20) m/s²"), "{}", w.text);
        // téléporteur : sans destination, pas de ligne ; un clic la choisit, puis le geste pose les sources
        let lines = w.text.lines().count();
        paint(&mut w, CiTool::Teleporter, (30, 2), (31, 3));
        assert!(w.text.lines().count() == lines && w.status.contains("destination"), "{} / {}", w.text, w.status);
        w.tp_picking = true;
        paint(&mut w, CiTool::Teleporter, (30, 20), (30, 20));
        assert!(w.tp_dest.map_or(false, |d| (d[0] - 0.305).abs() < 1e-12 && (d[1] - 0.205).abs() < 1e-12) && !w.tp_picking, "{:?}", w.tp_dest);
        assert_eq!(w.text.lines().count(), lines);
        paint(&mut w, CiTool::Teleporter, (30, 2), (31, 3));
        assert!(w.text.contains("téléporteur rect (0.3, 0.02) (0.32, 0.04) vers (0.305, 0.205) 0.5 m/s rayon 0.02 m"), "{}", w.text);
        // éponge : 2 × 2 mailles, toutes à l'entrée de la zone (entourées de fluide) : le taux du fond, 1/τ
        w.sponge_tau = 0.1;
        paint(&mut w, CiTool::Sponge, (34, 2), (35, 3));
        assert!(w.text.contains("éponge rect (0.34, 0.02) (0.36, 0.04) temps 0.1 s"), "{}", w.text);
        let s = w.preview.as_ref().unwrap();
        assert!(matches!(s.special[s.idx(34, 2)], Some(MpEffect::Sponge { rate, .. }) if (rate - 10.0).abs() < 1e-12), "{:?}", s.special[s.idx(34, 2)]);
        assert!(w.errors.is_empty(), "{:?}\n{}", w.errors, w.text);
        assert_eq!(
            [count(&w, "Puits"), count(&w, "Émetteur"), count(&w, "Grille"), count(&w, "Vanne"), count(&w, "Pompe"), count(&w, "Éponge"), count(&w, "Clapet")],
            [4, 4, 4, 2, 4, 4, 4]
        );
        let s = w.preview.as_ref().unwrap();
        let dst = s.idx(30, 20);
        let tp: Vec<MpEffect> = s.special.iter().filter_map(|e| *e).filter(|e| e.kind_name() == "Téléporteur").collect();
        assert!(tp.len() == 4 && tp.iter().all(|e| *e == MpEffect::Teleporter { dest: dst, speed: 0.5, radius: 2 }), "{tp:?}");
        // l'accélérateur agit au déroulement : ses mailles sont posées au départ
        let mut r = Runner::new(parse_all(&w.text).unwrap().remove(0), Path::new("."), None, Some(false)).unwrap();
        loop {
            match r.advance(Duration::from_secs(60)).clone() {
                RunState::Finished => break,
                RunState::Failed(e) => panic!("{e}"),
                _ => {}
            }
        }
        let s = &r.sim;
        assert!(s.special[s.idx(26, 2)] == Some(MpEffect::Accelerator { ax: 0.0, ay: 20.0 }), "{:?}", s.special[s.idx(26, 2)]);
    }

    #[test]
    fn the_pierce_tool_cuts_a_hole_in_the_last_body() {
        let ctx = egui::Context::default();
        let mut w = window("départ scénario \"cuve vide\" grille 40 x 30 maille 1 cm\nsimuler 10 ms\n");
        w.tab = Tab::Initial;
        w.tool = CiTool::Body;
        w.solid = "acier".into();
        w.shape = Shape::Rect;
        frame(&ctx, &mut w, vec![]);
        frame(&ctx, &mut w, vec![]);
        let path = [at(&w, 5, 5), at(&w, 24, 14)];
        drag(&ctx, &mut w, &path);
        // percer : un trou rond au clic, une fenêtre tirée — dans le même corps
        w.body_pierce = true;
        w.shape = Shape::Brush;
        w.radius = 3;
        let path = [at(&w, 10, 10)];
        drag(&ctx, &mut w, &path);
        w.shape = Shape::Rect;
        let path = [at(&w, 17, 8), at(&w, 20, 11)];
        drag(&ctx, &mut w, &path);
        assert!(
            w.text.contains("corps rect (0.05, 0.05) (0.25, 0.15) moins disque (0.105, 0.105) rayon 0.03 moins rect (0.17, 0.08) (0.21, 0.12) \"acier\""),
            "{}",
            w.text
        );
        assert!(w.errors.is_empty(), "{:?}", w.errors);
        let s = w.preview.as_ref().unwrap();
        assert_eq!(s.bodies.len(), 1);
        let area: f64 = s.body_frac.iter().sum::<f64>() * s.dx * s.dx;
        assert!((area - (0.02 - std::f64::consts::PI * 9e-4 - 0.0016)).abs() < 1e-9, "aire {area}");
    }

    #[test]
    fn the_body_tool_places_a_fixed_rigid_body_by_click_or_rectangle() {
        let ctx = egui::Context::default();
        let mut w = window("départ scénario \"cuve vide\" grille 40 x 30 maille 1 cm\nsimuler 10 ms\n");
        w.tab = Tab::Initial;
        w.tool = CiTool::Body;
        w.solid = "acier".into();
        w.radius = 3;
        frame(&ctx, &mut w, vec![]);
        frame(&ctx, &mut w, vec![]);
        // clic (même glissé) : un disque au point d'appui
        let path = [at(&w, 10, 10), at(&w, 14, 12)];
        drag(&ctx, &mut w, &path);
        assert!(w.text.contains("corps disque (0.105, 0.105) rayon 0.03 \"acier\""), "{}", w.text);
        assert_eq!(w.preview.as_ref().unwrap().bodies.len(), 1);
        // rectangle tiré
        w.shape = Shape::Rect;
        w.solid = "verre".into();
        let path = [at(&w, 25, 5), at(&w, 30, 8)];
        drag(&ctx, &mut w, &path);
        assert!(w.text.contains("corps rect (0.25, 0.05) (0.31, 0.09) \"verre\""), "{}", w.text);
        let s = w.preview.as_ref().unwrap();
        assert_eq!(s.bodies.len(), 2);
        let area: f64 = s.body_frac.iter().sum::<f64>() * s.dx * s.dx;
        assert!((area - (std::f64::consts::PI * 9e-4 + 0.06 * 0.04)).abs() < 1e-9, "aire {area}");
        assert!(w.errors.is_empty(), "{:?}", w.errors);
        // corps libre, léger, qui rebondit peu, posé chaud
        w.shape = Shape::Brush;
        w.solid = "acier".into();
        w.body_mode = BodyMode::Free;
        w.body_rho = 600.0;
        w.body_rebound = 0.2;
        w.body_group = 3;
        w.body_own_temp = true;
        w.temp = 353.15;
        let path = [at(&w, 20, 20)];
        drag(&ctx, &mut w, &path);
        assert!(w.text.contains("rayon 0.03 \"acier\" libre masse volumique 600 kg/m3 rebond 0.2 groupe 3 à 353.15 K"), "{}", w.text);
        let s = w.preview.as_ref().unwrap();
        assert_eq!(s.bodies.len(), 3);
        let b = &s.bodies[2];
        assert!(b.is_free() && b.rho == Some(600.0) && (b.restitution - 0.2).abs() < 1e-12 && (b.temp - 353.15).abs() < 1e-9);
        assert!(b.contact_groups == 0b100 && s.bodies[0].contact_groups == 1 && !b.touches(&s.bodies[0]), "{}", b.contact_groups);
        assert!(w.errors.is_empty(), "{:?}", w.errors);
        w.body_group = 1;
        // mouvement imposé : translation et oscillation de rotation (°/s dans la ligne, rad/s dans le corps)
        use crate::simulation::multi::mp_bodies::{Dof, Motion};
        w.body_mode = BodyMode::Imposed;
        w.body_own_temp = false;
        w.body_v = [0.2, 0.0];
        w.body_osc = true;
        w.body_osc_omega = 90.0;
        w.body_period = 0.5;
        let path = [at(&w, 10, 22)];
        drag(&ctx, &mut w, &path);
        assert!(w.text.contains("\"acier\" vitesse (0.2, 0) oscillation rotation 90 période 0.5 s\n"), "{}", w.text);
        let s = w.preview.as_ref().unwrap();
        assert_eq!(s.bodies.len(), 4, "{:?}", w.errors);
        match s.bodies[3].motion {
            Motion::Imposed { v, omega, osc_v, osc_omega, period } => assert!(
                v == [0.2, 0.0] && omega == 0.0 && osc_v == [0.0, 0.0] && (osc_omega - 90f64.to_radians()).abs() < 1e-12 && period == 0.5,
                "{:?}",
                s.bodies[3].motion
            ),
            ref m => panic!("{m:?}"),
        }
        // palette sur une charnière au milieu du haut : seule la rotation compte (la vitesse réglée n'est pas écrite)
        w.body_osc = false;
        w.body_omega = -45.0;
        w.body_pivot = PivotAt::Top;
        w.shape = Shape::Rect;
        let path = [at(&w, 30, 15), at(&w, 31, 22)];
        drag(&ctx, &mut w, &path);
        assert!(w.text.contains("corps rect (0.3, 0.15) (0.32, 0.23) \"acier\" rotation -45 pivot (0.31, 0.23)\n"), "{}", w.text);
        let s = w.preview.as_ref().unwrap();
        let b = &s.bodies[4];
        assert!(b.pivot == Some([0.31, 0.23]), "{b:?}");
        assert!(matches!(b.motion, Motion::Imposed { v: [0.0, 0.0], .. }), "{:?}", b.motion);
        // corps libre aux axes bloqués : il ne fait que monter et descendre
        w.body_mode = BodyMode::Free;
        w.body_pivot = PivotAt::None;
        w.body_omega = 0.0;
        w.body_v = [0.0, 0.0];
        w.body_locked = [true, false, true];
        w.shape = Shape::Brush;
        let path = [at(&w, 34, 24)];
        drag(&ctx, &mut w, &path);
        assert!(w.text.contains("\"acier\" libre bloqué x et rotation masse volumique 600 kg/m3 rebond 0.2\n"), "{}", w.text);
        let s = w.preview.as_ref().unwrap();
        let b = &s.bodies[5];
        assert!(b.is_free() && b.dof == Dof { x: false, y: true, rot: false }, "{b:?}");
        assert!(w.errors.is_empty(), "{:?}", w.errors);
        // l'image se rend avec les corps
        for d in [MpDisplay::Phases, MpDisplay::Temperature] {
            w.display = d;
            frame(&ctx, &mut w, vec![]);
        }
    }

    #[test]
    fn a_gesture_during_an_experiment_is_done_at_once_and_recorded_as_a_dated_line() {
        let ctx = egui::Context::default();
        let mut w = window("départ scénario \"cuve vide\" grille 30 x 20 maille 1 cm\nsimuler 20 ms\npause\nsimuler 20 ms\n");
        frame(&ctx, &mut w, vec![]);
        w.start_run();
        assert!(w.running(), "{}", w.status);
        for _ in 0..400 {
            frame(&ctx, &mut w, vec![]);
            if matches!(w.runner.as_ref().unwrap().state, RunState::Paused(_)) {
                break;
            }
        }
        let t = w.runner.as_ref().unwrap().sim.time;
        assert!(matches!(w.runner.as_ref().unwrap().state, RunState::Paused(_)) && (t - 0.02).abs() < 1e-9, "t = {t}");
        // pendant la pause : de l'eau au rectangle, faite tout de suite et inscrite « à t s : … »
        w.tab = Tab::Initial;
        w.tool = CiTool::Fill;
        w.fluid = "eau".into();
        w.shape = Shape::Rect;
        let path = [at(&w, 2, 2), at(&w, 6, 4)];
        drag(&ctx, &mut w, &path);
        {
            let r = w.runner.as_ref().unwrap();
            let eau = r.sim.reg.phases.iter().position(|p| p.name == "eau").unwrap();
            let c = r.sim.idx(4, 3);
            assert!(r.sim.alpha[eau][c] > 0.99, "le geste n'a pas rempli la maille : α = {} — {}", r.sim.alpha[eau][c], w.status);
            assert!(r.log.iter().any(|l| l.contains("geste : remplir rect")), "{}", r.log.join("\n"));
        }
        let dated = format!("à {} s : remplir rect (0.02, 0.02) (0.07, 0.05) avec \"eau\" à", fmt_num(t));
        assert!(w.text.contains(&dated), "{dated}\n{}", w.text);
        // reprise jusqu'au bout ; le protocole inscrit rejoue le geste à l'heure pile
        w.toggle_pause();
        for _ in 0..400 {
            frame(&ctx, &mut w, vec![]);
            if w.runner.as_ref().unwrap().state == RunState::Finished {
                break;
            }
        }
        assert_eq!(w.runner.as_ref().unwrap().state, RunState::Finished, "{}", w.status);
        let mut replay = Runner::new(parse_all(&w.text).unwrap().remove(0), std::path::Path::new("."), None, Some(false)).unwrap();
        while matches!(replay.state, RunState::Running) {
            replay.advance(std::time::Duration::from_secs(5));
        }
        let log = replay.log.join("\n");
        assert!(log.contains(&format!("[t = {:.6} s] ligne 2 : remplir rect (0.02, 0.02) (0.07, 0.05)", t)), "{log}");
    }

    #[test]
    fn the_window_runs_a_protocol_to_the_end_with_its_measures() {
        let ctx = egui::Context::default();
        let dir = std::env::temp_dir().join(format!("fluid-sim-expwin-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut w = window(
            "départ scénario \"barrage\" grille 32 x 24 maille 1 cm\nmesurer toutes les 5 ms : stats, T en (0.05, 0.05)\nsimuler 20 ms\npause\nchauffer partout à 320 K pendant 10 ms\nsimuler 10 ms\n",
        );
        w.out_root = Some(dir.clone());
        frame(&ctx, &mut w, vec![]);
        w.start_run();
        assert!(w.running(), "{}", w.status);
        let mut paused = false;
        for _ in 0..400 {
            frame(&ctx, &mut w, vec![]);
            let st = w.runner.as_ref().unwrap().state.clone();
            if let RunState::Paused(_) = st {
                paused = true;
                // tous les modes d'affichage rendent pendant la pause
                for d in MpDisplay::ALL {
                    w.display = d;
                    frame(&ctx, &mut w, vec![]);
                }
                w.toggle_pause();
            }
            if st == RunState::Finished {
                break;
            }
        }
        let r = w.runner.as_ref().unwrap();
        assert_eq!(r.state, RunState::Finished, "{}", w.status);
        assert!(paused, "la ligne « pause » n'a pas mis l'expérience en pause");
        assert!((r.sim.time - 0.03).abs() < 1e-8);
        let t: Vec<f64> = r.rows.iter().map(|row| row[0]).collect();
        assert!(t.len() >= 4 && t[0] == 0.0 && (t.last().unwrap() - 0.03).abs() < 1e-8, "relevés : {t:?}");
        assert!(dir.join("sans_titre").join("mesures.csv").exists());
        assert!(w.status.starts_with("Terminé"), "{}", w.status);
        // retour aux conditions initiales
        w.back_to_initial();
        assert!(w.runner.is_none() && w.preview.as_ref().unwrap().time == 0.0);
    }
}
