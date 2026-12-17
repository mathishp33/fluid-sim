//! Corps rigides — solides mobiles (conception et choix : SOLID.md).
//!
//! ÉTAPES 0 À 3 (SOLID.md § 6–8) : corps rigides FIXES, à mouvement IMPOSÉ ou LIBRES (poussés par l'écoulement), posés par la
//! commande `corps` des protocoles ou l'outil « Corps » de la fenêtre d'expérience. Sans corps, le calcul est inchangé au bit près
//! (empreintes physiques des scénarios identiques).
//!
//! * Corps libres : pression et vitesse résolues ensemble dans la projection (`body_couplings`, `BodyLowRank` : masse ajoutée
//!   implicite) ; frottement sur la vitesse du mélange fluide + corps (`mixture_velocity`) ; force du fluide dans `body_force`.
//!   Bilan de volume face par face des mailles qu'un corps traverse : transport relatif (`body_attached_flux`) et fluide porté par
//!   le corps, au débit du mélange moins l'aire exacte du corps qui passe la face (`carry_fluid`) ; la projection tient la
//!   divergence du mélange fluide + corps (`body_mixture_extra`) — SOLID.md § 8.
//!
//! * La fraction de chaque maille occupée par les corps (`MultiphaseSim::body_frac`) entre dans la fermeture : Σ m/ρ + α_corps = 1
//!   (`cell_volume`, `cell_closure_g`).
//! * Poser un corps chasse le fluide de son volume (`add_body`) : une maille entièrement couverte n'en garde qu'une trace
//!   (`FLUID_TRACE`).
//! * Chaque face n'est ouverte au fluide qu'à 1 − α (de la plus couverte de ses deux mailles ; 0 si l'une est entièrement couverte :
//!   `u_open`, `v_open`). La projection (`face_velocities`, `build_stencil`) en tient compte, et la vitesse de la part couverte est
//!   celle du corps, nulle. La fermeture reste exacte autour des corps : pas de bruit de pression dans l'eau, très raide, où une erreur
//!   de volume de 1e-6 fausserait la pression de 2 kPa. La percolation, la conduction et la diffusion des espèces passent par la même
//!   ouverture ; sans cela, la trace de fluide d'une maille couverte, de capacité quasi nulle, rendait la conduction explicite
//!   instable.
//! * Ce qui reste (corps mobiles, chaleur du corps, grains, GPU) : SOLID.md § 7. Le GPU refuse les scènes avec des corps.
//!
//! * Formes convexes : disque (polygone régulier de `DISC_SIDES` côtés, de même aire que le disque : écart au cercle < 0.04 % du
//!   rayon), rectangle, polygone convexe quelconque (recentré sur son centre de masse). Corps composé (`Shape::Compound`) : union
//!   et différence de ces formes, en morceaux convexes disjoints ; chaque calcul qui demande un convexe (fraction de maille, aire
//!   balayée, partie d'un segment dans le corps, contacts) se fait morceau par morceau, et ceux du bord sur son contour.
//! * Fraction de maille : intersection exacte du polygone et du carré de la maille (découpage de Sutherland–Hodgman) ;
//!   Σ α dx² = aire du corps, sans marches d'escalier.
//! * Mouvement rigide : v(p) = V + ω × (p − G). Contraintes : axes bloqués un par un (x, y, rotation), pivot (rotation pure autour
//!   d'un point fixe), mouvement imposé ou corps fixe — `constrained_velocity` ramène la quantité de mouvement et le moment cinétique
//!   que l'écoulement donne au corps à un mouvement permis.

use serde::{Deserialize, Serialize};

/// côtés du polygone qui représente un disque
pub const DISC_SIDES: usize = 96;
/// fraction de volume de fluide gardée dans une maille entièrement couverte par un corps (le solveur suppose du fluide dans toute
/// maille non solide) ; une face dont une maille est couverte au-delà de 1 − FLUID_TRACE est fermée
pub const FLUID_TRACE: f64 = 1e-6;
/// Maille presque fermée par les corps (place de fluide 1 − α sous ce seuil) : le fluide qui n'a pas pu en sortir quand elle s'est
/// fermée passe à la voisine du côté du fluide (`carry_fluid`)
const NEARLY_CLOSED: f64 = 1e-3;

/// DIAGNOSTIC (AUDIT.md N2) : place prévue des corps sans la borne de `body_room_rate`
pub(crate) static ROOM_BOUND_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);


fn cross(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

/// a + t (b − a)
fn lerp(a: [f64; 2], b: [f64; 2], t: f64) -> [f64; 2] {
    [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
}

/// aire signée (positive dans le sens trigonométrique)
pub fn polygon_area(p: &[[f64; 2]]) -> f64 {
    let n = p.len();
    if n < 3 {
        return 0.0;
    }
    let mut s = 0.0;
    for i in 0..n {
        s += cross(p[i], p[(i + 1) % n]);
    }
    0.5 * s
}

/// (aire signée, centre de masse, moment polaire par unité de masse volumique autour de l'ORIGINE)
fn polygon_moments(p: &[[f64; 2]]) -> (f64, [f64; 2], f64) {
    let n = p.len();
    let (mut a, mut cx, mut cy, mut j) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        let (q, r) = (p[i], p[(i + 1) % n]);
        let w = cross(q, r);
        a += w;
        cx += (q[0] + r[0]) * w;
        cy += (q[1] + r[1]) * w;
        j += w * (q[0] * q[0] + q[0] * r[0] + r[0] * r[0] + q[1] * q[1] + q[1] * r[1] + r[1] * r[1]);
    }
    a *= 0.5;
    let c = if a != 0.0 { [cx / (6.0 * a), cy / (6.0 * a)] } else { [0.0, 0.0] };
    (a, c, j / 12.0)
}

/// Forme d'un corps, dans son repère propre (centre de masse à l'origine).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Shape {
    Disc { r: f64 },
    Rect { w: f64, h: f64 },
    /// polygone convexe, sens trigonométrique, centre de masse à l'origine (construit par `Shape::polygon`)
    Polygon { pts: Vec<[f64; 2]> },
    /// Corps composé (`Shape::compound`) : morceaux convexes DISJOINTS (sens trigonométrique), centre de masse à l'origine, et les
    /// côtés de son bord, orientés la matière à gauche (normale sortante à droite), sans les parties communes à deux morceaux.
    Compound { pieces: Vec<Vec<[f64; 2]>>, outline: Vec<[[f64; 2]; 2]> },
}

impl Shape {
    /// Polygone convexe quelconque : vérifié (au moins 3 sommets, convexe, non dégénéré), remis dans le sens trigonométrique et
    /// recentré sur son centre de masse. Retourne aussi la position de ce centre dans le repère des sommets donnés.
    pub fn polygon(pts: &[[f64; 2]]) -> Result<(Shape, [f64; 2]), String> {
        if pts.len() < 3 {
            return Err("un polygone a au moins 3 sommets".into());
        }
        let mut v: Vec<[f64; 2]> = pts.to_vec();
        if polygon_area(&v) < 0.0 {
            v.reverse();
        }
        let n = v.len();
        let scale = v.iter().fold(0.0f64, |m, p| m.max(p[0].abs()).max(p[1].abs())).max(1e-300);
        for i in 0..n {
            let (a, b, c) = (v[i], v[(i + 1) % n], v[(i + 2) % n]);
            if sub(b, a) == [0.0, 0.0] {
                return Err("deux sommets confondus".into());
            }
            if cross(sub(b, a), sub(c, b)) < -1e-12 * scale * scale {
                return Err("polygone non convexe (un corps de forme quelconque se découpera en morceaux convexes, plus tard)".into());
            }
        }
        let (a, g, _) = polygon_moments(&v);
        if !(a > 1e-24 * scale * scale) {
            return Err("polygone d'aire nulle".into());
        }
        Ok((Shape::Polygon { pts: v.iter().map(|p| sub(*p, g)).collect() }, g))
    }

    /// Corps composé de polygones convexes (repère du domaine, dans un sens ou dans l'autre) ajoutés (true) ou retirés (false) dans
    /// l'ordre : chaque ajout moins les morceaux déjà là, chaque retrait ôté de tous les morceaux (`convex_difference`) — les
    /// morceaux restent convexes et disjoints, l'aire, le centre et l'inertie sont leurs sommes exactes. Deux morceaux dont l'union
    /// est convexe sont fondus (`merge_convex_pieces`) ; un seul morceau donne un `Polygon`. Recentré sur son centre de masse, dont
    /// la position est retournée aussi.
    pub fn compound(ops: &[(bool, Vec<[f64; 2]>)]) -> Result<(Shape, [f64; 2]), String> {
        let scale = ops.iter().flat_map(|(_, p)| p.iter()).fold(0.0f64, |m, p| m.max(p[0].abs()).max(p[1].abs())).max(1e-300);
        let tiny = 1e-12 * scale * scale;
        let mut pieces: Vec<Vec<[f64; 2]>> = vec![];
        for (add, p) in ops {
            let mut p = clean_polygon(p, 1e-12 * scale);
            if polygon_area(&p) < 0.0 {
                p.reverse();
            }
            if *add {
                let mut frag = vec![p];
                for q in &pieces {
                    frag = frag.iter().flat_map(|f| convex_difference(f, q, tiny, scale)).collect();
                }
                pieces.extend(frag);
            } else {
                pieces = pieces.iter().flat_map(|f| convex_difference(f, &p, tiny, scale)).collect();
            }
        }
        merge_convex_pieces(&mut pieces, tiny, scale);
        let (mut a, mut gx, mut gy) = (0.0, 0.0, 0.0);
        for p in &pieces {
            let (ai, ci, _) = polygon_moments(p);
            a += ai;
            gx += ai * ci[0];
            gy += ai * ci[1];
        }
        if !(a > 1e3 * tiny) {
            return Err("corps composé vide : ce qui est retiré couvre tout ce qui est ajouté".into());
        }
        let g = [gx / a, gy / a];
        let pieces: Vec<Vec<[f64; 2]>> = pieces.iter().map(|p| p.iter().map(|q| sub(*q, g)).collect()).collect();
        if pieces.len() == 1 {
            return Ok((Shape::Polygon { pts: pieces[0].clone() }, g));
        }
        let outline = compound_outline(&pieces, scale);
        Ok((Shape::Compound { pieces, outline }, g))
    }

    /// Côtés du bord de la forme, dans son repère : (p, q) avec la matière à gauche de p → q.
    pub fn local_outline(&self) -> Vec<[[f64; 2]; 2]> {
        match self {
            Shape::Compound { outline, .. } => outline.clone(),
            _ => polygon_edges(&self.local_vertices()),
        }
    }

    /// Sommets dans le repère du corps, sens trigonométrique (disque : polygone régulier de même aire). Corps composé : les sommets
    /// de tous ses morceaux, à la suite (pour une boîte englobante ou un rayon : ce n'est pas un polygone).
    pub fn local_vertices(&self) -> Vec<[f64; 2]> {
        match self {
            Shape::Disc { r } => {
                let n = DISC_SIDES as f64;
                let k = 2.0 * std::f64::consts::PI / n;
                // rayon du polygone régulier dont l'aire (n/2) R² sin(2π/n) vaut π r²
                let rr = r * (2.0 * std::f64::consts::PI / (n * k.sin())).sqrt();
                (0..DISC_SIDES).map(|i| [rr * (k * i as f64).cos(), rr * (k * i as f64).sin()]).collect()
            }
            Shape::Rect { w, h } => vec![[-0.5 * w, -0.5 * h], [0.5 * w, -0.5 * h], [0.5 * w, 0.5 * h], [-0.5 * w, 0.5 * h]],
            Shape::Polygon { pts } => pts.clone(),
            Shape::Compound { pieces, .. } => pieces.concat(),
        }
    }

    pub fn area(&self) -> f64 {
        match self {
            Shape::Disc { r } => std::f64::consts::PI * r * r,
            Shape::Rect { w, h } => w * h,
            Shape::Polygon { pts } => polygon_area(pts),
            Shape::Compound { pieces, .. } => pieces.iter().map(|p| polygon_area(p)).sum(),
        }
    }

    /// Moment d'inertie polaire de la forme autour de son centre de masse, par unité de masse volumique (m⁴) : I = ρ·J.
    pub fn polar_moment(&self) -> f64 {
        match self {
            Shape::Disc { r } => 0.5 * std::f64::consts::PI * r.powi(4),
            Shape::Rect { w, h } => w * h * (w * w + h * h) / 12.0,
            Shape::Polygon { pts } => {
                let (a, c, j) = polygon_moments(pts);
                j - a * (c[0] * c[0] + c[1] * c[1])
            }
            // (centre de masse à l'origine : somme des moments des morceaux autour de l'origine)
            Shape::Compound { pieces, .. } => pieces.iter().map(|p| polygon_moments(p).2).sum(),
        }
    }

    /// distance maximale d'un point de la forme à son centre de masse
    pub fn radius(&self) -> f64 {
        self.local_vertices().iter().map(|p| p[0].hypot(p[1])).fold(0.0, f64::max)
    }
}

/// Degrés de liberté : true = libre.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Dof {
    pub x: bool,
    pub y: bool,
    pub rot: bool,
}

impl Dof {
    pub const FREE: Dof = Dof { x: true, y: true, rot: true };
}

/// Mode de mouvement d'un corps.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Motion {
    /// couplé à l'écoulement (dans les limites de `dof` et du pivot)
    Free,
    Fixed,
    /// Mouvement imposé : le corps pousse le fluide, le fluide ne le pousse pas. Vitesse V(t) = v + osc_v sin(2πt/period) et rotation
    /// ω(t) = omega + osc_omega sin(2πt/period) (sans oscillation si period ≤ 0) ; sur un pivot, seule la rotation compte.
    Imposed { v: [f64; 2], omega: f64, osc_v: [f64; 2], osc_omega: f64, period: f64 },
    /// Mouvement imposé par des formules (protocoles) : le corps pousse le fluide comme ci-dessus.
    Law(Box<MotionLaw>),
    /// Mené par un mécanisme (vilebrequin, mp_mechanism.rs) : pose et vitesses posées par lui à chaque pas ; le corps pousse le
    /// fluide comme un corps à mouvement imposé.
    Driven,
}

/// Variables des formules de mouvement et de force : temps (s), centre du corps (m), sa vitesse (m/s), son accélération sur le
/// dernier pas (m/s²), son angle (°) et sa rotation (°/s), sa position de départ (m).
pub const LAW_VARS: [&str; 11] = ["t", "x", "y", "vx", "vy", "ax", "ay", "angle", "rotation", "x0", "y0"];

/// Loi de translation d'un corps à mouvement imposé (formules en `LAW_VARS`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum LinLaw {
    /// position du centre (m)
    Position([String; 2]),
    /// vitesse (m/s)
    Velocity([String; 2]),
    /// accélération (m/s²), depuis la vitesse de départ du corps
    Acceleration([String; 2]),
}

/// Loi de rotation d'un corps à mouvement imposé (formules en `LAW_VARS`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RotLaw {
    /// angle (°)
    Angle(String),
    /// rotation (°/s)
    Rate(String),
}

/// Mouvement imposé par des formules : translation et rotation, chacune à une loi ou, sans loi, à vitesse constante (`v`, `omega`
/// rad/s) ; `start` : position de départ (x0, y0 des formules). Sur un pivot, seule la rotation compte.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MotionLaw {
    pub lin: Option<LinLaw>,
    pub v: [f64; 2],
    pub rot: Option<RotLaw>,
    pub omega: f64,
    pub start: [f64; 2],
}

/// Force (N/m) et couple (N, autour du centre de masse) ajoutés à un corps libre, en formules de `LAW_VARS` : ressort, moteur, frein…
/// Explicites (évalués au début du pas), avec la pesanteur et les contacts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ForceLaw {
    pub force: Option<[String; 2]>,
    pub torque: Option<String>,
    pub start: [f64; 2],
}

/// valeur d'une formule de `LAW_VARS` (NaN si elle ne se lit pas : elle a été vérifiée à la lecture du protocole)
fn law(f: &str, v: &[f64; 11]) -> f64 {
    super::mp_fields::Formula::parse_vars(f, &LAW_VARS).map_or(f64::NAN, |e| e.eval_vars(v))
}

impl Motion {
    /// vitesse et rotation constantes
    pub fn imposed(v: [f64; 2], omega: f64) -> Motion {
        Motion::Imposed { v, omega, osc_v: [0.0, 0.0], osc_omega: 0.0, period: 0.0 }
    }
}

/// Corps rigide.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RigidBody {
    pub shape: Shape,
    /// matériau (indice dans `reg.solids`) : ρ, cp, k, couleur
    pub material: usize,
    /// centre de masse (m) et orientation (rad)
    pub pos: [f64; 2],
    pub angle: f64,
    /// vitesse du centre de masse (m/s) et vitesse de rotation (rad/s, sens trigonométrique)
    pub vel: [f64; 2],
    pub omega: f64,
    /// accélération du centre sur le dernier pas (m/s² ; variables ax, ay des formules) et vitesse de la fin du pas précédent
    pub acc: [f64; 2],
    pub last_vel: [f64; 2],
    /// corps libre : accélération (Vx, Vy, ω) que la dernière projection lui a donnée, a_n = (V^{n+1} − V^n)/h_n, prise à sa position
    /// de fin de pas, et h_n (None avant la première projection) ; `kick_start` : la demi-poussée de départ, à faire. Le pas suivant
    /// les complète avant d'avancer le corps (saute-mouton à pas variable, `move_bodies`)
    #[serde(default)]
    pub kick: [f64; 3],
    #[serde(default)]
    pub kick_dt: Option<f64>,
    #[serde(default)]
    pub kick_start: Option<KickStart>,
    pub dof: Dof,
    /// point fixe autour duquel le corps tourne (charnière d'un clapet)
    pub pivot: Option<[f64; 2]>,
    pub motion: Motion,
    /// une température par corps (étape 5)
    pub temp: f64,
    /// force et couple ajoutés à un corps libre (formules)
    pub force_law: Option<Box<ForceLaw>>,
    /// masse volumique propre du corps (kg/m³), à la place de celle de son matériau (bouchon, flotteur, corps de densité donnée)
    pub rho: Option<f64>,
    /// contacts (mp_contacts.rs) : coefficient de restitution normal et coefficient de frottement de Coulomb
    pub restitution: f64,
    pub friction: f64,
    /// nom donné par le protocole (`corps … nom "X"`), vide sinon ; les pièces d'un vilebrequin nommé « X » s'appellent « X.manivelle »,
    /// « X.bielle » et « X.piston »
    pub name: String,
    /// groupes de contact (bit g − 1 pour le groupe g, de 1 à MAX_CONTACT_GROUP) : deux corps ne se touchent que s'ils ont un groupe
    /// en commun, et se traversent sinon (pièces de plans différents d'un mécanisme, qui se croisent en 2D) ; les bords du domaine et
    /// les solides, toujours. Le groupe 1 par défaut
    pub contact_groups: u32,
}

/// Départ du saute-mouton d'un corps libre (`move_bodies`) : le premier pas l'a avancé à sa vitesse de départ, sans la demi-poussée
/// ½ h_0 a_0 de Störmer–Verlet, a_0 étant inconnue avant la première projection.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct KickStart {
    /// a_1 après la première projection, puis a_0 = minmod(a_1, a_2) après la seconde (`ready`)
    pub a: [f64; 3],
    /// h_0, et le temps pendant lequel le corps a avancé sans la demi-poussée : h_0 + h_1 une fois `ready`
    pub h0: f64,
    pub lag: f64,
    pub ready: bool,
}

/// coefficient de restitution d'un corps, sauf mention
pub const DEFAULT_RESTITUTION: f64 = 0.5;
/// coefficient de frottement d'un corps contre une paroi ou un autre corps, sauf mention
pub const DEFAULT_FRICTION: f64 = 0.3;
/// groupes de contact d'un corps, sauf mention : le groupe 1
pub const DEFAULT_CONTACT_GROUPS: u32 = 1;
/// plus grand numéro de groupe de contact
pub const MAX_CONTACT_GROUP: u32 = 32;

/// Groupes de contact d'un masque, pour les messages : « 2 », « 1 et 3 », « 1, 2 et 5 ».
pub fn contact_groups_text(mask: u32) -> String {
    let g: Vec<String> = (0..MAX_CONTACT_GROUP).filter(|b| (mask >> b) & 1 == 1).map(|b| (b + 1).to_string()).collect();
    match g.len() {
        0 => "aucun".into(),
        1 => g[0].clone(),
        n => format!("{} et {}", g[..n - 1].join(", "), g[n - 1]),
    }
}

impl RigidBody {
    pub fn new(shape: Shape, material: usize, pos: [f64; 2], temp: f64) -> RigidBody {
        RigidBody {
            shape,
            material,
            pos,
            angle: 0.0,
            vel: [0.0, 0.0],
            omega: 0.0,
            acc: [0.0, 0.0],
            last_vel: [0.0, 0.0],
            kick: [0.0; 3],
            kick_dt: None,
            kick_start: None,
            dof: Dof::FREE,
            pivot: None,
            motion: Motion::Free,
            temp,
            force_law: None,
            rho: None,
            restitution: DEFAULT_RESTITUTION,
            friction: DEFAULT_FRICTION,
            name: String::new(),
            contact_groups: DEFAULT_CONTACT_GROUPS,
        }
    }

    /// masse volumique du corps : la sienne, sinon celle de son matériau `material_rho`
    pub fn density(&self, material_rho: f64) -> f64 {
        self.rho.unwrap_or(material_rho)
    }

    /// corps libre, poussé par l'écoulement ?
    /// Vitesse (vx, vy, ω) à l'instant de la position, pour les relevés. Corps libre (saute-mouton, `move_bodies`) : `vel` est la
    /// vitesse de dérive du pas qui vient, V^{n+1} = V^n + h_n a_n ; la vitesse à l'instant t^{n+1} est la moyenne des deux dérives
    /// qui l'entourent, V^{n+1} − ½ h_n a_n (relevée telle quelle, elle avait ½ a dt d'avance : 0.2 % de la vitesse d'une chute
    /// libre à 0.2 s, pas de 0.8 ms). Autres corps : `vel`.
    pub fn synced_velocity(&self) -> [f64; 3] {
        match self.kick_dt {
            Some(h) if self.is_free() => {
                [self.vel[0] - 0.5 * h * self.kick[0], self.vel[1] - 0.5 * h * self.kick[1], self.omega - 0.5 * h * self.kick[2]]
            }
            _ => [self.vel[0], self.vel[1], self.omega],
        }
    }

    pub fn is_free(&self) -> bool {
        matches!(self.motion, Motion::Free)
    }

    /// corps qui bouge (mouvement imposé ou libre) ?
    pub fn is_moving(&self) -> bool {
        !matches!(self.motion, Motion::Fixed)
    }

    /// ce corps et `other` se touchent-ils (un groupe de contact en commun) ? Sinon ils se traversent.
    #[inline]
    pub fn touches(&self, other: &RigidBody) -> bool {
        self.contact_groups & other.contact_groups != 0
    }

    /// Mouvements permis d'un corps libre, en coordonnées (Vx, Vy, ω) autour du centre de masse : colonnes d'une base (axes non
    /// bloqués ; sur un pivot q, la seule rotation autour de q : (−(G − q)y, (G − q)x, 1)).
    pub fn motion_basis(&self) -> Vec<[f64; 3]> {
        match self.pivot {
            Some(q) => {
                if self.dof.rot {
                    let r = sub(self.pos, q);
                    vec![[-r[1], r[0], 1.0]]
                } else {
                    vec![]
                }
            }
            None => {
                let mut b = vec![];
                if self.dof.x {
                    b.push([1.0, 0.0, 0.0]);
                }
                if self.dof.y {
                    b.push([0.0, 1.0, 0.0]);
                }
                if self.dof.rot {
                    b.push([0.0, 0.0, 1.0]);
                }
                b
            }
        }
    }

    /// Sommets dans le repère du domaine (corps composé : ceux de tous ses morceaux, `Shape::local_vertices`).
    pub fn world_vertices(&self) -> Vec<[f64; 2]> {
        self.shape.local_vertices().iter().map(|p| self.to_world(*p)).collect()
    }

    /// point du repère du corps dans le repère du domaine
    fn to_world(&self, p: [f64; 2]) -> [f64; 2] {
        let (s, c) = self.angle.sin_cos();
        [self.pos[0] + c * p[0] - s * p[1], self.pos[1] + s * p[0] + c * p[1]]
    }

    /// Morceaux convexes dans le repère du domaine (un seul, sauf pour un corps composé).
    pub fn world_pieces(&self) -> Vec<Vec<[f64; 2]>> {
        match &self.shape {
            Shape::Compound { pieces, .. } => pieces.iter().map(|p| p.iter().map(|q| self.to_world(*q)).collect()).collect(),
            _ => vec![self.world_vertices()],
        }
    }

    /// Côtés du bord dans le repère du domaine (`Shape::local_outline`).
    pub fn world_outline(&self) -> Vec<[[f64; 2]; 2]> {
        self.shape.local_outline().iter().map(|e| [self.to_world(e[0]), self.to_world(e[1])]).collect()
    }

    /// Contour à tracer : lignes brisées des côtés du bord qui se suivent (une seule, fermée — dernier point = premier —, pour un
    /// corps simple).
    pub fn outline_lines(&self) -> Vec<Vec<[f64; 2]>> {
        let mut out: Vec<Vec<[f64; 2]>> = vec![];
        for [p, q] in self.world_outline() {
            match out.last_mut() {
                Some(l) if l.last().is_some_and(|e| (e[0] - p[0]).hypot(e[1] - p[1]) <= 1e-12 * (1.0 + p[0].abs() + p[1].abs())) => l.push(q),
                _ => out.push(vec![p, q]),
            }
        }
        out
    }

    pub fn mass(&self, rho: f64) -> f64 {
        rho * self.shape.area()
    }

    /// moment d'inertie autour du centre de masse
    pub fn inertia(&self, rho: f64) -> f64 {
        rho * self.shape.polar_moment()
    }

    /// vitesse du point p du corps
    pub fn velocity_at(&self, p: [f64; 2]) -> [f64; 2] {
        let r = sub(p, self.pos);
        [self.vel[0] - self.omega * r[1], self.vel[1] + self.omega * r[0]]
    }

    /// Mouvement permis à partir de la quantité de mouvement `p` et du moment cinétique `l` (autour du centre de masse) que
    /// l'écoulement donne au corps, de masse `m` et d'inertie `i` :
    /// * libre : V = P/M, ω = L/I, composantes bloquées mises à zéro (l'énergie cinétique est diagonale en (Vx, Vy, ω) autour du
    ///   centre de masse : c'est le mouvement permis le plus proche) ;
    /// * pivot q : rotation pure autour de q, ω = L_q / I_q avec L_q = L + (G − q) × P et I_q = I + M |G − q|² (Huygens) ;
    ///   rotation bloquée sur un pivot = corps fixe ;
    /// * imposé : la loi ; fixe : rien.
    pub fn constrained_velocity(&self, m: f64, i: f64, p: [f64; 2], l: f64) -> ([f64; 2], f64) {
        match self.motion {
            Motion::Fixed => ([0.0, 0.0], 0.0),
            Motion::Imposed { .. } | Motion::Law(_) | Motion::Driven => (self.vel, self.omega),
            Motion::Free => match self.pivot {
                Some(q) => {
                    let r = sub(self.pos, q);
                    let lq = l + cross(r, p);
                    let iq = i + m * (r[0] * r[0] + r[1] * r[1]);
                    let w = if self.dof.rot && iq > 0.0 { lq / iq } else { 0.0 };
                    ([-w * r[1], w * r[0]], w)
                }
                None => (
                    [if self.dof.x && m > 0.0 { p[0] / m } else { 0.0 }, if self.dof.y && m > 0.0 { p[1] / m } else { 0.0 }],
                    if self.dof.rot && i > 0.0 { l / i } else { 0.0 },
                ),
            },
        }
    }

    /// Avance la position de dt avec (vel, omega) ; autour d'un pivot, rotation exacte (la distance au pivot est gardée).
    pub fn advance(&mut self, dt: f64) {
        let a = self.omega * dt;
        self.displace(self.vel[0] * dt, self.vel[1] * dt, a);
    }

    /// translation (dx, dy) puis rotation da autour du centre de masse ; sur un pivot, rotation da autour du pivot seulement
    pub(crate) fn displace(&mut self, dx: f64, dy: f64, da: f64) {
        match self.pivot {
            Some(q) => {
                let r = sub(self.pos, q);
                let (s, c) = da.sin_cos();
                self.pos = [q[0] + c * r[0] - s * r[1], q[1] + s * r[0] + c * r[1]];
            }
            None => {
                self.pos[0] += dx;
                self.pos[1] += dy;
            }
        }
        self.angle += da;
    }

    /// corps dont le mouvement est imposé ?
    pub fn is_imposed(&self) -> bool {
        matches!(self.motion, Motion::Imposed { .. } | Motion::Law(_) | Motion::Driven)
    }

    /// variables des formules de mouvement à l'instant t, pour l'état (pos, vel, acc, angle, omega)
    fn law_vars(t: f64, pos: [f64; 2], vel: [f64; 2], acc: [f64; 2], angle: f64, omega: f64, start: [f64; 2]) -> [f64; 11] {
        [t, pos[0], pos[1], vel[0], vel[1], acc[0], acc[1], angle.to_degrees(), omega.to_degrees(), start[0], start[1]]
    }

    /// force (N/m) et couple (N) de la loi d'un corps libre à l'instant t
    pub fn law_force(&self, t: f64) -> [f64; 3] {
        let Some(fl) = &self.force_law else { return [0.0; 3] };
        let v = Self::law_vars(t, self.pos, self.vel, self.acc, self.angle, self.omega, fl.start);
        let f = fl.force.as_ref().map_or([0.0, 0.0], |f| [law(&f[0], &v), law(&f[1], &v)]);
        [f[0], f[1], fl.torque.as_ref().map_or(0.0, |c| law(c, &v))]
    }

    /// vitesse et rotation de la loi `l` à l'instant t pour l'état (pos, vel, angle, omega) : dérivée (centrée) d'une position ou
    /// d'un angle imposés, formule d'une vitesse, ou vitesse portée par l'état (accélération imposée)
    fn law_rates(l: &MotionLaw, t: f64, pos: [f64; 2], vel: [f64; 2], acc: [f64; 2], angle: f64, omega: f64) -> ([f64; 2], f64) {
        let v = Self::law_vars(t, pos, vel, acc, angle, omega, l.start);
        let h = 1e-6 * t.abs().max(1e-3);
        let at = |tt: f64| Self::law_vars(tt, pos, vel, acc, angle, omega, l.start);
        let lin = match &l.lin {
            None => l.v,
            Some(LinLaw::Position(f)) => {
                let (a, b) = (at(t + h), at(t - h));
                [(law(&f[0], &a) - law(&f[0], &b)) / (2.0 * h), (law(&f[1], &a) - law(&f[1], &b)) / (2.0 * h)]
            }
            Some(LinLaw::Velocity(f)) => [law(&f[0], &v), law(&f[1], &v)],
            Some(LinLaw::Acceleration(_)) => vel,
        };
        let w = match &l.rot {
            None => l.omega,
            Some(RotLaw::Angle(f)) => (law(f, &at(t + h)) - law(f, &at(t - h))).to_radians() / (2.0 * h),
            Some(RotLaw::Rate(f)) => law(f, &v).to_radians(),
        };
        (lin, w)
    }

    /// Vitesse du centre de masse et rotation imposées à l'instant t (sur un pivot : la vitesse du centre est ω × (G − pivot)).
    pub fn rates(&self, t: f64) -> ([f64; 2], f64) {
        match &self.motion {
            Motion::Fixed => ([0.0, 0.0], 0.0),
            Motion::Free | Motion::Driven => (self.vel, self.omega),
            Motion::Law(l) => {
                let (lin, w) = Self::law_rates(l, t, self.pos, self.vel, self.acc, self.angle, self.omega);
                match self.pivot {
                    Some(q) => {
                        let r = sub(self.pos, q);
                        ([-w * r[1], w * r[0]], w)
                    }
                    None => (lin, w),
                }
            }
            Motion::Imposed { v, omega, osc_v, osc_omega, period } => {
                let s = if *period > 0.0 { (2.0 * std::f64::consts::PI * t / period).sin() } else { 0.0 };
                let w = omega + osc_omega * s;
                match self.pivot {
                    Some(q) => {
                        let r = sub(self.pos, q);
                        ([-w * r[1], w * r[0]], w)
                    }
                    None => ([v[0] + osc_v[0] * s, v[1] + osc_v[1] * s], w),
                }
            }
        }
    }

    /// Mouvement imposé de t0 à t1 : intégrale EXACTE de la loi (la partie sinusoïdale revient pile à son point de départ à chaque
    /// période, quel que soit le pas) ; vitesses mises à celles de t1.
    pub fn move_imposed(&mut self, t0: f64, t1: f64) {
        if let Motion::Law(l) = self.motion.clone() {
            self.move_law(&l, t0, t1);
            return;
        }
        let Motion::Imposed { v, omega, osc_v, osc_omega, period } = self.motion.clone() else { return };
        let dt = t1 - t0;
        // ∫ sin(2πt/P) dt = P/(2π) (cos(2π t0/P) − cos(2π t1/P))
        let k = if period > 0.0 {
            let w = 2.0 * std::f64::consts::PI / period;
            ((w * t0).cos() - (w * t1).cos()) / w
        } else {
            0.0
        };
        self.displace(v[0] * dt + osc_v[0] * k, v[1] * dt + osc_v[1] * k, omega * dt + osc_omega * k);
        let (vv, w) = self.rates(t1);
        self.vel = vv;
        self.omega = w;
    }
}

impl RigidBody {
    /// Mouvement en formules de t0 à t1 : position et angle imposés posés à leur valeur de t1 (exacts) ; vitesse ou rotation imposées
    /// et accélération imposée intégrées sur le pas (Runge–Kutta d'ordre 4, l'état étant (x, y, vx, vy, angle, rotation)) ; vitesses
    /// mises à celles de t1. Sur un pivot, seule la rotation compte, et le centre tourne autour du pivot.
    fn move_law(&mut self, l: &MotionLaw, t0: f64, t1: f64) {
        let dt = t1 - t0;
        let acc0 = self.acc;
        // dérivée de l'état s = (x, y, vx, vy, θ, ω) (rad, rad/s) : lois intégrées seulement (les imposées en valeur sont posées après)
        let deriv = |t: f64, s: &[f64; 6]| -> [f64; 6] {
            let (pos, vel) = ([s[0], s[1]], [s[2], s[3]]);
            let v = Self::law_vars(t, pos, vel, acc0, s[4], s[5], l.start);
            let (dx, dv) = match &l.lin {
                None => (l.v, [0.0, 0.0]),
                Some(LinLaw::Position(_)) => ([0.0, 0.0], [0.0, 0.0]),
                Some(LinLaw::Velocity(f)) => ([law(&f[0], &v), law(&f[1], &v)], [0.0, 0.0]),
                Some(LinLaw::Acceleration(f)) => (vel, [law(&f[0], &v), law(&f[1], &v)]),
            };
            let da = match &l.rot {
                None => l.omega,
                Some(RotLaw::Angle(_)) => 0.0,
                Some(RotLaw::Rate(f)) => law(f, &v).to_radians(),
            };
            [dx[0], dx[1], dv[0], dv[1], da, 0.0]
        };
        let s0 = [self.pos[0], self.pos[1], self.vel[0], self.vel[1], self.angle, self.omega];
        let add = |a: &[f64; 6], k: &[f64; 6], h: f64| -> [f64; 6] { std::array::from_fn(|i| a[i] + h * k[i]) };
        let k1 = deriv(t0, &s0);
        let k2 = deriv(t0 + 0.5 * dt, &add(&s0, &k1, 0.5 * dt));
        let k3 = deriv(t0 + 0.5 * dt, &add(&s0, &k2, 0.5 * dt));
        let k4 = deriv(t1, &add(&s0, &k3, dt));
        let mut s1: [f64; 6] = std::array::from_fn(|i| s0[i] + dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
        // positions et angle imposés en valeur, à t1 (variables : l'état intégré)
        let v1 = Self::law_vars(t1, [s1[0], s1[1]], [s1[2], s1[3]], acc0, s1[4], s1[5], l.start);
        if let Some(LinLaw::Position(f)) = &l.lin {
            s1[0] = law(&f[0], &v1);
            s1[1] = law(&f[1], &v1);
        }
        if let Some(RotLaw::Angle(f)) = &l.rot {
            s1[4] = law(f, &v1).to_radians();
        }
        match self.pivot {
            Some(_) => self.displace(0.0, 0.0, s1[4] - self.angle),
            None => {
                self.pos = [s1[0], s1[1]];
                self.angle = s1[4];
            }
        }
        if let Some(LinLaw::Acceleration(_)) = &l.lin {
            self.vel = [s1[2], s1[3]];
        }
        let (vv, w) = self.rates(t1);
        self.vel = vv;
        self.omega = w;
    }
}

/// côtés p → q d'un polygone, dans l'ordre de ses sommets
fn polygon_edges(p: &[[f64; 2]]) -> Vec<[[f64; 2]; 2]> {
    (0..p.len()).map(|i| [p[i], p[(i + 1) % p.len()]]).collect()
}

/// Polygone sans sommets confondus (à `tol` près) ni sommets alignés avec leurs voisins (côtés de longueur ≥ tol, écart à la
/// droite ≤ tol) : ce que laisse un découpage dont des sommets tombent sur la droite de coupe.
fn clean_polygon(p: &[[f64; 2]], tol: f64) -> Vec<[f64; 2]> {
    let mut v: Vec<[f64; 2]> = vec![];
    for &q in p {
        if v.last().map_or(true, |l| (q[0] - l[0]).hypot(q[1] - l[1]) > tol) {
            v.push(q);
        }
    }
    while v.len() > 1 && (v[0][0] - v[v.len() - 1][0]).hypot(v[0][1] - v[v.len() - 1][1]) <= tol {
        v.pop();
    }
    loop {
        let n = v.len();
        if n < 3 {
            return v;
        }
        let k = (0..n).find(|&i| {
            let (a, b, c) = (v[(i + n - 1) % n], v[i], v[(i + 1) % n]);
            let d = sub(c, a);
            let len = d[0].hypot(d[1]);
            len <= tol || (cross(d, sub(b, a)) / len).abs() <= tol
        });
        match k {
            Some(i) => {
                v.remove(i);
            }
            None => return v,
        }
    }
}

/// partie du polygone convexe `poly` à gauche de la droite a → b (Sutherland–Hodgman sur un demi-plan)
fn clip_half(poly: &[[f64; 2]], a: [f64; 2], b: [f64; 2]) -> Vec<[f64; 2]> {
    let d = sub(b, a);
    let side = |p: [f64; 2]| cross(d, sub(p, a));
    let mut out = Vec::with_capacity(poly.len() + 1);
    for k in 0..poly.len() {
        let (p, q) = (poly[k], poly[(k + 1) % poly.len()]);
        let (sp, sq) = (side(p), side(q));
        if sp >= 0.0 {
            out.push(p);
        }
        if (sp >= 0.0) != (sq >= 0.0) {
            let t = sp / (sp - sq);
            out.push(lerp(p, q, t));
        }
    }
    out
}

/// A \ B pour deux polygones convexes (sens trigonométrique) : morceaux convexes disjoints. Pour chaque côté de B, ce qui reste
/// de A du côté extérieur de ce côté est un morceau, et le reste est réduit à son côté intérieur ; ce qui reste à la fin est
/// A ∩ B. Morceaux d'aire ≤ `tiny` écartés ; `scale` : taille des coordonnées (tolérance des sommets alignés).
fn convex_difference(a: &[[f64; 2]], b: &[[f64; 2]], tiny: f64, scale: f64) -> Vec<Vec<[f64; 2]>> {
    let (ba, bb) = (bbox_of(a.iter().copied()), bbox_of(b.iter().copied()));
    if ba[2] <= bb[0] || ba[0] >= bb[2] || ba[3] <= bb[1] || ba[1] >= bb[3] || polygon_area(&clip_convex(a, b)).abs() <= tiny {
        return vec![a.to_vec()];
    }
    let mut out = vec![];
    let mut rest = a.to_vec();
    let n = b.len();
    for e in 0..n {
        let (p, q) = (b[e], b[(e + 1) % n]);
        let outside = clean_polygon(&clip_half(&rest, q, p), 1e-12 * scale);
        if polygon_area(&outside) > tiny {
            out.push(outside);
        }
        rest = clean_polygon(&clip_half(&rest, p, q), 1e-12 * scale);
        if polygon_area(&rest) <= tiny {
            break;
        }
    }
    out
}

/// enveloppe convexe de points (chaîne monotone d'Andrew), sens trigonométrique, sans sommets alignés
fn convex_hull(pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut p = pts.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    let mut h: Vec<[f64; 2]> = Vec::with_capacity(2 * p.len());
    for pass in 0..2 {
        let start = h.len();
        let it: Box<dyn Iterator<Item = &[f64; 2]>> = if pass == 0 { Box::new(p.iter()) } else { Box::new(p.iter().rev()) };
        for &q in it {
            while h.len() >= start + 2 && cross(sub(h[h.len() - 1], h[h.len() - 2]), sub(q, h[h.len() - 2])) <= 0.0 {
                h.pop();
            }
            h.push(q);
        }
        h.pop();
    }
    h
}

/// Fond deux à deux les morceaux convexes disjoints dont l'union est convexe (son enveloppe n'a pas plus d'aire qu'eux deux, à
/// 1e-9 près) : moins de morceaux pour les fractions de maille et les contacts.
fn merge_convex_pieces(pieces: &mut Vec<Vec<[f64; 2]>>, tiny: f64, scale: f64) {
    loop {
        let bbs: Vec<[f64; 4]> = pieces.iter().map(|p| bbox_of(p.iter().copied())).collect();
        let tol = 1e-9 * scale;
        let mut merged = None;
        'outer: for i in 0..pieces.len() {
            for j in i + 1..pieces.len() {
                let (a, b) = (bbs[i], bbs[j]);
                if a[0] > b[2] + tol || b[0] > a[2] + tol || a[1] > b[3] + tol || b[1] > a[3] + tol {
                    continue;
                }
                let sum = polygon_area(&pieces[i]) + polygon_area(&pieces[j]);
                let hull = convex_hull(&[pieces[i].clone(), pieces[j].clone()].concat());
                if polygon_area(&hull) <= sum * (1.0 + 1e-9) + tiny {
                    merged = Some((i, j, clean_polygon(&hull, 1e-12 * scale)));
                    break 'outer;
                }
            }
        }
        match merged {
            Some((i, j, h)) => {
                pieces[i] = h;
                pieces.swap_remove(j);
            }
            None => return,
        }
    }
}

/// Côtés du bord de l'union de morceaux convexes disjoints (sens trigonométrique) : les côtés des morceaux, coupés aux sommets
/// des autres morceaux posés dessus, sans les parties communes à deux morceaux (le point juste dehors d'une partie, à 1e-8 de la
/// taille des coordonnées `scale`, est dans un autre morceau). Une partie commune a deux côtés opposés : les garder ne changerait
/// pas la force d'une pression continue, mais les mailles sous le corps n'en ont pas.
fn compound_outline(pieces: &[Vec<[f64; 2]>], scale: f64) -> Vec<[[f64; 2]; 2]> {
    let (on, off) = (1e-9 * scale, 1e-8 * scale);
    let mut out = vec![];
    for (i, p) in pieces.iter().enumerate() {
        for [a, b] in polygon_edges(p) {
            let d = sub(b, a);
            let len = d[0].hypot(d[1]);
            if len <= 0.0 {
                continue;
            }
            let nrm = [d[1] / len, -d[0] / len];
            let mut ts = vec![0.0, 1.0];
            for (j, q) in pieces.iter().enumerate() {
                if j != i {
                    for v in q {
                        let w = sub(*v, a);
                        let t = dot(w, d) / (len * len);
                        if (cross(d, w) / len).abs() <= on && t > 0.0 && t < 1.0 {
                            ts.push(t);
                        }
                    }
                }
            }
            ts.sort_by(f64::total_cmp);
            let mut run: Option<(f64, f64)> = None;
            for w in ts.windows(2) {
                if (w[1] - w[0]) * len <= on {
                    continue;
                }
                let m = lerp(a, b, 0.5 * (w[0] + w[1]));
                let m = [m[0] + off * nrm[0], m[1] + off * nrm[1]];
                let shared = pieces.iter().enumerate().any(|(j, q)| j != i && inside_convex(m, q));
                run = match (run, shared) {
                    (Some((t0, _)), false) => Some((t0, w[1])),
                    (None, false) => Some((w[0], w[1])),
                    (Some((t0, t1)), true) => {
                        out.push([lerp(a, b, t0), lerp(a, b, t1)]);
                        None
                    }
                    (None, true) => None,
                };
            }
            if let Some((t0, t1)) = run {
                out.push([lerp(a, b, t0), lerp(a, b, t1)]);
            }
        }
    }
    out
}

/// Découpe le polygone convexe `poly` par la boîte [x0, x1] × [y0, y1] (Sutherland–Hodgman).
fn clip_to_box(poly: &[[f64; 2]], x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<[f64; 2]> {
    let mut cur: Vec<[f64; 2]> = poly.to_vec();
    // (axe, borne, garder ≥ borne ?)
    for (axis, bound, keep_above) in [(0usize, x0, true), (0, x1, false), (1, y0, true), (1, y1, false)] {
        if cur.is_empty() {
            break;
        }
        let inside = |p: &[f64; 2]| if keep_above { p[axis] >= bound } else { p[axis] <= bound };
        let mut out = Vec::with_capacity(cur.len() + 4);
        for k in 0..cur.len() {
            let (a, b) = (cur[k], cur[(k + 1) % cur.len()]);
            let (ia, ib) = (inside(&a), inside(&b));
            if ia {
                out.push(a);
            }
            if ia != ib {
                let t = (bound - a[axis]) / (b[axis] - a[axis]);
                let mut q = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
                q[axis] = bound;
                out.push(q);
            }
        }
        cur = out;
    }
    cur
}

/// Découpe le polygone `poly` par le polygone convexe `by` (Sutherland–Hodgman ; `by` dans un sens ou dans l'autre) : leur
/// intersection, convexe si `poly` l'est.
fn clip_convex(poly: &[[f64; 2]], by: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let s = polygon_area(by).signum();
    let n = by.len();
    let mut cur: Vec<[f64; 2]> = poly.to_vec();
    for e in 0..n {
        if cur.is_empty() {
            break;
        }
        let (a, d) = (by[e], sub(by[(e + 1) % n], by[e]));
        // intérieur : à gauche du côté a → a + d, dans le sens de `by`
        let side = |p: [f64; 2]| s * cross(d, sub(p, a));
        let mut out = Vec::with_capacity(cur.len() + 2);
        for k in 0..cur.len() {
            let (p, q) = (cur[k], cur[(k + 1) % cur.len()]);
            let (sp, sq) = (side(p), side(q));
            if sp >= 0.0 {
                out.push(p);
            }
            if (sp >= 0.0) != (sq >= 0.0) {
                let t = sp / (sp - sq);
                out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
            }
        }
        cur = out;
    }
    cur
}

/// Partie du segment p → q à l'intérieur du polygone convexe `by` (dans un sens ou dans l'autre), à plus de `tol` de son bord :
/// l'intervalle [t0, t1] du paramètre de p + t (q − p) (Cyrus–Beck), None si le segment ne le traverse pas. Un segment posé sur un
/// côté de `by` (deux corps qui se touchent) reste dehors.
fn segment_inside_convex(p: [f64; 2], q: [f64; 2], by: &[[f64; 2]], tol: f64) -> Option<(f64, f64)> {
    let s = polygon_area(by).signum();
    let n = by.len();
    let d = sub(q, p);
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for e in 0..n {
        let (a, ed) = (by[e], sub(by[(e + 1) % n], by[e]));
        let len = ed[0].hypot(ed[1]);
        if len == 0.0 {
            continue;
        }
        // profondeur sous ce côté le long du segment, moins tol : num + t den (intérieur : à gauche du côté, dans le sens de `by`)
        let num = s * cross(ed, sub(p, a)) / len - tol;
        let den = s * cross(ed, d) / len;
        if den == 0.0 {
            if num <= 0.0 {
                return None;
            }
        } else if den > 0.0 {
            t0 = t0.max(-num / den);
        } else {
            t1 = t1.min(-num / den);
        }
        if t0 >= t1 {
            return None;
        }
    }
    Some((t0, t1))
}

/// Point p dans le polygone convexe `poly` (sens trigonométrique), bord compris.
fn inside_convex(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    (0..n).all(|e| cross(sub(poly[(e + 1) % n], poly[e]), sub(p, poly[e])) >= 0.0)
}

/// Boîte englobante [x0, y0, x1, y1] de points.
fn bbox_of(pts: impl IntoIterator<Item = [f64; 2]>) -> [f64; 4] {
    let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for p in pts {
        b = [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])];
    }
    b
}

/// Intégrale de l'indicatrice du polygone convexe `poly` (sens trigonométrique, boîte `bb`) sur la chaîne du quadrilatère
/// q = (a, b, c, d) : l'aire de son intersection avec les triangles (a, b, c) et (a, c, d), chacune du signe de l'orientation de
/// son triangle (le quadrilatère peut se recouper). Triangles d'aire ≤ `eps` ignorés.
/// Partie du segment a → b dans le polygone convexe `poly` (sens trigonométrique) : intervalle (t0, t1) de son paramètre dans
/// [0, 1] (Cyrus–Beck), None s'il n'y entre pas.
fn segment_inside(a: [f64; 2], b: [f64; 2], poly: &[[f64; 2]]) -> Option<(f64, f64)> {
    let d = sub(b, a);
    let n = poly.len();
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for e in 0..n {
        let edge = sub(poly[(e + 1) % n], poly[e]);
        // dedans : cross(edge, a + t d − poly[e]) ≥ 0
        let (f0, fd) = (cross(edge, sub(a, poly[e])), cross(edge, d));
        if fd == 0.0 {
            if f0 < 0.0 {
                return None;
            }
        } else if fd > 0.0 {
            t0 = t0.max(-f0 / fd);
        } else {
            t1 = t1.min(-f0 / fd);
        }
        if t0 >= t1 {
            return None;
        }
    }
    Some((t0, t1))
}

/// Morceaux du segment a → b hors des polygones convexes `polys` (sens trigonométrique) : intervalles (t0, t1) de son paramètre,
/// dans l'ordre (complément dans [0, 1] de l'union des parties dans chaque polygone).
fn segment_outside(a: [f64; 2], b: [f64; 2], polys: &[&[[f64; 2]]]) -> Vec<(f64, f64)> {
    let mut inside: Vec<(f64, f64)> = polys.iter().filter_map(|p| segment_inside(a, b, p)).collect();
    if inside.is_empty() {
        return vec![(0.0, 1.0)];
    }
    inside.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut out = vec![];
    let mut t = 0.0;
    for (s, e) in inside {
        if s > t + 1e-12 {
            out.push((t, s));
        }
        t = t.max(e);
    }
    if t < 1.0 - 1e-12 {
        out.push((t, 1.0));
    }
    out
}

fn chain_area_in(poly: &[[f64; 2]], bb: [f64; 4], q: &[[f64; 2]; 4], eps: f64) -> f64 {
    let qb = bbox_of(q.iter().copied());
    if qb[2] <= bb[0] || qb[0] >= bb[2] || qb[3] <= bb[1] || qb[1] >= bb[3] {
        return 0.0;
    }
    // (tout le quadrilatère dans le corps, convexe : sa chaîne entière)
    if q.iter().all(|&p| inside_convex(p, poly)) {
        return polygon_area(q);
    }
    let mut s = 0.0;
    for tri in [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] {
        let a = polygon_area(&tri);
        if a.abs() > eps {
            s += a.signum() * polygon_area(&clip_convex(poly, &tri)).abs();
        }
    }
    s
}

/// Aire de l'union des polygones convexes `polys`, par inclusion–exclusion (l'intersection de convexes est convexe ; une
/// intersection vide clôt sa branche) — None s'ils ne se recouvrent pas (aucune intersection de plus de `eps`) : leur somme est
/// alors exacte. Deux polygones de même étiquette `tags` (morceaux d'un même corps composé) sont disjoints : leur intersection
/// n'est pas calculée (un côté commun l'aurait faite d'aire presque nulle, et la récursion s'y serait perdue).
fn union_area(polys: &[&[[f64; 2]]], tags: &[usize], eps: f64) -> Option<f64> {
    #[allow(clippy::too_many_arguments)]
    fn rec(polys: &[&[[f64; 2]]], tags: &[usize], chain: &mut Vec<usize>, from: usize, cur: &[[f64; 2]], sign: f64, eps: f64, total: &mut f64, over: &mut bool) {
        for j in from..polys.len() {
            if chain.contains(&tags[j]) {
                continue;
            }
            let inter = clip_convex(cur, polys[j]);
            let a = polygon_area(&inter).abs();
            if a > 0.0 {
                *over |= a > eps;
                *total += sign * a;
                chain.push(tags[j]);
                rec(polys, tags, chain, j + 1, &inter, -sign, eps, total, over);
                chain.pop();
            }
        }
    }
    let (mut total, mut over) = (0.0, false);
    let mut chain = vec![];
    for (i, p) in polys.iter().enumerate() {
        total += polygon_area(p).abs();
        chain.push(tags[i]);
        rec(polys, tags, &mut chain, i + 1, p, -1.0, eps, &mut total, &mut over);
        chain.pop();
    }
    over.then_some(total)
}

/// Parties du segment a → b dans un corps fait des morceaux convexes disjoints `pieces` : intervalles (t0, t1) de son paramètre,
/// dans l'ordre, ceux de deux morceaux voisins mis bout à bout (un segment posé sur leur côté commun est dans les deux).
fn segment_inside_pieces(a: [f64; 2], b: [f64; 2], pieces: &[Vec<[f64; 2]>]) -> Vec<(f64, f64)> {
    let mut iv: Vec<(f64, f64)> = pieces.iter().filter_map(|p| segment_inside(a, b, p)).collect();
    iv.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut out: Vec<(f64, f64)> = Vec::with_capacity(iv.len());
    for (s, e) in iv {
        match out.last_mut() {
            Some(l) if s <= l.1 + 1e-12 => l.1 = l.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

/// Morceaux du bord d'un corps dans chaque maille : (maille, p, q), ses côtés (p, q) — matière à gauche, `RigidBody::world_outline`
/// — étant découpés par les lignes de la grille. La normale sortante de p → q, multipliée par sa longueur, est
/// (q_y − p_y, −(q_x − p_x)). Un morceau posé sur une ligne de la grille compte pour la maille du côté extérieur (celle que le corps
/// couvre s'il avance). Hors du domaine : la maille du domaine la plus proche.
pub(crate) fn outline_pieces(edges: &[[[f64; 2]; 2]], nx: usize, ny: usize, dx: f64) -> Vec<(usize, [f64; 2], [f64; 2])> {
    let mut out = vec![];
    let mut ts: Vec<f64> = Vec::with_capacity(16);
    for &[a, b] in edges {
        let d = sub(b, a);
        ts.clear();
        ts.push(0.0);
        ts.push(1.0);
        for axis in 0..2 {
            if d[axis] == 0.0 {
                continue;
            }
            let (lo, hi) = (a[axis].min(b[axis]), a[axis].max(b[axis]));
            let mut k = (lo / dx).floor() + 1.0;
            while k * dx < hi {
                let t = (k * dx - a[axis]) / d[axis];
                if t > 0.0 && t < 1.0 {
                    ts.push(t);
                }
                k += 1.0;
            }
        }
        ts.sort_by(|x, y| x.partial_cmp(y).unwrap());
        // normale sortante unitaire, pour choisir la maille d'un morceau posé sur une ligne de la grille
        let len = d[0].hypot(d[1]);
        if len <= 0.0 {
            continue;
        }
        let nrm = [d[1] / len, -d[0] / len];
        for w in ts.windows(2) {
            if w[1] - w[0] <= 1e-15 {
                continue;
            }
            let p = [a[0] + w[0] * d[0], a[1] + w[0] * d[1]];
            let q = [a[0] + w[1] * d[0], a[1] + w[1] * d[1]];
            let m = [0.5 * (p[0] + q[0]) + 1e-9 * dx * nrm[0], 0.5 * (p[1] + q[1]) + 1e-9 * dx * nrm[1]];
            // (hors du domaine, corps en contact avec un bord : maille du domaine la plus proche — la pression du fluide voisin agit
            // sur tout le bord, sans quoi la part manquante, à 1 atm, plaquait le corps contre la paroi)
            let fi = (m[0] / dx).floor().clamp(0.0, nx as f64 - 1.0);
            let fj = (m[1] / dx).floor().clamp(0.0, ny as f64 - 1.0);
            out.push((fj as usize * nx + fi as usize, p, q));
        }
    }
    out
}

/// Inverse d'une matrice symétrique définie positive k × k (k ≤ 3), par élimination de Gauss.
fn inverse_small(a: &[[f64; 3]; 3], k: usize) -> [[f64; 3]; 3] {
    let mut m = *a;
    let mut inv = [[0.0; 3]; 3];
    for i in 0..k {
        inv[i][i] = 1.0;
    }
    for col in 0..k {
        // pivot partiel
        let mut piv = col;
        for r in col + 1..k {
            if m[r][col].abs() > m[piv][col].abs() {
                piv = r;
            }
        }
        m.swap(col, piv);
        inv.swap(col, piv);
        let d = m[col][col];
        if d.abs() < 1e-300 {
            return [[0.0; 3]; 3];
        }
        for c in 0..k {
            m[col][c] /= d;
            inv[col][c] /= d;
        }
        for r in 0..k {
            if r != col {
                let f = m[r][col];
                for c in 0..k {
                    m[r][c] -= f * m[col][c];
                    inv[r][c] -= f * inv[col][c];
                }
            }
        }
    }
    inv
}

/// Couplage d'un corps avec la projection (SOLID.md § 6.2, étape 3), recalculé à chaque projection depuis la position des corps.
/// Coordonnées généralisées (Vx, Vy, ω) autour du centre de masse.
#[derive(Clone, Debug)]
pub(crate) struct BodyCoupling {
    pub body: usize,
    pub free: bool,
    /// mailles du côté du fluide de son bord (`push_target`) et sensibilités J_m (m, m, m²) à (X, Y, θ), morceaux du bord : la force
    /// de pression est −Σ p_m J_m + `hydro`
    pub cells: Vec<(usize, [f64; 3])>,
    /// corps libre : volume qu'il apporte aux mailles, J_m·V/dx² (m, m, m² ; `body_face_sensitivities`) — l'opposé de la divergence de
    /// la part du corps (1 − A) V de la vitesse du mélange. Vide pour un corps imposé ou fixe
    pub faces: Vec<(usize, [f64; 3])>,
    /// part explicite de la pression : écart hydrostatique entre le centre de ces mailles et le bord du corps, −Σ ρ_m ∫ g·(x − x_m) n dS, et
    /// force de la partie du bord d'un corps libre cachée dans un autre corps (pression de sa maille au début de la projection)
    pub hydro: [f64; 3],
    /// frottement (quantité de mouvement que le corps échange avec le fluide qu'il entraîne) : F_v = fu − D·V
    pub fu: [f64; 3],
    pub d: [[f64; 3]; 3],
    /// corps libre : V^{n+1} = v0 − dt W Σ_m J_m p_m (W = B (Bᵀ (M + dt D) B)⁻¹ Bᵀ, mouvements permis B ; J : `cells`)
    pub w: [[f64; 3]; 3],
    pub v0: [f64; 3],
    /// corps libre : force explicite des contacts et leur amortisseur implicite (force −D_c V), force d'une loi en formule
    pub contact: [f64; 3],
    pub contact_damp: [[f64; 3]; 3],
    pub applied: [f64; 3],
    /// corps libre : K = M + dt (D + D_c) et b = M Vⁿ + dt (M g + fu + hydro + contacts + loi), ce qu'il apporte à la résolution
    /// d'un groupe de corps reliés par des liaisons ou des ressorts (mp_links.rs)
    pub kmat: [[f64; 3]; 3],
    pub rhs: [f64; 3],
    /// groupe de corps reliés dont il fait partie (`link_couplings`) : sa vitesse vient du groupe, `w` et `v0` ne servent plus
    pub group: Option<usize>,
}

impl BodyCoupling {
    /// Σ_m J_m p_m
    pub fn jtp(&self, p: &[f64]) -> [f64; 3] {
        let mut s = [0.0; 3];
        for (m, j) in &self.cells {
            for a in 0..3 {
                s[a] += j[a] * p[*m];
            }
        }
        s
    }

    /// vitesse généralisée de fin de projection d'un corps libre à la pression p
    pub fn velocity(&self, p: &[f64], dt: f64) -> [f64; 3] {
        let s = self.jtp(p);
        let mut v = self.v0;
        for a in 0..3 {
            for b in 0..3 {
                v[a] -= dt * self.w[a][b] * s[b];
            }
        }
        v
    }

    /// force (Fx, Fy, couple autour du centre de masse) du fluide sur le corps à la pression p, le corps allant à la vitesse v
    pub fn force(&self, p: &[f64], v: [f64; 3]) -> [f64; 3] {
        let s = self.jtp(p);
        let mut f = [0.0; 3];
        for a in 0..3 {
            f[a] = -s[a] + self.hydro[a] + self.fu[a];
            for b in 0..3 {
                f[a] -= self.d[a][b] * v[b];
            }
        }
        f
    }
}

/// Terme de rang faible que les corps libres ajoutent à la matrice de la projection : (dt/dx²) F W Jᵀ, la jacobienne exacte du
/// système couplé — le volume que le corps apporte aux mailles dépend de sa vitesse de fin de pas par F (`BodyCoupling::faces`),
/// sa vitesse de la pression par W Jᵀ (force des morceaux du bord, `BodyCoupling::cells`). Non symétrique (J ≠ F) : la projection
/// le résout par GMRES. F des deux côtés (`symmetric`) : le Newton approché d'avant (AUDIT.md N1), gardé pour le diagnostic.
pub(crate) struct BodyLowRank {
    pub blocks: Vec<LowRankBlock>,
    /// groupes de corps reliés (mp_links.rs) : un bloc pour tous leurs membres, W du groupe
    pub groups: Vec<GroupBlock>,
}

/// Bloc d'un groupe de corps reliés : F_m et J_m des mailles actives de chaque membre (rang `slot` du membre), matrice (dt/dx²) W
/// du groupe (3 lignes par membre)
pub(crate) struct GroupBlock {
    pub left: Vec<(usize, usize, [f64; 3])>,
    pub right: Vec<(usize, usize, [f64; 3])>,
    pub s: Vec<f64>,
    pub dim: usize,
}

/// Bloc d'un corps libre : F_m (`left`) et J_m (`right`) des mailles actives, matrice (dt/dx²) W
pub(crate) struct LowRankBlock {
    pub left: Vec<(usize, [f64; 3])>,
    pub right: Vec<(usize, [f64; 3])>,
    pub s: [[f64; 3]; 3],
}

impl BodyLowRank {
    /// y += (dt/dx²) F W Jᵀ x
    pub fn apply_add(&self, x: &[f64], y: &mut [f64]) {
        for b in &self.blocks {
            let mut t = [0.0; 3];
            for (m, j) in &b.right {
                for a in 0..3 {
                    t[a] += j[a] * x[*m];
                }
            }
            let mut u = [0.0; 3];
            for a in 0..3 {
                for q in 0..3 {
                    u[a] += b.s[a][q] * t[q];
                }
            }
            for (m, f) in &b.left {
                y[*m] += f[0] * u[0] + f[1] * u[1] + f[2] * u[2];
            }
        }
        for gb in &self.groups {
            let d = gb.dim;
            let mut t = vec![0.0; d];
            for (m, sl, j) in &gb.right {
                for a in 0..3 {
                    t[3 * sl + a] += j[a] * x[*m];
                }
            }
            let u: Vec<f64> = (0..d).map(|r| (0..d).map(|q| gb.s[r * d + q] * t[q]).sum()).collect();
            for (m, sl, f) in &gb.left {
                y[*m] += f[0] * u[3 * sl] + f[1] * u[3 * sl + 1] + f[2] * u[3 * sl + 2];
            }
        }
    }

    /// mêmes vecteurs des deux côtés (W est symétrique) : terme symétrique, le gradient conjugué suffit
    pub fn symmetric(&self) -> bool {
        self.blocks.iter().all(|b| b.left == b.right) && self.groups.iter().all(|g| g.left == g.right)
    }
}

/// Fraction de chaque maille (nx × ny, pas dx) occupée par les corps : l'aire de leur union (des corps qui se recouvrent ne sont
/// comptés qu'une fois).
pub fn body_fractions(bodies: &[RigidBody], nx: usize, ny: usize, dx: f64) -> Vec<f64> {
    body_fractions_owned(bodies, nx, ny, dx).0
}

/// Comme `body_fractions`, avec pour chaque maille l'indice du corps qui la couvre le plus (−1 : aucun). Une maille que plusieurs
/// corps couvrent et où ils se recouvrent (corps de groupes de contact différents, pièces d'un mécanisme) prend l'aire exacte de
/// leur union, par inclusion–exclusion ; sans recouvrement, la somme des corps, exacte.
pub fn body_fractions_owned(bodies: &[RigidBody], nx: usize, ny: usize, dx: f64) -> (Vec<f64>, Vec<i32>) {
    let (f, owner, _) = body_fractions_shared(bodies, nx, ny, dx);
    (f, owner)
}

/// Mailles où plusieurs corps sont présents : (corps, fraction de la maille qu'il couvre, recouvrements compris).
pub(crate) type SharedCells = std::collections::HashMap<usize, Vec<(usize, f64)>>;

/// Comme `body_fractions_owned`, avec la fraction de chaque corps dans les mailles qu'en couvrent plusieurs (`for_face_shares`).
pub(crate) fn body_fractions_shared(bodies: &[RigidBody], nx: usize, ny: usize, dx: f64) -> (Vec<f64>, Vec<i32>, SharedCells) {
    let mut f = vec![0.0; nx * ny];
    let mut owner = vec![-1i32; nx * ny];
    let mut best = vec![0.0f64; nx * ny];
    let cell_area = dx * dx;
    let several = bodies.len() > 1;
    // nombre de corps dans chaque maille (plusieurs corps seulement)
    let mut count = if several { vec![0u16; nx * ny] } else { vec![] };
    let (lx, ly) = (nx as f64 * dx, ny as f64 * dx);
    let ci = |x: f64, n: usize| ((x / dx).floor().max(0.0) as usize).min(n - 1);
    // morceaux convexes (un, sauf corps composé) et mailles de leur boîte (i0, i1, j0, j1) de chaque corps dans le domaine
    let placed: Vec<Vec<(Vec<[f64; 2]>, [usize; 4])>> = bodies
        .iter()
        .map(|b| {
            b.world_pieces()
                .into_iter()
                .filter_map(|poly| {
                    let [x0, y0, x1, y1] = bbox_of(poly.iter().copied());
                    (!(x1 <= 0.0 || y1 <= 0.0 || x0 >= lx || y0 >= ly)).then(|| (poly, [ci(x0, nx), ci(x1, nx), ci(y0, ny), ci(y1, ny)]))
                })
                .collect()
        })
        .collect();
    // (aire de chaque corps dans ses mailles, ses morceaux disjoints sommés)
    let mut mine: std::collections::HashMap<usize, f64> = std::collections::HashMap::new();
    for (bi, pb) in placed.iter().enumerate() {
        mine.clear();
        for (poly, [i0, i1, j0, j1]) in pb {
            for j in *j0..=*j1 {
                for i in *i0..=*i1 {
                    let (cx0, cy0) = (i as f64 * dx, j as f64 * dx);
                    let a = polygon_area(&clip_to_box(poly, cx0, cy0, cx0 + dx, cy0 + dx));
                    if a > 0.0 {
                        *mine.entry(j * nx + i).or_insert(0.0) += a;
                    }
                }
            }
        }
        for (&c, &a) in &mine {
            f[c] += a / cell_area;
            if a > best[c] {
                best[c] = a;
                owner[c] = bi as i32;
            }
            if several {
                count[c] = count[c].saturating_add(1);
            }
        }
    }
    // mailles de plusieurs corps : l'aire de leur union s'ils s'y recouvrent
    let mut shared = SharedCells::new();
    if several && count.iter().any(|&n| n > 1) {
        let mut parts: Vec<(usize, usize, Vec<[f64; 2]>)> = vec![];
        for (bi, (poly, [i0, i1, j0, j1])) in placed.iter().enumerate().flat_map(|(bi, pb)| pb.iter().map(move |x| (bi, x))) {
            for j in *j0..=*j1 {
                for i in *i0..=*i1 {
                    let c = j * nx + i;
                    if count[c] > 1 {
                        let (cx0, cy0) = (i as f64 * dx, j as f64 * dx);
                        let part = clip_to_box(poly, cx0, cy0, cx0 + dx, cy0 + dx);
                        if polygon_area(&part) > 0.0 {
                            parts.push((c, bi, part));
                        }
                    }
                }
            }
        }
        // (tri stable : les morceaux d'une maille restent dans l'ordre des corps)
        parts.sort_by_key(|(c, _, _)| *c);
        let mut k = 0;
        while k < parts.len() {
            let c = parts[k].0;
            let e = k + parts[k..].iter().take_while(|(cc, _, _)| *cc == c).count();
            let polys: Vec<&[[f64; 2]]> = parts[k..e].iter().map(|(_, _, p)| p.as_slice()).collect();
            let tags: Vec<usize> = parts[k..e].iter().map(|(_, bi, _)| *bi).collect();
            if let Some(u) = union_area(&polys, &tags, 1e-12 * cell_area) {
                f[c] = u / cell_area;
            }
            // (une entrée par corps : ses morceaux, disjoints, sommés)
            let mut per: Vec<(usize, f64)> = vec![];
            for (_, bi, p) in &parts[k..e] {
                let a = polygon_area(p).abs() / cell_area;
                match per.iter_mut().find(|x| x.0 == *bi) {
                    Some(x) => x.1 += a,
                    None => per.push((*bi, a)),
                }
            }
            shared.insert(c, per);
            k = e;
        }
    }
    for a in &mut f {
        *a = a.clamp(0.0, 1.0);
    }
    (f, owner, shared)
}

/// Parts des corps dans la face `seg` entre les mailles a et b (None : bord du domaine), d'après les fractions `frac`, les
/// propriétaires `owner`, les mailles partagées `shared` et les morceaux convexes des corps `polys` : f(corps, part) pour chacun (un corps
/// peut venir deux fois). Un seul corps autour : celui qui couvre le plus la plus couverte des deux mailles, part 1. Plusieurs —
/// dans l'une des deux, ou un corps différent de chaque côté :
/// * face touchée par les corps : chacun au prorata de la longueur de la face qu'il couvre seul, rapportée à celle que les corps
///   couvrent. La part du mélange (1 − A) V d'une face couverte par un seul corps avance ainsi à sa vitesse, comme le corps dont
///   le transport compte l'aire qui la passe (`carry_fluid`), et une face dans la partie commune de deux corps n'a pas de vitesse :
///   le transport n'y compte rien non plus. (Le seul corps de la plus couverte des deux mailles faisait du mélange une fausse
///   source de volume là où deux corps se partagent une face : 15 % d'une maille par pas où deux pendules se croisaient, des
///   pointes de pression de 50 kPa dans l'air.)
/// * face hors des corps : chacun au prorata de ses fractions dans les deux mailles (parts de somme 1).
#[allow(clippy::too_many_arguments)]
pub(crate) fn for_face_shares(
    frac: &[f64],
    owner: &[i32],
    shared: &SharedCells,
    polys: &[Vec<Vec<[f64; 2]>>],
    a: Option<usize>,
    b: Option<usize>,
    seg: [[f64; 2]; 2],
    mut f: impl FnMut(usize, f64),
) {
    let fr = |c: Option<usize>| c.map_or(0.0, |c| frac[c]);
    let (fa, fb) = (fr(a), fr(b));
    if !(fa > 0.0 || fb > 0.0) {
        return;
    }
    let own = |c: Option<usize>| -> Option<usize> {
        let c = c?;
        (frac[c] > 0.0 && owner[c] >= 0).then(|| owner[c] as usize)
    };
    let (oa, ob) = (own(a), own(b));
    let (ma, mb) = (a.and_then(|c| shared.get(&c)), b.and_then(|c| shared.get(&c)));
    if ma.is_none() && mb.is_none() && !(oa.is_some() && ob.is_some() && oa != ob) {
        if let Some(o) = if fa >= fb { oa } else { ob } {
            f(o, 1.0);
        }
        return;
    }
    let sum = |c: Option<usize>, m: Option<&Vec<(usize, f64)>>| -> f64 {
        match (c, m) {
            (_, Some(m)) => m.iter().map(|e| e.1).sum(),
            (Some(c), None) => own(Some(c)).map_or(0.0, |_| frac[c]),
            _ => 0.0,
        }
    };
    let tot = sum(a, ma) + sum(b, mb);
    if !(tot > 0.0) {
        return;
    }
    // corps autour de la face, une fois chacun, et la partie de la face dans chacun
    let mut cands: Vec<usize> = Vec::with_capacity(4);
    for (c, m) in [(a, ma), (b, mb)] {
        match (c, m) {
            (_, Some(m)) => cands.extend(m.iter().map(|e| e.0)),
            (Some(c), None) => cands.extend(own(Some(c))),
            _ => {}
        }
    }
    cands.sort_unstable();
    cands.dedup();
    let iv: Vec<(usize, f64, f64)> =
        cands.iter().flat_map(|&k| polys.get(k).map_or(vec![], |p| segment_inside_pieces(seg[0], seg[1], p)).into_iter().map(move |(t0, t1)| (k, t0, t1))).collect();
    if !iv.is_empty() {
        let mut ts: Vec<f64> = iv.iter().flat_map(|&(_, t0, t1)| [t0, t1]).collect();
        ts.sort_by(f64::total_cmp);
        ts.dedup();
        let (mut cov, mut alone) = (0.0, vec![0.0; iv.len()]);
        for w in ts.windows(2) {
            let (len, mid) = (w[1] - w[0], 0.5 * (w[0] + w[1]));
            let mut inside = iv.iter().enumerate().filter(|(_, &(_, t0, t1))| t0 <= mid && mid <= t1);
            if let Some((q, _)) = inside.next() {
                cov += len;
                if inside.next().is_none() {
                    alone[q] += len;
                }
            }
        }
        if cov > 1e-9 {
            for (q, &(k, _, _)) in iv.iter().enumerate() {
                if alone[q] > 0.0 {
                    f(k, alone[q] / cov);
                }
            }
            return;
        }
    }
    for (c, m) in [(a, ma), (b, mb)] {
        match (c, m) {
            (_, Some(m)) => m.iter().for_each(|&(k, x)| f(k, x / tot)),
            (Some(c), None) => {
                if let Some(o) = own(Some(c)) {
                    f(o, frac[c] / tot);
                }
            }
            _ => {}
        }
    }
}

impl super::multiphase::MultiphaseSim {
    /// la scène a-t-elle des corps rigides ?
    #[inline]
    pub fn has_bodies(&self) -> bool {
        !self.bodies.is_empty()
    }

    /// Recalcule `body_frac` depuis la position des corps (à appeler après en avoir ajouté, retiré ou déplacé), et, s'il y a des corps
    /// en mouvement, la vitesse normale des corps aux faces bordées par une maille couverte (au centre de la face, celle des corps
    /// qui la portent au prorata de leur part, `for_face_shares`).
    pub fn update_body_fractions(&mut self) {
        if self.bodies.is_empty() {
            if self.body_frac.iter().any(|&a| a != 0.0) {
                self.body_frac.iter_mut().for_each(|a| *a = 0.0);
            }
            self.body_shared.clear();
            self.body_polys.clear();
            self.body_outlines.clear();
            self.body_vel_u.clear();
            self.body_vel_v.clear();
            return;
        }
        let (nx, ny) = (self.nx, self.ny);
        let (frac, owner, shared) = body_fractions_shared(&self.bodies, nx, ny, self.dx);
        self.body_frac = frac;
        self.body_owner = owner;
        self.body_shared = shared;
        self.body_polys = self.bodies.iter().map(|b| b.world_pieces()).collect();
        self.body_outlines = self.bodies.iter().map(|b| b.world_outline()).collect();
        self.update_body_face_velocities();
    }

    /// Vitesse normale des corps aux faces bordées par une maille couverte (corps en mouvement ; vides sinon), depuis les fractions,
    /// propriétaires et mailles partagées courants (`face_shares`).
    pub(crate) fn update_body_face_velocities(&mut self) {
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        if !self.has_moving_bodies() || self.body_owner.len() != nx * ny {
            self.body_vel_u.clear();
            self.body_vel_v.clear();
            return;
        }
        let mut vu = vec![0.0; (nx + 1) * ny];
        for j in 0..ny {
            for i in 0..=nx {
                let (a, b) = ((i > 0).then(|| j * nx + i - 1), (i < nx).then(|| j * nx + i));
                let x = [i as f64 * dx, (j as f64 + 0.5) * dx];
                let mut v = 0.0;
                self.face_shares(a, b, self.u_face_seg(i, j), |k, w| v += w * self.bodies[k].velocity_at(x)[0]);
                vu[j * (nx + 1) + i] = v;
            }
        }
        let mut vv = vec![0.0; nx * (ny + 1)];
        for j in 0..=ny {
            for i in 0..nx {
                let (a, b) = ((j > 0).then(|| (j - 1) * nx + i), (j < ny).then(|| j * nx + i));
                let x = [(i as f64 + 0.5) * dx, j as f64 * dx];
                let mut v = 0.0;
                self.face_shares(a, b, self.v_face_seg(i, j), |k, w| v += w * self.bodies[k].velocity_at(x)[1]);
                vv[j * nx + i] = v;
            }
        }
        self.body_vel_u = vu;
        self.body_vel_v = vv;
    }

    /// Vitesse du MÉLANGE fluide + corps aux faces : u + (1 − A) V_corps (u : vitesse débitante du fluide, A : ouverture de la face,
    /// V_corps : vitesse normale du corps qui la porte). C'est le champ à une vitesse du domaine fictif, rigide dans les corps.
    pub(crate) fn mixture_velocity(&self) -> (Vec<f64>, Vec<f64>) {
        let (nx, ny) = (self.nx, self.ny);
        let mut wu = self.u.clone();
        let mut wv = self.v.clone();
        if self.body_vel_u.len() == wu.len() && self.body_vel_v.len() == wv.len() {
            for j in 0..ny {
                for i in 0..=nx {
                    let f = j * (nx + 1) + i;
                    let vb = self.body_vel_u[f];
                    if vb != 0.0 {
                        wu[f] += (1.0 - self.u_open(i, j)) * vb;
                    }
                }
            }
            for j in 0..=ny {
                for i in 0..nx {
                    let f = j * nx + i;
                    let vb = self.body_vel_v[f];
                    if vb != 0.0 {
                        wv[f] += (1.0 - self.v_open(i, j)) * vb;
                    }
                }
            }
        }
        (wu, wv)
    }

    /// Débit du fluide COLLÉ aux corps en mouvement, A V_corps aux faces qu'ils portent (None sans corps en mouvement). Le transport
    /// des masses ne voit que le débit RELATIF u − A V_corps ; le fluide qui avance avec le corps passe les faces au débit du
    /// mélange, moins l'aire du corps qui les traverse (`carry_fluid`). Sans cela, il sortait deux fois de la maille qu'il quitte :
    /// la projection le freinait devant le corps (fluide qui borde à 0.8 V un disque qui suit le courant ; traînée d'un disque tiré
    /// deux fois trop forte).
    pub(crate) fn body_attached_flux(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        self.body_face_flux(false)
    }

    /// Part du corps de la vitesse du MÉLANGE aux faces intérieures qu'un corps en mouvement porte, (1 − A) V_corps (None sans corps
    /// en mouvement) : la vitesse du mélange y est u + (1 − A) V_corps, et c'est sa divergence que tiennent la projection et le
    /// travail de pression — le volume que le fluide d'une maille perd ou gagne, une fois ôtée la place que les corps y prennent
    /// (`carry_fluid` transporte exactement ce débit, moins l'aire des corps qui passe chaque face).
    pub(crate) fn body_mixture_extra(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        self.body_face_flux(true)
    }

    /// A V_corps (`mixture` faux) ou (1 − A) V_corps (vrai) aux faces intérieures portées par un corps, entre deux mailles non
    /// solides — ni le fluide collé ni le fluide porté ne traversent le bord du domaine (sans cela, un disque qui rebondit sur le fond
    /// faisait passer de l'eau à travers la paroi) ni une face de solide (que le transport des masses saute).
    fn body_face_flux(&self, mixture: bool) -> Option<(Vec<f64>, Vec<f64>)> {
        let (nx, ny) = (self.nx, self.ny);
        if !self.has_moving_bodies() || self.body_vel_u.len() != (nx + 1) * ny || self.body_vel_v.len() != nx * (ny + 1) {
            return None;
        }
        let part = |a: f64| if mixture { 1.0 - a } else { a };
        let mut eu = vec![0.0; (nx + 1) * ny];
        let mut ev = vec![0.0; nx * (ny + 1)];
        for j in 0..ny {
            for i in 1..nx {
                let f = j * (nx + 1) + i;
                let vb = self.body_vel_u[f];
                if vb != 0.0 && !self.is_solid(j * nx + i - 1) && !self.is_solid(j * nx + i) {
                    eu[f] = part(self.u_open(i, j)) * vb;
                }
            }
        }
        for j in 1..ny {
            for i in 0..nx {
                let f = j * nx + i;
                let vb = self.body_vel_v[f];
                if vb != 0.0 && !self.is_solid((j - 1) * nx + i) && !self.is_solid(j * nx + i) {
                    ev[f] = part(self.v_open(i, j)) * vb;
                }
            }
        }
        Some((eu, ev))
    }

    /// Glissement que garde le fluide des faces au moins à moitié ouvertes au bord des corps, (1 − A) (u/A − V_corps) (u : débit du
    /// début du pas, A : ouverture, V_corps : vitesse normale du corps, 0 s'il est fixe), à ajouter au débit prédit ; None sans corps.
    /// La projection donne au fluide d'une face partiellement couverte la vitesse du mélange transporté, A (w* − dt ∇p/ρ)
    /// (`face_velocities`) : sans cet ajout, sa part fluide perd à chaque pas la part 1 − A de son glissement par rapport au corps.
    /// * Face surtout couverte (A < ½) : c'est voulu, le non-glissement étalé sur une maille. Son fluide est une lame contre la paroi,
    ///   qui suit le corps ; ses mailles, surtout couvertes, sont petites, et un fluide qui y glisse les vidait ou les débordait (canal
    ///   autour d'un disque fixe : fermeture à 8 % ; disque qui suit le courant : forces parasites jusqu'à 1000 ½ρU²d).
    /// * Face surtout ouverte : elle garde son glissement d'un pas à l'autre (la viscosité du mélange le freine à son rythme). Sans
    ///   cela, le fluide qui la traversait suivait peu à peu le corps, quels que soient le pas et la viscosité, et le corps paraissait
    ///   grossir d'une demi-maille : masse ajoutée d'un disque lâché dans l'eau 0.91 au premier pas, 1.15 au 40e (SOLID.md § 8).
    /// Le bord effectif du fluide passe ainsi au milieu des faces coupées, là où passe le bord du corps : C_a 0.98 (1.01 à 20 mailles
    /// par diamètre), stable d'un pas à l'autre.
    pub(crate) fn cut_face_slip(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        if !self.has_bodies() || self.body_frac.len() != self.nx * self.ny {
            return None;
        }
        let (nx, ny) = (self.nx, self.ny);
        let (bu, bv) = (&self.body_vel_u, &self.body_vel_v);
        // (corps fixes : pas de vitesses de face, 0)
        let vel = |b: &Vec<f64>, f: usize| b.get(f).copied().unwrap_or(0.0);
        let mut su = vec![0.0; self.u.len()];
        let mut sv = vec![0.0; self.v.len()];
        let mut any = false;
        for j in 0..ny {
            for i in 1..nx {
                let a = self.u_open(i, j);
                if (0.5..1.0).contains(&a) && !self.is_solid(j * nx + i - 1) && !self.is_solid(j * nx + i) {
                    let f = j * (nx + 1) + i;
                    su[f] = (1.0 - a) * (self.u[f] / a - vel(bu, f));
                    any = true;
                }
            }
        }
        for j in 1..ny {
            for i in 0..nx {
                let a = self.v_open(i, j);
                if (0.5..1.0).contains(&a) && !self.is_solid((j - 1) * nx + i) && !self.is_solid(j * nx + i) {
                    let f = j * nx + i;
                    sv[f] = (1.0 - a) * (self.v[f] / a - vel(bv, f));
                    any = true;
                }
            }
        }
        any.then_some((su, sv))
    }

    /// Inverse de `mixture_velocity` avec la position COURANTE des corps : débit u = w − (1 − A) V_corps aux faces qu'un corps porte.
    pub(crate) fn mixture_to_flux(&self, wu: &mut [f64], wv: &mut [f64]) {
        let (nx, ny) = (self.nx, self.ny);
        if self.body_vel_u.len() != wu.len() || self.body_vel_v.len() != wv.len() {
            return;
        }
        for j in 0..ny {
            for i in 0..=nx {
                let f = j * (nx + 1) + i;
                let vb = self.body_vel_u[f];
                if vb != 0.0 {
                    wu[f] -= (1.0 - self.u_open(i, j)) * vb;
                }
            }
        }
        for j in 0..=ny {
            for i in 0..nx {
                let f = j * nx + i;
                let vb = self.body_vel_v[f];
                if vb != 0.0 {
                    wv[f] -= (1.0 - self.v_open(i, j)) * vb;
                }
            }
        }
    }

    /// Force visqueuse par unité de volume (∇·τ, N/m³) à la face u (i, j), 1 ≤ i < nx, ou v (i, j), 1 ≤ j < ny, pour les vitesses de
    /// face (wu, wv) et la viscosité `mu` par maille : mêmes formules que `add_forces` (tenseur symétrique complet, glissement libre
    /// contre les parois et les solides, sauf les parois adhérentes : bords du domaine, surfaces des solides).
    fn viscous_div(&self, wu: &[f64], wv: &[f64], mu: &[f64], u_face: bool, i: usize, j: usize) -> f64 {
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        let ui = |i: usize, j: usize| wu[j * (nx + 1) + i];
        let vi = |i: usize, j: usize| wv[j * nx + i];
        let txx = |i: usize, j: usize| 2.0 * mu[j * nx + i] * (ui(i + 1, j) - ui(i, j)) / dx;
        let tyy = |i: usize, j: usize| 2.0 * mu[j * nx + i] * (vi(i, j + 1) - vi(i, j)) / dx;
        let txy = |i: usize, j: usize| -> f64 {
            if i == 0 || j == 0 || i >= nx || j >= ny {
                return self.wall_node_txy(i, j, mu, wu, wv, None).unwrap_or(0.0);
            }
            let cs = [j.wrapping_sub(1) * nx + i - 1, (j - 1) * nx + i, j * nx + i - 1, j * nx + i];
            if cs.iter().any(|&c| self.is_solid(c)) {
                return self.solid_node_txy(i, j, mu, wu, wv, None).unwrap_or(0.0);
            }
            let m = cs.iter().map(|&c| mu[c]).sum::<f64>() / 4.0;
            m * ((ui(i, j) - ui(i, j - 1)) / dx + (vi(i, j) - vi(i - 1, j)) / dx)
        };
        if u_face {
            (txx(i, j) - txx(i - 1, j)) / dx + (txy(i, j + 1) - txy(i, j)) / dx
        } else {
            (tyy(i, j) - tyy(i, j - 1)) / dx + (txy(i + 1, j) - txy(i, j)) / dx
        }
    }

    /// parts des corps dans la face `seg` entre les mailles a et b (None : bord du domaine) : f(corps, part) (`for_face_shares`)
    fn face_shares(&self, a: Option<usize>, b: Option<usize>, seg: [[f64; 2]; 2], f: impl FnMut(usize, f64)) {
        if self.body_owner.len() == self.body_frac.len() {
            for_face_shares(&self.body_frac, &self.body_owner, &self.body_shared, &self.body_polys, a, b, seg, f);
        }
    }

    /// part du corps k dans la face `seg` entre les mailles a et b
    fn face_share(&self, a: Option<usize>, b: Option<usize>, seg: [[f64; 2]; 2], k: usize) -> f64 {
        let mut w = 0.0;
        self.face_shares(a, b, seg, |kk, x| {
            if kk == k {
                w += x
            }
        });
        w
    }

    /// face u (i, j) : de (i dx, j dx) à (i dx, (j + 1) dx)
    fn u_face_seg(&self, i: usize, j: usize) -> [[f64; 2]; 2] {
        let (x, y) = (i as f64 * self.dx, j as f64 * self.dx);
        [[x, y], [x, y + self.dx]]
    }

    /// face v (i, j) : de (i dx, j dx) à ((i + 1) dx, j dx)
    fn v_face_seg(&self, i: usize, j: usize) -> [[f64; 2]; 2] {
        let (x, y) = (i as f64 * self.dx, j as f64 * self.dx);
        [[x, y], [x + self.dx, y]]
    }

    /// Maille entièrement couverte par un corps (il n'y reste que la trace FLUID_TRACE de fluide, toutes ses faces sont fermées) : sa
    /// pression n'est pas résolue. Elle ne tiendrait qu'à la compressibilité de la trace — une erreur de volume de 1e-12 la faisait
    /// bondir ou tomber au plancher, et la cavité comblée de gaz partait dans le sillage d'un corps libre.
    #[inline]
    pub(crate) fn body_trace(&self, c: usize) -> bool {
        !self.bodies.is_empty() && self.body_frac[c] >= 1.0 - FLUID_TRACE
    }

    /// Volume occupé par les corps dans la maille c, ajouté au volume des fluides dans la fermeture (0 sans corps) ; plafonné à
    /// 1 − FLUID_TRACE (la trace de fluide d'une maille entièrement couverte).
    #[inline]
    pub(crate) fn body_volume(&self, c: usize) -> f64 {
        if self.bodies.is_empty() {
            0.0
        } else {
            self.body_frac[c].min(1.0 - FLUID_TRACE)
        }
    }

    /// Ouverture d'une face entre deux mailles de fractions de corps a et b : 1 − max(a, b), 0 si l'une est entièrement couverte.
    /// Une maille couverte à 1 − φ a ainsi toutes ses faces ouvertes à φ au plus : une face ne débite jamais plus que la place de
    /// fluide de ses mailles, conductance et capacité y diminuent ensemble (les schémas explicites gardent le pas du fluide pur). Le
    /// fluide qu'un corps en mouvement balaie ne sort pas par cette ouverture : il est porté par le corps à travers la part de la face
    /// que le corps ne couvre pas (`carry_fluid`).
    #[inline]
    fn opening(a: f64, b: f64) -> f64 {
        let m = a.max(b);
        if m >= 1.0 - FLUID_TRACE {
            0.0
        } else {
            1.0 - m
        }
    }

    /// fractions de corps des deux mailles de la face u (i, j) (une face de bord : sa seule maille)
    fn u_cells(&self, i: usize, j: usize) -> (f64, f64) {
        let f = &self.body_frac;
        match (i > 0, i < self.nx) {
            (true, true) => (f[self.idx(i - 1, j)], f[self.idx(i, j)]),
            (false, true) => (f[self.idx(0, j)], 0.0),
            (true, false) => (f[self.idx(self.nx - 1, j)], 0.0),
            _ => (0.0, 0.0),
        }
    }

    fn v_cells(&self, i: usize, j: usize) -> (f64, f64) {
        let f = &self.body_frac;
        match (j > 0, j < self.ny) {
            (true, true) => (f[self.idx(i, j - 1)], f[self.idx(i, j)]),
            (false, true) => (f[self.idx(i, 0)], 0.0),
            (true, false) => (f[self.idx(i, self.ny - 1)], 0.0),
            _ => (0.0, 0.0),
        }
    }

    /// Ouverture de la face u (i, j) — entre les mailles (i − 1, j) et (i, j). 1 sans corps.
    pub(crate) fn u_open(&self, i: usize, j: usize) -> f64 {
        if self.bodies.is_empty() {
            return 1.0;
        }
        let (a, b) = self.u_cells(i, j);
        Self::opening(a, b)
    }

    /// Ouverture de la face v (i, j) — entre les mailles (i, j − 1) et (i, j). 1 sans corps.
    pub(crate) fn v_open(&self, i: usize, j: usize) -> f64 {
        if self.bodies.is_empty() {
            return 1.0;
        }
        let (a, b) = self.v_cells(i, j);
        Self::opening(a, b)
    }

    /// Vitesse normale du corps à la face u / v bordée par une maille couverte (0 sans corps ou corps fixe).
    #[inline]
    pub(crate) fn u_body_vel(&self, f: usize) -> f64 {
        self.body_vel_u.get(f).copied().unwrap_or(0.0)
    }
    #[inline]
    pub(crate) fn v_body_vel(&self, f: usize) -> f64 {
        self.body_vel_v.get(f).copied().unwrap_or(0.0)
    }

    /// un corps au moins bouge-t-il (mouvement imposé ou libre) ?
    pub fn has_moving_bodies(&self) -> bool {
        self.bodies.iter().any(|b| b.is_moving())
    }

    /// un corps au moins est-il libre (poussé par l'écoulement) ?
    pub fn has_free_bodies(&self) -> bool {
        self.bodies.iter().any(|b| b.is_free())
    }

    /// Avance les corps de t0 à t1 : mouvement imposé par l'intégrale exacte de leur loi, corps libres à la vitesse que la
    /// projection précédente leur a donnée, complétée en saute-mouton à pas variable (rotation exacte autour d'un pivot). Recalcule
    /// fractions et faces, puis fait passer les faces au fluide qu'ils portent (`carry_fluid`). Un corps libre ne sort pas du
    /// domaine et n'entre pas dans un solide : il s'arrête contre (les contacts, mp_contacts.rs, le repoussent avant). Retourne la
    /// vitesse moyenne du corps sur le pas aux faces intérieures qu'il portait au début du pas (None si aucun corps n'a bougé) :
    /// avec le débit relatif, la vitesse du mélange qui a transporté les masses (voir `step_raw`) ; et la place prise par les corps
    /// dans chaque maille que les faces n'ont pas vue passer (`carry_fluid`).
    pub(crate) fn move_bodies(&mut self, t0: f64, t1: f64) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        self.move_bodies_in(t0, t1, None)
    }

    /// `move_bodies` dont le fluide n'est lu et mis à jour que dans une bande de mailles (`band` : ses mailles et leur masque) :
    /// celle que le GPU relit autour des corps au milieu du pas (gpu_multiphase.rs, `set_band`) ; hors d'elle, le CPU n'a que des
    /// copies périmées. Le fluide porté reste dans la boîte des corps en mouvement élargie de deux mailles, que l'appelant vérifie
    /// dans la bande ; une maille à remplir (`carry_fluid`, mailles coupées de tous les corps, fixes compris) n'y est cherchée que
    /// si ses voisines y sont. Sans `refresh` final : l'appelant relève d'abord les mailles changées, puis refait leurs
    /// propriétés.
    pub(crate) fn move_bodies_in(
        &mut self,
        t0: f64,
        t1: f64,
        band: Option<(&[usize], &[bool])>,
    ) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        if self.body_owner.len() != self.nx * self.ny {
            self.update_body_fractions();
        }
        let old = self.body_frac.clone();
        let old_owner = self.body_owner.clone();
        let old_shared = self.body_shared.clone();
        let poses: Vec<([f64; 2], f64)> = self.bodies.iter().map(|b| (b.pos, b.angle)).collect();
        // pièces des mécanismes : posées par eux (corps menés)
        if !self.mechanisms.is_empty() {
            self.advance_mechanisms(t0, t1);
        }
        let (lx, ly) = (self.nx as f64 * self.dx, self.ny as f64 * self.dx);
        for k in 0..self.bodies.len() {
            // intervalle que couvre l'écart de vitesse d'un pas à l'autre (`acc`, ci-dessous)
            let mut h_acc = t1 - t0;
            if self.bodies[k].is_free() {
                // Saute-mouton à pas variable (Störmer–Verlet). La vitesse V^n d'un corps libre est celle qui le fait avancer pendant
                // le pas, et la projection lui donne la poussée de la position où il arrive : V^{n+1} = V^n + h_n a_n. Cette poussée
                // vaut pour l'intervalle (h_n + h_{n+1})/2 qui entoure la position ; la projection n'en a donné que h_n, le
                // complément ½ (h_{n+1} − h_n) a_n vient ici, h_{n+1} connu (rien à pas constant). Sans lui, un pas qui suit le
                // mouvement — raccourci au bas de la course d'un pendule par `cfl_bodies` — pèse trop la descente et trop peu la
                // remontée : un pendule libre dans l'air gagnait 3 % de son énergie par demi-période à pas ≤ 5 ms (SOLID.md § 8).
                // Départ (`KickStart`) : les deux premiers pas ont avancé le corps sans la demi-poussée ½ h_0 a_0. La vitesse la reçoit
                // au troisième, et le déplacement ½ h_0 (h_0 + h_1) a_0 qui manque est rattrapé pendant ce pas, borné à
                // `cfl_bodies` maille à la surface du corps. Sans cela, une chute libre gardait ½ (h_0 − h_n) g de retard de
                // vitesse (2.3 % à 0.2 s, pas de 10 à 0.8 ms).
                let h1 = t1 - t0;
                let mut catch_up = [0.0; 3];
                if let Some(h0) = self.bodies[k].kick_dt {
                    let (dx, cfl_b) = (self.dx, self.cfl_bodies);
                    let b = &mut self.bodies[k];
                    let c = 0.5 * (h1 - h0);
                    let mut dv: [f64; 3] = std::array::from_fn(|r| c * b.kick[r]);
                    // (deux vitesses de dérive successives sont à (h_0 + h_1)/2 l'une de l'autre)
                    h_acc = 0.5 * (h0 + h1);
                    if let Some(ks) = b.kick_start.filter(|ks| ks.ready) {
                        b.kick_start = None;
                        let a0 = ks.a;
                        for r in 0..3 {
                            dv[r] += 0.5 * ks.h0 * a0[r];
                        }
                        // (la demi-poussée de départ n'est pas une accélération de ce pas)
                        b.last_vel = [b.last_vel[0] + 0.5 * ks.h0 * a0[0], b.last_vel[1] + 0.5 * ks.h0 * a0[1]];
                        let lag = 0.5 * ks.h0 * ks.lag;
                        let surf = lag * (a0[0].hypot(a0[1]) + a0[2].abs() * b.shape.radius());
                        let f = if surf > 0.0 { (cfl_b * dx / surf).min(1.0) } else { 1.0 };
                        if h1 > 0.0 {
                            catch_up = std::array::from_fn(|r| lag * f / h1 * a0[r]);
                        }
                    }
                    b.vel = [b.vel[0] + dv[0], b.vel[1] + dv[1]];
                    b.omega += dv[2];
                }
                let before = self.bodies[k].clone();
                {
                    let b = &mut self.bodies[k];
                    let (v, w) = (b.vel, b.omega);
                    b.vel = [v[0] + catch_up[0], v[1] + catch_up[1]];
                    b.omega = w + catch_up[2];
                    b.advance(h1);
                    b.vel = v;
                    b.omega = w;
                }
                if let Some(q) = self.bodies[k].pivot {
                    // centre qui tourne autour du pivot : sa vitesse suit
                    let (r, w) = (sub(self.bodies[k].pos, q), self.bodies[k].omega);
                    self.bodies[k].vel = [-w * r[1], w * r[0]];
                }
                // (les contacts, mp_contacts.rs, repoussent le corps ; sécurité si un pas l'enfonce quand même de plus d'une demi-maille)
                if self.body_blocked(k, lx, ly) {
                    self.bodies[k] = before;
                    self.bodies[k].vel = [0.0, 0.0];
                    self.bodies[k].omega = 0.0;
                    // (arrêté : il repart comme au départ, `kick_dt`)
                    self.bodies[k].kick_dt = None;
                    self.bodies[k].kick_start = None;
                }
            } else {
                self.bodies[k].move_imposed(t0, t1);
                // (rendu libre plus tard, il repartirait comme au départ)
                self.bodies[k].kick_dt = None;
                self.bodies[k].kick_start = None;
            }
            // accélération sur le pas (variables ax, ay des formules)
            let b = &mut self.bodies[k];
            if h_acc > 0.0 {
                b.acc = [(b.vel[0] - b.last_vel[0]) / h_acc, (b.vel[1] - b.last_vel[1]) / h_acc];
            }
            b.last_vel = b.vel;
        }
        // moteurs des liaisons : leur cible avance avec le temps du pas, avant que les corps n'y soient ramenés
        for j in self.joints.iter_mut().filter(|j| !j.broken) {
            if let Some(w) = j.motor {
                j.motor_at += w * (t1 - t0);
            }
        }
        // corps reliés par des liaisons (mp_links.rs) : ramenés sur elles, l'écart du pas (ordre h² |V|²/R) corrigé
        self.project_links();
        self.update_body_fractions();
        let carried = self.carry_fluid(&old, &old_owner, &old_shared, &poses, t1 - t0, band);
        if self.has_free_bodies() {
            self.update_contact_springs(t1 - t0);
        }
        carried
    }

    /// le corps k s'enfonce-t-il de plus d'une demi-maille hors du domaine ou dans une maille solide ?
    fn body_blocked(&self, k: usize, lx: f64, ly: f64) -> bool {
        let poly = self.bodies[k].world_vertices();
        let h = 0.5 * self.dx;
        if poly.iter().any(|p| p[0] < -h || p[1] < -h || p[0] > lx + h || p[1] > ly + h) {
            return true;
        }
        if !self.solid.iter().any(|&s| s >= 0) {
            return false;
        }
        let f = body_fractions(std::slice::from_ref(&self.bodies[k]), self.nx, self.ny, self.dx);
        f.iter().enumerate().any(|(c, &a)| a > 0.25 && self.is_solid(c))
    }

    /// Maille du côté du fluide d'une maille c que les corps couvrent en partie : la voisine du côté opposé aux corps (direction
    /// −∇α_corps), ni solide ni entièrement couverte — celle dont la pression agit sur le morceau du bord d'un corps dans c
    /// (`body_couplings`). None s'il n'y en a pas.
    pub(crate) fn push_target(&self, c: usize) -> Option<usize> {
        let (nx, ny) = (self.nx, self.ny);
        let cap = 1.0 - FLUID_TRACE;
        let al = |s: &Self, i: isize, j: isize, own: f64| -> f64 {
            if i < 0 || j < 0 || i >= nx as isize || j >= ny as isize { own } else { s.body_frac[j as usize * nx + i as usize] }
        };
        let (i, j) = ((c % nx) as isize, (c / nx) as isize);
        let own = self.body_frac[c];
        // direction qui s'éloigne du corps
        let g = [-(al(self, i + 1, j, own) - al(self, i - 1, j, own)), -(al(self, i, j + 1, own) - al(self, i, j - 1, own))];
        if g[0].abs() + g[1].abs() < 1e-12 {
            return None;
        }
        // (deux directions à égalité aux arrondis près — bord à 45°, sur la diagonale d'un disque centré sur un nœud — : la première
        // de la liste l'emporte, de chaque côté. Sans tolérance, l'arrondi des fractions départageait une maille et sa symétrique
        // différemment, et un disque qui sédimente au milieu d'une cuve, poussé de biais dès le premier pas, tournait et dérivait)
        let tol = 1e-9 * (g[0].abs() + g[1].abs());
        let mut best: Option<(usize, f64)> = None;
        for (di, dj) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
            let (ii, jj) = (i + di, j + dj);
            if ii < 0 || jj < 0 || ii >= nx as isize || jj >= ny as isize {
                continue;
            }
            let n = jj as usize * nx + ii as usize;
            if self.is_solid(n) || self.body_frac[n] >= cap {
                continue;
            }
            let score = g[0] * di as f64 + g[1] * dj as f64;
            if score > 0.0 && best.map_or(true, |(_, s)| score > s + tol) {
                best = Some((n, score));
            }
        }
        best.map(|(n, _)| n)
    }

    /// Fluide porté par les corps pendant leur pas (SOLID.md § 8). Le transport des masses a fait passer le débit RELATIF aux
    /// corps, u − A V (`body_attached_flux`) ; le fluide qui avance avec un corps passe ensuite chaque face intérieure :
    /// P = dt dx V̄ (faces que le corps portait au début du pas) − B, V̄ la vitesse normale moyenne du corps sur le pas au centre de
    /// la face, B l'aire exacte du corps qui a passé la face pendant le pas. Le débit total du fluide est celui du mélange moins
    /// celui du corps : la place qu'un corps prend ou rend à une maille est compensée exactement, face par face, et il ne reste au
    /// bilan de volume que la divergence de la vitesse du mélange, que la projection tient (`body_mixture_extra`). Dans un
    /// écoulement qui suit le corps, P est le fluide qui passe la part ouverte de la face : rien à corriger, aucune pression
    /// parasite. (Le déplacement d'avant poussait toute la place prise dans une maille vers UNE voisine : juste en somme, faux
    /// maille par maille, et la projection corrigeait l'écart — pression de ±10 ½ρU²d sur un disque qui suit le courant dans l'eau,
    /// selon sa position dans la maille ; traînée d'un disque tiré 30 % trop forte.)
    ///
    /// B : le corps va de sa position de début de pas à celle de fin par un mouvement rigide M. Les points du corps de début de pas
    /// qui passent le côté a → b d'une maille (sens trigonométrique, donc vers l'extérieur) remplissent la chaîne du quadrilatère
    /// (a, b, T b, T a), T = M⁻¹ ; ces chaînes pavent la différence entre la maille et son image par T. La somme sur les quatre
    /// côtés est donc exactement la place que le corps rend à la maille, et une face couverte tout le pas a B = dt dx V̄ (P = 0).
    ///
    /// Masses et énergies passent de la maille amont (au sens de P) à l'autre, en proportion ; une maille ne donne pas plus que son
    /// fluide moins la trace FLUID_TRACE. Retourne V̄ aux faces portées au début du pas et, par maille, la place prise par les corps
    /// que les faces n'ont pas vue passer (en fraction de maille : là où la matière d'un corps passe le bord d'un autre, le long
    /// d'une paroi solide) ; None si aucun corps n'a bougé.
    fn carry_fluid(
        &mut self,
        old: &[f64],
        old_owner: &[i32],
        old_shared: &SharedCells,
        poses: &[([f64; 2], f64)],
        dt: f64,
        band: Option<(&[usize], &[bool])>,
    ) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        if !(dt > 0.0) || poses.len() != self.bodies.len() || old.len() != nx * ny {
            return None;
        }
        let a2 = dx * dx;
        let eps = 1e-14 * a2;
        let cap = 1.0 - FLUID_TRACE;
        let (mut pu, mut pv) = (vec![0.0; (nx + 1) * ny], vec![0.0; nx * (ny + 1)]);
        let (mut cu, mut cv) = (vec![0.0; (nx + 1) * ny], vec![0.0; nx * (ny + 1)]);
        // aire des corps entrée dans chaque maille par ses faces (fraction de maille)
        let mut through = vec![0.0; nx * ny];
        let (mut fu, mut fv): (Vec<usize>, Vec<usize>) = (vec![], vec![]);
        // mailles entièrement ou presque couvertes en fin de pas, près des corps qui ont bougé
        let mut covered: Vec<usize> = vec![];
        // part du corps k dans la face pa → pb entre les mailles a et b au début du pas (`for_face_shares` ; polygones `starts`,
        // plus bas)
        let share0 = |starts: &[Vec<Vec<[f64; 2]>>], a: usize, b: usize, pa: [f64; 2], pb: [f64; 2], k: usize| -> f64 {
            let mut w = 0.0;
            for_face_shares(old, old_owner, old_shared, starts, Some(a), Some(b), [pa, pb], |kk, x| {
                if kk == k {
                    w += x
                }
            });
            w
        };
        let ci = |x: f64, n: usize| ((x / dx).floor().max(0.0) as usize).min(n - 1);
        // corps qui se chevauchent (groupes de contact différents) : le fluide voit leur union. Les corps bougent l'un après l'autre
        // (ceux d'avant déjà en fin de pas, ceux d'après encore au début) et seul compte ce qui passe une face hors des autres : la
        // matière d'un corps qui traverse une face dans un autre ne déplace pas de fluide (comptée, elle faisait circuler du fluide
        // dans la partie commune — pointes de pression, pendules qui divergeaient en se croisant). Le reste du changement de l'union,
        // la partie commune qui grandit ou rétrécit, passe par la fermeture (le compenser en déplaçant du fluide vers la maille du
        // côté du fluide remplissait de fluide des mailles que l'union couvre presque entièrement)
        // (morceaux convexes de chaque corps — un, sauf corps composé —, en fin et en début de pas)
        let ends: Vec<Vec<Vec<[f64; 2]>>> = self.bodies.iter().map(|b| b.world_pieces()).collect();
        let starts: Vec<Vec<Vec<[f64; 2]>>> = self
            .bodies
            .iter()
            .zip(poses)
            .zip(&ends)
            .map(|((b, &(p0, a0)), v1)| {
                let (s, c) = (a0 - b.angle).sin_cos();
                v1.iter()
                    .map(|piece| {
                        piece
                            .iter()
                            .map(|&x| {
                                let r = sub(x, b.pos);
                                [p0[0] + c * r[0] - s * r[1], p0[1] + s * r[0] + c * r[1]]
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let bb_ends: Vec<Vec<[f64; 4]>> = ends.iter().map(|v| v.iter().map(|p| bbox_of(p.iter().copied())).collect()).collect();
        let bb_starts: Vec<Vec<[f64; 4]>> = starts.iter().map(|v| v.iter().map(|p| bbox_of(p.iter().copied())).collect()).collect();
        let mut moved = false;
        for k in 0..self.bodies.len() {
            let (p0, a0) = poses[k];
            let b = &self.bodies[k];
            if p0 == b.pos && a0 == b.angle {
                continue;
            }
            moved = true;
            // les autres corps pendant son mouvement
            let others: Vec<(&[[f64; 2]], [f64; 4])> = (0..self.bodies.len())
                .filter(|&j| j != k)
                .flat_map(|j| {
                    let (v, bb) = if j < k { (&ends[j], &bb_ends[j]) } else { (&starts[j], &bb_starts[j]) };
                    v.iter().zip(bb).map(|(p, b)| (p.as_slice(), *b))
                })
                .collect();
            // T : position de fin de pas → position de début de pas du même point du corps
            let p1 = b.pos;
            let (s, c) = (a0 - b.angle).sin_cos();
            let tmap = |x: [f64; 2]| -> [f64; 2] {
                let r = sub(x, p1);
                [p0[0] + c * r[0] - s * r[1], p0[1] + s * r[0] + c * r[1]]
            };
            let poly1 = b.world_vertices();
            let poly0: Vec<[f64; 2]> = poly1.iter().map(|&x| tmap(x)).collect();
            // (morceaux du corps au début du pas et leurs boîtes : l'aire balayée est leur somme, ils sont disjoints)
            let pieces0: Vec<(&[[f64; 2]], [f64; 4])> = starts[k].iter().zip(&bb_starts[k]).map(|(p, b)| (p.as_slice(), *b)).collect();
            let bb = bbox_of(poly0.iter().chain(poly1.iter()).copied());
            let (i0, i1) = (ci(bb[0], nx).saturating_sub(1), (ci(bb[2], nx) + 1).min(nx - 1));
            let (j0, j1) = (ci(bb[1], ny).saturating_sub(1), (ci(bb[3], ny) + 1).min(ny - 1));
            covered.extend((j0..=j1).flat_map(|j| (i0..=i1).map(move |i| j * nx + i)).filter(|&c| self.body_frac[c] >= 1.0 - NEARLY_CLOSED));
            // (P sur la face, V̄ si le corps y a une part, aire du corps qui l'a passée) pour le côté pa → pb sortant de la maille `lo`
            // vers `hi`
            let face = |lo: usize, hi: usize, pa: [f64; 2], pb: [f64; 2]| -> Option<(f64, Option<f64>, f64)> {
                if self.is_solid(lo) || self.is_solid(hi) {
                    return None;
                }
                let w0 = share0(&starts, lo, hi, pa, pb, k);
                let fb = bbox_of([pa, pb]);
                let near: Vec<&[[f64; 2]]> = others
                    .iter()
                    .filter(|(_, ob)| ob[0] <= fb[2] && ob[2] >= fb[0] && ob[1] <= fb[3] && ob[3] >= fb[1])
                    .map(|(v, _)| *v)
                    .collect();
                let pieces = if near.is_empty() { vec![(0.0, 1.0)] } else { segment_outside(pa, pb, &near) };
                let mut swept = 0.0;
                for (t0, t1) in pieces {
                    let (qa, qb) = (lerp(pa, pb, t0), lerp(pa, pb, t1));
                    let quad = [qa, qb, tmap(qb), tmap(qa)];
                    swept += pieces0.iter().map(|(p, b0)| chain_area_in(p, *b0, &quad, eps)).sum::<f64>();
                }
                // (sa part de la vitesse du mélange, `for_face_shares` : celle de la face dans la partie commune avec un autre corps est
                // déjà nulle)
                let full = if w0 > 0.0 { w0 * polygon_area(&[pa, pb, tmap(pb), tmap(pa)]) } else { 0.0 };
                if swept == 0.0 && w0 == 0.0 {
                    return None;
                }
                Some((full - swept, (w0 > 0.0).then(|| full / (dt * dx)), swept))
            };
            // faces u (i, j), 1 ≤ i < nx : côté vers le haut, sortant de la maille de gauche
            for j in j0..=j1 {
                for i in i0.max(1)..=(i1 + 1).min(nx - 1) {
                    let (x, y) = (i as f64 * dx, j as f64 * dx);
                    if let Some((p, vbar, sw)) = face(j * nx + i - 1, j * nx + i, [x, y], [x, y + dx]) {
                        let f = j * (nx + 1) + i;
                        pu[f] += p;
                        through[j * nx + i - 1] -= sw / a2;
                        through[j * nx + i] += sw / a2;
                        if let Some(v) = vbar {
                            cu[f] += v;
                        }
                        fu.push(f);
                    }
                }
            }
            // faces v (i, j), 1 ≤ j < ny : côté vers la gauche, sortant de la maille du bas
            for j in j0.max(1)..=(j1 + 1).min(ny - 1) {
                for i in i0..=i1 {
                    let (x, y) = (i as f64 * dx, j as f64 * dx);
                    if let Some((p, vbar, sw)) = face((j - 1) * nx + i, j * nx + i, [x + dx, y], [x, y]) {
                        let f = j * nx + i;
                        pv[f] += p;
                        through[(j - 1) * nx + i] -= sw / a2;
                        through[j * nx + i] += sw / a2;
                        if let Some(v) = vbar {
                            cv[f] += v;
                        }
                        fv.push(f);
                    }
                }
            }
        }
        if !moved {
            return None;
        }
        // place prise par les corps que les faces n'ont pas vue passer : changement de l'union moins l'aire entrée par les faces
        let mut unseen: Vec<f64> = (0..nx * ny)
            .map(|c| if self.is_solid(c) { 0.0 } else { self.body_volume(c) - old[c].min(cap) - through[c] })
            .collect();
        fu.sort_unstable();
        fu.dedup();
        fv.sort_unstable();
        fv.dedup();
        // transferts (donneuse, receveuse, volume en fraction de maille)
        let mut tr: Vec<(usize, usize, f64)> = Vec::with_capacity(fu.len() + fv.len());
        for &f in &fu {
            let x = pu[f] / a2;
            let (i, j) = (f % (nx + 1), f / (nx + 1));
            let (l, r) = (j * nx + i - 1, j * nx + i);
            if x > 0.0 {
                tr.push((l, r, x));
            } else if x < 0.0 {
                tr.push((r, l, -x));
            }
        }
        for &f in &fv {
            let x = pv[f] / a2;
            let (i, j) = (f % nx, f / nx);
            let (d, u) = ((j - 1) * nx + i, j * nx + i);
            if x > 0.0 {
                tr.push((d, u, x));
            } else if x < 0.0 {
                tr.push((u, d, -x));
            }
        }
        tr.sort_by_key(|t| t.0);
        // part q du fluide de chaque donneuse (toutes ses faces ensemble : au plus son fluide moins la trace), et ce qu'elle donne,
        // lus avant tout transfert
        let (np, ng) = (self.mass.len(), self.eg.len());
        let w = np + ng + 1;
        let mut amt: Vec<f64> = Vec::with_capacity(tr.len() * w);
        let mut qs: Vec<f64> = Vec::with_capacity(tr.len());
        let mut k = 0;
        while k < tr.len() {
            let d = tr[k].0;
            let e = k + tr[k..].iter().take_while(|t| t.0 == d).count();
            let vd = self.cell_volume(d, self.p[d]) - self.body_volume(d);
            let out: f64 = tr[k..e].iter().map(|t| t.2).sum();
            let s = if vd > FLUID_TRACE && out > 0.0 { ((vd - FLUID_TRACE) / out).min(1.0) / vd } else { 0.0 };
            for t in &tr[k..e] {
                let q = s * t.2;
                qs.push(q);
                amt.extend((0..np).map(|kk| self.mass[kk][d] * q));
                amt.extend((0..ng).map(|g| self.eg[g][d] * q));
                amt.push(self.e[d] * q);
            }
            k = e;
        }
        // (receveuse qui sort d'un corps, donneuse, volume)
        let mut fresh: Vec<(usize, usize, f64)> = vec![];
        for (t, &(d, r, vol)) in tr.iter().enumerate() {
            let q = qs[t];
            if !(q > 0.0) {
                continue;
            }
            let m = &amt[t * w..(t + 1) * w];
            for kk in 0..np {
                let a = self.alpha[kk][d];
                self.mass[kk][d] -= m[kk];
                self.mass[kk][r] += m[kk];
                self.count_transfer(kk, d, r, q * a, m[kk]);
            }
            for g in 0..ng {
                self.eg[g][d] -= m[np + g];
                self.eg[g][r] += m[np + g];
            }
            self.e[d] -= m[np + ng];
            self.e[r] += m[np + ng];
            if old[r] >= cap && self.body_frac[r] < cap {
                fresh.push((r, d, vol));
            }
        }
        // maille qui sort d'un corps : sa pression (non résolue tant qu'elle était couverte, `body_trace`) est celle de la maille qui
        // lui donne le plus de fluide
        fresh.sort_by(|a, b| a.0.cmp(&b.0).then(b.2.total_cmp(&a.2)));
        fresh.dedup_by_key(|f| f.0);
        for (r, d, _) in fresh {
            self.p[r] = self.p[d];
        }
        // maille entièrement ou presque couverte en fin de pas (place de fluide sous `NEARLY_CLOSED`) qui garde plus du double de sa
        // place : n'y reste que sa place. Le reste de son fluide — l'écart de volume qu'elle n'a pas pu corriger par des faces qui se
        // fermaient — passe à la voisine du côté du fluide, où la projection le corrige (resté dans la maille, hors de la résolution,
        // il manquait au reste du domaine : niveau de pression d'une cuve fermée d'eau qui partait à ±3.6 MPa, eau 2000 fois la trace
        // dans un disque tiré ; dans une maille presque fermée, l'air pincé entre deux blocs de groupes différents dont les faces se
        // rejoignent d'un coup montait à 2.5 bar : couple de 3.6 N·m/m en un pas, bloc basculé de 16°).
        // Le volume en trop est celui du fluide à la plus basse des deux pressions, et la maille prend cette pression : une poche
        // déjà comprimée par la projection rend aussi son fluide (évalué à sa propre pression, son volume restait sous le double de
        // sa place ; moteur à air comprimé, 3 s : pas refaits pour état invalide 8 → 1, AUDIT.md N2)
        covered.sort_unstable();
        covered.dedup();
        let open = 1.0 - NEARLY_CLOSED;
        for c in covered {
            if self.is_solid(c) || self.body_frac[c] < open {
                continue;
            }
            // (place de fluide : la trace dans une maille entièrement couverte)
            let room = 1.0 - self.body_volume(c);
            let (i, j) = (c % nx, c / nx);
            let n = self.push_target(c).filter(|&m| self.body_frac[m] < open).or_else(|| {
                [(i + 1, j), (i.wrapping_sub(1), j), (i, j + 1), (i, j.wrapping_sub(1))]
                    .into_iter()
                    .filter(|&(ii, jj)| ii < nx && jj < ny)
                    .map(|(ii, jj)| jj * nx + ii)
                    .filter(|&m| !self.is_solid(m) && self.body_frac[m] < open)
                    .min_by(|&a, &b| self.body_frac[a].total_cmp(&self.body_frac[b]))
            });
            let Some(n) = n else { continue };
            let pe = self.p[c].min(self.p[n]);
            let vd = self.cell_volume(c, pe) - self.body_volume(c);
            if !(vd > 2.0 * room) {
                continue;
            }
            let q = (vd - room) / vd;
            for kk in 0..np {
                let m = self.mass[kk][c] * q;
                let a = self.alpha[kk][c];
                self.mass[kk][c] -= m;
                self.mass[kk][n] += m;
                self.count_transfer(kk, c, n, q * a, m);
            }
            for g in 0..ng {
                let e = self.eg[g][c] * q;
                self.eg[g][c] -= e;
                self.eg[g][n] += e;
            }
            let e = self.e[c] * q;
            self.e[c] -= e;
            self.e[n] += e;
            self.p[c] = pe;
        }
        // maille dont le fluide n'occupe plus la moitié de sa place : un corps lui en a rendu sans qu'une face y porte de fluide (la
        // pièce d'un mécanisme qui découvre une maille qu'une autre couvrait, `unseen` < 0), ou ses donneuses n'avaient que leur trace.
        // Elle reçoit de quoi la remplir de la maille du côté du fluide la plus proche qui soit remplie au moins à moitié : une
        // voisine, ou, au fond d'une poche de telles mailles, la première atteinte de proche en proche à travers la poche. Une
        // donneuse cède au plus la moitié de son fluide, partagée entre les mailles qu'elle remplit au prorata de leur manque ; le
        // fluide compte aux débits de chaque face du chemin, et l'écart de place passe à la donneuse (`unseen` : fermeture et travail
        // de pression — c'est son fluide qui se détend). Sans cela, la projection ne la remplissait qu'en fin de pas, après la
        // conduction explicite : dans un moteur à vilebrequin, une maille rouverte avec 4e-11 de fluide pour 8e-3 de place (capacité
        // quasi nulle derrière des faces ouvertes) demandait 890 000 sous-pas de conduction, bornés à 2000, et rendait des NaN dans
        // tout le domaine ; au fond d'une poche, que sa voisine presque vide ne remplissait pas, 48 000. Une maille ainsi vidée puis
        // recouverte perdait sa trace
        let n = nx * ny;
        let fluid_vol = |c: usize| self.cell_volume(c, self.p[c]) - self.body_volume(c);
        // (bande de mailles : la maille et ses voisines y sont)
        let in_band = |c: usize| {
            band.map_or(true, |(_, m)| {
                let (i, j) = (c % nx, c / nx);
                m[c] && (i == 0 || m[c - 1]) && (i + 1 == nx || m[c + 1]) && (j == 0 || m[c - nx]) && (j + 1 == ny || m[c + nx])
            })
        };
        let needy: Vec<usize> = (0..n)
            .filter(|&c| {
                in_band(c)
                    && !self.is_solid(c)
                    && !self.pinned(c)
                    && (self.body_frac[c] > 0.0 || old[c] > 0.0)
                    && fluid_vol(c) < 0.5 * (1.0 - self.body_volume(c))
            })
            .collect();
        if !needy.is_empty() {
            const NONE: usize = usize::MAX;
            let fluid_side = |m: usize| !self.is_solid(m) && !self.pinned(m) && !self.body_trace(m);
            let rich = |m: usize| fluid_side(m) && fluid_vol(m) >= 0.5 * (1.0 - self.body_volume(m));
            let neighbours = |c: usize| {
                let (i, j) = (c % nx, c / nx);
                [(i + 1, j), (i.wrapping_sub(1), j), (i, j + 1), (i, j.wrapping_sub(1))]
                    .into_iter()
                    .filter(|&(ii, jj)| ii < nx && jj < ny)
                    .map(move |(ii, jj)| jj * nx + ii)
            };
            let mut is_needy = vec![false; n];
            for &c in &needy {
                is_needy[c] = true;
            }
            // donneuse de chaque maille, et voisine d'où lui vient son fluide
            let (mut root, mut parent) = (vec![NONE; n], vec![NONE; n]);
            // une voisine donneuse : celle du côté opposé aux corps, sinon la moins couverte
            let mut layer: Vec<usize> = vec![];
            for &c in &needy {
                let d = self.push_target(c).filter(|&m| rich(m)).or_else(|| {
                    neighbours(c).filter(|&m| rich(m)).min_by(|&a, &b| self.body_frac[a].total_cmp(&self.body_frac[b]))
                });
                if let Some(d) = d {
                    (root[c], parent[c]) = (d, d);
                    layer.push(c);
                }
            }
            // au fond d'une poche : de proche en proche, par des mailles de la poche du côté du fluide
            while !layer.is_empty() {
                let mut next = vec![];
                for &p in &layer {
                    if !fluid_side(p) {
                        continue;
                    }
                    for m in neighbours(p) {
                        if is_needy[m] && root[m] == NONE {
                            (root[m], parent[m]) = (root[p], p);
                            next.push(m);
                        }
                    }
                }
                layer = next;
            }
            // manque de chaque maille ; une donneuse en cède au plus la moitié de son fluide
            let mut demand = vec![0.0; n];
            for &c in &needy {
                if root[c] != NONE {
                    demand[root[c]] += 1.0 - self.body_volume(c) - fluid_vol(c);
                }
            }
            let plan: Vec<(usize, usize, f64)> = needy
                .iter()
                .filter(|&&c| root[c] != NONE)
                .map(|&c| {
                    let s = root[c];
                    let need = 1.0 - self.body_volume(c) - fluid_vol(c);
                    (c, s, need * (0.5 * fluid_vol(s) / demand[s]).min(1.0))
                })
                .collect();
            for (c, s, got) in plan {
                // (part du fluide qui reste à la donneuse : ses cessions précédentes l'ont réduit d'autant)
                let vc = self.cell_volume(c, self.p[c]) - self.body_volume(c);
                let vs = self.cell_volume(s, self.p[s]) - self.body_volume(s);
                if !(got > 0.0 && vs > 0.0) {
                    continue;
                }
                let q = (got / vs).min(1.0);
                for kk in 0..np {
                    let m = self.mass[kk][s] * q;
                    let a = self.alpha[kk][s];
                    self.mass[kk][s] -= m;
                    self.mass[kk][c] += m;
                    let mut b = c;
                    while b != s {
                        self.count_transfer(kk, parent[b], b, q * a, m);
                        b = parent[b];
                    }
                }
                for g in 0..ng {
                    let e = self.eg[g][s] * q;
                    self.eg[g][s] -= e;
                    self.eg[g][c] += e;
                }
                let e = self.e[s] * q;
                self.e[s] -= e;
                self.e[c] += e;
                // (son reste de fluide, négligeable, prend la pression de la donneuse : celle d'une maille couverte n'était pas résolue)
                if vc < got {
                    self.p[c] = self.p[s];
                }
                unseen[c] += got;
                unseen[s] -= got;
            }
        }
        // (GPU, milieu du pas, `band` donné : l'appelant relève d'abord les mailles où les corps ont porté du fluide — les seules à
        // renvoyer —, puis refait les propriétés ; `move_bodies_mid_step`)
        if band.is_none() {
            self.refresh();
        }
        Some((cu, cv, unseen))
    }

    /// Pression des mailles entièrement couvertes que traverse le bord d'un corps : sa partie cachée dans un autre corps (d'un autre
    /// groupe de contact, qu'il traverse, ou une pièce d'un mécanisme qui en recouvre une autre). Aucun fluide n'y touche, et la
    /// pression de ces mailles, hors de la résolution (`body_trace`), datait du moment où elles ont été couvertes. Elle devient celle
    /// du fluide le plus proche — moyenne des mailles découvertes atteintes au plus petit nombre de pas de maille en maille —, plus
    /// l'écart hydrostatique : le bord caché est baigné comme si le corps passait dans un autre plan, et un bord fermé sous une
    /// pression uniforme ne reçoit aucune force. (Avec la pression périmée, la détente de l'air d'une cuve fermée — 2.7 % quand un
    /// bloc entre dans un autre — poussait le bloc caché.) Sans recouvrement, rien ne change.
    pub(crate) fn refresh_hidden_pressure(&mut self) {
        let nb = self.bodies.len();
        // (deux corps au moins dont les cercles englobants se recoupent)
        let near = (0..nb).any(|k| {
            (k + 1..nb).any(|l| {
                let (a, b) = (&self.bodies[k], &self.bodies[l]);
                let d = sub(a.pos, b.pos);
                d[0].hypot(d[1]) < a.shape.radius() + b.shape.radius()
            })
        });
        if !near {
            return;
        }
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        let mut hidden: Vec<usize> = vec![];
        for b in &self.bodies {
            for (c, _, _) in outline_pieces(&b.world_outline(), nx, ny, dx) {
                if !self.is_solid(c) && self.body_trace(c) {
                    hidden.push(c);
                }
            }
        }
        if hidden.is_empty() {
            return;
        }
        hidden.sort_unstable();
        hidden.dedup();
        let g = self.gravity;
        let centre = |c: usize| [((c % nx) as f64 + 0.5) * dx, ((c / nx) as f64 + 0.5) * dx];
        let mut stamp = vec![0u32; nx * ny];
        let mut out = Vec::with_capacity(hidden.len());
        for (k, &c) in hidden.iter().enumerate() {
            let tag = k as u32 + 1;
            stamp[c] = tag;
            let mut front = vec![c];
            let xc = centre(c);
            while !front.is_empty() {
                let (mut next, mut sum, mut cnt) = (vec![], 0.0, 0usize);
                for &f in &front {
                    let (i, j) = (f % nx, f / nx);
                    for (ii, jj) in [(i + 1, j), (i.wrapping_sub(1), j), (i, j + 1), (i, j.wrapping_sub(1))] {
                        if ii >= nx || jj >= ny {
                            continue;
                        }
                        let n = jj * nx + ii;
                        if stamp[n] == tag || self.is_solid(n) {
                            continue;
                        }
                        stamp[n] = tag;
                        if self.body_trace(n) {
                            next.push(n);
                        } else {
                            let xn = centre(n);
                            sum += self.p[n] + self.rho_mix[n] * (g[0] * (xc[0] - xn[0]) + g[1] * (xc[1] - xn[1]));
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    out.push((c, sum / cnt as f64));
                    break;
                }
                front = next;
            }
        }
        for (c, v) in out {
            self.p[c] = v;
        }
    }

    /// Sensibilités du volume que le corps k apporte aux mailles à sa vitesse généralisée (X, Y, θ) :
    /// J_m = −dx Σ_f s_mf w_kf (1 − A_f) e_f sur les faces intérieures entre deux mailles non solides où il a une part w_kf
    /// (`face_shares` ; s_mf = +1 si f sort de m ; e_f : vitesse normale au centre de f d'un mouvement unité), plus H_m, la place
    /// que sa matière prend ou rend en passant le bord d'un autre corps (`body_overlap_sensitivities`). J_m·V/dx² est l'opposé de
    /// la divergence de (1 − A) V (`body_mixture_extra`) dans la maille m, moins la source de recouvrement : le volume que le
    /// corps y apporte par unité de temps. Une maille entièrement couverte a J = 0 (mouvement rigide).
    fn body_face_sensitivities(&self, k: usize) -> Vec<(usize, [f64; 3])> {
        use std::collections::BTreeMap;
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        let gc = self.bodies[k].pos;
        let bb = bbox_of(self.bodies[k].world_vertices());
        let ci = |x: f64, n: usize| ((x / dx).floor().max(0.0) as usize).min(n - 1);
        let (i0, i1) = (ci(bb[0], nx).saturating_sub(1), (ci(bb[2], nx) + 1).min(nx - 1));
        let (j0, j1) = (ci(bb[1], ny).saturating_sub(1), (ci(bb[3], ny) + 1).min(ny - 1));
        let mut acc: BTreeMap<usize, [f64; 3]> = BTreeMap::new();
        // face portée par k entre `lo` et `hi` (sortante de lo), part du corps s, direction généralisée e
        let mut add = |lo: usize, hi: usize, s: f64, e: [f64; 3]| {
            let w = dx * s;
            let a = acc.entry(lo).or_insert([0.0; 3]);
            for r in 0..3 {
                a[r] -= w * e[r];
            }
            let h = acc.entry(hi).or_insert([0.0; 3]);
            for r in 0..3 {
                h[r] += w * e[r];
            }
        };
        for j in j0..=j1 {
            for i in i0.max(1)..=(i1 + 1).min(nx - 1) {
                let (a, c) = (j * nx + i - 1, j * nx + i);
                if self.is_solid(a) || self.is_solid(c) {
                    continue;
                }
                let s = (1.0 - self.u_open(i, j)) * self.face_share(Some(a), Some(c), self.u_face_seg(i, j), k);
                if s > 0.0 {
                    add(a, c, s, [1.0, 0.0, -((j as f64 + 0.5) * dx - gc[1])]);
                }
            }
        }
        for j in j0.max(1)..=(j1 + 1).min(ny - 1) {
            for i in i0..=i1 {
                let (a, c) = ((j - 1) * nx + i, j * nx + i);
                if self.is_solid(a) || self.is_solid(c) {
                    continue;
                }
                let s = (1.0 - self.v_open(i, j)) * self.face_share(Some(a), Some(c), self.v_face_seg(i, j), k);
                if s > 0.0 {
                    add(a, c, s, [0.0, 1.0, (i as f64 + 0.5) * dx - gc[0]]);
                }
            }
        }
        for (m, h) in self.body_overlap_sensitivities(k) {
            let a = acc.entry(m).or_insert([0.0; 3]);
            for r in 0..3 {
                a[r] += h[r];
            }
        }
        acc.into_iter().collect()
    }

    /// Corps qui se recouvrent (groupes de contact différents) : place que la matière du corps k prend ou rend aux mailles en passant
    /// le bord d'un autre corps l, sensibilités à sa vitesse généralisée (X, Y, θ) : H_m = Σ ∫ (n_l, (x − x_k) × n_l) dl sur les
    /// morceaux du bord des autres corps qui sont dans k (et hors des autres encore) dans la maille m, n_l normale sortante de l.
    /// H_m·V est la vitesse à laquelle l'union des corps grandit dans m de ce fait : la matière de k qui sort de l y ajoute de la
    /// place prise, celle qui y entre en rend. Les faces ne la voient pas — la part d'un corps de la vitesse du mélange s'arrête à
    /// la partie commune (`for_face_shares`), comme l'aire qui compte dans `carry_fluid` — : sans elle, la projection prenait la
    /// matière d'un bloc qui entre dans un autre pour de la place prise par la maille qu'il traverse et en chassait le fluide qui n'y
    /// était pas (maille-lame de 2 % de fluide le long du bloc remplie à 4 fois sa place, sa pression prêtée au bord caché faisait
    /// basculer le bloc). Vide sans recouvrement possible.
    pub(crate) fn body_overlap_sensitivities(&self, k: usize) -> Vec<(usize, [f64; 3])> {
        let nb = self.bodies.len();
        if nb < 2 || self.body_polys.len() != nb || self.body_outlines.len() != nb {
            return vec![];
        }
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        let polys = &self.body_polys;
        let bbs: Vec<[f64; 4]> = polys.iter().map(|v| bbox_of(v.iter().flatten().copied())).collect();
        let hit = |a: [f64; 4], b: [f64; 4]| a[0] <= b[2] && a[2] >= b[0] && a[1] <= b[3] && a[3] >= b[1];
        let gc = self.bodies[k].pos;
        let mut acc: std::collections::BTreeMap<usize, [f64; 3]> = std::collections::BTreeMap::new();
        for l in (0..nb).filter(|&l| l != k && hit(bbs[l], bbs[k])) {
            // (les autres corps encore : un morceau du bord de l dans k et dans un troisième ne change pas l'union)
            let rest: Vec<&[[f64; 2]]> =
                (0..nb).filter(|&m| m != k && m != l && hit(bbs[m], bbs[k])).flat_map(|m| polys[m].iter().map(|p| p.as_slice())).collect();
            for (c, p, q) in outline_pieces(&self.body_outlines[l], nx, ny, dx) {
                if self.is_solid(c) {
                    continue;
                }
                for (t0, t1) in segment_inside_pieces(p, q, &polys[k]) {
                    let (a, b) = (lerp(p, q, t0), lerp(p, q, t1));
                    let pieces = if rest.is_empty() { vec![(0.0, 1.0)] } else { segment_outside(a, b, &rest) };
                    for (s0, s1) in pieces {
                        let (pa, pb) = (lerp(a, b, s0), lerp(a, b, s1));
                        let nl = [pb[1] - pa[1], -(pb[0] - pa[0])];
                        let mid = [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])];
                        let e = acc.entry(c).or_insert([0.0; 3]);
                        e[0] += nl[0];
                        e[1] += nl[1];
                        e[2] += cross(sub(mid, gc), nl);
                    }
                }
            }
        }
        acc.into_iter().filter(|(_, h)| h.iter().any(|&x| x != 0.0)).collect()
    }

    /// Source de recouvrement de chaque maille (m²/s) : Σ_k H_k·V_k (`body_overlap_sensitivities`) aux vitesses actuelles des corps
    /// en mouvement, la place que prend l'union des corps là où leur matière passe le bord d'un autre corps. None sans recouvrement.
    pub(crate) fn body_overlap_source(&self) -> Option<Vec<f64>> {
        if self.bodies.len() < 2 {
            return None;
        }
        let mut src = vec![0.0; self.nx * self.ny];
        let mut any = false;
        for (k, b) in self.bodies.iter().enumerate() {
            if !b.is_moving() {
                continue;
            }
            let v = [b.vel[0], b.vel[1], b.omega];
            for (m, h) in self.body_overlap_sensitivities(k) {
                src[m] += h[0] * v[0] + h[1] * v[1] + h[2] * v[2];
                any = true;
            }
        }
        any.then_some(src)
    }

    /// Place que les corps en mouvement rendent au fluide de chaque maille pendant un pas dt, à leur position et leur vitesse
    /// actuelles (fraction de maille, négative quand ils en prennent) : dt × `body_room_rate`, celle que la projection prévoit et
    /// dont `pressure_work` compte le travail — 0 dans les mailles solides, épinglées ou entièrement couvertes, qu'il saute. None
    /// sans corps en mouvement.
    pub(crate) fn body_planned_room(&self, dt: f64) -> Option<Vec<f64>> {
        let extra = self.body_mixture_extra()?;
        let overlap = self.body_overlap_source();
        Some(
            (0..self.nx * self.ny)
                .map(|c| {
                    if self.is_solid(c) || self.pinned(c) || self.body_trace(c) {
                        return 0.0;
                    }
                    dt * self.body_room_rate(c, dt, Some(&extra), overlap.as_deref())
                })
                .collect(),
        )
    }

    /// Place que les corps en mouvement rendent au fluide de la maille c par unité de temps, à leur position et leur vitesse
    /// actuelles (fraction de maille par seconde, négative quand ils en prennent) : ∇·(1 − A) V − H/dx² (`extra` :
    /// `body_mixture_extra` ; `overlap` : `body_overlap_source`), celle que la projection prévoit pour le pas suivant, de durée
    /// estimée dt, et que le travail de pression compte. Bornée en dessous par la place de la maille : l'union des corps ne peut
    /// pas en prendre plus que la maille n'en a, la place de fin de pas reste au moins la trace FLUID_TRACE (1 − α + dt·taux ≥
    /// FLUID_TRACE, borne exacte de la géométrie). La prévision est linéaire — parts des corps aux faces et source de
    /// recouvrement — et, là où des pièces d'un mécanisme qui se recouvrent dans des plans différents se partagent une maille
    /// presque couverte, chacune y vaut jusqu'à 4.5e-4 de maille par pas quand leur union n'en change presque pas : elle prévoyait
    /// de prendre jusqu'à 220 fois la place de la maille (2e-6). La projection chassait ce volume, que la maille n'avait pas, par
    /// des faces ouvertes à 6e-6 : jusqu'à 3e8 Pa, Newton au plafond, pas refaits, dt de 2.3e-7 s (moteur à air comprimé,
    /// AUDIT.md N2).
    pub(crate) fn body_room_rate(&self, c: usize, dt: f64, extra: Option<&(Vec<f64>, Vec<f64>)>, overlap: Option<&[f64]>) -> f64 {
        let (i, j) = (c % self.nx, c / self.nx);
        let mut rate = extra.map_or(0.0, |(eu, ev)| self.divergence_of(eu, ev, i, j));
        if let Some(o) = overlap {
            rate -= o[c] / (self.dx * self.dx);
        }
        let room = 1.0 - self.body_volume(c) - FLUID_TRACE;
        if ROOM_BOUND_OFF.load(std::sync::atomic::Ordering::Relaxed) {
            return rate; // DIAGNOSTIC (AUDIT.md N2)
        }
        if dt > 0.0 { rate.max(-room.max(0.0) / dt) } else { rate }
    }

    /// vitesse maximale d'un point de la surface d'un corps (CFL)
    pub(crate) fn body_surface_speed(&self) -> f64 {
        self.bodies.iter().map(|b| b.vel[0].hypot(b.vel[1]) + b.omega.abs() * b.shape.radius()).fold(0.0, f64::max)
    }

    /// Force du fluide sur des corps FIXES évaluée sur l'état courant, comme la projection la donne à sa fin : −Σ J_m p_m (pression
    /// totale p + σ'), écart hydrostatique et frottement (`BodyCoupling::force`), la pression des mailles cachées dans un autre corps
    /// d'abord mise à jour (`refresh_hidden_pressure`). Pour le calcul GPU, dont la projection ne la donne pas : appelée à chaque
    /// relecture. Masses volumiques et vitesses de la fin du pas plutôt que du milieu de la projection : l'écart au CPU est d'un ordre
    /// dt. Corps fixes et à mouvement imposé (relevé) ; rien pour des corps libres (le GPU ne les calcule pas).
    pub(crate) fn refresh_fixed_body_forces(&mut self, dt: f64) {
        let n = self.nx * self.ny;
        if self.bodies.is_empty() || self.has_free_bodies() || self.p.len() != n {
            return;
        }
        if self.body_owner.len() != n {
            self.update_body_fractions();
        }
        if self.bodies.len() > 1 {
            self.refresh_hidden_pressure();
        }
        let pt: Vec<f64> = if self.sigma.len() == n { self.p.iter().zip(&self.sigma).map(|(a, b)| a + b).collect() } else { self.p.clone() };
        let nb = self.bodies.len();
        let (mut forces, mut visc) = (vec![[0.0; 3]; nb], vec![[0.0; 3]; nb]);
        for c in &self.body_couplings(dt) {
            let b = &self.bodies[c.body];
            let v = [b.vel[0], b.vel[1], b.omega];
            forces[c.body] = c.force(&pt, v);
            visc[c.body] = std::array::from_fn(|r| c.fu[r] - (0..3).map(|q| c.d[r][q] * v[q]).sum::<f64>());
        }
        self.body_force = forces;
        self.body_force_visc = visc;
        self.body_contact = vec![[0.0; 3]; nb];
        self.body_applied = vec![[0.0; 3]; nb];
    }

    /// Couplage de chaque corps avec la projection de ce pas (SOLID.md § 6.2, étape 3) ; `us`, `vs` : vitesses prédites, avant la
    /// pression.
    /// * Pression : chaque morceau du bord du corps compte pour la maille du côté du fluide (`push_target`) : force −Σ_m p_m J_m, plus
    ///   l'écart hydrostatique ρ_m g·(x − x_m) entre le centre de cette maille et le bord, intégré exactement le long du bord. La
    ///   poussée d'Archimède est ainsi exacte quelle que soit la position du corps dans ses mailles.
    /// * Corps libre : la projection résout pression et vitesse ENSEMBLE. Le volume qu'il apporte à chaque maille, l'opposé de la
    ///   divergence de la part du corps (1 − A) V de la vitesse du mélange (`faces`, `body_face_sensitivities`), dépend de sa vitesse
    ///   de fin de pas, elle-même de la force du bord : l'inertie du fluide qu'il pousse, sa « masse ajoutée », est implicite, sans
    ///   quoi un corps plus léger que l'eau serait instable (Causin, Gerbeau & Nobile 2005). La matrice prend la jacobienne exacte
    ///   du système couplé, le terme de rang faible (dt/dx²) F W Jᵀ (`BodyLowRank`, F : `faces`, J : `cells`), non symétrique :
    ///   GMRES le résout (`mp_pressure.rs`). (Une force par les faces seulement, système symétrique, étalait le corps : le premier
    ///   pas, qui rend la pression hydrostatique, poussait de 2.4 % de trop un corps aussi dense que l'eau. Le terme symétrique
    ///   F W Fᵀ seul, Newton approché, ne convergeait que linéairement : AUDIT.md N1.)
    /// * Frottement : contraintes visqueuses, sur la vitesse du mélange fluide + corps, intégrées sur la part du corps des faces qu'il
    ///   porte ; leur dépendance en V est implicite. (Un premier essai faisait payer au corps la quantité de mouvement que la
    ///   projection donne au fluide qu'il entraîne : c'était compter deux fois l'inertie de ce fluide, déjà dans la masse ajoutée de la
    ///   pression — masse ajoutée d'un disque lâché dans l'eau 1.4 à 1.9 fois trop forte.)
    pub(crate) fn body_couplings(&self, dt: f64) -> Vec<BodyCoupling> {
        use std::collections::BTreeMap;
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        let g = self.gravity;
        let mixture = if self.viscous { Some(self.mixture_velocity()) } else { None };
        // contacts des corps libres (mp_contacts.rs) : forces explicites, avec la pesanteur
        let (contact, contact_damp) = self.contact_forces(dt);
        let mut out = Vec::with_capacity(self.bodies.len());
        // morceaux convexes de tous les corps, pour la partie du bord d'un corps libre cachée dans un autre (ci-dessous)
        let polys: Vec<Vec<Vec<[f64; 2]>>> = if self.bodies.len() > 1 { self.bodies.iter().map(|b| b.world_pieces()).collect() } else { vec![] };
        let tol = 1e-9 * dx;
        let mut hidden: Vec<(f64, f64)> = vec![];
        for (k, b) in self.bodies.iter().enumerate() {
            let gc = b.pos;
            // 1. pression : sensibilités du bord, routées vers les mailles qui reçoivent le fluide balayé
            let outline = b.world_outline();
            let mut acc: BTreeMap<usize, [f64; 3]> = BTreeMap::new();
            let mut hydro = [0.0; 3];
            // sensibilité du morceau p → q (normale × longueur, et son moment) et sa part hydrostatique, rapportées à la maille m :
            // p(x) ≈ p_m + ρ_m g·(x − x_m) le long du morceau, force exacte (linéaire), couple par Simpson (quadratique)
            let piece = |m: usize, p: [f64; 2], q: [f64; 2]| -> ([f64; 3], [f64; 3]) {
                let nl = [q[1] - p[1], -(q[0] - p[0])];
                let mid = [0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])];
                let xm = [((m % nx) as f64 + 0.5) * dx, ((m / nx) as f64 + 0.5) * dx];
                let f = |x: [f64; 2]| g[0] * (x[0] - xm[0]) + g[1] * (x[1] - xm[1]);
                let rho = self.rho_mix[m];
                let fm = f(mid);
                let h = [
                    -(rho * fm * nl[0]),
                    -(rho * fm * nl[1]),
                    -(rho * (f(p) * cross(sub(p, gc), nl) + 4.0 * fm * cross(sub(mid, gc), nl) + f(q) * cross(sub(q, gc), nl)) / 6.0),
                ];
                ([nl[0], nl[1], cross(sub(mid, gc), nl)], h)
            };
            // corps libre : les corps qui peuvent le recouvrir (cercles englobants qui se coupent)
            let others: Vec<&[[f64; 2]]> = if b.is_free() && !polys.is_empty() {
                (0..self.bodies.len())
                    .filter(|&l| {
                        let o = &self.bodies[l];
                        let d = sub(b.pos, o.pos);
                        l != k && d[0].hypot(d[1]) < b.shape.radius() + o.shape.radius()
                    })
                    .flat_map(|l| polys[l].iter().map(|p| p.as_slice()))
                    .collect()
            } else {
                vec![]
            };
            for (c, p, q) in outline_pieces(&outline, nx, ny, dx) {
                // (morceau dans une maille solide, corps en contact : maille fluide voisine — même raison que hors du domaine)
                let c = if self.is_solid(c) {
                    let (i, j) = ((c % nx) as isize, (c / nx) as isize);
                    let near = [(1isize, 0isize), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)].iter().find_map(|&(di, dj)| {
                        let (ii, jj) = (i + di, j + dj);
                        (ii >= 0 && jj >= 0 && (ii as usize) < nx && (jj as usize) < ny && !self.is_solid(jj as usize * nx + ii as usize))
                            .then(|| jj as usize * nx + ii as usize)
                    });
                    match near {
                        Some(n) => n,
                        None => continue,
                    }
                } else {
                    c
                };
                // (morceau caché dans une maille entièrement couverte, au fond d'un autre corps qu'il traverse : il ne balaie aucun fluide,
                // sa maille, hors de la résolution, lui donne la pression prolongée du fluide voisin, `refresh_hidden_pressure`)
                // (morceau du bord dans une maille couverte au-delà de 1 − FLUID_TRACE PAR CE CORPS — son bord à moins de FLUID_TRACE·dx
                // d'une ligne de la grille — : la maille est hors de la projection, toutes ses faces fermées ; le morceau est en fait
                // posé sur la ligne et compte pour la maille fluide de l'autre côté, comme un morceau posé exactement sur elle
                // (`outline_pieces`). Sans cela, une plaque aux côtés sur les lignes de la grille prenait, dès que son bord passait
                // la ligne de 5e-9 m, la pression d'une maille isolée : sa force tombait à −1.7 fois son poids et elle coulait.)
                let trace = self.body_trace(c) && others.iter().any(|o| segment_inside_convex(p, q, o, tol).is_some());
                let m = if trace { c } else { self.push_target(c).unwrap_or(c) };
                // (corps libre dont une partie du morceau est cachée dans un autre corps — d'un autre groupe de contact — dans une maille
                // où reste du fluide : cette partie ne balaie aucun fluide, le fluide voit l'union des corps, dont le bord est la partie
                // découverte. Sa force est à la pression de sa maille au début de la projection : le bord reste fermé, une pression
                // uniforme n'y exerce aucune force.)
                hidden.clear();
                if !trace {
                    hidden.extend(others.iter().filter_map(|o| segment_inside_convex(p, q, o, tol)));
                }
                if hidden.is_empty() {
                    let (j, h) = piece(m, p, q);
                    let e = acc.entry(m).or_insert([0.0; 3]);
                    for r in 0..3 {
                        e[r] += j[r];
                        hydro[r] += h[r];
                    }
                    continue;
                }
                hidden.sort_by(|x, y| x.0.total_cmp(&y.0));
                let at = |t: f64| [p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])];
                // (t0, t1, caché ?) le long du morceau
                let mut parts: Vec<(f64, f64, bool)> = Vec::with_capacity(2 * hidden.len() + 1);
                let mut t = 0.0f64;
                for &(t0, t1) in &hidden {
                    let t0 = t0.max(t);
                    if t1 > t0 {
                        if t0 > t {
                            parts.push((t, t0, false));
                        }
                        parts.push((t0, t1, true));
                        t = t1;
                    }
                }
                if t < 1.0 {
                    parts.push((t, 1.0, false));
                }
                for (t0, t1, hid) in parts {
                    if hid {
                        let (j, h) = piece(c, at(t0), at(t1));
                        for r in 0..3 {
                            hydro[r] += h[r] - self.p[c] * j[r];
                        }
                    } else {
                        let (j, h) = piece(m, at(t0), at(t1));
                        let e = acc.entry(m).or_insert([0.0; 3]);
                        for r in 0..3 {
                            e[r] += j[r];
                            hydro[r] += h[r];
                        }
                    }
                }
            }
            let cells: Vec<(usize, [f64; 3])> = acc.into_iter().collect();
            // corps libre : volume qu'il apporte aux mailles, face par face
            let faces = if b.is_free() { self.body_face_sensitivities(k) } else { vec![] };
            // 2. frottement : contraintes visqueuses sur la part du corps w (1 − A) des faces (`face_shares`), F = Σ w (1 − A) dx² ∇·τ e_f
            // (forme volumique de ∮ τ·n dS : un mouvement rigide ne déforme pas, τ est nul à l'intérieur), τ calculé sur la vitesse
            // du mélange ; sa dépendance linéaire en V, F = F(Vⁿ) − D (V − Vⁿ), est implicite (stable même dans un fluide très visqueux)
            let (mut fu, mut d) = ([0.0f64; 3], [[0.0f64; 3]; 3]);
            if let Some((wu, wv)) = &mixture {
                let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
                for p in outline.iter().flatten() {
                    x0 = x0.min(p[0]);
                    y0 = y0.min(p[1]);
                    x1 = x1.max(p[0]);
                    y1 = y1.max(p[1]);
                }
                let ci = |x: f64, n: usize| ((x / dx).floor().max(0.0) as usize).min(n - 1);
                let (i0, i1, j0, j1) = (ci(x0, nx).saturating_sub(1), (ci(x1, nx) + 1).min(nx - 1), ci(y0, ny).saturating_sub(1), (ci(y1, ny) + 1).min(ny - 1));
                // faces du corps : (face u ?, i, j, part du corps 1 − A, direction généralisée e_f)
                let mut faces: Vec<(bool, usize, usize, f64, [f64; 3])> = vec![];
                for j in j0..=j1 {
                    for i in i0.max(1)..=(i1 + 1).min(nx - 1) {
                        let (a, c) = (j * nx + i - 1, j * nx + i);
                        let s = (1.0 - self.u_open(i, j)) * self.face_share(Some(a), Some(c), self.u_face_seg(i, j), k);
                        if s > 0.0 && !self.is_solid(a) && !self.is_solid(c) {
                            faces.push((true, i, j, s, [1.0, 0.0, -((j as f64 + 0.5) * dx - gc[1])]));
                        }
                    }
                }
                for j in j0.max(1)..=(j1 + 1).min(ny - 1) {
                    for i in i0..=i1 {
                        let (a, c) = ((j - 1) * nx + i, j * nx + i);
                        let s = (1.0 - self.v_open(i, j)) * self.face_share(Some(a), Some(c), self.v_face_seg(i, j), k);
                        if s > 0.0 && !self.is_solid(a) && !self.is_solid(c) {
                            faces.push((false, i, j, s, [0.0, 1.0, (i as f64 + 0.5) * dx - gc[0]]));
                        }
                    }
                }
                let mu = &self.mu_cell;
                let force = |wu: &[f64], wv: &[f64]| -> [f64; 3] {
                    let mut f = [0.0; 3];
                    for &(uf, i, j, s, e) in &faces {
                        let t = s * dx * dx * self.viscous_div(wu, wv, mu, uf, i, j);
                        for r in 0..3 {
                            f[r] += t * e[r];
                        }
                    }
                    f
                };
                let f0 = force(wu, wv);
                // réponse à une vitesse unité du corps (la part (1 − A) e_f de chaque face du corps)
                let (mut zu, mut zv) = (vec![0.0; wu.len()], vec![0.0; wv.len()]);
                let mut l = [[0.0f64; 3]; 3];
                for kk in 0..3 {
                    for &(uf, i, j, s, e) in &faces {
                        if uf {
                            zu[j * (nx + 1) + i] = s * e[kk];
                        } else {
                            zv[j * nx + i] = s * e[kk];
                        }
                    }
                    let col = force(&zu, &zv);
                    for r in 0..3 {
                        l[r][kk] = col[r];
                    }
                }
                let vn = [b.vel[0], b.vel[1], b.omega];
                for r in 0..3 {
                    for s in 0..3 {
                        d[r][s] = -0.5 * (l[r][s] + l[s][r]);
                    }
                }
                for r in 0..3 {
                    fu[r] = f0[r] + (0..3).map(|s| d[r][s] * vn[s]).sum::<f64>();
                }
            }
            // 3. corps libre : mobilité dans ses mouvements permis
            let (mut w, mut v0) = ([[0.0f64; 3]; 3], [b.vel[0], b.vel[1], b.omega]);
            let (mut ck, mut cdk, mut lfk) = ([0.0f64; 3], [[0.0f64; 3]; 3], [0.0f64; 3]);
            let (mut kmat, mut rhs_k) = ([[0.0f64; 3]; 3], [0.0f64; 3]);
            if b.is_free() {
                let rho_b = b.density(self.reg.solids[b.material].rho);
                let (mb, ib) = (rho_b * b.shape.area(), rho_b * b.shape.polar_moment());
                let mass = [mb, mb, ib];
                let basis = b.motion_basis();
                let nb = basis.len();
                v0 = [0.0; 3];
                if nb > 0 {
                    // K = M + dt D ; Bᵀ K B (nb × nb)
                    // (amortissement des contacts implicite, avec le frottement du fluide)
                    let mut kk = d;
                    for r in 0..3 {
                        for q in 0..3 {
                            kk[r][q] += contact_damp[k][r][q];
                        }
                    }
                    for r in 0..3 {
                        for s in 0..3 {
                            kk[r][s] *= dt;
                        }
                        kk[r][r] += mass[r];
                    }
                    let mut bkb = [[0.0f64; 3]; 3];
                    for a in 0..nb {
                        for c in 0..nb {
                            let mut s = 0.0;
                            for r in 0..3 {
                                for t in 0..3 {
                                    s += basis[a][r] * kk[r][t] * basis[c][t];
                                }
                            }
                            bkb[a][c] = s;
                        }
                    }
                    let inv = inverse_small(&bkb, nb);
                    for r in 0..3 {
                        for s in 0..3 {
                            let mut x = 0.0;
                            for a in 0..nb {
                                for c in 0..nb {
                                    x += basis[a][r] * inv[a][c] * basis[c][s];
                                }
                            }
                            w[r][s] = x;
                        }
                    }
                    // M Vⁿ + dt (M g + fu + hydro)
                    let vn = [b.vel[0], b.vel[1], b.omega];
                    let gf = [mb * g[0], mb * g[1], 0.0];
                    // contacts et force imposée par une formule (ressort, moteur…), explicites
                    let lf = b.law_force(self.time);
                    (ck, cdk, lfk) = (contact[k], contact_damp[k], lf);
                    let fc: [f64; 3] = std::array::from_fn(|r| contact[k][r] + lf[r]);
                    let rhs: [f64; 3] = std::array::from_fn(|r| mass[r] * vn[r] + dt * (gf[r] + fu[r] + hydro[r] + fc[r]));
                    for r in 0..3 {
                        v0[r] = (0..3).map(|s| w[r][s] * rhs[s]).sum();
                    }
                    (kmat, rhs_k) = (kk, rhs);
                }
            }
            out.push(BodyCoupling {
                body: k,
                free: b.is_free(),
                cells,
                faces,
                hydro,
                fu,
                d,
                w,
                v0,
                contact: ck,
                contact_damp: cdk,
                applied: lfk,
                kmat,
                rhs: rhs_k,
                group: None,
            });
        }
        out
    }

    /// Pose un corps (étape 1 : corps fixes). Sa fraction de maille est calculée et le fluide qu'il recouvre est chassé : dans chaque
    /// maille, masses et énergies sont ramenées à la place restante 1 − α_corps (composition et température gardées ; une trace
    /// FLUID_TRACE reste dans les mailles entièrement couvertes). Le fluide chassé disparaît, comme quand on peint un solide.
    /// Retourne l'indice du corps.
    /// corps nommé `name` (sans casse ni accents) ; None pour un nom vide
    pub fn body_named(&self, name: &str) -> Option<usize> {
        let n = super::mp_experiment::norm(name);
        (!n.is_empty()).then(|| self.bodies.iter().position(|b| super::mp_experiment::norm(&b.name) == n)).flatten()
    }

    pub fn add_body(&mut self, b: RigidBody) -> Result<usize, String> {
        if b.material >= self.reg.solids.len() {
            return Err(format!("matériau n° {} inconnu ({} solides)", b.material, self.reg.solids.len()));
        }
        let ok = match &b.shape {
            Shape::Disc { r } => *r > 0.0 && r.is_finite(),
            Shape::Rect { w, h } => *w > 0.0 && *h > 0.0 && w.is_finite() && h.is_finite(),
            Shape::Polygon { pts } => pts.len() >= 3 && polygon_area(pts) > 0.0,
            Shape::Compound { pieces, outline } => {
                !outline.is_empty()
                    && pieces.iter().all(|p| p.len() >= 3 && polygon_area(p) > 0.0 && p.iter().all(|q| q[0].is_finite() && q[1].is_finite()))
            }
        };
        if !ok || !b.pos.iter().chain([b.angle].iter()).all(|x| x.is_finite()) {
            return Err("corps de forme ou de position invalide".into());
        }
        if let Some(r) = b.rho {
            if !(r > 0.0 && r.is_finite()) {
                return Err(format!("masse volumique {r} kg/m³ : il faut un nombre positif"));
            }
        }
        if self.body_named(&b.name).is_some() {
            return Err(format!("un corps s'appelle déjà « {} » (un composant posé deux fois : donnez-lui un autre nom)", b.name));
        }
        let mut b = b;
        if b.is_imposed() {
            // vitesses de la loi à l'instant de la pose (faces du premier pas)
            let (v, w) = b.rates(self.time);
            b.vel = v;
            b.omega = w;
        }
        if b.is_free() {
            // vitesse de départ ramenée aux mouvements permis (axes bloqués à zéro ; sur un pivot, rotation autour du pivot)
            match b.pivot {
                Some(q) => {
                    let w = if b.dof.rot { b.omega } else { 0.0 };
                    let r = sub(b.pos, q);
                    b.vel = [-w * r[1], w * r[0]];
                    b.omega = w;
                }
                None => {
                    b.vel = [if b.dof.x { b.vel[0] } else { 0.0 }, if b.dof.y { b.vel[1] } else { 0.0 }];
                    if !b.dof.rot {
                        b.omega = 0.0;
                    }
                }
            }
        }
        b.last_vel = b.vel;
        let old = self.body_frac.clone();
        self.bodies.push(b);
        self.update_body_fractions();
        self.displace_fluid(&old);
        Ok(self.bodies.len() - 1)
    }

    /// Retire tous les corps ; le fluide resté dans les mailles qu'ils couvraient reprend toute la place (inverse exact de
    /// `add_body` sur un état qui n'a pas bougé, aux arrondis près).
    pub fn clear_bodies(&mut self) {
        if self.bodies.is_empty() {
            return;
        }
        let old = self.body_frac.clone();
        self.bodies.clear();
        self.mechanisms.clear();
        self.joints.clear();
        self.springs.clear();
        self.body_links.clear();
        self.body_frac.iter_mut().for_each(|a| *a = 0.0);
        self.displace_fluid(&old);
    }

    /// Ramène le fluide de chaque maille à la place que lui laissent les corps (anciennes fractions `old` → `body_frac`) :
    /// masses et énergies multipliées par (1 − α_nouveau) / (1 − α_ancien), température et composition gardées.
    fn displace_fluid(&mut self, old: &[f64]) {
        let (np, ng) = (self.reg.phases.len(), self.eg.len());
        let cap = 1.0 - FLUID_TRACE;
        for c in 0..self.nx * self.ny {
            if self.is_solid(c) {
                continue;
            }
            let (a0, a1) = (old[c].min(cap), self.body_frac[c].min(cap));
            if a0 == a1 {
                continue;
            }
            let f = (1.0 - a1) / (1.0 - a0);
            for k in 0..np {
                self.mass[k][c] *= f;
            }
            for g in 0..ng {
                self.eg[g][c] *= f;
            }
            self.e[c] *= f;
        }
        self.refresh();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;
    use crate::simulation::multi::mp_contacts::{CONTACT_PENETRATION, CONTACT_SKIN};

    #[test]
    fn shapes_have_their_exact_area_and_inertia() {
        let d = Shape::Disc { r: 0.05 };
        assert!((polygon_area(&d.local_vertices()) / (PI * 0.0025) - 1.0).abs() < 1e-12, "aire du polygone du disque");
        assert!((d.radius() / 0.05 - 1.0).abs() < 4e-4);
        let r = Shape::Rect { w: 0.3, h: 0.1 };
        assert!((r.area() - 0.03).abs() < 1e-15 && (r.polar_moment() - 0.03 * (0.09 + 0.01) / 12.0).abs() < 1e-15);
        // le même rectangle donné en polygone : mêmes aire et inertie
        let (p, g) = Shape::polygon(&[[0.0, 0.0], [0.3, 0.0], [0.3, 0.1], [0.0, 0.1]]).unwrap();
        assert!((g[0] - 0.15).abs() < 1e-15 && (g[1] - 0.05).abs() < 1e-15);
        assert!((p.area() - r.area()).abs() < 1e-15 && (p.polar_moment() / r.polar_moment() - 1.0).abs() < 1e-12);
        // triangle rectangle de côtés 3 : aire 4.5, centre (1, 1), J = ab(a² + b²)/36 = 4.5 ; donné à l'envers (sens horaire)
        let (t, g) = Shape::polygon(&[[0.0, 0.0], [0.0, 3.0], [3.0, 0.0]]).unwrap();
        assert!((t.area() - 4.5).abs() < 1e-12 && (g[0] - 1.0).abs() < 1e-12 && (g[1] - 1.0).abs() < 1e-12);
        assert!((t.polar_moment() - 4.5).abs() < 1e-12, "J = {}", t.polar_moment());
        // non convexe (L), dégénéré : refusés
        assert!(Shape::polygon(&[[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0]]).is_err());
        assert!(Shape::polygon(&[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]).is_err());
    }

    #[test]
    fn cell_fractions_add_up_to_the_area_wherever_the_body_is_and_however_it_turns() {
        let (nx, ny, dx) = (40usize, 40usize, 0.01);
        for (shape, pos) in [
            (Shape::Disc { r: 0.05 }, [0.123, 0.217]),
            (Shape::Disc { r: 0.004 }, [0.2, 0.2]),
            (Shape::Rect { w: 0.11, h: 0.03 }, [0.2, 0.15]),
            (Shape::polygon(&[[0.0, 0.0], [0.08, 0.01], [0.05, 0.07]]).unwrap().0, [0.25, 0.25]),
        ] {
            let area = shape.area();
            for k in 0..12 {
                let mut b = RigidBody::new(shape.clone(), 0, pos, 300.0);
                b.angle = 0.37 * k as f64;
                let f = body_fractions(&[b], nx, ny, dx);
                assert!(f.iter().all(|&a| (0.0..=1.0).contains(&a)));
                let total: f64 = f.iter().sum::<f64>() * dx * dx;
                assert!((total / area - 1.0).abs() < 1e-12, "{shape:?} à {} rad : {total} pour {area}", b_angle(k));
            }
        }
        // maille entièrement couverte : 1 ; corps à moitié hors du domaine : la part intérieure
        let b = RigidBody::new(Shape::Disc { r: 0.08 }, 0, [0.2, 0.2], 300.0);
        let f = body_fractions(&[b], nx, ny, dx);
        assert!((f[20 * nx + 20] - 1.0).abs() < 1e-12);
        let half = RigidBody::new(Shape::Rect { w: 0.1, h: 0.1 }, 0, [0.0, 0.2], 300.0);
        let f = body_fractions(&[half], nx, ny, dx);
        assert!((f.iter().sum::<f64>() * dx * dx - 0.005).abs() < 1e-12);
    }

    fn b_angle(k: usize) -> f64 {
        0.37 * k as f64
    }

    #[test]
    fn overlapping_bodies_count_once_in_the_cell_fractions() {
        // corps qui se recouvrent (de groupes de contact différents) — rectangle tourné, disque, carré —, décalés d'une fraction de
        // maille à chaque essai : leurs mailles couvrent l'aire de leur union, |A| + |B| − |A ∩ B| (et pour trois, l'inclusion–
        // exclusion jusqu'à |A ∩ B ∩ C|), où qu'ils soient dans les mailles ; la somme plafonnée à 1 la surestimait au bord du
        // recouvrement
        let dx = 0.01;
        let ar = |p: &[[f64; 2]]| polygon_area(p).abs();
        for k in 0..7 {
            let off = [0.0013 * k as f64, 0.0007 * k as f64];
            let mut a = RigidBody::new(Shape::Rect { w: 0.05, h: 0.02 }, 0, [0.041 + off[0], 0.043 + off[1]], 300.0);
            a.angle = 0.5;
            let b = RigidBody::new(Shape::Disc { r: 0.017 }, 0, [0.062 + off[0], 0.051 + off[1]], 300.0);
            let c = RigidBody::new(Shape::Rect { w: 0.03, h: 0.03 }, 0, [0.05 + off[0], 0.03 + off[1]], 300.0);
            let (pa, pb, pc) = (a.world_vertices(), b.world_vertices(), c.world_vertices());
            let ab = clip_convex(&pa, &pb);
            assert!(ar(&ab) > 1e-4 && ar(&clip_convex(&ab, &pc)) > 1e-5, "les corps se recouvrent : {}", ar(&ab));
            let union2 = ar(&pa) + ar(&pb) - ar(&ab);
            let f2 = body_fractions(&[a.clone(), b.clone()], 12, 10, dx);
            let total2: f64 = f2.iter().sum::<f64>() * dx * dx;
            let union3 = union2 + ar(&pc) - ar(&clip_convex(&pa, &pc)) - ar(&clip_convex(&pb, &pc)) + ar(&clip_convex(&ab, &pc));
            let f3 = body_fractions(&[a, b, c], 12, 10, dx);
            let total3: f64 = f3.iter().sum::<f64>() * dx * dx;
            assert!((total2 - union2).abs() < 1e-15, "deux corps : {total2} pour {union2}");
            assert!((total3 - union3).abs() < 1e-15, "trois corps : {total3} pour {union3}");
            assert!(f2.iter().chain(&f3).all(|&x| (0.0..=1.0).contains(&x)));
        }
        // deux corps qui se touchent sans se recouvrir : la somme de leurs fractions, au bit près
        let a = RigidBody::new(Shape::Rect { w: 0.02, h: 0.02 }, 0, [0.033, 0.045], 300.0);
        let b = RigidBody::new(Shape::Rect { w: 0.02, h: 0.02 }, 0, [0.053, 0.045], 300.0);
        let (fa, fb) = (body_fractions(std::slice::from_ref(&a), 10, 10, dx), body_fractions(std::slice::from_ref(&b), 10, 10, dx));
        let f = body_fractions(&[a, b], 10, 10, dx);
        assert!(f.iter().zip(fa.iter().zip(&fb)).all(|(&x, (&p, &q))| x == (p + q).min(1.0)), "corps côte à côte");
    }

    #[test]
    fn a_rectangle_aligned_with_the_grid_fills_whole_cells() {
        let (nx, ny, dx) = (20usize, 20usize, 0.01);
        let b = RigidBody::new(Shape::Rect { w: 0.04, h: 0.02 }, 0, [0.10, 0.10], 300.0);
        let f = body_fractions(&[b], nx, ny, dx);
        for j in 0..ny {
            for i in 0..nx {
                let inside = (8..12).contains(&i) && (9..11).contains(&j);
                let a = f[j * nx + i];
                assert!((a - if inside { 1.0 } else { 0.0 }).abs() < 1e-12, "maille ({i}, {j}) : {a}");
            }
        }
    }

    #[test]
    fn constraints_keep_only_the_allowed_motion() {
        let mut b = RigidBody::new(Shape::Disc { r: 0.1 }, 0, [0.0, 0.0], 300.0);
        let (m, i) = (b.mass(1000.0), b.inertia(1000.0));
        let (p, l) = ([2.0 * m, -3.0 * m], 0.5 * i);
        assert_eq!(b.constrained_velocity(m, i, p, l), ([2.0, -3.0], 0.5));
        b.dof = Dof { x: false, y: true, rot: false };
        assert_eq!(b.constrained_velocity(m, i, p, l), ([0.0, -3.0], 0.0));
        // disque accroché à son bord (pivot en (r, 0)), poussé vers le bas en son centre : il tourne autour du pivot,
        // ω = r M v / (I + M r²) = v / (1.5 r), et son centre descend à 2/3 de v
        b.dof = Dof::FREE;
        b.pivot = Some([0.1, 0.0]);
        let (v, w) = b.constrained_velocity(m, i, [0.0, -m], 0.0);
        assert!((w - 1.0 / 0.15).abs() < 1e-12 && v[0].abs() < 1e-15 && (v[1] + 2.0 / 3.0).abs() < 1e-12, "{v:?} {w}");
        b.dof.rot = false;
        assert_eq!(b.constrained_velocity(m, i, [0.0, -m], 0.0), ([0.0, -0.0], 0.0));
        // imposé : la loi (vitesses du moment, tenues par `move_imposed`)
        b.motion = Motion::imposed([0.1, 0.0], 0.0);
        b.pivot = None;
        (b.vel, b.omega) = b.rates(0.0);
        assert_eq!(b.constrained_velocity(m, i, p, l), ([0.1, 0.0], 0.0));
        b.motion = Motion::Fixed;
        assert_eq!(b.constrained_velocity(m, i, p, l), ([0.0, 0.0], 0.0));
        // vitesse d'un point : V + ω × r
        let mut c = RigidBody::new(Shape::Rect { w: 1.0, h: 1.0 }, 0, [1.0, 1.0], 300.0);
        c.vel = [1.0, 0.0];
        c.omega = 2.0;
        assert_eq!(c.velocity_at([1.0, 2.0]), [-1.0, 0.0]);
    }

    #[test]
    fn a_body_in_the_scene_counts_in_the_closure_is_saved_and_keeps_the_scene_on_the_cpu() {
        use crate::simulation::multi::gpu_multiphase::gpu_unsupported_reason;
        use crate::simulation::multi::mp_state::{state_from_bytes, state_to_bytes};
        use crate::simulation::multi::mp_view::{build_scenario, render_rgba, MpDisplay, MpScenario, RenderOpts};
        let mut s = build_scenario(MpScenario::Empty, 40, 30, 0.01, 9.81);
        assert!(!s.has_bodies() && gpu_unsupported_reason(&s).is_none());
        let c = s.idx(20, 15);
        let (v0, p) = (s.cell_volume(c, s.p[c]), s.p[c]);
        let mut b = RigidBody::new(Shape::Disc { r: 0.05 }, 0, [0.205, 0.155], 300.0);
        b.angle = 0.3;
        b.dof = Dof { x: false, y: true, rot: true };
        s.bodies.push(b);
        s.update_body_fractions();
        // maille du centre entièrement couverte : son volume (plafonné pour la trace de fluide) compte en plus de celui du fluide,
        // qui n'a pas été chassé (corps ajouté à la main, sans `add_body`)
        assert!((s.body_frac[c] - 1.0).abs() < 1e-12);
        assert!((s.cell_volume(c, p) - v0 - (1.0 - FLUID_TRACE)).abs() < 1e-12);
        let total: f64 = s.body_frac.iter().sum::<f64>() * s.dx * s.dx;
        assert!((total / (PI * 0.0025) - 1.0).abs() < 1e-12);
        // le GPU refuse la scène, en disant pourquoi
        assert!(gpu_unsupported_reason(&s).unwrap().contains("corps rigide"));
        // l'état complet garde les corps et leur fraction
        let bytes = state_to_bytes(&s, None, None, None).unwrap();
        let back = state_from_bytes(&bytes).unwrap().sim;
        assert_eq!(back.bodies, s.bodies);
        assert_eq!(back.body_frac, s.body_frac);
        // l'image montre le corps : la maille du centre a la couleur du matériau
        let mut rgba = vec![];
        render_rgba(&s, RenderOpts::new(MpDisplay::Phases, 100.0, 0.0), &mut rgba);
        let px = ((30 - 1 - 15) * 40 + 20) * 4;
        let col = s.reg.solids[0].color;
        for q in 0..3 {
            assert!((rgba[px + q] as f32 - col[q] * 255.0).abs() <= 1.0, "couleur du corps");
        }
        // retiré : la fermeture redevient celle du fluide seul
        s.bodies.clear();
        s.update_body_fractions();
        assert_eq!(s.cell_volume(c, p), v0);
        assert!(s.body_frac.iter().all(|&a| a == 0.0));
    }

    /// scène construite par un protocole (conditions initiales : départ + actions avant le premier « simuler »)
    fn scene(text: &str) -> crate::simulation::multi::multiphase::MultiphaseSim {
        let p = crate::simulation::multi::mp_script::parse_all(text).unwrap_or_else(|e| panic!("{e:?}")).remove(0);
        crate::simulation::multi::mp_experiment::initial_state(&p, std::path::Path::new(".")).unwrap_or_else(|e| panic!("{e}")).0
    }

    fn run_to(s: &mut crate::simulation::multi::multiphase::MultiphaseSim, t: f64) {
        while s.time < t && !s.diverged {
            s.step();
        }
        assert!(!s.diverged && s.state_is_sane(), "état invalide à t = {}", s.time);
    }

    #[test]
    fn placing_a_fixed_body_displaces_the_fluid_and_keeps_the_closure() {
        use crate::simulation::multi::mp_view::{build_scenario, MpScenario};
        let mut s = build_scenario(MpScenario::DamBreak, 40, 30, 0.01, 9.81);
        let eau = s.reg.phases.iter().position(|p| p.name == "eau").unwrap();
        let (m0, mass0) = (s.total_mass(eau), s.mass.clone());
        let mut b = RigidBody::new(Shape::Disc { r: 0.03 }, 0, [0.05, 0.06], 293.15);
        b.motion = Motion::Fixed;
        s.add_body(b).unwrap();
        // fermeture tenue partout : fluide + corps = 1
        for c in 0..s.nx * s.ny {
            if !s.is_solid(c) {
                let v = s.cell_volume(c, s.p[c]);
                assert!((v - 1.0).abs() < 1e-9, "maille {c} : volume {v}");
            }
        }
        // l'eau chassée : celle du volume du disque (entièrement dans la colonne d'eau)
        let rho_w = s.reg.phases[eau].rho(s.p[s.idx(5, 5)], 293.15);
        let removed = m0 - s.total_mass(eau);
        assert!((removed / (rho_w * PI * 9e-4) - 1.0).abs() < 1e-3, "eau chassée {removed} kg/m");
        // une maille entièrement couverte garde une trace
        let c = s.idx(5, 5);
        assert!(s.body_frac[c] == 1.0 && s.mass[eau][c] > 0.0 && s.mass[eau][c] < 2e-3);
        // retirer le corps rend le fluide (aux arrondis près)
        s.clear_bodies();
        for k in 0..s.mass.len() {
            for c in 0..s.nx * s.ny {
                assert!((s.mass[k][c] - mass0[k][c]).abs() <= 1e-9 * mass0[k][c].abs().max(1e-12), "phase {k}, maille {c}");
            }
        }
    }

    const STILL: &str = "départ scénario \"cuve vide\" grille 40 x 40 maille 1 cm\n\
                         remplir rect (0, 0) (0.4, 0.3) avec \"eau\" à 20 °C\n";

    #[test]
    fn still_water_stays_still_around_fixed_bodies() {
        let mut with = scene(&format!("{STILL}corps disque (0.2, 0.15) rayon 4 cm \"acier\"\ncorps rect (0.06, 0.05) (0.12, 0.09) \"verre\" angle 30\n"));
        let mut without = scene(STILL);
        assert_eq!(with.bodies.len(), 2);
        run_to(&mut with, 0.5);
        run_to(&mut without, 0.5);
        let eau = with.reg.phases.iter().position(|p| p.name == "eau").unwrap();
        let inside: f64 = (0..with.nx * with.ny).filter(|&c| with.body_frac[c] >= 1.0 - FLUID_TRACE).map(|c| with.mass[eau][c]).fold(0.0, f64::max);
        let pmax_err = (0..with.nx * with.ny)
            .filter(|&c| !with.is_solid(c) && with.body_frac[c] < 1.0 - FLUID_TRACE)
            .map(|c| (with.p[c] - without.p[c]).abs())
            .fold(0.0, f64::max);
        eprintln!(
            "eau au repos : vitesse max {:.3e} m/s avec corps, {:.3e} sans ; eau dans les mailles couvertes ≤ {inside:.3e} kg/m³ ; écart de pression ≤ {pmax_err:.3e} Pa ; {} pas",
            with.max_speed(),
            without.max_speed(),
            with.step_count
        );
        // mesuré : 1.8e-7 m/s, 3e-3 Pa (sans corps : 1.5e-11 m/s)
        assert!(with.max_speed() < 1e-5, "courants parasites {}", with.max_speed());
        assert!(pmax_err < 1.0, "la pression hydrostatique change autour des corps : {pmax_err} Pa");
        assert!(inside < 2e-3, "eau entrée dans un corps : {inside}");
    }

    /// corps du protocole `text` (une ligne `corps …`), posé dans une cuve vide
    fn compound_from(line: &str) -> RigidBody {
        let s = scene(&format!("départ scénario \"cuve vide\" grille 40 x 40 maille 1 cm\n{line}\n"));
        s.bodies[0].clone()
    }

    #[test]
    fn compound_bodies_have_exact_area_inertia_and_a_closed_outline() {
        let disc = |r: f64| Shape::Disc { r }.local_vertices();
        let perimeter = |p: &[[f64; 2]]| polygon_edges(p).iter().map(|[a, b]| (b[0] - a[0]).hypot(b[1] - a[1])).sum::<f64>();
        // plaque de 10 × 4 cm percée d'un trou rond (r 1 cm) et d'une fenêtre de 2 × 2 cm ; équerre en L de deux rectangles qui se
        // recouvrent ; anneau ; plaque terminée par un demi-disque (le polygone du disque est symétrique de part et d'autre de son
        // diamètre vertical : la moitié de son aire est dans la plaque)
        let plate = compound_from("corps rect (0.05, 0.05) (0.15, 0.09) moins disque (0.08, 0.07) rayon 1 cm moins rect (0.11, 0.06) (0.13, 0.08) \"acier\"");
        let ell = compound_from("corps rect (0.05, 0.05) (0.15, 0.07) plus rect (0.05, 0.05) (0.07, 0.13) \"acier\"");
        let ring = compound_from("corps disque (0.2, 0.2) rayon 3 cm moins disque (0.2, 0.2) rayon 2 cm \"acier\"");
        let tab = compound_from("corps rect (0.05, 0.05) (0.15, 0.09) plus disque (0.15, 0.07) rayon 1.5 cm \"acier\"");
        let rect_j = |w: f64, h: f64, c: [f64; 2]| w * h * (w * w + h * h) / 12.0 + w * h * (c[0] * c[0] + c[1] * c[1]);
        let disc_j = |r: f64, c: [f64; 2]| {
            let (a, g, j) = polygon_moments(&disc(r));
            assert!(g[0].abs() < 1e-15 && g[1].abs() < 1e-15);
            j + a * (c[0] * c[0] + c[1] * c[1])
        };
        // plaque percée : aire, centre (moments du 1er ordre) et inertie par soustraction, autour du centre de la plaque
        let (a_d, a_w) = (PI * 1e-4, 4e-4);
        let a_plate = 4e-3 - a_d - a_w;
        let g_plate = [(0.02 * a_d - 0.02 * a_w) / a_plate, 0.0];
        let j_plate = rect_j(0.1, 0.04, [0.0, 0.0]) - disc_j(0.01, [-0.02, 0.0]) - rect_j(0.02, 0.02, [0.02, 0.0]);
        let j_plate = j_plate - a_plate * (g_plate[0] * g_plate[0] + g_plate[1] * g_plate[1]);
        let a_ell = 2e-3 + 1.2e-3;
        let (c1, c2) = ([0.1, 0.06], [0.06, 0.10]);
        let g_ell = [(2e-3 * c1[0] + 1.2e-3 * c2[0]) / a_ell, (2e-3 * c1[1] + 1.2e-3 * c2[1]) / a_ell];
        let j_ell = rect_j(0.1, 0.02, sub(c1, g_ell)) + rect_j(0.02, 0.06, sub(c2, g_ell));
        let a_ring = PI * (9e-4 - 4e-4);
        let j_ring = disc_j(0.03, [0.0, 0.0]) - disc_j(0.02, [0.0, 0.0]);
        let a_tab = 4e-3 + 0.5 * PI * 2.25e-4;
        // (rayon du cercle circonscrit au polygone du disque : ses sommets haut et bas coupent le bord droit de la plaque)
        let circ = |r: f64| disc(r)[DISC_SIDES / 4][1];
        for (name, b, area, centre, j, outline_len) in [
            ("plaque percée", &plate, a_plate, Some([0.1 + g_plate[0], 0.07]), Some(j_plate), 0.28 + perimeter(&disc(0.01)) + 0.08),
            ("équerre", &ell, a_ell, Some(g_ell), Some(j_ell), 2.0 * (0.1 + 0.08)),
            ("anneau", &ring, a_ring, Some([0.2, 0.2]), Some(j_ring), perimeter(&disc(0.03)) + perimeter(&disc(0.02))),
            ("languette", &tab, a_tab, None, None, 0.1 + 0.1 + 0.04 + 0.5 * perimeter(&disc(0.015)) + 0.04 - 2.0 * circ(0.015)),
        ] {
            let Shape::Compound { pieces, outline } = &b.shape else { panic!("{name} : pas un corps composé ({:?})", b.shape) };
            // morceaux convexes, dans le sens trigonométrique, disjoints
            for (i, p) in pieces.iter().enumerate() {
                assert!(polygon_area(p) > 0.0 && (0..p.len()).all(|k| cross(sub(p[(k + 1) % p.len()], p[k]), sub(p[(k + 2) % p.len()], p[(k + 1) % p.len()])) > 0.0), "{name} : morceau {i} non convexe");
                for q in &pieces[i + 1..] {
                    assert!(polygon_area(&clip_convex(p, q)).abs() < 1e-14, "{name} : morceaux qui se recouvrent");
                }
            }
            let a = b.shape.area();
            // contour fermé, orienté : ½ ∮ x × dx = aire (Green), et sa longueur est celle du bord
            let green: f64 = outline.iter().map(|[p, q]| 0.5 * cross(*p, *q)).sum();
            let len: f64 = outline.iter().map(|[p, q]| (q[0] - p[0]).hypot(q[1] - p[1])).sum();
            eprintln!("{name} : {} morceaux, {} côtés ; aire {a:.6e} (attendue {area:.6e}), Green {green:.6e}, bord {len:.6} m (attendu {outline_len:.6})", pieces.len(), outline.len());
            assert!((a / area - 1.0).abs() < 1e-12, "{name} : aire {a} au lieu de {area}");
            assert!((green / area - 1.0).abs() < 1e-12, "{name} : le contour enferme {green} m² au lieu de {area}");
            assert!((len / outline_len - 1.0).abs() < 1e-12, "{name} : bord de {len} m au lieu de {outline_len}");
            if let Some(c) = centre {
                assert!((b.pos[0] - c[0]).abs() < 1e-14 && (b.pos[1] - c[1]).abs() < 1e-14, "{name} : centre {:?} au lieu de {c:?}", b.pos);
            }
            if let Some(j) = j {
                assert!((b.shape.polar_moment() / j - 1.0).abs() < 1e-11, "{name} : inertie {} au lieu de {j}", b.shape.polar_moment());
            }
            // fractions de maille : l'aire exacte, quelle que soit la position et l'angle
            for (k, ang) in [0.0, 0.3, 1.1, 2.5].iter().enumerate() {
                let mut bb = b.clone();
                bb.angle = *ang;
                bb.pos = [0.2 + 0.0013 * k as f64, 0.2 - 0.0007 * k as f64];
                let f = body_fractions(&[bb], 40, 40, 0.01);
                let s: f64 = f.iter().sum::<f64>() * 1e-4;
                assert!((s / area - 1.0).abs() < 1e-11, "{name} tourné de {ang} : Σ α dx² = {s} au lieu de {area}");
            }
        }
    }

    #[test]
    fn a_holed_body_as_dense_as_the_water_stays_where_it_is() {
        // plaque de 14 × 8 cm percée d'un trou de 2 cm de rayon, de la densité de l'eau : l'eau du trou ne la porte pas (sans la
        // pression sur le bord du trou, elle monterait, poussée par ρ g × l'aire du trou). (Posée hors des lignes de la grille, cas
        // général ; sur les lignes : `a_free_plate_on_the_grid_lines_neither_sinks_nor_jumps`.)
        let mut s = scene(&format!("{STILL}corps rect (0.1313, 0.1037) (0.2713, 0.1837) moins disque (0.2013, 0.1437) rayon 2 cm \"acier\" libre\n"));
        let rho_w = s.rho_mix[s.idx(20, 5)];
        s.bodies[0].rho = Some(rho_w);
        let area = s.bodies[0].shape.area();
        let p0 = s.bodies[0].pos;
        run_to(&mut s, 1.0);
        let b = &s.bodies[0];
        let (dx, dy) = (b.pos[0] - p0[0], b.pos[1] - p0[1]);
        let f = s.body_force[0];
        let eau = s.reg.phases.iter().position(|p| p.name == "eau").unwrap();
        let hole = s.idx(20, 14);
        eprintln!(
            "plaque percée neutre : déplacée de ({dx:.2e}, {dy:.2e}) m, vitesse ({:.2e}, {:.2e}) m/s, ω {:.2e} rad/s ; force du fluide ({:.4}, {:.4}) N/m pour un poids de {:.4} N/m ; eau du trou {:.1} kg/m³ ; vitesse max {:.2e} m/s ; {} pas",
            b.vel[0], b.vel[1], b.omega, f[0], f[1], rho_w * area * 9.81, s.mass[eau][hole], s.max_speed(), s.step_count
        );
        assert!((s.mass[eau][hole] / rho_w - 1.0).abs() < 1e-3, "le trou n'est pas plein d'eau");
        assert!(dx.hypot(dy) < 1e-4 && b.angle.abs() < 1e-3, "la plaque a bougé de ({dx}, {dy}) m, tourné de {} rad", b.angle);
        assert!((f[1] / (rho_w * area * 9.81) - 1.0).abs() < 2e-3, "poussée {} N/m au lieu de {}", f[1], rho_w * area * 9.81);
        assert!(s.max_speed() < 1e-3, "courants {}", s.max_speed());
    }

    /// Plaque libre de 14 × 8 cm aux côtés sur les lignes de la grille, plus légère que l'eau de `lighter` kg/m³ : (déplacement
    /// vertical en fin de course, vitesse verticale la plus basse après le premier pas, qui rend la pression hydrostatique) sur 1 s
    fn grid_aligned_plate(lighter: f64) -> (f64, f64) {
        let mut s = scene(&format!("{STILL}corps rect (0.13, 0.1) (0.27, 0.18) \"acier\" libre\n"));
        let rho_w = s.rho_mix[s.idx(20, 5)];
        s.bodies[0].rho = Some(rho_w - lighter);
        let y0 = s.bodies[0].pos[1];
        let mut low = f64::MAX;
        while s.time < 1.0 && !s.diverged {
            s.step();
            if s.step_count > 1 {
                low = low.min(s.bodies[0].vel[1]);
            }
        }
        let b = &s.bodies[0];
        eprintln!("plaque sur la grille, {lighter} kg/m³ sous l'eau : montée {:.3e} m, vitesse la plus basse {low:.3e} m/s, ({:.2e}, {:.2e}) m/s", b.pos[1] - y0, b.vel[0], b.vel[1]);
        (b.pos[1] - y0, low)
    }

    #[test]
    fn a_free_plate_on_the_grid_lines_neither_sinks_nor_jumps() {
        // ses côtés passent la ligne de la grille de quelques nm : le morceau du bord dans la maille couverte à plus de 1 − 1e-6
        // compte pour la maille fluide voisine (avant : force à −1.7 fois le poids, la plaque coulait d'un coup à 0.16 m/s)
        let (dy, low) = grid_aligned_plate(0.0);
        assert!(dy.abs() < 1e-5 && low > -1e-6, "plaque neutre : déplacée de {dy} m, vitesse jusqu'à {low} m/s");
        // plus légère de 4e-3 kg/m³ (4e-6 de sa densité) : monte doucement, sans à-coup en passant la ligne
        let (dy, low) = grid_aligned_plate(4e-3);
        assert!(dy > 0.0 && dy < 1e-4 && low > -1e-6, "plaque légère : montée de {dy} m, vitesse jusqu'à {low} m/s");
    }

    #[test]
    fn a_ring_hangs_on_a_peg_through_its_hole() {
        // anneau d'acier (rayons 3 et 2 cm) autour d'une cheville fixe de 5 mm de rayon, 1.2 cm au-dessus de son centre : il tombe
        // de 3 mm et reste pendu, le haut de son trou sur la cheville
        let mut s = scene(
            "départ scénario \"cuve vide\" grille 40 x 40 maille 5 mm\n\
             corps disque (0.1, 0.112) rayon 5 mm \"acier\"\n\
             corps disque (0.1, 0.1) rayon 3 cm moins disque (0.1, 0.1) rayon 2 cm \"acier\" libre\n",
        );
        let (peg, k) = ([0.1, 0.112], 1);
        let mut lowest = f64::MAX;
        while s.time < 0.6 && !s.diverged {
            s.step();
            lowest = lowest.min(s.bodies[k].pos[1]);
            let d = sub(peg, s.bodies[k].pos);
            assert!(d[0].hypot(d[1]) < 0.02 - 0.005 + 0.5 * s.dx, "t = {} : la cheville traverse l'anneau ({} m du centre)", s.time, d[0].hypot(d[1]));
        }
        let b = &s.bodies[k];
        let y_rest = peg[1] + 0.005 - 0.02;
        eprintln!(
            "anneau sur sa cheville : centre ({:.5}, {:.5}) m (repos attendu vers y = {y_rest:.4}), le plus bas {lowest:.5} ; vitesse ({:.2e}, {:.2e}) m/s ; {} pas",
            b.pos[0], b.pos[1], b.vel[0], b.vel[1], s.step_count
        );
        assert!(!s.diverged && s.state_is_sane(), "état invalide");
        assert!((b.pos[1] - y_rest).abs() < 0.5 * s.dx && lowest > y_rest - 0.5 * s.dx, "l'anneau n'est pas pendu à la cheville : y = {} (le plus bas {lowest})", b.pos[1]);
        assert!(b.vel[0].hypot(b.vel[1]) < 0.02, "l'anneau bouge encore : {:?}", b.vel);
    }

    #[test]
    fn a_dam_break_flows_around_a_fixed_body_without_entering_it() {
        // colonne d'eau à gauche (x < 0.15, y < 0.2, 29.9 kg/m) ; muret incliné posé sur le fond, puis un disque
        let mut s = scene(
            "départ scénario \"barrage\" grille 60 x 40 maille 1 cm\n\
             corps rect (0.3, 0) (0.33, 0.05) \"acier\" angle 20\n\
             corps disque (0.45, 0.04) rayon 2.5 cm \"verre\"\n",
        );
        let eau = s.reg.phases.iter().position(|p| p.name == "eau").unwrap();
        let m0 = s.total_mass(eau);
        run_to(&mut s, 0.6);
        let (nx, ny) = (s.nx, s.ny);
        let inside: f64 = (0..nx * ny).filter(|&c| s.body_frac[c] >= 1.0 - FLUID_TRACE).map(|c| s.mass[eau][c]).fold(0.0, f64::max);
        // eau passée au-delà du muret (x > 0.36 m) et du disque (x > 0.5 m)
        let beyond = |x0: usize| (0..ny).flat_map(|j| (x0..nx).map(move |i| (i, j))).map(|(i, j)| s.mass[eau][s.idx(i, j)]).sum::<f64>() * s.dx * s.dx;
        let (past_wall, past_disc) = (beyond(36), beyond(50));
        let dm = (s.total_mass(eau) / m0 - 1.0).abs();
        eprintln!(
            "barrage contre deux corps : eau dans les corps ≤ {inside:.2e} kg/m³, au-delà du muret {past_wall:.2} kg/m, du disque {past_disc:.2} kg/m (sur {m0:.1}), masse d'eau à {dm:.1e} près, vitesse max {:.2} m/s, {} pas, {} refaits",
            s.max_speed(),
            s.step_count,
            s.rollbacks
        );
        assert!(inside < 2e-3, "eau entrée dans un corps : {inside}");
        assert!(past_wall > 2.0 && past_disc > 0.5, "l'eau n'a pas franchi les obstacles ({past_wall} / {past_disc} kg/m)");
        assert!(dm < 1e-6, "masse d'eau non conservée ({dm})");
        assert!(s.max_speed() < 5.0);
    }

    #[test]
    fn a_channel_flow_goes_around_a_fixed_disc_and_not_through_it() {
        let mut s = scene(
            "départ scénario \"cuve vide\" grille 60 x 30 maille 1 cm\n\
             gravité (0, 0)\n\
             remplir partout avec \"eau\" à 20 °C\n\
             bord gauche entrée (0.2, 0) m/s à 20 °C \"eau\"\n\
             bord droite ouvert\n\
             bord haut mur\n\
             corps disque (0.25, 0.15) rayon 4 cm \"acier\"\n",
        );
        run_to(&mut s, 0.6);
        let (nx, ny) = (s.nx, s.ny);
        // faces fermées par le corps : vitesse nulle
        let mut closed = 0;
        for j in 0..ny {
            for i in 0..=nx {
                if s.u_open(i, j) == 0.0 {
                    closed += 1;
                    assert_eq!(s.u[s.uidx(i, j)], 0.0, "face u ({i}, {j}) fermée mais traversée");
                }
            }
        }
        assert!(closed > 20);
        let eau = s.reg.phases.iter().position(|p| p.name == "eau").unwrap();
        let inside: f64 = (0..nx * ny).filter(|&c| s.body_frac[c] >= 1.0 - FLUID_TRACE).map(|c| s.mass[eau][c]).fold(0.0, f64::max);
        // débit : entrée 0.2 m/s × 0.3 m ; sortie à droite ; par la section du disque (faces u en x = 0.25 m)
        let q = |i: usize| (0..ny).map(|j| s.u[s.uidx(i, j)]).sum::<f64>() * s.dx;
        let (q_in, q_mid, q_out) = (q(0), q(25), q(nx));
        // vitesse dans les passages au-dessus et au-dessous du disque (faces de la section du centre, hors corps)
        let gap: Vec<f64> = (0..ny).filter(|&j| s.u_open(25, j) == 1.0).map(|j| s.u[s.uidx(25, j)]).collect();
        let gap_mean = gap.iter().sum::<f64>() / gap.len() as f64;
        let closure = (0..nx * ny).filter(|&c| !s.is_solid(c)).map(|c| (s.cell_volume(c, s.p[c]) - 1.0).abs()).fold(0.0, f64::max);
        let qs: Vec<String> = (20..=31).map(|i| format!("{:.5}", q(i))).collect();
        eprintln!(
            "canal : débits entrée {q_in:.5} m²/s, section du disque {q_mid:.5}, sortie {q_out:.5} ; vitesse moyenne des passages {gap_mean:.3} m/s ; eau dans le corps ≤ {inside:.2e} kg/m³ ; {} faces fermées ; fermeture ≤ {closure:.1e} ; débits des sections 20 à 31 : {} ; {} pas",
            closed,
            qs.join(" "),
            s.step_count
        );
        assert!((q_in - 0.06).abs() < 1e-9, "entrée {q_in}");
        // mesuré : 0.0600 partout ; passages à 0.284 m/s (débit / section libre : 0.2 × 0.30 / 0.22 = 0.273)
        assert!((q_out / q_in - 1.0).abs() < 1e-3 && (q_mid / q_in - 1.0).abs() < 1e-3, "débits {q_in} {q_mid} {q_out}");
        assert!(gap_mean > 0.25 && gap_mean < 0.32, "l'eau n'accélère pas comme il faut autour du disque : {gap_mean}");
        assert!(inside < 2e-3, "eau entrée dans le corps : {inside}");
    }

    #[test]
    fn imposed_laws_are_integrated_exactly_whatever_the_steps() {
        // translation constante + oscillation verticale de période 0.5 s : après deux périodes, en pas irréguliers, le corps est pile à
        // (0.1, 0) — l'oscillation revient à son départ
        let mut b = RigidBody::new(Shape::Rect { w: 0.1, h: 0.02 }, 0, [0.0, 0.0], 300.0);
        b.motion = Motion::Imposed { v: [0.1, 0.0], omega: 0.0, osc_v: [0.0, 0.05], osc_omega: 0.0, period: 0.5 };
        let (mut t, mut k) = (0.0f64, 0usize);
        while t < 1.0 - 1e-15 {
            let dt = (0.013 + 0.017 * (k % 3) as f64).min(1.0 - t);
            b.move_imposed(t, t + dt);
            t += dt;
            k += 1;
        }
        assert!((b.pos[0] - 0.1).abs() < 1e-12 && b.pos[1].abs() < 1e-12, "{:?}", b.pos);
        // à un quart de période, la vitesse verticale est au maximum : déplacement ∫ = A P/(2π)
        let mut q = RigidBody::new(Shape::Disc { r: 0.01 }, 0, [0.0, 0.0], 300.0);
        q.motion = Motion::Imposed { v: [0.0, 0.0], omega: 0.0, osc_v: [0.0, 0.05], osc_omega: 0.0, period: 0.5 };
        q.move_imposed(0.0, 0.25);
        assert!((q.pos[1] - 0.05 * 0.5 / PI).abs() < 1e-12 && (q.vel[1] - 0.0).abs() < 1e-12);
        // rotation de 90 °/s sur un pivot au bout de la palette : 180° en 2 s, la palette passe de l'autre côté du pivot
        let mut c = RigidBody::new(Shape::Rect { w: 0.1, h: 0.02 }, 0, [0.05, 0.0], 300.0);
        c.pivot = Some([0.0, 0.0]);
        c.motion = Motion::imposed([0.0, 0.0], PI / 2.0);
        let mut t = 0.0;
        for k in 0..97 {
            let dt = if k < 96 { 0.02 + 0.001 * (k % 5) as f64 } else { 2.0 - t };
            if dt <= 0.0 {
                break;
            }
            c.move_imposed(t, t + dt);
            t += dt;
        }
        c.move_imposed(t, 2.0);
        assert!((c.angle - PI).abs() < 1e-12 && (c.pos[0] + 0.05).abs() < 1e-12 && c.pos[1].abs() < 1e-12, "{:?} {}", c.pos, c.angle);
        assert!((c.vel[0]).abs() < 1e-12 && (c.vel[1] + PI / 2.0 * 0.05).abs() < 1e-12, "vitesse du centre {:?}", c.vel);
    }

    #[test]
    fn a_piston_compresses_the_air_like_an_adiabat() {
        // tube de 40 × 10 cm fermé à droite, ouvert à gauche (1 atm) ; piston de 4 cm sur toute la hauteur, poussé à 5 cm/s pendant 2 s :
        // le gaz de droite passe de 34 à 24 cm. Compression lente (Mach 1.5e-4), parois adiabatiques : p V^γ et T V^(γ−1) constants.
        let mut s = scene(
            "départ scénario \"cuve vide\" grille 40 x 10 maille 1 cm\n\
             gravité (0, 0)\n\
             bord haut mur\n\
             bord gauche ouvert\n\
             corps rect (0.02, 0) (0.06, 0.1) \"acier\" vitesse (0.05, 0) m/s\n",
        );
        let air = s.ambient_phase;
        let region = |s: &crate::simulation::multi::multiphase::MultiphaseSim, i0: usize| -> Vec<usize> {
            (0..s.ny).flat_map(|j| (i0..s.nx).map(move |i| j * 40 + i)).collect()
        };
        let mass = |s: &crate::simulation::multi::multiphase::MultiphaseSim, cs: &[usize]| cs.iter().map(|&c| s.mass[air][c]).sum::<f64>() * s.dx * s.dx;
        let (c0, m0, p0, t0) = { let cs = region(&s, 6); (cs.clone(), mass(&s, &cs), s.p[cs[100]], s.temp[cs[100]]) };
        let _ = c0;
        run_to(&mut s, 2.0);
        assert!((s.bodies[0].pos[0] - 0.14).abs() < 1e-9, "piston en {}", s.bodies[0].pos[0]);
        let cs = region(&s, 16);
        let n = cs.len() as f64;
        let p = cs.iter().map(|&c| s.p[c]).sum::<f64>() / n;
        let t = cs.iter().map(|&c| s.temp[c]).sum::<f64>() / n;
        let pspread = cs.iter().map(|&c| (s.p[c] - p).abs()).fold(0.0, f64::max);
        let r = (0.34f64 / 0.24).ln();
        let (g_p, g_t) = ((p / p0).ln() / r, 1.0 + (t / t0).ln() / r);
        let m1 = mass(&s, &cs);
        let inside: f64 = (0..s.nx * s.ny).filter(|&c| s.body_frac[c] >= 1.0 - FLUID_TRACE).map(|c| s.mass[air][c]).fold(0.0, f64::max);
        eprintln!(
            "piston : p = {:.0} Pa (p0 {p0:.0}, ×{:.4}), T = {t:.2} K (×{:.4}) → γ par la pression {g_p:.4}, par la température {g_t:.4} ; écart de pression dans le gaz {pspread:.1} Pa ; masse du gaz comprimé {:.6e} → {:.6e} ; air dans le piston ≤ {inside:.2e} ; {} pas, {} refaits",
            p, p / p0, t / t0, m0, m1, s.step_count, s.rollbacks
        );
        assert!((g_p - 1.4).abs() < 0.02 && (g_t - 1.4).abs() < 0.02, "pas l'adiabatique : γ {g_p} / {g_t}");
        assert!(((m1 - m0) / m0).abs() < 1e-3, "fuite autour du piston : {m0} → {m1}");
        assert!(pspread < 0.01 * p, "pression non uniforme dans le gaz comprimé : {pspread} Pa");
    }

    #[test]
    fn a_disc_towed_through_still_water_pushes_it_aside_without_pressure_jumps() {
        let mut s = scene(
            "départ scénario \"cuve vide\" grille 50 x 30 maille 1 cm\n\
             remplir rect (0, 0) (0.5, 0.25) avec \"eau\" à 20 °C\n\
             corps disque (0.1, 0.12) rayon 3 cm \"acier\" vitesse (0.1, 0) m/s\n",
        );
        let eau = s.reg.phases.iter().position(|p| p.name == "eau").unwrap();
        let m0 = s.total_mass(eau);
        // sonde sous la trajectoire : sa pression ne doit pas sauter quand le disque traverse les mailles
        let probe = s.idx(25, 4);
        let (mut last, mut jump, mut pmin, mut pmax) = (f64::NAN, 0.0f64, f64::MAX, f64::MIN);
        while s.time < 2.0 && !s.diverged {
            s.step();
            let p = s.p[probe];
            if s.time > 0.1 {
                if last.is_finite() {
                    jump = jump.max((p - last).abs());
                }
                pmin = pmin.min(p);
                pmax = pmax.max(p);
            }
            last = p;
        }
        assert!(!s.diverged && s.state_is_sane());
        let inside: f64 = (0..s.nx * s.ny).filter(|&c| s.body_frac[c] >= 1.0 - FLUID_TRACE).map(|c| s.mass[eau][c]).fold(0.0, f64::max);
        let dm = (s.total_mass(eau) / m0 - 1.0).abs();
        eprintln!(
            "disque tiré dans l'eau : en x = {:.3} m ; sonde {pmin:.1} … {pmax:.1} Pa, plus grand saut d'un pas {jump:.2} Pa ; eau dans le disque ≤ {inside:.2e} ; masse d'eau à {dm:.1e} ; vitesse max {:.3} m/s ; {} pas, {} refaits",
            s.bodies[0].pos[0], s.max_speed(), s.step_count, s.rollbacks
        );
        assert!((s.bodies[0].pos[0] - (0.1 + 0.1 * s.time)).abs() < 1e-9);
        assert!(dm < 1e-6, "masse d'eau {dm}");
        assert!(inside < 5e-2, "eau restée dans le disque : {inside}");
        assert!(jump < 50.0, "saut de pression de {jump} Pa quand le disque traverse les mailles");
        assert!(s.max_speed() < 1.0);
    }

    #[test]
    fn a_paddle_spinning_on_its_pivot_stirs_the_water() {
        let mut s = scene(
            "départ scénario \"cuve vide\" grille 40 x 40 maille 1 cm\n\
             remplir rect (0, 0) (0.4, 0.35) avec \"eau\" à 20 °C\n\
             corps rect (0.12, 0.19) (0.28, 0.21) \"acier\" pivot (0.2, 0.2) rotation 90\n",
        );
        let eau = s.reg.phases.iter().position(|p| p.name == "eau").unwrap();
        let m0 = s.total_mass(eau);
        run_to(&mut s, 2.0);
        let b = &s.bodies[0];
        assert!((b.angle - 0.5 * PI * s.time).abs() < 1e-9 && (b.pos[0] - 0.2).abs() < 1e-12 && (b.pos[1] - 0.2).abs() < 1e-12, "{:?} {}", b.pos, b.angle);
        // eau mise en mouvement près des bouts de la palette (ω r = 0.11 m/s à 7 cm du pivot)
        let near: f64 = (0..s.ny)
            .flat_map(|j| (0..s.nx).map(move |i| (i, j)))
            .filter(|&(i, j)| {
                let (x, y) = ((i as f64 + 0.5) * 0.01 - 0.2, (j as f64 + 0.5) * 0.01 - 0.2);
                let r = x.hypot(y);
                r > 0.05 && r < 0.1
            })
            .map(|(i, j)| {
                let (a, bb) = crate::simulation::multi::mp_view::cell_velocity(&s, i, j);
                a.hypot(bb)
            })
            .fold(0.0, f64::max);
        let inside: f64 = (0..s.nx * s.ny).filter(|&c| s.body_frac[c] >= 1.0 - FLUID_TRACE).map(|c| s.mass[eau][c]).fold(0.0, f64::max);
        let dm = (s.total_mass(eau) / m0 - 1.0).abs();
        eprintln!("palette sur pivot : eau près des bouts jusqu'à {near:.3} m/s ; eau dans la palette ≤ {inside:.2e} ; masse d'eau à {dm:.1e} ; {} pas, {} refaits", s.step_count, s.rollbacks);
        assert!(near > 0.02 && near < 0.5, "l'eau n'est pas brassée comme il faut : {near} m/s");
        assert!(dm < 1e-6, "masse d'eau {dm}");
    }

    #[test]
    fn rotation_about_a_pivot_keeps_the_distance_and_translation_moves_the_centre() {
        let mut b = RigidBody::new(Shape::Rect { w: 0.2, h: 0.02 }, 0, [0.3, 0.2], 300.0);
        b.pivot = Some([0.2, 0.2]);
        b.omega = 1.5;
        for _ in 0..1000 {
            b.advance(1e-3);
        }
        let d = (b.pos[0] - 0.2).hypot(b.pos[1] - 0.2);
        assert!((d - 0.1).abs() < 1e-12 && (b.angle - 1.5).abs() < 1e-12);
        assert!((b.pos[0] - (0.2 + 0.1 * 1.5f64.cos())).abs() < 1e-12 && (b.pos[1] - (0.2 + 0.1 * 1.5f64.sin())).abs() < 1e-12);
        let mut c = RigidBody::new(Shape::Disc { r: 0.01 }, 0, [0.0, 0.0], 300.0);
        c.vel = [1.0, -2.0];
        c.advance(0.5);
        assert_eq!(c.pos, [0.5, -1.0]);
    }

    /// hauteur d'eau d'une colonne de mailles (m), d'après sa masse
    fn water_level(s: &crate::simulation::multi::multiphase::MultiphaseSim, eau: usize, i: usize) -> f64 {
        (0..s.ny).map(|j| s.alpha[eau][s.idx(i, j)] * (1.0 - s.body_frac[s.idx(i, j)])).sum::<f64>() * s.dx
    }

    /// disque d'air de 4 cm qui avance à 0.1 m/s dans une cuve d'air de 20 cm, après `steps` pas
    fn moving_disc_in_air(steps: usize) -> crate::simulation::multi::multiphase::MultiphaseSim {
        let mut s = scene("départ scénario \"cuve vide\" grille 20 x 20 maille 1 cm\nbord haut mur\n");
        let mut b = RigidBody::new(Shape::Disc { r: 0.04 }, 0, [0.1, 0.1], 293.15);
        b.motion = Motion::imposed([0.1, 0.0], 0.0);
        s.add_body(b).unwrap();
        for _ in 0..steps {
            s.step();
        }
        s
    }

    /// fluide de la maille c ôté à la main (composition et température gardées)
    fn drain(s: &mut crate::simulation::multi::multiphase::MultiphaseSim, c: usize, keep: f64) {
        for k in 0..s.mass.len() {
            s.mass[k][c] *= keep;
        }
        for g in 0..s.eg.len() {
            s.eg[g][c] *= keep;
        }
        s.e[c] *= keep;
        s.refresh();
    }

    /// Maille dont le fluide n'occupe plus la moitié de sa place à côté d'un corps en mouvement (un mécanisme la découvre sans
    /// qu'une face y porte de fluide ; vidée ici à la main) : sa voisine du côté du fluide la remplit au pas suivant. Sans cela, sa
    /// capacité quasi nulle derrière des faces ouvertes rendait la conduction explicite instable (NaN dans tout le domaine).
    /// (On compare sa masse à celle du même pas sans vidange : vidée sans qu'un corps lui ait rendu de place, le gaz qui la remplit
    /// s'y échauffe comme dans une détente dans le vide, et son volume ne dit rien)
    #[test]
    fn a_half_empty_cell_beside_a_moving_body_is_refilled() {
        let mut s = moving_disc_in_air(3);
        let c = (0..s.nx * s.ny).find(|&c| !s.is_solid(c) && s.body_frac[c] > 0.3 && s.body_frac[c] < 0.7).unwrap();
        let cell_mass = |s: &crate::simulation::multi::multiphase::MultiphaseSim| (0..s.mass.len()).map(|k| s.mass[k][c]).sum::<f64>();
        let witness = {
            let mut r = moving_disc_in_air(3);
            r.step();
            cell_mass(&r)
        };
        drain(&mut s, c, 1e-9);
        let m0: f64 = (0..s.mass.len()).map(|k| s.total_mass(k)).sum();
        s.step();
        let m1: f64 = (0..s.mass.len()).map(|k| s.total_mass(k)).sum();
        assert!(!s.diverged && s.state_is_sane());
        assert!(cell_mass(&s) > 0.5 * witness, "masse de la maille {} pour {witness}", cell_mass(&s));
        assert!((m1 / m0 - 1.0).abs() < 1e-9, "masse {m0} → {m1}");
    }

    /// Poche de mailles presque vides le long d'un corps en mouvement (une maille à moitié couverte et toutes ses voisines du côté
    /// du fluide, dont deux au moins en partie couvertes, vidées ici à la main) : dès que le corps bouge, la maille du fond, dont
    /// aucune voisine n'a de quoi la remplir, reçoit le fluide de la maille pleine la plus proche, à travers la poche. (Seule une
    /// voisine la remplissait : presque vide elle aussi, elle ne lui donnait presque rien, et la projection ne la remplissait
    /// qu'après la conduction explicite — dans le moteur à vilebrequin, la capacité quasi nulle d'une telle maille demandait à la
    /// conduction 48 000 sous-pas.) Les voisines que le corps ne touche pas sont laissées à la projection
    #[test]
    fn a_pocket_of_nearly_empty_cells_beside_a_moving_body_is_refilled() {
        let mut s = moving_disc_in_air(3);
        let nx = s.nx;
        let near = |s: &crate::simulation::multi::multiphase::MultiphaseSim, c: usize| -> Vec<usize> {
            [c - 1, c + 1, c - nx, c + nx].into_iter().filter(|&m| !s.is_solid(m) && !s.body_trace(m)).collect()
        };
        let c = (0..s.nx * s.ny)
            .find(|&c| {
                !s.is_solid(c)
                    && s.body_frac[c] > 0.3
                    && s.body_frac[c] < 0.7
                    && near(&s, c).iter().filter(|&&m| s.body_frac[m] > 0.0).count() >= 2
            })
            .unwrap();
        let pocket: Vec<usize> = std::iter::once(c).chain(near(&s, c)).collect();
        for &m in &pocket {
            drain(&mut s, m, 1e-9);
        }
        let (m0, e0) = (s.total_mass_all(), s.e.iter().sum::<f64>());
        let (t, dt) = (s.time, s.last_dt);
        s.move_bodies(t, t + dt);
        let (m1, e1) = (s.total_mass_all(), s.e.iter().sum::<f64>());
        // place que le fluide remplit à sa pression, dans chaque maille de la poche
        let fill: Vec<f64> =
            pocket.iter().map(|&m| (s.cell_volume(m, s.p[m]) - s.body_volume(m)) / (1.0 - s.body_volume(m))).collect();
        eprintln!(
            "poche {:?} (couvertes à {:?}) : remplies à {fill:?}",
            pocket.iter().map(|&m| (m % nx, m / nx)).collect::<Vec<_>>(),
            pocket.iter().map(|&m| s.body_frac[m]).collect::<Vec<_>>()
        );
        assert!(pocket.iter().zip(&fill).all(|(&m, &f)| s.body_frac[m] == 0.0 || f > 0.25), "poche mal remplie : {fill:?}");
        assert!((m1 / m0 - 1.0).abs() < 1e-13 && (e1 / e0 - 1.0).abs() < 1e-13, "masse {m0} → {m1}, énergie {e0} → {e1}");
    }

    /// Maille couverte à 99 % par un corps, entre de l'air à 300 K dessous et à 400 K dessus, que le transport vide par le bas : ce
    /// qui reste garde sa température (350 K). Reconstruite à la face (ordre 2, 327.5 K), celle du fluide qui part différait de la
    /// sienne, et l'écart, porté par les 99.9 % du fluide qui partent, revenait au reste multiplié par mille (trace d'une maille que
    /// recouvre la bielle du moteur 4 temps à 2316 K au lieu de 292 K, que l'échange avec l'acier faisait passer sous zéro)
    #[test]
    fn a_cell_drained_by_the_transport_keeps_its_temperature() {
        let mut s = scene(
            "départ scénario \"cuve vide\" grille 10 x 10 maille 1 cm gravité 0
             remplir rect (0, 0) (0.1, 0.05) avec \"air\" à 300 K
             remplir rect (0, 0.05) (0.1, 0.06) avec \"air\" à 350 K
             remplir rect (0, 0.06) (0.1, 0.1) avec \"air\" à 400 K
             corps rect (0.02, 0.0501) (0.08, 0.08) \"acier\" à 350 K
",
        );
        let c = s.idx(4, 5);
        assert!(s.body_frac[c] > 0.98 && s.body_frac[c] < 0.995 && (s.temp[c] - 350.0).abs() < 0.5, "{} {}", s.body_frac[c], s.temp[c]);
        let mass = |s: &crate::simulation::multi::multiphase::MultiphaseSim| (0..s.mass.len()).map(|k| s.mass[k][c]).sum::<f64>();
        s.u.iter_mut().for_each(|x| *x = 0.0);
        s.v.iter_mut().for_each(|x| *x = 0.0);
        let f = s.vidx(4, 5);
        s.v[f] = -1.0;
        let m0 = mass(&s);
        s.advect_mass_energy(1e-3);
        let (m1, t1) = (mass(&s), s.temp[c]);
        eprintln!("maille vidée par le transport : masse ×{:.2e}, {t1:.2} K (avant 350 K)", m1 / m0);
        assert!(m1 < 0.01 * m0, "maille pas vidée : masse ×{}", m1 / m0);
        assert!((t1 - 350.0).abs() < 1.0, "reste à {t1} K");
    }

    /// Maille entièrement couverte vidée de sa trace (masse volumique nulle) : le pas reste fini. La borne de viscosité près des corps
    /// en mouvement prenait sa masse volumique nulle : pas nul, et « divergence » sans que le pas ait baissé (moteur à vilebrequin)
    #[test]
    fn an_emptied_covered_cell_does_not_stop_the_clock() {
        let mut s = moving_disc_in_air(1);
        let nx = s.nx;
        let c = (0..s.nx * s.ny)
            .find(|&c| s.body_trace(c) && [c - 1, c + 1, c - nx, c + nx].iter().any(|&m| !s.is_solid(m) && !s.body_trace(m)))
            .unwrap();
        drain(&mut s, c, 0.0);
        assert_eq!(s.rho_mix[c], 0.0);
        let dt = s.choose_dt();
        assert!(dt > 1e-4, "pas {dt}");
        s.step();
        assert!(!s.diverged && s.state_is_sane());
    }

    #[test]
    fn a_body_as_dense_as_the_water_stays_where_it_is() {
        let mut s = scene(
            "départ scénario \"cuve vide\" grille 30 x 40 maille 1 cm\n\
             remplir rect (0, 0) (0.3, 0.3) avec \"eau\" à 20 °C\n",
        );
        let rho_w = s.rho_mix[s.idx(15, 15)];
        let mut b = RigidBody::new(Shape::Disc { r: 0.04 }, 0, [0.153, 0.147], 293.15);
        b.rho = Some(rho_w);
        s.add_body(b).unwrap();
        run_to(&mut s, 1.0);
        let b = &s.bodies[0];
        let (dx, dy) = (b.pos[0] - 0.153, b.pos[1] - 0.147);
        let f = s.body_force[0];
        eprintln!(
            "corps neutre : déplacé de ({dx:.2e}, {dy:.2e}) m, vitesse ({:.2e}, {:.2e}) m/s, ω {:.2e} rad/s ; force du fluide ({:.4}, {:.4}) N/m pour un poids de {:.4} N/m ; {} pas, {} refaits",
            b.vel[0], b.vel[1], b.omega, f[0], f[1], rho_w * PI * 0.0016 * 9.81, s.step_count, s.rollbacks
        );
        assert!(dx.hypot(dy) < 1e-4, "le corps a bougé de ({dx}, {dy}) m");
        assert!(b.vel[0].hypot(b.vel[1]) < 1e-4, "vitesse {:?}", b.vel);
    }

    #[test]
    fn a_steel_disc_falls_freely_in_air() {
        let mut s = scene("départ scénario \"cuve vide\" grille 40 x 50 maille 1 cm\n");
        let air = s.ambient_phase;
        let rho_a = s.rho_mix[s.idx(20, 25)];
        let b = RigidBody::new(Shape::Disc { r: 0.02 }, 0, [0.2, 0.4], 293.15);
        s.add_body(b).unwrap();
        let _ = air;
        let rho_s = s.reg.solids[0].rho;
        // chute dans le vide, moins la poussée d'Archimède et la masse ajoutée de l'air (ρ_a π r² : coefficient 1 pour un cylindre)
        let gp = 9.81 * (rho_s - rho_a) / (rho_s + rho_a);
        // accélération lue par les formules (`acc`) : celle de la chute, le pas passant de 10 à 0.8 ms (l'écart de vitesse d'un pas au
        // suivant divisé par le seul pas courant en donnait h_{n−1}/h_n fois)
        let (mut dt_max, mut acc_err) = (0.0f64, 0.0f64);
        while s.time < 0.2 && !s.diverged {
            dt_max = dt_max.max(s.step());
            if s.step_count > 3 {
                acc_err = acc_err.max((s.bodies[0].acc[1] + gp).abs());
            }
        }
        assert!(!s.diverged && s.state_is_sane());
        let t = s.time;
        let (y, v) = (s.bodies[0].pos[1], s.bodies[0].vel[1]);
        let (y_th, v_th) = (0.4 - 0.5 * gp * t * t, -gp * t);
        // saute-mouton (`move_bodies`) : la position est celle de la chute, au départ près (`KickStart`) ; la vitesse de fin de
        // projection a un demi-pas d'avance, ½ g dt (avant le saute-mouton, la position avait ici 2.8 mm de retard)
        let ahead = 0.5 * gp * s.last_dt;
        eprintln!(
            "chute dans l'air : t {t:.4} s, y {y:.6} m (attendu {y_th:.6}), vy {v:.4} m/s (attendu {v_th:.4}, demi-pas d'avance {ahead:.4}) ; accélération lue à {acc_err:.2e} m/s² près ; x {:.2e}, ω {:.2e} ; {} pas, jusqu'à {:.1} ms",
            s.bodies[0].pos[0] - 0.2,
            s.bodies[0].omega,
            s.step_count,
            1e3 * dt_max
        );
        assert!((y - y_th).abs() < 1e-4, "chute : y = {y} m pour {y_th} m");
        assert!((v - (v_th - ahead)).abs() < 0.002 * gp * t, "vitesse {v} au lieu de {v_th} (demi-pas d'avance {ahead})");
        // relevée (`synced_velocity`) : celle de l'instant de la position, sans le demi-pas
        let vs = s.bodies[0].synced_velocity()[1];
        eprintln!("vitesse relevée {vs:.5} m/s (attendu {v_th:.5}, écart {:.1e})", (vs - v_th) / v_th);
        assert!((vs - v_th).abs() < 5e-4 * gp * t, "vitesse relevée {vs} au lieu de {v_th}");
        assert!(acc_err < 2e-3 * gp, "accélération lue à {acc_err} m/s² de la chute");
        assert!((s.bodies[0].pos[0] - 0.2).abs() < 1e-5 && s.bodies[0].omega.abs() < 1e-3, "le disque dérive ou tourne");
    }

    #[test]
    fn a_wooden_block_floats_at_the_archimedes_draft() {
        for (rho_b, h, name) in [(600.0, 0.04, "bois"), (240.0, 0.06, "liège")] {
            let mut s = scene(
                "départ scénario \"cuve vide\" grille 60 x 30 maille 1 cm\n\
                 remplir rect (0, 0) (0.6, 0.15) avec \"eau\" à 20 °C\n",
            );
            let eau = s.reg.phases.iter().position(|p| p.name == "eau").unwrap();
            let (rho_w, rho_a) = (s.rho_mix[s.idx(5, 3)], s.rho_mix[s.idx(5, 25)]);
            // tirant d'eau d'équilibre : (ρ_c − ρ_a) / (ρ_e − ρ_a) h ; posé avec 0.5 cm de moins
            let d_eq = (rho_b - rho_a) / (rho_w - rho_a) * h;
            let mut b = RigidBody::new(Shape::Rect { w: 0.1, h }, 0, [0.3, 0.15 - (d_eq - 0.005) + 0.5 * h], 293.15);
            b.rho = Some(rho_b);
            s.add_body(b).unwrap();
            let m0 = s.total_mass(eau);
            let mut ys = vec![];
            while s.time < 4.0 && !s.diverged {
                s.step();
                ys.push((s.time, s.bodies[0].pos[1]));
            }
            assert!(!s.diverged && s.state_is_sane(), "{name} : état invalide à t = {}", s.time);
            let b = &s.bodies[0];
            // tirant d'eau moyen sur la dernière seconde (la cuve est fermée : les vagues du flotteur y reviennent, il oscille encore un
            // peu autour de son équilibre)
            let level = 0.5 * (water_level(&s, eau, 3) + water_level(&s, eau, 56));
            let late: Vec<f64> = ys.iter().filter(|(t, _)| *t > 3.0).map(|(_, y)| *y).collect();
            let y_mean = late.iter().sum::<f64>() / late.len() as f64;
            let draft = level - (y_mean - 0.5 * h);
            let swing = late.iter().cloned().fold(f64::MIN, f64::max) - late.iter().cloned().fold(f64::MAX, f64::min);
            let first: Vec<f64> = ys.iter().filter(|(t, _)| *t < 1.0).map(|(_, y)| *y).collect();
            let swing0 = first.iter().cloned().fold(f64::MIN, f64::max) - first.iter().cloned().fold(f64::MAX, f64::min);
            eprintln!(
                "flotteur {name} (ρ {rho_b}) : tirant d'eau moyen {:.3} cm (attendu {:.3}), angle {:.2e} rad ; amplitude {:.2} mm la 1re seconde, {:.2} mm la 4e ; masse d'eau à {:.1e} ; {} pas, {} refaits",
                draft * 100.0,
                d_eq * 100.0,
                b.angle,
                swing0 * 1e3,
                swing * 1e3,
                (s.total_mass(eau) / m0 - 1.0).abs(),
                s.step_count,
                s.rollbacks
            );
            assert!((draft - d_eq).abs() < 0.1 * s.dx, "{name} : tirant d'eau {draft} m au lieu de {d_eq} m");
            assert!(swing < 0.7 * swing0, "{name} : l'oscillation ne décroît pas ({swing} m la 4e seconde, {swing0} m la 1re)");
            assert!(b.angle.abs() < 0.05, "{name} : le flotteur se renverse ({} rad)", b.angle);
        }
    }

    /// Écoulement uniforme d'huile autour d'un disque fixe de `cells` mailles de diamètre, au nombre de Reynolds `re` : C_D moyen sur
    /// la fin du calcul (25 d/U) et nombre de pas.
    fn fixed_disc_drag(re: f64, cells: usize) -> (f64, usize) {
        let d = 0.01;
        let dx = d / cells as f64;
        let (nx, ny) = (30 * cells, 15 * cells);
        let probe = scene(&format!("départ scénario \"cuve vide\" grille 4 x 4 maille {dx} m\nremplir partout avec \"huile\" à 20 °C\n"));
        let (rho, mu) = (probe.rho_mix[5], probe.mu_cell[5]);
        let u = re * mu / (rho * d);
        let mut s = scene(&format!(
            "départ scénario \"cuve vide\" grille {nx} x {ny} maille {dx} m\n\
             gravité (0, 0)\n\
             remplir partout avec \"huile\" à 20 °C\n\
             bord haut mur\n\
             bord bas mur\n\
             bord gauche entrée ({u}, 0) m/s à 20 °C \"huile\"\n\
             bord droite ouvert\n\
             corps disque ({}, {}) rayon {} \"acier\"\n",
            8.0 * d,
            7.5 * d,
            0.5 * d
        ));
        s.surface_tension = false;
        let t_end = 25.0 * d / u;
        let (mut sum, mut sv, mut n) = (0.0, 0.0, 0usize);
        while s.time < t_end && !s.diverged {
            s.step();
            if s.time > 0.8 * t_end {
                sum += s.body_force[0][0];
                sv += s.body_force_visc[0][0];
                n += 1;
            }
        }
        assert!(!s.diverged && s.state_is_sane());
        let q = 0.5 * rho * u * u * d * n.max(1) as f64;
        eprintln!("    (fixe : frottement C_Df = {:.3}, pression C_Dp = {:.3})", sv / q, (sum - sv) / q);
        (sum / q, s.step_count)
    }

    /// Le même disque TIRÉ à vitesse constante dans l'huile au repos (mouvement imposé) : C_D moyen sur la fin du trajet (25 d).
    fn towed_disc_drag(re: f64, cells: usize, dt_max: f64) -> (f64, usize) {
        let d = 0.01;
        let dx = d / cells as f64;
        let (nx, ny) = (45 * cells, 15 * cells);
        let probe = scene(&format!("départ scénario \"cuve vide\" grille 4 x 4 maille {dx} m\nremplir partout avec \"huile\" à 20 °C\n"));
        let (rho, mu) = (probe.rho_mix[5], probe.mu_cell[5]);
        let u = re * mu / (rho * d);
        let mut s = scene(&format!(
            "départ scénario \"cuve vide\" grille {nx} x {ny} maille {dx} m\n\
             gravité (0, 0)\n\
             remplir partout avec \"huile\" à 20 °C\n\
             bord haut mur\n\
             corps disque ({}, {}) rayon {} \"acier\" vitesse ({u}, 0) m/s\n",
            5.0 * d,
            7.5 * d,
            0.5 * d
        ));
        s.surface_tension = false;
        s.dt_max = s.dt_max.min(dt_max);
        let t_end = 25.0 * d / u;
        let (mut sum, mut sv, mut n) = (0.0, 0.0, 0usize);
        while s.time < t_end && !s.diverged {
            s.step();
            if s.time > 0.8 * t_end {
                sum -= s.body_force[0][0];
                sv -= s.body_force_visc[0][0];
                n += 1;
            }
        }
        assert!(!s.diverged && s.state_is_sane());
        let q = 0.5 * rho * u * u * d * n.max(1) as f64;
        eprintln!("    (tiré : frottement C_Df = {:.3}, pression C_Dp = {:.3})", sv / q, (sum - sv) / q);
        (sum / q, s.step_count)
    }

    /// Le même disque qui suit le courant (dans l'eau), pas à pas : sa force en unités de ½ρU²d, avec la place de son centre dans sa
    /// maille. Le « bruit » est une fonction de cette place (≈ −10 à 0.1–0.2 maille, +8 à 0.45, et ainsi à chaque maille traversée),
    /// avec des pressions de ±100 Pa (≈ ρ U dx / dt). Diagnostic : `cargo test --release co_moving_steps -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn co_moving_steps_diag() {
        let (d, cells, u) = (0.01, 10usize, 0.142);
        let dx = d / cells as f64;
        let mut s = scene(&format!(
            "départ scénario \"cuve vide\" grille {} x {} maille {dx} m\n\
             gravité (0, 0)\n\
             remplir partout avec \"eau\" à 20 °C\n\
             bord haut mur\n\
             bord bas mur\n\
             bord gauche entrée ({u}, 0) m/s à 20 °C \"eau\"\n\
             bord droite ouvert\n\
             vitesse partout ({u}, 0) m/s\n\
             corps disque ({}, {}) rayon {} \"acier\" vitesse ({u}, 0) m/s\n",
            30 * cells,
            10 * cells,
            5.0 * d,
            5.0 * d,
            0.5 * d
        ));
        s.surface_tension = false;
        let rho = s.rho_mix[5];
        let q = 0.5 * rho * u * u * d;
        let mut k = 0;
        while s.time < 4.0 * d / u && !s.diverged {
            s.step();
            k += 1;
            if k > 60 && k < 140 {
                let x = s.bodies[0].pos[0];
                // (mailles résolues seulement — une maille entièrement couverte garde la pression qu'elle avait en se couvrant ; α de
                // la maille du maximum)
                let act: Vec<usize> = (0..s.p.len()).filter(|&c| !s.body_trace(c)).collect();
                let pmin = act.iter().map(|&c| s.p[c]).fold(f64::MAX, f64::min) - 101325.0;
                let cmax = *act.iter().max_by(|&&a, &&b| s.p[a].total_cmp(&s.p[b])).unwrap();
                eprintln!(
                    "pas {k} dt {:.2e} x/dx {:.3} Fx {:+.3} Fy {:+.3} p [{:+.2}, {:+.2}] Pa (α {:.4})",
                    s.last_dt,
                    (x / dx).fract(),
                    s.body_force[0][0] / q,
                    s.body_force[0][1] / q,
                    pmin,
                    s.p[cmax] - 101325.0,
                    s.body_frac[cmax]
                );
            }
        }
    }

    /// Disque qui avance À LA VITESSE du courant (mouvement imposé dans un écoulement uniforme) : le fluide est au repos par rapport à
    /// lui, la force doit être nulle — toute force est un défaut du bord mobile. Diagnostic : `cargo test --release co_moving --
    /// --ignored --nocapture`
    #[test]
    #[ignore]
    fn co_moving_disc_diag() {
        for (fluid, u) in [("huile", 0.142), ("eau", 0.142)] {
            let (d, cells) = (0.01, 10usize);
            let dx = d / cells as f64;
            let mut s = scene(&format!(
                "départ scénario \"cuve vide\" grille {} x {} maille {dx} m\n\
                 gravité (0, 0)\n\
                 remplir partout avec \"{fluid}\" à 20 °C\n\
                 bord haut mur\n\
                 bord bas mur\n\
                 bord gauche entrée ({u}, 0) m/s à 20 °C \"{fluid}\"\n\
                 bord droite ouvert\n\
                 vitesse partout ({u}, 0) m/s\n\
                 corps disque ({}, {}) rayon {} \"acier\" vitesse ({u}, 0) m/s\n",
                30 * cells,
                10 * cells,
                5.0 * d,
                5.0 * d,
                0.5 * d
            ));
            s.surface_tension = false;
            let rho = s.rho_mix[5];
            let q = 0.5 * rho * u * u * d;
            let mut line = String::new();
            let (mut sum, mut sv, mut n) = (0.0, 0.0, 0usize);
            while s.time < 10.0 * d / u && !s.diverged {
                s.step();
                if s.step_count % 40 == 0 {
                    line += &format!(" {:.3}/{:.3}", s.body_force[0][0] / q, s.body_force_visc[0][0] / q);
                }
                if s.time > 3.0 * d / u {
                    sum += s.body_force[0][0];
                    sv += s.body_force_visc[0][0];
                    n += 1;
                }
            }
            let m = n.max(1) as f64;
            // vitesse du mélange (u + (1 − A) V) / V aux faces u, par classe d'ouverture
            let (wu, _) = s.mixture_velocity();
            let mut classes: [(f64, f64, f64, usize); 4] = [(0.0, f64::MAX, f64::MIN, 0); 4];
            for j in 0..s.ny {
                for i in 1..s.nx {
                    let f = j * (s.nx + 1) + i;
                    let (a, c) = (s.body_frac[j * s.nx + i - 1], s.body_frac[j * s.nx + i]);
                    if a.max(c) <= 0.0 && !(i > 1 && s.body_frac[j * s.nx + i - 2] > 0.0) && !(i + 1 < s.nx && s.body_frac[j * s.nx + i + 1] > 0.0) {
                        continue;
                    }
                    let open = s.u_open(i, j);
                    let k = if a.max(c) <= 0.0 { 3 } else if open <= 0.0 { if a.min(c) >= 1.0 - FLUID_TRACE { 0 } else { 1 } } else { 2 };
                    let r = wu[f] / u;
                    let e = &mut classes[k];
                    e.0 += r;
                    e.1 = e.1.min(r);
                    e.2 = e.2.max(r);
                    e.3 += 1;
                }
            }
            let names = ["intérieur", "fermées au bord", "partiellement ouvertes", "voisines hors du corps"];
            let stats: Vec<String> = classes.iter().zip(names).map(|(c, nm)| format!("{nm} {:.3} [{:.3} … {:.3}] ({})", c.0 / c.3.max(1) as f64, c.1, c.2, c.3)).collect();
            eprintln!("    w/V aux faces u : {}", stats.join(" ; "));
            eprintln!(
                "disque qui suit le courant ({fluid}, {u} m/s) : force moyenne en unités de ½ρU²d : {:.3} (frottement {:.3}, pression {:.3}) ; au fil des pas (total/frottement) :{line} ; {} pas",
                sum / m / q,
                sv / m / q,
                (sum - sv) / m / q,
                s.step_count
            );
        }
    }

    /// Convergence en maillage de la traînée d'un disque tiré (Re = 20, domaine de 30 × 10 diamètres, trajet de 15 diamètres).
    /// Diagnostic : `cargo test --release towed_drag_resolution -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn towed_drag_resolution_diag() {
        let list: Vec<usize> = std::env::var("MP_CELLS").ok().map_or(vec![10, 20], |v| v.split(',').filter_map(|x| x.parse().ok()).collect());
        for cells in list {
            let d = 0.01;
            let dx = d / cells as f64;
            let probe = scene(&format!("départ scénario \"cuve vide\" grille 4 x 4 maille {dx} m\nremplir partout avec \"huile\" à 20 °C\n"));
            let (rho, mu) = (probe.rho_mix[5], probe.mu_cell[5]);
            let u = 20.0 * mu / (rho * d);
            let mut s = scene(&format!(
                "départ scénario \"cuve vide\" grille {} x {} maille {dx} m\n\
                 gravité (0, 0)\n\
                 remplir partout avec \"huile\" à 20 °C\n\
                 bord haut mur\n\
                 corps disque ({}, {}) rayon {} \"acier\" vitesse ({u}, 0) m/s\n",
                30 * cells,
                10 * cells,
                5.0 * d,
                5.0 * d,
                0.5 * d
            ));
            s.surface_tension = false;
            let t_end = 15.0 * d / u;
            let (mut sum, mut sv, mut n) = (0.0, 0.0, 0usize);
            while s.time < t_end && !s.diverged {
                s.step();
                if s.time > 0.75 * t_end {
                    sum -= s.body_force[0][0];
                    sv -= s.body_force_visc[0][0];
                    n += 1;
                }
            }
            let q = 0.5 * rho * u * u * d * n.max(1) as f64;
            eprintln!("disque tiré à Re = 20, {cells} mailles par diamètre : C_D = {:.3} (frottement {:.3}, pression {:.3}) ; {} pas", sum / q, sv / q, (sum - sv) / q, s.step_count);
        }
    }

    /// Traînée d'un disque fixe dans un écoulement uniforme, comparée aux calculs de Dennis & Chang (1970, écoulement stationnaire
    /// non confiné) : C_D = 2.05 à Re = 20, 1.522 à Re = 40. Diagnostic (quelques minutes) :
    /// `cargo test --release drag_of_a_fixed_disc -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn drag_of_a_fixed_disc_diag() {
        for (re, cd_ref) in [(20.0, 2.05), (40.0, 1.522)] {
            let (cd, steps) = fixed_disc_drag(re, 10);
            eprintln!("disque fixe, Re = {re}, 10 mailles par diamètre : C_D = {cd:.3} (Dennis & Chang : {cd_ref}, écart {:+.1} %) ; {steps} pas", 100.0 * (cd / cd_ref - 1.0));
            let (cd, steps) = towed_disc_drag(re, 10, 1.0);
            eprintln!("disque tiré, Re = {re}, 10 mailles par diamètre : C_D = {cd:.3} (Dennis & Chang : {cd_ref}, écart {:+.1} %) ; {steps} pas", 100.0 * (cd / cd_ref - 1.0));
        }
    }

    /// Disque qui sédimente dans l'huile (masse volumique choisie pour Re ≈ 20 à la vitesse limite) : vitesse limite comparée à
    /// l'équilibre poids − poussée = traînée avec le C_D de Dennis & Chang. Diagnostic : `cargo test --release settling_disc --
    /// --ignored --nocapture`
    #[test]
    #[ignore]
    fn settling_disc_diag() {
        let (d, cells, cd) = (0.01, 10usize, 2.05);
        let dx = d / cells as f64;
        let probe = scene(&format!("départ scénario \"cuve vide\" grille 4 x 4 maille {dx} m\nremplir partout avec \"huile\" à 20 °C\n"));
        let (rho, mu) = (probe.rho_mix[5], probe.mu_cell[5]);
        let u = 20.0 * mu / (rho * d);
        // (ρ_c − ρ) g π d²/4 = ½ ρ U² d C_D
        let rho_b = rho + 0.5 * rho * u * u * d * cd / (9.81 * PI * d * d / 4.0);
        let (nx, ny) = (15 * cells, 40 * cells);
        let mut s = scene(&format!(
            "départ scénario \"cuve vide\" grille {nx} x {ny} maille {dx} m\n\
             remplir partout avec \"huile\" à 20 °C\n\
             bord haut mur\n\
             corps disque ({}, {}) rayon {} \"acier\" libre masse volumique {rho_b} kg/m3\n",
            7.5 * d,
            34.0 * d,
            0.5 * d
        ));
        s.surface_tension = false;
        let mut last = vec![];
        let clock = std::time::Instant::now();
        while s.time < 30.0 * d / u && !s.diverged && s.bodies[0].pos[1] > 6.0 * d {
            s.step();
            last.push((s.time, s.bodies[0].vel[1]));
            if s.step_count % 100 == 0 {
                eprintln!(
                    "  t {:.3} s, y {:.4} m, vy {:.4} m/s ({} pas, {:.1} s, {} refaits)",
                    s.time,
                    s.bodies[0].pos[1],
                    s.bodies[0].vel[1],
                    s.step_count,
                    clock.elapsed().as_secs_f64(),
                    s.rollbacks
                );
            }
        }
        assert!(!s.diverged && s.state_is_sane());
        let t1 = s.time;
        let tail: Vec<f64> = last.iter().filter(|(t, _)| *t > 0.8 * t1).map(|(_, v)| -*v).collect();
        let v = tail.iter().sum::<f64>() / tail.len().max(1) as f64;
        let b = &s.bodies[0];
        eprintln!(
            "disque qui sédimente (ρ {rho_b:.1} dans l'huile à {rho:.1}, Re visé 20) : vitesse limite {v:.4} m/s (attendue {u:.4}, écart {:+.1} %, Re {:.1}) ; dérive x {:.2e} m, ω {:.2e} ; t {t1:.2} s, {} pas",
            100.0 * (v / u - 1.0),
            rho * v * d / mu,
            b.pos[0] - 7.5 * d,
            b.omega,
            s.step_count
        );
    }

    #[test]
    fn a_floating_flap_on_its_hinge_rises_to_the_vertical() {
        // plaque de 12 × 2 cm, deux fois plus légère que l'eau, sur une charnière au fond à son extrémité, partie à 45° : la poussée la
        // redresse à la verticale, où elle s'arrête (l'eau amortit le mouvement)
        let (q, l, a0) = ([0.15f64, 0.05f64], 0.12f64, 45f64.to_radians());
        let c = [q[0] + 0.5 * l * a0.cos(), q[1] + 0.5 * l * a0.sin()];
        let mut s = scene(&format!(
            "départ scénario \"cuve vide\" grille 40 x 32 maille 1 cm\n\
             remplir rect (0, 0) (0.4, 0.25) avec \"eau\" à 20 °C\n\
             corps rect ({}, {}) ({}, {}) \"acier\" angle 45 libre pivot ({}, {}) masse volumique 500 kg/m3\n",
            c[0] - 0.5 * l,
            c[1] - 0.01,
            c[0] + 0.5 * l,
            c[1] + 0.01,
            q[0],
            q[1]
        ));
        let eau = s.reg.phases.iter().position(|p| p.name == "eau").unwrap();
        let m0 = s.total_mass(eau);
        let mut angles = vec![];
        while s.time < 3.0 && !s.diverged {
            s.step();
            angles.push((s.time, s.bodies[0].angle.to_degrees()));
        }
        assert!(!s.diverged && s.state_is_sane(), "état invalide à t = {}", s.time);
        let b = &s.bodies[0];
        let dist = (b.pos[0] - q[0]).hypot(b.pos[1] - q[1]);
        // il dépasse la verticale puis oscille autour, de moins en moins
        let window = |t0: f64, t1: f64| -> (f64, f64) {
            let a: Vec<f64> = angles.iter().filter(|(t, _)| *t >= t0 && *t < t1).map(|(_, a)| *a).collect();
            (a.iter().sum::<f64>() / a.len() as f64, a.iter().cloned().fold(f64::MIN, f64::max) - a.iter().cloned().fold(f64::MAX, f64::min))
        };
        let (_, swing1) = window(0.5, 1.5);
        let (mean3, swing3) = window(2.0, 3.0);
        let peak = angles.iter().map(|(_, a)| *a).fold(f64::MIN, f64::max);
        eprintln!(
            "clapet flottant : angle moyen {mean3:.2}° la 3e seconde (amplitude {swing3:.2}°, {swing1:.2}° de 0.5 à 1.5 s ; au plus {peak:.2}°), distance au pivot {dist:.6} m ; masse d'eau à {:.1e} ; {} pas, {} refaits",
            (s.total_mass(eau) / m0 - 1.0).abs(),
            s.step_count,
            s.rollbacks
        );
        assert!((dist - 0.5 * l).abs() < 1e-9, "le centre s'éloigne de la charnière : {dist}");
        assert!(peak > 90.0, "le clapet ne se redresse pas ({peak}°)");
        assert!((mean3 - 90.0).abs() < 3.0, "le clapet n'oscille pas autour de la verticale : {mean3}°");
        assert!(swing3 < 0.7 * swing1, "l'oscillation du clapet ne décroît pas : {swing3}° la 3e seconde, {swing1}° avant");
    }

    /// Clapet flottant sur son pivot, à moitié dans l'eau (AUDIT.md N1)
    const FLOATING_FLAP: &str = "départ scénario \"cuve vide\" grille 40 x 32 maille 1 cm\n\
         remplir rect (0, 0) (0.4, 0.25) avec \"eau\" à 20 °C\n\
         corps rect (0.1324, 0.0824) (0.2524, 0.1024) \"acier\" angle 45 libre pivot (0.15, 0.05) masse volumique 500 kg/m3\n";
    /// Deux flotteurs lâchés sur l'eau, une plaque et un disque (AUDIT.md N1)
    const TWO_FLOATS: &str = "départ scénario \"Cuve vide\" grille 80 x 40 maille 1 cm\n\
         remplir rect (0, 0) (0.8, 0.2) avec \"eau\" à 20 °C\n\
         corps rect (0.15, 0.19) (0.27, 0.23) \"verre\" libre masse volumique 600 kg/m3\n\
         corps disque (0.6, 0.215) rayon 3 cm \"verre\" libre masse volumique 240 kg/m3\n";

    /// Newton des corps libres (AUDIT.md N1) : avec la jacobienne exacte du système couplé, −(A + (dt/dx²) F W Jᵀ), résolue par
    /// GMRES, Newton converge en deux itérations, comme sans corps. Avec le terme symétrique F W Fᵀ d'avant, il ne convergeait que
    /// linéairement : clapet, 3.89 itérations par projection, 100 sur 109 au plafond NEWTON_MAX, ‖b‖ final jusqu'à 1.1e-3 du
    /// premier ; flotteurs, 4.00 et 1.1e-3.
    #[test]
    fn newton_converges_in_two_iterations_with_free_bodies() {
        use crate::simulation::multi::mp_pressure::{NEWTON_MAX, NEWTON_TRACE};
        for (name, text) in [("clapet", FLOATING_FLAP), ("flotteurs", TWO_FLOATS)] {
            let mut s = scene(text);
            let (mut steps, mut its, mut at_cap, mut worst) = (0usize, 0usize, 0usize, 0.0f64);
            while s.time < 0.5 && !s.diverged {
                s.step();
                let tr = NEWTON_TRACE.with(|t| t.borrow().clone());
                if tr.is_empty() {
                    continue;
                }
                steps += 1;
                its += tr.len();
                at_cap += (tr.len() >= NEWTON_MAX) as usize;
                worst = worst.max(tr.last().unwrap()[0] / tr[0][0].max(1e-300));
            }
            assert!(!s.diverged && steps > 20, "{name} : {steps} projections, divergé : {}", s.diverged);
            let mean = its as f64 / steps as f64;
            assert!(mean < 2.5 && at_cap == 0, "{name} : {mean:.2} itérations de Newton par projection, {at_cap} sur {steps} au plafond");
            assert!(worst < 1e-6, "{name} : ‖b‖ final jusqu'à {worst:.1e} du premier");
        }
    }

    /// Newton des corps libres (AUDIT.md N1) : terme symétrique F W Fᵀ (Newton approché d'avant), plafonné à NEWTON_MAX ou mené à
    /// 40 itérations (ce vers quoi il converge), et jacobienne exacte F W Jᵀ (GMRES). Clapet flottant, flotteurs, disque lâché
    /// dans l'eau. Diagnostic : `cargo test --release free_body_newton -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn free_body_newton_diag() {
        use crate::simulation::multi::mp_pressure::{BODY_NEWTON_SYMMETRIC, NEWTON_CAP, NEWTON_MAX, NEWTON_TRACE};
        let (flap, floats) = (FLOATING_FLAP, TWO_FLOATS);
        let quantile = |v: &mut Vec<f64>, q: f64| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v.get(((v.len() as f64 - 1.0) * q).round() as usize).copied().unwrap_or(f64::NAN)
        };
        let variants = [
            ("F W Fᵀ, plafond 4", true, NEWTON_MAX),
            ("F W Fᵀ, 40 itérations", true, 40),
            ("F W Jᵀ, plafond 4", false, NEWTON_MAX),
            ("F W Jᵀ, 40 itérations", false, 40),
        ];
        for (name, text, t_end) in [("clapet", flap, 1.0), ("flotteurs", floats, 1.0)] {
            for (label, sym, cap) in variants {
                BODY_NEWTON_SYMMETRIC.with(|c| c.set(sym));
                NEWTON_CAP.with(|c| c.set(cap));
                let mut s = scene(text);
                let clock = std::time::Instant::now();
                let (mut steps, mut at_cap, mut its, mut inner) = (0usize, 0usize, 0usize, 0usize);
                let (mut red, mut last) = (vec![], vec![]);
                while s.time < t_end && !s.diverged {
                    s.step();
                    let tr = NEWTON_TRACE.with(|t| t.borrow().clone());
                    if tr.is_empty() {
                        continue;
                    }
                    steps += 1;
                    its += tr.len();
                    inner += s.last_pressure_iters;
                    at_cap += (tr.len() >= cap) as usize;
                    red.push(tr.last().unwrap()[0] / tr[0][0].max(1e-300));
                    last.push(tr.last().unwrap()[1]);
                }
                let poses: Vec<String> = s.bodies.iter().map(|b| format!("({:.6}, {:.6}, {:.4}°)", b.pos[0], b.pos[1], b.angle.to_degrees())).collect();
                eprintln!(
                    "{name}, {label} : {steps} projections, {:.2} itérations de Newton et {:.1} itérations internes par projection, {at_cap} au plafond ; ‖b‖ dernière / première : médiane {:.1e}, max {:.1e} ; dernier max|δp| : médiane {:.1e}, max {:.1e} Pa ; à {t_end} s : {} ; {:.2} s",
                    its as f64 / steps.max(1) as f64,
                    inner as f64 / steps.max(1) as f64,
                    quantile(&mut red, 0.5),
                    quantile(&mut red, 1.0),
                    quantile(&mut last, 0.5),
                    quantile(&mut last, 1.0),
                    poses.join(" "),
                    clock.elapsed().as_secs_f64()
                );
            }
        }
        // masse ajoutée apparente d'un disque lâché dans l'eau (comme `a_disc_dropped_in_water_keeps_its_added_mass_from_step_to_step`)
        for (label, sym, cap) in variants {
            BODY_NEWTON_SYMMETRIC.with(|c| c.set(sym));
            NEWTON_CAP.with(|c| c.set(cap));
            let cells = 10usize;
            let dx = 0.02 / cells as f64;
            let n = 15 * cells;
            let mut s = scene(&format!(
                "départ scénario \"cuve vide\" grille {n} x {n} maille {dx} m\n\
                 remplir partout avec \"eau\" à 20 °C\n\
                 bord haut mur\n"
            ));
            s.surface_tension = false;
            s.dt_max = s.dt_max.min(2.5e-4);
            for _ in 0..10 {
                s.step();
            }
            let rho_w = s.rho_mix[5];
            let mut b = RigidBody::new(Shape::Disc { r: 0.01 }, 0, [0.5 * n as f64 * dx + 0.3 * dx, 0.5 * n as f64 * dx + 0.2 * dx], 293.15);
            b.rho = Some(2000.0);
            s.add_body(b).unwrap();
            let area = PI * 1e-4;
            let (mut v0, mut ca, mut its, mut inner) = (0.0, vec![], 0usize, 0usize);
            for _ in 0..40 {
                let dt = s.step();
                its += NEWTON_TRACE.with(|t| t.borrow().len());
                inner += s.last_pressure_iters;
                let v = s.bodies[0].vel[1];
                let a = (v - v0) / dt;
                v0 = v;
                ca.push((s.body_force[0][1] - rho_w * 9.81 * area) / (-a) / (rho_w * area));
            }
            let shown: Vec<String> = [1, 2, 4, 8, 16, 40].iter().map(|&k| format!("{k} : {:.4}", ca[k - 1])).collect();
            eprintln!(
                "disque lâché, {label} : C_a au pas {} ; {:.2} itérations de Newton et {:.1} internes par pas",
                shown.join(" ; "),
                its as f64 / 40.0,
                inner as f64 / 40.0
            );
        }
        BODY_NEWTON_SYMMETRIC.with(|c| c.set(false));
        NEWTON_CAP.with(|c| c.set(0));
    }

    /// Accélération au départ d'un disque lâché dans l'eau au repos : g (ρ_c − ρ_e) / (ρ_c + C_a ρ_e), masse ajoutée d'un cylindre
    /// C_a = 1, relevée pas à pas d'après la force du fluide et l'accélération du pas : 0.91 au premier pas, puis 0.95 à 1.02. Elle ne
    /// croît plus qu'avec le temps (traînée, force d'histoire : 1.11 à 40 ms à pas de 1 ms), plus avec le nombre de pas (1.15 au 40e
    /// pas, quel que soit le pas, avant que le fluide des faces coupées ne garde son glissement, `cut_face_slip` ; SOLID.md § 8).
    /// Diagnostic : `cargo test --release added_mass -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn added_mass_of_a_disc_diag() {
        for (cells, rho_b, dtm) in [(10usize, 2000.0, 2.5e-4), (10, 2000.0, 1e-3), (10, 2000.0, 1.0), (10, 500.0, 2.5e-4), (20, 2000.0, 2.5e-4)] {
            let dx = 0.02 / cells as f64;
            let n = 15 * cells;
            let mut s = scene(&format!(
                "départ scénario \"cuve vide\" grille {n} x {n} maille {dx} m\n\
                 remplir partout avec \"eau\" à 20 °C\n\
                 bord haut mur\n"
            ));
            // (aucune interface : pas de borne capillaire)
            s.surface_tension = false;
            s.dt_max = s.dt_max.min(dtm);
            // (le fluide d'abord seul : la colonne d'eau compressible se met en équilibre au premier pas, ce qui poussait le disque
            // d'un à-coup sur deux pas aux petits pas — C_a 0.51 puis 1.46 à 0.25 ms)
            for _ in 0..10 {
                s.step();
            }
            let rho_w = s.rho_mix[5];
            let mut b = RigidBody::new(Shape::Disc { r: 0.01 }, 0, [0.5 * n as f64 * dx + 0.3 * dx, 0.5 * n as f64 * dx + 0.2 * dx], 293.15);
            b.rho = Some(rho_b);
            s.add_body(b).unwrap();
            let area = PI * 1e-4;
            let mut line = String::new();
            let mut v0 = 0.0;
            for k in 1..=40 {
                let dt = s.step();
                let v = s.bodies[0].vel[1];
                let a = (v - v0) / dt;
                v0 = v;
                // masse ajoutée apparente d'après la force du fluide : F = ρ_e g A − m_a a, en unités de ρ_e A
                let ca = (s.body_force[0][1] - rho_w * 9.81 * area) / (-a) / (rho_w * area);
                if [1, 2, 4, 8, 16, 40].contains(&k) {
                    line += &format!(" {k} : {ca:.3} ;");
                }
            }
            eprintln!(
                "disque lâché ({cells} mailles par diamètre, ρ {rho_b}, pas max {dtm}) : C_a au pas{line} puis {:.3} m/s, dt {:.2e}",
                s.bodies[0].vel[1].abs(),
                s.last_dt
            );
        }
    }

    #[test]
    fn a_disc_dropped_in_water_keeps_its_added_mass_from_step_to_step() {
        // disque de 2 cm (10 mailles par diamètre, ρ 2000) lâché dans l'eau au repos, pas de 0.25 ms, le fluide d'abord seul en
        // équilibre : masse ajoutée apparente d'après la force du fluide et l'accélération de chaque pas (C_a = 1 pour un cylindre ;
        // à 1 cm/s au 40e pas, la traînée ne compte pas encore). Le fluide des faces coupées surtout ouvertes garde son glissement
        // (`cut_face_slip`) : sans cela il suivait peu à peu le corps, qui paraissait grossir d'une demi-maille (C_a 0.91 au premier
        // pas, 1.08 au 8e, 1.15 au 40e, au même rythme quel que soit le pas)
        let cells = 10usize;
        let dx = 0.02 / cells as f64;
        let n = 15 * cells;
        let mut s = scene(&format!(
            "départ scénario \"cuve vide\" grille {n} x {n} maille {dx} m\n\
             remplir partout avec \"eau\" à 20 °C\n\
             bord haut mur\n"
        ));
        s.surface_tension = false;
        s.dt_max = s.dt_max.min(2.5e-4);
        for _ in 0..10 {
            s.step();
        }
        let rho_w = s.rho_mix[5];
        let mut b = RigidBody::new(Shape::Disc { r: 0.01 }, 0, [0.5 * n as f64 * dx + 0.3 * dx, 0.5 * n as f64 * dx + 0.2 * dx], 293.15);
        b.rho = Some(2000.0);
        s.add_body(b).unwrap();
        let area = PI * 1e-4;
        let mut v0 = 0.0;
        let mut ca = vec![];
        for _ in 0..40 {
            let dt = s.step();
            let v = s.bodies[0].vel[1];
            let a = (v - v0) / dt;
            v0 = v;
            ca.push((s.body_force[0][1] - rho_w * 9.81 * area) / (-a) / (rho_w * area));
        }
        let shown: Vec<String> = [1, 2, 4, 8, 16, 24, 32, 40].iter().map(|&k| format!("{k} : {:.3}", ca[k - 1])).collect();
        let (lo, hi) = ca[7..].iter().fold((f64::MAX, f64::MIN), |(l, h), &c| (l.min(c), h.max(c)));
        eprintln!(
            "disque lâché dans l'eau : C_a au pas {} ; du 8e au 40e entre {lo:.3} et {hi:.3} ; {:.4} m/s au 40e pas",
            shown.join(" ; "),
            s.bodies[0].vel[1].abs()
        );
        // (avant : 1.08 au 8e pas, 1.15 au 40e)
        assert!(ca.iter().all(|c| c.is_finite()) && lo > 0.93 && hi < 1.05, "masse ajoutée hors de 0.93…1.05 : {ca:?}");
        assert!(hi - lo < 0.07, "la masse ajoutée dérive d'un pas à l'autre : {ca:?}");
    }

    /// Disque à mouvement IMPOSÉ qui part du repos, V = v₀ sin(2πt/P) en x : la force du fluide au départ est celle de la masse
    /// ajoutée, −ρ π r² dV/dt (C_a = 1), la traînée étant encore nulle. Diagnostic : `cargo test --release imposed_acceleration --
    /// --ignored --nocapture`
    #[test]
    #[ignore]
    fn imposed_acceleration_force_diag() {
        for (cells, period, dtm) in [(10usize, 0.5, 0.01), (10, 0.05, 1e-3), (20, 0.05, 1e-3), (10, 0.05, 2.5e-4)] {
            let dx = 0.02 / cells as f64;
            let n = 15 * cells;
            let mut s = scene(&format!(
                "départ scénario \"cuve vide\" grille {n} x {n} maille {dx} m\n\
                 gravité (0, 0)\n\
                 remplir partout avec \"eau\" à 20 °C\n\
                 corps disque ({}, {}) rayon 1 cm \"acier\" oscillation (0.05, 0) m/s période {period} s\n",
                0.5 * n as f64 * dx + 0.3 * dx,
                0.5 * n as f64 * dx + 0.2 * dx
            ));
            s.surface_tension = false;
            s.dt_max = dtm;
            let rho_w = s.rho_mix[5];
            let ma = rho_w * PI * 1e-4;
            let mut line = String::new();
            for _ in 0..8 {
                s.step();
                let t = s.time;
                let a = 0.05 * 2.0 * PI / period * (2.0 * PI * t / period).cos();
                line += &format!(" {:.2}", -s.body_force[0][0] / (ma * a));
            }
            eprintln!("disque accéléré ({cells} mailles par diamètre, période {period} s, pas max {dtm} s) : C_a = −F/(ρ π r² a) aux 8 premiers pas :{line} ; dt {:.2e}", s.last_dt);
        }
    }

    #[test]
    fn a_free_body_sinking_in_a_closed_tank_of_liquid_keeps_the_pressure_level() {
        // cuve fermée pleine d'eau, sans gaz : son niveau de pression ne tient qu'à la compressibilité de l'eau. Le volume que le corps
        // balaie est compensé face par face par le fluide qu'il porte (`carry_fluid`) et anticipé par la projection, ce n'est pas une
        // erreur de fermeture ; la pression des mailles qu'il couvre n'est pas résolue ; sa surface ne parcourt pas plus de 0.15 maille
        // par pas. Avant ces corrections : niveau qui oscillait de ±5 kPa d'un pas à l'autre, pas refaits, puis cavité au plancher de
        // pression et divergence (disque dans l'huile).
        let mut s = scene(
            "départ scénario \"cuve vide\" grille 60 x 100 maille 2 mm
             remplir partout avec \"eau\" à 20 °C
             bord haut mur
             corps disque (0.06, 0.15) rayon 1 cm \"acier\" libre masse volumique 1100 kg/m3
",
        );
        s.surface_tension = false;
        let eau = s.reg.phases.iter().position(|p| p.name == "eau").unwrap();
        let m0 = s.total_mass(eau);
        let top = s.idx(30, 99);
        let p0 = s.p[top];
        let (mut swing1, mut swing2, mut pmin) = (0.0f64, 0.0f64, f64::MAX);
        while s.time < 0.6 && !s.diverged {
            s.step();
            let d = (s.p[top] - p0).abs();
            if s.time < 0.3 { swing1 = swing1.max(d) } else { swing2 = swing2.max(d) }
            pmin = pmin.min((0..s.nx * s.ny).filter(|&c| !s.body_trace(c)).map(|c| s.p[c]).fold(f64::MAX, f64::min));
        }
        assert!(!s.diverged && s.state_is_sane(), "état invalide à t = {}", s.time);
        let b = &s.bodies[0];
        let dm = (s.total_mass(eau) / m0 - 1.0).abs();
        eprintln!(
            "corps qui coule dans une cuve fermée d'eau : y {:.4} m, vy {:.4} m/s ; niveau de pression à ±{swing1:.0} Pa puis ±{swing2:.0} Pa, p min {pmin:.0} Pa ; masse d'eau à {dm:.1e} ; {} pas, {} refaits",
            b.pos[1],
            b.vel[1],
            s.step_count,
            s.rollbacks
        );
        assert_eq!(s.rollbacks, 0, "pas refaits");
        assert!(pmin > 0.5 * 101325.0, "dépression dans la cuve : p min {pmin} Pa");
        assert!(swing2 < 2.0 * swing1.max(1000.0), "le niveau de pression s'emballe : ±{swing1} Pa puis ±{swing2} Pa");
        assert!(b.vel[1] < -0.02 && b.pos[1] < 0.14, "le corps ne coule pas : y {} vy {}", b.pos[1], b.vel[1]);
        assert!(dm < 1e-9, "masse d'eau {dm}");
    }

    #[test]
    fn a_steel_disc_comes_to_rest_on_the_bottom_of_a_tank() {
        let mut s = scene(
            "départ scénario \"cuve vide\" grille 40 x 40 maille 2 mm\n\
             remplir rect (0, 0) (0.08, 0.06) avec \"eau\" à 20 °C\n\
             corps disque (0.04, 0.025) rayon 1 cm \"acier\" libre\n",
        );
        let eau = s.reg.phases.iter().position(|p| p.name == "eau").unwrap();
        let m0 = s.total_mass(eau);
        let (mut vmax_late, mut ymin) = (0.0f64, f64::MAX);
        while s.time < 1.0 && !s.diverged {
            s.step();
            let b = &s.bodies[0];
            ymin = ymin.min(b.pos[1]);
            if s.time > 0.7 {
                // (vitesse verticale : posé sur un fond plat, sans résistance au roulement, le disque peut rouler lentement)
                vmax_late = vmax_late.max(b.vel[1].abs());
            }
        }
        assert!(!s.diverged && s.state_is_sane(), "état invalide à t = {}", s.time);
        let b = &s.bodies[0];
        let dm = (s.total_mass(eau) / m0 - 1.0).abs();
        let vap = s.reg.phases.iter().position(|p| p.name == "vapeur").map_or(0.0, |k| s.total_mass(k));
        eprintln!("    (vapeur formée : {vap:.3e} kg/m, eau au départ {m0:.3e} kg/m)");
        eprintln!(
            "disque posé au fond : y {:.5} m (rayon 0.01), au plus bas {ymin:.5}, x {:.5}, vitesse verticale ≤ {vmax_late:.2e} m/s après 0.7 s, ω {:.2e} ; masse d'eau à {dm:.1e} ; {} pas, {} refaits",
            b.pos[1],
            b.pos[0],
            b.omega,
            s.step_count,
            s.rollbacks
        );
        // posé dans la peau de contact : à CONTACT_SKIN maille du fond, moins sa pénétration (au plus CONTACT_PENETRATION maille)
        let y_rest = 0.01 + (CONTACT_SKIN - CONTACT_PENETRATION) * s.dx;
        assert!((b.pos[1] - y_rest).abs() < 0.1 * s.dx, "le disque ne repose pas sur le fond : y = {} (attendu {y_rest})", b.pos[1]);
        assert!(0.01 + CONTACT_SKIN * s.dx - ymin < 0.25 * s.dx, "le disque s'enfonce de {} m dans la peau", 0.01 + CONTACT_SKIN * s.dx - ymin);
        assert!(vmax_late < 1e-3, "le disque tremble encore : {vmax_late} m/s");
        assert!(dm < 1e-6, "masse d'eau {dm}");
    }

    #[test]
    fn a_steel_disc_bounces_in_air_with_its_restitution() {
        let (h0, e) = (0.2, 0.8);
        let mut s = scene(&format!(
            "départ scénario \"cuve vide\" grille 40 x 60 maille 5 mm\n\
             corps disque (0.1, {h0}) rayon 1 cm \"acier\" libre rebond {e}\n"
        ));
        let mut bounced = false;
        let mut apex = 0.0f64;
        let mut prev = 0.0f64;
        while s.time < 0.75 && !s.diverged {
            s.step();
            let (y, vy) = (s.bodies[0].pos[1], s.bodies[0].vel[1]);
            if prev < 0.0 && vy > 0.0 {
                bounced = true;
            }
            if bounced {
                apex = apex.max(y);
            }
            prev = vy;
        }
        assert!(!s.diverged && s.state_is_sane());
        // chute de h = h0 − r − peau, rebond à e² h au-dessus du contact (la traînée de l'air, faible, en retire un peu)
        let floor = 0.01 + CONTACT_SKIN * s.dx;
        let h = h0 - floor;
        let rise = apex - floor;
        eprintln!("rebond dans l'air : remonté à {:.4} m au-dessus du sol (attendu e² h = {:.4}), restitution effective {:.3} ; {} pas", rise, e * e * h, (rise / h).sqrt(), s.step_count);
        assert!(bounced, "pas de rebond");
        assert!(((rise / h).sqrt() / e - 1.0).abs() < 0.1, "restitution {} au lieu de {e}", (rise / h).sqrt());
    }

    #[test]
    fn a_small_block_dropped_on_a_big_one_stays_on_top() {
        // deux blocs d'acier dans l'air : le grand (8 × 2 cm) posé au sol (à l'équilibre dans la peau de contact), le petit
        // (3 × 2 cm) lâché 8.5 mm au-dessus de lui
        let mut s = scene(
            "départ scénario \"cuve vide\" grille 40 x 30 maille 5 mm
             corps rect (0.06, 0.0015) (0.14, 0.0215) \"acier\" libre
             corps rect (0.085, 0.03) (0.115, 0.05) \"acier\" libre
",
        );
        let mut vmax_late = 0.0f64;
        while s.time < 1.0 && !s.diverged {
            s.step();
            if s.time > 0.7 {
                vmax_late = s.bodies.iter().map(|b| b.vel[0].hypot(b.vel[1])).fold(vmax_late, f64::max);
            }
        }
        assert!(!s.diverged && s.state_is_sane());
        let (a, b) = (&s.bodies[0], &s.bodies[1]);
        eprintln!(
            "deux blocs empilés : en bas y {:.5} (0.01), en haut y {:.5} (0.03), x {:.5} et {:.5}, angles {:.2}° et {:.2}° ; vitesse ≤ {vmax_late:.2e} m/s après 0.7 s ; {} pas, {} refaits",
            a.pos[1],
            b.pos[1],
            a.pos[0],
            b.pos[0],
            a.angle.to_degrees(),
            b.angle.to_degrees(),
            s.step_count,
            s.rollbacks
        );
        // chaque bloc repose dans la peau de contact de ce qui le porte
        let gap = (CONTACT_SKIN - CONTACT_PENETRATION) * s.dx;
        assert!((a.pos[1] - 0.01 - gap).abs() < 0.2 * s.dx && (b.pos[1] - 0.03 - 2.0 * gap).abs() < 0.3 * s.dx, "empilement : {} et {}", a.pos[1], b.pos[1]);
        assert!((b.pos[0] - 0.1).abs() < 0.2 * s.dx, "le petit bloc glisse : x = {}", b.pos[0]);
        assert!(a.angle.abs() < 0.02 && b.angle.abs() < 0.02, "les blocs basculent");
        assert!(vmax_late < 5e-3, "les blocs bougent encore : {vmax_late} m/s");
    }

    #[test]
    fn a_block_of_another_contact_group_falls_through_the_one_below() {
        // les deux blocs de l'essai précédent, le petit dans le groupe de contact 2, dans une cuve FERMÉE : il traverse le grand et se
        // pose au sol, dans lui. Les mailles où ils se recouvrent comptent leur union une fois : la place qu'ils occupent diminue de
        // celle du petit bloc (6 cm², 2.2 % de l'air), l'air, dont la masse est gardée, se détend. Deux départs : le petit bloc
        // décalé de 0.1 mm des lignes de la grille, puis ses côtés pile sur deux lignes — sa face du bas rejoint alors celle du grand
        // bloc d'un coup sur toute sa largeur, et l'air pincé entre elles, enfermé dans des mailles presque fermées, lui donnait un
        // coup de pression asymétrique (couple de 0.4 à 3.6 N·m/m en un pas) : il basculait, retombait sur un coin
        // (`carry_fluid`, mailles presque fermées)
        for x0 in [0.0851f64, 0.085] {
            let mut s = scene(&format!(
                "départ scénario \"cuve vide\" grille 40 x 30 maille 5 mm
                 bord haut mur
                 corps rect (0.06, 0.0015) (0.14, 0.0215) \"acier\" libre
                 corps rect ({x0}, 0.03) ({}, 0.05) \"acier\" libre groupe 2
",
                x0 + 0.03
            ));
            assert!(s.bodies[1].contact_groups == 0b10 && !s.bodies[0].touches(&s.bodies[1]));
            let air = |s: &crate::simulation::multi::multiphase::MultiphaseSim| s.mass.iter().map(|m| m.iter().sum::<f64>()).sum::<f64>();
            let probe = s.idx(20, 25);
            let (m0, p0) = (air(&s), s.p[probe]);
            let (mut vmax_late, mut worst_union, mut tilt, mut landed) = (0.0f64, 0.0f64, 0.0f64, false);
            while s.time < 1.0 && !s.diverged {
                s.step();
                // (bascule pendant la traversée, avant qu'il touche le sol : un rebond sur un coin le fait ensuite tourner)
                landed |= s.bodies[1].pos[1] < 0.0125;
                if !landed {
                    tilt = tilt.max(s.bodies[1].angle.to_degrees().abs());
                }
                if s.time > 0.7 {
                    vmax_late = s.bodies.iter().map(|b| b.vel[0].hypot(b.vel[1])).fold(vmax_late, f64::max);
                }
                let (pa, pb) = (s.bodies[0].world_vertices(), s.bodies[1].world_vertices());
                let union = polygon_area(&pa).abs() + polygon_area(&pb).abs() - polygon_area(&clip_convex(&pa, &pb)).abs();
                let covered = s.body_frac.iter().sum::<f64>() * s.dx * s.dx;
                worst_union = worst_union.max((covered - union).abs());
            }
            assert!(!s.diverged && s.state_is_sane());
            let (a, b) = (&s.bodies[0], &s.bodies[1]);
            let dm = (air(&s) - m0).abs() / m0;
            let ratio = s.p[probe] / p0;
            // détente de l'air : entre l'isotherme V0/V1 et l'adiabatique (V0/V1)^1.4
            let (v0, v1): (f64, f64) = (0.03 - 2.2e-3, 0.03 - 1.6e-3);
            eprintln!(
                "bloc d'un autre groupe (bord gauche à {x0} m) : en bas y {:.5} et {:.5} (0.01), x {:.5}, angles {:.2}° et {:.2}°, rotation \
                 jusqu'à {tilt:.2}° en traversant ; aire couverte à {worst_union:.1e} m² de l'union, masse d'air à {dm:.1e}, pression × {ratio:.5} \
                 (isotherme {:.5}, adiabatique {:.5}) ; vitesse ≤ {vmax_late:.2e} m/s après 0.7 s ; {} pas, {} refaits",
                a.pos[1],
                b.pos[1],
                b.pos[0],
                a.angle.to_degrees(),
                b.angle.to_degrees(),
                v0 / v1,
                (v0 / v1).powf(1.4),
                s.step_count,
                s.rollbacks
            );
            // les deux blocs reposent au sol, dans la peau de contact
            let gap = (CONTACT_SKIN - CONTACT_PENETRATION) * s.dx;
            assert!((a.pos[1] - 0.01 - gap).abs() < 0.2 * s.dx && (b.pos[1] - 0.01 - gap).abs() < 0.2 * s.dx, "au sol : {} et {}", a.pos[1], b.pos[1]);
            // (il tombe de 2.8 cm et rebondit sur le fond : un bloc seul s'y décale de 1.4 mm ; ici, l'air qu'aspire la place libérée
            // le pousse un peu plus)
            assert!((b.pos[0] - x0 - 0.015).abs() < 2.0 * s.dx && a.angle.abs() < 0.02 && b.angle.abs() < 0.02, "le petit bloc glisse ou bascule");
            // (en traversant le grand bloc, il reste à plat)
            assert!(tilt < 1.0, "le petit bloc bascule en traversant le grand : {tilt}°");
            assert!((a.pos[0] - 0.1).abs() < 0.2 * s.dx, "le grand bloc glisse : x = {}", a.pos[0]);
            assert!(vmax_late < 5e-3, "les blocs bougent encore : {vmax_late} m/s");
            assert!(worst_union < 1e-12, "aire couverte : {worst_union} m² de plus ou de moins que l'union");
            assert!(dm < 1e-12, "masse d'air : écart relatif {dm}");
            assert!(ratio > (v0 / v1).powf(1.4) - 1e-3 && ratio < v0 / v1 + 1e-3, "pression × {ratio}");
        }
    }

    #[test]
    fn pendulums_of_different_contact_groups_swing_through_each_other() {
        // deux pendules d'acier (bras de 12 × 1 cm) sur des pivots écartés de 10 cm, lâchés de part et d'autre à 40° : ils se
        // rejoignent au milieu. De groupes de contact différents, ils se croisent et montent de l'autre côté presque aussi haut ;
        // du même groupe, ils se heurtent quand leurs bouts se touchent (à 24.6° de la verticale) et repartent en arrière
        let arm = |q: [f64; 2], deg: f64, extra: &str| {
            let (l, w, t) = (0.12, 0.01, deg.to_radians());
            let c = [q[0] + 0.5 * l * t.sin(), q[1] - 0.5 * l * t.cos()];
            format!(
                "corps rect ({}, {}) ({}, {}) \"acier\" angle {deg} libre pivot ({}, {}){extra}\n",
                c[0] - 0.5 * w,
                c[1] - 0.5 * l,
                c[0] + 0.5 * w,
                c[1] + 0.5 * l,
                q[0],
                q[1]
            )
        };
        let run = |extra: &str| -> (f64, f64, f64) {
            let text = format!(
                "départ scénario \"cuve vide\" grille 80 x 60 maille 5 mm\n{}{}",
                arm([0.15, 0.25], -40.0, ""),
                arm([0.25, 0.25], 40.0, extra)
            );
            let mut s = scene(&text);
            // plus grands angles atteints de l'autre côté (°, depuis la verticale) pendant la première demi-période
            let (mut a_max, mut b_min) = (f64::MIN, f64::MAX);
            while s.time < 0.35 && !s.diverged {
                s.step();
                a_max = a_max.max(s.bodies[0].angle.to_degrees());
                b_min = b_min.min(s.bodies[1].angle.to_degrees());
            }
            assert!(!s.diverged && s.state_is_sane());
            (a_max, b_min, s.bodies[0].angle.to_degrees())
        };
        let (a_cross, b_cross, _) = run(" groupe 2");
        let (a_hit, b_hit, a_end) = run("");
        eprintln!(
            "pendules qui se croisent : groupes différents, ils montent à {a_cross:.2}° et {b_cross:.2}° ; même groupe, à {a_hit:.2}° et \
             {b_hit:.2}° (le premier à {a_end:.2}° à 0.35 s)"
        );
        assert!(a_cross > 37.0 && b_cross < -37.0, "ils se croisent : {a_cross}° et {b_cross}°");
        assert!(a_hit < 24.6 && b_hit > -24.6 && a_end < 0.0, "ils se heurtent : {a_hit}° et {b_hit}°, puis {a_end}°");
    }

    #[test]
    fn two_discs_collide_head_on_with_their_restitution() {
        // sans pesanteur, dans l'air : un disque d'acier lancé à 0.5 m/s sur un autre au repos, e = 0.8. Masses égales : après le
        // choc v1 = v (1 − e)/2, v2 = v (1 + e)/2, quantité de mouvement conservée
        let (v, e) = (0.5, 0.8);
        let mut s = scene(&format!(
            "départ scénario \"cuve vide\" grille 60 x 30 maille 5 mm gravité 0
             corps disque (0.06, 0.075) rayon 1 cm \"acier\" libre vitesse ({v}, 0) rebond {e}
             corps disque (0.12, 0.075) rayon 1 cm \"acier\" libre rebond {e}
"
        ));
        let m = s.body_mass(0);
        while s.time < 0.2 && !s.diverged {
            s.step();
        }
        assert!(!s.diverged && s.state_is_sane());
        let (a, b) = (&s.bodies[0], &s.bodies[1]);
        let (p0, p1) = (m * v, m * (a.vel[0] + b.vel[0]));
        let e_eff = (b.vel[0] - a.vel[0]) / v;
        eprintln!(
            "deux disques : après le choc v1 = {:.4} m/s, v2 = {:.4} m/s (attendus {:.4} et {:.4}) ; quantité de mouvement ×{:.4} ; restitution {e_eff:.3} ; vy {:.1e} {:.1e} ; {} pas, {} refaits",
            a.vel[0],
            b.vel[0],
            v * (1.0 - e) / 2.0,
            v * (1.0 + e) / 2.0,
            p1 / p0,
            a.vel[1],
            b.vel[1],
            s.step_count,
            s.rollbacks
        );
        assert!(b.vel[0] > a.vel[0], "pas de choc");
        // la traînée de l'air freine un peu les deux disques
        assert!((p1 / p0 - 1.0).abs() < 0.03, "quantité de mouvement ×{}", p1 / p0);
        // (amortisseur de la paire sur la vitesse relative, vers leur centre de masse : 0.799 ; 0.777 avant)
        assert!((e_eff / e - 1.0).abs() < 0.02, "restitution {e_eff} au lieu de {e}");
        assert!(a.vel[1].abs() < 0.01 && b.vel[1].abs() < 0.01, "choc frontal dévié");
    }

    #[test]
    fn a_block_dropped_on_a_solid_shelf_rests_on_it() {
        let mut s = scene(
            "départ scénario \"cuve vide\" grille 40 x 40 maille 5 mm\n\
             solide rect (0, 0) (0.2, 0.05) \"acier\"\n\
             corps rect (0.06, 0.08) (0.14, 0.1) \"verre\" libre angle 5\n",
        );
        while s.time < 1.0 && !s.diverged {
            s.step();
        }
        assert!(!s.diverged && s.state_is_sane());
        let b = &s.bodies[0];
        eprintln!(
            "bloc posé sur une étagère solide : centre y {:.5} (0.06 à plat), angle {:.2}°, vitesse ({:.1e}, {:.1e}) ; {} pas, {} refaits",
            b.pos[1],
            b.angle.to_degrees(),
            b.vel[0],
            b.vel[1],
            s.step_count,
            s.rollbacks
        );
        let y_rest = 0.06 + (CONTACT_SKIN - CONTACT_PENETRATION) * s.dx;
        assert!((b.pos[1] - y_rest).abs() < 0.2 * s.dx, "le bloc ne repose pas sur l'étagère : y = {} (attendu {y_rest})", b.pos[1]);
        assert!(b.angle.to_degrees().abs() < 1.0, "le bloc ne se met pas à plat : {}°", b.angle.to_degrees());
        assert!(b.vel[1].abs() < 5e-3, "le bloc bouge encore : {:?}", b.vel);
    }

    #[test]
    fn a_shelf_one_cell_thick_holds_a_dropped_disc_and_pushes_out_a_block_set_into_it() {
        // étagère d'une seule maille : un sommet du disque qui entre dans la maille solide en ressort par la face la plus proche
        // (celle du dessus) ; par la plus lointaine, le disque était tiré à travers l'étagère
        let mut s = scene(
            "départ scénario \"cuve vide\" grille 30 x 40 maille 1 cm\n\
             solide rect (0, 0.19) (0.3, 0.2) \"acier\"\n\
             corps disque (0.15, 0.26) rayon 3 cm \"acier\" libre\n",
        );
        let mut low = f64::MAX;
        while s.time < 0.8 && !s.diverged {
            s.step();
            low = low.min(s.bodies[0].pos[1]);
        }
        assert!(!s.diverged && s.state_is_sane());
        let b = &s.bodies[0];
        let y_rest = 0.2 + 0.03 + (CONTACT_SKIN - CONTACT_PENETRATION) * s.dx;
        eprintln!("disque sur une étagère d'une maille : y {:.5} (repos {y_rest:.5}), plus bas {low:.5}, vitesse {:.1e} ; {} pas", b.pos[1], b.vel[1], s.step_count);
        assert!((b.pos[1] - y_rest).abs() < 0.2 * s.dx && b.vel[1].abs() < 5e-3, "le disque ne repose pas sur l'étagère : y = {}", b.pos[1]);
        assert!(low > 0.23, "le disque entre dans l'étagère : {low}");
        // bloc posé 1 mm DANS l'étagère : ses sommets du dessous, dans la maille solide, sortent par le dessus (1 mm), pas par le
        // dessous (9 mm) ; il remonte et se pose sur l'étagère
        let mut s = scene(
            "départ scénario \"cuve vide\" grille 30 x 40 maille 1 cm\n\
             solide rect (0, 0.19) (0.3, 0.2) \"acier\"\n\
             corps rect (0.1, 0.199) (0.2, 0.219) \"acier\" libre\n",
        );
        let mut low = f64::MAX;
        while s.time < 0.5 && !s.diverged {
            s.step();
            low = low.min(s.bodies[0].pos[1]);
        }
        assert!(!s.diverged && s.state_is_sane());
        let b = &s.bodies[0];
        let y_rest = 0.2 + 0.01 + (CONTACT_SKIN - CONTACT_PENETRATION) * s.dx;
        eprintln!("bloc posé dans l'étagère : y {:.5} (repos {y_rest:.5}), plus bas {low:.5}, angle {:.2}° ; {} pas", b.pos[1], b.angle.to_degrees(), s.step_count);
        assert!((b.pos[1] - y_rest).abs() < 0.2 * s.dx && b.vel[1].abs() < 5e-3, "le bloc ne ressort pas par le dessus : y = {}", b.pos[1]);
        assert!(low > 0.205, "le bloc s'enfonce dans l'étagère : {low}");
    }

    #[test]
    fn light_wheels_that_carry_a_heavy_body_stay_in_their_contact_skin() {
        // caisse de 9 kg/m sur deux roues de 1.4 kg/m, au sol puis sur une étagère d'une maille, puis suspendue : chaque roue porte
        // 4.2 fois son poids. Articulée sous la caisse, elle l'entraîne : la masse effective de son contact est celle du groupe
        // sous les liaisons ; poussée par un ressort (pivot glissant vertical), elle porte la force du ressort, que le réglage de
        // son contact prend en compte. Réglé sur la roue seule, son ressort de contact s'enfonçait de 4.2 δ_max, hors de la peau
        use crate::simulation::multi::mp_links::{anchor_of, Joint, JointKind, Spring, SpringKind};
        for (floor, suspended) in [(0.0f64, false), (0.2, false), (0.0, true)] {
            let shelf = if floor > 0.0 { format!("solide rect (0, {}) (0.5, {floor}) \"acier\"\n", floor - 0.01) } else { String::new() };
            let mut s = scene(&format!(
                "départ scénario \"cuve vide\" grille 50 x 40 maille 1 cm\n{shelf}\
                 corps rect (0.1, {b0}) (0.4, {b1}) \"acier\" libre masse volumique 1000\n\
                 corps disque (0.15, {w}) rayon 3 cm \"acier\" libre masse volumique 500\n\
                 corps disque (0.35, {w}) rayon 3 cm \"acier\" libre masse volumique 500\n",
                b0 = floor + 0.08,
                b1 = floor + 0.11,
                w = floor + 0.034
            ));
            for k in [1, 2] {
                let q = s.bodies[k].pos;
                let kind = if suspended { JointKind::Rail { axis: [0.0, 1.0] } } else { JointKind::Pivot };
                let anchor_a = anchor_of(&s.bodies, Some(0), q);
                s.joints.push(Joint::new(String::new(), kind, Some(0), k, anchor_a, [0.0; 2]));
                if suspended {
                    // ressort entre le dessous de la caisse et le moyeu : il porte la moitié de la caisse (44.1 N/m) à la pose
                    let top = [q[0], floor + 0.08];
                    let l = top[1] - q[1];
                    let kind = SpringKind::Linear { k: 1110.0, l0: l + 0.5 * s.body_mass(0) * 9.81 / 1110.0, c: 42.0, rope: false };
                    let anchor_a = anchor_of(&s.bodies, Some(0), top);
                    s.springs.push(Spring { name: String::new(), kind, a: Some(0), b: k, anchor_a, anchor_b: [0.0; 2], tension: 0.0, extent: 0.0 });
                }
            }
            while s.time < 1.0 && !s.diverged {
                s.step();
            }
            assert!(!s.diverged && s.state_is_sane());
            let y_rest = floor + 0.03 + (CONTACT_SKIN - CONTACT_PENETRATION) * s.dx;
            let (ya, yb) = (s.bodies[1].pos[1], s.bodies[2].pos[1]);
            let load = (s.body_mass(0) + s.body_mass(1) + s.body_mass(2)) / (2.0 * s.body_mass(1));
            eprintln!(
                "roues sous une caisse ({}) : charge {load:.2} fois leur poids, centres à {ya:.5} et {yb:.5} (repos {y_rest:.5}, bord du sol à {:.5}) ; {} pas",
                if suspended { "suspendues" } else if floor > 0.0 { "étagère d'une maille" } else { "sol" },
                floor + 0.03,
                s.step_count
            );
            assert!((ya - y_rest).abs() < 0.05 * s.dx && (yb - y_rest).abs() < 0.05 * s.dx, "les roues s'enfoncent : {ya} et {yb} (repos {y_rest})");
        }
    }

    #[test]
    fn a_pendulum_on_a_pivot_swings_with_the_period_of_a_physical_pendulum() {
        let mut s = scene("départ scénario \"cuve vide\" grille 60 x 50 maille 1 cm\n");
        let (r, l, th0) = (0.02f64, 0.1f64, 10f64.to_radians());
        let q = [0.3, 0.4];
        let mut b = RigidBody::new(Shape::Disc { r }, 0, [q[0] + l * th0.sin(), q[1] - l * th0.cos()], 293.15);
        b.pivot = Some(q);
        s.add_body(b).unwrap();
        // période : 2π √(I_q / (M g L)), I_q = M (r²/2 + L²), corrigée de l'amplitude (1 + θ0²/16)
        let t0 = 2.0 * PI * ((0.5 * r * r + l * l) / (9.81 * l)).sqrt() * (1.0 + th0 * th0 / 16.0);
        let angle = |s: &crate::simulation::multi::multiphase::MultiphaseSim| {
            let p = s.bodies[0].pos;
            (p[0] - q[0]).atan2(q[1] - p[1])
        };
        let mut crossings = vec![];
        let mut prev = (s.time, angle(&s));
        while s.time < 2.2 && !s.diverged {
            s.step();
            let a = angle(&s);
            if prev.1 > 0.0 && a <= 0.0 {
                crossings.push(prev.0 + (s.time - prev.0) * prev.1 / (prev.1 - a));
            }
            prev = (s.time, a);
        }
        assert!(!s.diverged && s.state_is_sane());
        let b = &s.bodies[0];
        let dist = (b.pos[0] - q[0]).hypot(b.pos[1] - q[1]);
        assert!(crossings.len() >= 3, "{crossings:?}");
        let period = (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f64;
        eprintln!("pendule dans l'air : période {period:.4} s (attendue {t0:.4}), distance au pivot {dist:.6} m, {} passages, {} pas", crossings.len(), s.step_count);
        assert!((dist - l).abs() < 1e-9, "le centre s'éloigne du pivot : {dist}");
        assert!((period / t0 - 1.0).abs() < 0.01, "période {period} s au lieu de {t0} s");
    }

    /// Bilan d'énergie d'un pendule libre sur un pivot dans l'air : bras d'acier de 12 × 1 cm, maille de 1 cm, lâché à 40°. Le
    /// pas, borné par la vitesse du corps (`cfl_bodies`), se raccourcit au bas de la course ; l'énergie mécanique du bras ne
    /// change que du travail du fluide (Σ dt τ_F ω̄ autour du pivot), quel que soit le pas permis. Sans le complément de poussée du
    /// saute-mouton à pas variable (`move_bodies`), le pendule gagnait 0.85 % de son énergie par demi-période à pas ≤ 2.5 ms, 3 % à
    /// pas ≤ 5 ms (41.9° au bout de deux périodes) ; à pas constant (≤ 1.5 ms), rien. Sans la demi-poussée de départ et le
    /// rattrapage du déplacement, 1 % de trop dès le premier pas à pas ≤ 10 ms.
    #[test]
    fn a_free_pendulum_on_a_pivot_loses_only_the_work_of_the_air_whatever_the_step() {
        let mut finals = vec![];
        for dt_max in [1e-3, 5e-3, 1e-2] {
            let (l, w, t0) = (0.12, 0.01, 40f64.to_radians());
            let q = [0.2, 0.25];
            let c = [q[0] + 0.5 * l * t0.sin(), q[1] - 0.5 * l * t0.cos()];
            let mut s = scene(&format!(
                "départ scénario \"cuve vide\" grille 40 x 30 maille 1 cm\ncorps rect ({}, {}) ({}, {}) \"acier\" angle 40 libre pivot ({}, {})\n",
                c[0] - 0.5 * w,
                c[1] - 0.5 * l,
                c[0] + 0.5 * w,
                c[1] + 0.5 * l,
                q[0],
                q[1]
            ));
            s.dt_max = dt_max;
            let (m, i) = (s.body_mass(0), s.body_inertia(0));
            let g = -s.gravity[1];
            let energy = |s: &crate::simulation::multi::multiphase::MultiphaseSim| {
                let b = &s.bodies[0];
                let r = [b.pos[0] - q[0], b.pos[1] - q[1]];
                0.5 * (i + m * (r[0] * r[0] + r[1] * r[1])) * b.omega * b.omega + m * g * b.pos[1]
            };
            let angle = |s: &crate::simulation::multi::multiphase::MultiphaseSim| {
                let p = s.bodies[0].pos;
                (p[0] - q[0]).atan2(q[1] - p[1]).to_degrees()
            };
            let e0 = energy(&s);
            // énergie à donner pour l'écarter de 40° : l'unité du bilan
            let e_scale = m * g * 0.5 * l * (1.0 - t0.cos());
            let (mut work, mut worst, mut last) = (0.0f64, 0.0f64, 0.0);
            let mut steps = (f64::MAX, 0.0f64);
            let mut line = String::new();
            while s.time < 1.2 && !s.diverged {
                let w0 = s.bodies[0].omega;
                let dt = s.step();
                steps = (steps.0.min(dt), steps.1.max(dt));
                let b = &s.bodies[0];
                let r = [b.pos[0] - q[0], b.pos[1] - q[1]];
                let f = s.body_force[0];
                work += dt * (f[2] + r[0] * f[1] - r[1] * f[0]) * 0.5 * (w0 + b.omega);
                if w0 * b.omega < 0.0 {
                    let gap = (energy(&s) - e0 - work) / e_scale;
                    worst = worst.max(gap.abs());
                    last = angle(&s);
                    line += &format!(" {last:+.2}° (E − E0 − W {gap:+.4})");
                }
            }
            assert!(!s.diverged && s.state_is_sane());
            eprintln!(
                "pendule libre, pas ≤ {dt_max:.0e} ({:.2} à {:.2} ms, {} pas) : travail de l'air {:+.4} ; aux extrémités{line}",
                1e3 * steps.0,
                1e3 * steps.1,
                s.step_count,
                work / e_scale
            );
            assert!(worst < 5e-3, "énergie du bras hors du travail de l'air : {worst} (pas ≤ {dt_max})");
            assert!(work < 0.0 && (39.0..40.0).contains(&last.abs()), "amplitude {last}° au bout de deux périodes (pas ≤ {dt_max})");
            finals.push(last.abs());
        }
        let spread = finals.iter().fold(0.0f64, |a, &x| a.max((x - finals[0]).abs()));
        assert!(spread < 0.1, "amplitudes au bout de deux périodes selon le pas : {finals:?}");
    }
}
