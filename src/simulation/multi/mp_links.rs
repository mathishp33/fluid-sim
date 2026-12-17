//! Liaisons et ressorts entre corps : mécanismes à plusieurs degrés de liberté (SOLID.md § 8, « Liaisons et ressorts »).
//!
//! * Liaisons (`Joint`) : articulation, glissière, pivot glissant, soudure, tige sans masse, rapport de rotation (engrenage,
//!   courroie), entre deux corps ou entre un corps et le décor (point fixe du domaine). Coordonnées maximales : chaque corps
//!   garde ses trois mouvements (Vx, Vy, ω autour de son centre de masse), chaque liaison les contraint par des équations
//!   C(x) = 0, de jacobienne G (Ċ = G V). Les boucles fermées (quadrilatère articulé, bielle-manivelle libre) s'écrivent comme
//!   les chaînes.
//! * Vitesses : les corps libres reliés forment un GROUPE, résolu avec la pression comme un seul corps (couplage monolithique de
//!   `body_couplings`). Sa vitesse de fin de pas minimise ½ Vᵀ K V − Vᵀ b sous G V = g (g : cible du pas qui vient, qui tient
//!   C au second ordre comme SHAKE, et part des extrémités fixes ou menées ; voir `assemble_group`), dans les mouvements permis
//!   de chaque corps (axes bloqués, pivot) V = B y :
//!   y = H⁻¹ (Bᵀ b + G_rᵀ μ), μ = S⁺ (g − G_r H⁻¹ Bᵀ b), H = Bᵀ K B, G_r = G B, S = G_r H⁻¹ G_rᵀ — pseudo-inverse : liaisons
//!   redondantes. La mobilité du groupe, B (H⁻¹ − H⁻¹ G_rᵀ S⁺ G_r H⁻¹) Bᵀ, remplace celle de chaque corps dans le terme de rang
//!   faible de la projection : la masse ajoutée reste implicite, et les forces des liaisons (μ/dt) ne travaillent pas.
//! * Positions : après chaque pas, les corps d'un groupe sont ramenés sur leurs liaisons (Gauss–Newton : la plus petite correction
//!   pour l'énergie cinétique, dans leurs mouvements permis). L'écart que laisse le pas est d'ordre h² |V|²/R.
//! * Ressorts (`Spring`) : linéaires entre deux points (F = k (L − L0) + c L̇ le long de la ligne ; une corde ne fait que tirer) ou
//!   de torsion (couple k (Δθ − a0) + c Δω). Raideur explicite (saute-mouton : sans perte, au moins `SPRING_STEPS` pas par
//!   période), amortisseur implicite (dans K : stable quel que soit c).
//! * Commandes d'une liaison (articulation, pivot glissant : sur la rotation de B par rapport à A ; glissière : sur le déplacement
//!   le long de l'axe) : MOTEUR à vitesse imposée (une équation de plus, dont la cible avance de ω dt à chaque pas), couple ou
//!   force imposés, FROTTEMENT sec (Coulomb, collé-glissé : collée, une équation tient la coordonnée et son effort est relevé ;
//!   au-delà de f, la liaison glisse au pas suivant sous l'effort constant f opposé au mouvement, et se recolle quand la vitesse
//!   relative s'annule), BUTÉES (ressort unilatéral dont la raideur suit le pas — huit pas par période sur la masse effective de
//!   la coordonnée, rotation autour de la liaison comprise, comme les contacts — et l'amortissement le rebond voulu), RUPTURE
//!   au-delà d'une force (la liaison ne tient plus rien, et les corps se touchent de nouveau). Couple, frottement qui glisse et
//!   butées entrent dans la résolution du groupe comme les ressorts : effort explicite, amortissement implicite.

use serde::{Deserialize, Serialize};

use super::mp_bodies::{BodyCoupling, RigidBody};
use super::multiphase::MultiphaseSim;

/// pas par période d'un ressort au moins (`spring_dt_bound`) : écart de période du saute-mouton (ω h)²/24 ≈ 0.4 %
pub const SPRING_STEPS: f64 = 20.0;

/// Ce que garde une liaison.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum JointKind {
    /// articulation : les deux points d'ancrage restent confondus (2 équations)
    Pivot,
    /// glissière : l'ancrage de B reste sur la droite de direction `axis` (repère de A ; du domaine pour le décor) qui passe par
    /// l'ancrage de A, et B ne tourne pas par rapport à A (2 équations)
    Slider { axis: [f64; 2] },
    /// pivot glissant : l'ancrage de B reste sur cette droite, B tourne librement (1 équation) — moyeu de roue sur sa suspension,
    /// tenon dans une rainure
    Rail { axis: [f64; 2] },
    /// soudure : B solidaire de A (3 équations)
    Weld,
    /// tige sans masse : la distance des deux ancrages reste `length` (1 équation)
    Rod { length: f64 },
    /// rapport de rotation : ω_B = ratio ω_A (engrenage : rapport négatif ; courroie : positif) (1 équation)
    Gear { ratio: f64 },
}

impl JointKind {
    pub fn name(&self) -> &'static str {
        match self {
            JointKind::Pivot => "articulation",
            JointKind::Slider { .. } => "glissière",
            JointKind::Rail { .. } => "pivot glissant",
            JointKind::Weld => "soudure",
            JointKind::Rod { .. } => "tige",
            JointKind::Gear { .. } => "rapport",
        }
    }
}

/// Butées d'une liaison : position relative permise, depuis la pose — angle de B par rapport à A (rad) ou déplacement le long de
/// l'axe (m, `travel`) —, et rebond (coefficient de restitution, 0 à 1).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Limits {
    pub lo: f64,
    pub hi: f64,
    pub restitution: f64,
    pub travel: bool,
}

/// pas par période d'une butée sur sa masse effective : sa raideur suit le pas (comme celle d'un contact, mp_contacts.rs)
const STOP_STEPS: f64 = 8.0;

/// Liaison entre le corps `b` et le corps `a` (ou le décor).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Joint {
    /// nom donné par le protocole (relevés `liaison "X" fx`), vide sinon
    pub name: String,
    pub kind: JointKind,
    /// corps reliés (indices dans `bodies`) ; `a` None : le décor
    pub a: Option<usize>,
    pub b: usize,
    /// ancrages dans le repère de chaque corps (celui de A dans le repère du domaine si A est le décor)
    pub anchor_a: [f64; 2],
    pub anchor_b: [f64; 2],
    /// écart d'angle gardé, pris à la pose : θ_B − θ_A (soudure, glissière), θ_B − ratio θ_A (rapport)
    pub angle0: f64,
    /// force de la liaison sur B au dernier pas : (Fx, Fy) en N/m, couple autour du centre de masse de B en N (sur A : la force
    /// opposée) ; commandes comprises (moteur, couple, frottement, butées)
    #[serde(skip)]
    pub reaction: [f64; 3],
    /// moteur : vitesse relative imposée — rotation de B par rapport à A (rad/s ; articulation, pivot glissant) ou déplacement le
    /// long de l'axe (m/s ; glissière)
    pub motor: Option<f64>,
    /// position que vise le moteur (rad ou m), avancée de `motor` dt à chaque pas
    pub motor_at: f64,
    /// couple (N, par m de profondeur) ou force le long de l'axe (N/m) que la liaison applique à B (l'opposé à A)
    pub drive: f64,
    /// frottement sec : couple (N) ou force (N/m) qui s'oppose au mouvement relatif, au plus
    pub friction: f64,
    /// frottement : collée (une équation tient la coordonnée à `stick_at`) ou qui glisse
    pub stuck: bool,
    pub stick_at: f64,
    /// sens du glissement (±1) : se recolle quand la vitesse relative en change
    pub slip_sign: f64,
    pub limits: Option<Limits>,
    /// butée en cours de choc : ω² de son ressort (1/s²), fixé au premier pas du choc et gardé jusqu'à la fin (le pas est borné
    /// en conséquence, `spring_dt_bound`, comme celui d'un contact) ; 0 hors d'un choc
    pub stop_w2: f64,
    /// position relative à la pose (rad pour la rotation, m le long de l'axe) : origine des butées
    pub q0: [f64; 2],
    /// force (N/m) au-delà de laquelle la liaison cède ; infini : jamais
    pub strength: f64,
    /// liaison rompue ou défaite : elle ne tient plus rien
    pub broken: bool,
}

/// Ressort linéaire ou de torsion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SpringKind {
    /// entre les ancrages : tension k (L − l0) + c L̇ (N/m) ; `rope` : une corde, qui ne tire qu'au-delà de l0
    Linear { k: f64, l0: f64, c: f64, rope: bool },
    /// entre les rotations : couple k (θ_B − θ_A − a0) + c (ω_B − ω_A) qui ramène B (N), l'opposé sur A
    Torsion { k: f64, a0: f64, c: f64 },
}

/// Ressort entre le corps `b` et le corps `a` (ou le décor).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Spring {
    pub name: String,
    pub kind: SpringKind,
    pub a: Option<usize>,
    pub b: usize,
    /// ancrages (comme pour une liaison ; ignorés par un ressort de torsion)
    pub anchor_a: [f64; 2],
    pub anchor_b: [f64; 2],
    /// au dernier pas : tension (N/m, > 0 : il tire) ou couple (N) avec l'amortisseur, et longueur (m) ou angle (rad)
    #[serde(skip)]
    pub tension: f64,
    #[serde(skip)]
    pub extent: f64,
}

/// Une équation de liaison : Ċ = ga·V_A + gb·V_B (V = (Vx, Vy, ω) autour du centre de masse), écart C.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Row {
    pub ga: [f64; 3],
    pub gb: [f64; 3],
    pub c: f64,
    /// équation d'angle (rad) plutôt que de position (m)
    pub angular: bool,
}

/// Extrémité d'une liaison : point d'ancrage dans le domaine, son écart au centre de masse, angle du corps (0 pour le décor).
#[derive(Clone, Copy)]
struct End {
    p: [f64; 2],
    s: [f64; 2],
    th: f64,
}

/// pose d'un corps : position du centre de masse, angle
pub(crate) type Pose = ([f64; 2], f64);

fn end_of(pose: &dyn Fn(usize) -> Pose, k: Option<usize>, anchor: [f64; 2]) -> End {
    match k {
        None => End { p: anchor, s: [0.0; 2], th: 0.0 },
        Some(k) => {
            let (pos, angle) = pose(k);
            let (sn, cs) = angle.sin_cos();
            let s = [cs * anchor[0] - sn * anchor[1], sn * anchor[0] + cs * anchor[1]];
            End { p: [pos[0] + s[0], pos[1] + s[1]], s, th: angle }
        }
    }
}

/// pose actuelle des corps
fn now(bodies: &[RigidBody]) -> impl Fn(usize) -> Pose + '_ {
    |k| (bodies[k].pos, bodies[k].angle)
}

/// Pose du corps au bout d'un pas h à sa vitesse actuelle (comme `RigidBody::advance` : sur un pivot, rotation autour de lui).
fn predicted_pose(b: &RigidBody, h: f64) -> Pose {
    let da = b.omega * h;
    let pos = match b.pivot {
        Some(q) => {
            let r = [b.pos[0] - q[0], b.pos[1] - q[1]];
            let (s, c) = da.sin_cos();
            [q[0] + c * r[0] - s * r[1], q[1] + s * r[0] + c * r[1]]
        }
        None => [b.pos[0] + h * b.vel[0], b.pos[1] + h * b.vel[1]],
    };
    (pos, b.angle + da)
}

/// point du domaine `p` dans le repère du corps k (ou tel quel pour le décor) : son ancrage
pub fn anchor_of(bodies: &[RigidBody], k: Option<usize>, p: [f64; 2]) -> [f64; 2] {
    match k {
        None => p,
        Some(k) => {
            let b = &bodies[k];
            let (sn, cs) = b.angle.sin_cos();
            let d = [p[0] - b.pos[0], p[1] - b.pos[1]];
            [cs * d[0] + sn * d[1], -sn * d[0] + cs * d[1]]
        }
    }
}

/// part de la rotation ω dans la vitesse du point d'écart s, le long de e : (ẑ × s)·e
fn rot(s: [f64; 2], e: [f64; 2]) -> f64 {
    e[1] * s[0] - e[0] * s[1]
}

/// Équation « e·(P_B − P_A) » de direction e fixe.
fn lin(ea: &End, eb: &End, e: [f64; 2]) -> Row {
    let d = [eb.p[0] - ea.p[0], eb.p[1] - ea.p[1]];
    Row { ga: [-e[0], -e[1], -rot(ea.s, e)], gb: [e[0], e[1], rot(eb.s, e)], c: e[0] * d[0] + e[1] * d[1], angular: false }
}

/// Équation « n·(P_B − P_A) » : l'ancrage de B sur la droite de direction `axis` (repère de A) qui passe par celui de A ; la
/// normale n tourne avec A : d(n·d)/dt = n·ḋ + ω_A (ẑ × n)·d.
fn off_axis(ea: &End, eb: &End, axis: [f64; 2]) -> Row {
    let (sn, cs) = ea.th.sin_cos();
    let e = [cs * axis[0] - sn * axis[1], sn * axis[0] + cs * axis[1]];
    let n = [-e[1], e[0]];
    let mut r = lin(ea, eb, n);
    let d = [eb.p[0] - ea.p[0], eb.p[1] - ea.p[1]];
    r.ga[2] += n[0] * d[1] - n[1] * d[0];
    r
}

/// Équation « θ_B − k θ_A − c0 ».
fn ang(ea: &End, eb: &End, k: f64, c0: f64) -> Row {
    Row { ga: [0.0, 0.0, -k], gb: [0.0, 0.0, 1.0], c: eb.th - k * ea.th - c0, angular: true }
}

/// Équation « e·(P_B − P_A) » le long de l'axe `axis` (repère de A), qui tourne avec A : le déplacement de B sur sa glissière.
fn along_axis(ea: &End, eb: &End, axis: [f64; 2]) -> Row {
    let (sn, cs) = ea.th.sin_cos();
    let n = axis[0].hypot(axis[1]).max(1e-300);
    let e = [(cs * axis[0] - sn * axis[1]) / n, (sn * axis[0] + cs * axis[1]) / n];
    let mut r = lin(ea, eb, e);
    let d = [eb.p[0] - ea.p[0], eb.p[1] - ea.p[1]];
    r.ga[2] += e[0] * d[1] - e[1] * d[0];
    r
}

impl Joint {
    /// équations de la liaison à la position actuelle des corps
    pub(crate) fn rows(&self, bodies: &[RigidBody]) -> Vec<Row> {
        self.rows_at(&now(bodies))
    }

    /// équations de la liaison, les corps à la pose `pose` (toujours dans le même ordre)
    pub(crate) fn rows_at(&self, pose: &dyn Fn(usize) -> Pose) -> Vec<Row> {
        if self.broken {
            return vec![];
        }
        let ea = end_of(pose, self.a, self.anchor_a);
        let eb = end_of(pose, Some(self.b), self.anchor_b);
        let mut rows = self.kind_rows(&ea, &eb);
        // moteur : la coordonnée de la commande tenue à sa cible (la dernière équation, `assemble_group` la fait avancer) ;
        // frottement collé : tenue là où elle s'est collée
        let target = if self.motor.is_some() { Some(self.motor_at) } else if self.sticks() { Some(self.stick_at) } else { None };
        if let Some(at) = target {
            if let Some(mut r) = self.coord(&ea, &eb, false) {
                r.c -= at;
                rows.push(r);
            }
        }
        rows
    }

    /// frottement sec collé (sans moteur : le moteur tient déjà la coordonnée)
    pub(crate) fn sticks(&self) -> bool {
        self.friction > 0.0 && self.stuck && self.motor.is_none()
    }

    /// Coordonnée que commandent moteur, couple et frottement (`travel` false) ou que bornent les butées de course (`travel`
    /// true) : rotation de B par rapport à A (articulation, pivot glissant ; c = θ_B − θ_A), déplacement de l'ancrage de B le long
    /// de l'axe (glissière ; et course d'un pivot glissant). None : la liaison n'a pas ce mouvement.
    fn coord(&self, ea: &End, eb: &End, travel: bool) -> Option<Row> {
        match (&self.kind, travel) {
            (JointKind::Pivot, false) | (JointKind::Rail { .. }, false) => Some(ang(ea, eb, 1.0, 0.0)),
            (JointKind::Slider { axis }, _) | (JointKind::Rail { axis }, true) => Some(along_axis(ea, eb, *axis)),
            _ => None,
        }
    }

    /// la commande porte-t-elle sur une rotation (articulation, pivot glissant) ou sur un déplacement (glissière) ?
    pub fn drives_rotation(&self) -> bool {
        matches!(self.kind, JointKind::Pivot | JointKind::Rail { .. })
    }

    /// une liaison peut-elle porter moteur, couple, frottement (`travel` false) ou butées de ce genre ?
    pub fn has_coord(&self, travel: bool) -> bool {
        match (&self.kind, travel) {
            (JointKind::Pivot, false) | (JointKind::Rail { .. }, _) | (JointKind::Slider { .. }, _) => true,
            _ => false,
        }
    }

    /// Masse effective (kg/m) ou moment d'inertie effectif (kg·m) d'une coordonnée de la liaison : rotation de chaque corps
    /// autour de son ancrage (I + m s², la liaison le tenant en ce point) ou translation (m), les deux corps en série ; `mass(k)` :
    /// (m, I) d'un corps qui bouge avec la liaison, None pour le décor ou un corps fixe ou mené (infini).
    fn coord_mass(&self, ea: &End, eb: &End, travel: bool, mass: &dyn Fn(usize) -> Option<(f64, f64)>) -> f64 {
        let rotation = !travel && self.drives_rotation();
        let mut inv = 0.0;
        for (k, e) in [(self.a, ea), (Some(self.b), eb)] {
            if let Some((m, i)) = k.and_then(mass) {
                let eff = if rotation { i + m * (e.s[0] * e.s[0] + e.s[1] * e.s[1]) } else { m };
                if eff > 0.0 {
                    inv += 1.0 / eff;
                }
            }
        }
        if inv > 0.0 { 1.0 / inv } else { 0.0 }
    }

    /// Efforts de la liaison qui ne sont pas des équations — couple ou force imposés, frottement qui glisse, butées — sous la forme
    /// d'un ressort : (ligne de vitesse de la coordonnée, effort élastique explicite qui ramène la coordonnée, amortissement
    /// implicite). `mass` : comme pour `coord_mass` ; `dt` : le pas.
    pub(crate) fn drive_lines(
        &self,
        bodies: &[RigidBody],
        mass: &dyn Fn(usize) -> Option<(f64, f64)>,
        dt: f64,
    ) -> Vec<(Row, f64, f64)> {
        if self.broken {
            return vec![];
        }
        let ea = end_of(&now(bodies), self.a, self.anchor_a);
        let eb = end_of(&now(bodies), Some(self.b), self.anchor_b);
        let vel = |k: Option<usize>| k.map_or([0.0; 3], |k| [bodies[k].vel[0], bodies[k].vel[1], bodies[k].omega]);
        let (va, vb) = (vel(self.a), vel(Some(self.b)));
        let rate = |r: &Row| (0..3).map(|q| r.ga[q] * va[q] + r.gb[q] * vb[q]).sum::<f64>();
        let mut out = vec![];
        if let Some(r) = self.coord(&ea, &eb, false) {
            // couple ou force imposés : un effort qui pousse la coordonnée en avant (« tension » négative)
            if self.drive != 0.0 {
                out.push((r, -self.drive, 0.0));
            }
            // frottement qui glisse : l'effort f contre le mouvement (collé, c'est une équation : `rows_at`)
            if self.friction > 0.0 && self.motor.is_none() && !self.stuck {
                let dir = if self.slip_sign != 0.0 { self.slip_sign } else { rate(&r).signum() };
                out.push((r, self.friction * dir, 0.0));
            }
        }
        if let Some(l) = self.limits {
            if let Some(r) = self.coord(&ea, &eb, l.travel) {
                let q = r.c - self.q0[l.travel as usize];
                let pen = if q > l.hi { q - l.hi } else if q < l.lo { q - l.lo } else { 0.0 };
                if pen != 0.0 && dt > 0.0 {
                    // raideur : STOP_STEPS pas par période sur la masse effective (celle du premier pas du choc, `stop_w2`).
                    // Amortissement implicite calé sur le schéma discret (ressort explicite, amortisseur implicite, N = 8 pas par
                    // période) : c h / m = e^(−3/N) − 1 donne le rebond e à ±0.05 (0.30 pour e = 0.5 ; la valeur continue 2 ζ ω m,
                    // ζ = −ln e / √(π² + ln² e), donnait 0.28 pour 0.5 : l'amortisseur implicite dissipe plus à ce pas)
                    let m = self.coord_mass(&ea, &eb, l.travel, mass);
                    let w = if self.stop_w2 > 0.0 { self.stop_w2.sqrt() } else { 2.0 * std::f64::consts::PI / (STOP_STEPS * dt) };
                    let h = 2.0 * std::f64::consts::PI / (STOP_STEPS * w);
                    let e = l.restitution.clamp(1e-3, 1.0);
                    let c = m * (e.powf(-3.0 / STOP_STEPS) - 1.0) / h;
                    out.push((r, m * w * w * pen, c));
                }
            }
        }
        out
    }

    /// équations propres au genre de liaison
    fn kind_rows(&self, ea: &End, eb: &End) -> Vec<Row> {
        let (ea, eb) = (*ea, *eb);
        match &self.kind {
            JointKind::Pivot => vec![lin(&ea, &eb, [1.0, 0.0]), lin(&ea, &eb, [0.0, 1.0])],
            JointKind::Weld => vec![lin(&ea, &eb, [1.0, 0.0]), lin(&ea, &eb, [0.0, 1.0]), ang(&ea, &eb, 1.0, self.angle0)],
            JointKind::Slider { axis } => vec![ang(&ea, &eb, 1.0, self.angle0), off_axis(&ea, &eb, *axis)],
            JointKind::Rail { axis } => vec![off_axis(&ea, &eb, *axis)],
            JointKind::Rod { length } => {
                let d = [eb.p[0] - ea.p[0], eb.p[1] - ea.p[1]];
                let l = d[0].hypot(d[1]).max(1e-300);
                let mut r = lin(&ea, &eb, [d[0] / l, d[1] / l]);
                r.c = l - length;
                vec![r]
            }
            JointKind::Gear { ratio } => vec![ang(&ea, &eb, *ratio, self.angle0)],
        }
    }

    /// écart d'angle gardé (soudure, glissière, rapport), pris à la pose actuelle des corps
    pub fn take_pose(&mut self, bodies: &[RigidBody]) {
        let th = |k: Option<usize>| k.map_or(0.0, |k| bodies[k].angle);
        let r = if let JointKind::Gear { ratio } = self.kind { ratio } else { 1.0 };
        self.angle0 = th(Some(self.b)) - r * th(self.a);
        // origines des butées et de la cible du moteur : les coordonnées de la pose
        let ea = end_of(&now(bodies), self.a, self.anchor_a);
        let eb = end_of(&now(bodies), Some(self.b), self.anchor_b);
        for travel in [false, true] {
            if let Some(r) = self.coord(&ea, &eb, travel) {
                self.q0[travel as usize] = r.c;
            }
        }
        if let Some(r) = self.coord(&ea, &eb, false) {
            self.motor_at = r.c;
            self.stick_at = r.c;
        }
    }

    /// Butées : enfoncement de la coordonnée au-delà de ses limites (rad ou m, signé ; 0 entre elles), sa vitesse, et la distance
    /// à la limite vers laquelle elle va (infinie si elle s'en éloigne). None sans butées.
    pub(crate) fn stop_state(&self, bodies: &[RigidBody]) -> Option<(f64, f64, f64)> {
        let l = self.limits?;
        if self.broken {
            return None;
        }
        let ea = end_of(&now(bodies), self.a, self.anchor_a);
        let eb = end_of(&now(bodies), Some(self.b), self.anchor_b);
        let r = self.coord(&ea, &eb, l.travel)?;
        let vel = |k: Option<usize>| k.map_or([0.0; 3], |k| [bodies[k].vel[0], bodies[k].vel[1], bodies[k].omega]);
        let (va, vb) = (vel(self.a), vel(Some(self.b)));
        let rate: f64 = (0..3).map(|q| r.ga[q] * va[q] + r.gb[q] * vb[q]).sum();
        let q = r.c - self.q0[l.travel as usize];
        let pen = if q > l.hi { q - l.hi } else if q < l.lo { q - l.lo } else { 0.0 };
        let gap = if rate > 0.0 { (l.hi - q).max(0.0) } else if rate < 0.0 { (q - l.lo).max(0.0) } else { f64::INFINITY };
        Some((pen, rate, gap))
    }

    /// coordonnée de commande de la liaison à la pose actuelle (rad ou m), None sans elle
    pub(crate) fn coord_now(&self, bodies: &[RigidBody]) -> Option<f64> {
        let ea = end_of(&now(bodies), self.a, self.anchor_a);
        let eb = end_of(&now(bodies), Some(self.b), self.anchor_b);
        self.coord(&ea, &eb, false).map(|r| r.c)
    }

    /// vitesse de la coordonnée de commande (rad/s ou m/s)
    pub(crate) fn coord_rate(&self, bodies: &[RigidBody]) -> Option<f64> {
        let ea = end_of(&now(bodies), self.a, self.anchor_a);
        let eb = end_of(&now(bodies), Some(self.b), self.anchor_b);
        let vel = |k: Option<usize>| k.map_or([0.0; 3], |k| [bodies[k].vel[0], bodies[k].vel[1], bodies[k].omega]);
        let (va, vb) = (vel(self.a), vel(Some(self.b)));
        self.coord(&ea, &eb, false).map(|r| (0..3).map(|q| r.ga[q] * va[q] + r.gb[q] * vb[q]).sum())
    }

    /// Liaison sans commande : ni moteur, ni couple, ni frottement, ni butées, ni rupture.
    pub fn new(name: String, kind: JointKind, a: Option<usize>, b: usize, anchor_a: [f64; 2], anchor_b: [f64; 2]) -> Self {
        Joint {
            name,
            kind,
            a,
            b,
            anchor_a,
            anchor_b,
            angle0: 0.0,
            reaction: [0.0; 3],
            motor: None,
            motor_at: 0.0,
            drive: 0.0,
            friction: 0.0,
            stuck: true,
            stick_at: 0.0,
            slip_sign: 0.0,
            limits: None,
            stop_w2: 0.0,
            q0: [0.0; 2],
            strength: f64::INFINITY,
            broken: false,
        }
    }

    /// les corps de la liaison
    pub fn ends(&self) -> [Option<usize>; 2] {
        [self.a, Some(self.b)]
    }
}

impl Spring {
    /// Ligne du ressort à la position actuelle : équation de vitesse (L̇ ou Δω = ga·V_A + gb·V_B ; `c` : la longueur ou l'angle
    /// relatif) et tension élastique (N/m ou N, > 0 : le ressort ramène), amortisseur à part
    pub(crate) fn line(&self, bodies: &[RigidBody]) -> (Row, f64, f64) {
        let ea = end_of(&now(bodies), self.a, self.anchor_a);
        let eb = end_of(&now(bodies), Some(self.b), self.anchor_b);
        match self.kind {
            SpringKind::Linear { k, l0, c, rope } => {
                let d = [eb.p[0] - ea.p[0], eb.p[1] - ea.p[1]];
                let l = d[0].hypot(d[1]);
                // (ressort de longueur nulle : la direction n'existe plus, la force non plus)
                let u = if l > 1e-300 { [d[0] / l, d[1] / l] } else { [0.0, 0.0] };
                let mut r = lin(&ea, &eb, u);
                r.c = l;
                let slack = rope && l <= l0;
                let t = if slack { 0.0 } else { k * (l - l0) };
                (r, t, if slack { 0.0 } else { c })
            }
            SpringKind::Torsion { k, a0, c } => {
                let r = ang(&ea, &eb, 1.0, 0.0);
                (r, k * (r.c - a0), c)
            }
        }
    }

    /// énergie élastique (J/m)
    pub fn energy(&self, bodies: &[RigidBody]) -> f64 {
        let (r, _, _) = self.line(bodies);
        match self.kind {
            SpringKind::Linear { k, l0, rope, .. } => {
                if rope && r.c <= l0 {
                    0.0
                } else {
                    0.5 * k * (r.c - l0).powi(2)
                }
            }
            SpringKind::Torsion { k, a0, .. } => 0.5 * k * (r.c - a0).powi(2),
        }
    }

    pub fn stiffness(&self) -> f64 {
        match self.kind {
            SpringKind::Linear { k, .. } | SpringKind::Torsion { k, .. } => k,
        }
    }
}

// ---------------------------------------------------------------- algèbre dense (petites matrices, rangées par lignes)

/// Inverse d'une matrice symétrique définie positive n × n (Cholesky). None si elle ne l'est pas (au regard de l'arrondi).
pub(crate) fn spd_inverse(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    let scale = (0..n).map(|i| a[i * n + i].abs()).fold(0.0, f64::max);
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= l[j * n + k] * l[j * n + k];
        }
        if !(d > 1e-14 * scale) {
            return None;
        }
        let d = d.sqrt();
        l[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = s / d;
        }
    }
    // L⁻¹ (triangulaire inférieure), puis A⁻¹ = L⁻ᵀ L⁻¹
    let mut li = vec![0.0; n * n];
    for i in 0..n {
        li[i * n + i] = 1.0 / l[i * n + i];
        for j in 0..i {
            let mut s = 0.0;
            for k in j..i {
                s += l[i * n + k] * li[k * n + j];
            }
            li[i * n + j] = -s / l[i * n + i];
        }
    }
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = 0.0;
            for k in i..n {
                s += li[k * n + i] * li[k * n + j];
            }
            inv[i * n + j] = s;
            inv[j * n + i] = s;
        }
    }
    Some(inv)
}

/// Pseudo-inverse d'une matrice symétrique semi-définie positive n × n (valeurs propres de Jacobi ; celles sous `rel` fois la plus
/// grande comptent pour nulles). Retourne aussi le rang.
pub(crate) fn sym_pinv(a: &[f64], n: usize, rel: f64) -> (Vec<f64>, usize) {
    let mut m = a.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..64 {
        let off: f64 = (0..n).flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j))).map(|(i, j)| m[i * n + j] * m[i * n + j]).sum();
        let diag: f64 = (0..n).map(|i| m[i * n + i] * m[i * n + i]).sum();
        if off <= 1e-30 * diag || off == 0.0 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = m[p * n + q];
                if apq.abs() <= 1e-300 {
                    continue;
                }
                let theta = (m[q * n + q] - m[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (mkp, mkq) = (m[k * n + p], m[k * n + q]);
                    m[k * n + p] = c * mkp - s * mkq;
                    m[k * n + q] = s * mkp + c * mkq;
                }
                for k in 0..n {
                    let (mpk, mqk) = (m[p * n + k], m[q * n + k]);
                    m[p * n + k] = c * mpk - s * mqk;
                    m[q * n + k] = s * mpk + c * mqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let lam: Vec<f64> = (0..n).map(|i| m[i * n + i]).collect();
    let lmax = lam.iter().fold(0.0f64, |a, &b| a.max(b));
    let mut out = vec![0.0; n * n];
    let mut rank = 0;
    for k in 0..n {
        if lam[k] > rel * lmax && lam[k] > 0.0 {
            rank += 1;
            let inv = 1.0 / lam[k];
            for i in 0..n {
                for j in 0..n {
                    out[i * n + j] += v[i * n + k] * inv * v[j * n + k];
                }
            }
        }
    }
    (out, rank)
}

/// y = A x (A : r × c par lignes)
fn mat_vec(a: &[f64], r: usize, c: usize, x: &[f64]) -> Vec<f64> {
    (0..r).map(|i| (0..c).map(|j| a[i * c + j] * x[j]).sum()).collect()
}

/// C = A B (A : r × k, B : k × c)
fn mat_mul(a: &[f64], b: &[f64], r: usize, k: usize, c: usize) -> Vec<f64> {
    let mut out = vec![0.0; r * c];
    for i in 0..r {
        for l in 0..k {
            let x = a[i * k + l];
            if x != 0.0 {
                for j in 0..c {
                    out[i * c + j] += x * b[l * c + j];
                }
            }
        }
    }
    out
}

/// transposée (r × c → c × r)
fn transpose(a: &[f64], r: usize, c: usize) -> Vec<f64> {
    let mut out = vec![0.0; r * c];
    for i in 0..r {
        for j in 0..c {
            out[j * r + i] = a[i * c + j];
        }
    }
    out
}

// ---------------------------------------------------------------- groupes de corps reliés

/// Groupes de corps libres reliés par des liaisons ou des ressorts (composantes connexes ; une liaison ou un ressort vers le décor
/// ou vers un corps fixe ou mené relie le seul corps libre). Chaque groupe, trié, a au moins un lien.
pub(crate) fn link_groups(bodies: &[RigidBody], joints: &[Joint], springs: &[Spring]) -> Vec<Vec<usize>> {
    let n = bodies.len();
    let mut parent: Vec<usize> = (0..n).collect();
    let mut linked = vec![false; n];
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let free = |k: Option<usize>| k.filter(|&k| k < n && bodies[k].is_free());
    // (une liaison rompue ne relie plus rien)
    let ends = joints.iter().filter(|j| !j.broken).map(|j| (j.a, j.b)).chain(springs.iter().map(|s| (s.a, s.b)));
    for (a, b) in ends {
        match (free(a), free(Some(b))) {
            (Some(x), Some(y)) => {
                linked[x] = true;
                linked[y] = true;
                let (rx, ry) = (find(&mut parent, x), find(&mut parent, y));
                if rx != ry {
                    parent[rx.max(ry)] = rx.min(ry);
                }
            }
            (Some(x), None) | (None, Some(x)) => linked[x] = true,
            (None, None) => {}
        }
    }
    let mut groups: Vec<Vec<usize>> = vec![];
    let mut slot = vec![usize::MAX; n];
    for k in 0..n {
        if !linked[k] {
            continue;
        }
        let r = find(&mut parent, k);
        if slot[r] == usize::MAX {
            slot[r] = groups.len();
            groups.push(vec![]);
        }
        groups[slot[r]].push(k);
    }
    groups
}

/// Ce qu'un corps libre d'un groupe apporte à sa résolution : K = M + dt D (frottement du fluide et amortisseur des contacts
/// implicites), b = M Vⁿ + dt F (forces explicites : pesanteur, fluide hors pression, contacts, loi), mouvements permis.
#[derive(Clone, Debug)]
pub(crate) struct MemberTerms {
    pub k: [[f64; 3]; 3],
    pub b: [f64; 3],
    pub basis: Vec<[f64; 3]>,
}

/// Résolution d'un groupe : V = v0 − dt W s, μ = mu0 + dt T s, s la force de pression Σ_m J_m p_m de chaque membre empilée
/// (3 par membre).
#[derive(Clone, Debug)]
pub(crate) struct LinkGroup {
    /// corps du groupe, et leur couplage (indice dans le résultat de `body_couplings`)
    pub members: Vec<usize>,
    pub cis: Vec<usize>,
    pub w: Vec<f64>,
    pub v0: Vec<f64>,
    pub mu0: Vec<f64>,
    pub t: Vec<f64>,
    /// équations (liaison, ligne normalisée) dans l'ordre de μ
    pub rows: Vec<(usize, Row)>,
    /// ressorts du groupe (indice) et la ligne de leur amortisseur
    pub springs: Vec<usize>,
}

impl LinkGroup {
    pub fn dim(&self) -> usize {
        3 * self.members.len()
    }

    /// vitesses de fin de pas des membres pour la force de pression s (empilée)
    pub fn velocities(&self, s: &[f64], dt: f64) -> Vec<[f64; 3]> {
        let d = self.dim();
        (0..self.members.len())
            .map(|m| std::array::from_fn(|r| self.v0[3 * m + r] - dt * (0..d).map(|q| self.w[(3 * m + r) * d + q] * s[q]).sum::<f64>()))
            .collect()
    }

    /// multiplicateurs des liaisons (impulsions sur le pas, lignes normalisées) pour la force de pression s
    pub fn multipliers(&self, s: &[f64], dt: f64) -> Vec<f64> {
        let d = self.dim();
        (0..self.rows.len()).map(|i| self.mu0[i] + dt * (0..d).map(|q| self.t[i * d + q] * s[q]).sum::<f64>()).collect()
    }
}

/// Vitesse (Vx, Vy, ω) d'un corps fixe ou mené (connue pendant la projection), nulle pour le décor.
fn known_velocity(bodies: &[RigidBody], k: Option<usize>) -> [f64; 3] {
    match k {
        Some(k) => {
            let b = &bodies[k];
            if b.is_free() {
                [0.0; 3]
            } else {
                [b.vel[0], b.vel[1], b.omega]
            }
        }
        None => [0.0; 3],
    }
}

/// Assemble la résolution d'un groupe : `terms[m]` pour chaque membre, liaisons et ressorts qui le touchent, pas dt.
pub(crate) fn assemble_group(bodies: &[RigidBody], members: &[usize], terms: &[MemberTerms], joints: &[Joint], springs: &[Spring], dt: f64) -> LinkGroup {
    let nm = members.len();
    let d = 3 * nm;
    let slot = |k: Option<usize>| -> Option<usize> { k.and_then(|k| members.iter().position(|&m| m == k)) };
    // K et b du groupe
    let mut k = vec![0.0; d * d];
    let mut b = vec![0.0; d];
    for (m, t) in terms.iter().enumerate() {
        for r in 0..3 {
            b[3 * m + r] = t.b[r];
            for q in 0..3 {
                k[(3 * m + r) * d + 3 * m + q] = t.k[r][q];
            }
        }
    }
    // ressorts : tension explicite, amortisseur implicite (dt c g gᵀ ; la part d'une extrémité connue passe dans b)
    let mut sp = vec![];
    for (i, s) in springs.iter().enumerate() {
        let (sa, sb) = (slot(s.a), slot(Some(s.b)));
        if sa.is_none() && sb.is_none() {
            continue;
        }
        sp.push(i);
        let (row, tension, c) = s.line(bodies);
        let mut g = vec![0.0; d];
        let mut known = 0.0;
        for (sl, gp, k_end) in [(sa, row.ga, s.a), (sb, row.gb, Some(s.b))] {
            match sl {
                Some(m) => g[3 * m..3 * m + 3].copy_from_slice(&gp),
                None => {
                    let v = known_velocity(bodies, k_end);
                    known += gp[0] * v[0] + gp[1] * v[1] + gp[2] * v[2];
                }
            }
        }
        for r in 0..d {
            b[r] -= dt * (tension + c * known) * g[r];
            if c > 0.0 {
                for q in 0..d {
                    k[r * d + q] += dt * c * g[r] * g[q];
                }
            }
        }
    }
    // commandes des liaisons (couple ou force, frottement qui glisse, butées) : comme un ressort, effort explicite, amortissement
    // implicite ; masse et inertie d'un membre (masse ajoutée comprise) pour la raideur des butées, infinies hors du groupe
    let mass = |k: usize| slot(Some(k)).map(|m| (terms[m].k[0][0], terms[m].k[2][2]));
    for j in joints {
        let (sa, sb) = (slot(j.a), slot(Some(j.b)));
        if sa.is_none() && sb.is_none() {
            continue;
        }
        for (row, tension, c) in j.drive_lines(bodies, &mass, dt) {
            let mut g = vec![0.0; d];
            let mut known = 0.0;
            for (sl, gp, k_end) in [(sa, row.ga, j.a), (sb, row.gb, Some(j.b))] {
                match sl {
                    Some(m) => g[3 * m..3 * m + 3].copy_from_slice(&gp),
                    None => {
                        let v = known_velocity(bodies, k_end);
                        known += gp[0] * v[0] + gp[1] * v[1] + gp[2] * v[2];
                    }
                }
            }
            for r in 0..d {
                b[r] -= dt * (tension + c * known) * g[r];
                if c > 0.0 {
                    for q in 0..d {
                        k[r * d + q] += dt * c * g[r] * g[q];
                    }
                }
            }
        }
    }
    // mouvements permis : B (d × nbt), par blocs
    let nbt: usize = terms.iter().map(|t| t.basis.len()).sum();
    let mut bm = vec![0.0; d * nbt];
    let mut col = 0;
    for (m, t) in terms.iter().enumerate() {
        for e in &t.basis {
            for r in 0..3 {
                bm[(3 * m + r) * nbt + col] = e[r];
            }
            col += 1;
        }
    }
    // Équations des liaisons qui touchent le groupe : G V = g (G : r × d). Le pas suivant avancera les corps de h V (h ≈ dt) ;
    // g vise C(x + h V) = C(x) au second ordre (SHAKE) : C(x + h V) ≈ C(x̃) + h G (V − V̂), x̃ = x + h V̂ la pose que donnerait la
    // vitesse actuelle V̂, d'où g = G V̂ − (C(x̃) − C(x))/h. La vitesse obtenue est la corde du pas qui vient : elle tourne avec la
    // liaison. Viser G V = 0 (tangente à la pose du début) laissait le pas sortir de la liaison d'ordre h² V²/R, que la projection
    // des positions reprenait sans toucher la vitesse : la part de vitesse hors de la liaison qu'il en restait était retirée au pas
    // suivant, une perte d'énergie relative (ω h)² par pas (quadrilatère articulé : 30 % en 1.5 s). L'écart C(x) n'entre pas dans
    // g (il donnerait une vitesse C/h) : `project_links` le reprend.
    let mut pred: Vec<Option<Pose>> = vec![None; bodies.len()];
    for j in joints {
        if slot(j.a).is_none() && slot(Some(j.b)).is_none() {
            continue;
        }
        for k in j.ends().into_iter().flatten() {
            if pred[k].is_none() {
                pred[k] = Some(predicted_pose(&bodies[k], dt));
            }
        }
    }
    let ahead = |k: usize| pred[k].unwrap_or((bodies[k].pos, bodies[k].angle));
    let mut rows: Vec<(usize, Row)> = vec![];
    let mut gmat: Vec<f64> = vec![];
    let mut gvec: Vec<f64> = vec![];
    for (ji, j) in joints.iter().enumerate() {
        let (sa, sb) = (slot(j.a), slot(Some(j.b)));
        if sa.is_none() && sb.is_none() {
            continue;
        }
        let later = j.rows_at(&ahead);
        let rows_now = j.rows(bodies);
        let n_rows = rows_now.len();
        for (ri, (row, row_h)) in rows_now.into_iter().zip(later).enumerate() {
            let mut g = vec![0.0; d];
            let (mut known, mut drift) = (0.0, 0.0);
            for (sl, gp, k_end) in [(sa, row.ga, j.a), (sb, row.gb, Some(j.b))] {
                match sl {
                    Some(m) => {
                        g[3 * m..3 * m + 3].copy_from_slice(&gp);
                        let b = &bodies[members[m]];
                        drift += gp[0] * b.vel[0] + gp[1] * b.vel[1] + gp[2] * b.omega;
                    }
                    None => {
                        let v = known_velocity(bodies, k_end);
                        known += gp[0] * v[0] + gp[1] * v[1] + gp[2] * v[2];
                    }
                }
            }
            rows.push((ji, row));
            gmat.extend_from_slice(&g);
            // (moteur : sa cible avance de ω dt pendant le pas, la vitesse relative visée en reçoit ω)
            let motor = if ri + 1 == n_rows { j.motor.unwrap_or(0.0) } else { 0.0 };
            gvec.push(if dt > 0.0 { drift - (row_h.c - row.c) / dt + motor } else { -known });
        }
    }
    let nr = rows.len();
    let empty = |members: &[usize]| LinkGroup {
        members: members.to_vec(),
        cis: vec![],
        w: vec![0.0; d * d],
        v0: vec![0.0; d],
        mu0: vec![0.0; nr],
        t: vec![0.0; nr * d],
        rows: rows.clone(),
        springs: sp.clone(),
    };
    if nbt == 0 {
        return empty(members);
    }
    // H = Bᵀ K B
    let bt = transpose(&bm, d, nbt);
    let h = mat_mul(&bt, &mat_mul(&k, &bm, d, d, nbt), nbt, d, nbt);
    let Some(hi) = spd_inverse(&h, nbt) else { return empty(members) };
    // B H⁻¹ (d × nbt), Bᵀ b
    let bhi = mat_mul(&bm, &hi, d, nbt, nbt);
    let btb = mat_vec(&bt, nbt, d, &b);
    let mut w = mat_mul(&bhi, &bt, d, nbt, d);
    let mut v0 = mat_vec(&bhi, d, nbt, &btb);
    let (mut mu0, mut t) = (vec![0.0; nr], vec![0.0; nr * d]);
    if nr > 0 {
        // G_r = G B (nr × nbt), normalisée ligne par ligne dans la métrique H⁻¹ : S a une diagonale unité, le rang se lit sur ses
        // valeurs propres quelle que soit l'unité des équations (m ou rad)
        let mut gr = mat_mul(&gmat, &bm, nr, d, nbt);
        let grh = mat_mul(&gr, &hi, nr, nbt, nbt);
        for i in 0..nr {
            let sii: f64 = (0..nbt).map(|q| grh[i * nbt + q] * gr[i * nbt + q]).sum();
            let f = if sii > 0.0 { 1.0 / sii.sqrt() } else { 0.0 };
            for q in 0..nbt {
                gr[i * nbt + q] *= f;
            }
            gvec[i] *= f;
            let r0 = &mut rows[i].1;
            for q in 0..3 {
                r0.ga[q] *= f;
                r0.gb[q] *= f;
            }
            r0.c *= f;
        }
        let grh = mat_mul(&gr, &hi, nr, nbt, nbt);
        let s = mat_mul(&grh, &transpose(&gr, nr, nbt), nr, nbt, nr);
        let (sp_inv, _rank) = sym_pinv(&s, nr, 1e-10);
        // T = S⁺ G_r H⁻¹ Bᵀ (nr × d) ; μ0 = S⁺ g − T b
        let tm = mat_mul(&sp_inv, &mat_mul(&grh, &bt, nr, nbt, d), nr, nr, d);
        let spg = mat_vec(&sp_inv, nr, nr, &gvec);
        let tb = mat_vec(&tm, nr, d, &b);
        mu0 = (0..nr).map(|i| spg[i] - tb[i]).collect();
        // B H⁻¹ G_rᵀ (d × nr)
        let bhg = mat_mul(&bhi, &transpose(&gr, nr, nbt), d, nbt, nr);
        // W −= B H⁻¹ G_rᵀ T ; v0 += B H⁻¹ G_rᵀ μ0
        let corr = mat_mul(&bhg, &tm, d, nr, d);
        for i in 0..d * d {
            w[i] -= corr[i];
        }
        let add = mat_vec(&bhg, d, nr, &mu0);
        for i in 0..d {
            v0[i] += add[i];
        }
        // (W est symétrique au regard de l'arrondi : on le rend exactement symétrique)
        for i in 0..d {
            for q in i + 1..d {
                let a = 0.5 * (w[i * d + q] + w[q * d + i]);
                w[i * d + q] = a;
                w[q * d + i] = a;
            }
        }
        t = tm;
    }
    LinkGroup { members: members.to_vec(), cis: vec![], w, v0, mu0, t, rows, springs: sp }
}

/// Écart aux liaisons d'un groupe (le plus grand, en m pour les équations de position, en rad × `len` pour celles d'angle).
pub(crate) fn constraint_error(bodies: &[RigidBody], joints: &[Joint], members: &[usize], len: f64) -> f64 {
    let mut e = 0.0f64;
    for j in joints {
        if !j.ends().iter().any(|k| k.is_some_and(|k| members.contains(&k))) {
            continue;
        }
        for r in j.rows(bodies) {
            e = e.max(r.c.abs() * if r.angular { len } else { 1.0 });
        }
    }
    e
}

/// Ramène les corps d'un groupe sur leurs liaisons : Gauss–Newton, δy = −H⁻¹ G_rᵀ S⁺ C (H = Bᵀ M B : la plus petite correction
/// pour l'énergie cinétique, dans les mouvements permis de chaque corps), au plus `iters` fois ou jusqu'à `tol` (m ; les angles
/// comptent fois `len`). `mass` : (m, m, I) de chaque membre. Retourne l'écart final.
pub(crate) fn project_positions(
    bodies: &mut [RigidBody],
    joints: &[Joint],
    members: &[usize],
    mass: &[[f64; 3]],
    len: f64,
    tol: f64,
    iters: usize,
) -> f64 {
    let nm = members.len();
    let d = 3 * nm;
    let slot = |k: Option<usize>| -> Option<usize> { k.and_then(|k| members.iter().position(|&m| m == k)) };
    for _ in 0..iters {
        if constraint_error(bodies, joints, members, len) <= tol {
            break;
        }
        let basis: Vec<Vec<[f64; 3]>> = members.iter().map(|&k| bodies[k].motion_basis()).collect();
        let nbt: usize = basis.iter().map(|b| b.len()).sum();
        if nbt == 0 {
            break;
        }
        let mut bm = vec![0.0; d * nbt];
        let mut col = 0;
        for (m, bs) in basis.iter().enumerate() {
            for e in bs {
                for r in 0..3 {
                    bm[(3 * m + r) * nbt + col] = e[r];
                }
                col += 1;
            }
        }
        let mut gmat = vec![];
        let mut cvec = vec![];
        for j in joints {
            let (sa, sb) = (slot(j.a), slot(Some(j.b)));
            if sa.is_none() && sb.is_none() {
                continue;
            }
            for row in j.rows(bodies) {
                let mut g = vec![0.0; d];
                if let Some(m) = sa {
                    g[3 * m..3 * m + 3].copy_from_slice(&row.ga);
                }
                if let Some(m) = sb {
                    g[3 * m..3 * m + 3].copy_from_slice(&row.gb);
                }
                gmat.extend_from_slice(&g);
                cvec.push(row.c);
            }
        }
        let nr = cvec.len();
        if nr == 0 {
            break;
        }
        // H = Bᵀ M B (diagonale par membre)
        let mut mfull = vec![0.0; d * d];
        for m in 0..nm {
            for r in 0..3 {
                mfull[(3 * m + r) * d + 3 * m + r] = mass[m][r];
            }
        }
        let bt = transpose(&bm, d, nbt);
        let h = mat_mul(&bt, &mat_mul(&mfull, &bm, d, d, nbt), nbt, d, nbt);
        let Some(hi) = spd_inverse(&h, nbt) else { break };
        let mut gr = mat_mul(&gmat, &bm, nr, d, nbt);
        let grh = mat_mul(&gr, &hi, nr, nbt, nbt);
        for i in 0..nr {
            let sii: f64 = (0..nbt).map(|q| grh[i * nbt + q] * gr[i * nbt + q]).sum();
            let f = if sii > 0.0 { 1.0 / sii.sqrt() } else { 0.0 };
            for q in 0..nbt {
                gr[i * nbt + q] *= f;
            }
            cvec[i] *= f;
        }
        let grh = mat_mul(&gr, &hi, nr, nbt, nbt);
        let s = mat_mul(&grh, &transpose(&gr, nr, nbt), nr, nbt, nr);
        let (sp_inv, _) = sym_pinv(&s, nr, 1e-10);
        let lam = mat_vec(&sp_inv, nr, nr, &cvec);
        // δy = −H⁻¹ G_rᵀ λ = −(G_r H⁻¹)ᵀ λ
        let dy: Vec<f64> = (0..nbt).map(|q| -(0..nr).map(|i| grh[i * nbt + q] * lam[i]).sum::<f64>()).collect();
        let dxv = mat_vec(&bm, d, nbt, &dy);
        for (m, &k) in members.iter().enumerate() {
            bodies[k].displace(dxv[3 * m], dxv[3 * m + 1], dxv[3 * m + 2]);
        }
    }
    constraint_error(bodies, joints, members, len)
}

impl MultiphaseSim {
    /// liaisons ou ressorts présents
    pub(crate) fn has_links(&self) -> bool {
        !self.joints.is_empty() || !self.springs.is_empty()
    }

    /// les corps k et l sont-ils reliés par une liaison ? (leurs contacts sont ignorés : ils se recouvrent à l'articulation ; une
    /// liaison rompue les rend à leurs contacts)
    pub(crate) fn joined(&self, k: usize, l: usize) -> bool {
        self.joints.iter().any(|j| !j.broken && ((j.a == Some(k) && j.b == l) || (j.a == Some(l) && j.b == k)))
    }

    /// masse et moment d'inertie autour du centre de masse (m, m, I) du corps k, par m de profondeur
    pub(crate) fn body_mass3(&self, k: usize) -> [f64; 3] {
        let b = &self.bodies[k];
        let rho = b.density(self.reg.solids[b.material].rho);
        let m = rho * b.shape.area();
        [m, m, rho * b.shape.polar_moment()]
    }

    /// Groupes de corps reliés pour la projection de ce pas : chaque membre y apporte K et b (`BodyCoupling::kmat`, `rhs`) et y est
    /// marqué (`BodyCoupling::group`). Vide sans liaison ni ressort.
    pub(crate) fn link_couplings(&self, couplings: &mut [BodyCoupling], dt: f64) -> Vec<LinkGroup> {
        if !self.has_links() {
            return vec![];
        }
        let groups = link_groups(&self.bodies, &self.joints, &self.springs);
        let mut ci_of = vec![usize::MAX; self.bodies.len()];
        for (ci, c) in couplings.iter().enumerate() {
            ci_of[c.body] = ci;
        }
        let mut out = Vec::with_capacity(groups.len());
        for (gi, members) in groups.iter().enumerate() {
            let terms: Vec<MemberTerms> = members
                .iter()
                .map(|&k| {
                    let c = &couplings[ci_of[k]];
                    MemberTerms { k: c.kmat, b: c.rhs, basis: self.bodies[k].motion_basis() }
                })
                .collect();
            let mut g = assemble_group(&self.bodies, members, &terms, &self.joints, &self.springs, dt);
            g.cis = members.iter().map(|&k| ci_of[k]).collect();
            for &ci in &g.cis {
                couplings[ci].group = Some(gi);
            }
            out.push(g);
        }
        out
    }

    /// Fin de la projection, les corps libres à leur vitesse de fin de pas : force de chaque liaison (impulsion μ du pas / dt) et
    /// tension de chaque ressort (amortisseur à la vitesse obtenue). Retourne la force des liens sur chaque corps (N/m, couple N).
    /// `p` : pression de fin de projection.
    pub(crate) fn finish_links(&mut self, groups: &[LinkGroup], couplings: &[BodyCoupling], p: &[f64], dt: f64) -> Vec<[f64; 3]> {
        let mut out = vec![[0.0; 3]; self.bodies.len()];
        for j in &mut self.joints {
            j.reaction = [0.0; 3];
        }
        // effort de l'équation de frottement collé de chaque liaison (sa dernière équation ; couple en N ou force en N/m)
        let mut stick_force = vec![0.0; self.joints.len()];
        if dt > 0.0 {
            for g in groups {
                let s: Vec<f64> = g.cis.iter().flat_map(|&ci| couplings[ci].jtp(p)).collect();
                let mu = g.multipliers(&s, dt);
                for (i, (ji, row)) in g.rows.iter().enumerate() {
                    let f = mu[i] / dt;
                    let last = g.rows.get(i + 1).is_none_or(|(jn, _)| jn != ji);
                    if last && self.joints[*ji].sticks() {
                        // (ligne normalisée : l'effort le long de la coordonnée est f × sa composante sur B)
                        let gq = if self.joints[*ji].drives_rotation() { row.gb[2] } else { row.gb[0].hypot(row.gb[1]) };
                        stick_force[*ji] = f * gq;
                    }
                    let j = &mut self.joints[*ji];
                    for r in 0..3 {
                        j.reaction[r] += row.gb[r] * f;
                        out[j.b][r] += row.gb[r] * f;
                    }
                    if let Some(a) = j.a {
                        for r in 0..3 {
                            out[a][r] += row.ga[r] * f;
                        }
                    }
                }
            }
        }
        let vel = |bodies: &[RigidBody], k: Option<usize>| -> [f64; 3] {
            k.map(|k| [bodies[k].vel[0], bodies[k].vel[1], bodies[k].omega]).unwrap_or([0.0; 3])
        };
        // commandes des liaisons (couple, frottement, butées) : l'effort appliqué, l'amortissement à la vitesse de fin de pas (les
        // butées et le frottement avec la masse effective et la vitesse de fin de pas : un relevé, à peu près l'effort de
        // `assemble_group`) ; moteurs : leur cible avance de ω dt ; rupture au-delà de la force permise
        let masses: Vec<[f64; 3]> = (0..self.bodies.len()).map(|k| self.body_mass3(k)).collect();
        let bodies = &self.bodies;
        let mass = |k: usize| bodies[k].is_free().then(|| (masses[k][0], masses[k][2]));
        for (ji, j) in self.joints.iter_mut().enumerate() {
            if j.broken {
                continue;
            }
            let (ja, jb) = (j.a, j.b);
            let (va, vb) = (vel(bodies, ja), vel(bodies, Some(jb)));
            for (row, t0, c) in j.drive_lines(bodies, &mass, dt) {
                let rate: f64 = (0..3).map(|r| row.ga[r] * va[r] + row.gb[r] * vb[r]).sum();
                let f = t0 + c * rate;
                for r in 0..3 {
                    j.reaction[r] -= f * row.gb[r];
                    out[jb][r] -= f * row.gb[r];
                }
                if let Some(a) = ja {
                    for r in 0..3 {
                        out[a][r] -= f * row.ga[r];
                    }
                }
            }
            // frottement : collé, il décolle si l'effort qui le tient dépasse f ; glissant, il se recolle quand la vitesse relative
            // change de signe ou s'annule
            if j.friction > 0.0 && j.motor.is_none() {
                if j.stuck {
                    // (l'effort qui la tient s'oppose à la charge : elle glissera dans l'autre sens)
                    if stick_force[ji].abs() > j.friction {
                        j.stuck = false;
                        j.slip_sign = -stick_force[ji].signum();
                    }
                } else if let Some(rate) = j.coord_rate(bodies) {
                    if rate * j.slip_sign <= 0.0 {
                        j.stuck = true;
                        j.stick_at = j.coord_now(bodies).unwrap_or(j.stick_at);
                    }
                }
            }
            // butées : la pulsation du choc, prise à son premier pas, tenue jusqu'à sa fin
            if let Some((pen, _, _)) = j.stop_state(bodies) {
                if pen == 0.0 {
                    j.stop_w2 = 0.0;
                } else if j.stop_w2 == 0.0 && dt > 0.0 {
                    j.stop_w2 = (2.0 * std::f64::consts::PI / (STOP_STEPS * dt)).powi(2);
                }
            }
            if j.reaction[0].hypot(j.reaction[1]) > j.strength {
                j.broken = true;
            }
        }
        let lines: Vec<(f64, f64, Row)> = self
            .springs
            .iter()
            .map(|s| {
                let (row, t0, c) = s.line(&self.bodies);
                let (va, vb) = (vel(&self.bodies, s.a), vel(&self.bodies, Some(s.b)));
                let rate: f64 = (0..3).map(|r| row.ga[r] * va[r] + row.gb[r] * vb[r]).sum();
                (t0 + c * rate, row.c, row)
            })
            .collect();
        for (s, (t, ext, row)) in self.springs.iter_mut().zip(lines) {
            s.tension = t;
            s.extent = ext;
            for r in 0..3 {
                out[s.b][r] -= t * row.gb[r];
            }
            if let Some(a) = s.a {
                for r in 0..3 {
                    out[a][r] -= t * row.ga[r];
                }
            }
        }
        out
    }

    /// Ramène les corps de chaque groupe sur leurs liaisons après leur pas (`project_positions` : écart à 1e-9 maille)
    pub(crate) fn project_links(&mut self) {
        if self.joints.is_empty() {
            return;
        }
        let tol = 1e-9 * self.dx;
        for members in link_groups(&self.bodies, &self.joints, &self.springs) {
            if !self.joints.iter().any(|j| j.ends().iter().any(|e| e.is_some_and(|k| members.contains(&k)))) {
                continue;
            }
            let mass: Vec<[f64; 3]> = members.iter().map(|&k| self.body_mass3(k)).collect();
            let len = members.iter().map(|&k| self.bodies[k].shape.radius()).fold(self.dx, f64::max);
            project_positions(&mut self.bodies, &self.joints, &members, &mass, len, tol, 10);
        }
    }

    /// Borne du pas des ressorts : au moins `spring_steps` pas par période (`SPRING_STEPS` par défaut), ω² = k Σ g·M⁻¹ g sur les
    /// extrémités libres (sans les liaisons ni la masse ajoutée, qui allongent la période : borne prudente). Infini sans ressort.
    pub(crate) fn spring_dt_bound(&self) -> f64 {
        let mut bound = f64::INFINITY;
        // butées des liaisons : un choc en cours reste résolu (le pas de son début) ; à l'approche, le pas ne fait pas entrer dans
        // la butée de plus de 0.01 rad (angle) ou d'un quart de maille (course)
        for j in &self.joints {
            if let Some((_, rate, gap)) = j.stop_state(&self.bodies) {
                if j.stop_w2 > 0.0 {
                    bound = bound.min(2.0 * std::f64::consts::PI / (STOP_STEPS * j.stop_w2.sqrt()));
                }
                let margin = if j.limits.is_some_and(|l| l.travel) { 0.25 * self.dx } else { 0.01 };
                if rate != 0.0 && gap.is_finite() {
                    bound = bound.min((gap + margin) / rate.abs());
                }
            }
        }
        for s in &self.springs {
            let (row, _, _) = s.line(&self.bodies);
            let mut inv = 0.0;
            for (k, g) in [(s.a, row.ga), (Some(s.b), row.gb)] {
                if let Some(k) = k.filter(|&k| k < self.bodies.len() && self.bodies[k].is_free()) {
                    let [m, _, i] = self.body_mass3(k);
                    if m > 0.0 {
                        inv += (g[0] * g[0] + g[1] * g[1]) / m;
                    }
                    if i > 0.0 {
                        inv += g[2] * g[2] / i;
                    }
                }
            }
            let w2 = s.stiffness() * inv;
            if w2 > 0.0 {
                bound = bound.min(2.0 * std::f64::consts::PI / (self.spring_steps * w2.sqrt()));
            }
        }
        bound
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_inverses_are_exact_on_small_matrices() {
        // SPD 3 × 3
        let a = [4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0];
        let inv = spd_inverse(&a, 3).unwrap();
        let id = mat_mul(&a, &inv, 3, 3, 3);
        for i in 0..3 {
            for j in 0..3 {
                assert!((id[i * 3 + j] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-14);
            }
        }
        // pseudo-inverse d'une matrice de rang 1 (deux lignes égales) : A A⁺ A = A
        let s = [1.0, 1.0, 1.0, 1.0];
        let (p, rank) = sym_pinv(&s, 2, 1e-10);
        assert_eq!(rank, 1);
        let r = mat_mul(&mat_mul(&s, &p, 2, 2, 2), &s, 2, 2, 2);
        for i in 0..4 {
            assert!((r[i] - s[i]).abs() < 1e-14);
        }
    }
}

#[cfg(test)]
mod physics {
    use super::*;
    use std::f64::consts::PI;

    /// scène construite par un protocole (conditions initiales : départ + actions avant le premier « simuler »)
    fn scene(text: &str) -> MultiphaseSim {
        let p = crate::simulation::multi::mp_script::parse_all(text).unwrap_or_else(|e| panic!("{e:?}")).remove(0);
        crate::simulation::multi::mp_experiment::initial_state(&p, std::path::Path::new(".")).unwrap_or_else(|e| panic!("{e}")).0
    }

    fn joint(kind: JointKind, a: Option<usize>, b: usize, anchor_a: [f64; 2], anchor_b: [f64; 2]) -> Joint {
        Joint::new(String::new(), kind, a, b, anchor_a, anchor_b)
    }

    /// instants où f passe de > 0 à ≤ 0 (interpolés), pendant `t_end`
    fn crossings(s: &mut MultiphaseSim, t_end: f64, f: &dyn Fn(&MultiphaseSim) -> f64, each: &mut dyn FnMut(&MultiphaseSim)) -> Vec<f64> {
        let mut out = vec![];
        let mut prev = (s.time, f(s));
        while s.time < t_end && !s.diverged {
            s.step();
            each(s);
            let a = f(s);
            if prev.1 > 0.0 && a <= 0.0 {
                out.push(prev.0 + (s.time - prev.0) * prev.1 / (prev.1 - a));
            }
            prev = (s.time, a);
        }
        assert!(!s.diverged && s.state_is_sane(), "état invalide à t = {}", s.time);
        out
    }

    fn period(c: &[f64]) -> f64 {
        assert!(c.len() >= 3, "{c:?}");
        (c[c.len() - 1] - c[0]) / (c.len() - 1) as f64
    }

    /// Double pendule idéal (deux masses égales, tiges sans masse de longueur l) lâché au repos à (θ1, θ2) : période des passages
    /// de la première masse à la verticale, équations exactes intégrées en RK4 (pas de T/20000)
    fn ideal_double_pendulum_period(l: f64, g: f64, th: [f64; 2], t_end: f64) -> f64 {
        let f = |y: [f64; 4]| -> [f64; 4] {
            let (t1, t2, w1, w2) = (y[0], y[1], y[2], y[3]);
            let d = t1 - t2;
            let den = l * (3.0 - (2.0 * d).cos());
            let a1 = (-3.0 * g * t1.sin() - g * (t1 - 2.0 * t2).sin() - 2.0 * d.sin() * l * (w2 * w2 + w1 * w1 * d.cos())) / den;
            let a2 = 2.0 * d.sin() * (2.0 * l * w1 * w1 + 2.0 * g * t1.cos() + l * w2 * w2 * d.cos()) / den;
            [w1, w2, a1, a2]
        };
        let h = 2.0 * PI * (l / g).sqrt() / 20000.0;
        let (mut y, mut t, mut prev) = ([th[0], th[1], 0.0, 0.0], 0.0, (0.0, th[0].sin()));
        let mut cr = vec![];
        while t < t_end {
            let k1 = f(y);
            let k2 = f(std::array::from_fn(|i| y[i] + 0.5 * h * k1[i]));
            let k3 = f(std::array::from_fn(|i| y[i] + 0.5 * h * k2[i]));
            let k4 = f(std::array::from_fn(|i| y[i] + h * k3[i]));
            y = std::array::from_fn(|i| y[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
            t += h;
            let x = y[0].sin();
            if prev.1 > 0.0 && x <= 0.0 {
                cr.push(prev.0 + h * prev.1 / (prev.1 - x));
            }
            prev = (t, x);
        }
        period(&cr)
    }

    /// Disque d'acier au bout d'une tige sans masse attachée à son centre : la tige ne le fait pas tourner, la période est celle du
    /// point matériel, 2π √(l/g) (1 + θ0²/16) — et non celle du pendule pesant de `a_pendulum_on_a_pivot_swings_…`
    #[test]
    fn a_disc_on_a_massless_rod_swings_like_a_point_mass() {
        let (l, th0) = (0.1f64, 10f64.to_radians());
        let q = [0.3, 0.4];
        let c = [q[0] + l * th0.sin(), q[1] - l * th0.cos()];
        let mut s = scene(&format!(
            "départ scénario \"cuve vide\" grille 60 x 50 maille 1 cm\ncorps disque ({}, {}) rayon 1 cm \"acier\" libre\n",
            c[0], c[1]
        ));
        s.joints.push(joint(JointKind::Rod { length: l }, None, 0, q, [0.0, 0.0]));
        let t0 = 2.0 * PI * (l / 9.81).sqrt() * (1.0 + th0 * th0 / 16.0);
        let (mut gap, mut amp) = (0.0f64, 0.0f64);
        let cr = crossings(&mut s, 2.0, &|s| s.bodies[0].pos[0] - q[0], &mut |s| {
            let b = &s.bodies[0];
            gap = gap.max(((b.pos[0] - q[0]).hypot(b.pos[1] - q[1]) - l).abs());
            // amplitude de la dernière seconde
            if s.time > 1.0 {
                amp = amp.max((b.pos[0] - q[0]).abs());
            }
        });
        let t = period(&cr);
        let b = &s.bodies[0];
        eprintln!(
            "disque sur une tige : période {t:.4} s (point matériel {t0:.4}), écart à la tige {gap:.1e} m, rotation {:.1e} rad/s, tension {:.3} N/m (m g {:.3}) ; {} pas",
            b.omega,
            s.joints[0].reaction[0].hypot(s.joints[0].reaction[1]),
            s.body_mass(0) * 9.81,
            s.step_count
        );
        let amp = (amp / l).asin() / th0;
        eprintln!("  amplitude de la dernière seconde : {amp:.5} de celle du départ");
        assert!((t / t0 - 1.0).abs() < 0.01, "période {t} au lieu de {t0}");
        assert!(gap < 1e-9, "la tige s'allonge : {gap}");
        assert!(amp > 0.995 && amp < 1.0005, "amplitude ×{amp}");
        assert!(b.omega.abs() < 1e-3, "le disque tourne : {}", b.omega);
    }

    /// Double pendule (deux disques égaux sur deux tiges sans masse égales) lâché sur chacun de ses modes propres :
    /// ω² = (2 ∓ √2) g/l, amplitudes θ2/θ1 = ±√2 (petites oscillations, Landau & Lifchitz § 23). À 4° (5.7° et 9.7° d'écart
    /// entre les tiges pour le mode rapide), la période du mode rapide est déjà 0.90 % plus longue (non-linéarité) : la référence
    /// est le double pendule idéal intégré exactement. Au pas de 10 ms, le saute-mouton la raccourcit de (ω h)²/24 = 0.14 % ; aux
    /// petits pas, la simulation s'en écarte de +0.01 % (air) — `double_pendulum_step_order_diag`
    #[test]
    fn a_double_pendulum_swings_on_its_two_normal_modes() {
        let (l, a) = (0.1f64, 4f64.to_radians());
        let q = [0.3, 0.45];
        for (sign, name) in [(1.0f64, "lent"), (-1.0, "rapide")] {
            let (t1, t2) = (a, sign * 2f64.sqrt() * a);
            let p1 = [q[0] + l * t1.sin(), q[1] - l * t1.cos()];
            let p2 = [p1[0] + l * t2.sin(), p1[1] - l * t2.cos()];
            let mut s = scene(&format!(
                "départ scénario \"cuve vide\" grille 60 x 50 maille 1 cm\n\
                 corps disque ({}, {}) rayon 1 cm \"acier\" libre\ncorps disque ({}, {}) rayon 1 cm \"acier\" libre\n",
                p1[0], p1[1], p2[0], p2[1]
            ));
            s.joints.push(joint(JointKind::Rod { length: l }, None, 0, q, [0.0, 0.0]));
            s.joints.push(joint(JointKind::Rod { length: l }, Some(0), 1, [0.0, 0.0], [0.0, 0.0]));
            let w2 = (2.0 - sign * 2f64.sqrt()) * 9.81 / l;
            let t_lin = 2.0 * PI / w2.sqrt();
            let t0 = ideal_double_pendulum_period(l, 9.81, [t1, t2], 6.0 * t_lin);
            let mut ratio = (f64::MAX, f64::MIN);
            let cr = crossings(&mut s, 6.0 * t_lin, &|s| s.bodies[0].pos[0] - q[0], &mut |s| {
                let (b1, b2) = (&s.bodies[0], &s.bodies[1]);
                let th1 = (b1.pos[0] - q[0]).atan2(q[1] - b1.pos[1]);
                let th2 = (b2.pos[0] - b1.pos[0]).atan2(b1.pos[1] - b2.pos[1]);
                if th1.abs() > 0.5 * a {
                    let r = th2 / th1;
                    ratio = (ratio.0.min(r), ratio.1.max(r));
                }
            });
            let t = period(&cr);
            eprintln!(
                "double pendule, mode {name} : période {t:.4} s (double pendule idéal {t0:.4}, linéaire {t_lin:.4}), θ2/θ1 dans [{:.3}, {:.3}] (attendu {:+.3}) ; {} pas",
                ratio.0,
                ratio.1,
                sign * 2f64.sqrt(),
                s.step_count
            );
            assert!((t / t0 - 1.0).abs() < 3e-3, "mode {name} : période {t} au lieu de {t0}");
            assert!((ratio.0 / (sign * 2f64.sqrt()) - 1.0).abs() < 0.05 && (ratio.1 / (sign * 2f64.sqrt()) - 1.0).abs() < 0.05, "mode {name} : θ2/θ1 {ratio:?}");
        }
    }

    /// Masse au bout d'un ressort vertical, dans l'air puis dans l'eau : période 2π √((m + m_a)/k), m_a = C_a ρ π r² la masse
    /// ajoutée d'un cylindre (C_a = 1, Lamb § 92), implicite dans la projection : le ressort passe par la résolution des groupes
    /// (mp_links.rs), et donne la période d'une force de loi au chiffre près
    #[test]
    fn a_mass_on_a_spring_oscillates_with_its_added_mass() {
        let r = 0.015f64;
        let q = [0.15, 0.28];
        let mut periods = vec![];
        for water in [false, true] {
            let fill = if water { "remplir partout avec \"eau\"\nbord haut mur\n" } else { "" };
            let mk = |y: f64| {
                let mut s = scene(&format!(
                    "départ scénario \"cuve vide\" grille 60 x 60 maille 5 mm\n{fill}corps disque ({}, {y}) rayon {} cm \"acier\" libre bloqué x et rotation\n",
                    q[0],
                    100.0 * r
                ));
                s.surface_tension = false;
                s
            };
            let s0 = mk(0.15);
            let m = s0.body_mass(0);
            let rho_f = s0.rho_mix[s0.idx(5, 5)];
            let ma = rho_f * PI * r * r;
            let k = m * (2.0 * PI / 0.25).powi(2);
            // équilibre : k (L − l0) = (m − ρ_f π r²) g ; départ 5 mm au-dessous
            let l0 = 0.1;
            let ext = (m - ma) * 9.81 / k;
            let y_eq = q[1] - l0 - ext;
            let mut s = mk(y_eq - 0.005);
            s.springs.push(Spring {
                name: String::new(),
                kind: SpringKind::Linear { k, l0, c: 0.0, rope: false },
                a: None,
                b: 0,
                anchor_a: q,
                anchor_b: [0.0, 0.0],
                tension: 0.0,
                extent: 0.0,
            });
            let t0 = 2.0 * PI * ((m + ma) / k).sqrt();
            let cr = crossings(&mut s, 5.0 * t0, &|s| s.bodies[0].pos[1] - y_eq, &mut |_| {});
            let t = period(&cr);
            eprintln!(
                "masse sur un ressort, {} : période {t:.4} s (attendue {t0:.4} avec la masse ajoutée, {:.4} sans) ; {} pas",
                if water { "eau" } else { "air" },
                2.0 * PI * (m / k).sqrt(),
                s.step_count
            );
            // masse ajoutée apparente : 0.88 à 6 mailles par diamètre, 0.98 à 12 (`spring_in_water_diag`)
            let ca = ((t / (2.0 * PI)).powi(2) * k - m) / (rho_f * PI * r * r);
            if water {
                assert!((0.8..1.05).contains(&ca), "masse ajoutée apparente {ca} (période {t} au lieu de {t0})");
            } else {
                assert!((t / t0 - 1.0).abs() < 0.002, "période {t} au lieu de {t0}");
            }
            periods.push(t);
        }
    }
    /// énergie de pesanteur des corps, par m de profondeur
    fn pot_energy(s: &MultiphaseSim) -> f64 {
        (0..s.bodies.len()).map(|k| -s.body_mass3(k)[0] * s.gravity[1] * s.bodies[k].pos[1]).sum()
    }

    /// énergie mécanique des corps (cinétique + pesanteur), par m de profondeur
    fn mech_energy(s: &MultiphaseSim) -> f64 {
        let g = -s.gravity[1];
        (0..s.bodies.len())
            .map(|k| {
                let b = &s.bodies[k];
                let [m, _, i] = s.body_mass3(k);
                0.5 * m * (b.vel[0] * b.vel[0] + b.vel[1] * b.vel[1]) + 0.5 * i * b.omega * b.omega + m * g * b.pos[1]
            })
            .sum()
    }

    /// diagnostic : travail de l'air sur un quadrilatère articulé, barres jointives (elles se recouvrent aux articulations) ou
    /// raccourcies de `gap` à chaque bout (ancrages hors des barres), et sur un bras seul en articulation au décor ou sur son pivot
    #[test]
    #[ignore]
    fn four_bar_air_work_diag() {
        for (gap, thick, cell) in [(0.0f64, 0.008f64, 1.0f64), (0.015, 0.008, 1.0), (0.0, 0.02, 1.0), (0.0, 0.008, 0.5)] {
            let (o1, o2) = ([0.15f64, 0.25], [0.35f64, 0.25]);
            let (l1, l2, l3) = (0.07f64, 0.22, 0.1);
            let phi = 60f64.to_radians();
            let a = [o1[0] + l1 * phi.cos(), o1[1] + l1 * phi.sin()];
            let d = ((o2[0] - a[0]).powi(2) + (o2[1] - a[1]).powi(2)).sqrt();
            let x = (d * d + l2 * l2 - l3 * l3) / (2.0 * d);
            let h = (l2 * l2 - x * x).sqrt();
            let e = [(o2[0] - a[0]) / d, (o2[1] - a[1]) / d];
            let b = [a[0] + x * e[0] - h * e[1], a[1] + x * e[1] + h * e[0]];
            let bar = |p: [f64; 2], q: [f64; 2]| {
                let (m, l, ang) = ([0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])], (q[0] - p[0]).hypot(q[1] - p[1]), (q[1] - p[1]).atan2(q[0] - p[0]));
                let l = l - 2.0 * gap;
                format!("corps rect ({}, {}) ({}, {}) \"acier\" angle {} libre\n", m[0] - 0.5 * l, m[1] - 0.5 * thick, m[0] + 0.5 * l, m[1] + 0.5 * thick, ang.to_degrees())
            };
            let n = (50.0 / cell) as usize;
            let mut s = scene(&format!("départ scénario \"cuve vide\" grille {n} x {n} maille {cell} cm\n{}{}{}", bar(o1, a), bar(a, b), bar(b, o2)));
            let (h1, h2, h3) = (0.5 * l1, 0.5 * l2, 0.5 * l3);
            s.joints.push(joint(JointKind::Pivot, None, 0, o1, [-h1, 0.0]));
            s.joints.push(joint(JointKind::Pivot, Some(0), 1, [h1, 0.0], [-h2, 0.0]));
            s.joints.push(joint(JointKind::Pivot, Some(1), 2, [h2, 0.0], [-h3, 0.0]));
            s.joints.push(joint(JointKind::Pivot, None, 2, o2, [h3, 0.0]));
            let e0 = mech_energy(&s);
            let (mut low, mut work, mut w_prev) = (e0, 0.0f64, 0.0f64);
            let mut line = String::new();
            while s.time < 2.0 && !s.diverged {
                let v0: Vec<[f64; 3]> = s.bodies.iter().map(|b| [b.vel[0], b.vel[1], b.omega]).collect();
                let dt = s.step();
                for k in 0..3 {
                    let (b, f) = (&s.bodies[k], s.body_force[k]);
                    let v = [b.vel[0], b.vel[1], b.omega];
                    work += dt * (0..3).map(|r| f[r] * 0.5 * (v0[k][r] + v[r])).sum::<f64>();
                }
                low = low.min(mech_energy(&s));
                let w = s.bodies[0].omega;
                if w_prev != 0.0 && w * w_prev < 0.0 {
                    line += &format!(" t {:.3} : E−E0 {:+.4} air {:+.4} ;", s.time, mech_energy(&s) - e0, work);
                }
                w_prev = w;
            }
            eprintln!("quadrilatère, barres de {thick} m raccourcies de {gap} m, maille {cell} cm : énergie qui oscille {:.3} J/m ;{line} {} pas", e0 - low, s.step_count);
        }
        // bras seul de 12 × 1 cm lâché à 40° : articulation au décor, puis pivot du corps
        for native in [false, true] {
            let (l, w, t0) = (0.12, 0.01, 40f64.to_radians());
            let q = [0.2, 0.25];
            let c = [q[0] + 0.5 * l * t0.sin(), q[1] - 0.5 * l * t0.cos()];
            let piv = if native { format!(" pivot ({}, {})", q[0], q[1]) } else { String::new() };
            let mut s = scene(&format!(
                "départ scénario \"cuve vide\" grille 40 x 30 maille 1 cm\ncorps rect ({}, {}) ({}, {}) \"acier\" angle 40 libre{piv}\n",
                c[0] - 0.5 * w,
                c[1] - 0.5 * l,
                c[0] + 0.5 * w,
                c[1] + 0.5 * l
            ));
            if !native {
                s.joints.push(joint(JointKind::Pivot, None, 0, q, [0.0, 0.5 * l]));
            }
            let e0 = mech_energy(&s);
            let (mut work, mut w_prev) = (0.0f64, 0.0f64);
            let mut line = String::new();
            while s.time < 1.2 && !s.diverged {
                let v0 = [s.bodies[0].vel[0], s.bodies[0].vel[1], s.bodies[0].omega];
                let dt = s.step();
                let (b, f) = (&s.bodies[0], s.body_force[0]);
                let v = [b.vel[0], b.vel[1], b.omega];
                work += dt * (0..3).map(|r| f[r] * 0.5 * (v0[r] + v[r])).sum::<f64>();
                if w_prev != 0.0 && b.omega * w_prev < 0.0 {
                    line += &format!(" {:+.2}° E−E0 {:+.5} air {:+.5} ;", (b.pos[0] - q[0]).atan2(q[1] - b.pos[1]).to_degrees(), mech_energy(&s) - e0, work);
                }
                w_prev = b.omega;
            }
            eprintln!("bras seul, {} :{line} {} pas", if native { "pivot du corps" } else { "articulation au décor" }, s.step_count);
        }
    }

    /// diagnostic : bras de 12 × 1 cm fait de deux moitiés soudées (groupe de deux corps), sur une articulation au décor : le
    /// travail de l'air doit être celui du bras d'un seul tenant (`four_bar_air_work_diag`)
    #[test]
    #[ignore]
    fn welded_arm_air_work_diag() {
        let (l, w, t0) = (0.12f64, 0.01, 40f64.to_radians());
        let q = [0.2, 0.25];
        let (sn, cs) = t0.sin_cos();
        // centres des deux moitiés le long du bras (vers le bas depuis le pivot)
        let c1 = [q[0] + 0.25 * l * sn, q[1] - 0.25 * l * cs];
        let c2 = [q[0] + 0.75 * l * sn, q[1] - 0.75 * l * cs];
        let half = |c: [f64; 2]| format!("corps rect ({}, {}) ({}, {}) \"acier\" angle 40 libre\n", c[0] - 0.5 * w, c[1] - 0.25 * l, c[0] + 0.5 * w, c[1] + 0.25 * l);
        let mut s = scene(&format!("départ scénario \"cuve vide\" grille 40 x 30 maille 1 cm\n{}{}", half(c1), half(c2)));
        s.joints.push(joint(JointKind::Pivot, None, 0, q, [0.0, 0.25 * l]));
        let mut j = joint(JointKind::Weld, Some(0), 1, [0.0, -0.25 * l], [0.0, 0.25 * l]);
        j.take_pose(&s.bodies);
        s.joints.push(j);
        let e0 = mech_energy(&s);
        let (mut work, mut w_prev) = (0.0f64, 0.0f64);
        let mut line = String::new();
        while s.time < 1.2 && !s.diverged {
            let v0: Vec<[f64; 3]> = s.bodies.iter().map(|b| [b.vel[0], b.vel[1], b.omega]).collect();
            let dt = s.step();
            for k in 0..2 {
                let (b, f) = (&s.bodies[k], s.body_force[k]);
                let v = [b.vel[0], b.vel[1], b.omega];
                work += dt * (0..3).map(|r| f[r] * 0.5 * (v0[k][r] + v[r])).sum::<f64>();
            }
            let b = &s.bodies[0];
            if w_prev != 0.0 && b.omega * w_prev < 0.0 {
                line += &format!(" {:+.2}° E−E0 {:+.5} air {:+.5} ;", (b.pos[0] - q[0]).atan2(q[1] - b.pos[1]).to_degrees(), mech_energy(&s) - e0, work);
            }
            w_prev = b.omega;
        }
        eprintln!("bras de deux moitiés soudées :{line} {} pas", s.step_count);
    }

    /// diagnostic : période du mode rapide du double pendule selon le pas maximal (ordre du schéma)
    #[test]
    #[ignore]
    fn double_pendulum_step_order_diag() {
        let (l, a) = (0.1f64, 4f64.to_radians());
        let q = [0.3, 0.45];
        let (t1, t2) = (a, -2f64.sqrt() * a);
        let p1 = [q[0] + l * t1.sin(), q[1] - l * t1.cos()];
        let p2 = [p1[0] + l * t2.sin(), p1[1] - l * t2.cos()];
        let t_lin = 2.0 * PI / ((2.0 + 2f64.sqrt()) * 9.81 / l).sqrt();
        let t0 = ideal_double_pendulum_period(l, 9.81, [t1, t2], 6.0 * t_lin);
        for dtm in [1e-2, 5e-3, 2.5e-3, 1.25e-3] {
            let mut s = scene(&format!(
                "départ scénario \"cuve vide\" grille 60 x 50 maille 1 cm\n\
                 corps disque ({}, {}) rayon 1 cm \"acier\" libre\ncorps disque ({}, {}) rayon 1 cm \"acier\" libre\n",
                p1[0], p1[1], p2[0], p2[1]
            ));
            s.dt_max = dtm;
            s.joints.push(joint(JointKind::Rod { length: l }, None, 0, q, [0.0, 0.0]));
            s.joints.push(joint(JointKind::Rod { length: l }, Some(0), 1, [0.0, 0.0], [0.0, 0.0]));
            let cr = crossings(&mut s, 6.0 * t_lin, &|s| s.bodies[0].pos[0] - q[0], &mut |_| {});
            let t = period(&cr);
            eprintln!(
                "double pendule, mode rapide, pas ≤ {dtm:.2e} s : période {t:.5} s, écart au double pendule idéal {:+.3} % ({} pas)",
                100.0 * (t / t0 - 1.0),
                s.step_count
            );
        }
    }

    /// Bras pendu par son bout à un pivot glissant horizontal (sans masse, sans frottement) : aucune force horizontale, son centre
    /// de masse ne descend que verticalement ; aux petits angles, il tourne autour de lui, ω² = m g d / I_G ≈ 6 g / L (bras de
    /// longueur L : d = L/2, I_G = m (L² + w²)/12) — deux fois plus vite que sur un pivot fixe (ω² = 3 g / 2 L). L'amplitude compte
    /// plus que pour un pendule : l'inertie I_G + m d² sin²θ croît vite (+0.8 % de période à 6°) ; la référence est l'équation du
    /// mouvement exacte, (I_G + m d² sin²θ) θ̈ + m d² sin θ cos θ θ̇² + m g d sin θ = 0, intégrée en RK4
    #[test]
    fn an_arm_hanging_from_a_sliding_pivot_swings_about_its_centre_of_mass() {
        let (l, w, t0) = (0.12f64, 0.01, 6f64.to_radians());
        let q = [0.2, 0.25];
        let c = [q[0] + 0.5 * l * t0.sin(), q[1] - 0.5 * l * t0.cos()];
        let mut s = scene(&format!(
            "départ scénario \"cuve vide\" grille 40 x 30 maille 1 cm\ncorps rect ({}, {}) ({}, {}) \"acier\" angle {} libre\n",
            c[0] - 0.5 * w,
            c[1] - 0.5 * l,
            c[0] + 0.5 * w,
            c[1] + 0.5 * l,
            t0.to_degrees()
        ));
        s.joints.push(joint(JointKind::Rail { axis: [1.0, 0.0] }, None, 0, q, [0.0, 0.5 * l]));
        let x0 = s.bodies[0].pos[0];
        let mut drift = 0.0f64;
        let cr = crossings(&mut s, 1.0, &|s| s.bodies[0].angle, &mut |s| drift = drift.max((s.bodies[0].pos[0] - x0).abs()));
        let t = period(&cr);
        // référence : (I + m d² sin²θ) θ̈ = −m d² sin θ cos θ θ̇² − m g d sin θ, par unité de m
        let (d, ig) = (0.5 * l, (l * l + w * w) / 12.0);
        let f = |y: [f64; 2]| [y[1], -(d * d * y[0].sin() * y[0].cos() * y[1] * y[1] + 9.81 * d * y[0].sin()) / (ig + d * d * y[0].sin().powi(2))];
        let (mut y, mut tt, h) = ([t0, 0.0], 0.0, 1e-5);
        let mut zeros = vec![];
        while tt < 1.0 {
            let k1 = f(y);
            let k2 = f([y[0] + 0.5 * h * k1[0], y[1] + 0.5 * h * k1[1]]);
            let k3 = f([y[0] + 0.5 * h * k2[0], y[1] + 0.5 * h * k2[1]]);
            let k4 = f([y[0] + h * k3[0], y[1] + h * k3[1]]);
            let y1 = [y[0] + h / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]), y[1] + h / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])];
            if y[0] > 0.0 && y1[0] <= 0.0 {
                zeros.push(tt + h * y[0] / (y[0] - y1[0]));
            }
            y = y1;
            tt += h;
        }
        let expect = period(&zeros);
        let top = s.bodies[0].pos[1] + 0.5 * l * s.bodies[0].angle.cos();
        let rx = s.joints[0].reaction[0];
        eprintln!(
            "bras sur un pivot glissant : période {t:.4} s (équation exacte {expect:.4}, petits angles {:.4}), centre de masse déplacé de {drift:.1e} m en x, force du pivot en x {rx:.1e} N/m, haut du bras à {:.2e} m de l'axe ; {} pas",
            2.0 * PI * (ig / (9.81 * d)).sqrt(),
            top - q[1],
            s.step_count
        );
        assert!((t / expect - 1.0).abs() < 5e-3, "période {t} au lieu de {expect}");
        // (le centre de masse ne bouge en x que de la force de l'air : 1 % de la course du bout du bras)
        assert!(rx == 0.0 && drift < 0.01 * d * t0, "le pivot glissant pousse en x ({rx} N/m) ; centre de masse déplacé de {drift} m");
        assert!((top - q[1]).abs() < 1e-9, "le haut du bras quitte son axe");
    }

    /// Bloc sur une glissière inclinée de 30° (liaison au décor) : il descend à g sin α, sans tourner ni quitter l'axe
    #[test]
    fn a_block_on_an_inclined_slider_slides_down_at_g_sin_alpha() {
        let al = 30f64.to_radians();
        let c = [0.1, 0.4];
        let mut s = scene(&format!(
            "départ scénario \"cuve vide\" grille 40 x 50 maille 1 cm\ncorps rect ({}, {}) ({}, {}) \"acier\" angle -30 libre\n",
            c[0] - 0.02,
            c[1] - 0.005,
            c[0] + 0.02,
            c[1] + 0.005
        ));
        let mut j = joint(JointKind::Slider { axis: [al.cos(), -al.sin()] }, None, 0, c, [0.0, 0.0]);
        j.take_pose(&s.bodies);
        s.joints.push(j);
        let mut off = 0.0f64;
        while s.time < 0.3 && !s.diverged {
            s.step();
            let b = &s.bodies[0];
            off = off.max(((b.pos[0] - c[0]) * al.sin() + (b.pos[1] - c[1]) * al.cos()).abs());
        }
        assert!(!s.diverged && s.state_is_sane());
        let b = &s.bodies[0];
        let d = (b.pos[0] - c[0]) * al.cos() - (b.pos[1] - c[1]) * al.sin();
        let d0 = 0.5 * 9.81 * al.sin() * s.time * s.time;
        eprintln!(
            "glissière à 30° : {d:.5} m en {:.3} s (g sin α t²/2 = {d0:.5}), hors de l'axe {off:.1e} m, angle {:.4}° ; réaction {:?} N/m ; {} pas",
            s.time,
            b.angle.to_degrees(),
            s.joints[0].reaction,
            s.step_count
        );
        assert!((d / d0 - 1.0).abs() < 0.005, "descente {d} au lieu de {d0}");
        assert!(off < 1e-9 && (b.angle.to_degrees() + 30.0).abs() < 1e-6, "le bloc quitte sa glissière : {off} m, {}°", b.angle.to_degrees());
    }

    /// Quadrilatère articulé (boucle fermée : manivelle, bielle, balancier, deux pivots au décor) lâché sous son poids dans l'air :
    /// les quatre articulations tiennent, l'énergie ne fait que décroître du travail de l'air
    #[test]
    fn a_four_bar_linkage_keeps_its_loop_closed_and_its_energy() {
        let (o1, o2) = ([0.15f64, 0.25], [0.35f64, 0.25]);
        let (l1, l2, l3) = (0.07f64, 0.22, 0.1);
        let phi = 60f64.to_radians();
        let a = [o1[0] + l1 * phi.cos(), o1[1] + l1 * phi.sin()];
        // B : à l2 de A et l3 de O2 (intersection du haut)
        let d = ((o2[0] - a[0]).powi(2) + (o2[1] - a[1]).powi(2)).sqrt();
        let x = (d * d + l2 * l2 - l3 * l3) / (2.0 * d);
        let h = (l2 * l2 - x * x).sqrt();
        let e = [(o2[0] - a[0]) / d, (o2[1] - a[1]) / d];
        let b = [a[0] + x * e[0] - h * e[1], a[1] + x * e[1] + h * e[0]];
        let bar = |p: [f64; 2], q: [f64; 2]| {
            let (m, l, ang) = ([0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])], (q[0] - p[0]).hypot(q[1] - p[1]), (q[1] - p[1]).atan2(q[0] - p[0]));
            format!(
                "corps rect ({}, {}) ({}, {}) \"acier\" angle {} libre\n",
                m[0] - 0.5 * l,
                m[1] - 0.004,
                m[0] + 0.5 * l,
                m[1] + 0.004,
                ang.to_degrees()
            )
        };
        let mut s = scene(&format!("départ scénario \"cuve vide\" grille 50 x 50 maille 1 cm\n{}{}{}", bar(o1, a), bar(a, b), bar(b, o2)));
        let half = |k: usize, s: &MultiphaseSim| {
            let b = &s.bodies[k];
            match &b.shape {
                crate::simulation::multi::mp_bodies::Shape::Rect { w, .. } => 0.5 * w,
                _ => unreachable!(),
            }
        };
        let (h1, h2, h3) = (half(0, &s), half(1, &s), half(2, &s));
        s.joints.push(joint(JointKind::Pivot, None, 0, o1, [-h1, 0.0]));
        s.joints.push(joint(JointKind::Pivot, Some(0), 1, [h1, 0.0], [-h2, 0.0]));
        s.joints.push(joint(JointKind::Pivot, Some(1), 2, [h2, 0.0], [-h3, 0.0]));
        s.joints.push(joint(JointKind::Pivot, None, 2, o2, [h3, 0.0]));
        // Mécanisme à un degré de liberté : aux points de rebroussement de la manivelle, tous les corps sont au repos et l'énergie
        // n'est que celle de la pesanteur. Elle ne change que du travail du fluide W (pression et frottement, Σ dt F·V̄), ~0.6 %
        // de l'énergie qui oscille par demi-période.
        let e0 = mech_energy(&s);
        let (mut worst, mut turns, mut low, mut work) = (0.0f64, vec![(e0, 0.0)], pot_energy(&s), 0.0f64);
        let mut w_prev = 0.0f64;
        while s.time < 2.0 && !s.diverged {
            let v0: Vec<[f64; 3]> = s.bodies.iter().map(|b| [b.vel[0], b.vel[1], b.omega]).collect();
            let dt = s.step();
            // travail du fluide (pression et frottement) pendant le pas, à la vitesse moyenne
            for k in 0..3 {
                let (b, f) = (&s.bodies[k], s.body_force[k]);
                let v = [b.vel[0], b.vel[1], b.omega];
                work += dt * (0..3).map(|r| f[r] * 0.5 * (v0[k][r] + v[r])).sum::<f64>();
            }
            worst = worst.max(constraint_error(&s.bodies, &s.joints, &[0, 1, 2], 0.1));
            let w = s.bodies[0].omega;
            low = low.min(pot_energy(&s));
            if w_prev != 0.0 && w * w_prev < 0.0 {
                turns.push((mech_energy(&s), work));
            }
            w_prev = w;
        }
        assert!(!s.diverged && s.state_is_sane());
        // énergie qui oscille : celle de la pesanteur rendue au bas de la course
        let swing = e0 - low;
        let rel: Vec<f64> = turns.iter().map(|(e, w)| (e - e0 - w) / swing).collect();
        let shown: Vec<String> = turns.iter().map(|(e, w)| format!("{:+.2e} (air {:+.2e})", (e - e0 - w) / swing, w / swing)).collect();
        eprintln!(
            "quadrilatère articulé : écart aux articulations ≤ {worst:.1e} m ; E − E0 − W aux rebroussements [{}] de l'énergie qui oscille ({swing:.2} J/m) ; {} pas",
            shown.join(", "),
            s.step_count
        );
        assert!(worst < 1e-9, "articulations ouvertes : {worst} m");
        assert!(rel.len() >= 4, "moins de trois rebroussements : {rel:?}");
        // (≤ 2.8e-3 : W relevé à la vitesse moyenne du pas, corps presque au repos aux rebroussements ; avant que la vitesse ne
        // vise la pose du pas suivant, `assemble_group` : −0.13 au premier rebroussement, −0.43 en 2 s, pour −0.03 de travail de
        // l'air)
        assert!(rel.iter().all(|&r| r.abs() < 1e-2), "énergie hors du travail du fluide aux rebroussements : {rel:?}");
        assert!(turns.windows(2).all(|t| t[1].1 < t[0].1), "l'air ne freine pas : {turns:?}");
    }

    /// Deux disques sur des pivots au décor, liés par un rapport de rotation −1/2 (engrenage) : ω_B = −ω_A/2 à chaque pas, énergie
    /// de rotation gardée (au travail de l'air près)
    #[test]
    fn two_discs_geared_at_minus_one_half_turn_together() {
        let mut s = scene(
            "départ scénario \"cuve vide\" grille 40 x 30 maille 1 cm\n\
             corps disque (0.12, 0.15) rayon 4 cm \"acier\" libre pivot (0.12, 0.15) rotation 360\n\
             corps disque (0.28, 0.15) rayon 2 cm \"acier\" libre pivot (0.28, 0.15)\n",
        );
        let mut j = joint(JointKind::Gear { ratio: -0.5 }, Some(0), 1, [0.0; 2], [0.0; 2]);
        j.take_pose(&s.bodies);
        s.joints.push(j);
        let ke = |s: &MultiphaseSim| (0..2).map(|k| 0.5 * s.body_inertia(k) * s.bodies[k].omega.powi(2)).sum::<f64>();
        let (mut worst, mut e1) = (0.0f64, 0.0);
        let mut first = true;
        while s.time < 0.5 && !s.diverged {
            s.step();
            if first {
                e1 = ke(&s);
                first = false;
            }
            let (wa, wb) = (s.bodies[0].omega, s.bodies[1].omega);
            worst = worst.max((wb + 0.5 * wa).abs() / wa.abs().max(1e-12));
        }
        assert!(!s.diverged && s.state_is_sane());
        let (wa, wb) = (s.bodies[0].omega, s.bodies[1].omega);
        let e = ke(&s);
        eprintln!(
            "engrenage −1/2 : ω_A {wa:.4}, ω_B {wb:.4} rad/s, écart au rapport ≤ {worst:.1e} ; énergie de rotation ×{:.5} en 0.5 s ; angles {:.2}° et {:.2}° ; {} pas",
            e / e1,
            s.bodies[0].angle.to_degrees(),
            s.bodies[1].angle.to_degrees(),
            s.step_count
        );
        assert!(worst < 1e-9, "rapport non tenu : {worst}");
        assert!(e / e1 < 1.0 && e / e1 > 0.98, "énergie de rotation ×{}", e / e1);
        assert!((s.bodies[1].angle + 0.5 * s.bodies[0].angle).abs() < 1e-9, "angles hors du rapport");
    }

    /// Deux plaques soudées en équerre tombent ensemble à g, sans bouger l'une par rapport à l'autre
    #[test]
    fn two_welded_plates_fall_as_one_body() {
        let mut s = scene(
            "départ scénario \"cuve vide\" grille 40 x 50 maille 1 cm\n\
             corps rect (0.15, 0.40) (0.25, 0.41) \"acier\" libre\n\
             corps rect (0.24, 0.41) (0.25, 0.46) \"acier\" libre\n",
        );
        let (pa, pb) = (s.bodies[0].pos, s.bodies[1].pos);
        let mid = [0.245, 0.41];
        let mut j = joint(JointKind::Weld, Some(0), 1, [mid[0] - pa[0], mid[1] - pa[1]], [mid[0] - pb[0], mid[1] - pb[1]]);
        j.take_pose(&s.bodies);
        s.joints.push(j);
        // pose de B dans le repère de A
        let rel = |s: &MultiphaseSim| {
            let (a, b) = (&s.bodies[0], &s.bodies[1]);
            let (sn, cs) = a.angle.sin_cos();
            let d = [b.pos[0] - a.pos[0], b.pos[1] - a.pos[1]];
            [cs * d[0] + sn * d[1], -sn * d[0] + cs * d[1], b.angle - a.angle]
        };
        let r0 = rel(&s);
        let mut worst = 0.0f64;
        while s.time < 0.2 && !s.diverged {
            s.step();
            let r = rel(&s);
            worst = worst.max((r[0] - r0[0]).abs().max((r[1] - r0[1]).abs()).max((r[2] - r0[2]).abs() * 0.05));
        }
        assert!(!s.diverged && s.state_is_sane());
        let m = s.body_mass(0) + s.body_mass(1);
        let yc = (s.body_mass(0) * s.bodies[0].pos[1] + s.body_mass(1) * s.bodies[1].pos[1]) / m;
        let yc0 = (s.body_mass(0) * pa[1] + s.body_mass(1) * pb[1]) / m;
        let fall = yc0 - yc;
        let expect = 0.5 * 9.81 * s.time * s.time;
        eprintln!(
            "équerre soudée : chute {fall:.5} m en {:.3} s (g t²/2 = {expect:.5}), écart entre les plaques ≤ {worst:.1e} m, angle {:.2e} rad ; {} pas",
            s.time,
            s.bodies[0].angle,
            s.step_count
        );
        assert!(worst < 1e-9, "la soudure cède : {worst}");
        assert!((fall / expect - 1.0).abs() < 0.01, "chute {fall} au lieu de {expect}");
        // (l'équerre tourne un peu : la traînée de l'air n'agit pas au centre de masse)
        assert!(s.bodies[0].angle.abs() < 0.02, "l'équerre tourne de {} rad", s.bodies[0].angle);
    }

    /// Masse sur un ressort amorti (amortisseur implicite) : décrément logarithmique c T / (2 m) par période, sans borne du pas
    #[test]
    fn a_damped_spring_decays_at_its_logarithmic_decrement() {
        let q = [0.15, 0.45];
        let mk = |y: f64| scene(&format!("départ scénario \"cuve vide\" grille 30 x 50 maille 1 cm\ncorps disque (0.15, {y}) rayon 1 cm \"acier\" libre bloqué x et rotation\n"));
        let m = mk(0.2).body_mass(0);
        let (w0, zeta) = (2.0 * PI / 0.2, 0.05);
        let (k, c) = (m * w0 * w0, 2.0 * zeta * m * w0);
        let l0 = 0.15;
        let y_eq = q[1] - l0 - m * 9.81 / k;
        let mut s = mk(y_eq - 0.02);
        s.springs.push(Spring {
            name: String::new(),
            kind: SpringKind::Linear { k, l0, c, rope: false },
            a: None,
            b: 0,
            anchor_a: q,
            anchor_b: [0.0, 0.0],
            tension: 0.0,
            extent: 0.0,
        });
        // creux successifs de y − y_eq
        let mut lows = vec![];
        let mut prev = (0.0f64, 0.0f64);
        let mut cur = s.bodies[0].pos[1] - y_eq;
        while s.time < 1.0 && !s.diverged {
            s.step();
            let y = s.bodies[0].pos[1] - y_eq;
            if cur < prev.1 && cur <= y && cur < 0.0 && s.time > 0.05 {
                lows.push(cur);
            }
            prev = (s.time, cur);
            cur = y;
        }
        assert!(!s.diverged && s.state_is_sane());
        let wd = w0 * (1.0 - zeta * zeta).sqrt();
        let dec = zeta * w0 * 2.0 * PI / wd;
        let got: Vec<f64> = lows.windows(2).map(|w| (w[0] / w[1]).ln()).collect();
        eprintln!("ressort amorti (ζ = {zeta}) : décréments {got:.4?} (attendu {dec:.4}) ; {} pas", s.step_count);
        assert!(got.len() >= 3 && got.iter().all(|&d| (d / dec - 1.0).abs() < 0.05), "décréments {got:?} au lieu de {dec}");
    }
}

#[cfg(test)]
mod spring_water_diag {
    use super::*;
    use std::f64::consts::PI;

    fn scene(text: &str) -> MultiphaseSim {
        let p = crate::simulation::multi::mp_script::parse_all(text).unwrap_or_else(|e| panic!("{e:?}")).remove(0);
        crate::simulation::multi::mp_experiment::initial_state(&p, std::path::Path::new(".")).unwrap_or_else(|e| panic!("{e}")).0
    }

    /// diagnostic : période d'une masse sur un ressort dans l'eau selon la maille, ressort en liaison (`Spring`) ou en force de loi
    #[test]
    #[ignore]
    fn spring_in_water_diag() {
        let r = 0.015f64;
        for cell_mm in [10.0f64, 5.0, 2.5] {
            for law in [false, true] {
                let n = (300.0 / cell_mm) as usize;
                let q = [0.15, 0.28];
                let l0 = 0.1;
                let mk = |y: f64| {
                    let mut s = scene(&format!(
                        "départ scénario \"cuve vide\" grille {n} x {n} maille {cell_mm} mm\nremplir partout avec \"eau\"\nbord haut mur\n\
                         corps disque ({}, {y}) rayon {} cm \"acier\" libre bloqué x et rotation\n",
                        q[0],
                        100.0 * r
                    ));
                    s.surface_tension = false;
                    s
                };
                let s0 = mk(0.15);
                let m = s0.body_mass(0);
                let rho_f = s0.rho_mix[0];
                let ma = rho_f * PI * r * r;
                let k = m * (2.0 * PI / 0.25).powi(2);
                let ext = (m - ma) * 9.81 / k;
                let y_eq = q[1] - l0 - ext;
                let mut s = mk(y_eq - 0.005);
                if law {
                    let start = s.bodies[0].pos;
                    s.bodies[0].force_law = Some(Box::new(crate::simulation::multi::mp_bodies::ForceLaw {
                        force: Some(["0".into(), format!("{k}*({} - y - {l0})", q[1])]),
                        torque: None,
                        start,
                    }));
                } else {
                    s.springs.push(Spring {
                        name: String::new(),
                        kind: SpringKind::Linear { k, l0, c: 0.0, rope: false },
                        a: None,
                        b: 0,
                        anchor_a: q,
                        anchor_b: [0.0, 0.0],
                        tension: 0.0,
                        extent: 0.0,
                    });
                }
                let t0 = 2.0 * PI * ((m + ma) / k).sqrt();
                let mut cr = vec![];
                let mut prev = (s.time, s.bodies[0].pos[1] - y_eq);
                let mut span = (f64::MAX, f64::MIN);
                while s.time < 4.0 * t0 && !s.diverged {
                    s.step();
                    let a = s.bodies[0].pos[1] - y_eq;
                    span = (span.0.min(a), span.1.max(a));
                    if prev.1 > 0.0 && a <= 0.0 {
                        cr.push(prev.0 + (s.time - prev.0) * prev.1 / (prev.1 - a));
                    }
                    prev = (s.time, a);
                }
                if cr.len() < 2 {
                    eprintln!("maille {cell_mm} mm, loi {law} : pas d'oscillation ; t {:.4} divergé {} y − y_eq dans [{:.2e}, {:.2e}] ; {} pas, {} refaits", s.time, s.diverged, span.0, span.1, s.step_count, s.rollbacks);
                    continue;
                }
                let t = (cr[cr.len() - 1] - cr[0]) / (cr.len() - 1) as f64;
                let ca = ((t / (2.0 * PI)).powi(2) * k - m) / ma;
                eprintln!(
                    "maille {cell_mm} mm ({:.0} par diamètre), {} : période {t:.4} s (C_a = 1 : {t0:.4}) → C_a {ca:.3} ; {} pas",
                    2.0 * r / (cell_mm * 1e-3),
                    if law { "force de loi" } else { "ressort" },
                    s.step_count
                );
            }
        }
    }
}
