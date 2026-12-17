//! Cellules spéciales, solides thermiques et entrées de bord du solveur multiphasique (équivalents de `CellEffect`, `ThermalCell` et
//! `BoundaryType::Inlet` du solveur mono-fluide, `fluid.rs`).
//!
//! Principe : « faces à vitesse imposée ». Un puits, un émetteur, un téléporteur ou une entrée imposent la composante normale de
//! la vitesse sur certaines faces (`pf_u`, `pf_v`, NaN = face libre). Ces faces :
//!  * sont ré-écrites dans u, v avant l'advection (les flux de masse du PLIC les utilisent donc),
//!  * ne sont PAS corrigées par la pression (Neumann avec flux : aucun couplage dans la matrice, la divergence imposée entre dans le
//!    second membre, donc le fluide voisin se comprime / se détend de façon cohérente).
//! Les cellules « épinglées » (`pin`) — puits, émetteurs, téléporteurs — sont remises à une composition cible à chaque pas (air ambiant
//! pour un puits ; phase choisie à T pour un émetteur ; mélange absorbé par le puits source pour la destination d'un téléporteur). La masse
//! créée / détruite est inscrite dans `boundary_flux` : le bilan M_k(t) − M_k(0) = flux_k reste exact. Dans la matrice de pression
//! elles sont des conditions de Dirichlet (δp = 0) : elles ne perturbent pas le champ de pression voisin. Leur pression est celle du
//! fluide qui les entoure, sauf celle d'un évent et de la réserve d'un émetteur sans vitesse, qui ont la leur (`pin_reset`).
//!
//! Émetteur : une SOURCE, qui ajoute du fluide sans jamais en avaler. Avec une vitesse, c'est une buse (débit volumique imposé :
//! dans une boîte fermée, la pression monte sans fin). Sans vitesse, une réserve à sa pression propre p, fixe (celle du protocole,
//! sinon celle du lieu où elle est posée) : une alimentation extérieure, dont les faces vers le fluide voisin sont des clapets sans
//! seuil dans le sens de la sortie. Son fluide en sort quand p l'emporte, poids du fluide déduit, à la pression totale p comme d'un
//! évent (p − ½ ρ w² à la sortie), et n'y entre jamais : la pression d'une boîte fermée monte jusqu'à p. Une réserve à faces libres
//! (Dirichlet des deux côtés) avalait au contraire tout ce qu'on poussait vers elle : une buse et une réserve posées dans la même
//! boîte fermée la laissaient à 1 atm, la réserve avalant tout ce que la buse ajoutait. Une pression qui suivrait celle du fluide
//! voisin (une alimentation qui ne retiendrait jamais rien) pomperait : avec des faces à sens unique, le bruit acoustique de la
//! boîte ouvre une face dès qu'une voisine passe sous la réserve (une boîte remplie à 1.5 bar montait à 1.65 bar en 0.4 s).
//!
//! Accélérateur : accélération de volume ajoutée aux faces (comme la gravité). Couche éponge : force de volume −σ (u − u_cible) sur
//! les faces, qui ramène l'écoulement au repos (bord absorbant). Solide thermique : `ThermalCell`.
//!
//! Clapet anti-retour : ses faces dans le sens permis sont libres ou fermées (vitesse imposée nulle). Au début d'un pas, une face
//! fermée s'ouvre quand la pression d'amont l'emporte, une face ouverte se ferme quand une nette contre-pression inverserait
//! l'écoulement pendant le pas (`check_valve_open`) ; juste après la projection, une face où l'écoulement s'inverse malgré tout est
//! remise à zéro et fermée (`close_reversed_check_valves`) : le fluide ne repart jamais en arrière. Les mêmes règles sur le CPU et le
//! GPU (k_check_valves, k_cv_close).

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use super::multiphase::{Bc, MultiphaseSim};

/// Effet d'une cellule FLUIDE spéciale. Vitesses en m/s, accélérations en m/s².
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum MpEffect {
    /// aspire le fluide voisin à `rate` m/s sur chaque face ouverte et le fait disparaître
    Sink { rate: f64 },
    /// crée en continu la phase `phase` à `temp` K. Avec une vitesse : buse, qui l'expulse à (vx, vy) m/s (composantes sortantes
    /// de chaque face) à la pression du fluide où elle débouche. Sans vitesse : réserve à la pression `p` (Pa, absolue ; `None` à la
    /// pose : celle de la maille, fixée par `set_effect`), à sens unique (voir l'en-tête du module).
    Emitter { vx: f64, vy: f64, phase: usize, temp: f64, p: Option<f64> },
    /// accélération de volume
    Accelerator { ax: f64, ay: f64 },
    /// aspire à `speed` m/s ; le fluide absorbé (composition, T) réapparaît autour de `dest` (indice de cellule), sur un disque de
    /// `radius` mailles (0 = la seule cellule `dest`), avec le même débit volumique. Toutes les sources qui visent la même `dest`
    /// forment un groupe : leurs débits s'additionnent et leurs fluides se mélangent (rayon du groupe : le plus grand).
    Teleporter { dest: usize, speed: f64, radius: usize },
    /// grille : arrête les grains (un tas y repose, comme sur un solide) et laisse passer le fluide par percolation (trous de `hole` m,
    /// fraction ouverte `open` ; loi d'Ergun, voir mp_percolation.rs). Ses faces sont fermées à l'écoulement du mélange.
    Grille { hole: f64, open: f64 },
    /// maille FERMÉE d'une vanne : ses faces sont fermées à l'écoulement, son fluide reste (la part ouverte d'une vanne est faite de
    /// mailles ordinaires)
    Valve,
    /// pompe (ou compresseur) : impose la vitesse (vx, vy) m/s sur les faces de la maille vers ses voisines fluides — vx sur les faces
    /// verticales, vy sur les horizontales — d'où un débit volumique fixé à travers la zone, fermée sur ses côtés ; en aval fermé, la
    /// pression monte. Son fluide reste et la traverse.
    Pump { vx: f64, vy: f64 },
    /// couche éponge (bord absorbant) : ramène la vitesse du fluide vers (ux, uy) m/s — le repos, le plus souvent — au taux `rate`
    /// (1/s) : force de volume −rate (u − u_cible), implicite (stable à tout pas). Elle n'agit que sur la vitesse : un fluide au repos,
    /// à l'équilibre hydrostatique, ne la sent pas. Une vague ou une onde de pression qui y entre s'y amortit au lieu de se
    /// réfléchir sur le bord ; le protocole pose une rampe (taux faible à l'entrée de la zone, 1/τ au fond), un saut de taux
    /// réfléchissant lui-même les ondes.
    Sponge { rate: f64, ux: f64, uy: f64 },
    /// clapet anti-retour : l'écoulement ne traverse la maille que dans le sens (sx, sy) — signes −1, 0 ou 1, (1, 0) vers la droite,
    /// (0, 1) vers le haut. Ses faces de l'autre direction (sens nul) sont fermées, comme les côtés d'une pompe ; une face dans le
    /// sens permis s'ouvre quand la pression d'amont dépasse celle d'aval, poids du fluide déduit, de plus de `crack` Pa (seuil
    /// d'ouverture), et se ferme quand l'écoulement s'y inverse. Son fluide reste et la traverse.
    CheckValve { sx: i8, sy: i8, crack: f64 },
    /// ventilateur : force ρ `rate` ((ux, uy) − u) par unité de volume, EXPLICITE — en régime établi, le saut de pression à travers
    /// la zone est exactement ρ σ L (|v| − u) (`fan_rate`, mp_experiment.rs), quel que soit le pas ; le pas est borné à 1/σ
    /// (`fan_dt_bound`). La composante transverse est ramenée à 0 au même taux (un redresseur).
    Fan { rate: f64, ux: f64, uy: f64 },
    /// évent intérieur : maille ouverte sur le dehors au milieu du domaine, comme un bord ouvert — épinglée (réservoir) : remplie de
    /// fluide ambiant à la température ambiante à chaque remise à zéro, à la pression `p` (Pa, absolue) ; le fluide qui en SORT
    /// vers le domaine y a cette pression pour pression totale (statique p − ½ ρ w², w sa vitesse de sortie au début du pas,
    /// `vent_pressure`), celui qui y entre disparaît (compté dans les bilans de bord). Ses faces restent libres.
    Vent { p: f64 },
    /// chauffe-fluide : puissance `w` (W/m³, de la maille) apportée au fluide qui s'y trouve (résistance plongée, effet Joule,
    /// micro-ondes), répartie entre ses groupes au prorata de leur capacité calorifique (ils chauffent au même rythme). Le fluide
    /// la traverse librement.
    FluidHeater { w: f64 },
    /// GRILLE CHAUDE sous-maille (tube de Rijke) : des fils de diamètre `d`, espacés de `e`, tenus à la température `t` (K), qui
    /// barrent la maille. Chacun cède au fluide q′ = π k Nu (t − T) par mètre de fil (loi de King, Nu de Collis & Williams 1959),
    /// Nu fonction du nombre de Reynolds du fil ρ |u| d/μ : la chaleur suit l'écoulement — c'est le moteur d'un tube de Rijke.
    /// `h` (W/(m³·K)) : le coefficient d'échange de la maille, π k Nu/(e dx), qui suit sa valeur d'équilibre avec le retard
    /// thermique des fils τ = 0.2 d/|u| (Lighthill 1954) ; NaN avant le premier pas. Le fluide la traverse librement (sa traînée
    /// n'est pas comptée).
    HotGauze { t: f64, d: f64, e: f64, h: f64 },
    /// membrane sélective : une grille (trous de `hole` m, fraction ouverte `open`, faces fermées au mélange, arrête les grains) qui
    /// ne laisse percoler que le GAZ — évent respirant, membrane hydrophobe. Sur ses faces, la conductance de Darcy est celle du gaz
    /// de la membrane, multipliée par la part de gaz du fluide de la maille amont, et seul le gaz est transporté : un liquide posé
    /// dessus y reste, le gaz qui pousse la traverse (et bulle dans le liquide, s'il est poussé vers lui).
    Membrane { hole: f64, open: f64 },
}

impl MpEffect {
    pub const KINDS: [&'static str; 13] = [
        "Puits", "Émetteur", "Accélérateur", "Téléporteur", "Grille", "Vanne", "Pompe", "Éponge", "Clapet", "Ventilateur", "Évent", "Chauffe-fluide",
        "Membrane",
    ];
    pub fn kind_name(&self) -> &'static str {
        match self {
            MpEffect::Sink { .. } => "Puits",
            MpEffect::Emitter { .. } => "Émetteur",
            MpEffect::Accelerator { .. } => "Accélérateur",
            MpEffect::Teleporter { .. } => "Téléporteur",
            MpEffect::Grille { .. } => "Grille",
            MpEffect::Valve => "Vanne",
            MpEffect::Pump { .. } => "Pompe",
            MpEffect::Sponge { .. } => "Éponge",
            MpEffect::CheckValve { .. } => "Clapet",
            MpEffect::Fan { .. } => "Ventilateur",
            MpEffect::Vent { .. } => "Évent",
            MpEffect::FluidHeater { .. } => "Chauffe-fluide",
            MpEffect::HotGauze { .. } => "Grille chaude",
            MpEffect::Membrane { .. } => "Membrane",
        }
    }
    /// pression de la réserve (Pa) d'un émetteur sans vitesse, une fois fixée ; None pour une buse ou un autre effet
    pub fn emitter_reserve(&self) -> Option<f64> {
        match *self {
            MpEffect::Emitter { vx, vy, p, .. } if vx == 0.0 && vy == 0.0 => p,
            _ => None,
        }
    }
    /// émetteur sans vitesse (réserve), que sa pression soit fixée ou non
    pub fn is_emitter_reserve(&self) -> bool {
        matches!(*self, MpEffect::Emitter { vx, vy, .. } if vx == 0.0 && vy == 0.0)
    }
    /// clapet anti-retour vers (dx, dy) (signes des composantes ; (0, 0) : aucun) au seuil d'ouverture `crack` (Pa)
    pub fn check_valve(dir: [f64; 2], crack: f64) -> Option<MpEffect> {
        let s = |x: f64| if x > 0.0 { 1 } else if x < 0.0 { -1 } else { 0 };
        let (sx, sy) = (s(dir[0]), s(dir[1]));
        (sx != 0 || sy != 0).then_some(MpEffect::CheckValve { sx, sy, crack: crack.max(0.0) })
    }
}

/// Comportement thermique d'une cellule SOLIDE.
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize)]
pub enum MpThermal {
    #[default]
    Passive,
    /// température imposée (K)
    Isothermal(f64),
    /// source volumique de chaleur (W/m³)
    Heater(f64),
}

/// Entrée de bord (équivalent de `BoundaryType::Inlet`) : vitesse (vx, vy) en m/s imposée sur la face normale, fluide `phase` à `temp` K.
/// `offset` : rampe (en cellules) depuis les coins, comme le mono-fluide. La composante tangentielle est ignorée (glissement libre).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MpInlet {
    pub vx: f64,
    pub vy: f64,
    pub phase: usize,
    pub temp: f64,
    pub offset: usize,
    /// pression absolue du fluide qui entre (Pa) : sa masse volumique est ρ(p, T), l'état entrant tout imposé — entrée
    /// supersonique (FORLATER.md S4) ; NaN : la pression de la maille du bord (entrée subsonique)
    pub p: f64,
    /// sortie LIBRE (supersonique, FORLATER.md S4) : rien d'imposé — chaque face du bord prend, au début du pas, la vitesse
    /// sortante de la face intérieure voisine (0 si elle rentre) ; la pression n'y est pas fixée (gradient nul), masse et énergie
    /// sortent par le transport. `vx`, `vy`, `phase`, `temp` sans objet
    pub free: bool,
}

/// Cellule épinglée : 1 = puits (ou source de téléporteur), 2 = émetteur (ou destination de téléporteur)
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) struct PinInfo {
    pub kind: u8,
    pub phase: usize,
    pub temp: f64,
    /// indice de la destination si cette cellule est la source d'un téléporteur
    pub tp_dest: Option<usize>,
}

/// Contre-pression relative en deçà de laquelle un clapet ouvert ne se ferme pas d'avance (bruit acoustique ; voir `check_valve_open`)
pub(crate) const CV_NOISE: f64 = 1e-3;

/// Facteur de rampe depuis les coins (identique à `cpu.rs::offset_factor`).
pub fn offset_factor(x: usize, size: usize, offset: usize) -> f64 {
    if offset == 0 {
        return 1.0;
    }
    if size <= 2 || offset >= size {
        return 0.0;
    }
    (x.min(size - 1 - x) as f64 / offset as f64).clamp(0.0, 1.0)
}

impl MultiphaseSim {
    // ---------------------------------------------------------------- édition
    /// Pose (ou retire) un effet sur la cellule c. Une cellule solide devient fluide (ambiant) ; un effet pur ne change pas le fluide.
    /// Un émetteur sans vitesse ni pression prend pour réserve la pression de la maille au moment où il est posé.
    pub fn set_effect(&mut self, c: usize, effect: Option<MpEffect>) {
        if effect.is_some() && self.is_solid(c) {
            self.solid[c] = -1;
            self.thermal[c] = MpThermal::Passive;
            self.solid_surface[c] = None;
            let t = self.t_ambient;
            self.fill_ambient(c, t);
        }
        let effect = effect.map(|e| self.with_reserve_pressure(c, e));
        // une réserve est à sa pression dès sa pose : le premier pas décide de ses clapets sur elle (sur la pression d'avant, ses
        // faces restaient fermées tout le premier pas, 10 ms au pas maximal) ; son contenu suit au premier `pin_reset`
        if let Some(p) = effect.and_then(|e| e.emitter_reserve()) {
            self.p[c] = p;
        }
        self.special[c] = effect;
    }

    /// l'effet `e` posé sur la maille c, la pression d'une réserve d'émetteur fixée (celle de la maille si elle ne l'est pas)
    fn with_reserve_pressure(&self, c: usize, e: MpEffect) -> MpEffect {
        match e {
            MpEffect::Emitter { vx, vy, phase, temp, p: None } if e.is_emitter_reserve() => {
                MpEffect::Emitter { vx, vy, phase, temp, p: Some(self.p[c]) }
            }
            e => e,
        }
    }

    /// Fixe le comportement thermique d'une cellule solide (sans effet sur une cellule fluide).
    pub fn set_thermal_cell(&mut self, c: usize, t: MpThermal) {
        if self.is_solid(c) {
            self.thermal[c] = t;
            if let MpThermal::Isothermal(temp) = t {
                let s = &self.reg.solids[self.solid[c] as usize];
                self.e[c] = s.rho_cp() * temp;
                self.temp[c] = temp;
            }
        } else {
            self.thermal[c] = MpThermal::Passive;
        }
    }

    /// Supprime solide, effet spécial et comportement thermique de la cellule (elle redevient du fluide ambiant) ; un solide lisse
    /// qui couvre son centre perd sa forme (ses autres mailles restent des mailles solides ordinaires).
    pub fn clear_cell(&mut self, c: usize) {
        self.drop_smooth_solids_at(c);
        if self.is_solid(c) {
            self.solid[c] = -1;
            let t = self.t_ambient;
            self.fill_ambient(c, t);
        }
        self.special[c] = None;
        self.thermal[c] = MpThermal::Passive;
        self.solid_surface[c] = None;
    }

    /// part de la cellule laissée au fluide par les corps rigides (1 − α_corps, au moins la trace `FLUID_TRACE`, comme à leur pose)
    pub(crate) fn fluid_room(&self, c: usize) -> f64 {
        1.0 - self.body_frac.get(c).copied().unwrap_or(0.0).min(1.0 - super::mp_bodies::FLUID_TRACE)
    }

    /// Remplit la cellule d'une phase pure à (p courant, T), dans la place que lui laissent les corps ; les faces ne sont pas modifiées.
    pub fn fill_pure(&mut self, c: usize, k: usize, t: f64) {
        let (p, room) = (self.p[c], self.fluid_room(c));
        for j in 0..self.reg.phases.len() {
            self.mass[j][c] = if j == k { room * self.reg.phases[j].rho(p, t) } else { 0.0 };
        }
        self.set_cell_temperature(c, t);
    }

    /// Remplit la cellule du fluide ambiant (pur ou mélange, ex. air O2/N2) à (p courant, T).
    pub fn fill_ambient(&mut self, c: usize, t: f64) {
        let a = self.ambient_alpha();
        self.fill_mixture(c, &a, t);
    }

    /// Remplit la cellule d'un mélange (fractions volumiques `alpha`, somme 1) à (p courant, T), dans la place que lui laissent les corps
    /// (un remplissage qui ignorait un piston à demi dans la maille la remplissait trop : pic de pression)
    pub fn fill_mixture(&mut self, c: usize, alpha: &[f64], t: f64) {
        let (p, room) = (self.p[c], self.fluid_room(c));
        for j in 0..self.reg.phases.len() {
            self.mass[j][c] = room * alpha[j] * self.reg.phases[j].rho(p, t);
        }
        self.set_cell_temperature(c, t);
    }

    /// Un des extras (effet spécial, solide thermique, entrée) est-il actif ? (le GPU ne les gère pas)
    pub fn has_extras(&self) -> bool {
        self.special.iter().any(|s| s.is_some()) || self.thermal.iter().any(|t| *t != MpThermal::Passive) || self.inlet.iter().any(|i| i.is_some())
    }
    pub fn special_count(&self) -> usize {
        self.special.iter().filter(|s| s.is_some()).count()
    }
    #[inline]
    pub(crate) fn pinned(&self, c: usize) -> bool {
        self.pin[c].is_some()
    }
    /// SOURCE de fluide : cellule épinglée dont rien n'entre — émetteur (buse ou réserve), destination d'un téléporteur ; pas un
    /// évent (ses faces sont libres). Ses faces ne diffusent pas les espèces (`diffuse_species`) : la diffusion de Fick échange des
    /// masses égales, l'air entré y serait détruit à la remise à zéro et l'excès de moles sorti ne pourrait pas revenir.
    #[inline]
    pub(crate) fn is_source(&self, c: usize) -> bool {
        self.pin[c].is_some_and(|p| p.kind == 2) && !matches!(self.special[c], Some(MpEffect::Vent { .. }))
    }
    #[inline]
    pub(crate) fn face_u_fixed(&self, f: usize) -> bool {
        !self.pf_u[f].is_nan()
    }
    #[inline]
    pub(crate) fn face_v_fixed(&self, f: usize) -> bool {
        !self.pf_v[f].is_nan()
    }

    /// destination de téléporteur valide pour la source c ?
    fn tp_dest_ok(&self, c: usize, dest: usize) -> bool {
        dest < self.nx * self.ny && dest != c && !self.is_solid(dest) && self.special[dest].is_none()
    }

    /// cellules de la zone de destination d'un téléporteur : disque de `radius` mailles autour de `dest`, fluides et sans effet
    pub(crate) fn tp_dest_cells(&self, dest: usize, radius: usize) -> Vec<usize> {
        let (nx, ny) = (self.nx, self.ny);
        let (ci, cj, r) = ((dest % nx) as isize, (dest / nx) as isize, radius as isize);
        let mut v = vec![];
        for dj in -r..=r {
            for di in -r..=r {
                let (i, j) = (ci + di, cj + dj);
                if di * di + dj * dj > r * r || i < 0 || j < 0 || i >= nx as isize || j >= ny as isize {
                    continue;
                }
                let d = j as usize * nx + i as usize;
                if !self.is_solid(d) && self.special[d].is_none() {
                    v.push(d);
                }
            }
        }
        v
    }

    // ---------------------------------------------------------------- préparation d'un pas
    /// Reconstruit `pin`, `pf_u`, `pf_v` depuis les effets et les entrées de bord. Appelé au début de chaque pas.
    pub(crate) fn prepare_special(&mut self) {
        // réserves d'émetteur posées sans passer par `set_effect` : à la pression de leur maille
        for c in 0..self.nx * self.ny {
            if let Some(e) = self.special[c] {
                self.special[c] = Some(self.with_reserve_pressure(c, e));
            }
        }
        let (pin, pf_u, pf_v, cv) = self.special_tables_cv();
        self.pin = pin;
        self.pf_u = pf_u;
        self.pf_v = pf_v;
        self.cv_faces = cv;
    }

    /// Clapets anti-retour, juste après la projection : une face de clapet où la nouvelle vitesse remonte le sens permis est remise à
    /// zéro et fermée pour la fin du pas — le travail de pression et le transport du pas suivant voient la même vitesse nulle. Ce
    /// n'est qu'un filet : la pression de la projection, elle, a prévu le reflux (la chambre que le clapet retient s'y détend sans
    /// rien perdre) ; d'où la fermeture anticipée de `check_valve_open` dès que la contre-pression est nette. Miroir GPU : k_cv_close
    /// (special.wgsl).
    pub(crate) fn close_reversed_check_valves(&mut self) {
        let MultiphaseSim { cv_faces, u, v, pf_u, pf_v, .. } = self;
        let Some((cu, cv)) = cv_faces else { return };
        for (f, &d) in cu.iter().enumerate() {
            if d * u[f] < 0.0 {
                u[f] = 0.0;
                pf_u[f] = 0.0;
            }
        }
        for (f, &d) in cv.iter().enumerate() {
            if d * v[f] < 0.0 {
                v[f] = 0.0;
                pf_v[f] = 0.0;
            }
        }
    }

    /// (`pin`, `pf_u`, `pf_v`) des effets et entrées de bord courants, sans modifier l'état.
    pub(crate) fn special_tables(&self) -> (Vec<Option<PinInfo>>, Vec<f64>, Vec<f64>) {
        let (pin, pf_u, pf_v, _) = self.special_tables_cv();
        (pin, pf_u, pf_v)
    }

    /// `special_tables` et les descripteurs des faces de clapets anti-retour (None : aucun clapet) — par face de u et de v, 0 sans
    /// clapet, σ (1 + seuil) sinon (σ = ±1 le sens permis le long de l'axe, seuil d'ouverture en Pa) ; le solveur GPU les reçoit et
    /// refait la décision de `check_valve_open` à chaque pas (k_check_valves).
    #[allow(clippy::type_complexity)]
    pub(crate) fn special_tables_cv(&self) -> (Vec<Option<PinInfo>>, Vec<f64>, Vec<f64>, Option<(Vec<f64>, Vec<f64>)>) {
        let (nx, ny) = (self.nx, self.ny);
        let n = nx * ny;
        let mut pin: Vec<Option<PinInfo>> = vec![None; n];
        let mut fx = FixedFaces { nx, ny, solid: &self.solid, pf_u: vec![f64::NAN; (nx + 1) * ny], pf_v: vec![f64::NAN; nx * (ny + 1)] };
        if !self.has_extras() {
            return (pin, fx.pf_u, fx.pf_v, None);
        }
        // 1. cellules épinglées + vitesses de leurs faces (téléporteurs : faces fixées une fois TOUTES les cellules épinglées connues)
        let mut tp_groups: Vec<(usize, usize, Vec<(usize, f64)>)> = vec![]; // (dest, rayon, [(source, vitesse)])
        for c in 0..n {
            if self.is_solid(c) {
                continue;
            }
            let (i, j) = (c % nx, c / nx);
            match self.special[c] {
                Some(MpEffect::Sink { rate }) => {
                    pin[c] = Some(PinInfo { kind: 1, phase: self.ambient_phase, temp: self.t_ambient, tp_dest: None });
                    fx.fix_faces(i, j, -rate.abs());
                }
                // émetteur : buse (faces imposées), ou réserve (faces libres, à sens unique : `check_valve_faces`)
                Some(MpEffect::Emitter { vx, vy, phase, temp, .. }) => {
                    pin[c] = Some(PinInfo { kind: 2, phase: phase.min(self.reg.phases.len() - 1), temp, tp_dest: None });
                    fx.fix_nozzle(i, j, vx, vy);
                }
                // grille, membrane : faces fermées au mélange (le fluide — le gaz seul — passe par percolation, les grains ne passent pas)
                Some(MpEffect::Grille { .. } | MpEffect::Membrane { .. }) => fx.fix_faces(i, j, 0.0),
                // évent : réservoir de fluide ambiant à sa pression, faces libres
                Some(MpEffect::Vent { .. }) => {
                    pin[c] = Some(PinInfo { kind: 2, phase: self.ambient_phase, temp: self.t_ambient, tp_dest: None });
                }
                // maille fermée d'une vanne : faces fermées, fluide gardé (ni épinglée, ni vidée)
                Some(MpEffect::Valve) => fx.fix_faces(i, j, 0.0),
                // pompe : vitesse imposée sur ses faces (fluide gardé, il la traverse)
                Some(MpEffect::Pump { vx, vy }) => fx.fix_pump(i, j, vx, vy),
                Some(MpEffect::Teleporter { dest, speed, radius }) if self.tp_dest_ok(c, dest) => {
                    pin[c] = Some(PinInfo { kind: 1, phase: self.ambient_phase, temp: self.t_ambient, tp_dest: Some(dest) });
                    match tp_groups.iter_mut().find(|g| g.0 == dest) {
                        Some(g) => {
                            g.1 = g.1.max(radius);
                            g.2.push((c, speed.abs()));
                        }
                        None => tp_groups.push((dest, radius, vec![(c, speed.abs())])),
                    }
                }
                _ => {}
            }
        }
        // zones de destination (cellules encore libres ; une cellule déjà prise par un autre groupe ou un autre effet est sautée)
        let mut tp_zones: Vec<Vec<usize>> = vec![];
        for (dest, radius, _) in &tp_groups {
            let zone: Vec<usize> = self.tp_dest_cells(*dest, *radius).into_iter().filter(|&d| pin[d].is_none()).collect();
            for &d in &zone {
                pin[d] = Some(PinInfo { kind: 2, phase: self.ambient_phase, temp: self.t_ambient, tp_dest: Some(*dest) });
            }
            tp_zones.push(zone);
        }
        // débits : seules les faces donnant sur du fluide NON épinglé comptent (les faces entre deux cellules épinglées sont fermées
        // à l'étape 3) — volume aspiré par le groupe = volume réémis par sa zone
        let free_faces = |c: usize| {
            let (i, j) = ((c % nx) as isize, (c / nx) as isize);
            [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]
                .iter()
                .filter(|&&(a, b)| a >= 0 && b >= 0 && (a as usize) < nx && (b as usize) < ny)
                .map(|&(a, b)| b as usize * nx + a as usize)
                .filter(|&d| !self.is_solid(d) && pin[d].is_none())
                .count()
        };
        for ((_, _, sources), zone) in tp_groups.iter().zip(&tp_zones) {
            let mut q = 0.0;
            for &(src, speed) in sources {
                fx.fix_faces(src % nx, src / nx, -speed);
                q += speed * free_faces(src) as f64;
            }
            let n_out: usize = zone.iter().map(|&d| free_faces(d)).sum();
            if n_out > 0 {
                for &d in zone {
                    fx.fix_faces(d % nx, d / nx, q / n_out as f64);
                }
            }
        }
        // 2. entrées de bord (uniquement sur un bord fermé) ; sortie libre : vitesse sortante de la face intérieure voisine
        // (miroir GPU : k_free_outlet)
        for side in 0..4 {
            let Some(inl) = self.inlet[side] else { continue };
            if self.bc[side] != Bc::Wall {
                continue;
            }
            match side {
                0 | 1 => {
                    let i = if side == 0 { 0 } else { nx };
                    for j in 0..ny {
                        let cell = if side == 0 { self.idx(0, j) } else { self.idx(nx - 1, j) };
                        if !self.is_solid(cell) {
                            let f = self.uidx(i, j);
                            fx.pf_u[f] = if !inl.free {
                                inl.vx * offset_factor(j, ny, inl.offset)
                            } else if nx < 2 {
                                0.0
                            } else if side == 0 {
                                self.u[self.uidx(1, j)].min(0.0)
                            } else {
                                self.u[self.uidx(nx - 1, j)].max(0.0)
                            };
                        }
                    }
                }
                _ => {
                    let j = if side == 2 { 0 } else { ny };
                    for i in 0..nx {
                        let cell = if side == 2 { self.idx(i, 0) } else { self.idx(i, ny - 1) };
                        if !self.is_solid(cell) {
                            let f = self.vidx(i, j);
                            fx.pf_v[f] = if !inl.free {
                                inl.vy * offset_factor(i, nx, inl.offset)
                            } else if ny < 2 {
                                0.0
                            } else if side == 2 {
                                self.v[self.vidx(i, 1)].min(0.0)
                            } else {
                                self.v[self.vidx(i, ny - 1)].max(0.0)
                            };
                        }
                    }
                }
            }
        }
        // 3. faces entre deux cellules épinglées : fermées
        for j in 0..ny {
            for i in 1..nx {
                if pin[self.idx(i - 1, j)].is_some() && pin[self.idx(i, j)].is_some() {
                    let f = self.uidx(i, j);
                    fx.pf_u[f] = 0.0;
                }
            }
        }
        for j in 1..ny {
            for i in 0..nx {
                if pin[self.idx(i, j - 1)].is_some() && pin[self.idx(i, j)].is_some() {
                    let f = self.vidx(i, j);
                    fx.pf_v[f] = 0.0;
                }
            }
        }
        // 4. clapets anti-retour et faces des réserves d'émetteur, en dernier (seules les faces qu'aucun autre effet n'impose) :
        // ouverts ou fermés selon l'état du début du pas
        let cv = self.check_valve_faces(&mut fx.pf_u, &mut fx.pf_v);
        if let Some((cu, cvv)) = &cv {
            let psi = self.interface_potential_offsets();
            for (f, &d) in cu.iter().enumerate() {
                if d != 0.0 && !self.check_valve_open(false, f, d, psi.as_deref()) {
                    fx.pf_u[f] = 0.0;
                }
            }
            for (f, &d) in cvv.iter().enumerate() {
                if d != 0.0 && !self.check_valve_open(true, f, d, psi.as_deref()) {
                    fx.pf_v[f] = 0.0;
                }
            }
        }
        (pin, fx.pf_u, fx.pf_v, cv)
    }

    /// Faces des clapets anti-retour (voir `special_tables_cv`) : descripteurs des faces dans le sens permis ; les faces de l'autre
    /// direction, vers du fluide, sont fermées dans `pf_u` / `pf_v`. Une face déjà imposée par un autre effet est laissée à celui-ci.
    /// Le seuil d'ouverture n'est porté que par la face de SORTIE de chaque rangée de mailles du clapet (sa voisine en aval n'est pas
    /// un clapet du même sens) : l'entrée et les faces intérieures (seuil nul) ne font qu'empêcher le reflux, la rangée suit la
    /// pression d'amont et s'ouvre d'un coup quand l'amont dépasse l'aval du seuil. Un seuil sur chaque face faisait d'un clapet de
    /// deux mailles d'épaisseur deux clapets en série (ouverture à 13 kPa pour un seuil de 10 kPa).
    /// Une réserve d'émetteur est un clapet sans seuil sur chacune de ses faces vers une maille fluide (non épinglée : les faces
    /// entre deux cellules épinglées sont déjà fermées), dans le sens de la sortie. Une face qu'un clapet voisin ouvre dans l'autre
    /// sens est fermée.
    #[allow(clippy::type_complexity)]
    fn check_valve_faces(&self, pf_u: &mut [f64], pf_v: &mut [f64]) -> Option<(Vec<f64>, Vec<f64>)> {
        let reserve = |c: usize| self.special[c].is_some_and(|e| e.is_emitter_reserve()) && !self.is_solid(c);
        let n = self.nx * self.ny;
        if !self.special.iter().any(|s| matches!(s, Some(MpEffect::CheckValve { .. }))) && !(0..n).any(reserve) {
            return None;
        }
        let (nx, ny) = (self.nx, self.ny);
        let (mut cu, mut cv) = (vec![0.0; (nx + 1) * ny], vec![0.0; nx * (ny + 1)]);
        let fluid = |i: usize, j: usize| !self.is_solid(j * nx + i);
        for c in 0..nx * ny {
            let Some(MpEffect::CheckValve { sx, sy, crack }) = self.special[c] else { continue };
            if self.is_solid(c) {
                continue;
            }
            let (i, j) = (c % nx, c / nx);
            // descripteur : seuil sur la face de sortie seulement (celle vers l'aval, `downstream`, quand la voisine n'est pas un clapet
            // du même sens sur cet axe)
            let d = |s: i8, along_x: bool, downstream: bool, next: Option<usize>| {
                let same = next.map_or(false, |m| match self.special[m] {
                    Some(MpEffect::CheckValve { sx: ax, sy: ay, .. }) => {
                        if along_x {
                            ax == sx
                        } else {
                            ay == sy
                        }
                    }
                    _ => false,
                });
                s.signum() as f64 * (1.0 + if downstream && !same { crack.max(0.0) } else { 0.0 })
            };
            // faces de u (gauche, droite) puis de v (bas, haut), vers une voisine fluide
            let fu = [
                (i > 0 && fluid(i - 1, j), j * (nx + 1) + i, sx < 0, (i > 0).then(|| c - 1)),
                (i + 1 < nx && fluid(i + 1, j), j * (nx + 1) + i + 1, sx > 0, (i + 1 < nx).then(|| c + 1)),
            ];
            for (ok, f, downstream, next) in fu {
                if ok && pf_u[f].is_nan() {
                    if sx == 0 {
                        pf_u[f] = 0.0;
                    } else {
                        cu[f] = d(sx, true, downstream, next);
                    }
                }
            }
            let fv = [
                (j > 0 && fluid(i, j - 1), j * nx + i, sy < 0, (j > 0).then(|| c - nx)),
                (j + 1 < ny && fluid(i, j + 1), (j + 1) * nx + i, sy > 0, (j + 1 < ny).then(|| c + nx)),
            ];
            for (ok, f, downstream, next) in fv {
                if ok && pf_v[f].is_nan() {
                    if sy == 0 {
                        pf_v[f] = 0.0;
                    } else {
                        cv[f] = d(sy, false, downstream, next);
                    }
                }
            }
        }
        // réserves d'émetteur : sortie vers −x par la face de gauche (σ = −1), +x à droite, −y en bas, +y en haut
        let one_way = |desc: &mut [f64], pf: &mut [f64], f: usize, s: f64| {
            if pf[f].is_nan() {
                if desc[f] == 0.0 {
                    desc[f] = s;
                } else if desc[f].signum() != s {
                    desc[f] = 0.0;
                    pf[f] = 0.0;
                }
            }
        };
        for c in (0..n).filter(|&c| reserve(c)) {
            let (i, j) = (c % nx, c / nx);
            if i > 0 && fluid(i - 1, j) {
                one_way(&mut cu, pf_u, j * (nx + 1) + i, -1.0);
            }
            if i + 1 < nx && fluid(i + 1, j) {
                one_way(&mut cu, pf_u, j * (nx + 1) + i + 1, 1.0);
            }
            if j > 0 && fluid(i, j - 1) {
                one_way(&mut cv, pf_v, j * nx + i, -1.0);
            }
            if j + 1 < ny && fluid(i, j + 1) {
                one_way(&mut cv, pf_v, (j + 1) * nx + i, 1.0);
            }
        }
        Some((cu, cv))
    }

    /// La face de clapet d'indice f (face de v si `vert`, de u sinon), de descripteur d = σ (1 + seuil), est-elle ouverte au début du
    /// pas ? La poussée vers l'aval est Δ = σ (p_a − p_b + ρ g dx + (φ_f − φ̃_f)(ρ_b − ρ_a)), a la maille de gauche (du bas), b
    /// l'autre, ρ la moyenne des deux, (φ_f − φ̃_f) l'écart de potentiel de pesanteur entre la face et une interface liquide–gaz voisine
    /// (`interface_potential_gap` des décalages `psi`, AUDIT.md N3) : la force de face du pas, multipliée par dx. Le poids du fluide
    /// déduit, un clapet vertical fermé ne s'ouvre pas sous la seule pression hydrostatique, y compris sous une surface libre qui coupe
    /// la maille au-dessus (sans le terme d'interface, ā (1 − ā) ρ g dx vers le haut : 24 Pa pour ā = ½, dx = 1 cm).
    ///  * Fermée (le fluide ne la traverse pas dans le sens permis) : elle s'ouvre si Δ dépasse le seuil.
    ///  * Ouverte : elle le reste, sauf si une contre-pression nette, Δ < −10⁻³ p, inverserait l'écoulement pendant le pas,
    ///    w + dt Δ / (ρ dx) < 0 (w la vitesse vers l'aval, dt celui du pas précédent). Fermée ainsi AVANT la projection, qui sinon
    ///    prévoyait le reflux : une chambre d'air gonflée à 0.18 bar dont la pompe s'arrête perdait 2.4 % de sa pression sans perdre
    ///    d'air (détente prévue par la projection, jamais compensée). Le seuil de bruit évite de fermer derrière une pompe, où
    ///    quelques Pa de bruit acoustique suffisaient à « inverser » un écoulement lent (la projection, implicite, tranche alors).
    /// Miroir GPU : k_check_valves (special.wgsl).
    pub(crate) fn check_valve_open(&self, vert: bool, f: usize, d: f64, psi: Option<&[f64]>) -> bool {
        let nx = self.nx;
        let (vel, a, b, g) = if vert {
            let (i, j) = (f % nx, f / nx);
            (self.v[f], (j - 1) * nx + i, j * nx + i, self.gravity[1])
        } else {
            let (i, j) = (f % (nx + 1), f / (nx + 1));
            (self.u[f], j * nx + i - 1, j * nx + i, self.gravity[0])
        };
        let s = d.signum();
        let rho = 0.5 * (self.rho_mix[a] + self.rho_mix[b]);
        let gap = psi.map_or(0.0, |psi| Self::interface_potential_gap(psi, a, b, 0.5 * g * self.dx));
        let drive = s * (self.p[a] - self.p[b] + rho * g * self.dx + gap * (self.rho_mix[b] - self.rho_mix[a]));
        let w = s * vel;
        if w > 0.0 {
            let noise = CV_NOISE * 0.5 * (self.p[a] + self.p[b]).abs();
            !(drive < -noise && w + self.last_dt * drive / (rho.max(1e-9) * self.dx) < 0.0)
        } else {
            drive > d.abs() - 1.0
        }
    }

    /// nombre de faces de la cellule (i, j) donnant sur du fluide intérieur (ni solide, ni bord)
    fn open_faces(&self, i: usize, j: usize) -> usize {
        let (nx, ny) = (self.nx, self.ny);
        let ok = |a: isize, b: isize| a >= 0 && b >= 0 && (a as usize) < nx && (b as usize) < ny && !self.is_solid(self.idx(a as usize, b as usize));
        let (ii, jj) = (i as isize, j as isize);
        [(ii - 1, jj), (ii + 1, jj), (ii, jj - 1), (ii, jj + 1)].iter().filter(|&&(a, b)| ok(a, b)).count()
    }

    /// Ré-écrit les vitesses imposées dans u, v.
    pub(crate) fn apply_prescribed_faces(&mut self) {
        for (u, p) in self.u.iter_mut().zip(&self.pf_u) {
            if !p.is_nan() {
                *u = *p;
            }
        }
        for (v, p) in self.v.iter_mut().zip(&self.pf_v) {
            if !p.is_nan() {
                *v = *p;
            }
        }
    }

    /// Remet les cellules épinglées à leur composition cible ; la masse créée / détruite est comptée dans `boundary_flux`. Leur
    /// pression, avant le remplissage : celle d'un évent, ou de la réserve d'un émetteur sans vitesse, p − ½ ρ w² (`vent_pressure` ;
    /// pour la réserve, ρ celle du fluide émis) ; sinon celle du fluide qui les entoure (`surrounding_pressure`) : une buse crée son
    /// fluide à la pression où elle débouche (son débit volumique v·A est pris aux conditions du lieu), et ni elle, ni un puits, ni
    /// un téléporteur ne gardent la pression du moment où ils ont été posés (une buse restait à 1 atm dans une boîte fermée montée
    /// à 1.05 bar). Les voisines lues ne sont pas épinglées : l'ordre du parcours n'y change rien.
    pub(crate) fn pin_reset(&mut self) {
        let np = self.reg.phases.len();
        let a2 = self.dx * self.dx;
        for c in 0..self.nx * self.ny {
            let Some(pin) = self.pin[c] else { continue };
            let reserve = self.special[c].and_then(|e| e.emitter_reserve());
            match (self.special[c], reserve) {
                (Some(MpEffect::Vent { p }), _) => self.p[c] = self.vent_pressure(c, p),
                (_, Some(p)) => self.p[c] = self.reservoir_pressure(c, p, self.pin_density(&pin, p)),
                _ => {
                    if let Some(p) = self.surrounding_pressure(c) {
                        self.p[c] = p;
                    }
                }
            }
            let before: Vec<f64> = (0..np).map(|k| self.mass[k][c]).collect();
            match (pin.kind, pin.tp_dest.and_then(|k| self.tp_mix.get(&k))) {
                (2, Some((alpha, t))) => {
                    let (alpha, t) = (alpha.clone(), *t);
                    self.fill_mixture(c, &alpha, t);
                }
                _ if pin.phase == self.ambient_phase => self.fill_ambient(c, pin.temp),
                _ => self.fill_pure(c, pin.phase, pin.temp),
            }
            for k in 0..np {
                self.boundary_flux[k] += (self.mass[k][c] - before[k]) * a2;
            }
        }
    }

    /// Pression d'un évent de pression `p` (maille c) : p − ½ ρ w², ρ celle du fluide ambiant, w la plus grande vitesse à laquelle
    /// le fluide SORT de la maille par l'une de ses faces (0 s'il y entre partout) — comme au bord ouvert, le fluide du dehors qui
    /// entre dans le domaine a pour pression TOTALE celle du dehors (sans quoi un filet rapide recevrait plus d'énergie que ses
    /// voisins et s'emballerait).
    pub(crate) fn vent_pressure(&self, c: usize, p: f64) -> f64 {
        self.reservoir_pressure(c, p, self.ambient_density(p))
    }

    /// p − ½ ρ w² d'une réserve de pression totale p et de masse volumique ρ (évent, réserve d'émetteur), w comme dans `vent_pressure`
    pub(crate) fn reservoir_pressure(&self, c: usize, p: f64, rho: f64) -> f64 {
        let (i, j) = (c % self.nx, c / self.nx);
        let w = [self.u[self.uidx(i + 1, j)], -self.u[self.uidx(i, j)], self.v[self.vidx(i, j + 1)], -self.v[self.vidx(i, j)]]
            .into_iter()
            .fold(0.0f64, f64::max);
        p - 0.5 * rho * w * w
    }

    /// masse volumique du fluide de remplissage d'une cellule épinglée (sa phase, ou le fluide ambiant) à la pression p
    pub(crate) fn pin_density(&self, pin: &PinInfo, p: f64) -> f64 {
        if pin.phase == self.ambient_phase {
            let a = self.ambient_alpha();
            (0..self.reg.phases.len()).map(|k| a[k] * self.reg.phases[k].rho(p, pin.temp)).sum()
        } else {
            self.reg.phases[pin.phase].rho(p, pin.temp)
        }
    }

    /// pression du fluide qui entoure la cellule c : moyenne de ses voisines fluides non épinglées (None s'il n'y en a pas)
    pub(crate) fn surrounding_pressure(&self, c: usize) -> Option<f64> {
        let (nx, ny) = (self.nx, self.ny);
        let (i, j) = (c % nx, c / nx);
        let (mut sum, mut cnt) = (0.0, 0.0);
        let mut add = |d: usize| {
            if !self.is_solid(d) && self.pin[d].is_none() {
                sum += self.p[d];
                cnt += 1.0;
            }
        };
        if i > 0 {
            add(c - 1);
        }
        if i + 1 < nx {
            add(c + 1);
        }
        if j > 0 {
            add(c - nx);
        }
        if j + 1 < ny {
            add(c + nx);
        }
        (cnt > 0.0).then(|| sum / cnt)
    }

    /// Faces entre un évent et une maille fluide qui n'en est pas un : comme celles d'un bord ouvert, l'advection de la quantité de
    /// mouvement ne les touche pas (elle verrait le fluide partir du repos dans la maille de l'évent, et compterait une perte de
    /// plus, 1.25 ½ ρ u² en tout au lieu de ½ ρ u² dans une gaine) : leur vitesse avant les forces reste celle du début du pas,
    /// `self.u`, `self.v`. La perte de Bernoulli de l'entrée est dans la pression de l'évent (`vent_pressure`).
    pub(crate) fn keep_vent_faces(&self, us: &mut [f64], vs: &mut [f64]) {
        let vent = |c: usize| matches!(self.special[c], Some(MpEffect::Vent { .. })) && !self.is_solid(c);
        if !(0..self.nx * self.ny).any(vent) {
            return;
        }
        let (nx, ny) = (self.nx, self.ny);
        for j in 0..ny {
            for i in 1..nx {
                let (a, b) = (self.idx(i - 1, j), self.idx(i, j));
                if vent(a) != vent(b) && !self.is_solid(a) && !self.is_solid(b) {
                    let f = self.uidx(i, j);
                    us[f] = self.u[f];
                }
            }
        }
        for j in 1..ny {
            for i in 0..nx {
                let (a, b) = (self.idx(i, j - 1), self.idx(i, j));
                if vent(a) != vent(b) && !self.is_solid(a) && !self.is_solid(b) {
                    let f = self.vidx(i, j);
                    vs[f] = self.v[f];
                }
            }
        }
    }

    /// Après l'advection : enregistre la composition absorbée par chaque GROUPE de téléporteurs (toutes les sources d'une même
    /// destination : masses et énergies additionnées, puis composition et température du mélange), réémise dans sa zone.
    pub(crate) fn absorb_teleporters(&mut self) {
        let np = self.reg.phases.len();
        let amb = self.ambient_alpha();
        let mut acc: Vec<(usize, Vec<f64>, f64, f64)> = vec![]; // (dest, Σ masses absorbées, Σ énergie absorbée, p moyenne pondérée)
        for c in 0..self.nx * self.ny {
            let Some(PinInfo { kind: 1, tp_dest: Some(dest), .. }) = self.pin[c] else { continue };
            let (p, ta) = (self.p[c], self.t_ambient);
            // contenu de remplissage (fluide ambiant) à soustraire
            let base: Vec<f64> = (0..np).map(|k| amb[k] * self.reg.phases[k].rho(p, ta)).collect();
            let e_base: f64 = (0..np).map(|k| base[k] * self.reg.phases[k].e_int(ta)).sum();
            let ma: Vec<f64> = (0..np).map(|k| (self.mass[k][c] - base[k]).max(0.0)).collect();
            let tot: f64 = ma.iter().sum();
            if tot < 1e-9 {
                continue;
            }
            let e_abs = self.e[c] - e_base;
            let g = match acc.iter().position(|g| g.0 == dest) {
                Some(g) => g,
                None => {
                    acc.push((dest, vec![0.0; np], 0.0, 0.0));
                    acc.len() - 1
                }
            };
            for k in 0..np {
                acc[g].1[k] += ma[k];
            }
            acc[g].2 += e_abs;
            acc[g].3 += p * tot;
        }
        for (dest, ma, e_abs, pw) in acc {
            let tot: f64 = ma.iter().sum();
            let p = pw / tot;
            let t = super::multiphase::temp_from_masses(&self.reg.phases, ma.iter().copied(), e_abs).clamp(100.0, 3000.0);
            let vols: Vec<f64> = (0..np).map(|k| ma[k] / self.reg.phases[k].rho(p, t)).collect();
            let vsum: f64 = vols.iter().sum();
            if vsum > 0.0 {
                self.tp_mix.insert(dest, (vols.iter().map(|v| v / vsum).collect::<Vec<f64>>(), t));
            }
        }
    }

    /// Côté du domaine d'une face de bord (dir, fi, fj) : 0 gauche, 1 droite, 2 bas, 3 haut.
    fn boundary_side(dir: usize, fi: usize, fj: usize) -> usize {
        if dir == 0 {
            if fi == 0 { 0 } else { 1 }
        } else if fj == 0 {
            2
        } else {
            3
        }
    }

    /// Pression imposée du fluide qui ENTRE par la face de bord (dir, fi, fj) : celle de l'entrée supersonique du côté, s'il en a
    /// une.
    pub(crate) fn inlet_pressure(&self, dir: usize, fi: usize, fj: usize) -> Option<f64> {
        let side = Self::boundary_side(dir, fi, fj);
        match self.inlet[side] {
            Some(inl) if self.bc[side] == Bc::Wall && inl.p.is_finite() && !inl.free => Some(inl.p),
            _ => None,
        }
    }

    /// (fractions volumiques, T) du fluide qui ENTRE par la face de bord (dir, fi, fj) : celui de l'entrée du côté concerné, sinon
    /// l'ambiant.
    pub(crate) fn ghost_source(&self, dir: usize, fi: usize, fj: usize) -> (Vec<f64>, f64) {
        let side = Self::boundary_side(dir, fi, fj);
        match self.inlet[side] {
            Some(inl) if self.bc[side] == Bc::Wall => {
                let k = inl.phase.min(self.reg.phases.len() - 1);
                if k == self.ambient_phase {
                    (self.ambient_alpha(), inl.temp)
                } else {
                    ((0..self.reg.phases.len()).map(|j| if j == k { 1.0 } else { 0.0 }).collect(), inl.temp)
                }
            }
            _ => (self.ambient_alpha(), self.t_ambient),
        }
    }

    // ---------------------------------------------------------------- thermique des solides
    /// Chauffages (e += P·dt) et solides isothermes (T imposée), avant la conduction.
    pub(crate) fn apply_thermal_sources(&mut self, dt: f64) {
        // chauffage au pinceau : apport progressif pendant le temps simulé (un dépôt instantané de chaleur dans un liquide est un chauffage
        // à volume constant : ~1 MPa/K dans l'eau, l'équivalent d'une explosion)
        self.relax_heat_targets(dt);
        self.heat_fluid_heaters(dt);
        self.heat_hot_gauzes(dt);
        for c in 0..self.nx * self.ny {
            if !self.is_solid(c) {
                continue;
            }
            match self.thermal[c] {
                MpThermal::Heater(w) => {
                    self.e[c] += w * dt;
                    self.energy_input += w * dt * self.dx * self.dx;
                }
                MpThermal::Isothermal(t) => {
                    let s = &self.reg.solids[self.solid[c] as usize];
                    self.e[c] = s.rho_cp() * t;
                    self.temp[c] = t;
                }
                MpThermal::Passive => {}
            }
        }
    }

    /// Chauffe-fluides (`MpEffect::FluidHeater`) : w dt par unité de volume de la maille, partagés entre les groupes présents au
    /// prorata de leur capacité calorifique ; énergie comptée dans `energy_input`.
    pub(crate) fn heat_fluid_heaters(&mut self, dt: f64) {
        if !self.special.iter().any(|s| matches!(s, Some(MpEffect::FluidHeater { .. }))) {
            return;
        }
        let a2 = self.dx * self.dx;
        let ng = self.groups.len();
        for c in 0..self.nx * self.ny {
            let Some(MpEffect::FluidHeater { w }) = self.special[c] else { continue };
            if self.is_solid(c) {
                continue;
            }
            let mut cap = [0.0f64; super::phases::MAX_PHASES];
            let mut sum = 0.0;
            for g in 0..ng {
                if self.group_mass(g, c) > 0.0 {
                    cap[g] = self.group_cap_at(g, c, self.tg[g][c]).max(0.0);
                    sum += cap[g];
                }
            }
            if !(sum > 0.0) {
                continue;
            }
            for g in 0..ng {
                let d = w * dt * cap[g] / sum;
                if d != 0.0 && d.is_finite() {
                    self.eg[g][c] += d;
                    self.energy_input += d * a2;
                }
            }
            self.cell_sync(c);
        }
    }

    /// Grilles chaudes (`MpEffect::HotGauze`) : par maille, Re = ρ |u| d/μ (vitesse au centre, moyenne de ses faces, propriétés du
    /// mélange de la maille), Nu = 0.24 + 0.56 Re^0.45 (0.48 Re^0.51 au-delà de Re = 44 ; Collis & Williams 1959), coefficient
    /// d'équilibre G = π k Nu/(e dx) — dx/e fils par maille, chacun π k Nu par mètre et par kelvin —, que h suit avec le retard
    /// τ = 0.2 d/max(|u|, 1 mm/s) : h ← G + (h − G) e^(−dt/τ). Chaleur du pas, implicite (stable à tout pas) : la maille, de
    /// capacité C, va vers t comme dT/dt = h (t − T)/C, soit C (t − T)(1 − e^(−h dt/C)) par m³, partagée entre ses groupes au
    /// prorata de leur capacité ; comptée dans `energy_input`.
    pub(crate) fn heat_hot_gauzes(&mut self, dt: f64) {
        if !self.special.iter().any(|s| matches!(s, Some(MpEffect::HotGauze { .. }))) {
            return;
        }
        let (nx, dx) = (self.nx, self.dx);
        let a2 = dx * dx;
        let ng = self.groups.len();
        for c in 0..self.nx * self.ny {
            let Some(MpEffect::HotGauze { t: ts, d, e, h }) = self.special[c] else { continue };
            if self.is_solid(c) {
                continue;
            }
            let (i, j) = (c % nx, c / nx);
            let u = 0.5 * (self.u[self.uidx(i, j)] + self.u[self.uidx(i + 1, j)]);
            let v = 0.5 * (self.v[self.vidx(i, j)] + self.v[self.vidx(i, j + 1)]);
            let speed = u.hypot(v);
            let (rho, mu, k) = (self.rho_mix[c], self.mu_cell[c].max(1e-12), self.k_cell[c].max(0.0));
            let re = rho * speed * d / mu;
            let nu = if re <= 44.0 { 0.24 + 0.56 * re.powf(0.45) } else { 0.48 * re.powf(0.51) };
            let g_eq = std::f64::consts::PI * k * nu / (e * dx);
            let tau = 0.2 * d / speed.max(1e-3);
            let h = if h.is_finite() { g_eq + (h - g_eq) * (-dt / tau).exp() } else { g_eq };
            self.special[c] = Some(MpEffect::HotGauze { t: ts, d, e, h });
            let mut cap = [0.0f64; super::phases::MAX_PHASES];
            let mut sum = 0.0;
            for g in 0..ng {
                if self.group_mass(g, c) > 0.0 {
                    cap[g] = self.group_cap_at(g, c, self.tg[g][c]).max(0.0);
                    sum += cap[g];
                }
            }
            if !(sum > 0.0) || !(h > 0.0) {
                continue;
            }
            let q = sum * (ts - self.temp[c]) * (1.0 - (-h * dt / sum).exp());
            for g in 0..ng {
                let dq = q * cap[g] / sum;
                if dq != 0.0 && dq.is_finite() {
                    self.eg[g][c] += dq;
                    self.energy_input += dq * a2;
                }
            }
            self.cell_sync(c);
        }
    }

    // ---------------------------------------------------------------- accélérateurs
    /// Ajoute dt × a aux faces adjacentes à un accélérateur (moyenne des accélérateurs adjacents, pas des cellules voisines).
    pub(crate) fn add_accelerators(&self, dt: f64, us: &mut [f64], vs: &mut [f64]) {
        let (nx, ny) = (self.nx, self.ny);
        if !self.special.iter().any(|s| matches!(s, Some(MpEffect::Accelerator { .. }))) {
            return;
        }
        let acc = |c: usize| -> Option<(f64, f64)> {
            match self.special[c] {
                Some(MpEffect::Accelerator { ax, ay }) if !self.is_solid(c) => Some((ax, ay)),
                _ => None,
            }
        };
        for j in 0..ny {
            for i in 1..nx {
                let (mut sum, mut cnt) = (0.0, 0.0);
                for c in [self.idx(i - 1, j), self.idx(i, j)] {
                    if let Some((ax, _)) = acc(c) {
                        sum += ax;
                        cnt += 1.0;
                    }
                }
                if cnt > 0.0 && !self.is_solid(self.idx(i - 1, j)) && !self.is_solid(self.idx(i, j)) {
                    us[j * (nx + 1) + i] += dt * sum / cnt;
                }
            }
        }
        for j in 1..ny {
            for i in 0..nx {
                let (mut sum, mut cnt) = (0.0, 0.0);
                for c in [self.idx(i, j - 1), self.idx(i, j)] {
                    if let Some((_, ay)) = acc(c) {
                        sum += ay;
                        cnt += 1.0;
                    }
                }
                if cnt > 0.0 && !self.is_solid(self.idx(i, j - 1)) && !self.is_solid(self.idx(i, j)) {
                    vs[j * nx + i] += dt * sum / cnt;
                }
            }
        }
    }

    // ---------------------------------------------------------------- couches éponges, ventilateurs
    /// Ajoute aux faces d'une couche éponge dt × (−σ (u − u_cible)), implicite : −σ dt (u − u_cible) / (1 + σ dt), avec u la vitesse
    /// du début du pas (`self.u`, `self.v`) — seule, la vitesse devient (u + σ dt u_cible) / (1 + σ dt), stable à tout pas ; au repos,
    /// rien ne change (l'équilibre hydrostatique non plus : la gravité n'est pas amortie). Une face prend la moyenne de ses deux
    /// mailles, 0 pour une maille hors de l'éponge (le taux monte d'une demi-maille à l'entrée de la zone). Aux faces d'un
    /// ventilateur, la même force mais explicite, dt σ (u_cible − u) : en régime établi, la force est σ (u_cible − u) exactement (le
    /// pas est borné à 1/σ, `fan_dt_bound`) ; dans les tables, son taux est compté négatif (le GPU les reçoit ainsi).
    pub(crate) fn add_sponges(&self, dt: f64, us: &mut [f64], vs: &mut [f64]) {
        if !self.special.iter().any(|s| matches!(s, Some(MpEffect::Sponge { .. } | MpEffect::Fan { .. }))) {
            return;
        }
        let (nx, ny) = (self.nx, self.ny);
        // (σ, σ ux, σ uy) de la maille ; −σ pour un ventilateur
        let sp = |c: usize| -> [f64; 3] {
            match self.special[c] {
                Some(MpEffect::Sponge { rate, ux, uy }) if !self.is_solid(c) => [rate, rate * ux, rate * uy],
                Some(MpEffect::Fan { rate, ux, uy }) if !self.is_solid(c) => [-rate, -rate * ux, -rate * uy],
                _ => [0.0; 3],
            }
        };
        let damp = |u: f64, a: [f64; 3], b: [f64; 3], k: usize| -> f64 {
            let s = 0.5 * (a[0] + b[0]);
            if s > 0.0 {
                -dt * (s * u - 0.5 * (a[k] + b[k])) / (1.0 + s * dt)
            } else {
                dt * (s * u - 0.5 * (a[k] + b[k]))
            }
        };
        for j in 0..ny {
            for i in 1..nx {
                let (a, b) = (self.idx(i - 1, j), self.idx(i, j));
                let (sa, sb) = (sp(a), sp(b));
                if sa[0] + sb[0] != 0.0 && !self.is_solid(a) && !self.is_solid(b) {
                    let f = j * (nx + 1) + i;
                    us[f] += damp(self.u[f], sa, sb, 1);
                }
            }
        }
        for j in 1..ny {
            for i in 0..nx {
                let (a, b) = (self.idx(i, j - 1), self.idx(i, j));
                let (sa, sb) = (sp(a), sp(b));
                if sa[0] + sb[0] != 0.0 && !self.is_solid(a) && !self.is_solid(b) {
                    let f = j * nx + i;
                    vs[f] += damp(self.v[f], sa, sb, 2);
                }
            }
        }
    }
}

impl MultiphaseSim {
    /// Pas maximal des ventilateurs : 1/σ du plus fort (leur force explicite reste stable et sans dépassement) ; l'infini sans
    /// ventilateur.
    pub(crate) fn fan_dt_bound(&self) -> f64 {
        let s = self.special.iter().fold(0.0f64, |m, s| match s {
            Some(MpEffect::Fan { rate, .. }) => m.max(*rate),
            _ => m,
        });
        if s > 0.0 { 1.0 / s } else { f64::INFINITY }
    }
}

pub(crate) type TpMix = HashMap<usize, (Vec<f64>, f64)>;

/// Faces à vitesse imposée en construction (voir `special_tables`).
struct FixedFaces<'a> {
    nx: usize,
    ny: usize,
    solid: &'a [i32],
    pf_u: Vec<f64>,
    pf_v: Vec<f64>,
}

impl FixedFaces<'_> {
    fn free(&self, a: isize, b: isize) -> bool {
        a >= 0 && b >= 0 && (a as usize) < self.nx && (b as usize) < self.ny && self.solid[b as usize * self.nx + a as usize] < 0
    }
    /// vitesse normale `s` ALGÉBRIQUE VERS L'EXTÉRIEUR de la cellule (s < 0 : aspiration) sur ses faces ouvertes
    fn fix_faces(&mut self, i: usize, j: usize, s: f64) {
        let (nx, ii, jj) = (self.nx, i as isize, j as isize);
        if self.free(ii - 1, jj) {
            self.pf_u[j * (nx + 1) + i] = -s;
        }
        if self.free(ii + 1, jj) {
            self.pf_u[j * (nx + 1) + i + 1] = s;
        }
        if self.free(ii, jj - 1) {
            self.pf_v[j * nx + i] = -s;
        }
        if self.free(ii, jj + 1) {
            self.pf_v[(j + 1) * nx + i] = s;
        }
    }
    /// Pompe : vitesse (vx, vy) imposée sur les faces vers des voisines fluides, vx sur les faces de u, vy sur celles de v (les faces
    /// communes à deux mailles de la pompe reçoivent la même valeur).
    fn fix_pump(&mut self, i: usize, j: usize, vx: f64, vy: f64) {
        let (nx, ii, jj) = (self.nx, i as isize, j as isize);
        if self.free(ii - 1, jj) {
            self.pf_u[j * (nx + 1) + i] = vx;
        }
        if self.free(ii + 1, jj) {
            self.pf_u[j * (nx + 1) + i + 1] = vx;
        }
        if self.free(ii, jj - 1) {
            self.pf_v[j * nx + i] = vy;
        }
        if self.free(ii, jj + 1) {
            self.pf_v[(j + 1) * nx + i] = vy;
        }
    }
    /// Émetteur : buse. La composante sortante (vx, vy) est imposée sur les faces concernées et TOUTES les autres faces ouvertes sont
    /// fermées (vitesse nulle) : le débit émis est exactement ρ·|v|·dx, sans fuite latérale ni aspiration par l'amont. Un émetteur de
    /// vitesse nulle laisse ses faces libres (réservoir à la pression du voisinage).
    fn fix_nozzle(&mut self, i: usize, j: usize, vx: f64, vy: f64) {
        if vx == 0.0 && vy == 0.0 {
            return;
        }
        let (nx, ii, jj) = (self.nx, i as isize, j as isize);
        if self.free(ii - 1, jj) {
            self.pf_u[j * (nx + 1) + i] = vx.min(0.0);
        }
        if self.free(ii + 1, jj) {
            self.pf_u[j * (nx + 1) + i + 1] = vx.max(0.0);
        }
        if self.free(ii, jj - 1) {
            self.pf_v[j * nx + i] = vy.min(0.0);
        }
        if self.free(ii, jj + 1) {
            self.pf_v[(j + 1) * nx + i] = vy.max(0.0);
        }
    }
}
