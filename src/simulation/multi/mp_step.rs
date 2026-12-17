//! Boucle de temps du solveur multiphasique.
//!
//! Ordre d'un pas :
//!  1. refresh (T, α, ρ, μ, k depuis m, e, p)         5. refresh (ρ de l'état advecté)
//!  2. vitesse : advection MacCormack + forces → u*   6. pression implicite → pⁿ⁺¹, uⁿ⁺¹
//!  3. (m_k, e) : advection PLIC conservative (uⁿ)    7. travail −p∇·u, refresh final
//!  4. conduction, diffusion des espèces miscibles, réactions (accroche), changement de phase (source de volume)
//! dt est limité par l'advection (CFL), la gravité, la tension de surface (Brackbill) et la viscosité — PAS par l'acoustique.

use std::time::Instant;

use super::multiphase::MultiphaseSim;

/// Diagnostic : cellule sondée par `step_raw` après chaque étape (usize::MAX = aucune). Affiche T et e massique de chaque groupe, masses,
/// p, fermeture Σ m/ρ − 1 et vitesse max des faces : repère l'étape qui fait diverger une cellule.
/// croissance maximale du pas de temps d'un pas au suivant (voir `choose_dt`). ×1.25 était trop serré : après un pas refait (dt/4),
/// le pas ne remontait pas assez vite et les retours arrière s'enchaînaient (braséro : dt jusqu'à 1.5e-6 s)
pub(crate) const DT_GROWTH: f64 = 2.0;
/// déplacement maximal par défaut de la surface d'un corps libre par pas, en mailles (réglage `cfl_bodies`, voir `choose_dt`)
pub(crate) const FREE_BODY_CFL: f64 = 0.15;
/// pas de temps (s) en dessous duquel la simulation s'arrête (`diverged`), quand ce n'est pas l'appelant qui l'a borné si court : une
/// vitesse qui s'emballe vers `speed_limit` fait accepter des pas toujours plus courts sans jamais d'état invalide, et le temps
/// n'avançait plus (dt de 1e-20 s, sans message)
pub const DT_COLLAPSE: f64 = 1e-12;

pub(crate) static PROBE_CELL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

pub const P_REFRESH: usize = 0;
pub const P_FORCES: usize = 1;
pub const P_ADVECT_MASS: usize = 2;
pub const P_ADVECT_MOM: usize = 3;
pub const P_CONDUCT: usize = 4;
pub const P_SPECIES: usize = 5;
pub const P_CHEM: usize = 6;
pub const P_PHASE: usize = 7;
pub const P_PRESSURE: usize = 8;
pub const P_OTHER: usize = 9;
/// solveur GPU résident : pas complet (encodage, calcul GPU et relecture des scalaires de contrôle)
pub const P_GPU: usize = 10;
pub const PROFILE_NAMES: [&str; 11] = [
    "propriétés (refresh)",
    "forces (gravité, tension, viscosité)",
    "advection masse / énergie (PLIC)",
    "advection quantité de mouvement",
    "conduction thermique",
    "diffusion des espèces",
    "chimie + rayonnement",
    "changement de phase",
    "pression (Newton + PCG)",
    "divers (cellules spéciales, dt)",
    "GPU : pas complet (calcul + attente)",
];

/// Temps passé dans chaque partie du pas (secondes cumulées depuis la dernière remise à zéro).
#[derive(Clone, Debug, Default)]
pub struct StepProfile {
    pub secs: [f64; 11],
    pub steps: usize,
}

impl StepProfile {
    pub fn total(&self) -> f64 {
        self.secs.iter().sum()
    }
    /// (nom, ms par pas, part du total)
    pub fn report(&self) -> Vec<(&'static str, f64, f64)> {
        let tot = self.total().max(1e-30);
        let n = self.steps.max(1) as f64;
        (0..PROFILE_NAMES.len()).map(|k| (PROFILE_NAMES[k], 1e3 * self.secs[k] / n, self.secs[k] / tot)).collect()
    }
}

pub(crate) struct Snapshot {
    mass: Vec<Vec<f64>>, alpha: Vec<Vec<f64>>, e: Vec<f64>, temp: Vec<f64>, p: Vec<f64>, u: Vec<f64>, v: Vec<f64>,
    u_prev: Vec<f64>, v_prev: Vec<f64>,
    q_u: Vec<f64>, q_v: Vec<f64>, sigma: Vec<f64>, skel: Vec<bool>,
    eg: Vec<Vec<f64>>, tg: Vec<Vec<f64>>,
    rho_mix: Vec<f64>, mu_cell: Vec<f64>, k_cell: Vec<f64>, boundary_flux: Vec<f64>, transferred: Vec<f64>, frozen: Vec<f64>, fusion_front: Vec<Vec<f64>>,
    energy_input: f64, tp_mix: super::mp_cells::TpMix,
    flame_factor: Vec<f64>, heat_release: Vec<f64>, chem_heat: f64, radiated: f64, reacted: Vec<f64>, dt_chem: f64,
    mfx: Vec<f64>, mfy: Vec<f64>, m_tot_old: Vec<f64>, flux_acc: Vec<f64>,
    time: f64, last_dt: f64, last_pressure_iters: usize, step_count: usize,
    dt_phase: f64, pressure_clamped: Vec<bool>,
    /// relevés du dernier pas (itérations, chaleur du frottement des grains, volume du changement de phase) : un pas refusé ne les
    /// laisse pas derrière lui (`a_refused_step_leaves_the_state_exactly_as_it_was`)
    last_newton_iters: usize, last_friction_iters: usize, friction_heat: f64, viscous_heat: f64, pc_dvol: Vec<Vec<f64>>,
    /// corps rigides (vide sans corps ; leurs fractions et faces se recalculent depuis leur position) et ressorts de leurs contacts
    bodies: Vec<super::mp_bodies::RigidBody>,
    contact_springs: Vec<super::mp_contacts::ContactSpring>,
    /// mécanismes (angle et vitesse de leur arbre)
    mechanisms: Vec<super::mp_mechanism::Mechanism>,
    /// liaisons : cible d'un moteur et rupture, que fait avancer le pas
    joints: Vec<super::mp_links::Joint>,
    /// forces sur les corps de la dernière projection : un mécanisme libre avance avec elles au pas suivant (un pas refait gardait
    /// celles, NaN, du pas raté)
    body_force: Vec<[f64; 3]>,
    body_force_visc: Vec<[f64; 3]>,
    body_contact: Vec<[f64; 3]>,
    body_applied: Vec<[f64; 3]>,
    body_links: Vec<[f64; 3]>,
    diag: super::multiphase::NumDiag,
    dissolved: Vec<f64>,
}

impl MultiphaseSim {
    pub fn choose_dt(&self) -> f64 {
        let n = self.nx * self.ny;
        let dx = self.dx;
        // corps à mouvement imposé : la vitesse de leur surface entre dans le CFL
        let umax = if self.has_moving_bodies() { self.max_speed().max(self.body_surface_speed()) } else { self.max_speed() };
        let mut dt = self.dt_max.min(self.dt_chem).min(self.dt_phase).min(self.burn_dt_bound()).min(self.front_dt_bound()).min(self.fan_dt_bound());
        // chauffage au pinceau : au plus ~20 K par pas (dilatation thermique progressive des liquides, ébullition suivie pas à pas)
        let gap = self.heat_gap();
        if gap > 0.0 {
            dt = dt.min((self.heat_tau * 20.0 / gap).max(1e-6));
        }
        dt = dt.min(self.cfl * dx / umax.max(1e-9));
        // borne acoustique, en option (FORLATER.md S2) : (u_max + c_max) dt/dx ≤ cfl_acoustic, le son du schéma (implicite) résolu
        if self.cfl_acoustic > 0.0 {
            let c = self.max_sound_speed();
            if c > 0.0 {
                dt = dt.min(self.cfl_acoustic * dx / (umax + c));
            }
        }
        // corps libres : leur surface ne parcourt pas plus de `cfl_bodies` maille par pas (0.15) — au-delà, l'écart entre le volume
        // que la projection anticipe (linéarisé) et celui que le corps balaie vraiment faisait osciller une cuve fermée de liquide
        // (±26 kPa à 0.33 maille par pas)
        if self.has_free_bodies() {
            let vmax = self.bodies.iter().filter(|b| b.is_free()).map(|b| b.vel[0].hypot(b.vel[1]) + b.omega.abs() * b.shape.radius()).fold(0.0, f64::max);
            dt = dt.min(self.cfl_bodies * dx / vmax.max(1e-9));
            // contacts (mp_contacts.rs) : pénétration bornée près d'un obstacle
            dt = dt.min(self.contact_dt_bound());
            // ressorts (mp_links.rs) : au moins `spring_steps` pas par période
            dt = dt.min(self.spring_dt_bound());
        }
        // grains : la dérive explicite ne traverse pas plus de `cfl_grains` maille par pas (0.5) ; percolation : |q| dt ≤ 0.4 du
        // fluide amont
        let w = if self.has_granular() { self.max_settling_speed() } else { 0.0 }.max(self.max_darcy_speed());
        if w > 0.0 {
            dt = dt.min(self.cfl_grains * dx / w);
        }
        // flamme présente (facteur d'épaississement du pas précédent) : borne de pas propre aux flammes
        if self.flames_active() && self.flame_factor.iter().any(|&f| f > 1.0) {
            dt = dt.min(self.cfl_flame * dx / self.flame_speed_floor);
        }
        let g = (self.gravity[0].powi(2) + self.gravity[1].powi(2)).sqrt();
        if g > 0.0 {
            dt = dt.min(0.5 * (dx / g).sqrt());
        }
        // croissance du pas bornée (×2) : les vitesses de la dernière projection, qui servent à l'advection de ce pas, ont été calculées
        // pour corriger l'erreur de volume en `last_dt` ; appliquées sur un pas 4× plus long (après un pas court imposé par la chimie),
        // elles déplacent 4× trop : une poche de gaz qui s'enflamme d'un coup était vidée à 92 % au pas suivant et son reste porté à 3800 K
        if self.last_dt > 0.0 {
            dt = dt.min(DT_GROWTH * self.last_dt);
        }
        let (mut rmin, mut rmax, mut sig) = (f64::MAX, 0.0f64, 0.0f64);
        for c in 0..n {
            if self.is_solid(c) {
                continue;
            }
            rmin = rmin.min(self.rho_mix[c]);
            rmax = rmax.max(self.rho_mix[c]);
        }
        // viscosité entièrement explicite : borne de stabilité du tenseur complet (AUDIT.md B4). Viscosité implicite : la part au-delà
        // de cette borne est résolue par `apply_implicit_viscosity`, pas de borne
        if self.viscous && !self.implicit_viscosity {
            dt = dt.min(self.explicit_viscous_dt());
        }
        // corps en mouvement (mp_bodies.rs) : la viscosité implicite ne voit pas leur vitesse ; autour d'eux le pas reste sous la borne
        // explicite, la viscosité y est entièrement explicite, calculée sur la vitesse du mélange fluide + corps (sans cela, un disque
        // qui sédimente dans l'huile faisait exploser les pas plus longs que la borne : vitesses de 6000 m/s, pas refaits sans fin).
        // Une maille entièrement couverte (`body_trace`) n'y entre pas : ses faces sont fermées, et le transport peut l'avoir vidée
        // de sa trace — sa masse volumique nulle donnait un pas nul (moteur à vilebrequin arrêté net : « divergence » sans que le pas
        // ait baissé, même à dt/1024 un pas nul restant nul)
        if self.viscous && self.implicit_viscosity && self.has_moving_bodies() {
            let (nx, ny) = (self.nx, self.ny);
            for c in 0..n {
                if self.is_solid(c) || self.mu_cell[c] <= 0.0 || self.body_trace(c) {
                    continue;
                }
                let (i, j) = (c % nx, c / nx);
                let near = |ii: isize, jj: isize| ii >= 0 && jj >= 0 && (ii as usize) < nx && (jj as usize) < ny && self.body_frac[jj as usize * nx + ii as usize] > 0.0;
                let (ii, jj) = (i as isize, j as isize);
                if !(near(ii, jj) || near(ii - 1, jj) || near(ii + 1, jj) || near(ii, jj - 1) || near(ii, jj + 1)) {
                    continue;
                }
                let mut rn = self.rho_mix[c];
                for (ok, q) in [(i > 0, c.wrapping_sub(1)), (i + 1 < nx, c + 1), (j > 0, c.wrapping_sub(nx)), (j + 1 < ny, c + nx)] {
                    if ok && !self.is_solid(q) && !self.body_trace(q) {
                        rn = rn.min(self.rho_mix[q]);
                    }
                }
                dt = dt.min(0.99 * super::mp_friction::VISC_EXPLICIT * rn * dx * dx / self.mu_cell[c]);
            }
        }
        // tension de surface : seulement des liquides effectivement présents (un liquide absent n'impose pas de pas capillaire)
        for (k, ph) in self.reg.phases.iter().enumerate() {
            if ph.sigma > sig && self.mass[k].iter().any(|&m| m > 1e-9) {
                sig = ph.sigma;
            }
        }
        // tensions entre deux liquides présents
        for &(a, b, s) in &self.reg.interfacial {
            if s > sig && self.mass[a].iter().any(|&m| m > 1e-9) && self.mass[b].iter().any(|&m| m > 1e-9) {
                sig = s;
            }
        }
        if self.surface_tension && sig > 0.0 {
            dt = dt.min(self.cap_safety * ((rmin + rmax) * dx.powi(3) / (4.0 * std::f64::consts::PI * sig)).sqrt());
        }
        dt
    }

    /// κ_eff d'une maille pour la vitesse du son : celui de la dernière projection (`sound_kappa`), sinon (avant la première, après
    /// une lecture d'état) celui de la fermeture à l'état présent, chaque groupe à sa température et adiabatique pour son compte
    /// (χ = 0 : la plus grande vitesse du son d'un mélange). Envoyé au GPU avec l'état (`upload`).
    pub(crate) fn sound_kappa_at(&self, c: usize) -> f64 {
        if self.sound_kappa.len() == self.nx * self.ny {
            return self.sound_kappa[c];
        }
        if self.is_solid(c) || self.pinned(c) || self.body_trace(c) {
            return 0.0;
        }
        let ng = self.groups.len().min(super::phases::MAX_PHASES);
        const MP: usize = super::phases::MAX_PHASES;
        let (mut t, mut ga, mut wp) = ([0.0f64; MP], [0.0f64; MP], [0.0f64; MP]);
        for g in 0..ng {
            t[g] = self.tg[g][c];
        }
        self.cell_closure_g(c, self.p[c], &t[..ng], 0.0, &mut ga[..ng], &mut wp[..ng]).1
    }

    /// Plus grande vitesse du son du schéma, c = √(place / (ρ κ_eff)), κ_eff de `sound_kappa_at` ; mailles fluides seulement (ni
    /// épinglées ni couvertes par un corps). Miroir de `k_red_dt` (GPU).
    pub(crate) fn max_sound_speed(&self) -> f64 {
        let n = self.nx * self.ny;
        let mut c2 = 0.0f64;
        for c in 0..n {
            if self.is_solid(c) || self.pinned(c) || self.body_trace(c) {
                continue;
            }
            let k = self.sound_kappa_at(c);
            if !(k > 1e-29) || !(self.rho_mix[c] > 0.0) {
                continue;
            }
            c2 = c2.max(self.fluid_room(c) / (self.rho_mix[c] * k));
        }
        c2.sqrt()
    }

    /// État physiquement exploitable ? (aucun NaN/∞, T dans [50 ; 5000] K, masses ≥ 0, p ≥ 0 dans le fluide, vitesses < speed_limit,
    /// corps et mécanismes finis)
    pub fn state_is_sane(&self) -> bool {
        let n = self.nx * self.ny;
        if !self.u.iter().chain(self.v.iter()).all(|x| x.is_finite() && x.abs() <= self.speed_limit) {
            return false;
        }
        // corps et mécanismes : pose et vitesse finies (un corps en NaN ne couvre plus rien, et le fluide continuait sans lui)
        if !self.bodies.iter().all(|b| b.pos.iter().chain(&b.vel).all(|x| x.is_finite()) && b.angle.is_finite() && b.omega.is_finite())
            || !self.mechanisms.iter().all(|m| m.theta.is_finite() && m.omega.is_finite())
        {
            return false;
        }
        for c in 0..n {
            if !self.temp[c].is_finite() || !self.e[c].is_finite() || !self.p[c].is_finite() {
                return false;
            }
            if self.solid[c] >= 0 {
                continue;
            }
            if self.temp[c] < self.t_min || self.temp[c] > self.t_max || self.p[c] < 0.0 {
                return false;
            }
            // température de chaque groupe présent
            for g in 0..self.groups.len() {
                if self.group_mass(g, c) > 0.0 {
                    let t = self.tg[g][c];
                    if !t.is_finite() || t < self.t_min || t > self.t_max || !self.eg[g][c].is_finite() {
                        return false;
                    }
                }
            }
            for k in 0..self.mass.len() {
                let m = self.mass[k][c];
                if !m.is_finite() || m < -1e-6 {
                    return false;
                }
            }
        }
        true
    }

    /// Nombre de Courant des vitesses produites par le pas ≤ `cfl_reject` ?
    fn courant_ok(&self, dt: f64) -> bool {
        self.max_speed() * dt <= self.cfl_reject * self.dx
    }

    fn snapshot(&self) -> Snapshot {
        Snapshot {
            mass: self.mass.clone(), alpha: self.alpha.clone(), e: self.e.clone(), temp: self.temp.clone(), p: self.p.clone(),
            eg: self.eg.clone(), tg: self.tg.clone(),
            u: self.u.clone(), v: self.v.clone(), u_prev: self.u_prev.clone(), v_prev: self.v_prev.clone(), rho_mix: self.rho_mix.clone(), mu_cell: self.mu_cell.clone(), k_cell: self.k_cell.clone(),
            q_u: self.q_u.clone(), q_v: self.q_v.clone(), sigma: self.sigma.clone(), skel: self.skel.clone(),
            boundary_flux: self.boundary_flux.clone(), transferred: self.transferred.clone(), frozen: self.frozen.clone(), fusion_front: self.fusion_front.clone(),
            energy_input: self.energy_input, tp_mix: self.tp_mix.clone(),
            flame_factor: self.flame_factor.clone(), heat_release: self.heat_release.clone(), chem_heat: self.chem_heat,
            radiated: self.radiated, reacted: self.reacted.clone(), dt_chem: self.dt_chem,
            mfx: self.mfx.clone(), mfy: self.mfy.clone(), m_tot_old: self.m_tot_old.clone(), flux_acc: self.flux_acc.clone(),
            time: self.time, last_dt: self.last_dt, last_pressure_iters: self.last_pressure_iters, step_count: self.step_count,
            dt_phase: self.dt_phase, pressure_clamped: self.pressure_clamped.clone(),
            last_newton_iters: self.last_newton_iters, last_friction_iters: self.last_friction_iters, friction_heat: self.friction_heat,
            viscous_heat: self.viscous_heat, pc_dvol: self.pc_dvol.clone(), diag: self.diag,
            bodies: self.bodies.clone(),
            contact_springs: self.contact_springs.clone(),
            mechanisms: self.mechanisms.clone(),
            joints: self.joints.clone(),
            body_force: self.body_force.clone(), body_force_visc: self.body_force_visc.clone(),
            body_contact: self.body_contact.clone(), body_applied: self.body_applied.clone(), body_links: self.body_links.clone(),
            dissolved: self.dissolved.clone(),
        }
    }

    /// Même instantané que `snapshot`, copié dans les tampons d'un instantané précédent (`clone_from` : sans réallocation ; AUDIT.md
    /// P6). La déstructuration complète fait refuser la compilation si un champ de `Snapshot` n'y est pas copié.
    fn capture(&self, s: &mut Snapshot) {
        let Snapshot {
            mass, alpha, e, temp, p, u, v, u_prev, v_prev, q_u, q_v, sigma, skel, eg, tg, rho_mix, mu_cell, k_cell, boundary_flux, transferred, frozen,
            fusion_front, energy_input, tp_mix, flame_factor, heat_release, chem_heat, radiated, reacted, dt_chem, mfx, mfy, m_tot_old,
            flux_acc, time, last_dt, last_pressure_iters, step_count, dt_phase, pressure_clamped, last_newton_iters, last_friction_iters,
            friction_heat, viscous_heat, pc_dvol, bodies, contact_springs, mechanisms, joints, body_force, body_force_visc,
            body_contact, body_applied, body_links, diag, dissolved,
        } = s;
        mass.clone_from(&self.mass); alpha.clone_from(&self.alpha); e.clone_from(&self.e); temp.clone_from(&self.temp); p.clone_from(&self.p);
        u.clone_from(&self.u); v.clone_from(&self.v); u_prev.clone_from(&self.u_prev); v_prev.clone_from(&self.v_prev); q_u.clone_from(&self.q_u); q_v.clone_from(&self.q_v); sigma.clone_from(&self.sigma);
        skel.clone_from(&self.skel); eg.clone_from(&self.eg); tg.clone_from(&self.tg);
        rho_mix.clone_from(&self.rho_mix); mu_cell.clone_from(&self.mu_cell); k_cell.clone_from(&self.k_cell);
        boundary_flux.clone_from(&self.boundary_flux); transferred.clone_from(&self.transferred); frozen.clone_from(&self.frozen);
        fusion_front.clone_from(&self.fusion_front);
        *energy_input = self.energy_input; tp_mix.clone_from(&self.tp_mix);
        flame_factor.clone_from(&self.flame_factor); heat_release.clone_from(&self.heat_release); *chem_heat = self.chem_heat;
        *radiated = self.radiated; reacted.clone_from(&self.reacted); *dt_chem = self.dt_chem;
        mfx.clone_from(&self.mfx); mfy.clone_from(&self.mfy); m_tot_old.clone_from(&self.m_tot_old); flux_acc.clone_from(&self.flux_acc);
        *time = self.time; *last_dt = self.last_dt; *last_pressure_iters = self.last_pressure_iters; *step_count = self.step_count;
        *dt_phase = self.dt_phase; pressure_clamped.clone_from(&self.pressure_clamped);
        *last_newton_iters = self.last_newton_iters; *last_friction_iters = self.last_friction_iters; *friction_heat = self.friction_heat;
        *viscous_heat = self.viscous_heat; pc_dvol.clone_from(&self.pc_dvol); *diag = self.diag;
        bodies.clone_from(&self.bodies);
        contact_springs.clone_from(&self.contact_springs);
        mechanisms.clone_from(&self.mechanisms);
        joints.clone_from(&self.joints);
        body_force.clone_from(&self.body_force); body_force_visc.clone_from(&self.body_force_visc);
        body_contact.clone_from(&self.body_contact); body_applied.clone_from(&self.body_applied); body_links.clone_from(&self.body_links);
        dissolved.clone_from(&self.dissolved);
    }

    fn restore(&mut self, s: &Snapshot) {
        self.mass.clone_from(&s.mass); self.alpha.clone_from(&s.alpha); self.e.clone_from(&s.e); self.temp.clone_from(&s.temp);
        self.eg.clone_from(&s.eg); self.tg.clone_from(&s.tg);
        self.p.clone_from(&s.p); self.u.clone_from(&s.u); self.v.clone_from(&s.v); self.rho_mix.clone_from(&s.rho_mix);
        self.u_prev.clone_from(&s.u_prev); self.v_prev.clone_from(&s.v_prev);
        self.q_u.clone_from(&s.q_u); self.q_v.clone_from(&s.q_v); self.sigma.clone_from(&s.sigma); self.skel.clone_from(&s.skel);
        self.mu_cell.clone_from(&s.mu_cell); self.k_cell.clone_from(&s.k_cell);
        self.boundary_flux.clone_from(&s.boundary_flux); self.transferred.clone_from(&s.transferred); self.frozen.clone_from(&s.frozen); self.fusion_front.clone_from(&s.fusion_front);
        self.energy_input = s.energy_input; self.tp_mix.clone_from(&s.tp_mix);
        self.flame_factor.clone_from(&s.flame_factor); self.heat_release.clone_from(&s.heat_release); self.chem_heat = s.chem_heat;
        self.radiated = s.radiated; self.reacted.clone_from(&s.reacted); self.dt_chem = s.dt_chem;
        self.mfx.clone_from(&s.mfx); self.mfy.clone_from(&s.mfy); self.m_tot_old.clone_from(&s.m_tot_old); self.flux_acc.clone_from(&s.flux_acc);
        self.time = s.time; self.last_dt = s.last_dt; self.last_pressure_iters = s.last_pressure_iters; self.step_count = s.step_count;
        self.dt_phase = s.dt_phase; self.pressure_clamped.clone_from(&s.pressure_clamped);
        self.last_newton_iters = s.last_newton_iters; self.last_friction_iters = s.last_friction_iters; self.friction_heat = s.friction_heat;
        self.viscous_heat = s.viscous_heat;
        self.pc_dvol.clone_from(&s.pc_dvol);
        self.dissolved.clone_from(&s.dissolved);
        // compteurs des garde-fous : ceux du pas annulé sont oubliés avec lui, pas les retours arrière (comptés après `restore`)
        let (rs, rc) = (self.diag.rollback_state, self.diag.rollback_courant);
        self.diag = s.diag;
        (self.diag.rollback_state, self.diag.rollback_courant) = (rs, rc);
        // (liaisons : cible des moteurs, ruptures)
        self.joints.clone_from(&s.joints);
        if self.has_bodies() || !s.bodies.is_empty() {
            // fractions et faces : fonction exacte de la position des corps
            self.bodies.clone_from(&s.bodies);
            self.contact_springs.clone_from(&s.contact_springs);
            self.mechanisms.clone_from(&s.mechanisms);
            self.body_force.clone_from(&s.body_force); self.body_force_visc.clone_from(&s.body_force_visc);
            self.body_contact.clone_from(&s.body_contact); self.body_applied.clone_from(&s.body_applied);
            self.body_links.clone_from(&s.body_links);
            self.update_body_fractions();
        }
    }

    /// Un pas de temps protégé : si l'état obtenu est invalide (NaN, T aberrante, masse négative, vitesse > speed_limit) le pas est
    /// annulé et refait avec dt/4, dt/16, … (jusqu'à dt/1024). Si rien ne passe, l'état est restauré, `diverged` passe à true et
    /// 0.0 est retourné : l'appelant doit s'arrêter (au lieu de propager des NaN dans tout le domaine). Retourne dt.
    /// Sa durée nourrit le réglage automatique du nombre de fils (`mp_par`).
    pub fn step(&mut self) -> f64 {
        let t0 = Instant::now();
        let dt = self.step_guarded();
        super::mp_par::record_step(t0.elapsed().as_secs_f64());
        dt
    }

    fn step_guarded(&mut self) -> f64 {
        if self.diverged {
            return 0.0;
        }
        // instantané dans les tampons du pas précédent (copie de l'état, sans allocation ni défauts de page : AUDIT.md P6)
        let snap = match self.snap_buf.take() {
            Some(mut s) => {
                self.capture(&mut s);
                s
            }
            None => Box::new(self.snapshot()),
        };
        let dt = self.step_guarded_from(&snap);
        self.snap_buf = Some(snap);
        dt
    }

    /// `step_guarded` depuis l'instantané `snap` de l'état courant
    fn step_guarded_from(&mut self, snap: &Snapshot) -> f64 {
        let dt_max0 = self.dt_max;
        let dt = self.step_pc();
        // (borne acoustique : un écrêtage du travail de pression hors d'une maille presque vide rend le pas invalide, FORLATER.md
        // S3)
        let sane = self.state_is_sane() && self.diag.pw_unresolved == snap.diag.pw_unresolved;
        if sane && self.courant_ok(dt) {
            if dt < DT_COLLAPSE && dt < 0.5 * dt_max0 {
                self.diverged = true;
            }
            return dt;
        }
        // cause du retour arrière, comptée (AUDIT.md C4) : état invalide, ou seulement un nombre de Courant trop grand
        let mut bad_state = !sane;
        let mut dt_try = dt;
        for _ in 0..5 {
            self.restore(&snap);
            dt_try *= 0.25;
            self.dt_max = dt_max0.min(dt_try);
            self.closure_relax_scale *= 0.25;
            self.rollbacks += 1;
            if bad_state {
                self.diag.rollback_state += 1;
            } else {
                self.diag.rollback_courant += 1;
            }
            let dt = self.step_pc();
            let sane = self.state_is_sane() && self.diag.pw_unresolved == snap.diag.pw_unresolved;
            bad_state = !sane;
            if sane && self.courant_ok(dt) {
                self.dt_max = dt_max0;
                self.closure_relax_scale = 1.0;
                if self.last_dt < DT_COLLAPSE && self.last_dt < 0.5 * dt_max0 {
                    self.diverged = true;
                }
                return self.last_dt;
            }
        }
        self.restore(&snap);
        self.dt_max = dt_max0;
        self.closure_relax_scale = 1.0;
        self.diverged = true;
        0.0
    }

    /// Pas brut, en prédicteur-correcteur si `predictor_corrector` (voir le champ). La prédiction invalide (NaN, T aberrante…) est
    /// rendue telle quelle : le filet de sécurité de `step` la refait avec dt/4.
    pub(crate) fn step_pc(&mut self) -> f64 {
        if !self.use_predictor_corrector() {
            return self.step_raw();
        }
        let snap = self.snapshot();
        self.pc_predicting = true;
        let dt = self.step_raw();
        self.pc_predicting = false;
        if !self.state_is_sane() {
            return dt;
        }
        let (up, vp) = (std::mem::take(&mut self.u), std::mem::take(&mut self.v));
        let (ua, va): (Vec<f64>, Vec<f64>) = (
            snap.u.iter().zip(&up).map(|(a, b)| 0.5 * (a + b)).collect(),
            snap.v.iter().zip(&vp).map(|(a, b)| 0.5 * (a + b)).collect(),
        );
        let rollbacks = self.rollbacks;
        self.restore(&snap);
        self.rollbacks = rollbacks;
        self.adv_vel = Some((ua, va));
        self.dt_force = Some(dt);
        let dt = self.step_raw();
        self.adv_vel = None;
        self.dt_force = None;
        dt
    }

    /// Un pas de temps sans protection. Retourne dt.
    /// Un pas SANS le filet de sécurité (diagnostic, sondes).
    pub fn step_raw_pub(&mut self) -> f64 {
        self.step_raw()
    }
    pub(crate) fn step_raw(&mut self) -> f64 {
        let mut clk = Instant::now();
        let mut lap = |prof: &mut StepProfile, k: usize| {
            let now = Instant::now();
            prof.secs[k] += (now - clk).as_secs_f64();
            clk = now;
        };
        let mut prof = std::mem::take(&mut self.profile);
        // (μ et k ne sont recalculées qu'avant leurs lecteurs, au bit près les mêmes valeurs : μ pour les forces, le pas de temps et
        // les couplages des corps, k pour la conduction ; toutes deux à la fin du pas — AUDIT.md P2)
        self.refresh_props(true, false);
        lap(&mut prof, P_REFRESH);
        // cellules spéciales / entrées : faces à vitesse imposée, cellules épinglées remises à leur composition cible
        self.prepare_special();
        // énergie cinétique perdue ou créée par le schéma pendant le pas, rendue à l'énergie interne à la fin (`mp_kinetic.rs`)
        let mut kh = if self.kinetic_heat { Some(self.kinetic_heat_new()) } else { None };
        if self.has_extras() {
            self.apply_prescribed_faces();
            let rho0 = if kh.is_some() { self.cell_densities() } else { vec![] };
            self.pin_reset();
            if let Some(kh) = kh.as_mut() {
                self.refill_kinetic(kh, &rho0, &self.u, &self.v);
            }
            self.refresh_props(true, false);
        }
        let dt = self.dt_force.unwrap_or_else(|| self.choose_dt());
        // erreur de fermeture héritée (Σ m/ρ(p, T) − 1 avec les masses du début du pas), sous-relaxée dans l'équation de pression
        let n = self.nx * self.ny;
        let mut err0: Vec<f64> = super::mp_par::collect(n, super::mp_par::MIN_HEAVY, |c| {
            if self.is_solid(c) || self.pinned(c) { 0.0 } else { self.cell_volume(c, self.p[c]) - 1.0 }
        });
        self.probe("début");
        lap(&mut prof, P_OTHER);
        let (un, vn) = (self.u.clone(), self.v.clone());
        // schéma θ (FORLATER.md A1) : masses, énergie et quantité de mouvement transportées par θ uⁿ + (1 − θ) uⁿ⁻¹ (uⁿ⁻¹ inconnue au
        // premier pas : uⁿ)
        let theta = self.theta_eff();
        let theta_adv = theta < 1.0 && self.adv_vel.is_none();
        if theta_adv {
            let blend = |a: &[f64], b: &[f64]| -> Vec<f64> {
                if b.len() == a.len() { a.iter().zip(b).map(|(x, y)| theta * x + (1.0 - theta) * y).collect() } else { a.to_vec() }
            };
            self.adv_vel = Some((blend(&un, &self.u_prev), blend(&vn, &self.v_prev)));
        }
        // corps en mouvement (mp_bodies.rs) : la quantité de mouvement transportée est celle du MÉLANGE fluide + corps des faces,
        // w = u + (1 − A) V_corps, régulière (rigide dans les corps, la vitesse du fluide autour) ; le débit u, nul dans les corps et
        // réduit à A V au bord, ne se transporte pas comme une vitesse : un disque qui avance avec le courant laissait le fluide qui le
        // borde à 0.8 V (frottement et pression parasites). Le débit se déduit ensuite de w avec la position des corps après leur pas.
        let mixture = if self.has_moving_bodies() { Some(self.mixture_velocity()) } else { None };
        // corps : glissement que garde le fluide des faces surtout ouvertes à leur bord (`cut_face_slip`), relevé au début du pas
        let slip = self.cut_face_slip();
        // débit du fluide collé aux corps en mouvement (position du début du pas) : le transport des masses ne voit que le débit relatif
        // (voir `body_attached_flux`)
        let attached = self.body_attached_flux();
        // place que la projection précédente a prévu que les corps rendraient au fluide pendant ce pas (`body_planned_room`), et dont
        // elle a compté le travail
        let planned = if mixture.is_some() { self.body_planned_room(self.last_dt) } else { None };
        // 2. prédiction de vitesse
        let (mut us, mut vs);
        // masses volumiques avant et après le transport (travail d'écoulement des sources, `flow_work`), vitesse transportée avant
        // les forces (dissipation ½ ρ_f (u_{n+1} − u_a)², `projection_dissipation`)
        let flow_rho0 = if kh.is_some() && self.has_extras() { Some(self.cell_densities()) } else { None };
        let mut flow_rho1 = None;
        let mut u_adv: Option<(Vec<f64>, Vec<f64>)> = None;
        // dissipation visqueuse du pas (W/m³ par maille ; parts explicite puis implicite), rendue à l'énergie interne avant la
        // projection (AUDIT.md D4)
        let mut visc_phi;
        if self.conservative_momentum {
            // forces évaluées sur l'état n, puis masses/énergie, puis quantité de mouvement avec les MÊMES flux de masse
            let mut fx = vec![0.0; self.u.len()];
            let mut fy = vec![0.0; self.v.len()];
            visc_phi = self.add_forces(dt, &mut fx, &mut fy);
            lap(&mut prof, P_FORCES);
            self.advect_mass_energy_rel(dt, attached.as_ref());
            if flow_rho0.is_some() {
                flow_rho1 = Some(self.cell_densities());
            }
            lap(&mut prof, P_ADVECT_MASS);
            let (mut ua, mut va, clamped, dku, dkv) = match &mixture {
                Some((wu, wv)) => {
                    let (fu, fv) = (std::mem::replace(&mut self.u, wu.clone()), std::mem::replace(&mut self.v, wv.clone()));
                    let r = self.advect_momentum();
                    self.u = fu;
                    self.v = fv;
                    r
                }
                None => self.advect_momentum(),
            };
            self.diag.momentum_clamped += clamped;
            // dissipation du transport (corps en mouvement exclus : la vitesse transportée est celle du mélange avec les corps), et
            // faces des évents, gardées (`mp_kinetic.rs`)
            let transported = kh.as_ref().map(|_| (ua.clone(), va.clone()));
            self.keep_vent_faces(&mut ua, &mut va);
            if let (Some(kh), Some((ta, tb))) = (kh.as_mut(), transported) {
                if mixture.is_none() {
                    kh.fu.iter_mut().zip(&dku).for_each(|(h, d)| *h += *d);
                    kh.fv.iter_mut().zip(&dkv).for_each(|(h, d)| *h += *d);
                }
                self.kept_faces_kinetic(kh, &ta, &tb, &ua, &va);
                u_adv = Some((ua.clone(), va.clone()));
            }
            for (a, f) in ua.iter_mut().zip(&fx) { *a += *f; }
            for (a, f) in va.iter_mut().zip(&fy) { *a += *f; }
            us = ua;
            vs = va;
            lap(&mut prof, P_ADVECT_MOM);
        } else {
            let (mut a, mut b) = match &mixture {
                Some((wu, wv)) => {
                    let (fu, fv) = (std::mem::replace(&mut self.u, wu.clone()), std::mem::replace(&mut self.v, wv.clone()));
                    let r = self.advect_velocity(dt);
                    self.u = fu;
                    self.v = fv;
                    r
                }
                None => self.advect_velocity(dt),
            };
            self.keep_vent_faces(&mut a, &mut b);
            if kh.is_some() {
                u_adv = Some((a.clone(), b.clone()));
            }
            lap(&mut prof, P_ADVECT_MOM);
            visc_phi = self.add_forces(dt, &mut a, &mut b);
            lap(&mut prof, P_FORCES);
            self.advect_mass_energy_rel(dt, attached.as_ref());
            if flow_rho0.is_some() {
                flow_rho1 = Some(self.cell_densities());
            }
            lap(&mut prof, P_ADVECT_MASS);
            us = a;
            vs = b;
        }
        // corps à mouvement imposé ou libres (mp_bodies.rs) : ils avancent pendant que le fluide est transporté, et portent le fluide
        // qui avance avec eux (`carry_fluid`) ; `carried` : leur vitesse moyenne sur le pas aux faces qu'ils portaient au début du pas
        let mut carried = None;
        if let Some((wu, wv)) = mixture {
            carried = self.move_bodies(self.time, self.time + dt);
            // débits déduits des vitesses du mélange avec la nouvelle position des corps : prédits (us, vs) et courants (dont la vitesse
            // du mélange sert au frottement des corps ; la divergence de la vitesse qui a transporté les masses, `un`, `vn`, est à part)
            self.mixture_to_flux(&mut us, &mut vs);
            let (mut cu, mut cv) = (wu, wv);
            self.mixture_to_flux(&mut cu, &mut cv);
            self.u = cu;
            self.v = cv;
        }
        // (la part fluide des faces surtout ouvertes garde son glissement : `cut_face_slip`)
        if let Some((su, sv)) = &slip {
            us.iter_mut().zip(su).for_each(|(x, s)| *x += *s);
            vs.iter_mut().zip(sv).for_each(|(x, s)| *x += *s);
        }
        // percolation : le fluide traverse les lits tassés et les grilles avec les flux de Darcy de la dernière projection
        self.percolate(dt);
        // sources / puits : composition absorbée par les téléporteurs, puis remise à zéro des cellules épinglées
        if self.has_extras() {
            self.absorb_teleporters();
            let rho0 = if kh.is_some() { self.cell_densities() } else { vec![] };
            self.pin_reset();
            // (à la vitesse transportée : la dissipation de la projection part de u_a avec les masses après cette remise à zéro)
            if let Some(kh) = kh.as_mut() {
                let (ru, rv) = match &u_adv {
                    Some((a, b)) => (a.as_slice(), b.as_slice()),
                    None => (us.as_slice(), vs.as_slice()),
                };
                self.refill_kinetic(kh, &rho0, ru, rv);
            }
        }
        // 4. conduction + changement de phase sur l'état advecté
        self.probe("advection");
        self.refresh_props(false, true);
        // grains : sédimentation (dérive par rapport au fluide) sur l'état advecté
        if self.has_granular() {
            self.settle_grains(dt);
            // réactions en volume des grains (pyrolyse), à la température des grains
            self.pyrolysis_step(dt);
            self.refresh_props(false, true);
        }
        self.apply_thermal_sources(dt);
        self.probe("refresh + sources");
        lap(&mut prof, P_REFRESH);
        self.update_flame_factor(dt);
        // flammes : conduction, diffusion et chimie intercalées en sous-pas (voir `flame_thermo_substeps`)
        // (la prédiction du prédicteur-correcteur, qui ne sert qu'à estimer u^{n+1}, se contente d'un sous-pas)
        let kth = if self.flames_active() && !self.pc_predicting { self.flame_thermo_substeps.max(1) } else { 1 };
        let h = dt / kth as f64;
        // (chimie sous-cyclée dans les seules cellules de flamme, F > 1 ; les autres — gaz brûlés à l'équilibre, l'essentiel du coût
        // de la chimie — réagissent une fois sur dt)
        use super::mp_species::ChemSel;
        for s in 0..kth {
            self.conduct(h);
            lap(&mut prof, P_CONDUCT);
            self.diffuse_species(h);
            lap(&mut prof, P_SPECIES);
            self.react_step_sel(h, if kth > 1 { ChemSel::Flame } else { ChemSel::All }, s == 0);
            lap(&mut prof, P_CHEM);
        }
        if kth > 1 {
            self.react_step_sel(dt, ChemSel::NonFlame, false);
            lap(&mut prof, P_CHEM);
        }
        // corps rigides : chaleur échangée avec le fluide qui les borde (mp_body_heat.rs)
        self.exchange_body_heat(dt);
        lap(&mut prof, P_CONDUCT);
        self.probe("conduction + diffusion + chimie");
        self.radiate(dt);
        self.probe("rayonnement");
        lap(&mut prof, P_CHEM);
        self.phase_change_step(dt);
        self.dissolution_step(dt);
        self.probe("changement de phase");
        // échange entre groupes d'une cellule mixte : en dernier, juste avant la projection, qui voit ainsi l'état qu'il produit
        // (son couplage χ entre dans la fermeture et la répartition du travail de pression)
        self.exchange_heat(dt);
        self.exchange_grains(dt);
        // gel / fusion (eau ↔ glace) sur les températures de groupe après les échanges ; front de dendrites de l'eau surfondue
        self.fusion_step(dt);
        self.probe("échange entre groupes");
        lap(&mut prof, P_PHASE);
        // 5-6. pression
        self.refresh_after_thermo();
        self.probe("refresh");
        lap(&mut prof, P_REFRESH);
        // tension de surface : force de l'interface transportée, divisée par la masse volumique de face de la projection
        // (`capillary_force`)
        if self.surface_tension {
            let (fx, fy) = self.capillary_force();
            self.apply_face_force(dt, &fx, &fy, &mut us, &mut vs);
        }
        // pesanteur aux interfaces liquide–gaz : potentiel pris sur le segment PLIC, même état transporté et même masse volumique de
        // face que la projection (`interface_gravity_force`, AUDIT.md N3)
        if let Some((fx, fy)) = self.interface_gravity_force() {
            self.apply_face_force(dt, &fx, &fy, &mut us, &mut vs);
        }
        // viscosité implicite (frottement des grains tassés, fluides très visqueux) sur la vitesse prédite, avant la projection
        if self.viscous {
            self.apply_implicit_viscosity(dt, &mut us, &mut vs, &mut visc_phi);
            self.add_viscous_heat(&visc_phi, dt);
            lap(&mut prof, P_FORCES);
        }
        let (mut ua, mut va) = match &self.adv_vel { Some((a, b)) => (a.clone(), b.clone()), None => (un.clone(), vn.clone()) };
        if theta_adv {
            self.adv_vel = None;
        }
        // (divergence de la vitesse qui a transporté les masses, corps en mouvement : débit relatif u − A V plus fluide porté, au débit
        // du mélange u − A V + V̄ moins l'aire des corps qui passe chaque face — et cette aire est exactement la place qu'ils prennent
        // ou rendent aux mailles)
        if let Some((eu, ev)) = &attached {
            ua.iter_mut().zip(eu).for_each(|(x, e)| *x -= *e);
            va.iter_mut().zip(ev).for_each(|(x, e)| *x -= *e);
        }
        if let Some((cu, cv, unseen)) = &carried {
            ua.iter_mut().zip(cu).for_each(|(x, c)| *x += *c);
            va.iter_mut().zip(cv).for_each(|(x, c)| *x += *c);
            // (place prise par les corps que les faces n'ont pas vue passer — matière d'un corps qui passe le bord d'un autre — : elle
            // change l'erreur de fermeture sans divergence, comptée comme héritée du début du pas)
            for (c, u) in unseen.iter().enumerate() {
                if !self.is_solid(c) && !self.pinned(c) {
                    err0[c] += *u;
                }
            }
        }
        // corps en mouvement : place qu'ils ont réellement rendue au fluide de chaque maille pendant ce pas (part des corps de la
        // vitesse qui a transporté les masses, place que les faces n'ont pas vue passer), moins celle que la projection précédente
        // avait prévue et dont elle a déjà compté le travail : `pressure_work` compte celui de l'écart. Sans cela, le pas qui change
        // et le corps qui accélère laissaient sans travail une partie de la place balayée (gaz qu'un piston comprime trop chaud)
        let body_room: Option<Vec<f64>> = planned.map(|plan| {
            (0..n)
                .map(|c| {
                    if self.is_solid(c) || self.pinned(c) {
                        return 0.0;
                    }
                    let (i, j) = (c % self.nx, c / self.nx);
                    let mut real = 0.0;
                    if let Some((eu, ev)) = &attached {
                        real -= dt * self.divergence_of(eu, ev, i, j);
                    }
                    if let Some((cu, cv, unseen)) = &carried {
                        real += dt * self.divergence_of(cu, cv, i, j) - unseen[c];
                    }
                    real - plan[c]
                })
                .collect()
        });
        // solides lisses (bords coupés, frontière immergée, mp_ib.rs) : leur vraie paroi imposée à la vitesse prédite
        self.apply_smooth_forcing(dt, &mut us, &mut vs);
        // corps en mouvement : pression d'avant la projection, pour le travail de la place qu'ils balaient (`pressure_work`)
        let p_before = if self.has_moving_bodies() { Some(self.p.clone()) } else { None };
        self.last_pressure_iters = self.solve_pressure(dt, &us, &vs, &ua, &va, &un, &vn, &err0);
        // clapets anti-retour : fermés là où la projection inverse l'écoulement, avant le travail de pression
        self.close_reversed_check_valves();
        self.probe("pression");
        lap(&mut prof, P_PRESSURE);
        // 7. travail de pression et état final
        let theta_flux = if theta < 1.0 { Some(self.theta_energy_flux(theta, &un, &vn, &ua, &va)) } else { None };
        self.pressure_work(dt, p_before.as_deref(), body_room.as_deref(), theta_flux.as_ref().map(|(a, b)| (a.as_slice(), b.as_slice())));
        if let Some(mut kh) = kh {
            if let Some((au, av)) = &u_adv {
                self.projection_dissipation(&mut kh, au, av);
            }
            let flow = flow_rho0.as_deref().zip(flow_rho1.as_deref());
            self.add_kinetic_heat(&kh, flow, dt);
        }
        self.probe("travail de pression");
        self.fill_cavities();
        self.probe("cavités");
        self.refresh();
        self.probe("refresh final");
        lap(&mut prof, P_REFRESH);
        prof.steps += 1;
        self.profile = prof;
        self.time += dt;
        self.last_dt = dt;
        self.step_count += 1;
        // (uⁿ devient uⁿ⁻¹ du pas suivant)
        if theta < 1.0 {
            self.u_prev = un;
            self.v_prev = vn;
        } else if !self.u_prev.is_empty() {
            self.u_prev = vec![];
            self.v_prev = vec![];
        }
        dt
    }

    fn probe(&self, stage: &str) {
        let c = PROBE_CELL.load(std::sync::atomic::Ordering::Relaxed);
        if c == usize::MAX {
            return;
        }
        let mut line = format!("  {stage:<24} p {:>11.4e} vol−1 {:>+10.3e} |u| {:>9.3e}", self.p[c], self.cell_volume(c, self.p[c]) - 1.0, self.face_speed(c));
        for g in 0..self.ngroups() {
            let m = self.group_mass(g, c);
            if m > 0.0 {
                line += &format!(" | g{g} m {m:.3e} T {:.1} e/m {:.4e}", self.tg[g][c], self.eg[g][c] / m);
            }
        }
        eprintln!("{line}");
    }
    pub(crate) fn face_speed(&self, c: usize) -> f64 {
        let (i, j) = (c % self.nx, c / self.nx);
        [self.u[self.uidx(i, j)], self.u[self.uidx(i + 1, j)], self.v[self.vidx(i, j)], self.v[self.vidx(i, j + 1)]].iter().fold(0.0f64, |a, &b| a.max(b.abs()))
    }

    /// Schéma θ (FORLATER.md A1) : flux d'énergie p̄_f Δ_f des faces (au bord du domaine, p de la maille), Δ = uⁿ⁺¹ − ŵ,
    /// ŵ = (1 − θ) wⁿ + θ² uⁿ⁺¹ + θ (1 − θ) uⁿ, wⁿ la vitesse qui a transporté ce pas. La fermeture a réalisé la compression dt ∇·ŵ
    /// (le reste de ce que la précédente n'avait pas anticipé, plus la part θ du transport suivant) : le travail isentropique est
    /// −p dt ∇·ŵ. Le travail −p dt ∇·uⁿ⁺¹ — dual exact de celui du gradient de pression sur l'énergie cinétique — en diffère de
    /// p dt ∇·Δ, au PREMIER ordre de l'onde (p ≈ p₀) : la température prenait une erreur linéaire, qui amortissait le son (0.28 % par
    /// période à θ = ½, 2000 pas par période). Ajouter dt ∇·(p̄ Δ) — la divergence d'un flux, conservative au bit près — donne
    /// −p₀ dt ∇·ŵ au premier ordre, et laisse l'énergie totale exacte ; l'écart restant, (p̄_f − p) Δ, est du second ordre.
    pub(crate) fn theta_energy_flux(&self, theta: f64, un: &[f64], vn: &[f64], wu: &[f64], wv: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (nx, ny) = (self.nx, self.ny);
        let k = 1.0 - theta;
        let delta = |u1: f64, u0: f64, w: f64| k * ((1.0 + theta) * u1 - theta * u0 - w);
        let mut fu = vec![0.0; self.u.len()];
        let mut fv = vec![0.0; self.v.len()];
        // (faces du bord du domaine : la pression de leur maille — un bord ouvert où Δ ≠ 0 y laissait l'erreur linéaire, et le bruit
        // de la maille du bord grandissait jusqu'à faire diverger un résonateur ouvert à θ = 0.55 ; l'énergie p Δ qui passe le bord
        // est le travail d'écoulement de la face. Murs et faces à vitesse imposée constante : Δ = 0)
        let pf = |a: Option<usize>, b: Option<usize>| -> Option<f64> {
            match (a, b) {
                (Some(a), Some(b)) => (!self.is_solid(a) && !self.is_solid(b)).then(|| 0.5 * (self.p[a] + self.p[b])),
                (Some(c), None) | (None, Some(c)) => (!self.is_solid(c)).then(|| self.p[c]),
                (None, None) => None,
            }
        };
        for j in 0..ny {
            for i in 0..=nx {
                let (a, b) = ((i > 0).then(|| self.idx(i - 1, j)), (i < nx).then(|| self.idx(i, j)));
                if let Some(p) = pf(a, b) {
                    let f = self.uidx(i, j);
                    fu[f] = p * delta(self.u[f], un[f], wu[f]);
                }
            }
        }
        for j in 0..=ny {
            for i in 0..nx {
                let (a, b) = ((j > 0).then(|| self.idx(i, j - 1)), (j < ny).then(|| self.idx(i, j)));
                if let Some(p) = pf(a, b) {
                    let f = self.vidx(i, j);
                    fv[f] = p * delta(self.v[f], vn[f], wv[f]);
                }
            }
        }
        (fu, fv)
    }

    /// θ du schéma transport–pression en vigueur (FORLATER.md A1) : `theta`, ou 1 avec des corps en mouvement (la place qu'ils
    /// balaient est anticipée en entier par la projection) ou le prédicteur-correcteur (qui transporte déjà par la moyenne des
    /// vitesses du pas)
    pub fn theta_eff(&self) -> f64 {
        if self.theta < 1.0 && !self.predictor_corrector && !self.has_moving_bodies() { self.theta.clamp(0.5, 1.0) } else { 1.0 }
    }

    /// prédicteur-correcteur demandé (option, voir le champ `predictor_corrector`)
    pub fn use_predictor_corrector(&self) -> bool {
        self.predictor_corrector
    }

    /// flammes épaissies actives (miroir de `MultiphaseGpu::flames_active`) : chimie, réaction à δ_L > 0, F_max > 1
    pub(crate) fn flames_active(&self) -> bool {
        let fmax = self
            .reg
            .reactions
            .iter()
            .filter(|r| r.flame_thickness > 0.0)
            .map(|r| self.flame_resolution * self.dx / r.flame_thickness)
            .fold(1.0f64, f64::max);
        self.chemistry && fmax > 1.0
    }

    /// advection masse / énergie avec la vitesse imposée par le correcteur (sinon la vitesse courante u^n)
    /// `advect_mass_energy_with` avec le débit RELATIF aux corps en mouvement (`attached` : débit du fluide qui leur est collé)
    fn advect_mass_energy_rel(&mut self, dt: f64, attached: Option<&(Vec<f64>, Vec<f64>)>) {
        let Some((eu, ev)) = attached else {
            self.advect_mass_energy_with(dt);
            return;
        };
        let sub = |a: &mut Vec<f64>, e: &Vec<f64>, k: f64| a.iter_mut().zip(e).for_each(|(x, y)| *x -= k * *y);
        let (u0, v0) = (self.u.clone(), self.v.clone());
        sub(&mut self.u, eu, 1.0);
        sub(&mut self.v, ev, 1.0);
        if let Some((a, b)) = &mut self.adv_vel {
            sub(a, eu, 1.0);
            sub(b, ev, 1.0);
        }
        self.advect_mass_energy_with(dt);
        self.u = u0;
        self.v = v0;
        if let Some((a, b)) = &mut self.adv_vel {
            sub(a, eu, -1.0);
            sub(b, ev, -1.0);
        }
    }

    fn advect_mass_energy_with(&mut self, dt: f64) {
        if let Some((ua, va)) = self.adv_vel.take() {
            let un = std::mem::replace(&mut self.u, ua);
            let vn = std::mem::replace(&mut self.v, va);
            self.advect_mass_energy(dt);
            let ua = std::mem::replace(&mut self.u, un);
            let va = std::mem::replace(&mut self.v, vn);
            self.adv_vel = Some((ua, va));
        } else {
            self.advect_mass_energy(dt);
        }
    }

    /// Met à jour ρ, α, μ, k à partir des masses courantes SANS recalculer T depuis e (T déjà à jour après conduction).
    /// (μ : couplages des corps de la projection, `body_couplings`)
    fn refresh_after_thermo(&mut self) {
        self.refresh_props(self.has_bodies(), false);
    }

    pub fn run(&mut self, t_end: f64) -> usize {
        let mut n = 0;
        while self.time < t_end && !self.diverged {
            self.step();
            n += 1;
        }
        n
    }
}
