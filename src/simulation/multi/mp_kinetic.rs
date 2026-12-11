//! Énergie cinétique que le schéma perd ou crée hors de la physique, rendue à l'énergie interne (AUDIT.md D4).
//!
//! Dans les équations continues, l'énergie cinétique K ne change que par le travail de la pression (échangé avec l'énergie interne
//! par −p ∇·u, `pressure_work`), par la pesanteur et par la viscosité (rendue en chaleur, `add_viscous_heat`). Le schéma la change
//! en plus, sans contrepartie, à trois endroits :
//! * le transport de la quantité de mouvement (`advect_momentum`) en dissipe, par face,
//!   D = ½ ρ_n u_n² − ½ Σ F c² − ½ ρ_{n+1} u_{n+1}² (F flux de masse signé des bords du volume de contrôle de la face, c vitesse
//!   transportée) : le terme ½ Σ F c² ne fait que déplacer K entre faces voisines (même F et même c des deux côtés d'un bord), la
//!   somme des D est exactement la perte de K ; D ≥ 0 en décentré amont (inégalité de Jensen), de signe quelconque, petit, là où
//!   la reconstruction MUSCL ou l'écrêtage agissent. Aux faces d'un évent, que le transport ne change pas (`keep_vent_faces`),
//!   u_{n+1} est la vitesse gardée ;
//! * les forces et la projection, implicites, en dissipent ½ ρ_f (u_{n+1} − u_a)² par face, u_a la vitesse transportée (avant les
//!   forces) : K_{n+1} − K_a = Σ ρ_f u_{n+1}·(u_{n+1} − u_a) − ½ Σ ρ_f (u_{n+1} − u_a)², et le premier terme est le travail des
//!   forces et de la pression à u_{n+1} — pour la pression, exactement celui que `pressure_work` prend à l'énergie interne (même
//!   p, même divergence, même ρ_f). Pas ½ ρ_f (u_{n+1} − u*)², la seule projection : dans l'eau au repos, la pesanteur ajoute
//!   g dt que la projection retire, et ½ ρ (g dt)² chauffait l'eau à chaque pas (courants de 2e-5 m/s sous des évents) ;
//! * la remise à zéro d'une source (réserve, émetteur, destination de téléporteur, `pin_reset`) en crée : la masse ajoutée prend la
//!   vitesse des faces voisines, ½ Δρ_f u². Le fluide d'une réserve y est à T0 et à la pression statique p0 − ½ ρ w², et apporte
//!   déjà e0 + p/ρ = c_p T0 = h₀ par kilogramme par le transport et le travail de pression : cette énergie cinétique vient de nulle
//!   part, et elle est prise à l'énergie interne (le jet qui sort est à la température statique T0 − w²/(2 c_p)).
//!
//! S'y ajoute le travail d'écoulement d'une source au volume réellement sorti (`flow_work`). Les termes vont ensemble : sans
//! remède ils se compensaient presque (−1.7, −2.2 et +5.3 J/m sur un pas d'un jet d'air à 1.5 bar, BUGFIXES.md), et rendre la
//! seule dissipation du transport ajoutait 3.3 kJ/kg à une boîte emplie par une réserve. Ensemble, elle reçoit h₀ à 59 J/kg près
//! en maille de 0.5 cm (937 J/kg sans : l'énergie cinétique du jet croît en raffinant).
//!
//! Évents. Leurs faces gardent leur vitesse (`keep_vent_faces`, comme un bord ouvert) : D y est pris avec la vitesse gardée
//! (`kept_faces_kinetic`), ce qui prend à l'énergie interne l'énergie cinétique qu'apporte l'air du dehors, au repos. Leur remise
//! à zéro et leur travail d'écoulement ne sont pas comptés : une remise à zéro y jette l'air de la boîte rentré dans l'évent,
//! avec son énergie cinétique, et le travail d'écoulement, avec les ±100 m/s qu'un évent alterne d'un pas à l'autre
//! (BUGFIXES.md § 1), valait −12 kJ/m.
//!
//! Répartition. Chaque face reçoit sa chaleur (J/m³, signée) pendant le pas ; elle est rendue à la fin du pas (`add_kinetic_heat`)
//! aux deux mailles de la face au prorata de leurs masses (la masse du volume de contrôle de la face est ½ ρ_a + ½ ρ_b ; à parts
//! égales, une maille presque vide qu'un piston venait de libérer recevait la moitié de la chaleur d'une face pleine : +1e7 K),
//! toute à l'une si l'autre est solide, épinglée ou hors du domaine. Une face entre deux mailles épinglées (dans une réserve, un
//! évent de plusieurs mailles) la verse à parts égales dans la réserve de chacune ; la réserve d'une maille épinglée (avec son
//! travail d'écoulement) va à ses voisines du domaine au prorata du débit qui sort vers elles (à parts égales s'il ne sort rien) :
//! l'énergie cinétique de ces faces passe aux faces de sortie par le transport (½ F c²), et l'omettre défaisait le bilan (69 J/m
//! sur 208 pour une réserve de 2 × 2 mailles). Dans une maille, entre les groupes au prorata des capacités (même élévation de
//! température) ; une perte ne descend pas une maille sous la moitié de sa température, le reste est perdu (compté dans
//! `NumDiag::pw_clip_energy`, avec les bornes du travail de pression). Même calcul sur le GPU (`flow.wgsl`, `k_kh_*`).

use super::multiphase::{MultiphaseSim, SyncPtr};

/// Chaleur du schéma pendant un pas : par face u et v (J/m³, signée), à rendre à la fin du pas (`add_kinetic_heat`)
pub(crate) struct KineticHeat {
    pub fu: Vec<f64>,
    pub fv: Vec<f64>,
}

impl MultiphaseSim {
    /// maille d'un évent
    pub(crate) fn is_vent(&self, c: usize) -> bool {
        matches!(self.special[c], Some(super::mp_cells::MpEffect::Vent { .. }))
    }

    /// masse volumique de chaque maille (somme des masses des phases)
    pub(crate) fn cell_densities(&self) -> Vec<f64> {
        let np = self.reg.phases.len();
        (0..self.nx * self.ny).map(|c| (0..np).map(|k| self.mass[k][c]).sum()).collect()
    }

    pub(crate) fn kinetic_heat_new(&self) -> KineticHeat {
        KineticHeat { fu: vec![0.0; (self.nx + 1) * self.ny], fv: vec![0.0; self.nx * (self.ny + 1)] }
    }

    /// mailles de part et d'autre de la face verticale (i − ½, j) et de la face horizontale (i, j − ½) (None hors du domaine)
    fn u_face_cells(&self, i: usize, j: usize) -> (Option<usize>, Option<usize>) {
        ((i > 0).then(|| self.idx(i - 1, j)), (i < self.nx).then(|| self.idx(i, j)))
    }
    fn v_face_cells(&self, i: usize, j: usize) -> (Option<usize>, Option<usize>) {
        ((j > 0).then(|| self.idx(i, j - 1)), (j < self.ny).then(|| self.idx(i, j)))
    }

    /// Énergie cinétique créée par la remise à zéro des sources (masses `rho0` avant ; vitesses u, v inchangées) : ½ Δρ_f u² aux faces
    /// d'une source (`is_source` : émetteur, destination de téléporteur), prise à la face. Pas d'un puits : le fluide qui y entre part
    /// au dehors avec son énergie cinétique (la rendre en chaleur aux voisines faisait 2.5e-5 Pa d'écart dans un écoulement uniforme).
    pub(crate) fn refill_kinetic(&self, kh: &mut KineticHeat, rho0: &[f64], u: &[f64], v: &[f64]) {
        let rho = self.cell_densities();
        let src = |c: Option<usize>| c.is_some_and(|c| self.is_source(c) && !self.is_solid(c));
        let drf = |a: Option<usize>, b: Option<usize>| match (a, b) {
            (Some(a), Some(b)) => 0.5 * (rho[a] - rho0[a] + rho[b] - rho0[b]),
            (Some(c), None) | (None, Some(c)) => rho[c] - rho0[c],
            (None, None) => 0.0,
        };
        for j in 0..self.ny {
            for i in 0..=self.nx {
                let (a, b) = self.u_face_cells(i, j);
                if src(a) || src(b) {
                    let f = self.uidx(i, j);
                    kh.fu[f] -= 0.5 * drf(a, b) * u[f] * u[f];
                }
            }
        }
        for j in 0..=self.ny {
            for i in 0..self.nx {
                let (a, b) = self.v_face_cells(i, j);
                if src(a) || src(b) {
                    let f = self.vidx(i, j);
                    kh.fv[f] -= 0.5 * drf(a, b) * v[f] * v[f];
                }
            }
        }
    }

    /// Faces dont le transport a été remplacé par la vitesse gardée (évents, `keep_vent_faces`) : la dissipation D de ces faces
    /// (`advect_momentum`, avec la vitesse transportée u0) devient celle de la vitesse gardée u1, −½ ρ_f (u1² − u0²) de plus.
    pub(crate) fn kept_faces_kinetic(&self, kh: &mut KineticHeat, u0: &[f64], v0: &[f64], u1: &[f64], v1: &[f64]) {
        let rho = self.cell_densities();
        let rf = |a: Option<usize>, b: Option<usize>| match (a, b) {
            (Some(a), Some(b)) => 0.5 * (rho[a] + rho[b]),
            (Some(c), None) | (None, Some(c)) => rho[c],
            (None, None) => 0.0,
        };
        for j in 0..self.ny {
            for i in 0..=self.nx {
                let f = self.uidx(i, j);
                if u1[f] != u0[f] {
                    let (a, b) = self.u_face_cells(i, j);
                    kh.fu[f] -= 0.5 * rf(a, b) * (u1[f] * u1[f] - u0[f] * u0[f]);
                }
            }
        }
        for j in 0..=self.ny {
            for i in 0..self.nx {
                let f = self.vidx(i, j);
                if v1[f] != v0[f] {
                    let (a, b) = self.v_face_cells(i, j);
                    kh.fv[f] -= 0.5 * rf(a, b) * (v1[f] * v1[f] - v0[f] * v0[f]);
                }
            }
        }
    }

    /// Dissipation des forces et de la projection, ½ ρ_f (u − u_a)² par face (u : vitesse projetée, `self.u` ; `ua`, `va` : vitesse
    /// transportée, avant les forces). Faces des corps exclues : leur vitesse y est imposée (corps, frottement), le changement n'est
    /// pas une dissipation du schéma.
    pub(crate) fn projection_dissipation(&self, kh: &mut KineticHeat, ua: &[f64], va: &[f64]) {
        let body = |c: Option<usize>| c.is_some_and(|c| self.body_frac.get(c).is_some_and(|&f| f > 0.0));
        for j in 0..self.ny {
            for i in 0..=self.nx {
                let f = self.uidx(i, j);
                let du = self.u[f] - ua[f];
                let (a, b) = self.u_face_cells(i, j);
                if du != 0.0 && !body(a) && !body(b) {
                    kh.fu[f] += 0.5 * self.face_rho_x(i, j) * du * du;
                }
            }
        }
        for j in 0..=self.ny {
            for i in 0..self.nx {
                let f = self.vidx(i, j);
                let dv = self.v[f] - va[f];
                let (a, b) = self.v_face_cells(i, j);
                if dv != 0.0 && !body(a) && !body(b) {
                    kh.fv[f] += 0.5 * self.face_rho_y(i, j) * dv * dv;
                }
            }
        }
    }

    /// Travail d'écoulement d'une source (`is_source`) au volume réellement sorti (J/m³ de la maille). La projection
    /// compte, par la paire travail de pression (−p ∇·u dans le domaine) et travail sur K (−u·∇p), le travail p_R dt ∇·u_{n+1} de
    /// la maille sur le domaine ; la masse, elle, est sortie avec la vitesse du transport (prédicteur-correcteur : ½ (u_n + u*)).
    /// Le fluide sorti apporte e0 Δm par le transport et doit apporter p_R Δm/ρ_R par le travail, pour h₀ = e0 + p/ρ par
    /// kilogramme : l'écart p_R (Δm/ρ_R − dt ∇·u_{n+1}). `rho0`, `rho1` : masses volumiques avant et après le transport.
    pub(crate) fn flow_work(&self, c: usize, rho0: &[f64], rho1: &[f64], dt: f64) -> f64 {
        if !self.is_source(c) || self.is_solid(c) || !(rho0[c] > 0.0) {
            return 0.0;
        }
        let (i, j) = (c % self.nx, c / self.nx);
        self.p[c].max(0.0) * ((rho0[c] - rho1[c]) / rho0[c] - dt * self.divergence_of(&self.u, &self.v, i, j))
    }

    /// Chaleur de chaque maille (J/m³) : faces au prorata des masses, réserves des mailles épinglées à leurs voisines du domaine
    /// (voir l'en-tête). `flow` : masses volumiques avant et après le transport, pour le travail d'écoulement des sources.
    pub(crate) fn kinetic_cell_heat(&self, kh: &KineticHeat, flow: Option<(&[f64], &[f64])>, dt: f64) -> Vec<f64> {
        let (nx, ny) = (self.nx, self.ny);
        let n = nx * ny;
        let rho = self.cell_densities();
        let ok = |c: Option<usize>| c.filter(|&c| !self.is_solid(c) && !self.pinned(c));
        let pin = |c: Option<usize>| c.filter(|&c| !self.is_solid(c) && self.pinned(c));
        let mut heat = vec![0.0; n];
        let mut pool = vec![0.0; n];
        let face = |a: Option<usize>, b: Option<usize>, q: f64, heat: &mut [f64], pool: &mut [f64]| {
            if q == 0.0 {
                return;
            }
            match (ok(a), ok(b)) {
                (Some(a), Some(b)) => {
                    let (ra, rb) = (rho[a].max(0.0), rho[b].max(0.0));
                    let wa = if ra + rb > 0.0 { ra / (ra + rb) } else { 0.5 };
                    heat[a] += wa * q;
                    heat[b] += (1.0 - wa) * q;
                }
                (Some(a), None) => heat[a] += q,
                (None, Some(b)) => heat[b] += q,
                (None, None) => match (pin(a), pin(b)) {
                    (Some(a), Some(b)) => {
                        pool[a] += 0.5 * q;
                        pool[b] += 0.5 * q;
                    }
                    (Some(c), None) | (None, Some(c)) => pool[c] += q,
                    (None, None) => {}
                },
            }
        };
        for j in 0..ny {
            for i in 0..=nx {
                let (a, b) = self.u_face_cells(i, j);
                face(a, b, kh.fu[self.uidx(i, j)], &mut heat, &mut pool);
            }
        }
        for j in 0..=ny {
            for i in 0..nx {
                let (a, b) = self.v_face_cells(i, j);
                face(a, b, kh.fv[self.vidx(i, j)], &mut heat, &mut pool);
            }
        }
        if let Some((r0, r1)) = flow {
            for c in 0..n {
                pool[c] += self.flow_work(c, r0, r1, dt);
            }
        }
        // réserves des mailles épinglées : à leurs voisines du domaine, au prorata du débit qui sort vers elles
        for c in 0..n {
            if pool[c] == 0.0 {
                continue;
            }
            let (i, j) = (c % nx, c / nx);
            let nb = [
                (i > 0).then(|| (c - 1, -self.u[self.uidx(i, j)])),
                (i + 1 < nx).then(|| (c + 1, self.u[self.uidx(i + 1, j)])),
                (j > 0).then(|| (c - nx, -self.v[self.vidx(i, j)])),
                (j + 1 < ny).then(|| (c + nx, self.v[self.vidx(i, j + 1)])),
            ];
            let cnt = nb.iter().flatten().filter(|&&(d, _)| ok(Some(d)).is_some()).count();
            let wsum: f64 = nb.iter().flatten().filter(|&&(d, _)| ok(Some(d)).is_some()).map(|&(_, w)| w.max(0.0)).sum();
            for &(d, w) in nb.iter().flatten() {
                if ok(Some(d)).is_some() {
                    heat[d] += pool[c] * if wsum > 0.0 { w.max(0.0) / wsum } else { 1.0 / cnt as f64 };
                }
            }
        }
        heat
    }

    /// Chaleur du schéma du pas (`kh`) rendue aux mailles (`kinetic_cell_heat`), puis aux groupes au prorata de leurs capacités ;
    /// une perte ne descend pas la maille sous la moitié de sa température (le reste, perdu, est compté dans
    /// `NumDiag::pw_clip_energy`).
    pub(crate) fn add_kinetic_heat(&mut self, kh: &KineticHeat, flow: Option<(&[f64], &[f64])>, dt: f64) {
        let heat = self.kinetic_cell_heat(kh, flow, dt);
        let ng = self.groups.len();
        let cells: Vec<usize> = (0..self.nx * self.ny).filter(|&c| heat[c] != 0.0 && !self.is_solid(c) && !self.pinned(c)).collect();
        if cells.is_empty() {
            return;
        }
        let egp: Vec<SyncPtr<f64>> = self.eg.iter_mut().map(|a| SyncPtr(a.as_mut_ptr())).collect();
        let me = &*self;
        let lost: Vec<f64> = super::mp_par::collect(cells.len(), super::mp_par::MIN_HEAVY, |n| {
            let c = cells[n];
            let mut caps = [0.0f64; super::phases::MAX_PHASES];
            let (mut ctot, mut ct) = (0.0, 0.0);
            for g in 0..ng {
                if me.group_mass(g, c) > 0.0 {
                    let t = me.tg[g][c].max(1.0);
                    caps[g] = me.group_cap_at(g, c, t);
                    ctot += caps[g];
                    ct += caps[g] * t;
                }
            }
            if !(ctot > 0.0) {
                return heat[c];
            }
            let q = heat[c].max(-0.5 * ct);
            for g in 0..ng {
                if caps[g] > 0.0 {
                    // SAFETY : la maille c n'est écrite que par cet appel
                    unsafe { *egp[g].at(c) += q * caps[g] / ctot }
                }
            }
            heat[c] - q
        });
        let lost: f64 = lost.iter().sum();
        if lost != 0.0 {
            self.diag.pw_clip_energy -= lost * self.dx * self.dx;
        }
        let e = SyncPtr(self.e.as_mut_ptr());
        let temp = SyncPtr(self.temp.as_mut_ptr());
        let egp: Vec<SyncPtr<f64>> = self.eg.iter_mut().map(|a| SyncPtr(a.as_mut_ptr())).collect();
        let tgp: Vec<SyncPtr<f64>> = self.tg.iter_mut().map(|a| SyncPtr(a.as_mut_ptr())).collect();
        let this = &*self;
        super::mp_par::for_ranges(cells.len(), super::mp_par::MIN_HEAVY, |lo, hi| {
            let mut egn = [0.0f64; super::phases::MAX_PHASES];
            let mut tgn = [0.0f64; super::phases::MAX_PHASES];
            for &c in &cells[lo..hi] {
                let (ec, tc) = this.sync_calc(c, &mut egn, &mut tgn, false);
                // SAFETY : chaque maille n'apparaît qu'une fois dans `cells`, et n'est écrite que par la tranche qui la contient
                unsafe {
                    *e.at(c) = ec;
                    *temp.at(c) = tc;
                    for g in 0..ng {
                        *egp[g].at(c) = egn[g];
                        *tgp[g].at(c) = tgn[g];
                    }
                }
            }
        });
    }
}
