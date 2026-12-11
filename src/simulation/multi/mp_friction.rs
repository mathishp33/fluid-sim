//! Viscosité IMPLICITE : frottement intergranulaire (étape 3 de GRANULAIRE.md : un tas de sable tient au lieu de s'étaler comme un
//! liquide lourd) et fluides très visqueux (miel), résolus ensemble par un gradient conjugué sur les faces.
//!
//! Frottement : modèle de Coulomb continu (Drucker–Prager régularisé, comme dans les simulations d'effondrement de colonnes granulaires) :
//! dans les cellules TASSÉES (fraction de grains α_s au-dessus de α_c = α_max − 0.1), une viscosité μ_g = tan φ · p_s / (2 √(|D|² + δ²)) —
//! la contrainte de cisaillement vaut tan φ · p_s dès que le matériau s'écoule (|D| ≫ δ), le matériau est quasi rigide sous ce seuil.
//! |D| = √(½ D:D). Cellules concernées : tassées, ou partiellement remplies posées sur une cellule tassée (surface d'un tas), au prorata
//! α_s / α_max. Pression de contact p_s : pression du mélange moins celle du fluide des pores (comme Lagrée, Staron & Popinet 2011 avec
//! la pression incompressible) — contrainte moyenne, nulle au bord libre ; le poids des grains au-dessus rendrait le sable cohésif.
//! Lits perméables (deux pressions, mp_percolation.rs) : p_s = σ', multiplicateur du squelette incompressible, déchargée de la part du
//! poids que porte le fluide qui traverse le lit (à la vitesse minimale de fluidisation, plus de frottement). Lits étanches : fluide des
//! pores hydrostatique depuis le haut du massif.
//! |D| est celui du pas précédent (des itérations de Picard avec |D| de la vitesse résolue ont été essayées : aucun effet mesurable,
//! coût ×3). Non-glissement contre les parois ET les obstacles solides (le sable tient sur une étagère) ; chaleur de frottement
//! Φ = τ : D rendue aux grains.
//!
//! Fluides : la part de μ au-delà de la borne explicite 0.2 ρ dx²/dt (`implicit_viscosity`) passe dans le même solveur — un miel ne
//! réduit plus le pas de temps ; glissement libre aux parois, comme la viscosité explicite, sauf contre une paroi adhérente d'un bord
//! du domaine (`no_slip` : non-glissement à la vitesse de la paroi, qui entraîne aussi les grains). Sans fluide si visqueux, rien ne
//! change.
//!
//! Solveur : (ρ_f/dt)(u − u_f) = ∇·[μ(∇u + ∇uᵀ)], opérateur symétrique défini positif, gradient conjugué préconditionné (Jacobi). La
//! vitesse u_f voit déjà le gradient de la pression du pas précédent (u_f = u* − dt ∇pⁿ/ρ_f, rendu ensuite) : le frottement équilibre la
//! force NETTE (pesanteur moins poussée hydrostatique), sinon un tas au repos glisserait d'un dt·g par pas. μ_g est plafonnée à
//! `FRICTION_K_MAX` ρ dx²/dt (borne du nombre d'itérations, voir sa valeur).

use super::mp_mg::{Level, Multigrid};
use super::mp_par::{collect, for_ranges, for_rows, map_ranges, MIN_HEAVY, MIN_LIGHT};
use super::multiphase::{Bc, MultiphaseSim, SyncPtr};

/// taux de déformation de régularisation δ (1/s)
const FRICTION_DELTA: f64 = 1e-3;
/// plafond de μ_g dt / (ρ dx²) (fluage d'un tas au repos : ~1e-4 m/s)
pub(crate) const FRICTION_K_MAX: f64 = 1000.0;
/// tolérance relative du gradient conjugué
const FRICTION_TOL: f64 = 1e-6;
/// borne de stabilité de la viscosité explicite : dt ≤ VISC_EXPLICIT ρ dx² / μ (AUDIT.md B4). Von Neumann sur le tenseur déviatorique
/// complet à μ constant : L u = μ ∇²u + (μ/3) ∇(∇·u), exact aussi au niveau discret sur le maillage décalé. Modes solénoïdaux :
/// λ = 8ν/dx² au plus ; modes irrotationnels : λ = (4/3)·8ν/dx² = (32/3) ν/dx² (2ν·8/dx² sans le terme −⅔ μ ∇·u). Euler explicite
/// stable pour λ dt ≤ 2, soit dt ≤ (3/16) dx²/ν = 0.1875 dx²/ν. Avec 0.15, λ dt ≤ 1.6 pour tous les modes : la marge qu'avait
/// 0.2 sur les seuls modes solénoïdaux. Mesure (gaz de 10 Pa·s, viscosité tout explicite, bruit initial 5e-4 m/s) : à 0.2, 538 m/s
/// en 200 pas ; à 0.19, ×80 en 400 pas ; à 0.18 et moins, décroissance. La projection retire ces modes dans un liquide, pas dans
/// un gaz dont l'acoustique est résolue (c dt/dx < 1)
pub(crate) const VISC_EXPLICIT: f64 = 0.15;

/// Nœud (i, j) du maillage vu par la contrainte de cisaillement τxy : intérieur (quatre cellules fluides), paroi (deux cellules
/// bloquées alignées — solide, ou hors d'un bord fermé), bord ouvert (deux cellules non bloquées, coins exclus), ou rien (coin,
/// une ou trois cellules bloquées).
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum NodeKind {
    Interior,
    /// paroi en dessous (cellules SO et SE bloquées) : ∂u/∂y = 2 u(i, j) / dx
    Floor,
    /// paroi au-dessus (NO et NE) : ∂u/∂y = −2 u(i, j−1) / dx
    Ceiling,
    /// paroi à gauche (SO et NO) : ∂v/∂x = 2 v(i, j) / dx
    Left,
    /// paroi à droite (SE et NE) : ∂v/∂x = −2 v(i−1, j) / dx
    Right,
    /// bord ouvert à gauche ou à droite (AUDIT.md N6) : cisaillement de l'écoulement lui-même, ∂v/∂x = 0 (« do-nothing » tangentiel),
    /// τxy = μ ∂u/∂y sur les deux faces du bord. Donnée de la frontière : second membre seulement, sans dissipation (son travail
    /// sort par le bord). Fluides seuls : les grains, dont la contrainte est de contact, gardent une traction nulle
    OpenX,
    /// bord ouvert en bas ou en haut : ∂u/∂y = 0, τxy = μ ∂v/∂x sur les deux faces du bord
    OpenY,
    None,
}

/// grandeurs du frottement indépendantes de la vitesse : part de contact, tan φ, pression de contact
pub(crate) struct FrictionGeom {
    pub frac: Vec<f64>,
    pub tanphi: Vec<f64>,
    pub ps: Vec<f64>,
}

impl MultiphaseSim {
    /// au moins une phase granulaire avec frottement (et de la gravité pour peser) ?
    pub fn has_friction(&self) -> bool {
        self.viscous && self.reg.phases.iter().any(|p| p.is_granular() && p.friction_angle > 0.0) && self.gravity.iter().any(|&g| g != 0.0)
    }

    /// cellule qui bloque les grains pour le frottement : solide, ou grille (le tas y repose, non-glissement)
    #[inline]
    pub(crate) fn fr_blocked(&self, c: usize) -> bool {
        self.is_solid(c) || self.is_grille(c)
    }

    /// plafond de la viscosité traitée explicitement dans la cellule c (le reste est implicite) ; ∞ sans viscosité implicite. Borné par la
    /// masse volumique de ses faces, ½ (ρ_c + ρ_voisine) : la contrainte τxx d'une lave contre l'air agit sur une face deux fois plus
    /// légère que la lave
    pub(crate) fn explicit_mu_cap(&self, c: usize, dt: f64) -> f64 {
        if !(self.implicit_viscosity && dt > 0.0) {
            return f64::INFINITY;
        }
        let (i, j) = (c % self.nx, c / self.nx);
        let rc = self.rho_mix[c];
        let mut rn = rc;
        for (ok, q) in [(i > 0, c.wrapping_sub(1)), (i + 1 < self.nx, c + 1), (j > 0, c.wrapping_sub(self.nx)), (j + 1 < self.ny, c + self.nx)] {
            if ok && !self.is_solid(q) {
                rn = rn.min(self.rho_mix[q]);
            }
        }
        VISC_EXPLICIT * 0.5 * (rc + rn) * self.dx * self.dx / dt
    }

    /// plafond de la viscosité explicite d'un nœud (contrainte τxy) : VISC_EXPLICIT ρ_min dx² / dt, ρ_min la plus petite masse
    /// volumique des quatre cellules du nœud — τxy agit sur les faces voisines, que la moyenne des viscosités rendait instables quand
    /// une lave (50 Pa·s) touche l'air (faces d'air 600 fois plus légères : 100 m/s en quelques pas) ; à une surface libre, le
    /// cisaillement est d'ailleurs presque nul. ∞ sans viscosité implicite
    pub(crate) fn explicit_node_mu_cap(&self, cells: [usize; 4], dt: f64) -> f64 {
        if !(self.implicit_viscosity && dt > 0.0) {
            return f64::INFINITY;
        }
        let rmin = cells.iter().map(|&c| self.rho_mix[c]).fold(f64::INFINITY, f64::min);
        VISC_EXPLICIT * rmin * self.dx * self.dx / dt
    }

    /// pas de temps de la viscosité entièrement explicite (sans `implicit_viscosity`) : le plus grand dt pour lequel aucune maille ni
    /// aucun nœud ne dépasse les plafonds `explicit_mu_cap` et `explicit_node_mu_cap` — mêmes masses volumiques des faces (une lave
    /// contre l'air), même moyenne harmonique aux nœuds que `add_forces`
    pub(crate) fn explicit_viscous_dt(&self) -> f64 {
        let (nx, ny, dx2) = (self.nx, self.ny, self.dx * self.dx);
        let mut dt = f64::INFINITY;
        for c in 0..nx * ny {
            if self.is_solid(c) || !(self.mu_cell[c] > 0.0) {
                continue;
            }
            let (i, j) = (c % nx, c / nx);
            let rc = self.rho_mix[c];
            let mut rn = rc;
            for (ok, q) in [(i > 0, c.wrapping_sub(1)), (i + 1 < nx, c + 1), (j > 0, c.wrapping_sub(nx)), (j + 1 < ny, c + nx)] {
                if ok && !self.is_solid(q) {
                    rn = rn.min(self.rho_mix[q]);
                }
            }
            dt = dt.min(VISC_EXPLICIT * 0.5 * (rc + rn) * dx2 / self.mu_cell[c]);
        }
        for j in 1..ny {
            for i in 1..nx {
                let cs = [self.idx(i - 1, j - 1), self.idx(i, j - 1), self.idx(i - 1, j), self.idx(i, j)];
                if cs.iter().any(|&c| self.is_solid(c)) {
                    continue;
                }
                let mu = super::mp_force::harmonic_mean(&cs.map(|c| self.mu_cell[c]));
                if mu > 0.0 {
                    let rmin = cs.iter().map(|&c| self.rho_mix[c]).fold(f64::INFINITY, f64::min);
                    dt = dt.min(VISC_EXPLICIT * rmin * dx2 / mu);
                }
            }
        }
        dt
    }

    /// genre du nœud (i, j), 0 ≤ i ≤ nx, 0 ≤ j ≤ ny
    pub(crate) fn node_kind(&self, i: usize, j: usize) -> NodeKind {
        let (nx, ny) = (self.nx as isize, self.ny as isize);
        // cellules SO, SE, NO, NE ; hors domaine : bloquée derrière une paroi, « ouverte » derrière un bord ouvert
        let mut blocked = [false; 4];
        for (q, (di, dj)) in [(-1isize, -1isize), (0, -1), (-1, 0), (0, 0)].into_iter().enumerate() {
            let (ci, cj) = (i as isize + di, j as isize + dj);
            let mut open = false;
            let out = ci < 0 || cj < 0 || ci >= nx || cj >= ny;
            if out {
                for (side, o) in [(0usize, ci < 0), (1, ci >= nx), (2, cj < 0), (3, cj >= ny)] {
                    if o && !matches!(self.bc[side], Bc::Wall) {
                        open = true;
                    }
                }
                if open {
                    // bord ouvert : nœud du bord (`OpenX`, `OpenY`) si ses deux mailles intérieures ne sont pas bloquées ; coins : rien
                    return match self.open_node_cells(i, j) {
                        Some((a, b, xs)) if !self.fr_blocked(a) && !self.fr_blocked(b) => {
                            if xs {
                                NodeKind::OpenX
                            } else {
                                NodeKind::OpenY
                            }
                        }
                        _ => NodeKind::None,
                    };
                }
                blocked[q] = true;
            } else {
                blocked[q] = self.fr_blocked(self.idx(ci as usize, cj as usize));
            }
        }
        match blocked {
            [false, false, false, false] => NodeKind::Interior,
            [true, true, false, false] => NodeKind::Floor,
            [false, false, true, true] => NodeKind::Ceiling,
            [true, false, true, false] => NodeKind::Left,
            [false, true, false, true] => NodeKind::Right,
            _ => NodeKind::None,
        }
    }

    /// Nœud (i, j) d'un bord OUVERT, coins exclus : ses deux mailles intérieures le long du bord, et vrai pour un bord gauche ou
    /// droit ; None ailleurs
    pub(crate) fn open_node_cells(&self, i: usize, j: usize) -> Option<(usize, usize, bool)> {
        let (nx, ny) = (self.nx, self.ny);
        let (xs, ys) = (i == 0 || i == nx, j == 0 || j == ny);
        if xs == ys {
            return None;
        }
        let side = if xs {
            if i == 0 { 0 } else { 1 }
        } else if j == 0 {
            2
        } else {
            3
        };
        if !matches!(self.bc[side], Bc::Open { .. }) {
            return None;
        }
        Some(if xs {
            let ci = if i == 0 { 0 } else { nx - 1 };
            (self.idx(ci, j - 1), self.idx(ci, j), true)
        } else {
            let cj = if j == 0 { 0 } else { ny - 1 };
            (self.idx(i - 1, cj), self.idx(i, cj), false)
        })
    }

    /// cellules (non bloquées) autour du nœud (i, j)
    fn node_cells(&self, i: usize, j: usize) -> Vec<usize> {
        let mut v = vec![];
        for (di, dj) in [(-1isize, -1isize), (0, -1), (-1, 0), (0, 0)] {
            let (ci, cj) = (i as isize + di, j as isize + dj);
            if ci >= 0 && cj >= 0 && (ci as usize) < self.nx && (cj as usize) < self.ny {
                let c = self.idx(ci as usize, cj as usize);
                if !self.fr_blocked(c) {
                    v.push(c);
                }
            }
        }
        v
    }

    /// part de contact, tan φ et pression de contact de chaque cellule (voir l'en-tête du module)
    pub(crate) fn friction_geometry(&self) -> FrictionGeom {
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        let n = nx * ny;
        let np = self.reg.phases.len();
        let gn = (self.gravity[0].powi(2) + self.gravity[1].powi(2)).sqrt();
        let mut g = FrictionGeom { frac: vec![0.0; n], tanphi: vec![0.0; n], ps: vec![0.0; n] };
        if gn == 0.0 || !self.has_friction() {
            return g;
        }
        let mut a_s = vec![0.0; n];
        let mut w = vec![0.0; n]; // poids déjaugé des grains de la cellule par unité de surface (Pa) : haut du massif au bord du domaine
        let mut ramp = vec![0.0; n];
        let mut amx = vec![1.0; n];
        let mut rhof = vec![0.0; n];
        // (trois passes parallèles : par cellule, par cellule, par ligne le long de la gravité)
        let (asp, wp, rpp, amp, rfp, tpp) = (
            SyncPtr(a_s.as_mut_ptr()),
            SyncPtr(w.as_mut_ptr()),
            SyncPtr(ramp.as_mut_ptr()),
            SyncPtr(amx.as_mut_ptr()),
            SyncPtr(rhof.as_mut_ptr()),
            SyncPtr(g.tanphi.as_mut_ptr()),
        );
        // SAFETY (écritures des trois passes) : chaque cellule n'est écrite que par sa tranche
        for_ranges(n, MIN_HEAVY, |lo, hi| {
        for c in lo..hi {
            if self.fr_blocked(c) {
                continue;
            }
            let (mut as_, mut ms, mut af, mut mf, mut tp, mut am) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for k in 0..np {
                let a = self.alpha[k][c].max(0.0);
                let ph = &self.reg.phases[k];
                if ph.is_granular() {
                    as_ += a;
                    ms += self.mass[k][c].max(0.0);
                    tp += a * ph.friction_angle.to_radians().tan();
                    am += a * ph.alpha_max;
                } else {
                    af += a;
                    mf += self.mass[k][c].max(0.0);
                }
            }
            let rho_f = if af > 1e-12 { mf / af } else { 0.0 };
            unsafe { *rfp.at(c) = rho_f };
            if as_ <= 1e-9 {
                continue;
            }
            let rho_s = ms / as_;
            let amax = am / as_;
            let ac = amax - 0.1;
            unsafe {
                *asp.at(c) = as_;
                *wp.at(c) = (rho_s - rho_f).max(0.0) * as_ * gn * dx;
                *tpp.at(c) = tp / as_;
                *amp.at(c) = amax;
                *rpp.at(c) = ((as_ - ac) / (amax - ac)).clamp(0.0, 1.0);
            }
        }
        });
        // cellules en contact : tassées (α_s ≥ α_c), ou posées sur une cellule tassée (surface d'un tas, cellule partiellement remplie) ;
        // part de la cellule occupée par le matériau granulaire tassé : α_s / α_max
        let vertical = self.gravity[1].abs() >= self.gravity[0].abs();
        let down = if vertical { self.gravity[1] < 0.0 } else { self.gravity[0] < 0.0 };
        let below = |c: usize| -> Option<usize> {
            let (i, j) = (c % nx, c / nx);
            if vertical {
                if down { (j > 0).then(|| c - nx) } else { (j + 1 < ny).then(|| c + nx) }
            } else if down {
                (i > 0).then(|| c - 1)
            } else {
                (i + 1 < nx).then(|| c + 1)
            }
        };
        {
            let fp = SyncPtr(g.frac.as_mut_ptr());
            let (a_s, ramp, amx) = (&a_s, &ramp, &amx);
            for_ranges(n, MIN_LIGHT, |lo, hi| {
                for c in lo..hi {
                    if a_s[c] <= 1e-9 || self.fr_blocked(c) {
                        continue;
                    }
                    let rest = below(c).map_or(true, |b| self.fr_blocked(b) || ramp[b] > 0.0);
                    if ramp[c] > 0.0 || rest {
                        unsafe { *fp.at(c) = (a_s[c] / amx[c]).clamp(0.0, 1.0) }
                    }
                }
            });
        }
        // pression de contact p_s (pas précédent) : lits perméables, σ' de la projection ; lits étanches, pression du mélange (contrainte
        // MOYENNE, nulle au bord libre d'une falaise) moins celle du fluide des pores (hydrostatique depuis le haut du massif), le long
        // de la gravité (axe dominant)
        let (lines, len) = if vertical { (nx, ny) } else { (ny, nx) };
        let psp = SyncPtr(g.ps.as_mut_ptr());
        let (frac, rhof, w) = (&g.frac, &rhof, &w);
        let two_p = self.skel.len() == n && self.sigma.len() == n;
        for_rows(lines, len, MIN_HEAVY, |l| {
            let mut pf = f64::NAN;
            let mut prev: Option<usize> = None;
            for t in 0..len {
                let s_ = if down { len - 1 - t } else { t };
                let c = if vertical { self.idx(l, s_) } else { self.idx(s_, l) };
                if self.fr_blocked(c) || frac[c] <= 0.0 {
                    pf = f64::NAN;
                    prev = if self.fr_blocked(c) { None } else { Some(c) };
                    continue;
                }
                if pf.is_nan() {
                    pf = match prev { Some(q) => self.p[q] + 0.5 * (rhof[q] + rhof[c]) * gn * dx, None => self.p[c] - 0.5 * w[c] };
                } else if let Some(q) = prev {
                    pf += 0.5 * (rhof[q] + rhof[c]) * gn * dx;
                }
                let ps = if two_p && self.skel[c] { self.sigma[c] } else { self.p[c] - pf };
                unsafe { *psp.at(c) = ps.max(0.0) };
                prev = Some(c);
            }
        });
        g
    }

    /// |D|² = ½ D:D au centre de la cellule (i, j) pour le champ de faces (u, v)
    fn strain_rate2(&self, u: &[f64], v: &[f64], i: usize, j: usize) -> f64 {
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        let ui = |i: usize, j: usize| u[j * (nx + 1) + i];
        let vi = |i: usize, j: usize| v[j * nx + i];
        let dxx = (ui(i + 1, j) - ui(i, j)) / dx;
        let dyy = (vi(i, j + 1) - vi(i, j)) / dx;
        // ∂u/∂y et ∂v/∂x centrés (décentrés au bord), moyennés sur les deux faces de la cellule
        let (jm, jp) = (j.saturating_sub(1), (j + 1).min(ny - 1));
        let (im, ip) = (i.saturating_sub(1), (i + 1).min(nx - 1));
        let dudy = 0.5 * ((ui(i, jp) - ui(i, jm)) + (ui(i + 1, jp) - ui(i + 1, jm))) / ((jp - jm).max(1) as f64 * dx);
        let dvdx = 0.5 * ((vi(ip, j) - vi(im, j)) + (vi(ip, j + 1) - vi(im, j + 1))) / ((ip - im).max(1) as f64 * dx);
        let dxy = 0.5 * (dudy + dvdx);
        0.5 * (dxx * dxx + dyy * dyy + 2.0 * dxy * dxy)
    }

    /// viscosité de frottement μ_g (Pa·s) par cellule pour le champ de vitesse (u, v) (0 hors du sable tassé)
    pub(crate) fn friction_mu(&self, g: &FrictionGeom, u: &[f64], v: &[f64], dt: f64) -> Vec<f64> {
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        let mut mu = vec![0.0; nx * ny];
        let mp = SyncPtr(mu.as_mut_ptr());
        for_rows(ny, nx, MIN_HEAVY, |j| {
            for i in 0..nx {
                let c = self.idx(i, j);
                if g.frac[c] <= 0.0 || self.fr_blocked(c) {
                    continue;
                }
                let d2 = self.strain_rate2(u, v, i, j);
                let m = g.frac[c] * g.tanphi[c] * g.ps[c] / (2.0 * (d2 + FRICTION_DELTA * FRICTION_DELTA).sqrt());
                // SAFETY : la cellule c n'est écrite que par sa ligne
                unsafe { *mp.at(c) = m.min(FRICTION_K_MAX * self.rho_mix[c] * dx * dx / dt) };
            }
        });
        mu
    }

    /// part implicite de la viscosité des fluides : μ − plafond explicite (0 sans viscosité implicite)
    pub(crate) fn implicit_fluid_mu(&self, dt: f64) -> Vec<f64> {
        let n = self.nx * self.ny;
        collect(n, MIN_LIGHT, |c| if self.fr_blocked(c) || !self.implicit_viscosity { 0.0 } else { (self.mu_cell[c] - self.explicit_mu_cap(c, dt)).max(0.0) })
    }

    /// viscosité des fluides traitée implicitement aux nœuds intérieurs (quatre mailles non bloquées) et à ceux des bords ouverts (deux
    /// mailles), 0 ailleurs : μ_n − min(μ_n, plafond explicite du nœud), μ_n la moyenne harmonique des viscosités des mailles. Complète exactement le nœud explicite
    /// de `add_forces` : les deux parties redonnent μ_n, l'opérateur ne dépend pas du partage. Partager chaque maille puis moyenner
    /// ne le ferait pas : la moyenne harmonique d'une somme dépasse la somme des moyennes, et μ_n tomberait de 1.98 à 1.02 fois le
    /// plafond entre deux mailles au plafond et deux mailles cent fois au-dessus (AUDIT.md B3)
    pub(crate) fn implicit_node_mu(&self, dt: f64) -> Vec<f64> {
        let (nx, ny) = (self.nx, self.ny);
        let nn = (nx + 1) * (ny + 1);
        if !(self.implicit_viscosity && dt > 0.0) {
            return vec![0.0; nn];
        }
        collect(nn, MIN_LIGHT, |q| {
            let (i, j) = (q % (nx + 1), q / (nx + 1));
            if i == 0 || j == 0 || i == nx || j == ny {
                return match self.open_node_cells(i, j) {
                    Some((a, b, _)) if !self.fr_blocked(a) && !self.fr_blocked(b) => {
                        (super::mp_force::harmonic_mean(&[self.mu_cell[a], self.mu_cell[b]]) - self.explicit_node_mu_cap([a, b, a, b], dt)).max(0.0)
                    }
                    _ => 0.0,
                };
            }
            let cs = [self.idx(i - 1, j - 1), self.idx(i, j - 1), self.idx(i - 1, j), self.idx(i, j)];
            if cs.iter().any(|&c| self.fr_blocked(c)) {
                return 0.0;
            }
            (super::mp_force::harmonic_mean(&cs.map(|c| self.mu_cell[c])) - self.explicit_node_mu_cap(cs, dt)).max(0.0)
        })
    }

    /// Viscosité implicite (frottement des grains + excès de viscosité des fluides) sur la vitesse prédite (us, vs) pendant dt (voir
    /// l'en-tête du module). À appeler juste avant la projection, `self.p` étant encore la pression du pas précédent. Renvoie le nombre
    /// d'itérations du gradient conjugué.
    /// `heat` : dissipation visqueuse (W/m³ par maille) à laquelle s'ajoute celle de la part implicite des fluides (AUDIT.md D4) ;
    /// le frottement des grains chauffe lui-même ses groupes (`add_granular_heat`)
    pub(crate) fn apply_implicit_viscosity(&mut self, dt: f64, us: &mut [f64], vs: &mut [f64], heat: &mut Vec<f64>) -> usize {
        self.last_friction_iters = 0;
        if !self.viscous {
            return 0;
        }
        let friction = self.has_friction();
        // lits perméables : pression de contact du pas courant (voir `presolve_contact_stress`), dont dépendent p_s et u_f
        if friction && self.percolation {
            self.presolve_contact_stress(us, vs, dt);
        }
        let geom = self.friction_geometry();
        let mg = if friction { self.friction_mu(&geom, &self.u, &self.v, dt) } else { vec![0.0; self.nx * self.ny] };
        let mi = self.implicit_fluid_mu(dt);
        let mi_node = self.implicit_node_mu(dt);
        if !mg.iter().chain(mi.iter()).chain(mi_node.iter()).any(|&m| m > 0.0) {
            return 0;
        }
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        let (nu, nv) = ((nx + 1) * ny, nx * (ny + 1));
        let nn = (nx + 1) * (ny + 1);
        let kinds: Vec<NodeKind> = map_ranges(nn, MIN_HEAVY, |lo, hi| (lo..hi).map(|q| self.node_kind(q % (nx + 1), q / (nx + 1))).collect::<Vec<_>>()).concat();
        let cells: Vec<Vec<usize>> =
            map_ranges(nn, MIN_HEAVY, |lo, hi| (lo..hi).map(|q| self.node_cells(q % (nx + 1), q / (nx + 1))).collect::<Vec<_>>()).into_iter().flatten().collect();
        // parois adhérentes (bords, surfaces des solides) : vitesse de la paroi à leurs nœuds (fluides et grains y adhèrent à cette
        // vitesse) ; coins saillants des solides adhérents (les fluides seuls)
        let walls = NodeWalls {
            vel: (0..nn)
                .map(|q| {
                    let (i, j) = (q % (nx + 1), q / (nx + 1));
                    if matches!(kinds[q], NodeKind::Floor | NodeKind::Ceiling | NodeKind::Left | NodeKind::Right) { self.wall_node_vel(i, j) } else { None }
                })
                .collect(),
            corner: (0..nn).map(|q| if kinds[q] == NodeKind::None { self.corner_node(q % (nx + 1), q / (nx + 1)) } else { None }).collect(),
        };
        // inconnues : faces intérieures entre deux cellules fluides
        let mut ku = vec![false; nu];
        let mut rho_u = vec![0.0; nu];
        for j in 0..ny {
            for i in 1..nx {
                let (a, b) = (self.idx(i - 1, j), self.idx(i, j));
                if !self.fr_blocked(a) && !self.fr_blocked(b) {
                    let f = j * (nx + 1) + i;
                    ku[f] = true;
                    rho_u[f] = self.face_rho_x(i, j);
                }
            }
        }
        let mut kv = vec![false; nv];
        let mut rho_v = vec![0.0; nv];
        for j in 1..ny {
            for i in 0..nx {
                let (a, b) = (self.idx(i, j - 1), self.idx(i, j));
                if !self.fr_blocked(a) && !self.fr_blocked(b) {
                    let f = j * nx + i;
                    kv[f] = true;
                    rho_v[f] = self.face_rho_y(i, j);
                }
            }
        }
        // vitesse qui équilibre déjà la pression du pas précédent : u_f = u* − dt ∇pⁿ / ρ_f (pression du mélange : p + σ' dans les lits
        // perméables) ; faces fixes (parois, solides) à 0 — u* y porte encore dt·g (la projection les annule), qui fausserait le
        // cisaillement de la couche voisine (et la chaleur de frottement)
        let mut uf = us.to_vec();
        let mut vf = vs.to_vec();
        for j in 0..ny {
            for i in 0..=nx {
                let f = j * (nx + 1) + i;
                let fixed = if i == 0 { matches!(self.bc[0], Bc::Wall) } else if i == nx { matches!(self.bc[1], Bc::Wall) } else { !ku[f] };
                let solid_side = (i > 0 && self.fr_blocked(self.idx(i - 1, j))) || (i < nx && self.fr_blocked(self.idx(i, j)));
                if fixed || solid_side {
                    uf[f] = 0.0;
                }
            }
        }
        for j in 0..=ny {
            for i in 0..nx {
                let f = j * nx + i;
                let fixed = if j == 0 { matches!(self.bc[2], Bc::Wall) } else if j == ny { matches!(self.bc[3], Bc::Wall) } else { !kv[f] };
                let solid_side = (j > 0 && self.fr_blocked(self.idx(i, j - 1))) || (j < ny && self.fr_blocked(self.idx(i, j)));
                if fixed || solid_side {
                    vf[f] = 0.0;
                }
            }
        }
        {
            let pt: Vec<f64> = if self.sigma.len() == self.p.len() { self.p.iter().zip(&self.sigma).map(|(a, b)| a + b).collect() } else { self.p.clone() };
            let p = &pt;
            // corps rigides : la vitesse de face que donnerait la projection, A (u* − dt ∇p / ρ_f) + A (1 − A) V_corps
            // (`face_velocities`) ; ρ_f, masse du fluide par volume de maille, y tend vers 0 avec l'ouverture A, et le seul
            // u* − dt ∇p / ρ_f atteignait 7.8e3 m/s autour d'une maille couverte à 1 − 2e-6 (chaleur visqueuse : 6e6 K)
            let (bodies, moving) = (self.has_bodies(), self.has_moving_bodies());
            let blend = |a: f64, x: f64, ub: f64| if !bodies { x } else if moving { a * x + a * (1.0 - a) * ub } else { a * x };
            for j in 0..ny {
                for i in 1..nx {
                    let f = j * (nx + 1) + i;
                    if ku[f] {
                        uf[f] = blend(self.u_open(i, j), uf[f] - dt / rho_u[f] * (p[j * nx + i] - p[j * nx + i - 1]) / dx, self.u_body_vel(f));
                    }
                }
            }
            for j in 1..ny {
                for i in 0..nx {
                    let f = j * nx + i;
                    if kv[f] {
                        vf[f] = blend(self.v_open(i, j), vf[f] - dt / rho_v[f] * (p[j * nx + i] - p[(j - 1) * nx + i]) / dx, self.v_body_vel(f));
                    }
                }
            }
        }
        let (total, xu, xv) =
            solve_viscous(nx, ny, dx, dt, &mg, &mi, &mi_node, &kinds, &cells, &walls, &ku, &kv, &rho_u, &rho_v, &uf, &vf, self.friction_max_iter);
        // chaleur de frottement Φ dt (Φ = τ : D, part des grains) rendue aux groupes granulaires de la cellule ; dissipation de la part
        // implicite des fluides, rendue avec la part explicite (`add_viscous_heat`)
        let fluid = mi.iter().chain(mi_node.iter()).any(|&m| m > 0.0);
        if friction || fluid {
            let wu: Vec<f64> = (0..nu).map(|f| uf[f] + xu[f]).collect();
            let wv: Vec<f64> = (0..nv).map(|f| vf[f] + xv[f]).collect();
            if friction {
                let fh = friction_dissipation(nx, ny, dx, &mg, &kinds, &cells, &walls, &wu, &wv);
                self.add_granular_heat(&fh, dt);
            }
            if fluid {
                let phi = fluid_dissipation(nx, ny, dx, &mi, &mi_node, &self.mu_cell, &kinds, &cells, &walls, &wu, &wv);
                if heat.len() != nx * ny {
                    *heat = vec![0.0; nx * ny];
                }
                for (h, p) in heat.iter_mut().zip(&phi) {
                    *h += p;
                }
            }
        }
        for f in 0..nu {
            us[f] += xu[f];
        }
        for f in 0..nv {
            vs[f] += xv[f];
        }
        self.last_friction_iters = total;
        total
    }

    /// ajoute dt·Φ_c (J/m³) aux groupes granulaires de chaque cellule, au prorata de leur fraction volumique
    fn add_granular_heat(&mut self, phi: &[f64], dt: f64) {
        let np = self.reg.phases.len();
        for c in 0..self.nx * self.ny {
            if !(phi[c] > 0.0) || self.is_solid(c) {
                continue;
            }
            let a_s: f64 = (0..np).filter(|&k| self.reg.phases[k].is_granular()).map(|k| self.alpha[k][c].max(0.0)).sum();
            if a_s <= 0.0 {
                continue;
            }
            for k in 0..np {
                if self.reg.phases[k].is_granular() && self.alpha[k][c] > 0.0 {
                    let g = self.group_of[k];
                    self.eg[g][c] += dt * phi[c] * self.alpha[k][c] / a_s;
                }
            }
            self.friction_heat += dt * phi[c] * self.dx * self.dx;
            self.cell_sync(c);
        }
    }
}

/// Parois adhérentes vues des nœuds : vitesse de la paroi aux nœuds de paroi droite (`wall_node_vel`), coins saillants des solides
/// adhérents (`corner_node` : place de la maille solide autour du nœud, vitesse de sa surface).
pub(crate) struct NodeWalls {
    pub vel: Vec<Option<f64>>,
    pub corner: Vec<Option<(usize, [f64; 2])>>,
}

/// contrainte de cisaillement au nœud q (genre `kind`) : μ_g avec non-glissement aux parois, μ_i (fluides) aux nœuds intérieurs et
/// contre une paroi adhérente (μ_i nul aux autres parois) ; `uw` : vitesse de la paroi (0 pour une paroi immobile, et dans l'opérateur
/// du gradient conjugué, linéaire : la vitesse de la paroi n'entre que dans le second membre). Coin saillant d'un solide adhérent
/// (`corner` : place de la maille solide, vitesse de sa surface — nulle dans l'opérateur) : μ_i, schéma intérieur, les deux faces de
/// la maille solide prenant la vitesse de sa surface (miroir de `corner_node_shear`).
#[allow(clippy::too_many_arguments)]
fn node_txy(
    kind: NodeKind, mgn: f64, min: f64, uw: f64, corner: Option<(usize, [f64; 2])>, wu: &[f64], wv: &[f64], nx: usize, i: usize, j: usize, dx: f64,
) -> f64 {
    let ui = |i: usize, j: usize| wu[j * (nx + 1) + i];
    let vi = |i: usize, j: usize| wv[j * nx + i];
    let m = mgn + min;
    match kind {
        NodeKind::Interior => m * ((ui(i, j) - ui(i, j - 1)) + (vi(i, j) - vi(i - 1, j))) / dx,
        NodeKind::Floor => m * 2.0 * (ui(i, j) - uw) / dx,
        NodeKind::Ceiling => -m * 2.0 * (ui(i, j - 1) - uw) / dx,
        NodeKind::Left => m * 2.0 * (vi(i, j) - uw) / dx,
        NodeKind::Right => -m * 2.0 * (vi(i - 1, j) - uw) / dx,
        NodeKind::OpenX => m * (ui(i, j) - ui(i, j - 1)) / dx,
        NodeKind::OpenY => m * (vi(i, j) - vi(i - 1, j)) / dx,
        NodeKind::None => match corner {
            Some((q, w)) => {
                let (mut ub, mut ua, mut vl, mut vr) = (ui(i, j - 1), ui(i, j), vi(i - 1, j), vi(i, j));
                match q {
                    0 => (ub, vl) = (w[0], w[1]),
                    1 => (ub, vr) = (w[0], w[1]),
                    2 => (ua, vl) = (w[0], w[1]),
                    _ => (ua, vr) = (w[0], w[1]),
                }
                min * ((ua - ub) + (vr - vl)) / dx
            }
            None => 0.0,
        },
    }
}

/// viscosités aux nœuds : (μ_g moyen des cellules non bloquées, μ_i aux nœuds intérieurs, contre les parois adhérentes et aux
/// coins saillants des solides adhérents, `walls`). μ_i d'un nœud intérieur : `mi_node` (moyenne harmonique, `implicit_node_mu`) ;
/// parois et coins : moyenne arithmétique des mailles fluides, côte à côte le long de la paroi. Le frottement des grains μ_g,
/// plastique, garde la moyenne arithmétique.
fn node_mu(kinds: &[NodeKind], cells: &[Vec<usize>], walls: &NodeWalls, mg: &[f64], mi: &[f64], mi_node: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut a = vec![0.0; kinds.len()];
    let mut b = vec![0.0; kinds.len()];
    for q in 0..kinds.len() {
        if cells[q].is_empty() {
            continue;
        }
        let k = cells[q].len() as f64;
        if !matches!(kinds[q], NodeKind::None | NodeKind::OpenX | NodeKind::OpenY) {
            a[q] = cells[q].iter().map(|&c| mg[c]).sum::<f64>() / k;
        }
        if matches!(kinds[q], NodeKind::Interior | NodeKind::OpenX | NodeKind::OpenY) {
            b[q] = mi_node[q];
        } else if walls.vel[q].is_some() || walls.corner[q].is_some() {
            b[q] = cells[q].iter().map(|&c| mi[c]).sum::<f64>() / k;
        }
    }
    (a, b)
}

/// Blocs diagonaux A_uu et A_vv de l'opérateur A = ρ/dt − F de `solve_viscous`, en matrices 5 points sur le maillage de chaque
/// composante (u : (nx + 1) × ny, v : nx × (ny + 1), mêmes indices que les faces). Deux faces voisines de même composante sont
/// couplées par la cellule qui les sépare, (2μ − ⅔μ_i)/dx² (contrainte normale), ou par le nœud intérieur qui les sépare, μ_n/dx²
/// (cisaillement). Parois et coins saillants n'agissent que sur la diagonale, qui est celle de Jacobi (du, dv) : chaque bloc est la
/// sous-matrice principale de A sur sa composante, symétrique à diagonale strictement dominante (ρ/dt > 0), donc définie positive.
/// Faces fixes : lignes inactives (identité).
#[allow(clippy::too_many_arguments)]
fn viscous_diag_blocks(
    nx: usize, ny: usize, dx2: f64, mu: &[f64], mi: &[f64], mgn: &[f64], min: &[f64], kinds: &[NodeKind], ku: &[bool], kv: &[bool], du: &[f64],
    dv: &[f64],
) -> (Level, Level) {
    let (nu, nv, nxu) = ((nx + 1) * ny, nx * (ny + 1), nx + 1);
    let normal = |c: usize| (2.0 * mu[c] - 2.0 / 3.0 * mi[c]) / dx2;
    let shear = |q: usize| if kinds[q] == NodeKind::Interior { (mgn[q] + min[q]) / dx2 } else { 0.0 };
    let (mut aeu, mut anu) = (vec![0.0; nu], vec![0.0; nu]);
    for j in 0..ny {
        for i in 0..=nx {
            let f = j * nxu + i;
            if !ku[f] {
                continue;
            }
            // u(i, j) – u(i + 1, j) : cellule (i, j) ; u(i, j) – u(i, j + 1) : nœud (i, j + 1)
            if i < nx && ku[f + 1] {
                aeu[f] = normal(j * nx + i);
            }
            if j + 1 < ny && ku[f + nxu] {
                anu[f] = shear((j + 1) * nxu + i);
            }
        }
    }
    let (mut aev, mut anv) = (vec![0.0; nv], vec![0.0; nv]);
    for j in 0..=ny {
        for i in 0..nx {
            let f = j * nx + i;
            if !kv[f] {
                continue;
            }
            // v(i, j) – v(i + 1, j) : nœud (i + 1, j) ; v(i, j) – v(i, j + 1) : cellule (i, j)
            if i + 1 < nx && kv[f + 1] {
                aev[f] = shear(j * nxu + i + 1);
            }
            if j < ny && kv[f + nx] {
                anv[f] = normal(j * nx + i);
            }
        }
    }
    (
        Level { nx: nxu, ny, diag: du.to_vec(), ae: aeu, an: anu, active: ku.to_vec() },
        Level { nx, ny: ny + 1, diag: dv.to_vec(), ae: aev, an: anv, active: kv.to_vec() },
    )
}

/// Résout (ρ/dt) δ − F(δ) = F(u_f) (δ = 0 sur les faces fixes) par gradient conjugué préconditionné ; renvoie (itérations, δu, δv).
/// Préconditionneur (AUDIT.md P4) : un V-cycle multigrille par composante sur les blocs diagonaux A_uu et A_vv
/// (`viscous_diag_blocks`) ; les termes croisés u–v (∂v/∂x du cisaillement, dilatation) restent dans l'opérateur. Bloc-diagonal de
/// deux opérateurs symétriques définis positifs : le gradient conjugué reste valide, critère d'arrêt inchangé.
#[allow(clippy::too_many_arguments)]
fn solve_viscous(
    nx: usize, ny: usize, dx: f64, dt: f64, mg: &[f64], mi: &[f64], mi_node: &[f64], kinds: &[NodeKind], cells: &[Vec<usize>], walls: &NodeWalls, ku: &[bool],
    kv: &[bool], rho_u: &[f64], rho_v: &[f64], uf: &[f64], vf: &[f64], max_it: usize,
) -> (usize, Vec<f64>, Vec<f64>) {
    // (parallèle par tranches, `mp_par` : chaque face / cellule / nœud calculé comme en séquentiel ; produits scalaires par blocs fixes)
    use super::mp_par::{dsum, for_ranges, for_rows, MIN_LIGHT};
    use super::multiphase::SyncPtr;
    let (nu, nv) = ((nx + 1) * ny, nx * (ny + 1));
    let dx2 = dx * dx;
    let mu: Vec<f64> = mg.iter().zip(mi).map(|(a, b)| a + b).collect();
    let (mgn, min) = node_mu(kinds, cells, walls, mg, mi, mi_node);
    // contraintes (tampons réutilisés) : normales par cellule, de cisaillement par nœud
    let mut txx = vec![0.0; nx * ny];
    let mut tyy = vec![0.0; nx * ny];
    let mut txy = vec![0.0; (nx + 1) * (ny + 1)];
    // F(w) ; `rhs` : second membre, la vitesse des parois adhérentes y entre (l'opérateur A, linéaire, ne la voit pas)
    let force = |wu: &[f64], wv: &[f64], rhs: bool, fu: &mut [f64], fv: &mut [f64], txx: &mut [f64], tyy: &mut [f64], txy: &mut [f64]| {
        let ui = |i: usize, j: usize| wu[j * (nx + 1) + i];
        let vi = |i: usize, j: usize| wv[j * nx + i];
        // SAFETY (écritures de ce bloc) : chaque cellule, nœud ou face n'est écrit que par sa ligne
        {
            let (xp, yp) = (SyncPtr(txx.as_mut_ptr()), SyncPtr(tyy.as_mut_ptr()));
            for_rows(ny, nx, MIN_LIGHT, |j| {
                for i in 0..nx {
                    let c = j * nx + i;
                    // contraintes normales 2 μ ∂u/∂x − ⅔ μ_i ∇·u : le terme de dilatation (Stokes) pour les seuls fluides, μ_i ; l'opérateur
                    // reste symétrique défini positif (énergie 2μ(a² + b²) − ⅔μ_i(a + b)² ≥ (4/3)μ_i(a² − ab + b²) ≥ 0)
                    let (a, b) = if mu[c] > 0.0 {
                        let (ex, ey) = ((ui(i + 1, j) - ui(i, j)) / dx, (vi(i, j + 1) - vi(i, j)) / dx);
                        let dil = 2.0 / 3.0 * mi[c] * (ex + ey);
                        (2.0 * mu[c] * ex - dil, 2.0 * mu[c] * ey - dil)
                    } else {
                        (0.0, 0.0)
                    };
                    unsafe {
                        *xp.at(c) = a;
                        *yp.at(c) = b;
                    }
                }
            });
        }
        {
            let tp = SyncPtr(txy.as_mut_ptr());
            for_rows(ny + 1, nx + 1, MIN_LIGHT, |j| {
                for i in 0..=nx {
                    let q = j * (nx + 1) + i;
                    let uw = if rhs { walls.vel[q].unwrap_or(0.0) } else { 0.0 };
                    let cw = walls.corner[q].map(|(k, w)| (k, if rhs { w } else { [0.0; 2] }));
                    // (nœud d'un bord ouvert : faces du bord, données — dans le second membre seulement)
                    let data = matches!(kinds[q], NodeKind::OpenX | NodeKind::OpenY);
                    let t = if (mgn[q] > 0.0 || min[q] > 0.0) && (rhs || !data) { node_txy(kinds[q], mgn[q], min[q], uw, cw, wu, wv, nx, i, j, dx) } else { 0.0 };
                    unsafe { *tp.at(q) = t }
                }
            });
        }
        let (txx, tyy, txy) = (&*txx, &*tyy, &*txy);
        {
            let up = SyncPtr(fu.as_mut_ptr());
            for_rows(ny, nx + 1, MIN_LIGHT, |j| {
                for i in 1..nx {
                    let f = j * (nx + 1) + i;
                    let v = if ku[f] { (txx[j * nx + i] - txx[j * nx + i - 1]) / dx + (txy[(j + 1) * (nx + 1) + i] - txy[j * (nx + 1) + i]) / dx } else { 0.0 };
                    unsafe { *up.at(f) = v }
                }
            });
        }
        {
            let vp = SyncPtr(fv.as_mut_ptr());
            for_rows(ny + 1, nx, MIN_LIGHT, |j| {
                if j == 0 || j >= ny {
                    return;
                }
                for i in 0..nx {
                    let f = j * nx + i;
                    let v = if kv[f] { (tyy[j * nx + i] - tyy[(j - 1) * nx + i]) / dx + (txy[j * (nx + 1) + i + 1] - txy[j * (nx + 1) + i]) / dx } else { 0.0 };
                    unsafe { *vp.at(f) = v }
                }
            });
        }
    };
    // diagonale de A = ρ/dt − F (préconditionneur de Jacobi) : contribution d'un nœud à la face qu'il cisaille
    let nodec = |q: usize, wall: NodeKind| -> f64 {
        match kinds[q] {
            NodeKind::Interior => mgn[q] + min[q],
            k if k == wall => 2.0 * (mgn[q] + min[q]),
            NodeKind::None if walls.corner[q].is_some() => min[q],
            _ => 0.0,
        }
    };
    let mut du = vec![1.0; nu];
    for j in 0..ny {
        for i in 1..nx {
            let f = j * (nx + 1) + i;
            if ku[f] {
                let (a, b) = (j * nx + i - 1, j * nx + i);
                du[f] = rho_u[f] / dt + (2.0 * (mu[a] + mu[b]) - 2.0 / 3.0 * (mi[a] + mi[b])) / dx2
                    + (nodec((j + 1) * (nx + 1) + i, NodeKind::Ceiling) + nodec(j * (nx + 1) + i, NodeKind::Floor)) / dx2;
            }
        }
    }
    let mut dv = vec![1.0; nv];
    for j in 1..ny {
        for i in 0..nx {
            let f = j * nx + i;
            if kv[f] {
                let (a, b) = ((j - 1) * nx + i, j * nx + i);
                dv[f] = rho_v[f] / dt + (2.0 * (mu[a] + mu[b]) - 2.0 / 3.0 * (mi[a] + mi[b])) / dx2
                    + (nodec(j * (nx + 1) + i + 1, NodeKind::Right) + nodec(j * (nx + 1) + i, NodeKind::Left)) / dx2;
            }
        }
    }
    let (mut ru, mut rv) = (vec![0.0; nu], vec![0.0; nv]);
    force(uf, vf, true, &mut ru, &mut rv, &mut txx, &mut tyy, &mut txy);
    let (mut mgu, mut mgv) = {
        let (lu, lv) = viscous_diag_blocks(nx, ny, dx2, &mu, mi, &mgn, &min, kinds, ku, kv, &du, &dv);
        let (mut a, mut b) = (Multigrid::new(lu), Multigrid::new(lv));
        // un balayage rouge-noir avant et après la correction grossière, pas deux : moins d'itérations avec deux (9.7 au lieu de 12 sur
        // la colonne de sable en 320 × 240), mais chacune plus chère — le poste des forces y gagne 3 %, 10 % dans le lit fluidisé
        (a.pre, a.post, b.pre, b.post) = (1, 1, 1, 1);
        (a, b)
    };
    // z = M⁻¹ r, un V-cycle par composante
    let mut prec = |ru: &[f64], rv: &[f64], zu: &mut [f64], zv: &mut [f64]| {
        mgu.precondition(ru, zu);
        mgv.precondition(rv, zv);
    };
    let apply = |xu: &[f64], xv: &[f64], au: &mut [f64], av: &mut [f64], txx: &mut [f64], tyy: &mut [f64], txy: &mut [f64]| {
        force(xu, xv, false, au, av, txx, tyy, txy);
        let (ap, bp) = (SyncPtr(au.as_mut_ptr()), SyncPtr(av.as_mut_ptr()));
        // SAFETY : chaque face dans une seule tranche
        for_ranges(nu, MIN_LIGHT, |lo, hi| {
            for f in lo..hi {
                unsafe { *ap.at(f) = if ku[f] { rho_u[f] / dt * xu[f] - *ap.at(f) } else { 0.0 } }
            }
        });
        for_ranges(nv, MIN_LIGHT, |lo, hi| {
            for f in lo..hi {
                unsafe { *bp.at(f) = if kv[f] { rho_v[f] / dt * xv[f] - *bp.at(f) } else { 0.0 } }
            }
        });
    };
    let dot = |a: &[f64], b: &[f64], c: &[f64], d: &[f64]| dsum(a.len(), |i| a[i] * b[i]) + dsum(c.len(), |i| c[i] * d[i]);
    let (mut xu, mut xv) = (vec![0.0; nu], vec![0.0; nv]);
    let (mut zu, mut zv) = (vec![0.0; nu], vec![0.0; nv]);
    prec(&ru, &rv, &mut zu, &mut zv);
    let (mut pu, mut pv) = (zu.clone(), zv.clone());
    let (mut au, mut av) = (vec![0.0; nu], vec![0.0; nv]);
    let mut rz = dot(&ru, &zu, &rv, &zv);
    let r0 = dot(&ru, &ru, &rv, &rv).sqrt();
    let mut it = 0;
    // x += α p ; r −= α A p (sur les faces u puis v) ; z = M⁻¹ r ; puis p = z + β p
    let step_xr = |x: &mut [f64], r: &mut [f64], p: &[f64], a: &[f64], al: f64| {
        let (xp, rp) = (SyncPtr(x.as_mut_ptr()), SyncPtr(r.as_mut_ptr()));
        // SAFETY : chaque face dans une seule tranche
        for_ranges(x.len(), MIN_LIGHT, |lo, hi| {
            for f in lo..hi {
                unsafe {
                    *xp.at(f) += al * p[f];
                    *rp.at(f) -= al * a[f];
                }
            }
        });
    };
    let step_p = |p: &mut [f64], z: &[f64], be: f64| {
        let pp = SyncPtr(p.as_mut_ptr());
        // SAFETY : chaque face dans une seule tranche
        for_ranges(p.len(), MIN_LIGHT, |lo, hi| {
            for f in lo..hi {
                unsafe { *pp.at(f) = z[f] + be * *pp.at(f) }
            }
        });
    };
    while it < max_it && r0 > 0.0 {
        let rn = dot(&ru, &ru, &rv, &rv).sqrt();
        if rn <= FRICTION_TOL * r0 {
            break;
        }
        apply(&pu, &pv, &mut au, &mut av, &mut txx, &mut tyy, &mut txy);
        let pap = dot(&pu, &au, &pv, &av);
        if pap <= 0.0 {
            break;
        }
        let al = rz / pap;
        step_xr(&mut xu, &mut ru, &pu, &au, al);
        step_xr(&mut xv, &mut rv, &pv, &av, al);
        prec(&ru, &rv, &mut zu, &mut zv);
        let rz2 = dot(&ru, &zu, &rv, &zv);
        let be = rz2 / rz.max(1e-300);
        rz = rz2;
        step_p(&mut pu, &zu, be);
        step_p(&mut pv, &zv, be);
        it += 1;
    }
    (it, xu, xv)
}

/// dissipation du frottement Φ_c = τ : D (W/m³) par cellule pour la vitesse w : 2μ_g (Dxx² + Dyy²) dans la cellule, plus la part des
/// nœuds voisins (μ_n γ², poids ½ sur une paroi) répartie au prorata de μ_g des cellules qui touchent le nœud
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn friction_dissipation(
    nx: usize, ny: usize, dx: f64, mg: &[f64], kinds: &[NodeKind], cells: &[Vec<usize>], walls: &NodeWalls, wu: &[f64], wv: &[f64],
) -> Vec<f64> {
    let ui = |i: usize, j: usize| wu[j * (nx + 1) + i];
    let vi = |i: usize, j: usize| wv[j * nx + i];
    let mut phi = vec![0.0; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let c = j * nx + i;
            if mg[c] > 0.0 {
                let (dxx, dyy) = ((ui(i + 1, j) - ui(i, j)) / dx, (vi(i, j + 1) - vi(i, j)) / dx);
                phi[c] += 2.0 * mg[c] * (dxx * dxx + dyy * dyy);
            }
        }
    }
    let zero = vec![0.0; mg.len()];
    let (mgn, _) = node_mu(kinds, cells, walls, mg, &zero, &vec![0.0; kinds.len()]);
    for j in 0..=ny {
        for i in 0..=nx {
            let q = j * (nx + 1) + i;
            if mgn[q] <= 0.0 {
                continue;
            }
            // (contre une paroi mobile : le glissement par rapport à elle)
            let t = node_txy(kinds[q], mgn[q], 0.0, walls.vel[q].unwrap_or(0.0), None, wu, wv, nx, i, j, dx);
            // γ = τxy / μ ; énergie du nœud μ γ² (poids ½ sur une paroi)
            let gam = t / mgn[q];
            let wgt = if kinds[q] == NodeKind::Interior { 1.0 } else { 0.5 };
            let e = wgt * mgn[q] * gam * gam;
            let s: f64 = cells[q].iter().map(|&c| mg[c]).sum();
            if s > 0.0 {
                for &c in &cells[q] {
                    phi[c] += e * mg[c] / s;
                }
            }
        }
    }
    phi
}

/// dissipation de la part IMPLICITE de la viscosité des fluides, Φ_c = τ : D (W/m³) par cellule pour la vitesse résolue w (AUDIT.md
/// D4) : 2μ_i (Dxx² + Dyy²) − ⅔ μ_i (Dxx + Dyy)² dans la cellule (≥ 0 : matrice constitutive définie positive), plus la part des
/// nœuds voisins μ_n γ² — aux nœuds intérieurs (μ_n = `implicit_node_mu`) au prorata de 1/μ des mailles (couches en série, comme
/// `add_forces`), contre une paroi (aire ½) et aux coins saillants à parts égales entre les mailles fluides
#[allow(clippy::too_many_arguments)]
fn fluid_dissipation(
    nx: usize, ny: usize, dx: f64, mi: &[f64], mi_node: &[f64], mu_cell: &[f64], kinds: &[NodeKind], cells: &[Vec<usize>], walls: &NodeWalls,
    wu: &[f64], wv: &[f64],
) -> Vec<f64> {
    let ui = |i: usize, j: usize| wu[j * (nx + 1) + i];
    let vi = |i: usize, j: usize| wv[j * nx + i];
    let mut phi = vec![0.0; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let c = j * nx + i;
            if mi[c] > 0.0 {
                let (ex, ey) = ((ui(i + 1, j) - ui(i, j)) / dx, (vi(i, j + 1) - vi(i, j)) / dx);
                phi[c] += 2.0 * mi[c] * (ex * ex + ey * ey) - 2.0 / 3.0 * mi[c] * (ex + ey) * (ex + ey);
            }
        }
    }
    let zero = vec![0.0; mi.len()];
    let (_, min) = node_mu(kinds, cells, walls, &zero, mi, mi_node);
    for j in 0..=ny {
        for i in 0..=nx {
            let q = j * (nx + 1) + i;
            if !(min[q] > 0.0) || cells[q].is_empty() {
                continue;
            }
            let t = node_txy(kinds[q], 0.0, min[q], walls.vel[q].unwrap_or(0.0), walls.corner[q], wu, wv, nx, i, j, dx);
            let gam = t / min[q];
            match kinds[q] {
                // bord ouvert : traction de la frontière, pas une dissipation du domaine
                NodeKind::OpenX | NodeKind::OpenY => {}
                NodeKind::Interior => {
                    let inv: f64 = cells[q].iter().map(|&c| 1.0 / mu_cell[c].max(1e-300)).sum();
                    for &c in &cells[q] {
                        phi[c] += min[q] * gam * gam / (mu_cell[c].max(1e-300) * inv);
                    }
                }
                k => {
                    let area = if k == NodeKind::None { 1.0 } else { 0.5 };
                    let e = area * min[q] * gam * gam / cells[q].len() as f64;
                    for &c in &cells[q] {
                        phi[c] += e;
                    }
                }
            }
        }
    }
    phi
}

#[cfg(test)]
pub(crate) mod tests {
    use super::super::phases::{Phase, Registry};
    use super::*;

    /// colonne de sable sec tassé (α = α_max) de largeur w et de hauteur h au milieu d'une boîte d'air ; φ = angle de frottement
    pub(crate) fn sand_column(nx: usize, ny: usize, dx: f64, w: f64, h: f64, phi: f64) -> MultiphaseSim {
        let mut r = Registry::new();
        let air = r.add_phase(Phase::air());
        let mut sand = Phase::sand();
        sand.friction_angle = phi;
        let amax = sand.alpha_max;
        let sable = r.add_phase(sand);
        let mut s = MultiphaseSim::new(nx, ny, dx, r, air);
        s.surface_tension = false;
        let lx = nx as f64 * dx;
        s.paint_mixture(move |x, y| {
            let mut m = vec![0.0; 2];
            if (x - 0.5 * lx).abs() < 0.5 * w && y < h {
                m[sable] = amax;
                m[air] = 1.0 - amax;
            } else {
                m[air] = 1.0;
            }
            Some(m)
        });
        s.finalize_init(|_, _| 293.15);
        s
    }

    /// hauteur de sable tassé de chaque colonne (Σ α_s / α_max · dx)
    pub(crate) fn pile_heights(s: &MultiphaseSim) -> Vec<f64> {
        let k = s.reg.phases.iter().position(|p| p.is_granular()).unwrap();
        let amax = s.reg.phases[k].alpha_max;
        (0..s.nx).map(|i| (0..s.ny).map(|j| s.alpha[k][s.idx(i, j)]).sum::<f64>() / amax * s.dx).collect()
    }

    /// pente moyenne (degrés) des flancs du tas : régression de h(x) là où 15 % < h/h_max < 85 %
    pub(crate) fn flank_angle(s: &MultiphaseSim) -> f64 {
        let h = pile_heights(s);
        let hm = h.iter().fold(0.0f64, |a, &b| a.max(b));
        let mut sl = vec![];
        for i in 1..h.len() - 1 {
            if h[i] > 0.15 * hm && h[i] < 0.85 * hm {
                sl.push(((h[i + 1] - h[i - 1]) / (2.0 * s.dx)).abs());
            }
        }
        if sl.is_empty() {
            return 90.0;
        }
        (sl.iter().sum::<f64>() / sl.len() as f64).atan().to_degrees()
    }

    /// tas triangulaire de sable sec tassé (hauteur h, pente θ en degrés) au milieu d'une boîte d'air
    fn sand_pile(nx: usize, ny: usize, dx: f64, h: f64, theta: f64, phi: f64) -> MultiphaseSim {
        let mut r = Registry::new();
        let air = r.add_phase(Phase::air());
        let mut sand = Phase::sand();
        sand.friction_angle = phi;
        let amax = sand.alpha_max;
        let sable = r.add_phase(sand);
        let mut s = MultiphaseSim::new(nx, ny, dx, r, air);
        s.surface_tension = false;
        let lx = nx as f64 * dx;
        let t = theta.to_radians().tan();
        s.paint_mixture(move |x, y| {
            let mut m = vec![0.0; 2];
            if y < h - (x - 0.5 * lx).abs() * t {
                m[sable] = amax;
                m[air] = 1.0 - amax;
            } else {
                m[air] = 1.0;
            }
            Some(m)
        });
        s.finalize_init(|_, _| 293.15);
        s
    }

    #[test]
    fn a_pile_below_the_angle_of_repose_stands_and_a_steeper_one_slumps() {
        // tas de 6 cm, φ = 32° : à 20° il tient (hauteurs inchangées à une maille près, |u| < 1e-4 m/s) ; à 50° il s'effondre en
        // avalanche : 30° en 0.35 s, puis immobile
        let run = |theta: f64, t_end: f64| {
            let mut s = sand_pile(80, 24, 0.005, 0.06, theta, 32.0);
            let h0 = pile_heights(&s);
            let a0 = flank_angle(&s);
            while s.time < t_end && !s.diverged {
                s.step();
            }
            assert!(!s.diverged && s.state_is_sane());
            let h1 = pile_heights(&s);
            let dh = h0.iter().zip(&h1).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
            let a1 = flank_angle(&s);
            let k = 1;
            let um = (0..s.nx * s.ny).filter(|&c| s.alpha[k][c] > 0.3).map(|c| {
                let (i, j) = (c % s.nx, c / s.nx);
                (0.5 * (s.u[s.uidx(i, j)] + s.u[s.uidx(i + 1, j)])).hypot(0.5 * (s.v[s.vidx(i, j)] + s.v[s.vidx(i, j + 1)]))
            }).fold(0.0f64, f64::max);
            {
                // répartition des vitesses dans le sable : où est le maximum, médiane
                let mut v: Vec<(f64, usize)> = (0..s.nx * s.ny).filter(|&c| s.alpha[k][c] > 0.3).map(|c| {
                    let (i, j) = (c % s.nx, c / s.nx);
                    ((0.5 * (s.u[s.uidx(i, j)] + s.u[s.uidx(i + 1, j)])).hypot(0.5 * (s.v[s.vidx(i, j)] + s.v[s.vidx(i, j + 1)])), c)
                }).collect();
                v.sort_by(|a, b| a.0.total_cmp(&b.0));
                let (mx, c) = v[v.len() - 1];
                let up = c + s.nx < s.nx * s.ny && s.alpha[k][c + s.nx] > 0.3;
                eprintln!("   |u| médiane {:.2e}, 90 % {:.2e}, max {mx:.2e} en ({}, {}) α {:.2} (cellule de sable au-dessus : {up})", v[v.len() / 2].0, v[v.len() * 9 / 10].0, c % s.nx, c / s.nx, s.alpha[k][c]);
            }
            // sable de 0.3 mm dans l'air : lit perméable, ses cellules tassées sont à deux pressions (pression de contact résolue)
            let packed: Vec<usize> = (0..s.nx * s.ny).filter(|&c| s.alpha[k][c] > 0.55).collect();
            let two_p = packed.iter().filter(|&&c| s.skel[c]).count() as f64 / packed.len().max(1) as f64;
            eprintln!("θ = {theta}° : angle {a0:.1}° → {a1:.1}°, écart de hauteur max {:.2} mm, |u| max dans le sable {um:.2e} m/s, cellules tassées à deux pressions {:.0} %",
                dh * 1e3, 100.0 * two_p);
            assert!(two_p > 0.9, "tas étanche : {two_p}");
            (a1, dh, um)
        };
        let (_, dh, um) = run(20.0, 1.0);
        assert!(dh < 0.005 && um < 1e-3, "le tas à 20° doit tenir : Δh {dh}, |u| {um}");
        let (a, _, _) = run(50.0, 1.0);
        assert!(a > 26.0 && a < 33.0, "le tas à 50° doit s'affaisser vers φ = 32° : {a}°");
    }

    /// énergie potentielle Σ m g·(hauteur) (J par m de profondeur)
    fn potential_energy(s: &MultiphaseSim) -> f64 {
        let g = (s.gravity[0].powi(2) + s.gravity[1].powi(2)).sqrt();
        (0..s.nx * s.ny).map(|c| (0..s.reg.phases.len()).map(|k| s.mass[k][c]).sum::<f64>() * g * s.center(c % s.nx, c / s.nx).1).sum::<f64>() * s.dx * s.dx
    }

    /// étagère d'acier (12 cm, x ∈ [0.09, 0.21], dessus à y = 0.065) au milieu d'une boîte d'air, colonne de sable de 4 × 6 cm posée dessus
    pub(crate) fn sand_on_shelf() -> MultiphaseSim {
        use super::super::phases::Solid;
        let mut r = Registry::new();
        let air = r.add_phase(Phase::air());
        let sand = Phase::sand();
        let amax = sand.alpha_max;
        let sable = r.add_phase(sand);
        let acier = r.add_solid(Solid::steel());
        let mut s = MultiphaseSim::new(60, 40, 0.005, r, air);
        s.surface_tension = false;
        let (x0, x1, y0, y1) = (0.09, 0.21, 0.05, 0.065);
        s.paint_solid(move |x, y| if x > x0 && x < x1 && y > y0 && y < y1 { Some(acier) } else { None });
        s.paint_mixture(move |x, y| {
            let mut m = vec![0.0; 2];
            if (x - 0.15).abs() < 0.02 && y > y1 && y < y1 + 0.06 {
                m[sable] = amax;
                m[air] = 1.0 - amax;
            } else {
                m[air] = 1.0;
            }
            Some(m)
        });
        s.finalize_init(|_, _| 293.15);
        s
    }

    /// part du sable posée sur l'étagère de `sand_on_shelf`
    pub(crate) fn sand_on_shelf_fraction(s: &MultiphaseSim) -> f64 {
        let sable = 1;
        let on: f64 = (0..s.nx * s.ny)
            .filter(|&c| {
                let (x, y) = s.center(c % s.nx, c / s.nx);
                x > 0.085 && x < 0.215 && y > 0.065
            })
            .map(|c| s.mass[sable][c])
            .sum::<f64>()
            * s.dx
            * s.dx;
        on / s.total_mass(sable)
    }

    #[test]
    fn sand_stays_on_a_solid_shelf_and_friction_heats_it() {
        // non-glissement contre le solide : le tas reste sur l'étagère ; l'énergie potentielle perdue devient de la chaleur (frottement)
        let mut s = sand_on_shelf();
        let (e_pot0, u0, k0) = (potential_energy(&s), s.total_internal_energy(), s.kinetic_energy());
        while s.time < 1.5 && !s.diverged {
            s.step();
        }
        assert!(!s.diverged && s.state_is_sane());
        let on_shelf = sand_on_shelf_fraction(&s);
        let lost = e_pot0 - potential_energy(&s) - (s.kinetic_energy() - k0);
        let heat = s.friction_heat;
        eprintln!("sable resté sur l'étagère : {:.1} % ; énergie mécanique perdue {lost:.3e} J/m, chaleur de frottement {heat:.3e} J/m ({:.0} %) ; ΔU {:.3e}",
            100.0 * on_shelf, 100.0 * heat / lost, s.total_internal_energy() - u0);
        assert!(on_shelf > 0.85, "le sable a glissé de l'étagère : {on_shelf}");
        assert!(lost > 0.0 && heat > 0.3 * lost && heat < 1.2 * lost, "chaleur de frottement {heat} pour {lost} perdus");
    }

    /// tourbillon de Taylor–Green (glissement libre, 10 cm, 1 cm/s) dans un fluide de μ = 2 Pa·s (ν = 2e-3 m²/s), sans gravité
    pub(crate) fn viscous_vortex(implicit: bool) -> MultiphaseSim {
        {
            let mut r = Registry::new();
            let mut miel = Phase::water();
            miel.mu_ref = 2.0;
            miel.mu_law = crate::simulation::materials::PropertyLaw::Constant;
            let k = r.add_phase(miel);
            let mut s = MultiphaseSim::new(48, 48, 0.1 / 48.0, r, k);
            s.gravity = [0.0, 0.0];
            s.surface_tension = false;
            s.implicit_viscosity = implicit;
            s.paint_phase(move |_, _| Some(k));
            s.finalize_init(|_, _| 293.15);
            let (nx, ny, l) = (s.nx, s.ny, 0.1);
            let pi = std::f64::consts::PI;
            for j in 0..ny {
                for i in 0..=nx {
                    let (x, y) = (i as f64 * s.dx, (j as f64 + 0.5) * s.dx);
                    let q = s.uidx(i, j);
                    s.u[q] = 0.01 * (pi * x / l).sin() * (pi * y / l).cos();
                }
            }
            for j in 0..=ny {
                for i in 0..nx {
                    let (x, y) = ((i as f64 + 0.5) * s.dx, j as f64 * s.dx);
                    let q = s.vidx(i, j);
                    s.v[q] = -0.01 * (pi * x / l).cos() * (pi * y / l).sin();
                }
            }
            s.dt_max = 1e-3;
            s
        }
    }

    /// Canal fermé de 5 cm × 1 cm (50 × 10 mailles) d'un gaz très visqueux (μ = 0.02 Pa·s, ν ≈ 0.017 m²/s) au repos, sans pesanteur ;
    /// fond adhérent, couvercle qui glisse à 5 cm/s. Pas de 1 ms : 80 fois la borne explicite.
    pub(crate) fn sliding_lid_channel(implicit: bool) -> MultiphaseSim {
        let mut r = Registry::new();
        let mut gas = Phase::air();
        gas.mu_ref = 0.02;
        gas.mu_law = crate::simulation::materials::PropertyLaw::Constant;
        let k = r.add_phase(gas);
        let mut s = MultiphaseSim::new(50, 10, 1e-3, r, k);
        s.gravity = [0.0, 0.0];
        s.surface_tension = false;
        s.implicit_viscosity = implicit;
        s.paint_phase(move |_, _| Some(k));
        s.finalize_init(|_, _| 293.15);
        s.no_slip[2] = Some(0.0);
        s.no_slip[3] = Some(0.05);
        s.dt_max = 1e-3;
        s
    }

    /// plus grand écart, rapporté à la vitesse U du couvercle, entre la colonne de faces du milieu d'un canal fermé et son profil exact
    /// U (3η² − 2η)
    pub(crate) fn lid_profile_error(s: &MultiphaseSim, u_lid: f64) -> f64 {
        let i = s.nx / 2;
        (0..s.ny)
            .map(|j| {
                let eta = (j as f64 + 0.5) / s.ny as f64;
                (s.u[s.uidx(i, j)] - u_lid * (3.0 * eta * eta - 2.0 * eta)).abs() / u_lid
            })
            .fold(0.0, f64::max)
    }

    /// Canal fermé de 80 × 8 mailles (1 mm), sans gravité ni tension de surface : eau de viscosité μ₁ sur les 4 rangées du bas, huile de
    /// viscosité 10 μ₁ au-dessus (μ constants). Les parois du bas et du haut glissent à U_b et U_t = U_b + 5 cm/s, choisies pour que le
    /// profil de Couette à deux couches ait un débit nul : le canal fermé n'a alors pas de gradient de pression en son milieu, la
    /// contrainte y est uniforme et le profil exact linéaire par morceaux (`two_layer_profile_error`). Loin des bouts seulement : chaque
    /// couche y a un débit non nul (l'eau part à gauche, l'huile à droite), que les bouts fermés renvoient en inclinant l'interface
    /// depuis les bords (± 0.3 maille aux bouts en 30 ms) ; d'où la longueur du canal
    pub(crate) fn two_layer_channel(implicit: bool, mu1: f64) -> MultiphaseSim {
        let mut r = Registry::new();
        let mut eau = Phase::water();
        eau.mu_ref = mu1;
        eau.mu_law = crate::simulation::materials::PropertyLaw::Constant;
        let mut huile = Phase::oil();
        huile.mu_ref = 10.0 * mu1;
        huile.mu_law = crate::simulation::materials::PropertyLaw::Constant;
        let e = r.add_phase(eau);
        let h = r.add_phase(huile);
        let mut s = MultiphaseSim::new(80, 8, 1e-3, r, h);
        s.gravity = [0.0, 0.0];
        s.surface_tension = false;
        s.implicit_viscosity = implicit;
        s.paint_phase(move |_, y| Some(if y < 4e-3 { e } else { h }));
        s.finalize_init(|_, _| 293.15);
        let (ub, ut, _) = two_layer_couette(mu1);
        s.no_slip[2] = Some(ub);
        s.no_slip[3] = Some(ut);
        s.dt_max = 1e-3;
        s
    }

    /// (U_b, U_t, profil exact) du canal à deux couches : τ = ΔU / (a/μ₁ + (H − a)/μ₂), U_b tel que ∫u dy = 0
    fn two_layer_couette(mu1: f64) -> (f64, f64, impl Fn(f64) -> f64) {
        let (a, hh, du, mu2) = (4e-3, 8e-3, 0.05, 10.0 * mu1);
        let tau = du / (a / mu1 + (hh - a) / mu2);
        let ub = -tau * (a * a / (2.0 * mu1) + (hh - a) * a / mu1 + (hh - a).powi(2) / (2.0 * mu2)) / hh;
        (ub, ub + du, move |y: f64| if y < a { ub + tau * y / mu1 } else { ub + tau * (a / mu1 + (y - a) / mu2) })
    }

    /// chaleur reçue (J par m de profondeur) par les mailles (i0..i1, j0..j1) : énergie interne moins celle de leurs masses à 293.15 K
    /// (insensible au transport de masse entre les rangées)
    pub(crate) fn layer_heat(s: &MultiphaseSim, i0: usize, i1: usize, j0: usize, j1: usize) -> f64 {
        let mut e = 0.0;
        for j in j0..j1 {
            for i in i0..i1 {
                let c = s.idx(i, j);
                e += (0..s.groups.len()).map(|g| s.eg[g][c]).sum::<f64>();
                e -= (0..s.reg.phases.len()).map(|k| s.mass[k][c] * s.reg.phases[k].e_int(293.15)).sum::<f64>();
            }
        }
        e * s.dx * s.dx
    }

    /// puissance des parois du bas et du haut du canal (W par m de profondeur) : Σ dx (τ_t U_t − τ_b U_b), τ = 2 μ̄ (u − U)/dx la
    /// contrainte de paroi (μ̄ moyenne des deux mailles du nœud). En régime établi, elle est toute dissipée
    pub(crate) fn wall_power(s: &MultiphaseSim) -> f64 {
        let (ub, ut) = (s.no_slip[2].unwrap(), s.no_slip[3].unwrap());
        let (nx, ny, dx) = (s.nx, s.ny, s.dx);
        let mut p = 0.0;
        for i in 1..nx {
            let mb = 0.5 * (s.mu_cell[s.idx(i - 1, 0)] + s.mu_cell[s.idx(i, 0)]);
            let mt = 0.5 * (s.mu_cell[s.idx(i - 1, ny - 1)] + s.mu_cell[s.idx(i, ny - 1)]);
            let tb = 2.0 * mb * (s.u[s.uidx(i, 0)] - ub) / dx;
            let tt = 2.0 * mt * (ut - s.u[s.uidx(i, ny - 1)]) / dx;
            p += dx * (tt * ut - tb * ub);
        }
        p
    }

    #[test]
    fn two_sheared_layers_are_heated_by_their_viscous_dissipation() {
        // AUDIT.md D4 : canal fermé à deux couches établi (eau μ1 en bas, huile 10 μ1 en haut, 4 mm chacune). Au milieu (mailles 20 à
        // 60, Couette pur), la chaleur visqueuse par seconde est τ ΔU · 40 dx, dont 10/11 dans l'eau (τ²/μ par unité de volume,
        // couches de même épaisseur) ; elle se retrouve dans l'énergie interne. Dans tout le canal, elle égale la puissance des parois
        // (bouts compris, où l'écoulement tourne) quand dt est petit : à dt = 1 ms (μ1 = 20 Pa·s, ν dt/dx² = 20 dans l'eau), le
        // découpage viscosité implicite / projection en perd 13 % près des bouts (0.869 ; 0.980 à 0.3 ms, 0.9995 à 0.1 ms ; AUDIT.md
        // D4). Viscosité implicite (μ1 = 20 Pa·s) et entièrement explicite (μ1 = 0.5 Pa·s)
        for (implicit, mu1, dt_max, t0, global) in [(true, 20.0, 1e-3, 0.03, false), (true, 20.0, 1e-4, 0.03, true), (false, 0.5, 1e-3, 0.04, true)] {
            let mut s = two_layer_channel(implicit, mu1);
            s.dt_max = dt_max;
            // la chaleur visqueuse seule : celle de l'énergie cinétique du schéma (mp_kinetic.rs, 1.2e-4 de plus ici) a ses essais
            s.kinetic_heat = false;
            s.run(t0);
            let (nx, ny) = (s.nx, s.ny);
            let (q0, t_start, h0) = (s.viscous_heat, s.time, layer_heat(&s, 0, nx, 0, ny));
            let (w0, o0) = (layer_heat(&s, 20, 60, 0, 4), layer_heat(&s, 20, 60, 4, 8));
            let p0 = wall_power(&s);
            s.run(t0 + 0.01);
            let span = s.time - t_start;
            let q = s.viscous_heat - q0;
            let pw = 0.5 * (p0 + wall_power(&s));
            let (a, hh, du) = (4e-3, 8e-3, 0.05);
            let tau = du / (a / mu1 + (hh - a) / (10.0 * mu1));
            let mid = tau * du * 40.0 * s.dx;
            let h = layer_heat(&s, 0, nx, 0, ny) - h0;
            let (dw, dh) = (layer_heat(&s, 20, 60, 0, 4) - w0, layer_heat(&s, 20, 60, 4, 8) - o0);
            let (rm, rg) = ((dw + dh) / span / mid, q / span / pw);
            eprintln!(
                "dissipation (implicite {implicit}, dt ≤ {dt_max:.0e}) : milieu {rm:.5} × τ ΔU 40 dx, part de l'eau {:.4} ; canal {rg:.4} × puissance des parois ; énergie interne {:.6} × chaleur",
                dw / (dw + dh), h / q
            );
            assert!((rm - 1.0).abs() < 1e-3, "chaleur du milieu {rm} × τ ΔU 40 dx");
            assert!((dw / (dw + dh) - 10.0 / 11.0).abs() < 5e-3, "part de l'eau {}", dw / (dw + dh));
            assert!((h / q - 1.0).abs() < 1e-4, "énergie interne {h} J/m pour une chaleur de {q}");
            if global {
                assert!((rg - 1.0).abs() < 2e-3, "chaleur {rg} × puissance des parois");
            }
        }
    }

    /// plus grand écart, rapporté à ΔU = U_t − U_b, entre la colonne de faces du milieu du canal à deux couches et son profil exact
    pub(crate) fn two_layer_profile_error(s: &MultiphaseSim, mu1: f64) -> f64 {
        let (_, _, exact) = two_layer_couette(mu1);
        let i = s.nx / 2;
        (0..s.ny).map(|j| (s.u[s.uidx(i, j)] - exact((j as f64 + 0.5) * s.dx)).abs() / 0.05).fold(0.0, f64::max)
    }

    /// Couette entre deux bouts OUVERTS à la même pression : liquide de viscosité μ constante, 40 × 8 mailles de 1 mm, sans gravité,
    /// parois adhérentes en bas (immobile) et en haut (5 cm/s) ; `vertical` : 8 × 40 mailles ouvertes en bas et en haut, parois à
    /// gauche (immobile) et à droite (montant à 5 cm/s). Départ au profil exact U η, η la distance à la paroi immobile rapportée à
    /// la largeur : il ne doit pas bouger, sauf près de l'entrée, où le liquide vient d'un réservoir au repos (dépression de
    /// Bernoulli ½ ρ U², 1.25 Pa)
    pub(crate) fn open_couette(implicit: bool, mu: f64, vertical: bool) -> MultiphaseSim {
        let mut r = Registry::new();
        let mut eau = Phase::water();
        eau.mu_ref = mu;
        eau.mu_law = crate::simulation::materials::PropertyLaw::Constant;
        let e = r.add_phase(eau);
        let (nx, ny) = if vertical { (8, 40) } else { (40, 8) };
        let mut s = MultiphaseSim::new(nx, ny, 1e-3, r, e);
        s.gravity = [0.0, 0.0];
        s.surface_tension = false;
        s.implicit_viscosity = implicit;
        let o = Bc::Open { p: 101325.0 };
        s.bc = if vertical { [Bc::Wall, Bc::Wall, o, o] } else { [o, o, Bc::Wall, Bc::Wall] };
        s.paint_phase(move |_, _| Some(e));
        s.finalize_init(|_, _| 293.15);
        let (a, b) = if vertical { (0, 1) } else { (2, 3) };
        s.no_slip[a] = Some(0.0);
        s.no_slip[b] = Some(0.05);
        for j in 0..=ny {
            for i in 0..=nx {
                if vertical && i < nx {
                    s.v[j * nx + i] = 0.05 * (i as f64 + 0.5) / nx as f64;
                }
                if !vertical && j < ny {
                    s.u[j * (nx + 1) + i] = 0.05 * (j as f64 + 0.5) / ny as f64;
                }
            }
        }
        s.dt_max = 1e-3;
        s
    }

    /// Couette à bouts ouverts (`open_couette`) : (écart max de la vitesse tangentielle au profil exact sur les deux dernières rangées
    /// de faces côté sortie, sur celle du milieu, plus grande vitesse normale à l'écoulement sur la moitié aval), rapportés à U
    pub(crate) fn open_couette_errors(s: &MultiphaseSim, vertical: bool) -> (f64, f64, f64) {
        let (nx, ny) = (s.nx, s.ny);
        let u_t = |k: usize, l: usize| if vertical { s.v[k * nx + l] } else { s.u[l * (nx + 1) + k] };
        let (len, wid) = if vertical { (ny, nx) } else { (nx, ny) };
        let row = |k: usize| (0..wid).map(|l| (u_t(k, l) - 0.05 * (l as f64 + 0.5) / wid as f64).abs() / 0.05).fold(0.0f64, f64::max);
        let end = row(len).max(row(len - 1));
        let mid = row(len / 2);
        let mut normal: f64 = 0.0;
        for k in len / 2..len {
            for l in 1..wid {
                let w = if vertical { s.u[k * (nx + 1) + l] } else { s.v[l * nx + k] };
                normal = normal.max(w.abs() / 0.05);
            }
        }
        (end, mid, normal)
    }

    #[test]
    fn a_couette_flow_leaves_through_an_open_end_without_spurious_shear() {
        // Nœuds d'un bord ouvert : cisaillement de l'écoulement lui-même, ∂u_t/∂n = 0 (composante tangentielle de la condition
        // « do-nothing ») : τxy = μ ∂u_n/∂t, soit μ ∂u/∂y le long d'un bord droit. Une traction nulle (avant) poussait la dernière
        // rangée de faces de −τ/dx : 15 % de U d'écart au bout, 16 % de U de vitesse normale (μ = 20 Pa·s comme 0.5 Pa·s).
        // Côté sortie, l'écart retombe à celui du milieu, qui ne vient que de l'entrée (liquide pris au repos). Viscosité explicite
        // (μ = 0.5 Pa·s) et implicite à grands pas (20 Pa·s : partage au nœud), bords gauche et droit puis bas et haut
        for vertical in [false, true] {
            for (implicit, mu, t) in [(false, 0.5, 0.04), (true, 20.0, 0.03)] {
                let mut s = open_couette(implicit, mu, vertical);
                while s.time < t && !s.diverged {
                    s.step();
                }
                assert!(!s.diverged);
                let (end, mid, normal) = open_couette_errors(&s, vertical);
                eprintln!("Couette ouvert (vertical {vertical}, μ {mu}, implicite {implicit}) : écart à la sortie {end:.2e} U, au milieu {mid:.2e} U, vitesse normale aval {normal:.2e} U, {} pas",
                    s.step_count);
                assert!(end < 1.5 * mid + 1e-4 && normal < 1e-3, "sortie {end} U (milieu {mid} U), vitesse normale {normal} U");
            }
        }
    }

    /// Le même canal (gaz très visqueux, pas de 1 ms) entre deux rangées de mailles solides à surface adhérente — en bas immobile, en
    /// haut qui glisse à 5 cm/s (tapis) — au lieu des parois du domaine : 50 × 12 mailles, le fluide sur les rangées 1 à 10.
    pub(crate) fn sliding_belt_channel(implicit: bool) -> MultiphaseSim {
        let mut r = Registry::new();
        let mut gas = Phase::air();
        gas.mu_ref = 0.02;
        gas.mu_law = crate::simulation::materials::PropertyLaw::Constant;
        let k = r.add_phase(gas);
        let acier = r.add_solid(super::super::phases::Solid::steel());
        let mut s = MultiphaseSim::new(50, 12, 1e-3, r, k);
        s.gravity = [0.0, 0.0];
        s.surface_tension = false;
        s.implicit_viscosity = implicit;
        s.paint_phase(move |_, _| Some(k));
        s.paint_solid(move |_, y| if y < 1e-3 || y > 0.011 { Some(acier) } else { None });
        s.finalize_init(|_, _| 293.15);
        for i in 0..50 {
            let (a, b) = (s.idx(i, 0), s.idx(i, 11));
            s.solid_surface[a] = Some([0.0, 0.0]);
            s.solid_surface[b] = Some([0.05, 0.0]);
        }
        s.dt_max = 1e-3;
        s
    }

    /// plus grand écart, rapporté à la vitesse U du tapis, entre la colonne de faces du milieu (rangées 1 à 10) du canal de
    /// `sliding_belt_channel` et son profil exact U (3η² − 2η)
    pub(crate) fn belt_profile_error(s: &MultiphaseSim, u_belt: f64) -> f64 {
        let i = s.nx / 2;
        (1..=10)
            .map(|j| {
                let eta = (j as f64 - 0.5) / 10.0;
                (s.u[s.uidx(i, j)] - u_belt * (3.0 * eta * eta - 2.0 * eta)).abs() / u_belt
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn a_sliding_solid_belt_drags_a_very_viscous_fluid_with_large_time_steps() {
        // surfaces des solides en viscosité implicite (vitesse du tapis au second membre, comme une paroi du domaine) : profil exact
        // à 1 % près en 30 pas de 1 ms ; de même en viscosité explicite, à petits pas
        let run = |mut s: MultiphaseSim| {
            while s.time < 0.03 && !s.diverged {
                s.step();
            }
            assert!(!s.diverged);
            (belt_profile_error(&s, 0.05), s.step_count)
        };
        let (ei, ni) = run(sliding_belt_channel(true));
        let (ee, ne) = run(sliding_belt_channel(false));
        eprintln!("tapis, implicite : écart {ei:.4} U en {ni} pas ; explicite : écart {ee:.4} U en {ne} pas");
        assert!(ei < 0.01 && ee < 0.01, "écart au profil exact : implicite {ei} U, explicite {ee} U");
        assert!(ni * 10 < ne, "{ni} pas contre {ne}");
    }

    #[test]
    fn a_moving_wall_drags_a_very_viscous_fluid_into_the_exact_profile_with_large_time_steps() {
        // la vitesse de la paroi n'entre qu'au second membre du gradient conjugué : profil U (3η² − 2η) à 1 % près en 30 pas de 1 ms
        // (5 H²/ν) ; en viscosité explicite, le même à petits pas
        let run = |mut s: MultiphaseSim| {
            while s.time < 0.03 && !s.diverged {
                s.step();
            }
            assert!(!s.diverged);
            (lid_profile_error(&s, 0.05), s.step_count)
        };
        let (ei, ni) = run(sliding_lid_channel(true));
        let (ee, ne) = run(sliding_lid_channel(false));
        eprintln!("implicite : écart {ei:.4} U en {ni} pas ; explicite : écart {ee:.4} U en {ne} pas");
        assert!(ei < 0.01 && ee < 0.01, "écart au profil exact : implicite {ei} U, explicite {ee} U");
        assert!(ni * 10 < ne, "la viscosité implicite doit permettre de plus grands pas : {ni} contre {ne}");
    }

    #[test]
    fn two_sheared_layers_take_the_exact_piecewise_linear_profile() {
        // Couette à deux couches (eau, huile dix fois plus visqueuse) : la contrainte τ, uniforme, traverse l'interface ; le nœud qui
        // la porte a deux mailles de chaque fluide, en série. La moyenne harmonique 2/(1/μ₁ + 1/μ₂) rend le profil discret exact (règle
        // du point milieu, exacte pour un profil linéaire dont le coude tombe sur une face) : écart de 4e-5 ΔU au milieu du canal, reste
        // des bouts fermés (`two_layer_channel`). L'arithmétique (avant AUDIT.md B3) donnait au nœud 5.5 μ₁ au lieu de 1.8 μ₁. Viscosité
        // implicite à grands pas (μ₁ = 20 Pa·s : partage au nœud, `implicit_node_mu`) et explicite à petits pas (μ₁ = 0.5 Pa·s)
        let run = |mut s: MultiphaseSim, mu1: f64, t: f64| {
            while s.time < t && !s.diverged {
                s.step();
            }
            assert!(!s.diverged);
            (two_layer_profile_error(&s, mu1), s.step_count)
        };
        let (ei, ni) = run(two_layer_channel(true, 20.0), 20.0, 0.03);
        let (ee, ne) = run(two_layer_channel(false, 0.5), 0.5, 0.04);
        eprintln!("deux couches, implicite : écart {ei:.2e} ΔU en {ni} pas ; explicite : écart {ee:.2e} ΔU en {ne} pas");
        assert!(ei < 2e-4 && ee < 2e-4, "écart au profil exact : implicite {ei} ΔU, explicite {ee} ΔU");
    }

    #[test]
    fn the_viscous_normal_stresses_are_deviatoric() {
        // mode u = U sin(kx), v = 0 d'un liquide uniforme entre deux parois : ∇·u ≠ 0, τxx = 2μ ∂u/∂x − ⅔ μ ∇·u = (4/3) μ ∂u/∂x
        // (tenseur de Stokes, AUDIT.md B3). Le mode est propre de la différence seconde : la force vaut (4/3) μ λ u, λ = −(4/dx²)
        // sin²(k dx/2), en viscosité explicite (`add_forces`) comme implicite (`apply_implicit_viscosity`, un pas d'Euler implicite :
        // u / (1 − (4/3) ν_i λ dt)) ; sans le terme de dilatation, 2 μ λ u
        let mk = |mu: f64, implicit: bool| {
            let mut r = Registry::new();
            let mut eau = Phase::water();
            eau.mu_ref = mu;
            eau.mu_law = crate::simulation::materials::PropertyLaw::Constant;
            let k = r.add_phase(eau);
            let mut s = MultiphaseSim::new(32, 4, 1e-3, r, k);
            s.gravity = [0.0, 0.0];
            s.surface_tension = false;
            s.implicit_viscosity = implicit;
            s.paint_phase(move |_, _| Some(k));
            s.finalize_init(|_, _| 293.15);
            let kx = 2.0 * std::f64::consts::PI / (32.0 * 1e-3);
            for j in 0..s.ny {
                for i in 0..=s.nx {
                    let f = s.uidx(i, j);
                    s.u[f] = 0.01 * (kx * i as f64 * s.dx).sin();
                }
            }
            (s, -4.0 / (1e-3f64 * 1e-3) * (0.5 * kx * 1e-3).sin().powi(2))
        };
        // explicite : (u* − u) / dt = (4/3) μ λ u / ρ_f
        let (s, lam) = mk(0.5, false);
        let dt = 1e-6;
        let (mut us, mut vs) = (s.u.clone(), s.v.clone());
        s.add_forces(dt, &mut us, &mut vs);
        let mut worst = 0.0f64;
        for j in 0..s.ny {
            for i in 1..s.nx {
                let f = s.uidx(i, j);
                if s.u[f].abs() > 1e-3 {
                    let ratio = (us[f] - s.u[f]) / dt * s.face_rho_x(i, j) / (0.5 * lam * s.u[f]);
                    worst = worst.max((ratio - 4.0 / 3.0).abs());
                }
            }
        }
        let dv = vs.iter().zip(&s.v).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        // implicite : u* / u = 1 / (1 − (4/3) μ_i λ dt / ρ_f)
        let (mut s, lam) = mk(50.0, true);
        let dt = 1e-3;
        let mi = s.implicit_fluid_mu(dt)[0];
        let (mut us, mut vs) = (s.u.clone(), s.v.clone());
        s.apply_implicit_viscosity(dt, &mut us, &mut vs, &mut Vec::new());
        let mut worst_i = 0.0f64;
        for j in 0..s.ny {
            for i in 1..s.nx {
                let f = s.uidx(i, j);
                if s.u[f].abs() > 1e-3 {
                    let expect = s.u[f] / (1.0 - 4.0 / 3.0 * mi * lam * dt / s.face_rho_x(i, j));
                    worst_i = worst_i.max((us[f] / expect - 1.0).abs());
                }
            }
        }
        eprintln!("contraintes normales : explicite, écart de μ_eff/μ à 4/3 {worst:.1e} ; implicite (μ_i {mi:.2} Pa·s), écart relatif {worst_i:.1e} ; |δv| {dv:.1e}");
        assert!(worst < 1e-9, "τxx explicite : écart {worst}");
        // (à la tolérance du gradient conjugué près : résidu relatif FRICTION_TOL)
        assert!(worst_i < 10.0 * FRICTION_TOL, "τxx implicite : écart {worst_i}");
        assert!(dv < 1e-15, "δv {dv}");
    }

    #[test]
    fn a_very_viscous_vortex_decays_at_the_viscous_rate_with_large_time_steps() {
        // énergie cinétique ∝ e^(−4νπ²t/L²) ; pas de temps 3× la borne explicite (viscosité implicite), écart à la loi < 5 % ; sans
        // viscosité implicite, le pas est borné
        let mk = viscous_vortex;
        let run = |mut s: MultiphaseSim| {
            let k0 = s.kinetic_energy();
            while s.time < 0.03 && !s.diverged {
                s.step();
            }
            assert!(!s.diverged);
            let nu = 2.0 / s.rho_mix[0];
            let expect = (-4.0 * nu * std::f64::consts::PI.powi(2) / 0.01 * s.time).exp();
            (s.kinetic_energy() / k0, expect, s.step_count)
        };
        let (ri, ei, ni) = run(mk(true));
        let (re, ee, ne) = run(mk(false));
        eprintln!("implicite : EC {ri:.4} (loi {ei:.4}) en {ni} pas ; explicite : EC {re:.4} (loi {ee:.4}) en {ne} pas");
        assert!((ri / ei - 1.0).abs() < 0.05, "décroissance implicite {ri} vs {ei}");
        assert!((re / ee - 1.0).abs() < 0.05, "décroissance explicite {re} vs {ee}");
        assert!(ni * 2 < ne, "la viscosité implicite doit permettre de plus grands pas : {ni} contre {ne}");
    }

    #[test]
    fn the_sand_column_scenario_forms_a_pile() {
        use super::super::mp_view::{build_scenario, MpScenario};
        let mut s = build_scenario(MpScenario::SandColumn, 40, 30, 0.01, 9.81);
        assert!(s.has_friction(), "le sable par défaut doit frotter");
        assert!(super::super::gpu_multiphase::gpu_unsupported_reason(&s).is_none());
        while s.time < 1.5 && !s.diverged {
            s.step();
        }
        assert!(!s.diverged && s.state_is_sane());
        let a = flank_angle(&s);
        eprintln!("scénario colonne de sable : flancs à {a:.1}° après {} pas", s.step_count);
        // colonne 6 fois plus haute que sa demi-largeur : dépôt de pente moyenne ~16° (Lube et al. 2005), sans frottement ~3°
        assert!(a > 10.0 && a < 40.0, "flancs à {a}°");
    }

    #[test]
    fn a_sand_column_collapses_into_a_pile_at_the_angle_of_repose() {
        // colonne de 4 cm × 8 cm de sable sec (φ = 32°) dans 30 × 15 cm d'air : avec frottement, un tas ; sans frottement, une nappe
        // presque plate. Chaque moitié s'effondre comme une colonne 2D de largeur L = 2 cm et de rapport a = H/L = 4 : expériences de
        // Lube et al. (2005), hauteur finale H_f = L a^0.4 (3.5 cm) et avancée ΔL = 1.9 L a^(2/3) (9.6 cm) — dépôt de pente moyenne
        // ~17°, bien moins raide que φ (l'élan de l'effondrement)
        let run = |phi: f64| {
            let mut s = sand_column(60, 30, 0.005, 0.04, 0.08, phi);
            let m0 = s.total_mass(1);
            while s.time < 1.5 && !s.diverged {
                s.step();
            }
            assert!(!s.diverged && s.state_is_sane());
            assert!((s.total_mass(1) / m0 - 1.0).abs() < 1e-9, "masse de sable");
            let h = pile_heights(&s);
            let hm = h.iter().fold(0.0f64, |a, &b| a.max(b));
            let spread = h.iter().filter(|&&x| x > 0.05 * hm).count() as f64 * s.dx;
            eprintln!("φ = {phi}° : angle des flancs {:.1}°, hauteur {:.3} m, étalement {:.3} m, {} pas, frottement {} it. (dernier pas)",
                flank_angle(&s), hm, spread, s.step_count, s.last_friction_iters);
            (flank_angle(&s), hm)
        };
        let (a0, h0) = run(0.0);
        let (a1, h1) = run(32.0);
        let hf = 0.02 * 4.0f64.powf(0.4);
        assert!(a0 < 10.0, "sans frottement le sable doit s'étaler : {a0}°");
        assert!(a1 > 14.0 && a1 < 30.0, "angle du tas {a1}° (φ = 32°, ~17° attendus)");
        assert!((h1 / hf - 1.0).abs() < 0.3, "hauteur du tas {h1} m (Lube : {hf} m)");
        assert!(h1 > 1.5 * h0, "le tas doit rester plus haut qu'une nappe : {h1} vs {h0}");
    }

}
