//! Advection : (1) masses partielles + énergie + fractions par balayages PLIC conservatifs (flux géométriques exacts),
//! (2) vitesse par semi-lagrangien MacCormack limité.

use super::mp_cells::offset_factor;
use super::multiphase::{clampf, Bc, MultiphaseSim};
use super::vof::Plic;

/// Interpolation bilinéaire d'un champ w×h aux indices (gx, gy) (bornés), renvoie (valeur, min, max) des 4 voisins.
fn bilerp(f: &[f64], w: usize, h: usize, gx: f64, gy: f64) -> (f64, f64, f64) {
    let gx = gx.clamp(0.0, (w - 1) as f64);
    let gy = gy.clamp(0.0, (h - 1) as f64);
    let (i0, j0) = ((gx.floor() as usize).min(w.saturating_sub(2)), (gy.floor() as usize).min(h.saturating_sub(2)));
    let (i1, j1) = ((i0 + 1).min(w - 1), (j0 + 1).min(h - 1));
    let (fx, fy) = (gx - i0 as f64, gy - j0 as f64);
    let (a, b, c, d) = (f[j0 * w + i0], f[j0 * w + i1], f[j1 * w + i0], f[j1 * w + i1]);
    let v = (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy;
    (v, a.min(b).min(c).min(d), a.max(b).max(c).max(d))
}

/// Interpolation bicubique de Catmull–Rom, BORNÉE par min/max des 4 voisins (ne crée aucun extremum : pas de création d'énergie).
fn bicubic_limited(f: &[f64], w: usize, h: usize, gx: f64, gy: f64) -> f64 {
    let (lin, lo, hi) = bilerp(f, w, h, gx, gy);
    let gx = gx.clamp(0.0, (w - 1) as f64);
    let gy = gy.clamp(0.0, (h - 1) as f64);
    let (i0, j0) = (gx.floor() as isize, gy.floor() as isize);
    let (fx, fy) = (gx - i0 as f64, gy - j0 as f64);
    let at = |i: isize, j: isize| f[(j.clamp(0, h as isize - 1) as usize) * w + i.clamp(0, w as isize - 1) as usize];
    let cr = |p0: f64, p1: f64, p2: f64, p3: f64, t: f64| {
        p1 + 0.5 * t * (p2 - p0 + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)))
    };
    let mut col = [0.0; 4];
    for (q, dj) in (-1isize..=2).enumerate() {
        col[q] = cr(at(i0 - 1, j0 + dj), at(i0, j0 + dj), at(i0 + 1, j0 + dj), at(i0 + 2, j0 + dj), fx);
    }
    let v = cr(col[0], col[1], col[2], col[3], fy);
    if v.is_finite() { clampf(v, lo, hi) } else { lin }
}

impl MultiphaseSim {
    fn sample_u(&self, u: &[f64], x: f64, y: f64) -> (f64, f64, f64) {
        bilerp(u, self.nx + 1, self.ny, x / self.dx, y / self.dx - 0.5)
    }
    fn sample_v(&self, v: &[f64], x: f64, y: f64) -> (f64, f64, f64) {
        bilerp(v, self.nx, self.ny + 1, x / self.dx - 0.5, y / self.dx)
    }
    fn vel_at(&self, u: &[f64], v: &[f64], x: f64, y: f64) -> (f64, f64) {
        (self.sample_u(u, x, y).0, self.sample_v(v, x, y).0)
    }
    /// Pied de la caractéristique (RK2) ; `s` = ±1 (arrière / avant)
    fn trace(&self, u: &[f64], v: &[f64], x: f64, y: f64, dt: f64, s: f64) -> (f64, f64) {
        let (a, b) = self.vel_at(u, v, x, y);
        let (xm, ym) = (x - 0.5 * s * dt * a, y - 0.5 * s * dt * b);
        let (a2, b2) = self.vel_at(u, v, xm, ym);
        (x - s * dt * a2, y - s * dt * b2)
    }

    /// Advection de la vitesse (MacCormack limité) avec le champ (u, v) lui-même. Renvoie les nouveaux champs.
    pub(crate) fn advect_velocity(&self, dt: f64) -> (Vec<f64>, Vec<f64>) {
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        let (u0, v0) = (&self.u, &self.v);
        let mut un = u0.clone();
        let mut vn = v0.clone();
        // composante u
        let mut ustar = u0.clone();
        for j in 0..ny {
            for i in 0..=nx {
                let (x, y) = (i as f64 * dx, (j as f64 + 0.5) * dx);
                let (xb, yb) = self.trace(u0, v0, x, y, dt, 1.0);
                ustar[j * (nx + 1) + i] = if self.maccormack { self.sample_u(u0, xb, yb).0 } else { bicubic_limited(u0, nx + 1, ny, xb / dx, yb / dx - 0.5) };
            }
        }
        for j in 0..ny {
            for i in 0..=nx {
                let (x, y) = (i as f64 * dx, (j as f64 + 0.5) * dx);
                let (xb, yb) = self.trace(u0, v0, x, y, dt, 1.0);
                let (_, lo, hi) = self.sample_u(u0, xb, yb);
                let (xf, yf) = self.trace(u0, v0, x, y, dt, -1.0);
                let back = self.sample_u(&ustar, xf, yf).0;
                let c = ustar[j * (nx + 1) + i] + 0.5 * (u0[j * (nx + 1) + i] - back);
                un[j * (nx + 1) + i] = if self.maccormack { clampf(c, lo, hi) } else { ustar[j * (nx + 1) + i] };
            }
        }
        let mut vstar = v0.clone();
        for j in 0..=ny {
            for i in 0..nx {
                let (x, y) = ((i as f64 + 0.5) * dx, j as f64 * dx);
                let (xb, yb) = self.trace(u0, v0, x, y, dt, 1.0);
                vstar[j * nx + i] = if self.maccormack { self.sample_v(v0, xb, yb).0 } else { bicubic_limited(v0, nx, ny + 1, xb / dx - 0.5, yb / dx) };
            }
        }
        for j in 0..=ny {
            for i in 0..nx {
                let (x, y) = ((i as f64 + 0.5) * dx, j as f64 * dx);
                let (xb, yb) = self.trace(u0, v0, x, y, dt, 1.0);
                let (_, lo, hi) = self.sample_v(v0, xb, yb);
                let (xf, yf) = self.trace(u0, v0, x, y, dt, -1.0);
                let back = self.sample_v(&vstar, xf, yf).0;
                let c = vstar[j * nx + i] + 0.5 * (v0[j * nx + i] - back);
                vn[j * nx + i] = if self.maccormack { clampf(c, lo, hi) } else { vstar[j * nx + i] };
            }
        }
        (un, vn)
    }

    /// α_k voisin (indices bornés ; voisin solide → miroir de la cellule centrale = gradient nul à la paroi)
    fn alpha_nb(&self, a: &[f64], i: isize, j: isize, ci: usize, cj: usize) -> f64 {
        let (ii, jj) = (i.clamp(0, self.nx as isize - 1) as usize, j.clamp(0, self.ny as isize - 1) as usize);
        let c = self.idx(ii, jj);
        if self.is_solid(c) {
            a[self.idx(ci, cj)]
        } else {
            a[c]
        }
    }
    /// Normale d'interface MYC, « mixed Youngs-centered » (Aulisa et al. 2007 ; `mycs` de Basilisk), rendue en gradient (gx, gy)
    /// = −n à un facteur près (`Plic::new` normalise). Colonnes centrées : hauteurs (sommes de 3 mailles) dans la direction la plus
    /// proche de la normale, exactes pour une droite ; Youngs : différences pondérées 1-2-1. Retient la plus pentue des deux dans le
    /// repère des colonnes. Quasi ordre 2, quand Youngs seul est d'ordre 1 (AUDIT.md A6 ; disque en translation, `mp_tests.rs`).
    pub(crate) fn myc_grad(&self, a: &[f64], i: usize, j: usize) -> (f64, f64) {
        let g = |di: isize, dj: isize| self.alpha_nb(a, i as isize + di, j as isize + dj, i, j);
        let (sw, s, se, w, e, nw, nn, ne) = (g(-1, -1), g(0, -1), g(1, -1), g(-1, 0), g(1, 0), g(-1, 1), g(0, 1), g(1, 1));
        // colonnes centrées : la composante la plus grande devient son signe
        let (mut mx0, mut my0) = (0.5 * ((sw + w + nw) - (se + e + ne)), 0.5 * ((sw + s + se) - (nw + nn + ne)));
        let rows = mx0.abs() <= my0.abs();
        if rows {
            my0 = if my0 > 0.0 { 1.0 } else { -1.0 };
        } else {
            mx0 = if mx0 > 0.0 { 1.0 } else { -1.0 };
        }
        // Youngs
        let mx1 = (sw + 2.0 * w + nw) - (se + 2.0 * e + ne) + 1e-30;
        let my1 = (sw + 2.0 * s + se) - (nw + 2.0 * nn + ne) + 1e-30;
        let youngs = if rows { mx1.abs() / my1.abs() > mx0.abs() } else { my1.abs() / mx1.abs() > my0.abs() };
        if youngs {
            (-mx1, -my1)
        } else {
            (-mx0, -my0)
        }
    }

    /// Balayage PLIC dans la direction `dir` (0 = x, 1 = y) avec les vitesses de face courantes. `aw` : α de travail.
    /// Tampons de travail gardés d'un balayage au suivant (`PlicScratch`) : remplis comme s'ils étaient neufs.
    pub(crate) fn plic_sweep(&mut self, dir: usize, dt: f64, aw: &mut Vec<Vec<f64>>) {
        let mut sc = std::mem::take(&mut self.plic_scratch);
        self.plic_sweep_in(dir, dt, aw, &mut sc);
        self.plic_scratch = sc;
    }

    fn plic_sweep_in(&mut self, dir: usize, dt: f64, aw: &mut Vec<Vec<f64>>, sc: &mut PlicScratch) {
        let PlicScratch { an, ag, ad, agn, plic, ff, donor, recv, inflow_ghost, ghost_t, face_t, face_p, face_g, t_old, outsum, bval, bkind } = sc;
        let (nx, ny) = (self.nx, self.ny);
        let np = self.reg.phases.len();
        // groupes de phases miscibles : un groupe se comporte comme UNE phase pour l'interface (pas d'interface entre membres miscibles)
        let groups = self.reg.miscible_groups();
        let ng = groups.len();
        let gorder = self.group_order(&groups);
        // Toutes les étapes sont parallèles (`mp_par`) et calculent chaque cellule / face exactement comme la boucle séquentielle
        // d'origine : résultat identique quel que soit le nombre de fils.
        use super::mp_par::{collect, for_ranges, for_rows, MIN_HEAVY, MIN_LIGHT};
        use super::multiphase::SyncPtr;
        use super::phases::MAX_PHASES;
        // 1. PLIC des groupes mixtes (sur α normalisé)
        let n = nx * ny;
        an.clone_from(aw);
        {
            let anp: Vec<SyncPtr<f64>> = an.iter_mut().map(|v| SyncPtr(v.as_mut_ptr())).collect();
            for_ranges(n, MIN_LIGHT, |lo, hi| {
                for c in lo..hi {
                    // SAFETY : la cellule c n'est lue et écrite que par sa tranche
                    unsafe {
                        let s: f64 = (0..np).map(|k| (*anp[k].at(c)).clamp(0.0, 1.0)).sum::<f64>().max(1e-300);
                        for k in 0..np {
                            *anp[k].at(c) = (*anp[k].at(c)).clamp(0.0, 1.0) / s;
                        }
                    }
                }
            });
        }
        ag.resize_with(ng, Vec::new);
        for (gi, g) in groups.iter().enumerate() {
            let an = &*an;
            refill_with(&mut ag[gi], n, |c| g.iter().map(|&k| an[k][c]).sum::<f64>().min(1.0));
        }
        // groupes DISPERSÉS (phases granulaires : poudre, sable) : jamais d'interface, répartis uniformément dans la cellule (voir
        // GRANULAIRE.md). Les autres groupes ont leur interface reconstruite sur leurs fractions RENORMALISÉES hors grains (du sable dans
        // l'eau n'y crée pas de fausse interface eau / « vide ») ; sans grains, tout est identique à l'algorithme d'origine.
        let disp: Vec<bool> = groups.iter().map(|g| g.iter().all(|&k| self.reg.phases[k].is_granular())).collect();
        let any_disp = disp.iter().any(|&d| d);
        if any_disp {
            let ag = &*ag;
            refill_with(ad, n, |c| (0..ng).filter(|&g| disp[g]).map(|g| ag[g][c]).sum::<f64>().min(1.0));
            agn.resize_with(ng, Vec::new);
            for (g, a) in agn.iter_mut().enumerate() {
                let ad = &*ad;
                refill_with(a, n, |c| {
                    let r = 1.0 - ad[c];
                    if disp[g] || r <= 1e-10 { 0.0 } else { (ag[g][c] / r).min(1.0) }
                });
            }
        } else {
            refill(ad, n, 0.0);
            agn.clone_from(ag);
        }
        plic.resize_with(ng, Vec::new);
        for v in plic.iter_mut() {
            refill(v, n, None);
        }
        for g in 0..ng {
            if disp[g] {
                continue;
            }
            let pp = SyncPtr(plic[g].as_mut_ptr());
            let a_g = &agn[g];
            let this = &*self;
            for_rows(ny, nx, MIN_HEAVY, |j| {
                for i in 0..nx {
                    let c = j * nx + i;
                    let a = a_g[c];
                    if a > 1e-10 && a < 1.0 - 1e-10 && !this.is_solid(c) {
                        let (gx, gy) = this.myc_grad(a_g, i, j);
                        // SAFETY : la cellule c n'est écrite que par sa ligne
                        unsafe { *pp.at(c) = Some(Plic::new(a, gx, gy)) }
                    }
                }
            });
        }
        // donneuse que le balayage vide de plus de moitié (maille qu'un corps couvre en partie : sa bande sortante dépasse la moitié de
        // son fluide) : son fluide part à SA température et à SA composition. Reconstruites à la face, elles différaient de quelques
        // kelvins de celles de la maille, et cet écart, porté par les 99.9 % du fluide qui partent, revenait au reste multiplié par
        // mille (trace d'une maille que recouvre la bielle d'un moteur à vilebrequin à 2316 K au lieu de 292 K, que l'échange avec
        // l'acier faisait ensuite passer sous zéro). Sans corps : inchangé.
        let drained: Vec<bool> = if self.has_bodies() && self.body_frac.len() == n {
            let (this, aw) = (&*self, &*aw);
            collect(n, MIN_LIGHT, |c| {
                if this.body_frac[c] <= 0.0 || this.is_solid(c) {
                    return false;
                }
                let (i, j) = (c % nx, c / nx);
                let (ul, uh) = if dir == 0 {
                    (this.u[this.uidx(i, j)], this.u[this.uidx(i + 1, j)])
                } else {
                    (this.v[this.vidx(i, j)], this.v[this.vidx(i, j + 1)])
                };
                let band = ((-ul).max(0.0) * dt / this.dx).min(1.0) + (uh.max(0.0) * dt / this.dx).min(1.0);
                band > 0.5 * (0..np).map(|k| aw[k][c].max(0.0)).sum::<f64>()
            })
        } else {
            vec![]
        };
        // 2. flux géométriques par face (lus sur l'état d'avant le balayage)
        let (fi, fj) = if dir == 0 { (nx + 1, ny) } else { (nx, ny + 1) };
        let nf = fi * fj;
        refill(ff, nf * np, 0.0);
        refill(donor, nf, usize::MAX);
        refill(recv, nf, usize::MAX);
        refill(inflow_ghost, nf, false);
        refill(ghost_t, nf, self.t_ambient);
        // température reconstruite à la face (MUSCL, limiteur de van Leer) ; NaN = celle de la cellule donneuse
        refill(face_t, nf, f64::NAN);
        // pression reconstruite à la face, de même (réglage `face_pressure`) ; NaN = celle de la cellule donneuse
        refill(face_p, nf, f64::NAN);
        // groupe concerné par la reconstruction de la face (le seul présent à 99 % dans les trois cellules)
        refill(face_g, nf, usize::MAX);
        t_old.clone_from(&self.tg);
        let van_leer = |a: f64, b: f64| if a * b > 0.0 { 2.0 * a * b / (a + b) } else { 0.0 };
        // cellule fluide sans interface (un seul groupe non dispersé présent à 99 % hors grains) : la reconstruction d'ordre 2 y est sûre
        let single = |c: usize| -> Option<usize> { (0..ng).find(|&g| !disp[g] && agn[g][c] > 0.99) };
        // groupes non dispersés dans l'ordre d'allocation des flux
        let nd: Vec<usize> = gorder.iter().copied().filter(|&g| !disp[g]).collect();
        {
            let ffp = SyncPtr(ff.as_mut_ptr());
            let (dop, rcp, igp) = (SyncPtr(donor.as_mut_ptr()), SyncPtr(recv.as_mut_ptr()), SyncPtr(inflow_ghost.as_mut_ptr()));
            let (gtp, ftp, fgp) = (SyncPtr(ghost_t.as_mut_ptr()), SyncPtr(face_t.as_mut_ptr()), SyncPtr(face_g.as_mut_ptr()));
            let fpp = SyncPtr(face_p.as_mut_ptr());
            let (an, ag, agn, plic, t_old, groups, disp, nd, drained) = (&an, &ag, &agn, &plic, &t_old, &groups, &disp, &nd, &drained);
            let this = &*self;
            for_rows(fj, fi, MIN_HEAVY, |fj_| {
                let mut spare = [0.0f64; MAX_PHASES];
                let mut fg = [0.0f64; MAX_PHASES];
                let mut phi = [0.0f64; MAX_PHASES];
                for fi_ in 0..fi {
                    let f = fj_ * fi + fi_;
                    let (uf, lo, hi) = if dir == 0 {
                        (this.u[this.uidx(fi_, fj_)], if fi_ > 0 { Some(this.idx(fi_ - 1, fj_)) } else { None }, if fi_ < nx { Some(this.idx(fi_, fj_)) } else { None })
                    } else {
                        (this.v[this.vidx(fi_, fj_)], if fj_ > 0 { Some(this.idx(fi_, fj_ - 1)) } else { None }, if fj_ < ny { Some(this.idx(fi_, fj_)) } else { None })
                    };
                    if uf == 0.0 {
                        continue;
                    }
                    if lo.map_or(false, |c| this.is_solid(c)) || hi.map_or(false, |c| this.is_solid(c)) {
                        continue;
                    }
                    let xi = (uf.abs() * dt / this.dx).min(1.0);
                    let (d, r) = if uf > 0.0 { (lo, hi) } else { (hi, lo) };
                    // SAFETY (tout le bloc) : la face f n'est écrite que par sa ligne de faces
                    unsafe {
                        *dop.at(f) = d.unwrap_or(usize::MAX);
                        *rcp.at(f) = r.unwrap_or(usize::MAX);
                    }
                    match d {
                        None => {
                            // fluide entrant : ambiant, ou celui de l'entrée de bord si le bord en a une
                            let (ga, gt) = this.ghost_source(dir, fi_, fj_);
                            unsafe {
                                *igp.at(f) = true;
                                for k in 0..np {
                                    *ffp.at(f * np + k) = xi * ga[k];
                                }
                                *gtp.at(f) = gt;
                            }
                        }
                        Some(dc) => {
                            // bande balayée dans la cellule donneuse (coordonnées unité)
                            let (s0, s1) = if uf > 0.0 { (1.0 - xi, 1.0) } else { (0.0, xi) };
                            // cellule en amont de la donneuse (pour la pente) et receveuse, si fluides
                            let up = if dir == 0 {
                                if uf > 0.0 { (fi_ >= 2).then(|| this.idx(fi_ - 2, fj_)) } else { (fi_ + 1 < nx).then(|| this.idx(fi_ + 1, fj_)) }
                            } else if uf > 0.0 {
                                (fj_ >= 2).then(|| this.idx(fi_, fj_ - 2))
                            } else {
                                (fj_ + 1 < ny).then(|| this.idx(fi_, fj_ + 1))
                            };
                            let up = up.filter(|&c| !this.is_solid(c));
                            let rc = r.filter(|&c| !this.is_solid(c));
                            let mut rem = xi;
                            spare[..ng].fill(0.0);
                            fg[..ng].fill(0.0);
                            // groupes dispersés d'abord : part ξ·α de la bande (α reconstruit à la face, MUSCL / van Leer)
                            if any_disp {
                                for g in 0..ng {
                                    let a = ag[g][dc];
                                    if !disp[g] || a <= 0.0 {
                                        continue;
                                    }
                                    let af = match (up, rc) {
                                        (Some(uc), Some(rcv)) => (a + 0.5 * (1.0 - xi) * van_leer(a - ag[g][uc], ag[g][rcv] - a)).clamp(0.0, 1.0),
                                        _ => a,
                                    };
                                    let fk = (xi * af).min(a).min(rem).max(0.0);
                                    fg[g] = fk;
                                    rem -= fk;
                                    spare[g] = a - fk;
                                }
                            }
                            // reste de la bande : groupes non dispersés, par la géométrie PLIC (renormalisée hors grains)
                            let scale = rem / xi;
                            let pure = (0..ng).find(|&g| !disp[g] && agn[g][dc] >= 1.0 - 1e-10);
                            if let Some(gp) = pure {
                                fg[gp] = rem;
                                rem = 0.0;
                            } else {
                                for (pos, &g) in nd.iter().enumerate() {
                                    let a = ag[g][dc];
                                    let want = if pos == nd.len() - 1 {
                                        rem
                                    } else if let Some(pl) = plic[g][dc] {
                                        scale * if dir == 0 { pl.area(s0, s1, 0.0, 1.0) } else { pl.area(0.0, 1.0, s0, s1) }
                                    } else {
                                        0.0
                                    };
                                    let fk = want.min(rem).min(a).max(0.0);
                                    fg[g] = fk;
                                    rem -= fk;
                                    spare[g] = a - fk;
                                }
                            }
                            if rem > 1e-14 {
                                let tot: f64 = spare[..ng].iter().map(|s| s.max(0.0)).sum();
                                if tot > 0.0 {
                                    for g in 0..ng {
                                        fg[g] += rem * spare[g].max(0.0) / tot;
                                    }
                                }
                            }
                            // reconstruction MUSCL (ordre 2, TVD) de la composition d'un groupe miscible et de la température, hors interfaces :
                            // sans elle la diffusion numérique du schéma décentré (≈ u·dx/2) dépasse la diffusion moléculaire des mélanges
                            let smooth = match (up, rc) {
                                (Some(uc), Some(rcv)) if !drained.get(dc).copied().unwrap_or(false) => {
                                    let gd = single(dc);
                                    if gd.is_some() && single(uc) == gd && single(rcv) == gd { Some((uc, rcv, gd.unwrap())) } else { None }
                                }
                                _ => None,
                            };
                            if let Some((uc, rcv, gs)) = smooth {
                                let (tu, td, tr) = (t_old[gs][uc], t_old[gs][dc], t_old[gs][rcv]);
                                unsafe {
                                    *ftp.at(f) = td + 0.5 * (1.0 - xi) * van_leer(td - tu, tr - td);
                                    *fgp.at(f) = gs;
                                }
                                // pression aussi : la masse volumique du flux est celle de l'état reconstruit, ρ(p_f, T_f) — à travers
                                // un choc, p et T sautent ensemble ; avec la seule température, ρ restait au premier ordre
                                if this.face_pressure {
                                    let (pu, pd, pr) = (this.p[uc], this.p[dc], this.p[rcv]);
                                    unsafe { *fpp.at(f) = pd + 0.5 * (1.0 - xi) * van_leer(pd - pu, pr - pd) };
                                }
                            }
                            // flux du groupe → membres, au prorata de leur composition (reconstruite à la face si possible)
                            for g in 0..ng {
                                if fg[g] > 0.0 {
                                    let tot = ag[g][dc].max(1e-300);
                                    match smooth {
                                        Some((uc, rcv, gs)) if gs == g && groups[g].len() > 1 => {
                                            let (tu, tr) = (ag[g][uc].max(1e-300), ag[g][rcv].max(1e-300));
                                            let m = groups[g].len();
                                            for (q, &k) in groups[g].iter().enumerate() {
                                                let (pu, pd, pr) = (an[k][uc] / tu, an[k][dc] / tot, an[k][rcv] / tr);
                                                phi[q] = (pd + 0.5 * (1.0 - xi) * van_leer(pd - pu, pr - pd)).max(0.0);
                                            }
                                            let sphi: f64 = phi[..m].iter().sum::<f64>().max(1e-300);
                                            phi[..m].iter_mut().for_each(|x| *x /= sphi);
                                            for (q, &k) in groups[g].iter().enumerate() {
                                                unsafe { *ffp.at(f * np + k) = fg[g] * phi[q] }
                                            }
                                        }
                                        _ => {
                                            for &k in &groups[g] {
                                                unsafe { *ffp.at(f * np + k) = fg[g] * an[k][dc] / tot }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
        // 3. limiteur de sortie par cellule et par phase : somme des flux sortants de la donneuse (sa face basse puis sa face haute,
        //    l'ordre de l'ancienne accumulation face par face), puis réduction des flux qui la dépassent
        refill(outsum, n * np, 0.0);
        {
            let op = SyncPtr(outsum.as_mut_ptr());
            let (ffr, dr) = (&ff, &donor);
            for_rows(ny, nx, MIN_LIGHT, |j| {
                for i in 0..nx {
                    let c = j * nx + i;
                    let (flo, fhi) = if dir == 0 { (j * fi + i, j * fi + i + 1) } else { (j * fi + i, (j + 1) * fi + i) };
                    for f in [flo, fhi] {
                        if dr[f] == c {
                            for k in 0..np {
                                // SAFETY : la cellule c n'est écrite que par sa ligne
                                unsafe { *op.at(c * np + k) += ffr[f * np + k] }
                            }
                        }
                    }
                }
            });
        }
        {
            let ffp = SyncPtr(ff.as_mut_ptr());
            let (dr, os, awr) = (&donor, &outsum, &*aw);
            for_ranges(nf, MIN_LIGHT, |lo, hi| {
                for f in lo..hi {
                    if dr[f] != usize::MAX {
                        for k in 0..np {
                            let o = os[dr[f] * np + k];
                            let cap = awr[k][dr[f]].max(0.0) * 0.999;
                            if o > cap && o > 0.0 {
                                // SAFETY : la face f n'est écrite que par sa tranche
                                unsafe { *ffp.at(f * np + k) *= cap / o }
                            }
                        }
                    }
                }
            });
        }
        // 4. mise à jour conservative : α, m_k, e, face par face DANS L'ORDRE des indices (la masse volumique m/α de la donneuse est
        //    lue sur l'état courant, flux entrants des faces précédentes compris). NB : une évaluation simultanée sur l'état d'avant le
        //    balayage (forme flux « pure ») a été essayée : elle transporte sans les amortir les écarts de remplissage m/α ≠ ρ des
        //    cellules d'eau et diverge sur un jet d'eau entrant dans l'air. Une face ne touche que les deux cellules de SA ligne (balayage
        //    en x) ou de SA colonne (en y) : les lignes (colonnes) sont indépendantes et traitées en parallèle, chacune dans l'ordre (le GPU
        //    fait de même, une ligne par fil) ; les flux aux bords du domaine sont notés par face puis sommés dans l'ordre des faces.
        let a2 = self.dx * self.dx;
        refill(bval, nf * np, 0.0);
        refill(bkind, nf * np, 0u8);
        {
            let awp: Vec<SyncPtr<f64>> = aw.iter_mut().map(|v| SyncPtr(v.as_mut_ptr())).collect();
            let mp: Vec<SyncPtr<f64>> = self.mass.iter_mut().map(|v| SyncPtr(v.as_mut_ptr())).collect();
            let egp: Vec<SyncPtr<f64>> = self.eg.iter_mut().map(|v| SyncPtr(v.as_mut_ptr())).collect();
            let ep = SyncPtr(self.e.as_mut_ptr());
            let mfp = SyncPtr(if dir == 0 { self.mfx.as_mut_ptr() } else { self.mfy.as_mut_ptr() });
            let fap = SyncPtr(self.flux_acc.as_mut_ptr());
            let (bvp, bkp) = (SyncPtr(bval.as_mut_ptr()), SyncPtr(bkind.as_mut_ptr()));
            let (ffr, dr, rr, igr, gtr, ftr, fgr, t_old) = (&ff, &donor, &recv, &inflow_ghost, &ghost_t, &face_t, &face_g, &t_old);
            let fpr = &face_p;
            let this = &*self;
            let (lines, len) = if dir == 0 { (ny, fi) } else { (nx, fj) };
            for_rows(lines, len, MIN_HEAVY, |line| {
                for t in 0..len {
                    let f = if dir == 0 { line * fi + t } else { t * fi + line };
                    if dr[f] == usize::MAX && !igr[f] {
                        continue;
                    }
                    let (d, r) = (dr[f], rr[f]);
                    let mut efg = [0.0f64; MAX_PHASES];
                    let mut mtot = 0.0;
                    // face suivie par une mesure de débit (f : indice de la face dans u ou v) : volume et masse de chaque phase, signés
                    let slot = if dir == 0 { this.flux_slot_u.get(f) } else { this.flux_slot_v.get(f) }.map_or(u32::MAX, |&s| s);
                    let sgn = if dir == 0 { this.u[f].signum() } else { this.v[f].signum() };
                    // SAFETY (tout le bloc) : les cellules d et r appartiennent à la ligne (colonne) traitée par ce fil ; la face f aussi
                    unsafe {
                        // température moyenne COURANTE de chaque groupe de la donneuse, flux entrants des faces précédentes compris : c'est
                        // l'état dont la masse volumique m/α est lue (NaN : groupe absent)
                        let mut tbar = [f64::NAN; MAX_PHASES];
                        if d != usize::MAX {
                            for (g, tb) in tbar.iter_mut().enumerate().take(ng) {
                                if !this.groups[g].iter().any(|&k| ffr[f * np + k] != 0.0) {
                                    continue;
                                }
                                let (mut cap, mut sl, mut off, mut mg) = (0.0, 0.0, 0.0, 0.0);
                                for &k in &this.groups[g] {
                                    let m = (*mp[k].at(d)).max(0.0);
                                    let ph = &this.reg.phases[k];
                                    cap += m * ph.c_e();
                                    sl += m * ph.cp_slope;
                                    off += m * ph.e0;
                                    mg += m;
                                }
                                if mg > 0.0 {
                                    *tb = super::multiphase::temp_from_parts(cap, sl, off, *egp[g].at(d));
                                }
                            }
                        }
                        for k in 0..np {
                            let fk = ffr[f * np + k];
                            if fk == 0.0 {
                                continue;
                            }
                            let rho_d = if d == usize::MAX {
                                // (entrée supersonique : la pression imposée du fluide entrant ; sinon celle de la maille du bord)
                                let pr = match this.inlet_pressure(dir, f % fi, f / fi) {
                                    Some(p) => p,
                                    None if r != usize::MAX => this.p[r],
                                    None => 101325.0,
                                };
                                this.reg.phases[k].rho(pr, gtr[f])
                            } else {
                                // masse volumique de la phase dans la cellule donneuse (m/α), repli EOS si α ≈ 0 ; température de SON groupe
                                let gk = this.group_of[k];
                                let ph = &this.reg.phases[k];
                                let tf = if fgr[f] == gk && !ftr[f].is_nan() { ftr[f] } else { t_old[gk][d] };
                                let (awd, md) = (*awp[k].at(d), *mp[k].at(d));
                                let rho = if awd > 1e-8 { md / awd } else { f64::NAN };
                                if rho.is_finite() && rho > 0.0 {
                                    // masse du flux cohérente avec son énergie (AUDIT.md A1) : la bande part à la température tf (reconstruite
                                    // à la face, ou celle du début du balayage), son énergie est m_f e(tf) ; sa masse doit donc être celle de
                                    // son volume f_k à tf, m_f = f_k · m/α · ρ(p, tf)/ρ(p, T̄), T̄ la température courante du groupe dans la
                                    // donneuse (m/α/ρ(p, T̄) : son écart de remplissage, gardé). Avec m/α seul, un gaz qui part à tf ≠ T̄
                                    // emportait le volume f_k tf/T̄ : vitesse parasite de 7 % (front 293 → 600 K), 14 % (→ 1200 K), sans
                                    // convergence en dt.
                                    let tb = tbar[gk];
                                    // (pression reconstruite à la face, celle de la donneuse sinon)
                                    let pf = if fgr[f] == gk && fpr[f].is_finite() { fpr[f] } else { this.p[d] };
                                    let q = if tb.is_finite() && tb > 0.0 && (tf != tb || pf != this.p[d]) {
                                        ph.rho(pf, tf) / ph.rho(this.p[d], tb)
                                    } else {
                                        1.0
                                    };
                                    if q.is_finite() && q > 0.0 { rho * q } else { rho }
                                } else {
                                    ph.rho(this.p[d], tf)
                                }
                            };
                            let t_d = if d == usize::MAX {
                                gtr[f]
                            } else {
                                let gk = this.group_of[k];
                                if fgr[f] == gk && !ftr[f].is_nan() { ftr[f] } else { t_old[gk][d] }
                            };
                            // jamais plus que la masse présente dans la donneuse (traces : α ≈ 0 et masse volumique de repli EOS)
                            let mf = if d != usize::MAX { (fk * rho_d).min((*mp[k].at(d)).max(0.0)) } else { fk * rho_d };
                            mtot += mf;
                            if slot != u32::MAX {
                                let b = 2 * slot as usize * np;
                                *fap.at(b + k) += sgn * fk * a2;
                                *fap.at(b + np + k) += sgn * mf * a2;
                            }
                            efg[this.group_of[k]] += mf * this.reg.phases[k].e_int(t_d);
                            if d != usize::MAX {
                                *awp[k].at(d) -= fk;
                                *mp[k].at(d) -= mf;
                            } else {
                                *bvp.at(f * np + k) = mf * a2;
                                *bkp.at(f * np + k) = 1;
                            }
                            if r != usize::MAX {
                                *awp[k].at(r) += fk;
                                *mp[k].at(r) += mf;
                            } else {
                                *bvp.at(f * np + k) = mf * a2;
                                *bkp.at(f * np + k) = 2;
                            }
                        }
                        {
                            let (fi_, fj_) = (f % fi, f / fi);
                            let (sgn, q) =
                                if dir == 0 { (this.u[this.uidx(fi_, fj_)].signum(), this.uidx(fi_, fj_)) } else { (this.v[this.vidx(fi_, fj_)].signum(), this.vidx(fi_, fj_)) };
                            *mfp.at(q) += sgn * mtot;
                        }
                        for g in 0..ng {
                            let ef = efg[g];
                            if ef == 0.0 {
                                continue;
                            }
                            if d != usize::MAX {
                                *egp[g].at(d) -= ef;
                                *ep.at(d) -= ef;
                            }
                            if r != usize::MAX {
                                *egp[g].at(r) += ef;
                                *ep.at(r) += ef;
                            }
                        }
                    }
                }
            });
        }
        for f in 0..nf {
            for k in 0..np {
                match bkind[f * np + k] {
                    1 => self.boundary_flux[k] += bval[f * np + k],
                    2 => self.boundary_flux[k] -= bval[f * np + k],
                    _ => {}
                }
            }
        }
        // 5. plancher d'énergie par groupe (T ≥ T_PW_MIN) : dans une cellule presque vide, le flux d'énergie sortant (à la température
        //    du début du balayage) peut dépasser le contenu → T < 0. Énergie ajoutée négligeable (capacité ~0). Puis températures.
        {
            let ep = SyncPtr(self.e.as_mut_ptr());
            let tp = SyncPtr(self.temp.as_mut_ptr());
            let egp: Vec<SyncPtr<f64>> = self.eg.iter_mut().map(|v| SyncPtr(v.as_mut_ptr())).collect();
            let tgp: Vec<SyncPtr<f64>> = self.tg.iter_mut().map(|v| SyncPtr(v.as_mut_ptr())).collect();
            let this = &*self;
            // (activations et énergie ajoutée, par tranche : NumDiag::energy_floor_*, AUDIT.md A4)
            let floor = super::mp_par::map_ranges(n, MIN_HEAVY, |lo, hi| {
                let mut egn = [0.0f64; MAX_PHASES];
                let mut tgn = [0.0f64; MAX_PHASES];
                let (mut cnt, mut added) = (0u64, 0.0f64);
                for c in lo..hi {
                    if this.is_solid(c) {
                        continue;
                    }
                    let mut e = 0.0;
                    for g in 0..ng {
                        let mut v = this.eg[g][c];
                        if this.group_mass(g, c) > 0.0 {
                            let emin = this.group_energy_at(g, c, super::mp_thermo::T_PW_MIN);
                            if v < emin {
                                cnt += 1;
                                added += emin - v;
                                v = emin;
                            }
                        }
                        egn[g] = v;
                        e += v;
                    }
                    let (ec, tc) = this.sync_finish(c, &mut egn, &mut tgn, e);
                    // SAFETY : la cellule c n'est écrite que par sa tranche
                    unsafe {
                        *ep.at(c) = ec;
                        *tp.at(c) = tc;
                        for g in 0..ng {
                            *egp[g].at(c) = egn[g];
                            *tgp[g].at(c) = tgn[g];
                        }
                    }
                }
                (cnt, added)
            });
            let dx2 = self.dx * self.dx;
            for (cnt, added) in floor {
                self.diag.energy_floor_count += cnt;
                self.diag.energy_floor_added += added * dx2;
            }
        }
        let _ = Bc::Wall;
    }

    /// Ordre de priorité des GROUPES miscibles pour l'allocation des flux : groupes liquides d'abord, gazeux ensuite (le dernier prend le reste).
    /// Sans miscibilité chaque groupe est une phase : ordre identique à l'ancien `phase_order`.
    pub(crate) fn group_order(&self, groups: &[Vec<usize>]) -> Vec<usize> {
        let mut o: Vec<usize> = (0..groups.len()).collect();
        o.sort_by_key(|&g| if self.reg.phases[groups[g][0]].is_gas() { 1 } else { 0 });
        o
    }

    /// Advection conservative de (m_k, e) avec les vitesses de face courantes. Balayages alternés x/y.
    pub(crate) fn advect_mass_energy(&mut self, dt: f64) {
        let np = self.reg.phases.len();
        let n = self.nx * self.ny;
        let mut aw: Vec<Vec<f64>> = (0..np).map(|k| self.alpha[k].clone()).collect();
        // corps rigides (mp_bodies.rs) : α est la part de chaque phase dans le FLUIDE de la maille (Σ α = 1), mais le balayage compte
        // en fractions de la MAILLE — la bande u dt/dx, u le débit du fluide — et lit la masse volumique de la donneuse en m/α. Là où
        // les corps couvrent une partie α_c de la maille, le fluide n'en occupe que 1 − α_c : α de travail ramené à la maille,
        // α (1 − α_c), sans quoi une bande de fluide emportait la masse d'une bande de maille, (1 − α_c) fois trop peu (une maille à
        // moitié couverte que l'écoulement traverse gardait la moitié de ce qui y entrait ; l'air pincé entre deux blocs qui se
        // rapprochent restait sur place). Sans corps : inchangé.
        if self.has_bodies() && self.body_frac.len() == n {
            for c in 0..n {
                let s = 1.0 - self.body_volume(c);
                if s < 1.0 {
                    for a in aw.iter_mut() {
                        a[c] *= s;
                    }
                }
            }
        }
        self.mfx.iter_mut().for_each(|v| *v = 0.0);
        self.mfy.iter_mut().for_each(|v| *v = 0.0);
        self.m_tot_old = (0..n).map(|c| (0..np).map(|k| self.mass[k][c]).sum()).collect();
        let first = self.step_count % 2;
        for s in 0..2 {
            self.plic_sweep((first + s) % 2, dt, &mut aw);
        }
    }
}

/// Tampons de travail de `plic_sweep` gardés d'un balayage au suivant : 15 à 20 Mo neufs par balayage en 320 × 240 (défauts de page
/// et mise à zéro, ~3 ms) au lieu d'un simple remplissage (~1 ms ; AUDIT.md P6)
#[derive(Default)]
pub(crate) struct PlicScratch {
    an: Vec<Vec<f64>>,
    ag: Vec<Vec<f64>>,
    ad: Vec<f64>,
    agn: Vec<Vec<f64>>,
    plic: Vec<Vec<Option<Plic>>>,
    ff: Vec<f64>,
    donor: Vec<usize>,
    recv: Vec<usize>,
    inflow_ghost: Vec<bool>,
    ghost_t: Vec<f64>,
    face_t: Vec<f64>,
    face_p: Vec<f64>,
    face_g: Vec<usize>,
    t_old: Vec<Vec<f64>>,
    outsum: Vec<f64>,
    bval: Vec<f64>,
    bkind: Vec<u8>,
}

/// v ← [x; len] dans le tampon existant
fn refill<T: Clone>(v: &mut Vec<T>, len: usize, x: T) {
    v.clear();
    v.resize(len, x);
}

/// v[c] ← f(c), c < len, dans le tampon existant (mêmes valeurs que `mp_par::collect`)
fn refill_with(v: &mut Vec<f64>, len: usize, f: impl Fn(usize) -> f64 + Sync) {
    v.resize(len, 0.0);
    super::mp_par::fill(v, super::mp_par::MIN_LIGHT, f);
}

fn minmod(a: f64, b: f64) -> f64 {
    if a * b <= 0.0 { 0.0 } else if a.abs() < b.abs() { a } else { b }
}

/// Valeur transportée par un flux de masse f à travers une frontière de volume de contrôle, depuis le volume amont de masse m et de
/// vitesse u0 (um : sa voisine amont, up : sa voisine aval), AUDIT.md A3 : u0 + ½(1 − ξ) σ, ξ = |f|/m le nombre de Courant de la
/// frontière, σ la pente MC (« monotonized central », van Leer 1977) minmod(2Δ−, ½(Δ− + Δ+), 2Δ+). Forme à limiteur de flux :
/// φ(r) = max(0, min(2r, ½(1 + r), 2)), dans la région du second ordre à variation totale décroissante de Sweby (1984) pour ξ ≤ 1.
/// Sans le facteur (extrapolation complète en Euler explicite, avant), le schéma était antidiffusif en ξ/2 et l'écrêtage final, non
/// conservatif, agissait souvent. Comparé (écrêtages par pas, rupture de barrage 80 × 60 ; écart des extrema de la cavité entraînée
/// à Re 100, 40 × 40) : sans facteur, minmod 3.9 ; −1.8 à −2.4 % · facteur + minmod 1.8 ; −2.6 à −3.1 % (plus diffusif) · facteur +
/// van Leer 1.3 ; −2.1 à −2.4 % · facteur + MC 1.2 ; −2.0 à −2.1 %. Volume amont vide : premier ordre.
fn muscl_carry(f: f64, m: f64, um: f64, u0: f64, up: f64) -> f64 {
    let (a, b) = (u0 - um, up - u0);
    let xi = if m > 0.0 { (f.abs() / m).min(1.0) } else { 1.0 };
    u0 + 0.5 * (1.0 - xi) * minmod(minmod(2.0 * a, 2.0 * b), 0.5 * (a + b))
}

/// Écrêtage d'une vitesse advectée aux extrêmes de ses voisines ; compte ses activations au-delà de l'arrondi (AUDIT.md A3)
fn clamp_counted(x: f64, lo: f64, hi: f64, n: &mut u64) -> f64 {
    let c = clampf(x, lo, hi);
    if (x - c).abs() > 1e-9 * (lo.abs() + hi.abs()) + 1e-12 { *n += 1; }
    c
}

impl MultiphaseSim {
    /// Advection CONSERVATIVE de la quantité de mouvement ρ_f·u sur les volumes de contrôle des faces, avec les flux de masse
    /// du VOF (mfx, mfy) : ρ_f,nouveau = ρ_f − Σ flux de masse exactement, donc la vitesse d'une face d'air n'est jamais
    /// « contaminée » par celle de l'eau voisine (Rudman 1998). Valeur transportée : MUSCL limité d'ordre 2 (`muscl_carry`).
    /// À appeler APRÈS advect_mass_energy (masses déjà mises à jour). Renvoie (u, v) advectés, sans forces, le nombre de faces
    /// où l'écrêtage final a agi (`NumDiag::momentum_clamped`), et l'énergie cinétique que le transport a dissipée à chaque face u
    /// puis v, D = ½ ρ_n u_n² − ½ Σ F c² − ½ ρ_{n+1} u_{n+1}² (J/m³, `mp_kinetic.rs`).
    pub(crate) fn advect_momentum(&self) -> (Vec<f64>, Vec<f64>, u64, Vec<f64>, Vec<f64>) {
        use super::mp_par::{map_ranges, MIN_HEAVY};
        use super::multiphase::SyncPtr;
        let (nx, ny) = (self.nx, self.ny);
        let np = self.reg.phases.len();
        let mnew = |c: usize| -> f64 { (0..np).map(|k| self.mass[k][c]).sum::<f64>() };
        let mold = &self.m_tot_old;
        let (u0, v0) = (&self.u, &self.v);
        let mut un = u0.clone();
        let mut vn = v0.clone();
        let mut du = vec![0.0; u0.len()];
        let mut dv = vec![0.0; v0.len()];
        // flux d'énergie cinétique ½ F c² aux quatre bords du volume de contrôle de chaque face (gauche, droite, bas, haut, comptés
        // positifs en sortie), pour la passe des faces fixes ci-dessous
        let mut ku = vec![[0.0f64; 4]; u0.len()];
        let mut kv = vec![[0.0f64; 4]; v0.len()];
        let ux = |i: isize, j: isize| u0[(j.clamp(0, ny as isize - 1) as usize) * (nx + 1) + i.clamp(0, nx as isize) as usize];
        let vy = |i: isize, j: isize| v0[(j.clamp(0, ny as isize) as usize) * nx + i.clamp(0, nx as isize - 1) as usize];
        // masses des volumes de contrôle des faces au début du pas (indices bornés comme ux, vy : nombre de Courant de `muscl_carry`)
        let mu_cv = |i: isize, j: isize| -> f64 {
            let (i, j) = (i.clamp(0, nx as isize) as usize, j.clamp(0, ny as isize - 1) as usize);
            0.5 * (mold[j * nx + i.max(1) - 1] + mold[j * nx + i.min(nx - 1)])
        };
        let mv_cv = |i: isize, j: isize| -> f64 {
            let (i, j) = (i.clamp(0, nx as isize - 1) as usize, j.clamp(0, ny as isize) as usize);
            0.5 * (mold[(j.max(1) - 1) * nx + i] + mold[j.min(ny - 1) * nx + i])
        };
        // Bords du domaine (AUDIT.md A2) : le flux de masse à travers un bord ouvert (ou une entrée) est compté dans ρ_new, son flux de
        // quantité de mouvement doit l'être aussi. Valeur décentrée : en sortie, la vitesse de la face elle-même (gradient nul) ; en
        // entrée, la vitesse tangentielle du fluide qui entre — celle de l'entrée de bord du côté (sa rampe `offset_factor`), 0 pour
        // l'ambiant d'un bord ouvert, au repos. Sans ce flux, la rangée du bord gardait en sortie une vitesse tangentielle ~100 fois
        // trop grande, oubliée en 1 s au lieu du temps de passage d'une maille. Mur : flux de masse nul.
        let tang = |side: usize, a: usize, b: usize, size: usize| -> f64 {
            match self.inlet[side] {
                Some(inl) if self.bc[side] == Bc::Wall => {
                    let t = if side < 2 { inl.vy } else { inl.vx };
                    0.5 * t * (offset_factor(a, size, inl.offset) + offset_factor(b, size, inl.offset))
                }
                _ => 0.0,
            }
        };
        // Chaque face ne lit que l'état du début du pas et n'écrit qu'elle-même : lignes en parallèle (AUDIT.md P5), mêmes opérations
        // face par face, résultat identique au bit près quel que soit le nombre de fils ; faces écrêtées comptées par tranche
        let rows = MIN_HEAVY.div_ceil(nx);
        // composante u : faces intérieures 1..nx-1
        let cu: u64 = {
            let up = SyncPtr(un.as_mut_ptr());
            let dp = SyncPtr(du.as_mut_ptr());
            let kp = SyncPtr(ku.as_mut_ptr());
            map_ranges(ny, rows, |j0, j1| {
                let mut clamped = 0u64;
                for j in j0..j1 {
                    for i in 1..nx {
                        let (a, b) = (j * nx + i - 1, j * nx + i);
                        if self.is_solid(a) || self.is_solid(b) { continue; }
                        let (ii, jj) = (i as isize, j as isize);
                        let rho_old = 0.5 * (mold[a] + mold[b]);
                        let rho_new = 0.5 * (mnew(a) + mnew(b));
                        // frontières en x : centres des cellules i-1 (gauche) et i (droite)
                        let fr = 0.5 * (self.mfx[j * (nx + 1) + i] + self.mfx[j * (nx + 1) + i + 1]);
                        let fl = 0.5 * (self.mfx[j * (nx + 1) + i - 1] + self.mfx[j * (nx + 1) + i]);
                        let carry_x = |f: f64, lo: isize| -> f64 {
                            if f >= 0.0 { muscl_carry(f, mu_cv(lo, jj), ux(lo - 1, jj), ux(lo, jj), ux(lo + 1, jj)) }
                            else { muscl_carry(f, mu_cv(lo + 1, jj), ux(lo + 2, jj), ux(lo + 1, jj), ux(lo, jj)) }
                        };
                        // frontières en y : coins (i, j) bas et (i, j+1) haut
                        let fb = 0.5 * (self.mfy[j * nx + i - 1] + self.mfy[j * nx + i]);
                        let ft = 0.5 * (self.mfy[(j + 1) * nx + i - 1] + self.mfy[(j + 1) * nx + i]);
                        let carry_y = |f: f64, lo: isize| -> f64 { // entre u(i,lo) et u(i,lo+1)
                            if f >= 0.0 { muscl_carry(f, mu_cv(ii, lo), ux(ii, lo - 1), ux(ii, lo), ux(ii, lo + 1)) }
                            else { muscl_carry(f, mu_cv(ii, lo + 1), ux(ii, lo + 2), ux(ii, lo + 1), ux(ii, lo)) }
                        };
                        let (cr, cl) = (carry_x(fr, ii), carry_x(fl, ii - 1));
                        let uf = u0[j * (nx + 1) + i];
                        let ct = if j + 1 < ny { carry_y(ft, jj) } else if ft > 0.0 { uf } else { tang(3, i - 1, i, nx) };
                        let cb = if j > 0 { carry_y(fb, jj - 1) } else if fb < 0.0 { uf } else { tang(2, i - 1, i, nx) };
                        let q = rho_old * uf - (fr * cr - fl * cl) - (ft * ct - fb * cb);
                        let (mut lo, mut hi) = (ux(ii, jj).min(ux(ii - 1, jj)).min(ux(ii + 1, jj)).min(ux(ii, jj - 1)).min(ux(ii, jj + 1)),
                                                ux(ii, jj).max(ux(ii - 1, jj)).max(ux(ii + 1, jj)).max(ux(ii, jj - 1)).max(ux(ii, jj + 1)));
                        // ce qui entre par un bord fait partie des valeurs transportées
                        if j + 1 == ny && ft < 0.0 { lo = lo.min(ct); hi = hi.max(ct); }
                        if j == 0 && fb > 0.0 { lo = lo.min(cb); hi = hi.max(cb); }
                        let unew = if rho_new > 1e-8 { clamp_counted(q / rho_new, lo, hi, &mut clamped) } else { uf };
                        let kf = (fr * cr * cr - fl * cl * cl) + (ft * ct * ct - fb * cb * cb);
                        // SAFETY : la face (i, j) n'est écrite que par la tranche de sa ligne
                        unsafe {
                            *up.at(j * (nx + 1) + i) = unew;
                            *dp.at(j * (nx + 1) + i) = 0.5 * (rho_old * uf * uf - kf - rho_new * unew * unew);
                            *kp.at(j * (nx + 1) + i) = [-0.5 * fl * cl * cl, 0.5 * fr * cr * cr, -0.5 * fb * cb * cb, 0.5 * ft * ct * ct];
                        }
                    }
                }
                clamped
            })
            .into_iter()
            .sum()
        };
        // composante v : faces intérieures 1..ny-1
        let cv: u64 = {
            let vp = SyncPtr(vn.as_mut_ptr());
            let dp = SyncPtr(dv.as_mut_ptr());
            let kp = SyncPtr(kv.as_mut_ptr());
            map_ranges(ny, rows, |j0, j1| {
                let mut clamped = 0u64;
                for j in j0.max(1)..j1 {
                    for i in 0..nx {
                        let (a, b) = ((j - 1) * nx + i, j * nx + i);
                        if self.is_solid(a) || self.is_solid(b) { continue; }
                        let (ii, jj) = (i as isize, j as isize);
                        let rho_old = 0.5 * (mold[a] + mold[b]);
                        let rho_new = 0.5 * (mnew(a) + mnew(b));
                        let ft = 0.5 * (self.mfy[j * nx + i] + self.mfy[(j + 1) * nx + i]);
                        let fb = 0.5 * (self.mfy[(j - 1) * nx + i] + self.mfy[j * nx + i]);
                        let carry_y = |f: f64, lo: isize| -> f64 {
                            if f >= 0.0 { muscl_carry(f, mv_cv(ii, lo), vy(ii, lo - 1), vy(ii, lo), vy(ii, lo + 1)) }
                            else { muscl_carry(f, mv_cv(ii, lo + 1), vy(ii, lo + 2), vy(ii, lo + 1), vy(ii, lo)) }
                        };
                        let fr = 0.5 * (self.mfx[j * (nx + 1) + i + 1] + self.mfx[(j - 1) * (nx + 1) + i + 1]);
                        let fl = 0.5 * (self.mfx[j * (nx + 1) + i] + self.mfx[(j - 1) * (nx + 1) + i]);
                        let carry_x = |f: f64, lo: isize| -> f64 { // entre v(lo,j) et v(lo+1,j)
                            if f >= 0.0 { muscl_carry(f, mv_cv(lo, jj), vy(lo - 1, jj), vy(lo, jj), vy(lo + 1, jj)) }
                            else { muscl_carry(f, mv_cv(lo + 1, jj), vy(lo + 2, jj), vy(lo + 1, jj), vy(lo, jj)) }
                        };
                        let (ct, cb) = (carry_y(ft, jj), carry_y(fb, jj - 1));
                        let vf = v0[j * nx + i];
                        let cr = if i + 1 < nx { carry_x(fr, ii) } else if fr > 0.0 { vf } else { tang(1, j - 1, j, ny) };
                        let cl = if i > 0 { carry_x(fl, ii - 1) } else if fl < 0.0 { vf } else { tang(0, j - 1, j, ny) };
                        let q = rho_old * vf - (ft * ct - fb * cb) - (fr * cr - fl * cl);
                        let (mut lo, mut hi) = (vy(ii, jj).min(vy(ii, jj - 1)).min(vy(ii, jj + 1)).min(vy(ii - 1, jj)).min(vy(ii + 1, jj)),
                                                vy(ii, jj).max(vy(ii, jj - 1)).max(vy(ii, jj + 1)).max(vy(ii - 1, jj)).max(vy(ii + 1, jj)));
                        if i + 1 == nx && fr < 0.0 { lo = lo.min(cr); hi = hi.max(cr); }
                        if i == 0 && fl > 0.0 { lo = lo.min(cl); hi = hi.max(cl); }
                        let vnew = if rho_new > 1e-8 { clamp_counted(q / rho_new, lo, hi, &mut clamped) } else { vf };
                        let kf = (ft * ct * ct - fb * cb * cb) + (fr * cr * cr - fl * cl * cl);
                        // SAFETY : la face (i, j) n'est écrite que par la tranche de sa ligne
                        unsafe {
                            *vp.at(j * nx + i) = vnew;
                            *dp.at(j * nx + i) = 0.5 * (rho_old * vf * vf - kf - rho_new * vnew * vnew);
                            *kp.at(j * nx + i) = [-0.5 * fl * cl * cl, 0.5 * fr * cr * cr, -0.5 * fb * cb * cb, 0.5 * ft * ct * ct];
                        }
                    }
                }
                clamped
            })
            .into_iter()
            .sum()
        };
        // Faces FIXES voisines (face d'un mur du domaine, face d'un solide) : le volume de contrôle d'une face s'arrête au centre des
        // mailles, où passe le flux de masse ½ (f_g + f_d) ; ce qui en part vers une face fixe y entre et s'y arrête (sa vitesse reste
        // nulle). Son énergie cinétique ½ F c² sortait du bilan : Σ D = K_n − K_{n+1} − (ce flux), et l'énergie totale perdait 2e-11
        // de K par pas dans un tube à choc fermé (1e-8 au schéma θ < 1, où le flux vient d'une autre vitesse que celle transportée).
        // Arrêt inélastique : versée à la chaleur de la face fixe (rendue à sa maille fluide, `add_kinetic_heat`). Les bords ouverts
        // et les entrées (masse qui quitte le domaine, vitesse de bord imposée) n'y entrent pas, ni les faces d'une maille épinglée
        // (puits, émetteur) ou d'un évent : le fluide qui y va est aspiré avec son énergie cinétique (puits au fond d'une cuve : la
        // chaleur rendue à la maille du puits y faisait 2e-5 Pa d'écart de pression).
        let quiet = |c: usize| !self.pinned(c) && !self.is_vent(c);
        let solid_u = |i: usize, j: usize| (i > 0 && self.is_solid(j * nx + i - 1)) || (i < nx && self.is_solid(j * nx + i));
        let solid_v = |i: usize, j: usize| (j > 0 && self.is_solid((j - 1) * nx + i)) || (j < ny && self.is_solid(j * nx + i));
        let wall = |side: usize| self.bc[side] == Bc::Wall && self.inlet[side].is_none();
        for j in 0..ny {
            for i in 1..nx {
                let f = j * (nx + 1) + i;
                if solid_u(i, j) || !quiet(j * nx + i - 1) || !quiet(j * nx + i) {
                    continue;
                }
                let k = ku[f];
                if (i == 1 && wall(0)) || (i > 1 && solid_u(i - 1, j)) {
                    du[f - 1] += k[0];
                }
                if (i + 1 == nx && wall(1)) || (i + 1 < nx && solid_u(i + 1, j)) {
                    du[f + 1] += k[1];
                }
                if j > 0 && solid_u(i, j - 1) {
                    du[f - (nx + 1)] += k[2];
                }
                if j + 1 < ny && solid_u(i, j + 1) {
                    du[f + nx + 1] += k[3];
                }
            }
        }
        for j in 1..ny {
            for i in 0..nx {
                let f = j * nx + i;
                if solid_v(i, j) || !quiet((j - 1) * nx + i) || !quiet(j * nx + i) {
                    continue;
                }
                let k = kv[f];
                if i > 0 && solid_v(i - 1, j) {
                    dv[f - 1] += k[0];
                }
                if i + 1 < nx && solid_v(i + 1, j) {
                    dv[f + 1] += k[1];
                }
                if (j == 1 && wall(2)) || (j > 1 && solid_v(i, j - 1)) {
                    dv[f - nx] += k[2];
                }
                if (j + 1 == ny && wall(3)) || (j + 1 < ny && solid_v(i, j + 1)) {
                    dv[f + nx] += k[3];
                }
            }
        }
        (un, vn, cu + cv, du, dv)
    }
}
