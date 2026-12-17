//! Bords lisses (« coupés ») des solides en mailles : frontière immergée par forçage direct (Fadlun, Verzicco, Orlandi et
//! Mohd-Yusof 2000).
//!
//! Un solide posé `lisse` garde sa forme exacte (`SmoothShape`, distance signée d'un disque, d'un rectangle ou d'un polygone). Ses
//! mailles ENTIÈREMENT dedans sont des mailles solides ordinaires (masque intérieur, en escalier : conduction, matériau) ; celles que son
//! bord coupe restent fluides. Avant la projection, la vitesse prédite y est forcée :
//!  * une face du fluide dont le centre est dans le solide est mise au repos (le fluide « mort » qu'il enferme ne bouge pas : une
//!    surface qui glisse ou qui tourne n'emporte pas de matière ; qu'il suive la surface d'un tapis, et un canal fermé le long du
//!    tapis voyait passer en plus ce débit, et un contre-courant pour le compenser) ;
//!  * la première face hors du solide, à la distance d de son bord le long d'une ligne de la grille (la plus courte des quatre
//!    directions), prend la valeur qui relie linéairement la paroi à la face suivante : u = U_b + (u_suivante − U_b) d / (d + dx).
//! C'est le non-glissement à la vraie paroi, à la vitesse de sa surface (immobile, qui glisse, qui tourne) : l'écoulement voit un
//! bord lisse et non l'escalier des mailles. La force du fluide sur le solide est la somme des contraintes sur ses mailles et de la
//! quantité de mouvement que le forçage retire au fluide (`SmoothSolid::force`) ; elle s'accorde au bilan de quantité de mouvement
//! d'une boîte qui l'entoure à 1 % près (cylindre à Re = 20).

use serde::{Deserialize, Serialize};

use super::multiphase::MultiphaseSim;

/// sommets d'un solide lisse en polygone, au plus
pub const POLY_MAX: usize = 16;

/// Forme exacte d'un solide lisse.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum SmoothShape {
    /// disque de centre `c` et de rayon `r`
    Disc { c: [f64; 2], r: f64 },
    /// rectangle de coins opposés `a` et `b`
    Rect { a: [f64; 2], b: [f64; 2] },
    /// polygone simple (convexe ou non) de `n` sommets
    Polygon { n: usize, p: [[f64; 2]; POLY_MAX] },
}

impl SmoothShape {
    /// polygone de 3 à POLY_MAX sommets
    pub fn polygon(pts: &[[f64; 2]]) -> Option<Self> {
        if !(3..=POLY_MAX).contains(&pts.len()) {
            return None;
        }
        let mut p = [[0.0; 2]; POLY_MAX];
        p[..pts.len()].copy_from_slice(pts);
        Some(SmoothShape::Polygon { n: pts.len(), p })
    }

    /// distance signée au bord (négative dedans)
    pub fn sdf(&self, x: f64, y: f64) -> f64 {
        match *self {
            SmoothShape::Polygon { n, p } => {
                let pts = &p[..n];
                let d2 = (0..n)
                    .map(|k| {
                        let (a, b) = (pts[k], pts[(k + 1) % n]);
                        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                        let l2 = dx * dx + dy * dy;
                        let t = if l2 > 0.0 { (((x - a[0]) * dx + (y - a[1]) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
                        (a[0] + t * dx - x).powi(2) + (a[1] + t * dy - y).powi(2)
                    })
                    .fold(f64::INFINITY, f64::min);
                let d = d2.sqrt();
                if super::mp_experiment::in_polygon([x, y], pts) { -d } else { d }
            }
            SmoothShape::Disc { c, r } => (x - c[0]).hypot(y - c[1]) - r,
            SmoothShape::Rect { a, b } => {
                let (mx, my) = (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]));
                let (hx, hy) = (0.5 * (b[0] - a[0]).abs(), 0.5 * (b[1] - a[1]).abs());
                let (qx, qy) = ((x - mx).abs() - hx, (y - my).abs() - hy);
                qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0)
            }
        }
    }

    /// centre de la forme
    pub fn center(&self) -> [f64; 2] {
        match *self {
            SmoothShape::Disc { c, .. } => c,
            SmoothShape::Rect { a, b } => [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])],
            SmoothShape::Polygon { n, p } => {
                let k = n.max(1) as f64;
                [p[..n].iter().map(|q| q[0]).sum::<f64>() / k, p[..n].iter().map(|q| q[1]).sum::<f64>() / k]
            }
        }
    }
}

/// Solide lisse : sa forme, la vitesse de sa surface (translation `v`, rotation `omega` autour de `pivot`) et la force que le fluide
/// y exerce par le forçage (N par mètre de profondeur ; diagnostic, non enregistré) : moyenne des derniers pas pondérée par leur
/// durée — un pas raccourci pour tomber sur l'heure divisait par son dt minuscule le reste du pas d'avant (la vitesse que la
/// projection laisse aux faces forcées).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SmoothSolid {
    pub shape: SmoothShape,
    pub v: [f64; 2],
    pub omega: f64,
    pub pivot: [f64; 2],
    #[serde(skip)]
    pub force: [f64; 2],
    /// impulsions (F dt) et durées des derniers pas
    #[serde(skip)]
    pub impulses: Vec<([f64; 2], f64)>,
}

/// nombre de pas sur lesquels la force d'un solide lisse est moyennée
const FORCE_STEPS: usize = 6;

impl SmoothSolid {
    /// vitesse de la surface au point (x, y) : v + ω ẑ × (x − pivot)
    pub fn wall_vel(&self, x: f64, y: f64) -> [f64; 2] {
        [self.v[0] - self.omega * (y - self.pivot[1]), self.v[1] + self.omega * (x - self.pivot[0])]
    }

    /// la maille de centre (x, y) et de côté dx est-elle entièrement dans le solide ? (ses quatre coins, à l'arrondi près : un coin
    /// sur le bord compte dedans)
    pub fn covers_cell(&self, x: f64, y: f64, dx: f64) -> bool {
        let h = 0.5 * dx;
        [(-h, -h), (h, -h), (-h, h), (h, h)].iter().all(|&(a, b)| self.shape.sdf(x + a, y + b) <= 1e-9 * dx)
    }
}

impl MultiphaseSim {
    /// distance signée au solide lisse le plus proche (négative dedans) et son indice ; (+∞, 0) sans solide lisse
    pub(crate) fn smooth_sdf(&self, x: f64, y: f64) -> (f64, usize) {
        let mut best = (f64::INFINITY, 0);
        for (k, s) in self.smooth_solids.iter().enumerate() {
            let d = s.shape.sdf(x, y);
            if d < best.0 {
                best = (d, k);
            }
        }
        best
    }

    /// Forçage direct des faces proches des solides lisses, sur la vitesse prédite (us, vs) ; la force que chacun subit (la quantité
    /// de mouvement retirée au fluide, Σ ρ_face (u* − u_forcée) dx² / dt) dans `force`. Voir l'en-tête du module.
    pub(crate) fn apply_smooth_forcing(&mut self, dt: f64, us: &mut [f64], vs: &mut [f64]) {
        if self.smooth_solids.is_empty() {
            return;
        }
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        let (u0, v0) = (us.to_vec(), vs.to_vec());
        let mut forces = vec![[0.0f64; 2]; self.smooth_solids.len()];
        // face u (i, j) : x = i dx, y = (j + ½) dx, ouverte si ses deux mailles sont fluides ; de même v (i, j)
        let u_open = |i: isize, j: isize| -> bool {
            i >= 1
                && (i as usize) < nx
                && j >= 0
                && (j as usize) < ny
                && !self.is_solid(self.idx(i as usize - 1, j as usize))
                && !self.is_solid(self.idx(i as usize, j as usize))
        };
        let v_open = |i: isize, j: isize| -> bool {
            j >= 1
                && (j as usize) < ny
                && i >= 0
                && (i as usize) < nx
                && !self.is_solid(self.idx(i as usize, j as usize - 1))
                && !self.is_solid(self.idx(i as usize, j as usize))
        };
        // valeur forcée de la composante `k` (0 : u, 1 : v) à la face de centre (x, y), et le solide qui la force ; `far(di, dj)` :
        // la face voisine de même genre dans la direction (di, dj), si elle est ouverte
        let forced = |x: f64, y: f64, k: usize, far: &dyn Fn(isize, isize) -> Option<f64>| -> Option<(f64, usize)> {
            let (phi, s) = self.smooth_sdf(x, y);
            if phi < -1e-9 * dx {
                return Some((0.0, s));
            }
            // une face sur le bord, à l'arrondi près, prend la vitesse de la paroi. (Par l'interpolation plus bas, d = φ/(φ − φ_n) dx
            // valait 0/0 pour une face d'un bord droit aligné sur les centres des faces — rectangle de (0.1, 0.075) sur des mailles
            // de 1 cm : φ = φ_n = −1e-18 pour sa voisine sur le même bord — et la vitesse NaN faisait diverger le premier pas)
            if phi <= 1e-9 * dx {
                return Some((self.smooth_solids[s].wall_vel(x, y)[k], s));
            }
            if phi > 1.5 * dx {
                return None;
            }
            let mut best: Option<(f64, isize, isize, usize)> = None;
            for (di, dj) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let (pn, sn) = self.smooth_sdf(x + di as f64 * dx, y + dj as f64 * dx);
                if pn < 0.0 {
                    let d = phi / (phi - pn) * dx;
                    if best.map_or(true, |b| d < b.0) {
                        best = Some((d, di, dj, sn));
                    }
                }
            }
            let (d, di, dj, sn) = best?;
            let uf = far(-di, -dj)?;
            let ub = self.smooth_solids[sn].wall_vel(x + di as f64 * d, y + dj as f64 * d)[k];
            Some((ub + (uf - ub) * d / (d + dx), sn))
        };
        for j in 0..ny {
            for i in 1..nx {
                if !u_open(i as isize, j as isize) {
                    continue;
                }
                let far = |di: isize, dj: isize| {
                    let (a, b) = (i as isize + di, j as isize + dj);
                    u_open(a, b).then(|| u0[b as usize * (nx + 1) + a as usize])
                };
                let f = j * (nx + 1) + i;
                if let Some((val, s)) = forced(i as f64 * dx, (j as f64 + 0.5) * dx, 0, &far) {
                    forces[s][0] += self.face_rho_x(i, j) * (u0[f] - val) * dx * dx / dt;
                    us[f] = val;
                }
            }
        }
        for j in 1..ny {
            for i in 0..nx {
                if !v_open(i as isize, j as isize) {
                    continue;
                }
                let far = |di: isize, dj: isize| {
                    let (a, b) = (i as isize + di, j as isize + dj);
                    v_open(a, b).then(|| v0[b as usize * nx + a as usize])
                };
                let f = j * nx + i;
                if let Some((val, s)) = forced((i as f64 + 0.5) * dx, j as f64 * dx, 1, &far) {
                    forces[s][1] += self.face_rho_y(i, j) * (v0[f] - val) * dx * dx / dt;
                    vs[f] = val;
                }
            }
        }
        for (s, f) in self.smooth_solids.iter_mut().zip(forces) {
            s.impulses.push(([f[0] * dt, f[1] * dt], dt));
            if s.impulses.len() > FORCE_STEPS {
                s.impulses.remove(0);
            }
            let t: f64 = s.impulses.iter().map(|x| x.1).sum();
            s.force = [0, 1].map(|k| s.impulses.iter().map(|x| x.0[k]).sum::<f64>() / t);
        }
    }

    /// Retire les solides lisses qui couvrent le centre de la maille c (une maille effacée ou rendue au fluide : leur forme ne
    /// correspond plus aux mailles ; leurs autres mailles restent des mailles solides ordinaires).
    pub(crate) fn drop_smooth_solids_at(&mut self, c: usize) {
        if self.smooth_solids.is_empty() {
            return;
        }
        let (x, y) = self.center(c % self.nx, c / self.nx);
        self.smooth_solids.retain(|s| s.shape.sdf(x, y) > 0.0);
    }
}
