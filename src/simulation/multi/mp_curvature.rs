//! Courbure d'une interface par fonctions de hauteur (Popinet 2009), pour la tension de surface (`mp_force.rs` ; miroir GPU
//! `k_curv` et `k_curv_avg` de `flow.wgsl`).
//!
//! Pour chaque maille interfaciale du marqueur ℓ (0 < ℓ < 1) :
//! 1. hauteurs dans 3 colonnes de 7 mailles, le long de la direction dominante de la normale, puis le long de l'autre. Une hauteur
//!    n'est retenue que si sa colonne contient toute l'interface : bout plein côté liquide, bout vide de l'autre côté, fractions
//!    monotones entre les deux (une seule traversée). La hauteur H = Σ ℓ est alors la position exacte de l'interface dans la colonne,
//!    et κ = −H''/(1 + H'²)^{3/2} par différences centrées est d'ordre 2 ;
//! 2. sinon, ajustement parabolique par moindres carrés, dans le repère de la normale centré sur le segment PLIC de la maille,
//!    sur les positions d'interface indépendantes (au moins 3) données par les hauteurs valides des deux directions (« hauteurs
//!    mixtes ») ; |κ dx| ≤ 2 (rayon d'au moins une demi-maille) ;
//! 3. sinon, moyenne des courbures obtenues en 1 ou 2 dans le bloc 3 × 3 (une maille de coin presque vide, à 45°, prend la courbure
//!    de ses voisines : 3 % d'erreur sur un cercle de 4 mailles de rayon, contre 24 % pour l'ajustement de l'étape 4) ;
//! 4. sinon (gouttelette de quelques mailles), ajustement parabolique sur les centres des segments PLIC des mailles interfaciales
//!    du bloc 3 × 3, pondérés par la longueur de leur segment ; à défaut, 0.
//! C'est l'ordre de Basilisk (`curvature.h`).
//!
//! Parois (bord du domaine ou maille solide) : le long d'une colonne, la fraction de la maille fluide la plus proche est prolongée ;
//! une colonne voisine entièrement dans la paroi reçoit la hauteur de la colonne centrale. C'est la hauteur fantôme d'un angle de
//! contact de 90° (Afkhami & Bussmann 2008 avec θ = 90° : pente nulle contre la paroi).

use super::vof::Plic;

/// tolérance des bouts d'une colonne (plein : ℓ ≥ 1 − FULL_TOL ; vide : ℓ ≤ FULL_TOL) et de sa monotonie
const FULL_TOL: f64 = 1e-2;
const MONO_TOL: f64 = 1e-2;
/// courbure maximale des ajustements paraboliques, en 1/maille
const KAPPA_MAX: f64 = 2.0;
/// maille interfaciale : IFACE < ℓ < 1 − IFACE
const IFACE: f64 = 1e-6;

/// Méthode qui a donné la courbure d'une maille
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) enum CurvMethod {
    /// pas d'interface, ou aucune estimation (courbure 0)
    #[default]
    None,
    Heights,
    FitHeights,
    FitCentroids,
    Averaged,
}

/// Marqueur ℓ sur une grille nx × ny, avec ses mailles solides
pub(crate) struct Marker<'a, S: Fn(usize) -> bool + Sync> {
    pub l: &'a [f64],
    pub nx: usize,
    pub ny: usize,
    pub solid: S,
}

impl<S: Fn(usize) -> bool + Sync> Marker<'_, S> {
    fn fluid(&self, i: isize, j: isize) -> Option<usize> {
        if i < 0 || j < 0 || i >= self.nx as isize || j >= self.ny as isize {
            return None;
        }
        let c = j as usize * self.nx + i as usize;
        if (self.solid)(c) { None } else { Some(c) }
    }

    fn interfacial(&self, c: usize) -> bool {
        !(self.solid)(c) && self.l[c] > IFACE && self.l[c] < 1.0 - IFACE
    }

    /// Gradient de Youngs (unités « maille ») : voisines hors du domaine prises à l'indice ramené dans le domaine, voisines
    /// solides à la valeur de la maille (comme `myc_grad` de l'advection)
    pub(crate) fn youngs(&self, i: usize, j: usize) -> (f64, f64) {
        let c0 = j * self.nx + i;
        let g = |di: isize, dj: isize| {
            let ii = (i as isize + di).clamp(0, self.nx as isize - 1) as usize;
            let jj = (j as isize + dj).clamp(0, self.ny as isize - 1) as usize;
            let c = jj * self.nx + ii;
            if (self.solid)(c) { self.l[c0] } else { self.l[c] }
        };
        let gx = ((g(1, 1) + 2.0 * g(1, 0) + g(1, -1)) - (g(-1, 1) + 2.0 * g(-1, 0) + g(-1, -1))) / 8.0;
        let gy = ((g(1, 1) + 2.0 * g(0, 1) + g(-1, 1)) - (g(1, -1) + 2.0 * g(0, -1) + g(-1, -1))) / 8.0;
        (gx, gy)
    }

    /// Colonne de 7 mailles le long de y (`vert`) ou de x, décalée de `off` sur l'autre axe et centrée sur la ligne de (i, j).
    /// Mailles hors du domaine ou solides : fraction de la maille fluide la plus proche de la colonne (à distance égale, celle du
    /// côté du centre). None si toute la colonne est dans la paroi.
    fn column(&self, i: usize, j: usize, vert: bool, off: isize) -> Option<[f64; 7]> {
        let mut raw = [None; 7];
        for (k, t) in (-3isize..=3).enumerate() {
            let (ii, jj) = if vert { (i as isize + off, j as isize + t) } else { (i as isize + t, j as isize + off) };
            raw[k] = self.fluid(ii, jj).map(|c| self.l[c]);
        }
        if raw.iter().all(Option::is_none) {
            return None;
        }
        let mut col = [0.0; 7];
        for k in 0..7 {
            col[k] = match raw[k] {
                Some(v) => v,
                None => {
                    let mut found = 0.0;
                    for d in 1..7 {
                        let (near, far) = if k < 3 { (k + d, k.checked_sub(d)) } else { (k.wrapping_sub(d), Some(k + d)) };
                        if let Some(v) = (near < 7).then(|| raw[near]).flatten().or_else(|| far.filter(|&f| f < 7).and_then(|f| raw[f])) {
                            found = v;
                            break;
                        }
                    }
                    found
                }
            };
        }
        Some(col)
    }

    /// Colonne `off` ; colonne voisine entièrement dans la paroi : la colonne centrale (angle de contact de 90°)
    fn column_or_mirror(&self, i: usize, j: usize, vert: bool, off: isize) -> [f64; 7] {
        self.column(i, j, vert, off).or_else(|| self.column(i, j, vert, 0)).expect("la maille centrale est fluide")
    }

    /// Courbure (1/maille) et méthode d'une maille interfaciale, avant la moyenne des voisines
    fn estimate(&self, i: usize, j: usize) -> (f64, CurvMethod) {
        let (gx, gy) = self.youngs(i, j);
        let dirs = if gy.abs() >= gx.abs() { [(true, gy), (false, gx)] } else { [(false, gx), (true, gy)] };
        // positions d'interface (relatives au centre de la maille, en mailles) et poids
        let mut pts: Vec<(f64, f64, f64)> = Vec::with_capacity(9);
        let mut heights = [[None::<f64>; 3]; 2];
        for (d, &(vert, g)) in dirs.iter().enumerate() {
            if g == 0.0 {
                continue;
            }
            let liq_low = g < 0.0;
            for (q, off) in (-1isize..=1).enumerate() {
                heights[d][q] = col_height(&self.column_or_mirror(i, j, vert, off), liq_low);
            }
            if let [Some(hm), Some(h0), Some(hp)] = heights[d] {
                let h1 = 0.5 * (hp - hm);
                let h2 = hp - 2.0 * h0 + hm;
                return (-h2 / (1.0 + h1 * h1).powf(1.5), CurvMethod::Heights);
            }
        }
        // hauteurs mixtes ; repère : normale de la maille, origine au milieu de son segment PLIC
        let n = {
            let s = (gx * gx + gy * gy).sqrt();
            if !(s > 1e-12) {
                return (0.0, CurvMethod::None);
            }
            (-gx / s, -gy / s)
        };
        let origin = segment(&Plic::new(self.l[j * self.nx + i], gx, gy)).map_or((0.0, 0.0), |((mx, my), _)| (mx - 0.5, my - 0.5));
        for (d, &(vert, g)) in dirs.iter().enumerate() {
            if g == 0.0 {
                continue;
            }
            let liq_low = g < 0.0;
            for (q, off) in (-1isize..=1).enumerate() {
                if let Some(h) = heights[d][q] {
                    let z = if liq_low { h - 3.5 } else { 3.5 - h };
                    if z.abs() <= 1.5 {
                        let p = if vert { (off as f64, z) } else { (z, off as f64) };
                        if pts.iter().all(|&(x, y, _)| (x - p.0).powi(2) + (y - p.1).powi(2) >= 0.25) {
                            pts.push((p.0, p.1, 1.0));
                        }
                    }
                }
            }
        }
        if pts.len() >= 3 {
            if let Some(k) = parabola_kappa(&pts, origin, n) {
                return (k, CurvMethod::FitHeights);
            }
        }
        (0.0, CurvMethod::None)
    }

    /// Courbure (1/maille) par les centres des segments PLIC des mailles interfaciales du bloc 3 × 3, pondérés par leur longueur
    fn centroid_fit(&self, i: usize, j: usize) -> Option<f64> {
        let (gx, gy) = self.youngs(i, j);
        let s = (gx * gx + gy * gy).sqrt();
        if !(s > 1e-12) {
            return None;
        }
        let n = (-gx / s, -gy / s);
        let origin = segment(&Plic::new(self.l[j * self.nx + i], gx, gy)).map_or((0.0, 0.0), |((mx, my), _)| (mx - 0.5, my - 0.5));
        let mut pts: Vec<(f64, f64, f64)> = Vec::with_capacity(9);
        for dj in -1isize..=1 {
            for di in -1isize..=1 {
                if let Some(c) = self.fluid(i as isize + di, j as isize + dj) {
                    if self.interfacial(c) {
                        let (ga, gb) = self.youngs(c % self.nx, c / self.nx);
                        if let Some(((mx, my), len)) = segment(&Plic::new(self.l[c], ga, gb)) {
                            pts.push((di as f64 + mx - 0.5, dj as f64 + my - 0.5, len));
                        }
                    }
                }
            }
        }
        if pts.len() >= 3 { parabola_kappa(&pts, origin, n) } else { None }
    }

    /// Courbure κ = ∇·n_sortant (1/m) de chaque maille interfaciale (NaN ailleurs) et méthode employée
    pub(crate) fn curvature(&self, dx: f64) -> (Vec<f64>, Vec<CurvMethod>) {
        let (nx, ny) = (self.nx, self.ny);
        let n = nx * ny;
        let first: Vec<(f64, CurvMethod)> = super::mp_par::collect(n, super::mp_par::MIN_HEAVY, |c| {
            if self.interfacial(c) { self.estimate(c % nx, c / nx) } else { (f64::NAN, CurvMethod::None) }
        });
        let out: Vec<(f64, CurvMethod)> = super::mp_par::collect(n, super::mp_par::MIN_HEAVY, |c| {
            let (k, m) = first[c];
            if !self.interfacial(c) {
                return (f64::NAN, CurvMethod::None);
            }
            if m != CurvMethod::None {
                return (k / dx, m);
            }
            // moyenne des courbures estimées par les hauteurs dans le bloc 3 × 3, sinon ajustement sur les centres des segments
            let (i, j) = ((c % nx) as isize, (c / nx) as isize);
            let (mut s, mut w) = (0.0, 0.0);
            for dj in -1isize..=1 {
                for di in -1isize..=1 {
                    if let Some(b) = self.fluid(i + di, j + dj) {
                        if self.interfacial(b) && first[b].1 != CurvMethod::None {
                            s += first[b].0;
                            w += 1.0;
                        }
                    }
                }
            }
            if w > 0.0 {
                (s / w / dx, CurvMethod::Averaged)
            } else if let Some(k) = self.centroid_fit(c % nx, c / nx) {
                (k / dx, CurvMethod::FitCentroids)
            } else {
                (0.0, CurvMethod::None)
            }
        });
        out.into_iter().unzip()
    }
}

/// Hauteur de l'interface (Σ ℓ, en mailles) dans une colonne qui la contient toute : bout plein côté liquide (`liq_low` : indices
/// bas), bout vide de l'autre côté, monotone entre les deux
fn col_height(col: &[f64; 7], liq_low: bool) -> Option<f64> {
    let w = |k: usize| if liq_low { col[k] } else { col[6 - k] };
    if w(0) < 1.0 - FULL_TOL || w(6) > FULL_TOL {
        return None;
    }
    if (0..6).any(|k| w(k + 1) > w(k) + MONO_TOL) {
        return None;
    }
    Some(col.iter().sum())
}

fn det3(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Courbure (1/maille) de la parabole des moindres carrés pondérés z' = a x'² + b x' + c par les points (x, y, poids), dans le
/// repère d'origine `o` et de normale sortante `n` (x' le long de la tangente, z' le long de n) : κ = −2a/(1 + b²)^{3/2} en x' = 0,
/// bornée à ±KAPPA_MAX. None si les points ne déterminent pas la parabole.
pub(crate) fn parabola_kappa(pts: &[(f64, f64, f64)], o: (f64, f64), n: (f64, f64)) -> Option<f64> {
    let t = (-n.1, n.0);
    let mut s = [0.0f64; 5];
    let mut r = [0.0f64; 3];
    for &(x, y, w) in pts {
        let (x, y) = (x - o.0, y - o.1);
        let xp = x * t.0 + y * t.1;
        let zp = x * n.0 + y * n.1;
        let mut p = w;
        for (k, sk) in s.iter_mut().enumerate() {
            *sk += p;
            if k < 3 {
                r[k] += zp * p;
            }
            p *= xp;
        }
    }
    // inconnues (a, b, c) : lignes Σ x'^{2,1,0} · (a x'² + b x' + c − z') = 0
    let m = [[s[4], s[3], s[2]], [s[3], s[2], s[1]], [s[2], s[1], s[0]]];
    let det = det3(m);
    // seuil relatif 1e-5 : au-delà, la parabole dépendrait de points presque à la même abscisse (miroir f32 du GPU : même seuil)
    if !(det.abs() > 1e-5 * (s[4] * s[2] * s[0]).max(1e-300)) {
        return None;
    }
    let rhs = [r[2], r[1], r[0]];
    let col = |k: usize| {
        let mut mm = m;
        for (row, &v) in mm.iter_mut().zip(rhs.iter()) {
            row[k] = v;
        }
        det3(mm) / det
    };
    let (a, b) = (col(0), col(1));
    let k = -2.0 * a / (1.0 + b * b).powf(1.5);
    k.is_finite().then(|| k.clamp(-KAPPA_MAX, KAPPA_MAX))
}

/// Milieu et longueur du segment PLIC dans la maille unité (None si la maille est pleine ou vide)
pub(crate) fn segment(p: &Plic) -> Option<((f64, f64), f64)> {
    let mut q: Vec<(f64, f64)> = Vec::with_capacity(4);
    let inside = |v: f64| (-1e-9..=1.0 + 1e-9).contains(&v);
    if p.ny.abs() > 1e-12 {
        for x in [0.0, 1.0] {
            let y = (p.c - p.nx * x) / p.ny;
            if inside(y) {
                q.push((x, y.clamp(0.0, 1.0)));
            }
        }
    }
    if p.nx.abs() > 1e-12 {
        for y in [0.0, 1.0] {
            let x = (p.c - p.ny * y) / p.nx;
            if inside(x) {
                q.push((x.clamp(0.0, 1.0), y));
            }
        }
    }
    let mut best: Option<((f64, f64), (f64, f64), f64)> = None;
    for a in 0..q.len() {
        for b in a + 1..q.len() {
            let d = (q[a].0 - q[b].0).powi(2) + (q[a].1 - q[b].1).powi(2);
            if best.map_or(true, |(_, _, bd)| d > bd) {
                best = Some((q[a], q[b], d));
            }
        }
    }
    best.filter(|&(_, _, d)| d > 1e-18).map(|(a, b, d)| ((0.5 * (a.0 + b.0), 0.5 * (a.1 + b.1)), d.sqrt()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// fraction d'un disque (centre (cx, cy), rayon r, en mailles) dans chaque maille d'une grille nx × ny : intégrale en x de la
    /// corde coupée à la maille (point milieu, 400 points par maille)
    pub(crate) fn disc_fractions(nx: usize, ny: usize, cx: f64, cy: f64, r: f64) -> Vec<f64> {
        let mut l = vec![0.0; nx * ny];
        let m = 400;
        for i in 0..nx {
            for q in 0..m {
                let x = i as f64 + (q as f64 + 0.5) / m as f64;
                let s2 = r * r - (x - cx).powi(2);
                if s2 <= 0.0 {
                    continue;
                }
                let s = s2.sqrt();
                let (y0, y1) = (cy - s, cy + s);
                for j in (y0.floor().max(0.0) as usize)..((y1.ceil() as usize).min(ny)) {
                    let a = (y1.min(j as f64 + 1.0) - y0.max(j as f64)).max(0.0);
                    l[j * nx + i] += a / m as f64;
                }
            }
        }
        l
    }

    /// erreur relative max et moyenne de κ (1/maille) sur les mailles interfaciales, méthodes employées
    fn disc_error(l: &[f64], nx: usize, ny: usize, r: f64, solid: impl Fn(usize) -> bool + Sync) -> (f64, f64, [usize; 5]) {
        let mk = Marker { l, nx, ny, solid };
        let (k, m) = mk.curvature(1.0);
        let (mut emax, mut esum, mut cnt) = (0.0f64, 0.0, 0.0);
        let mut by = [0usize; 5];
        for c in 0..nx * ny {
            if mk.interfacial(c) {
                let e = (k[c] * r - 1.0).abs();
                emax = emax.max(e);
                esum += e;
                cnt += 1.0;
                by[m[c] as usize] += 1;
            }
        }
        (emax, esum / cnt, by)
    }

    #[test]
    fn height_functions_converge_on_a_circle() {
        // disque de rayon R mailles, centre hors des nœuds : κ = 1/R. Erreur relative moyenne 3.0e-2, 8.0e-3, 2.0e-3 pour R = 4, 8, 16
        // (ordre 2 : divisée par 4 à chaque raffinement), max 4.9e-3 à R = 16 ; l'ancienne courbure (hauteurs sans contrôle de
        // monotonie, repli : divergence d'une normale lissée) avait 11 % d'erreur max à R = 4 (4.9 % ici)
        let (mut prev, mut emax16) = (f64::INFINITY, 0.0);
        for &r in &[4.0, 8.0, 16.0] {
            let nn = (2.0 * r) as usize + 12;
            let (cx, cy) = (nn as f64 / 2.0 + 0.31, nn as f64 / 2.0 - 0.17);
            let l = disc_fractions(nn, nn, cx, cy, r);
            let (emax, emean, by) = disc_error(&l, nn, nn, r, |_| false);
            eprintln!("disque R = {r} mailles : erreur de κ max {emax:.2e}, moyenne {emean:.2e} ; méthodes [aucune, hauteurs, ajust. hauteurs, ajust. centres, moyenne] {by:?}");
            assert_eq!(by[0], 0, "maille sans courbure");
            assert!(emax < 0.06, "erreur max {emax} à R = {r}");
            assert!(emean < prev / 3.0, "convergence moins que d'ordre 1.6 : {emean} après {prev}");
            prev = emean;
            emax16 = emax;
        }
        assert!(emax16 < 1e-2, "erreur max à R = 16 : {emax16}");
    }

    #[test]
    fn an_under_resolved_droplet_keeps_a_bounded_positive_curvature() {
        // gouttelette de rayon 1.6 maille : les colonnes ne contiennent pas toute l'interface, l'ajustement prend le relais
        let l = disc_fractions(12, 12, 6.2, 5.9, 1.6);
        let mk = Marker { l: &l, nx: 12, ny: 12, solid: |_| false };
        let (k, m) = mk.curvature(1.0);
        for c in 0..144 {
            if mk.interfacial(c) {
                assert!(m[c] != CurvMethod::None, "maille {c} sans courbure");
                assert!(k[c] > 0.2 && k[c] <= KAPPA_MAX, "maille {c} : κ = {} (1/R = {})", k[c], 1.0 / 1.6);
            }
        }
    }

    #[test]
    fn a_bubble_under_a_flat_interface_does_not_bend_it() {
        // surface plane à y = 10.4 mailles (liquide dessous) et bulle de rayon 0.45 maille dans la maille (8, 8), séparée de la
        // surface par une maille pleine : la colonne 8 (plein, bulle, plein, surface, vide) a ses bouts plein et vide mais n'est pas
        // monotone — sa hauteur manquerait le volume de la bulle (0.64 maille), d'où une courbure de ~1/maille sur une surface plane
        let (nx, ny) = (16usize, 16usize);
        let bubble = disc_fractions(nx, ny, 8.5, 8.5, 0.45);
        let l: Vec<f64> = (0..nx * ny)
            .map(|c| {
                let j = (c / nx) as f64;
                let flat = (10.4 - j).clamp(0.0, 1.0);
                (flat - bubble[c]).max(0.0)
            })
            .collect();
        let mk = Marker { l: &l, nx, ny, solid: |_| false };
        let (k, _) = mk.curvature(1.0);
        for i in 0..nx {
            let c = 10 * nx + i;
            assert!(k[c].abs() < 0.05, "maille ({i}, 10) de la surface plane : κ = {}", k[c]);
        }
    }

    #[test]
    fn a_half_drop_on_a_solid_floor_meets_it_at_ninety_degrees() {
        // demi-disque de rayon 8 mailles posé sur un plancher SOLIDE (3 rangées de mailles solides) : avec les hauteurs fantômes de
        // l'angle de 90°, les mailles contre le plancher ont la courbure du cercle
        let (nx, ny, r) = (28usize, 20usize, 8.0);
        let (cx, cy) = (14.3, 3.0);
        let l0 = disc_fractions(nx, ny, cx, cy, r);
        let solid = move |c: usize| c / nx < 3;
        let l: Vec<f64> = (0..nx * ny).map(|c| if solid(c) { 0.0 } else { l0[c] }).collect();
        let mk = Marker { l: &l, nx, ny, solid };
        let (k, m) = mk.curvature(1.0);
        for i in 0..nx {
            let c = 3 * nx + i;
            if mk.interfacial(c) {
                eprintln!("maille ({i}, 3) contre le plancher : κ R = {:.4} ({:?})", k[c] * r, m[c]);
                assert!((k[c] * r - 1.0).abs() < 0.05, "κ R = {} contre le plancher", k[c] * r);
            }
        }
    }
}
