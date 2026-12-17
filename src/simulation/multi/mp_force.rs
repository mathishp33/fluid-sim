//! Forces sur les faces : gravité, viscosité (tenseur symétrique complet, μ variable), tension de surface (CSF équilibrée,
//! courbure par fonctions de hauteur). Toutes sont des ACCÉLÉRATIONS de face (m/s²) ; la pression utilise le même ρ_f
//! que ces forces, donc l'hydrostatique est équilibrée exactement au niveau discret.

use super::multiphase::{Bc, MultiphaseSim, SyncPtr};

/// Moyenne harmonique de viscosités (0 si l'une est nulle : pas de cisaillement transmis à travers une maille sans viscosité)
pub(crate) fn harmonic_mean(v: &[f64]) -> f64 {
    if v.iter().any(|&x| !(x > 0.0)) {
        return 0.0;
    }
    v.len() as f64 / v.iter().map(|&x| 1.0 / x).sum::<f64>()
}

/// Paroi adhérente à un nœud du maillage, vue du fluide : sol (le fluide au-dessus), plafond, paroi à gauche, paroi à droite.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum WallSide {
    Floor,
    Ceiling,
    Left,
    Right,
}

impl MultiphaseSim {
    /// Fraction volumique totale de liquide ℓ (marqueur de l'interface liquide/gaz)
    fn liquid_marker(&self) -> Vec<f64> {
        let n = self.nx * self.ny;
        let liq = self.liquid_phases();
        super::mp_par::collect(n, super::mp_par::MIN_LIGHT, |c| {
            if self.is_solid(c) { 0.0 } else { liq.iter().map(|&k| self.alpha[k][c]).sum::<f64>().clamp(0.0, 1.0) }
        })
    }

    /// Courbure κ = ∇·n_sortant (1/m) des mailles interfaciales, NaN ailleurs : fonctions de hauteur avec contrôles de cohérence,
    /// repli parabolique et hauteurs fantômes aux parois (`mp_curvature.rs`)
    pub(crate) fn curvature_field(&self, l: &[f64]) -> Vec<f64> {
        let mk = super::mp_curvature::Marker { l, nx: self.nx, ny: self.ny, solid: |c: usize| self.is_solid(c) };
        mk.curvature(self.dx).0
    }

    /// Force capillaire par unité de volume σ κ ∇ℓ aux faces u et v (N/m³ ; CSF équilibrée, courbure par fonctions de hauteur),
    /// évaluée sur l'état TRANSPORTÉ, juste avant la projection, et divisée par la même masse volumique de face qu'elle
    /// (`apply_face_force`). Deux raisons (AUDIT.md B2) :
    /// - σ κ ∇ℓ et ∇p sont divisés par le même ρ_f et placés sur la même interface : condition de l'équilibre discret d'une
    ///   interface au repos (« balanced force », Francois et al. 2006) ;
    /// - l'interface avance avec uⁿ ; une force tirée de xⁿ ferait un Euler explicite du couple (x, u), xⁿ⁺¹ = xⁿ + dt uⁿ,
    ///   uⁿ⁺¹ = uⁿ + dt F(xⁿ), qui amplifie chaque onde capillaire de √(1 + ω² dt²) par pas : les courants parasites d'une goutte au
    ///   repos croissaient sans fin (×4.5 en 0.2 s à R = 8 mailles). Tirée de xⁿ⁺¹, c'est un Euler symplectique, neutre tant que
    ///   ω dt < 2 — la borne capillaire du pas (Brackbill et al. 1992).
    ///
    /// Tensions entre liquides (`Registry::interfacial`), dès que deux groupes de liquides dont la paire a une tension sont
    /// présents : décomposition de chaque tension de paire en coefficients par milieu, σ_GH = s_G + s_H (G, H : groupes de liquides
    /// ou le gaz g), et force Σ_M s_M κ_M ∇α_M, chaque terme une CSF équilibrée sur le marqueur α_M de son milieu, sa courbure par
    /// fonctions de hauteur (Smith, Solis et Chopp 2002 ; Kim 2005). Le terme du gaz est porté par le marqueur liquide ℓ = 1 − α_g
    /// (κ et ∇ changent de signe tous deux). À une interface G | H ne restent que s_G + s_H = σ_GH ; exacte pour trois milieux
    /// (gaz et deux liquides : la ligne triple suit le triangle de Neumann), moindres carrés au-delà. Un seul liquide : la force
    /// ci-dessus, inchangée (s_g + s_G = σ_G). Un coefficient peut être négatif (huile qui s'étale sur l'eau) : seules les sommes
    /// par paire sont des tensions.
    pub(crate) fn capillary_force(&self) -> (Vec<f64>, Vec<f64>) {
        use super::mp_par::{collect, MIN_LIGHT};
        let (nx, ny) = (self.nx, self.ny);
        let l = self.liquid_marker();
        let kap = self.curvature_field(&l);
        let liq = self.liquid_phases();
        let Some((s_g, media)) = self.interfacial_split() else {
            let sigma_c: Vec<f64> = collect(nx * ny, MIN_LIGHT, |c| {
                let ell: f64 = liq.iter().map(|&k| self.alpha[k][c]).sum();
                if ell < 1e-12 { 0.0 } else { liq.iter().map(|&k| self.alpha[k][c] * self.reg.phases[k].sigma).sum::<f64>() / ell }
            });
            return self.csf_faces(&l, &kap, &|c| sigma_c[c]);
        };
        let (mut fx, mut fy) = self.csf_faces(&l, &kap, &|_| s_g);
        for (members, s) in media {
            if s == 0.0 {
                continue;
            }
            let m: Vec<f64> = collect(nx * ny, MIN_LIGHT, |c| {
                if self.is_solid(c) { 0.0 } else { members.iter().map(|&k| self.alpha[k][c]).sum::<f64>().clamp(0.0, 1.0) }
            });
            let km = self.curvature_field(&m);
            let (gx, gy) = self.csf_faces(&m, &km, &|_| s);
            fx.iter_mut().zip(&gx).for_each(|(a, b)| *a += b);
            fy.iter_mut().zip(&gy).for_each(|(a, b)| *a += b);
        }
        (fx, fy)
    }

    /// Décomposition des tensions de paire (voir `capillary_force`) : (s_g, [(liquides du groupe G, s_G)]) pour les groupes de
    /// liquides présents ; None sans tension entre deux liquides présents (la force n'a alors que le terme liquide–gaz). σ_Gg :
    /// moyenne des tensions superficielles des liquides du groupe, pondérée par leurs masses ; σ_GH : la tension donnée pour une paire
    /// de leurs liquides, sinon 0 (pas de tension entre eux, comme sans cette décomposition).
    fn interfacial_split(&self) -> Option<(f64, Vec<(Vec<usize>, f64)>)> {
        if self.reg.interfacial.is_empty() {
            return None;
        }
        let present = |k: usize| self.mass[k].iter().any(|&m| m > 1e-9);
        let mut media: Vec<(Vec<usize>, f64)> = vec![]; // (liquides du groupe, σ_Gg)
        for g in &self.groups {
            let members: Vec<usize> = g.iter().copied().filter(|&k| self.reg.phases[k].kind == super::phases::PhaseKind::Liquid).collect();
            if members.is_empty() || !members.iter().any(|&k| present(k)) {
                continue;
            }
            let mass: Vec<f64> = members.iter().map(|&k| self.mass[k].iter().map(|m| m.max(0.0)).sum::<f64>()).collect();
            let mt: f64 = mass.iter().sum::<f64>().max(1e-300);
            let sg = members.iter().zip(&mass).map(|(&k, m)| self.reg.phases[k].sigma * m).sum::<f64>() / mt;
            media.push((members, sg));
        }
        let n = media.len();
        let pair = |a: &[usize], b: &[usize]| -> Option<f64> {
            self.reg.interfacial.iter().find(|&&(x, y, _)| (a.contains(&x) && b.contains(&y)) || (a.contains(&y) && b.contains(&x))).map(|q| q.2)
        };
        let mut rows: Vec<(Vec<f64>, f64)> = vec![];
        let mut any = false;
        for i in 0..n {
            let mut r = vec![0.0; n + 1];
            r[0] = 1.0;
            r[i + 1] = 1.0;
            rows.push((r, media[i].1));
            for j in i + 1..n {
                let s = pair(&media[i].0, &media[j].0);
                any |= s.is_some();
                let mut r = vec![0.0; n + 1];
                r[i + 1] = 1.0;
                r[j + 1] = 1.0;
                rows.push((r, s.unwrap_or(0.0)));
            }
        }
        if !any {
            return None;
        }
        // moindres carrés : équations normales (n + 1 inconnues, quelques-unes), élimination de Gauss avec pivot partiel
        let m = n + 1;
        let mut a = vec![vec![0.0; m + 1]; m];
        for (r, b) in &rows {
            for p in 0..m {
                for q in 0..m {
                    a[p][q] += r[p] * r[q];
                }
                a[p][m] += r[p] * b;
            }
        }
        for col in 0..m {
            let piv = (col..m).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs())).unwrap();
            a.swap(col, piv);
            let d = a[col][col];
            if d.abs() < 1e-300 {
                return None;
            }
            for row in 0..m {
                if row != col {
                    let f = a[row][col] / d;
                    for q in col..=m {
                        a[row][q] -= f * a[col][q];
                    }
                }
            }
        }
        let s: Vec<f64> = (0..m).map(|p| a[p][m] / a[p][p]).collect();
        Some((s[0], media.into_iter().enumerate().map(|(i, (mem, _))| (mem, s[i + 1])).collect()))
    }

    /// Force capillaire CSF équilibrée σ κ ∇m aux faces u et v d'un marqueur m (N/m³), κ sa courbure, σ(c) par maille
    fn csf_faces(&self, l: &[f64], kap: &[f64], sigma: &(dyn Fn(usize) -> f64 + Sync)) -> (Vec<f64>, Vec<f64>) {
        use super::mp_par::{collect, MIN_LIGHT};
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        let face = |a: usize, b: usize| -> f64 {
            let (wa, wb) = (l[a] * (1.0 - l[a]), l[b] * (1.0 - l[b]));
            let (ka, kb) = (if kap[a].is_nan() { 0.0 } else { kap[a] }, if kap[b].is_nan() { 0.0 } else { kap[b] });
            let w = wa + wb;
            if w < 1e-12 {
                return 0.0;
            }
            let kf = (ka * wa + kb * wb) / w;
            let sg = (sigma(a) * wa + sigma(b) * wb) / w;
            sg * kf * (l[b] - l[a]) / dx
        };
        let fx = collect((nx + 1) * ny, MIN_LIGHT, |f| {
            let (i, j) = (f % (nx + 1), f / (nx + 1));
            if i == 0 || i == nx {
                return 0.0;
            }
            let (a, b) = (self.idx(i - 1, j), self.idx(i, j));
            if !self.is_solid(a) && !self.is_solid(b) { face(a, b) } else { 0.0 }
        });
        let fy = collect(nx * (ny + 1), MIN_LIGHT, |f| {
            let (i, j) = (f % nx, f / nx);
            if j == 0 || j == ny {
                return 0.0;
            }
            let (a, b) = (self.idx(i, j - 1), self.idx(i, j));
            if !self.is_solid(a) && !self.is_solid(b) { face(a, b) } else { 0.0 }
        });
        (fx, fy)
    }

    /// Décalage du potentiel de pesanteur à l'interface liquide–gaz de chaque maille, ψ_c = g·(x_s − x_c) (J/kg) : x_s milieu du
    /// segment PLIC du marqueur liquide ℓ (normale MYC, comme le transport), x_c centre de la maille. NaN hors des mailles
    /// d'interface : 0 < ℓ < 1 sans grains (dans un lit de grains, ℓ est la fraction des pores, pas une interface). None : pas de
    /// pesanteur, ou aucune maille d'interface. Sert à la force `interface_gravity_force` et à la pression initiale (`finalize_init`).
    pub(crate) fn interface_potential_offsets(&self) -> Option<Vec<f64>> {
        use super::mp_par::{collect, MIN_LIGHT};
        let g = self.gravity;
        if g == [0.0, 0.0] || self.liquid_phases().is_empty() {
            return None;
        }
        let grains: Vec<usize> = (0..self.reg.phases.len()).filter(|&k| self.reg.phases[k].is_granular()).collect();
        let (nx, dx) = (self.nx, self.dx);
        let l = self.liquid_marker();
        let psi: Vec<f64> = collect(nx * self.ny, MIN_LIGHT, |c| {
            let a = l[c];
            if self.is_solid(c) || !(a > 1e-6 && a < 1.0 - 1e-6) || grains.iter().any(|&k| self.alpha[k][c] > 0.0) {
                return f64::NAN;
            }
            let (gx, gy) = self.myc_grad(&l, c % nx, c / nx);
            match super::mp_curvature::segment(&super::vof::Plic::new(a, gx, gy)) {
                Some(((sx, sy), _)) => (g[0] * (sx - 0.5) + g[1] * (sy - 0.5)) * dx,
                None => f64::NAN,
            }
        });
        if psi.iter().all(|v| v.is_nan()) {
            None
        } else {
            Some(psi)
        }
    }

    /// Écart φ_f − φ̃_f du potentiel de pesanteur φ = g·x entre le centre de la face (a | b) et l'interface : moyenne des mailles
    /// d'interface parmi a et b (`interface_potential_offsets`), 0 sans interface. `half` = g·(x_f − x_a) = ½ g·e dx, e de a vers b.
    pub(crate) fn interface_potential_gap(psi: &[f64], a: usize, b: usize, half: f64) -> f64 {
        match (psi[a].is_nan(), psi[b].is_nan()) {
            (false, false) => -0.5 * (psi[a] + psi[b]),
            (false, true) => half - psi[a],
            (true, false) => -half - psi[b],
            (true, true) => 0.0,
        }
    }

    /// Pesanteur aux interfaces liquide–gaz (AUDIT.md N3) : force par unité de volume (N/m³) des faces u et v, ajoutée à ρ_f g.
    /// ρ g = ∇(ρ φ) − φ ∇ρ, φ = g·x. La pesanteur des faces, ρ_f g = [ρ_b φ_b − ρ_a φ_a − φ_f (ρ_b − ρ_a)] / dx, discrétise cette
    /// identité avec φ pris au centre de la face dans φ ∇ρ ; à une interface, le saut de ρ est sur le segment PLIC, et φ doit y être
    /// pris : la force corrigée est ρ_f g + (φ_f − φ̃_f)(ρ_b − ρ_a)/dx, φ̃_f le potentiel au milieu du segment. Pourquoi : dans la
    /// rangée d'une interface inclinée de pente s, la face horizontale entre deux mailles remplies à ā reçoit la différence de
    /// pression hydrostatique de leurs colonnes, ½ ρ_l g s dx, quel que soit ā, mais n'a que la masse ρ_l ā dx² : accélération
    /// g s / (2 ā) au lieu de g s. Corrigée, elle vaut exactement g s (calcul par colonnes, gaz de masse négligeable). C'est la
    /// pesanteur « réduite » de Wroniszewski et al. (2014) et de Popinet (Basilisk, reduced.h), gardée ici sur la pression
    /// totale. Propriétés : sans interface, force inchangée ; interface plane au repos, équilibre discret exact (la force reste,
    /// colonne par colonne, une différence de potentiel, et ρ ne change pas le long d'une rangée) ; évaluée sur l'état transporté
    /// et divisée par la masse volumique de face de la projection (`apply_face_force`), comme la tension de surface.
    pub(crate) fn interface_gravity_force(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        use super::mp_par::{collect, MIN_LIGHT};
        let psi = self.interface_potential_offsets()?;
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        let g = self.gravity;
        let rho = &self.rho_mix;
        let fx = collect((nx + 1) * ny, MIN_LIGHT, |f| {
            let (i, j) = (f % (nx + 1), f / (nx + 1));
            if i == 0 || i == nx {
                return 0.0;
            }
            let (a, b) = (self.idx(i - 1, j), self.idx(i, j));
            if self.is_solid(a) || self.is_solid(b) {
                return 0.0;
            }
            Self::interface_potential_gap(&psi, a, b, 0.5 * g[0] * dx) * (rho[b] - rho[a]) / dx
        });
        let fy = collect(nx * (ny + 1), MIN_LIGHT, |f| {
            let (i, j) = (f % nx, f / nx);
            if j == 0 || j == ny {
                return 0.0;
            }
            let (a, b) = (self.idx(i, j - 1), self.idx(i, j));
            if self.is_solid(a) || self.is_solid(b) {
                return 0.0;
            }
            Self::interface_potential_gap(&psi, a, b, 0.5 * g[1] * dx) * (rho[b] - rho[a]) / dx
        });
        Some((fx, fy))
    }

    /// Ajoute dt · f / ρ_f aux vitesses de face prédites (f force par unité de volume, ρ_f masse volumique de face de l'état courant)
    pub(crate) fn apply_face_force(&self, dt: f64, fx: &[f64], fy: &[f64], us: &mut [f64], vs: &mut [f64]) {
        use super::mp_par::{for_rows, MIN_LIGHT};
        let (nx, ny) = (self.nx, self.ny);
        let (up, vp) = (SyncPtr(us.as_mut_ptr()), SyncPtr(vs.as_mut_ptr()));
        for_rows(ny, nx + 1, MIN_LIGHT, |j| {
            for i in 1..nx {
                let f = j * (nx + 1) + i;
                if fx[f] != 0.0 {
                    // SAFETY : la face f n'est écrite que par sa ligne
                    unsafe { *up.at(f) += dt * fx[f] / self.face_rho_x(i, j) }
                }
            }
        });
        for_rows(ny + 1, nx, MIN_LIGHT, |j| {
            if j == 0 || j == ny {
                return;
            }
            for i in 0..nx {
                let f = j * nx + i;
                if fy[f] != 0.0 {
                    // SAFETY : la face f n'est écrite que par sa ligne
                    unsafe { *vp.at(f) += dt * fy[f] / self.face_rho_y(i, j) }
                }
            }
        });
    }

    /// Vitesse tangentielle de la paroi adhérente du côté `side` (0 gauche, 1 droite, 2 bas, 3 haut) : un mur (`Bc::Wall`) sans
    /// entrée, déclaré adhérent (`no_slip`) ; None : glissement libre (ou bord ouvert, entrée)
    pub(crate) fn wall_slide(&self, side: usize) -> Option<f64> {
        match (self.bc[side], &self.inlet[side], self.no_slip[side]) {
            (Bc::Wall, None, Some(v)) => Some(v),
            _ => None,
        }
    }

    /// Une cellule solide au moins a-t-elle une surface adhérente ?
    pub(crate) fn has_adhering_solids(&self) -> bool {
        self.solid_surface.iter().zip(&self.solid).any(|(s, &k)| k >= 0 && s.is_some())
    }

    /// Paroi adhérente au nœud (i, j) : son genre vu du fluide et sa vitesse tangentielle (vx pour un sol ou un plafond, vy pour une
    /// paroi à gauche ou à droite). Bords du domaine (le long d'un bord, sans les coins) : la paroi du côté, si elle est adhérente
    /// (`wall_slide`) ; nœud intérieur : deux mailles solides alignées, toutes deux à surface adhérente (`solid_surface`, vitesse : la
    /// moyenne des deux), les deux autres non solides. None ailleurs (glissement libre ; coin d'un solide).
    pub(crate) fn wall_node(&self, i: usize, j: usize) -> Option<(WallSide, f64)> {
        let (nx, ny) = (self.nx, self.ny);
        if i == 0 || j == 0 || i == nx || j == ny {
            if (j == 0 || j == ny) && i >= 1 && i < nx {
                let side = if j == 0 { WallSide::Floor } else { WallSide::Ceiling };
                return self.wall_slide(if j == 0 { 2 } else { 3 }).map(|v| (side, v));
            }
            if (i == 0 || i == nx) && j >= 1 && j < ny {
                let side = if i == 0 { WallSide::Left } else { WallSide::Right };
                return self.wall_slide(if i == 0 { 0 } else { 1 }).map(|v| (side, v));
            }
            return None;
        }
        // mailles SO, SE, NO, NE du nœud
        let cs = [self.idx(i - 1, j - 1), self.idx(i, j - 1), self.idx(i - 1, j), self.idx(i, j)];
        let (side, a, b, k) = match cs.map(|c| self.is_solid(c)) {
            [true, true, false, false] => (WallSide::Floor, cs[0], cs[1], 0),
            [false, false, true, true] => (WallSide::Ceiling, cs[2], cs[3], 0),
            [true, false, true, false] => (WallSide::Left, cs[0], cs[2], 1),
            [false, true, false, true] => (WallSide::Right, cs[1], cs[3], 1),
            _ => return None,
        };
        let (sa, sb) = (self.solid_surface[a]?, self.solid_surface[b]?);
        Some((side, 0.5 * (sa[k] + sb[k])))
    }

    /// Vitesse de la paroi adhérente au nœud (i, j) (bord du domaine ou surface d'un solide, voir `wall_node`) ; None ailleurs
    pub(crate) fn wall_node_vel(&self, i: usize, j: usize) -> Option<f64> {
        self.wall_node(i, j).map(|(_, v)| v)
    }

    /// Contrainte de cisaillement τxy au nœud (i, j) contre une paroi adhérente (bord du domaine ou surface d'un solide) :
    /// non-glissement à la vitesse U de la paroi, la face voisine étant à une demi-maille — τxy = 2 μ (u − U) / dx contre un sol (u la
    /// face au-dessus du nœud), 2 μ (U − u) / dx contre un plafond, 2 μ (v − U) / dx contre une paroi à gauche, 2 μ (U − v) / dx à
    /// droite (la vitesse normale d'une paroi est nulle tout du long : ∂v/∂x = 0 le long d'un sol). μ moyenne des deux mailles fluides
    /// du nœud, plafonnée comme à un nœud intérieur si `cap_dt`. None : pas une paroi adhérente, ou une des deux mailles du bord est
    /// solide (glissement libre, comme avant).
    pub(crate) fn wall_node_txy(&self, i: usize, j: usize, mu: &[f64], u: &[f64], v: &[f64], cap_dt: Option<f64>) -> Option<f64> {
        self.wall_node_shear(i, j, mu, u, v, cap_dt).map(|s| s.tau)
    }

    /// `wall_node_txy` avec la viscosité μ employée et les mailles fluides du nœud (dissipation, AUDIT.md D4)
    pub(crate) fn wall_node_shear(&self, i: usize, j: usize, mu: &[f64], u: &[f64], v: &[f64], cap_dt: Option<f64>) -> Option<NodeShear> {
        let (nx, dx) = (self.nx, self.dx);
        let (side, uw) = self.wall_node(i, j)?;
        let (a, b, d) = match side {
            WallSide::Floor => (self.idx(i - 1, j), self.idx(i, j), u[j * (nx + 1) + i] - uw),
            WallSide::Ceiling => (self.idx(i - 1, j - 1), self.idx(i, j - 1), uw - u[(j - 1) * (nx + 1) + i]),
            WallSide::Left => (self.idx(i, j - 1), self.idx(i, j), v[j * nx + i] - uw),
            WallSide::Right => (self.idx(i - 1, j - 1), self.idx(i - 1, j), uw - v[j * nx + i - 1]),
        };
        if self.is_solid(a) || self.is_solid(b) {
            return None;
        }
        let m = 0.5 * (mu[a] + mu[b]);
        let m = match cap_dt {
            Some(dt) => m.min(self.explicit_node_mu_cap([a, b, a, b], dt)),
            None => m,
        };
        // (la paroi est au nœud, la face voisine à une demi-maille : la couche cisaillée n'occupe que la moitié de l'aire du nœud)
        Some(NodeShear { tau: 2.0 * m * d / dx, mu: m, cells: [a, b, b], n: 2, area: 0.5 })
    }

    /// Contrainte de cisaillement τxy au nœud intérieur (i, j) qui touche UNE seule maille solide, à surface adhérente (coin saillant
    /// du solide, les trois autres mailles fluides) : le schéma intérieur μ (∂u/∂y + ∂v/∂x), les deux faces de la maille solide qui
    /// touchent le nœud prenant la vitesse de sa surface — elles sont sur sa surface, où le fluide colle (glissement libre : 0, et
    /// la face fermée n'y entre pas). Le long d'un bord oblique en escalier, presque tous les nœuds sont des coins. μ moyenne des
    /// trois mailles fluides, plafonnée si `cap_dt`. None : pas un tel coin.
    /// Rend aussi la viscosité μ employée et les trois mailles fluides du nœud (dissipation, AUDIT.md D4).
    pub(crate) fn corner_node_shear(&self, i: usize, j: usize, mu: &[f64], u: &[f64], v: &[f64], cap_dt: Option<f64>) -> Option<NodeShear> {
        let (nx, dx) = (self.nx, self.dx);
        let (q, w) = self.corner_node(i, j)?;
        // mailles SO, SE, NO, NE ; faces u en dessous et au-dessus du nœud, v à sa gauche et à sa droite
        let cs = [self.idx(i - 1, j - 1), self.idx(i, j - 1), self.idx(i - 1, j), self.idx(i, j)];
        let (mut ub, mut ua, mut vl, mut vr) = (u[(j - 1) * (nx + 1) + i], u[j * (nx + 1) + i], v[j * nx + i - 1], v[j * nx + i]);
        match q {
            0 => (ub, vl) = (w[0], w[1]),
            1 => (ub, vr) = (w[0], w[1]),
            2 => (ua, vl) = (w[0], w[1]),
            _ => (ua, vr) = (w[0], w[1]),
        }
        let fl: Vec<usize> = (0..4).filter(|&k| k != q).map(|k| cs[k]).collect();
        let m = fl.iter().map(|&c| mu[c]).sum::<f64>() / 3.0;
        let m = match cap_dt {
            Some(dt) => m.min(self.explicit_node_mu_cap([fl[0], fl[1], fl[2], fl[0]], dt)),
            None => m,
        };
        Some(NodeShear { tau: m * ((ua - ub) / dx + (vr - vl) / dx), mu: m, cells: [fl[0], fl[1], fl[2]], n: 3, area: 1.0 })
    }

    /// Coin saillant d'un solide adhérent au nœud intérieur (i, j) : une seule de ses quatre mailles est solide, à surface adhérente,
    /// les trois autres ni solides ni grilles — (place de la maille solide autour du nœud : 0 SO, 1 SE, 2 NO, 3 NE ; vitesse de sa
    /// surface)
    pub(crate) fn corner_node(&self, i: usize, j: usize) -> Option<(usize, [f64; 2])> {
        if i == 0 || j == 0 || i >= self.nx || j >= self.ny {
            return None;
        }
        let cs = [self.idx(i - 1, j - 1), self.idx(i, j - 1), self.idx(i - 1, j), self.idx(i, j)];
        let solid = cs.map(|c| self.is_solid(c));
        if solid.iter().filter(|&&s| s).count() != 1 {
            return None;
        }
        let q = solid.iter().position(|&s| s).unwrap();
        if (0..4).any(|k| k != q && self.is_grille(cs[k])) {
            return None;
        }
        Some((q, self.solid_surface[cs[q]]?))
    }

    /// Cisaillement au nœud intérieur (i, j) contre la surface adhérente d'un solide : paroi droite (`wall_node_txy`) ou coin saillant
    /// (`corner_node_shear`)
    pub(crate) fn solid_node_txy(&self, i: usize, j: usize, mu: &[f64], u: &[f64], v: &[f64], cap_dt: Option<f64>) -> Option<f64> {
        self.solid_node_shear(i, j, mu, u, v, cap_dt).map(|s| s.tau)
    }

    /// `solid_node_txy` avec la viscosité employée et les mailles fluides du nœud
    pub(crate) fn solid_node_shear(&self, i: usize, j: usize, mu: &[f64], u: &[f64], v: &[f64], cap_dt: Option<f64>) -> Option<NodeShear> {
        if i == 0 || j == 0 || i >= self.nx || j >= self.ny {
            return None;
        }
        self.wall_node_shear(i, j, mu, u, v, cap_dt).or_else(|| self.corner_node_shear(i, j, mu, u, v, cap_dt))
    }

    /// Ajoute dt × (gravité + viscosité + tension de surface) aux champs de face us, vs. Les champs ρ, μ, α sont ceux du début de pas.
    /// Renvoie la dissipation visqueuse explicite Φ = τ : D (W/m³) de chaque maille, calculée avec les contraintes mêmes des forces
    /// (vide sans viscosité) : à rendre à l'énergie interne (`add_viscous_heat`, AUDIT.md D4).
    pub(crate) fn add_forces(&self, dt: f64, us: &mut [f64], vs: &mut [f64]) -> Vec<f64> {
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        // gravité
        for f in us.iter_mut() {
            *f += dt * self.gravity[0];
        }
        for f in vs.iter_mut() {
            *f += dt * self.gravity[1];
        }
        // accélérateurs et couches éponges (cellules spéciales)
        self.add_accelerators(dt, us, vs);
        self.add_sponges(dt, us, vs);
        // (tension de surface : `capillary_force`, appliquée juste avant la projection par `apply_face_force`)
        // viscosité : ∇·[μ(∇u + ∇uᵀ) − ⅔ μ (∇·u) I] / ρ_f  (parois : glissement libre, sauf les parois adhérentes des bords) ; au-delà
        // de la borne explicite VISC_EXPLICIT ρ dx²/dt, le reste de μ est implicite (`apply_implicit_viscosity`)
        if self.viscous {
            use super::mp_par::{collect, for_rows, MIN_LIGHT};
            use super::multiphase::SyncPtr;
            let n = nx * ny;
            let mue: Vec<f64> = collect(n, MIN_LIGHT, |c| self.mu_cell[c].min(self.explicit_mu_cap(c, dt)));
            // corps en mouvement (mp_bodies.rs) : contraintes calculées sur la vitesse du MÉLANGE fluide + corps de chaque face,
            // u + (1 − A) V_corps — l'intérieur d'un corps qui bouge n'est pas un fluide au repos qui freinerait la couche entraînée
            let mixture = if self.has_moving_bodies() { Some(self.mixture_velocity()) } else { None };
            let (u, v) = match &mixture {
                Some((a, b)) => (a, b),
                None => (&self.u, &self.v),
            };
            let ui = |i: usize, j: usize| u[j * (nx + 1) + i];
            let vi = |i: usize, j: usize| v[j * nx + i];
            // Boucles parallèles par lignes (AUDIT.md P5) : chaque maille, nœud et face n'écrit qu'elle-même ; la part des nœuds dans Φ
            // est notée par nœud puis rassemblée maille par maille dans l'ordre de l'ancienne boucle séquentielle — résultat identique
            // au bit près quel que soit le nombre de fils
            // τxx, τyy aux centres : 2 μ ∂u/∂x − ⅔ μ ∇·u (tenseur de Stokes, viscosité de volume nulle ; un écoulement plan d'un fluide 3D
            // garde le facteur ⅔). Le terme de dilatation ne compte que là où ∇·u ≠ 0 (flammes, ébullition, gaz comprimé) ; il abaisse le
            // rayon spectral de l'opérateur (mode longitudinal : 4/3 μ au lieu de 2 μ), la borne explicite reste valable (AUDIT.md B3)
            let mut txx = vec![0.0; n];
            let mut tyy = vec![0.0; n];
            // dissipation Φ = τ : D (AUDIT.md D4). Maille : τxx ex + τyy ey = (4/3) μ (ex² − ex ey + ey²) ≥ 0. Nœud : τxy γ ≥ 0. Par
            // sommation par parties, Σ Φ dx² est exactement la puissance que ces contraintes retirent aux faces, plus celle des parois
            // mobiles : la chaleur rendue est l'énergie cinétique perdue par la viscosité, au premier ordre en dt
            let mut phi = vec![0.0; n];
            {
                let (xp, yp, pp) = (SyncPtr(txx.as_mut_ptr()), SyncPtr(tyy.as_mut_ptr()), SyncPtr(phi.as_mut_ptr()));
                let mue = &mue;
                for_rows(ny, nx, MIN_LIGHT, |j| {
                    for i in 0..nx {
                        let c = j * nx + i;
                        let (ex, ey) = ((ui(i + 1, j) - ui(i, j)) / dx, (vi(i, j + 1) - vi(i, j)) / dx);
                        let dil = 2.0 / 3.0 * mue[c] * (ex + ey);
                        let (tx, ty) = (2.0 * mue[c] * ex - dil, 2.0 * mue[c] * ey - dil);
                        // SAFETY : la maille c n'est écrite que par sa ligne
                        unsafe {
                            *xp.at(c) = tx;
                            *yp.at(c) = ty;
                            if !self.is_solid(c) {
                                *pp.at(c) += tx * ex + ty * ey;
                            }
                        }
                    }
                });
            }
            // part d'un nœud : contre une paroi ou à un coin, à parts égales entre ses mailles fluides, sur l'aire qu'il cisaille
            let share = |phi: &mut [f64], s: &NodeShear| {
                if s.mu > 0.0 {
                    let e = s.area * s.tau * s.tau / s.mu / s.n as f64;
                    for &c in &s.cells[..s.n] {
                        phi[c] += e;
                    }
                }
            };
            // τxy aux nœuds (i, j) : 0 ≤ i ≤ nx, 0 ≤ j ≤ ny ; nul sur les bords et contre les solides (glissement libre), sauf contre une
            // paroi adhérente (bords `no_slip`, surfaces `solid_surface`)
            let mut txy = vec![0.0; (nx + 1) * (ny + 1)];
            let solid_walls = self.has_adhering_solids();
            // part de chaque nœud intérieur dans Φ de ses mailles [(i − 1, j − 1), (i, j − 1), (i − 1, j), (i, j)] ; bit k : part posée
            let nn = (nx + 1) * (ny + 1);
            let mut npart = vec![[0.0f64; 4]; nn];
            let mut nmask = vec![0u8; nn];
            {
                let (tp, qp, mp) = (SyncPtr(txy.as_mut_ptr()), SyncPtr(npart.as_mut_ptr()), SyncPtr(nmask.as_mut_ptr()));
                let mue = &mue;
                for_rows(ny, nx + 1, MIN_LIGHT, |j| {
                    if j == 0 {
                        return;
                    }
                    for i in 1..nx {
                        let node = j * (nx + 1) + i;
                        let cs = [self.idx(i - 1, j - 1), self.idx(i, j - 1), self.idx(i - 1, j), self.idx(i, j)];
                        // SAFETY (tout le bloc) : le nœud (i, j) n'est écrit que par sa ligne
                        unsafe {
                            if cs.iter().any(|&c| self.is_solid(c)) {
                                if solid_walls {
                                    if let Some(s) = self.solid_node_shear(i, j, mue, u, v, Some(dt)) {
                                        *tp.at(node) = s.tau;
                                        if s.mu > 0.0 {
                                            let e = s.area * s.tau * s.tau / s.mu / s.n as f64;
                                            for &c in &s.cells[..s.n] {
                                                // (mailles fluides du nœud, distinctes)
                                                let k = cs.iter().position(|&x| x == c).expect("maille du nœud");
                                                debug_assert!(*mp.at(node) & (1 << k) == 0);
                                                (*qp.at(node))[k] = e;
                                                *mp.at(node) |= 1 << k;
                                            }
                                        }
                                    }
                                }
                                continue;
                            }
                            // moyenne HARMONIQUE des viscosités des quatre mailles : τxy cisaille à travers une interface (couches en série,
                            // continuité de la contrainte) ; l'arithmétique faisait entraîner l'air par l'eau comme s'il était 28 fois plus
                            // visqueux (AUDIT.md B3). Viscosités totales, partagées au nœud entre explicite (ici) et implicite
                            // (`implicit_node_mu`)
                            let mu = harmonic_mean(&cs.map(|c| self.mu_cell[c])).min(self.explicit_node_mu_cap(cs, dt));
                            let gam = (ui(i, j) - ui(i, j - 1)) / dx + (vi(i, j) - vi(i - 1, j)) / dx;
                            *tp.at(node) = mu * gam;
                            // dissipation du nœud μ γ², partagée au prorata de 1/μ des mailles : couches en série (moyenne harmonique), à
                            // contrainte continue c'est la maille la moins visqueuse qui se déforme et dissipe le plus
                            if mu > 0.0 {
                                let inv: f64 = cs.iter().map(|&c| 1.0 / self.mu_cell[c]).sum();
                                for (k, &c) in cs.iter().enumerate() {
                                    (*qp.at(node))[k] = mu * gam * gam / (self.mu_cell[c] * inv);
                                }
                                *mp.at(node) = 0b1111;
                            }
                        }
                    }
                });
            }
            // part des nœuds intérieurs, rassemblée par maille dans l'ordre des nœuds de l'ancienne boucle : (i, j), (i + 1, j),
            // (i, j + 1), (i + 1, j + 1), dont la maille est la 4e, 3e, 2e et 1re
            {
                let pp = SyncPtr(phi.as_mut_ptr());
                let (npart, nmask) = (&npart, &nmask);
                for_rows(ny, nx, MIN_LIGHT, |j| {
                    for i in 0..nx {
                        let c = j * nx + i;
                        for (ni, nj, k) in [(i, j, 3usize), (i + 1, j, 2), (i, j + 1, 1), (i + 1, j + 1, 0)] {
                            if ni == 0 || nj == 0 || ni >= nx || nj >= ny {
                                continue;
                            }
                            let node = nj * (nx + 1) + ni;
                            if nmask[node] & (1 << k) != 0 {
                                // SAFETY : la maille c n'est écrite que par sa ligne
                                unsafe { *pp.at(c) += npart[node][k] }
                            }
                        }
                    }
                });
            }
            // parois adhérentes (bords du domaine) : frottement de la paroi sur la rangée de faces qui la longe
            if self.no_slip.iter().any(|s| s.is_some()) {
                let nodes = (0..=nx).flat_map(|i| [(i, 0), (i, ny)]).chain((1..ny).flat_map(|j| [(0, j), (nx, j)]));
                for (i, j) in nodes {
                    if let Some(s) = self.wall_node_shear(i, j, &mue, u, v, Some(dt)) {
                        txy[j * (nx + 1) + i] = s.tau;
                        share(&mut phi, &s);
                    }
                }
            }
            // bords ouverts : cisaillement de l'écoulement lui-même aux nœuds du bord, ∂u_t/∂n = 0 (composante tangentielle de la
            // condition « do-nothing », Heywood, Rannacher et Turek 1996) — τxy = μ ∂u/∂y le long d'un bord gauche ou droit, μ ∂v/∂x
            // en bas ou en haut, μ la moyenne harmonique des deux mailles partagée comme à un nœud intérieur (`implicit_node_mu`). Une
            // traction nulle (avant) poussait la rangée de faces du bord de ±τ/dx : Couette entre bouts ouverts, |v| à 16 % de U
            // (AUDIT.md N6).
            // Donnée de la frontière : son travail sort par le bord, sans dissipation dans le domaine
            if self.bc.iter().any(|b| matches!(b, Bc::Open { .. })) {
                let nodes = (1..nx).flat_map(|i| [(i, 0), (i, ny)]).chain((1..ny).flat_map(|j| [(0, j), (nx, j)]));
                for (i, j) in nodes {
                    if let Some((a, b, xs)) = self.open_node_cells(i, j) {
                        if self.is_solid(a) || self.is_solid(b) {
                            continue;
                        }
                        let mu = harmonic_mean(&[self.mu_cell[a], self.mu_cell[b]]).min(self.explicit_node_mu_cap([a, b, a, b], dt));
                        let gam = if xs { (ui(i, j) - ui(i, j - 1)) / dx } else { (vi(i, j) - vi(i - 1, j)) / dx };
                        txy[j * (nx + 1) + i] = mu * gam;
                    }
                }
            }
            {
                let (up, vp) = (SyncPtr(us.as_mut_ptr()), SyncPtr(vs.as_mut_ptr()));
                let (txx, tyy, txy) = (&txx, &tyy, &txy);
                for_rows(ny, nx, MIN_LIGHT, |j| {
                    for i in 1..nx {
                        let (a, b) = (self.idx(i - 1, j), self.idx(i, j));
                        if self.is_solid(a) || self.is_solid(b) {
                            continue;
                        }
                        let fx = (txx[b] - txx[a]) / dx + (txy[(j + 1) * (nx + 1) + i] - txy[j * (nx + 1) + i]) / dx;
                        // SAFETY : la face (i, j) n'est écrite que par sa ligne
                        unsafe { *up.at(j * (nx + 1) + i) += dt * fx / self.face_rho_x(i, j) }
                    }
                });
                for_rows(ny, nx, MIN_LIGHT, |j| {
                    if j == 0 {
                        return;
                    }
                    for i in 0..nx {
                        let (a, b) = (self.idx(i, j - 1), self.idx(i, j));
                        if self.is_solid(a) || self.is_solid(b) {
                            continue;
                        }
                        let fy = (tyy[b] - tyy[a]) / dx + (txy[j * (nx + 1) + i + 1] - txy[j * (nx + 1) + i]) / dx;
                        // SAFETY : la face (i, j) n'est écrite que par sa ligne
                        unsafe { *vp.at(j * nx + i) += dt * fy / self.face_rho_y(i, j) }
                    }
                });
            }
            return phi;
        }
        Vec::new()
    }

    /// Ajoute dt·Φ_c (J/m³, Φ ≥ 0 la dissipation visqueuse) à l'énergie de chaque maille fluide, partagée entre ses groupes au
    /// prorata de Σ α_k μ_k(T_g) de leurs phases (μ de la maille = Σ α_k μ_k : chaque phase subit le taux de déformation de la maille
    /// et dissipe μ_k |D|²) ; total compté dans `viscous_heat` (AUDIT.md D4). Maille couverte en partie par un corps rigide (part
    /// β) : Φ au prorata de sa part fluide, (1 − β) Φ — un mouvement rigide ne déforme pas (D = 0 dans le corps), et la vitesse
    /// d'une face presque fermée, que la projection ne retient qu'au facteur A de son ouverture, n'y est pas celle du fluide : sans ce
    /// facteur, une maille couverte à 1 − 6e-15 qui gardait 1.2e-6 kg/m³ d'air recevait 1.3e3 W/m³ (+340 K en un pas)
    pub(crate) fn add_viscous_heat(&mut self, phi: &[f64], dt: f64) {
        let n = self.nx * self.ny;
        if phi.len() != n {
            return;
        }
        let (np, ng) = (self.reg.phases.len(), self.groups.len());
        // chaleur de chaque maille répartie entre ses groupes, en parallèle : chaque maille ne lit et n'écrit qu'elle-même ; elle rend
        // la chaleur appliquée (0 : maille non chauffée), sommée ensuite dans l'ordre des mailles — résultat identique au bit près à
        // la boucle séquentielle d'avant
        let egw: Vec<SyncPtr<f64>> = self.eg.iter_mut().map(|a| SyncPtr(a.as_mut_ptr())).collect();
        let me = &*self;
        let applied: Vec<f64> = super::mp_par::collect(n, super::mp_par::MIN_HEAVY, |c| {
            let q = dt * phi[c] * (1.0 - me.body_frac.get(c).copied().unwrap_or(0.0)).clamp(0.0, 1.0);
            if !(q > 0.0) || me.is_solid(c) {
                return 0.0;
            }
            // (parts de la viscosité de mélange, `mix_viscosity` : une trace dispersée n'en prend pas toute la chaleur)
            let (mut ak, mut muk, mut wk) = ([0.0f64; super::phases::MAX_PHASES], [0.0f64; super::phases::MAX_PHASES], [0.0f64; super::phases::MAX_PHASES]);
            for k in 0..np {
                ak[k] = me.alpha[k][c];
                if ak[k] > 0.0 {
                    muk[k] = me.reg.phases[k].mu(me.tg[me.group_of[k]][c]);
                }
            }
            super::multiphase::mix_viscosity(&ak[..np], &muk[..np], &mut wk[..np]);
            let mut w = [0.0f64; super::phases::MAX_PHASES];
            let mut s = 0.0;
            for k in 0..np {
                w[me.group_of[k]] += wk[k];
                s += wk[k];
            }
            if !(s > 0.0) {
                return 0.0;
            }
            for g in 0..ng {
                if w[g] > 0.0 {
                    // SAFETY : la maille c n'est écrite que par cet appel
                    unsafe { *egw[g].at(c) += q * w[g] / s }
                }
            }
            q
        });
        let mut total = 0.0;
        let mut heated = Vec::new();
        for (c, &q) in applied.iter().enumerate() {
            if q > 0.0 {
                total += q;
                heated.push(c);
            }
        }
        self.viscous_heat += total * self.dx * self.dx;
        // températures des mailles chauffées (`cell_sync`), en parallèle : chaque maille ne lit et n'écrit qu'elle-même
        let e = SyncPtr(self.e.as_mut_ptr());
        let temp = SyncPtr(self.temp.as_mut_ptr());
        let egp: Vec<SyncPtr<f64>> = self.eg.iter_mut().map(|a| SyncPtr(a.as_mut_ptr())).collect();
        let tgp: Vec<SyncPtr<f64>> = self.tg.iter_mut().map(|a| SyncPtr(a.as_mut_ptr())).collect();
        let this = &*self;
        super::mp_par::for_ranges(heated.len(), super::mp_par::MIN_HEAVY, |lo, hi| {
            let mut egn = [0.0f64; super::phases::MAX_PHASES];
            let mut tgn = [0.0f64; super::phases::MAX_PHASES];
            for &c in &heated[lo..hi] {
                let (ec, tc) = this.sync_calc(c, &mut egn, &mut tgn, false);
                // SAFETY : chaque maille n'apparaît qu'une fois dans `heated`, et n'est écrite que par la tranche qui la contient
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

/// Cisaillement d'un nœud de paroi ou de coin : contrainte, viscosité employée, mailles fluides qui se partagent sa dissipation,
/// part de l'aire du nœud cisaillée (½ contre une paroi droite : la face voisine est à une demi-maille)
pub(crate) struct NodeShear {
    pub tau: f64,
    pub mu: f64,
    pub cells: [usize; 3],
    pub n: usize,
    pub area: f64,
}
