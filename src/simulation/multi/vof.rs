//! Géométrie PLIC 2D exacte : reconstruction d'un plan à partir de (α, normale) et aire de la phase dans un rectangle.
//! La phase occupe {x : nx·x + ny·y ≤ c} dans la cellule unité [0,1]² (la normale (nx,ny) pointe HORS de la phase).
//! Formules analytiques (Scardovelli & Zaleski 2000) : pas d'itération, exactes à l'arrondi près.

#[derive(Clone, Copy, Debug)]
pub struct Plic {
    pub nx: f64,
    pub ny: f64,
    pub c: f64,
}

/// Volume de {m1 x + m2 y ≤ a} dans [0,1]², avec m1 ≤ m2, m1 + m2 = 1.
fn vol_from_a(m1: f64, m2: f64, a: f64) -> f64 {
    if a <= 0.0 {
        0.0
    } else if a >= 1.0 {
        1.0
    } else if m1 < 1e-12 {
        a // plan horizontal : m2 = 1
    } else if a <= m1 {
        a * a / (2.0 * m1 * m2)
    } else if a <= m2 {
        (a - 0.5 * m1) / m2
    } else {
        1.0 - (1.0 - a) * (1.0 - a) / (2.0 * m1 * m2)
    }
}

/// Inverse : constante `a` du plan pour une fraction volumique donnée.
fn a_from_vol(m1: f64, m2: f64, v: f64) -> f64 {
    if v <= 0.0 {
        0.0
    } else if v >= 1.0 {
        1.0
    } else if m1 < 1e-12 {
        v
    } else if v <= 0.5 * m1 / m2 {
        (2.0 * m1 * m2 * v).sqrt()
    } else if v <= 1.0 - 0.5 * m1 / m2 {
        v * m2 + 0.5 * m1
    } else {
        1.0 - (2.0 * m1 * m2 * (1.0 - v)).sqrt()
    }
}

impl Plic {
    /// `alpha` fraction de la phase, `(gx, gy)` gradient de α (la normale sortante est −∇α).
    pub fn new(alpha: f64, gx: f64, gy: f64) -> Plic {
        let (mut nx, mut ny) = (-gx, -gy);
        let s = nx.abs() + ny.abs();
        if s < 1e-14 {
            nx = 0.0;
            ny = 1.0;
        } else {
            nx /= s;
            ny /= s;
        }
        let (ax, ay) = (nx.abs(), ny.abs());
        let a = a_from_vol(ax.min(ay), ax.max(ay), alpha);
        let neg = nx.min(0.0) + ny.min(0.0);
        Plic { nx, ny, c: a + neg }
    }

    /// Aire de la phase dans le rectangle [x0,x1]×[y0,y1] ⊂ [0,1]² : intégrale de la hauteur de la droite le long de l'axe de la plus
    /// petite composante de la normale (`band_area`, miroir de plic_area du GPU), exacte et stable à toute inclinaison (AUDIT.md A7).
    /// L'inclusion-exclusion des triangles Σ ± s²/(2 m_x m_y), employée avant, perdait ~ε/m de précision absolue quand une
    /// composante m de la normale est petite (5e-8 à m = 1e-9, sous le cas à part m < 1e-9, qui négligeait l'inclinaison).
    pub fn area(&self, x0: f64, x1: f64, y0: f64, y1: f64) -> f64 {
        let (mut x0, mut x1, mut y0, mut y1) = (x0, x1, y0, y1);
        let neg = self.nx.min(0.0) + self.ny.min(0.0);
        if self.nx < 0.0 {
            (x0, x1) = (1.0 - x1, 1.0 - x0);
        }
        if self.ny < 0.0 {
            (y0, y1) = (1.0 - y1, 1.0 - y0);
        }
        let a = self.c - neg;
        let (mx, my) = (self.nx.abs(), self.ny.abs());
        if mx <= my {
            band_area(a, mx, my, x0, x1, y0, y1)
        } else {
            band_area(a, my, mx, y0, y1, x0, x1)
        }
    }
}

/// Aire de {mu·u + mv·v ≤ a} ∩ [u0, u1] × [v0, v1], 0 ≤ mu ≤ mv : ∫ (clamp((a − mu u)/mv, v0, v1) − v0) du — hauteur pleine pour
/// u < l, nulle pour u > r, linéaire entre. L'aire est stationnaire en l et r (la hauteur y vaut v1 et v0) : leurs erreurs
/// d'arrondi, ~ε/mu, n'y entrent qu'au second ordre, ~ε²/mu ; le reste est sans annulation (mv ≥ ½ pour une normale unitaire en
/// norme 1). mu = 0 : interface parallèle à l'axe u, hauteur constante.
fn band_area(a: f64, mu: f64, mv: f64, u0: f64, u1: f64, v0: f64, v1: f64) -> f64 {
    if mu == 0.0 {
        return (u1 - u0) * ((a / mv).clamp(v0, v1) - v0);
    }
    let l = ((a - mv * v1) / mu).clamp(u0, u1);
    let r = ((a - mv * v0) / mu).clamp(u0, u1);
    ((l - u0) * (v1 - v0) + (r - l) * ((a - mu * 0.5 * (l + r)) / mv - v0)).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plane_recovers_volume_fraction() {
        for k in 0..64 {
            let th = k as f64 * 0.1;
            for &al in &[0.01, 0.2, 0.5, 0.77, 0.999] {
                let p = Plic::new(al, th.cos(), th.sin());
                let a = p.area(0.0, 1.0, 0.0, 1.0);
                assert!((a - al).abs() < 1e-12, "θ={th} α={al} → {a}");
            }
        }
    }

    #[test]
    fn strips_add_up() {
        // Aire(strip1) + Aire(strip2) = Aire(strip1 ∪ strip2)
        let p = Plic::new(0.37, 0.8, -0.6);
        let a = p.area(0.0, 0.3, 0.0, 1.0) + p.area(0.3, 1.0, 0.0, 1.0);
        assert!((a - 0.37).abs() < 1e-12);
        let b = p.area(0.2, 0.9, 0.0, 0.4) + p.area(0.2, 0.9, 0.4, 1.0);
        assert!((b - p.area(0.2, 0.9, 0.0, 1.0)).abs() < 1e-12);
    }

    #[test]
    fn flat_interface_exact() {
        // eau en bas : α = 0.4, ∇α vers le bas (gy < 0) → normale sortante vers le haut ; phase = y ≤ 0.4
        let p = Plic::new(0.4, 0.0, -1.0);
        assert!((p.area(0.0, 1.0, 0.0, 1.0) - 0.4).abs() < 1e-14);
        assert!((p.area(0.5, 1.0, 0.0, 1.0) - 0.2).abs() < 1e-14);
        assert!((p.area(0.0, 1.0, 0.3, 1.0) - 0.1).abs() < 1e-14);
        // vertical : phase x ≤ 0.25
        let q = Plic::new(0.25, -1.0, 0.0);
        assert!((q.area(0.0, 0.1, 0.0, 1.0) - 0.1).abs() < 1e-14);
        assert!((q.area(0.2, 1.0, 0.0, 1.0) - 0.05).abs() < 1e-14);
    }

    /// double-double (Dekker 1971) : ~106 bits, pour la référence en précision étendue
    #[derive(Clone, Copy)]
    struct Dd(f64, f64);
    fn two_sum(a: f64, b: f64) -> Dd {
        let s = a + b;
        let bb = s - a;
        Dd(s, (a - (s - bb)) + (b - bb))
    }
    impl Dd {
        fn add(self, o: Dd) -> Dd {
            let s = two_sum(self.0, o.0);
            two_sum(s.0, s.1 + self.1 + o.1)
        }
        fn neg(self) -> Dd {
            Dd(-self.0, -self.1)
        }
        fn mul(self, o: Dd) -> Dd {
            let p = self.0 * o.0;
            let e = self.0.mul_add(o.0, -p) + (self.0 * o.1 + self.1 * o.0);
            two_sum(p, e)
        }
        fn div(self, o: Dd) -> Dd {
            let q1 = self.0 / o.0;
            let r = self.add(o.mul(Dd(q1, 0.0)).neg());
            two_sum(q1, r.0 / o.0)
        }
    }

    /// aire exacte (à ~1e-30 près) de {mx x + my y ≤ a} ∩ [x0,x1]×[y0,y1] : inclusion-exclusion des triangles en double-double
    fn area_ref(mx: f64, my: f64, a: f64, x0: f64, x1: f64, y0: f64, y1: f64) -> f64 {
        let d = |x: f64| Dd(x, 0.0);
        let den = d(2.0).mul(d(mx)).mul(d(my));
        let t = |xx: f64, yy: f64| -> Dd {
            let s = d(a).add(d(mx).mul(d(xx)).neg()).add(d(my).mul(d(yy)).neg());
            if s.0 > 0.0 { s.mul(s).div(den) } else { d(0.0) }
        };
        let f = |xx: f64, yy: f64| t(0.0, 0.0).add(t(xx, 0.0).neg()).add(t(0.0, yy).neg()).add(t(xx, yy));
        let r = f(x1, y1).add(f(x0, y1).neg()).add(f(x1, y0).neg()).add(f(x0, y0));
        r.0 + r.1
    }

    #[test]
    fn area_is_exact_to_rounding_for_normals_near_the_axes() {
        // AUDIT.md A7 : normales balayées de 1e-14 à 0.3 d'un axe, rectangles larges et bandes fines autour de l'interface, contre la
        // référence en double-double. L'inclusion-exclusion directe en f64 s'en écartait de ~ε/m (5e-8 à m = 1e-9)
        let rects = [(0.0, 1.0, 0.0, 1.0), (0.0, 0.3, 0.0, 1.0), (0.2, 0.9, 0.0, 0.4), (0.0, 1.0, 0.36, 0.38), (0.4, 0.6, 0.3, 0.45)];
        let mut worst = 0.0f64;
        for e in 0..=27 {
            let m = 10f64.powf(-14.0 + 0.5 * e as f64);
            for &c in &[0.1, 0.37, 0.37 + 0.5 * m, 0.5, 0.83, 0.999] {
                for &(x0, x1, y0, y1) in &rects {
                    for (nx, ny) in [(m, 1.0 - m), (1.0 - m, m)] {
                        let p = Plic { nx, ny, c };
                        let got = p.area(x0, x1, y0, y1);
                        let want = area_ref(nx, ny, c, x0, x1, y0, y1);
                        worst = worst.max((got - want).abs());
                        assert!((got - want).abs() < 2e-15, "m = {m:e}, c = {c}, rect {:?} : {got} au lieu de {want}", (x0, x1, y0, y1));
                    }
                }
            }
        }
        eprintln!("écart maximal à la référence : {worst:e}");
    }

    #[test]
    fn mirror_symmetry() {
        let p = Plic::new(0.3, 0.5, 0.2);
        let q = Plic::new(0.3, -0.5, 0.2); // miroir en x
        let (a, b) = (p.area(0.6, 1.0, 0.0, 1.0), q.area(0.0, 0.4, 0.0, 1.0));
        assert!((a - b).abs() < 1e-12);
    }
}
