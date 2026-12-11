//! Ébullition en film (Leidenfrost) entre un liquide très chaud et un liquide qui bout (lave, huile à 2000 K dans l'eau).
//!
//! Au contact de deux liquides, la surface prend la température de contact T_c = (e_h T_h + e_l T_l)/(e_h + e_l), e = √(k ρ c)
//! l'effusivité de chacun. Si T_c dépasse la température minimale de l'ébullition en film T_MFB (`PhaseChange::t_min_film`, 546 K
//! pour l'eau), le liquide qui bout ne mouille plus le liquide chaud : un film de vapeur les sépare, et la chaleur ne le traverse
//! que par conduction dans la vapeur et par rayonnement. Le flux est alors q = h_FB (T_h − T_sat) avec :
//! * h_c = 0.425 [k_v³ ρ_v g (ρ_l − ρ_v) h'_lv / (μ_v ΔT λ)]^¼ (Berenson 1961, film sur une surface horizontale), λ = √(σ/(g Δρ))
//!   la longueur capillaire, h'_lv = L + 0.4 c_p,v ΔT (surchauffe de la vapeur), propriétés de la vapeur à (T_h + T_sat)/2 ;
//! * h_r = ε σ_SB (T_h⁴ − T_sat⁴)/(T_h − T_sat), ε = 0.85 (deux surfaces liquides, ε ≈ 0.9 et 0.96) ;
//! * h_FB = h_c + ¾ h_r (Bromley 1950, le rayonnement épaissit le film).
//!
//! Eau à 20 °C et lave à 1400 K : T_c ≈ 970 K, h_FB ≈ 295 W/(m²·K) ; huile à 500 K : T_c ≈ 340 K, pas de film (l'eau bout au
//! contact, c'est la projection d'huile qui crépite). La conductance du film par unité de volume est h_FB a_i, a_i = 1/dx l'aire
//! d'interface par volume que suppose déjà l'échange entre groupes (interface plane dans la maille, `exchange_conductance`) ; elle
//! s'ajoute en série à la conduction du groupe chaud vers l'interface. Le liquide chaud ne donne plus de chaleur latente directement
//! (`latent_excluded`) : l'eau ne bout qu'avec la chaleur qui a traversé le film. Sans ce film, une eau prise dans une maille de lave
//! était portée à 600 K en un pas, puis vaporisée d'un coup avec la chaleur de la lave à χ ≈ 0.7 : plus de cent fois le volume de
//! la maille en vapeur, des jets à 80 m/s.
//!
//! Hors du modèle : le film entre un corps rigide ou une paroi chaude et l'eau (conduction harmonique sur une demi-maille), et à
//! travers les faces entre mailles voisines (k harmonique / dx, ≈ 460 W/(m²·K) à 2 mm : du même ordre que h_FB).

use super::mp_granular::SIGMA_SB;
use super::multiphase::MultiphaseSim;

/// émissivité effective entre le liquide chaud et le liquide qui bout, à travers le film
pub(crate) const FILM_EMISSIVITY: f64 = 0.85;

impl MultiphaseSim {
    /// Conductance (W/(m³·K)) du film de vapeur qui sépare le groupe g, liquide chaud, d'un liquide qui bout dans la cellule c ; None
    /// si g n'est pas en ébullition en film (gaz, grains, liquide trop froid, pas de liquide qui bout dans la cellule, ou λ = ∞).
    pub(crate) fn film_conductance(&self, g: usize, c: usize) -> Option<f64> {
        if !self.phase_change || !self.phase_heat_exchange.is_finite() || self.reg.changes.is_empty() {
            return None;
        }
        let ph = &self.reg.phases;
        let th = self.tg[g][c];
        // tri rapide : T_c < T_h, il faut donc au moins T_h > T_MFB
        if !self.reg.changes.iter().any(|pc| th > pc.t_min_film() && self.group_of[pc.liquid] != g && self.mass[pc.liquid][c] > 0.0) {
            return None;
        }
        if self.groups[g].iter().any(|&k| ph[k].is_gas() || ph[k].is_granular()) || self.group_mass(g, c) <= 0.0 {
            return None;
        }
        let ag = self.group_alpha(g, c);
        if !(ag > 0.0) {
            return None;
        }
        let e_h = (self.group_k(g, c) * self.group_cap_at(g, c, th) / ag).sqrt();
        let p = self.p[c].max(1.0);
        let mut best: Option<f64> = None;
        for pc in &self.reg.changes {
            let gl = self.group_of[pc.liquid];
            if gl == g || !(self.mass[pc.liquid][c] > 0.0) || th <= pc.t_min_film() {
                continue;
            }
            let (pl, pv) = (&ph[pc.liquid], &ph[pc.vapor]);
            let tl = self.tg[gl][c];
            let e_l = (pl.k(tl) * pl.rho(p, tl) * pl.cp_at(tl)).sqrt();
            let t_contact = (e_h * th + e_l * tl) / (e_h + e_l);
            if t_contact <= pc.t_min_film() {
                continue;
            }
            let h = film_htc(pc, pl, pv, th, p, self.gravity[0].hypot(self.gravity[1]));
            let gf = h / self.dx;
            best = Some(best.map_or(gf, |b: f64| b.min(gf)));
        }
        best
    }
}

/// Coefficient d'échange de l'ébullition en film h_FB = h_c + ¾ h_r (W/(m²·K)) d'une surface à t_h dans le liquide de `pc` à la
/// pression p, pesanteur g (voir l'en-tête du module).
pub(crate) fn film_htc(pc: &super::phases::PhaseChange, pl: &super::phases::Phase, pv: &super::phases::Phase, t_h: f64, p: f64, g: f64) -> f64 {
    let tsat = pc.t_sat(p);
    let dt = (t_h - tsat).max(1.0);
    let tf = 0.5 * (t_h + tsat);
    let (kv, rv, muv, cpv) = (pv.k(tf), pv.rho(p, tf), pv.mu(tf), pv.cp_at(tf));
    let rl = pl.rho(p, tsat);
    let hfg = pc.latent(tsat).max(0.05 * pc.l_ref) + 0.4 * cpv * dt;
    let hc = if g > 0.0 && rl > rv {
        let lam = (pl.sigma.max(1e-3) / (g * (rl - rv))).sqrt();
        0.425 * (kv.powi(3) * rv * g * (rl - rv) * hfg / (muv * dt * lam)).powf(0.25)
    } else {
        0.0
    };
    let t_s = tsat.min(t_h);
    let hr = FILM_EMISSIVITY * SIGMA_SB * (t_h.powi(4) - t_s.powi(4)) / dt;
    hc + 0.75 * hr
}

#[cfg(test)]
mod tests {
    use super::super::phases::Registry;
    use super::film_htc;

    #[test]
    fn film_boiling_coefficient_of_water_has_the_textbook_size() {
        // eau à 1 atm, surface à 1400 K : h_c ≈ 150–200 W/(m²·K) (Berenson, ordre de grandeur des mesures de trempe), h_r ≈ 180 ;
        // à 600 K, h_c plus grand (film plus mince), h_r petit
        let (r, _, eau, vap) = Registry::water_air_steam();
        let pc = r.change_for_liquid(eau).unwrap();
        let (pl, pv) = (&r.phases[eau], &r.phases[vap]);
        let h1400 = film_htc(pc, pl, pv, 1400.0, 101325.0, 9.81);
        let h600 = film_htc(pc, pl, pv, 600.0, 101325.0, 9.81);
        eprintln!("h_FB : {h1400:.0} W/(m²·K) à 1400 K, {h600:.0} à 600 K ; T_MFB {:.0} K", pc.t_min_film());
        assert!((250.0..450.0).contains(&h1400), "h_FB(1400 K) = {h1400}");
        assert!((120.0..300.0).contains(&h600), "h_FB(600 K) = {h600}");
        assert!((pc.t_min_film() - 546.0).abs() < 1.0);
    }

    /// maille mixte (4 × 4, uniforme, au repos) : `liq` (α 0.3) à `th` contre de l'eau (α 0.3) à 99 °C sous de l'air (α 0.4) ;
    /// (chaleur cédée par le liquide chaud en 1 ms (J/m³), conductance de son film)
    fn hot_liquid_on_water(liq: &str, th: f64, film_allowed: bool) -> (f64, Option<f64>) {
        use super::super::mp_materials::MaterialLibrary;
        let b = MaterialLibrary::default().with_lava().build().unwrap();
        let reg = b.registry;
        let id = |n: &str| reg.phases.iter().position(|p| p.name == n).unwrap();
        let (eau, hot, air) = (id("eau"), id(liq), id("air"));
        let np = reg.phases.len();
        let mut s = super::super::multiphase::MultiphaseSim::new(4, 4, 0.002, reg, b.ambient);
        if !film_allowed {
            // (T_MFB démesurée : pas de film)
            s.reg.changes.iter_mut().for_each(|pc| pc.t_crit = 1e9);
        }
        s.surface_tension = false;
        let mut m = vec![0.0; np];
        m[eau] = 0.3;
        m[hot] = 0.3;
        m[air] = 0.4;
        s.paint_mixture(move |_, _| Some(m.clone()));
        s.finalize_init(|_, _| 372.15);
        let gh = s.group_of[hot];
        for c in 0..16 {
            s.set_group_temperature(c, gh, th);
        }
        s.refresh();
        let c = s.idx(1, 1);
        let e0 = s.eg[gh][c];
        let film = s.film_conductance(gh, c);
        s.exchange_heat(1e-3);
        (e0 - s.eg[gh][c], film)
    }

    #[test]
    fn a_vapour_film_keeps_lava_from_heating_water_at_once() {
        // lave à 1400 K contre l'eau à 99 °C : T_c ≈ 970 K > T_MFB, film de vapeur ; la chaleur ne passe que par lui,
        // q = h_FB (T_h − T_sat) a_i, a_i = 1/dx, à 15 % près sur 1 ms (la conduction dans la lave, en série, en retient un peu ;
        // l'interface, entre l'eau et l'air, est un peu au-dessus de T_sat)
        let (q, film) = hot_liquid_on_water("lave", 1400.0, true);
        let gf = film.expect("film de vapeur attendu");
        let q_film = gf * (1400.0 - 373.15) * 1e-3;
        // sans film : la conduction dans la lave seule, 2 k/(α dx²), une dizaine de fois plus
        let (q0, _) = hot_liquid_on_water("lave", 1400.0, false);
        eprintln!("lave à 1400 K : {q:.3e} J/m³ en 1 ms, borne du film {q_film:.3e} (G_film {gf:.3e} W/(m³·K)) ; sans film {q0:.3e}");
        assert!(q > 0.8 * q_film && q <= q_film, "chaleur {q} pour {q_film} par le film");
        assert!(q0 > 5.0 * q, "sans film {q0}, avec {q}");
        // huile à 450 K : T_c ≈ 400 K, pas de film, l'eau la mouille (bien plus de chaleur que par un film)
        let (q2, film2) = hot_liquid_on_water("huile", 450.0, true);
        eprintln!("huile à 450 K : {q2:.3e} J/m³ en 1 ms, film {film2:?}");
        assert!(film2.is_none() && q2 > 0.0);
    }
}
