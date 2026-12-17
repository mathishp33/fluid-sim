//! Essais de référence de l'acoustique et des chocs (docs/FORLATER.md, « Acoustique et supersonique ») : ce que le schéma fait
//! aujourd'hui d'une onde sonore et d'un choc, mesuré contre la théorie. Diagnostics ignorés, qui impriment leurs mesures :
//!
//! `cargo test --release -- --ignored --nocapture acoustic_standing_wave_probe sod_shock_tube_probe` (`TUBE=lax`, `TUBE=mach3`) ;
//! essais : le tube de Sod depuis la masse de face unique (S1), les tubes de Lax et de Mach 3 avec la borne acoustique du pas (S2).

use super::multiphase::MultiphaseSim;
use super::phases::{Phase, Registry};

/// constante spécifique de l'air (`Phase::air`)
const R_AIR: f64 = 287.05;
/// γ de l'air du simulateur : c_p / (c_p − R), c_p = 1006 J/(kg K) constant
const G_AIR: f64 = 1006.0 / (1006.0 - R_AIR);

fn env_or<T: std::str::FromStr>(name: &str, def: T) -> T {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}

/// État d'un gaz parfait : masse volumique, vitesse, pression
#[derive(Clone, Copy, Debug)]
pub(crate) struct Prim {
    pub rho: f64,
    pub u: f64,
    pub p: f64,
}

/// Solution exacte du problème de Riemann d'un gaz parfait de rapport γ (Toro 2009, ch. 4) : pression et vitesse du plateau
/// central par Newton sur f_L(p) + f_R(p) + u_R − u_L = 0, puis l'état en ξ = x/t.
pub(crate) struct Riemann {
    l: Prim,
    r: Prim,
    g: f64,
    pub p_star: f64,
    pub u_star: f64,
}

impl Riemann {
    pub fn new(l: Prim, r: Prim, g: f64) -> Self {
        let (cl, cr) = ((g * l.p / l.rho).sqrt(), (g * r.p / r.rho).sqrt());
        // f_K et sa dérivée : choc (p > p_K, Rankine–Hugoniot) ou détente (isentropique)
        let f = |p: f64, s: Prim, c: f64| -> (f64, f64) {
            if p > s.p {
                let a = 2.0 / ((g + 1.0) * s.rho);
                let b = (g - 1.0) / (g + 1.0) * s.p;
                let q = (a / (p + b)).sqrt();
                ((p - s.p) * q, q * (1.0 - 0.5 * (p - s.p) / (b + p)))
            } else {
                let e = (g - 1.0) / (2.0 * g);
                (2.0 * c / (g - 1.0) * ((p / s.p).powf(e) - 1.0), (p / s.p).powf(-(g + 1.0) / (2.0 * g)) / (s.rho * c))
            }
        };
        let du = r.u - l.u;
        let mut p = (0.5 * (l.p + r.p) - 0.125 * du * (l.rho + r.rho) * (cl + cr)).max(1e-8 * (l.p + r.p));
        for _ in 0..100 {
            let ((fl, dl), (fr, dr)) = (f(p, l, cl), f(p, r, cr));
            let pn = (p - (fl + fr + du) / (dl + dr)).max(1e-10 * (l.p + r.p));
            let done = (pn - p).abs() <= 1e-14 * (pn + p);
            p = pn;
            if done {
                break;
            }
        }
        let (fl, fr) = (f(p, l, cl).0, f(p, r, cr).0);
        Riemann { l, r, g, p_star: p, u_star: 0.5 * (l.u + r.u) + 0.5 * (fr - fl) }
    }

    /// masse volumique du plateau d'un côté (choc : Rankine–Hugoniot ; détente : isentropique)
    fn rho_star(&self, s: Prim) -> f64 {
        let (g, ps) = (self.g, self.p_star);
        if ps > s.p {
            let gm = (g - 1.0) / (g + 1.0);
            s.rho * (ps / s.p + gm) / (gm * ps / s.p + 1.0)
        } else {
            s.rho * (ps / s.p).powf(1.0 / g)
        }
    }
    pub fn rho_star_l(&self) -> f64 {
        self.rho_star(self.l)
    }
    pub fn rho_star_r(&self) -> f64 {
        self.rho_star(self.r)
    }

    /// vitesse du choc de droite (None : détente à droite)
    pub fn right_shock_speed(&self) -> Option<f64> {
        let (g, s) = (self.g, self.r);
        (self.p_star > s.p).then(|| s.u + (g * s.p / s.rho).sqrt() * ((g + 1.0) / (2.0 * g) * self.p_star / s.p + (g - 1.0) / (2.0 * g)).sqrt())
    }

    /// queue de la détente de gauche (None : choc à gauche)
    pub fn left_fan_tail(&self) -> Option<f64> {
        let (g, s) = (self.g, self.l);
        (self.p_star <= s.p).then(|| self.u_star - (g * s.p / s.rho).sqrt() * (self.p_star / s.p).powf((g - 1.0) / (2.0 * g)))
    }

    /// état en ξ = x/t
    pub fn sample(&self, xi: f64) -> Prim {
        let (g, ps, us) = (self.g, self.p_star, self.u_star);
        // côté de l'onde : sens +1 à droite, −1 à gauche (formules de Toro symétrisées)
        let (s, sg) = if xi <= us { (self.l, -1.0) } else { (self.r, 1.0) };
        let c = (g * s.p / s.rho).sqrt();
        let star = Prim { rho: self.rho_star(s), u: us, p: ps };
        if ps > s.p {
            let sh = s.u + sg * c * ((g + 1.0) / (2.0 * g) * ps / s.p + (g - 1.0) / (2.0 * g)).sqrt();
            return if sg * (xi - sh) >= 0.0 { s } else { star };
        }
        let head = s.u + sg * c;
        let tail = us + sg * c * (ps / s.p).powf((g - 1.0) / (2.0 * g));
        if sg * (xi - head) >= 0.0 {
            s
        } else if sg * (xi - tail) <= 0.0 {
            star
        } else {
            let u = 2.0 / (g + 1.0) * (-sg * c + 0.5 * (g - 1.0) * s.u + xi);
            let cf = 2.0 / (g + 1.0) * (c - sg * 0.5 * (g - 1.0) * (s.u - xi));
            Prim { rho: s.rho * (cf / c).powf(2.0 / (g - 1.0)), u, p: s.p * (cf / c).powf(2.0 * g / (g - 1.0)) }
        }
    }
}

/// Tube d'air fermé (parois glissantes), sans pesanteur, viscosité ni conduction : les équations d'Euler du gaz parfait.
fn air_tube(nx: usize, ny: usize, dx: f64) -> (MultiphaseSim, usize) {
    let mut r = Registry::new();
    let air = r.add_phase(Phase::air());
    let mut s = MultiphaseSim::new(nx, ny, dx, r, air);
    s.gravity = [0.0, 0.0];
    s.viscous = false;
    s.conduction = false;
    s.finalize_init(|_, _| 293.15);
    (s, air)
}

/// Pose (p, T) dans chaque maille, fonction de x (gaz seul) : masse ρ(p, T), énergie e(T)
fn set_pt(s: &mut MultiphaseSim, air: usize, f: impl Fn(f64) -> (f64, f64)) {
    for j in 0..s.ny {
        for i in 0..s.nx {
            let c = s.idx(i, j);
            let (p, t) = f(s.center(i, j).0);
            s.p[c] = p;
            s.mass[air][c] = s.reg.phases[air].rho(p, t);
            s.set_cell_temperature(c, t);
        }
    }
    s.refresh();
}

/// énergie interne + cinétique (J/m)
fn total_energy(s: &MultiphaseSim) -> f64 {
    s.e.iter().sum::<f64>() * s.dx * s.dx + s.kinetic_energy()
}

/// quantité de mouvement en x (N s/m), les faces pesées par la masse Σ m de leurs mailles (celle du transport de la quantité de
/// mouvement) ou par `rho_mix` (Σ m / V, celle de la projection)
fn momentum_x(s: &MultiphaseSim) -> (f64, f64) {
    let m = |c: usize| (0..s.reg.phases.len()).map(|k| s.mass[k][c]).sum::<f64>();
    let (mut pm, mut pr) = (0.0, 0.0);
    for j in 0..s.ny {
        for i in 1..s.nx {
            let (a, b) = (s.idx(i - 1, j), s.idx(i, j));
            let u = s.u[s.uidx(i, j)];
            pm += 0.5 * (m(a) + m(b)) * u;
            pr += s.face_rho_x(i, j) * u;
        }
    }
    (pm * s.dx * s.dx, pr * s.dx * s.dx)
}

/// vitesse du son la plus grande du tube, plus |u| max
fn max_signal_speed(s: &MultiphaseSim) -> f64 {
    let c = (0..s.nx * s.ny).map(|c| (G_AIR * s.p[c] / s.rho_mix[c].max(1e-9)).sqrt()).fold(0.0, f64::max);
    s.max_speed() + c
}

/// Onde stationnaire (mode 1) dans un tube d'air fermé de 1 m : amortissement par période et fréquence, mesurés pour plusieurs
/// nombres de Courant acoustiques C = c dt/dx, comparés au schéma θ linéarisé (même mode, même pas ; `ONDE_THETA`, 1 par défaut) :
/// par pas, λ racine de D (λ − 1)² + a² (2θλ + 1 − 2θ) = 0, D = 1 + θ² a², a = ω_h dt, ω_h = (2c/dx) sin(k dx/2) la pulsation de
/// la grille MAC — |λ|² = (1 + (1 − θ)² a²)/D, Re λ = 1 − θ a²/D ; θ = 1 : λ = 1/(1 + i a), Euler implicite.
#[test]
#[ignore]
fn acoustic_standing_wave_probe() {
    let nx: usize = env_or("ONDE_NX", 100);
    let (len, p0, t0, amp) = (1.0, 101325.0, 293.15, 100.0);
    let dx = len / nx as f64;
    let c = (G_AIR * R_AIR * t0).sqrt();
    let k = std::f64::consts::PI / len;
    let wh = 2.0 * c / dx * (0.5 * k * dx).sin();
    let list: String = env_or("ONDE_C", "0.1,0.3,1,3,10".to_string());
    let theta: f64 = env_or("ONDE_THETA", 1.0);
    eprintln!("onde stationnaire : {nx} mailles, c = {c:.2} m/s, f exacte c/2L = {:.3} Hz, f de la grille = {:.3} Hz", c / (2.0 * len), wh / (2.0 * std::f64::consts::PI));
    eprintln!("     C |  pas/période | rapport par période : mesuré   schéma θ = {theta} |  f mesurée   f du schéma (Hz) | énergie");
    for cc in list.split(',').filter_map(|v| v.trim().parse::<f64>().ok()) {
        let (mut s, air) = air_tube(nx, 4, dx);
        s.theta = theta;
        // onde isentropique : T = T0 (p/p0)^((γ−1)/γ)
        set_pt(&mut s, air, |x| {
            let p = p0 + amp * (k * x).cos();
            (p, t0 * (p / p0).powf((G_AIR - 1.0) / G_AIR))
        });
        let dt = cc * dx / c;
        s.dt_max = dt;
        let period = 2.0 * std::f64::consts::PI / wh;
        let t_end = env_or("ONDE_PERIODES", 4.0) * period;
        let probe = s.idx(0, 1);
        let e0 = total_energy(&s);
        let mut sig: Vec<(f64, f64)> = vec![(0.0, s.p[probe] - p0)];
        while s.time < t_end - 1e-12 {
            s.step();
            sig.push((s.time, s.p[probe] - p0));
        }
        // amplitude : extremum de |p'| de chaque demi-période (entre deux passages par zéro), puis ajustement de ln A sur t
        let mut zeros = Vec::new();
        for w in sig.windows(2) {
            let ((ta, a), (tb, b)) = (w[0], w[1]);
            if a > 0.0 && b <= 0.0 || a < 0.0 && b >= 0.0 {
                zeros.push(ta + (tb - ta) * a / (a - b));
            }
        }
        let mut peaks = Vec::new();
        for z in zeros.windows(2) {
            if let Some(&(t, v)) = sig.iter().filter(|(t, _)| *t > z[0] && *t < z[1]).max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())) {
                peaks.push((t, v.abs().ln()));
            }
        }
        let ratio = if peaks.len() >= 2 {
            let n = peaks.len() as f64;
            let (mt, ml) = (peaks.iter().map(|p| p.0).sum::<f64>() / n, peaks.iter().map(|p| p.1).sum::<f64>() / n);
            let slope = peaks.iter().map(|p| (p.0 - mt) * (p.1 - ml)).sum::<f64>() / peaks.iter().map(|p| (p.0 - mt).powi(2)).sum::<f64>();
            (slope * period).exp()
        } else {
            f64::NAN
        };
        let f_meas = if zeros.len() >= 3 { (zeros.len() - 1) as f64 / (2.0 * (zeros[zeros.len() - 1] - zeros[0])) } else { f64::NAN };
        let (ratio_be, f_be) = theta_scheme(theta, wh * dt, period, dt);
        eprintln!(
            "{cc:6.2} | {:12.1} | {:27.5} {:17.5} | {f_meas:10.3} {f_be:13.3}      | {:+.2e}",
            period / dt,
            ratio,
            ratio_be,
            (total_energy(&s) - e0) / e0
        );
    }
}

/// Onde stationnaire de `acoustic_standing_wave_probe` (tube d'air fermé de 1 m, 100 mailles, mode 1, 100 Pa) au schéma θ, sur
/// `periods` périodes à C = c dt/dx : (amplitude gardée par période, fréquence en Hz, écart relatif d'énergie totale, schéma θ
/// linéarisé : amplitude et fréquence)
fn standing_wave(theta: f64, cc: f64, periods: f64) -> (f64, f64, f64, f64, f64) {
    standing_wave_in(false, theta, cc, periods)
}

/// `standing_wave` dans l'air, ou dans l'eau (`water` : Tait, c² = n (p + B)/ρ, 1483 m/s à 20 °C ; onde de 1 kPa, isotherme)
fn standing_wave_in(water: bool, theta: f64, cc: f64, periods: f64) -> (f64, f64, f64, f64, f64) {
    let nx = 100;
    let (len, p0, t0) = (1.0, 101325.0, 293.15);
    let amp = if water { 1000.0 } else { 100.0 };
    let dx = len / nx as f64;
    let (mut s, air) = if water {
        let mut r = Registry::new();
        let w = r.add_phase(Phase::water());
        let mut s = MultiphaseSim::new(nx, 4, dx, r, w);
        s.gravity = [0.0, 0.0];
        s.viscous = false;
        s.conduction = false;
        s.finalize_init(|_, _| 293.15);
        (s, w)
    } else {
        air_tube(nx, 4, dx)
    };
    let ph = air;
    let c = match s.reg.phases[ph].eos {
        super::phases::Eos::Tait { b, n, .. } => (n * (p0 + b) / s.reg.phases[ph].rho(p0, t0)).sqrt(),
        _ => (G_AIR * R_AIR * t0).sqrt(),
    };
    let k = std::f64::consts::PI / len;
    let wh = 2.0 * c / dx * (0.5 * k * dx).sin();
    s.theta = theta;
    if water {
        set_pt(&mut s, ph, |x| (p0 + amp * (k * x).cos(), t0));
    } else {
        set_pt(&mut s, air, |x| {
            let p = p0 + amp * (k * x).cos();
            (p, t0 * (p / p0).powf((G_AIR - 1.0) / G_AIR))
        });
    }
    let dt = cc * dx / c;
    s.dt_max = dt;
    let period = 2.0 * std::f64::consts::PI / wh;
    let probe = s.idx(0, 1);
    let e0 = total_energy(&s);
    let mut sig: Vec<(f64, f64)> = vec![(0.0, s.p[probe] - p0)];
    while s.time < periods * period - 1e-12 {
        s.step();
        sig.push((s.time, s.p[probe] - p0));
    }
    let mut zeros = Vec::new();
    for w in sig.windows(2) {
        let ((ta, a), (tb, b)) = (w[0], w[1]);
        if a > 0.0 && b <= 0.0 || a < 0.0 && b >= 0.0 {
            zeros.push(ta + (tb - ta) * a / (a - b));
        }
    }
    let mut peaks = Vec::new();
    for z in zeros.windows(2) {
        if let Some(&(t, v)) = sig.iter().filter(|(t, _)| *t > z[0] && *t < z[1]).max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())) {
            peaks.push((t, v.abs().ln()));
        }
    }
    let n = peaks.len() as f64;
    let (mt, ml) = (peaks.iter().map(|p| p.0).sum::<f64>() / n, peaks.iter().map(|p| p.1).sum::<f64>() / n);
    let slope = peaks.iter().map(|p| (p.0 - mt) * (p.1 - ml)).sum::<f64>() / peaks.iter().map(|p| (p.0 - mt).powi(2)).sum::<f64>();
    let f_meas = (zeros.len() - 1) as f64 / (2.0 * (zeros[zeros.len() - 1] - zeros[0]));
    let (r_th, f_th) = theta_scheme(theta, wh * dt, period, dt);
    ((slope * period).exp(), f_meas, (total_energy(&s) - e0) / e0, r_th, f_th)
}

/// Schéma θ (FORLATER.md A1) : une onde sonore stationnaire garde son amplitude à θ = ½ (Crank–Nicolson), à tout pas — 1.00000
/// par période sur 40 périodes à c dt/dx = 1 et 10, 0.99988 à 30 —, et s'amortit comme le schéma linéarisé pour θ > ½ ; θ = 1,
/// Euler implicite, perd 9 % par période à c dt/dx = 1. Fréquence du schéma, 2 atan(a/2)/dt à θ = ½ ; énergie totale exacte.
#[test]
fn the_theta_scheme_keeps_a_standing_sound_wave() {
    for (theta, cc, periods) in [(0.5, 1.0, 10.0), (0.5, 10.0, 20.0), (0.51, 1.0, 10.0), (0.55, 10.0, 6.0), (1.0, 1.0, 4.0)] {
        let (r, f, de, r_th, f_th) = standing_wave(theta, cc, periods);
        eprintln!("θ = {theta}, c dt/dx = {cc} : {r:.5} par période (schéma {r_th:.5}), f {f:.3} Hz ({f_th:.3}), énergie {de:+.1e}");
        assert!((r / r_th - 1.0).abs() < 5e-3, "θ = {theta}, C = {cc} : {r} par période pour {r_th}");
        assert!((f / f_th - 1.0).abs() < 2e-4, "θ = {theta}, C = {cc} : {f} Hz pour {f_th}");
        assert!(de.abs() < 1e-13, "énergie {de:e}");
        if theta == 0.5 {
            assert!(r > 0.999 && r < 1.001, "θ = ½ : {r} par période");
        }
    }
}

/// Impulsion sonore plane (gaussienne de demi-largeur 4 cm, 200 Pa, isentropique, u = p′/(ρ c) : elle va vers la droite) dans un
/// tube d'air de 1 m (5 mm), partie de x = 0.4 m, schéma θ = ½ (sans perte) à c dt/dx = 0.5 ; bord droit `right`. Rapport signé du
/// pic qui revient (relevé quand l'impulsion réfléchie serait revenue à x = 0.4 m) à l'amplitude de départ.
fn pulse_reflection(right: Option<bool>) -> f64 {
    let (nx, dx) = (200, 0.005);
    let (p0, t0, amp, x0, w) = (101325.0, 293.15, 200.0, 0.4, 0.04);
    let (mut s, air) = air_tube(nx, 4, dx);
    s.theta = 0.5;
    let pulse = |x: f64| amp * (-((x - x0) / w).powi(2)).exp();
    set_pt(&mut s, air, |x| {
        let p = p0 + pulse(x);
        (p, t0 * (p / p0).powf((G_AIR - 1.0) / G_AIR))
    });
    let rho = s.reg.phases[air].rho(p0, t0);
    let c = (G_AIR * R_AIR * t0).sqrt();
    for j in 0..s.ny {
        for i in 1..s.nx {
            let f = s.uidx(i, j);
            s.u[f] = pulse(i as f64 * dx) / (rho * c);
        }
    }
    if let Some(nonreflecting) = right {
        s.bc[1] = super::multiphase::Bc::Open { p: p0 };
        s.nonreflecting[1] = nonreflecting;
    }
    s.dt_max = 0.5 * dx / c;
    run_to(&mut s, 1.2 / c);
    let j = s.ny / 2;
    let peak = |a: f64, b: f64| {
        (0..s.nx).filter(|&i| (a..b).contains(&s.center(i, j).0)).map(|i| s.p[s.idx(i, j)] - p0).max_by(|a, b| a.abs().total_cmp(&b.abs())).unwrap()
    };
    // (réfléchie par le bord droit : centrée en x = 0.4 ; la part de l'impulsion de départ partie vers la gauche, renvoyée par le
    // mur de gauche, est vers 0.8)
    peak(0.15, 0.65) / amp
}

/// Bord ouvert non réfléchissant (FORLATER.md A3) : une impulsion plane qui l'atteint de face sort sans revenir (−1.5 % revient),
/// quand le bord ouvert ordinaire (pression imposée) la renvoie inversée (−0.98) et le mur telle quelle (+0.99). (La part de
/// l'impulsion de départ partie vers la gauche, 2.6 % — la grille décalée ne la rend pas exactement progressive —, est hors de la
/// fenêtre de mesure.)
#[test]
fn a_nonreflecting_boundary_lets_a_sound_pulse_out() {
    let (wall, open, absorbing) = (pulse_reflection(None), pulse_reflection(Some(false)), pulse_reflection(Some(true)));
    eprintln!("impulsion revenue / partie : mur {wall:+.4}, ouvert {open:+.4}, ouvert non réfléchissant {absorbing:+.4}");
    assert!(wall > 0.95 && open < -0.95, "mur {wall}, ouvert {open}");
    assert!(absorbing.abs() < 0.02, "non réfléchissant : {absorbing}");
}

/// Schéma θ linéarisé (voir `acoustic_standing_wave_probe`) pour a = ω dt : (amplitude gardée par période, fréquence en Hz)
fn theta_scheme(theta: f64, a: f64, period: f64, dt: f64) -> (f64, f64) {
    let d = 1.0 + theta * theta * a * a;
    let r = ((1.0 + (1.0 - theta).powi(2) * a * a) / d).sqrt();
    let arg = ((1.0 - theta * a * a / d) / r).clamp(-1.0, 1.0).acos();
    (r.powf(period / dt), arg / dt / (2.0 * std::f64::consts::PI))
}

/// Tube à choc : tube d'air fermé de longueur `len`, membrane en `x0`, gaz parfait à gauche (`l`) et à droite (`r`), vitesses de
/// départ comprises, `nx` mailles, jusqu'à `t_end` ; `c_ac` : nombre de Courant acoustique (u_max + c_max) dt/dx du réglage
/// `cfl_acoustique` du solveur (FORLATER.md S2 ; 0 : le pas libre, borné par l'advection). Profils comparés à la solution exacte
/// (choc, contact, détente) ; masse, quantité de mouvement (face à l'impulsion des parois, intégrée pas à pas) et énergie.
struct Tube {
    nx: usize,
    dx: f64,
    t: f64,
    steps: usize,
    cour_max: f64,
    ex: Riemann,
    x0: f64,
    /// (x, état calculé, état exact) au milieu du tube
    prof: Vec<(f64, Prim, Prim)>,
    /// plateaux mesurés au milieu de leur étendue exacte : p, u, ρ* à gauche et à droite du contact
    p_pl: f64,
    u_pl: f64,
    rho_l: f64,
    rho_r: f64,
    /// choc de droite : dernière maille (depuis la droite) où p dépasse la moitié du saut ; contact : là où ρ passe le milieu des
    /// plateaux
    x_shock: Option<f64>,
    x_contact: Option<f64>,
    /// variation de la quantité de mouvement rapportée à l'impulsion des parois, faces pesées par Σ m et par `rho_mix`, moins 1
    mom_err: f64,
    mom_err_rho: f64,
    mass_err: f64,
    energy_err: f64,
    pw_clip: f64,
    /// pas refaits : état invalide, nombre de Courant de refus
    redone: (u64, u64),
    /// x en deçà duquel la détente née à la paroi de gauche (gaz de départ qui s'en éloigne) a pu arriver : hors de la solution
    /// exacte
    x_wall: f64,
}

/// Tube d'air fermé de longueur `len`, `nx` mailles (4 rangées), membrane en `x0` entre les états `l` et `r` (vitesses comprises).
pub(crate) fn tube_state(l: Prim, r: Prim, len: f64, x0: f64, nx: usize) -> MultiphaseSim {
    let dx = len / nx as f64;
    let (mut s, air) = air_tube(nx, 4, dx);
    set_pt(&mut s, air, |x| if x < x0 { (l.p, l.p / (l.rho * R_AIR)) } else { (r.p, r.p / (r.rho * R_AIR)) });
    for j in 0..s.ny {
        for i in 1..s.nx {
            let x = i as f64 * dx;
            let f = s.uidx(i, j);
            s.u[f] = if (x - x0).abs() < 0.5 * dx { 0.5 * (l.u + r.u) } else if x < x0 { l.u } else { r.u };
        }
    }
    s
}

/// Solution exacte d'un tube d'air (γ de l'air du simulateur)
pub(crate) fn tube_exact(l: Prim, r: Prim) -> Riemann {
    Riemann::new(l, r, G_AIR)
}

thread_local! {
    /// schéma θ des tubes à choc de ce fil (1 : celui par défaut)
    static TUBE_THETA: std::cell::Cell<f64> = const { std::cell::Cell::new(1.0) };
}

fn run_tube(l: Prim, r: Prim, len: f64, x0: f64, nx: usize, t_end: f64, c_ac: f64) -> Tube {
    let mut s = tube_state(l, r, len, x0, nx);
    s.cfl_acoustic = c_ac;
    s.theta = TUBE_THETA.with(|t| t.get());
    let ex = Riemann::new(l, r, G_AIR);
    let (e0, m0, q0) = (total_energy(&s), s.total_mass_all(), momentum_x(&s));
    let dt_free = s.dt_max;
    let (mut steps, mut cour_max, mut imp) = (0usize, 0.0f64, 0.0f64);
    while s.time < t_end - 1e-15 {
        let sp = max_signal_speed(&s);
        s.dt_max = dt_free.min(t_end - s.time);
        let dt = s.step();
        cour_max = cour_max.max(sp * dt / s.dx);
        // impulsion des parois : la pression des mailles qui les touchent, en fin de pas (projection implicite)
        imp += (0..s.ny).map(|j| s.p[s.idx(0, j)] - s.p[s.idx(s.nx - 1, j)]).sum::<f64>() * s.dx * dt;
        steps += 1;
    }
    let j = s.ny / 2;
    let t = s.time;
    let prof: Vec<(f64, Prim, Prim)> = (0..s.nx)
        .map(|i| {
            let c = s.idx(i, j);
            let x = s.center(i, j).0;
            let u = 0.5 * (s.u[s.uidx(i, j)] + s.u[s.uidx(i + 1, j)]);
            (x, Prim { rho: s.rho_mix[c], u, p: s.p[c] }, ex.sample((x - x0) / t))
        })
        .collect();
    // étendue du plateau : de la queue de la détente de gauche (ou du choc de gauche) au choc de droite (ou à la tête de la
    // détente de droite)
    let (xs, xt, xc) = (
        x0 + ex.right_shock_speed().unwrap_or(ex.u_star) * t,
        x0 + ex.left_fan_tail().unwrap_or(ex.u_star) * t,
        x0 + ex.u_star * t,
    );
    let mean = |a: f64, b: f64, f: &dyn Fn(&Prim) -> f64| {
        let v: Vec<f64> = prof.iter().filter(|q| q.0 > a && q.0 < b).map(|q| f(&q.1)).collect();
        v.iter().sum::<f64>() / v.len().max(1) as f64
    };
    let (w1, w2) = (xc - xt, xs - xc);
    let p_pl = mean(xt + 0.25 * w1, xs - 0.25 * w2, &|q| q.p);
    let u_pl = mean(xt + 0.25 * w1, xs - 0.25 * w2, &|q| q.u);
    let rho_l = mean(xt + 0.25 * w1, xc - 0.25 * w1, &|q| q.rho);
    let rho_r = mean(xc + 0.25 * w2, xs - 0.25 * w2, &|q| q.rho);
    let half_p = 0.5 * (ex.p_star + r.p);
    let x_shock = prof.windows(2).rev().find(|w| w[0].1.p >= half_p && w[1].1.p < half_p).map(|w| {
        w[0].0 + (w[1].0 - w[0].0) * (w[0].1.p - half_p) / (w[0].1.p - w[1].1.p)
    });
    let half_r = 0.5 * (ex.rho_star_l() + ex.rho_star_r());
    let crosses = |w: &[(f64, Prim, Prim)]| (w[0].1.rho - half_r) * (w[1].1.rho - half_r) <= 0.0 && w[0].1.rho != w[1].1.rho;
    let x_contact = prof.windows(2).find(|w| w[0].0 > xt && crosses(w)).map(|w| {
        w[0].0 + (w[1].0 - w[0].0) * (w[0].1.rho - half_r) / (w[0].1.rho - w[1].1.rho)
    });
    let (pm, pr) = momentum_x(&s);
    Tube {
        nx,
        dx: s.dx,
        t,
        steps,
        cour_max,
        ex,
        x0,
        prof,
        p_pl,
        u_pl,
        rho_l,
        rho_r,
        x_shock,
        x_contact,
        mom_err: (pm - q0.0) / imp - 1.0,
        mom_err_rho: (pr - q0.1) / imp - 1.0,
        mass_err: s.total_mass_all() / m0 - 1.0,
        energy_err: (total_energy(&s) - e0) / e0,
        pw_clip: s.diag.pw_clip_energy,
        redone: (s.diag.rollback_state, s.diag.rollback_courant),
        x_wall: if l.u > 0.0 { (l.u + (G_AIR * l.p / l.rho).sqrt()) * t } else { 0.0 },
    }
}

/// Tube à choc de Sod (1978) : tube d'air de 1 m, membrane au milieu, 1 bar et 1.2 kg/m³ à gauche, 0.1 bar et 0.15 kg/m³ à
/// droite, `nx` mailles, au bout de 0.55 ms.
fn run_sod(nx: usize, c_ac: f64) -> Tube {
    let (l, r) = (Prim { rho: 1.2, u: 0.0, p: 1e5 }, Prim { rho: 0.15, u: 0.0, p: 1e4 });
    run_tube(l, r, 1.0, 0.5, nx, 0.55e-3, c_ac)
}

/// Tube de Lax (1954) : ρ, u, p = (0.445, 0.698, 3.528) contre (0.5, 0, 0.571), en unités de 1 kg/m³, 1e5 Pa et √(1e5) m/s,
/// jusqu'à t = 0.14 (longueur 1 m) : un choc et un contact forts (rapport de masses volumiques ~2.7 derrière le choc). Tube de
/// 1.5 m, membrane à 1 m : la détente qui part de la paroi de gauche (le gaz de gauche s'en éloigne à u_L) n'atteint pas celle
/// du problème.
fn run_lax(nx_per_m: usize, c_ac: f64) -> Tube {
    let (u0, p0) = (1e5f64.sqrt(), 1e5);
    let l = Prim { rho: 0.445, u: 0.698 * u0, p: 3.528 * p0 };
    let r = Prim { rho: 0.5, u: 0.0, p: 0.571 * p0 };
    run_tube(l, r, 1.5, 1.0, 3 * nx_per_m / 2, 0.14 / u0, c_ac)
}

/// Tube à choc de Mach 3 : air à 1 bar et 293.15 K, poussé par de l'air à 60 bar chauffé à 4 × 293.15 K (vitesse du son double),
/// jusqu'à 0.39 ms (tube de 1 m, membrane au milieu) : choc de Mach 3 (1030 m/s ; T × 2.7 derrière lui), gaz entre le contact et
/// le choc à 760 m/s.
fn run_mach3(nx: usize, c_ac: f64) -> Tube {
    let (t1, p1, p4) = (293.15, 1e5, 60e5);
    let l = Prim { rho: p4 / (R_AIR * 4.0 * t1), u: 0.0, p: p4 };
    let r = Prim { rho: p1 / (R_AIR * t1), u: 0.0, p: p1 };
    run_tube(l, r, 1.0, 0.5, nx, 0.39e-3, c_ac)
}

fn report(name: &str, o: &Tube) {
    let ex = &o.ex;
    let xs = o.x0 + ex.right_shock_speed().unwrap_or(f64::NAN) * o.t;
    let xc = o.x0 + ex.u_star * o.t;
    let l1 = |f: &dyn Fn(&Prim) -> f64, scale: f64| {
        o.prof.iter().filter(|q| q.0 > o.x_wall).map(|q| (f(&q.1) - f(&q.2)).abs()).sum::<f64>() * o.dx / scale
    };
    eprintln!("{name} : {} mailles, t = {:.4} ms, {} pas, (|u|+c) dt/dx max {:.2}", o.nx, o.t * 1e3, o.steps, o.cour_max);
    eprintln!("  plateau p   : {:9.1} Pa   exact {:9.1}   ({:+.2} %)", o.p_pl, ex.p_star, 100.0 * (o.p_pl / ex.p_star - 1.0));
    eprintln!("  plateau u   : {:9.2} m/s  exact {:9.2}   ({:+.2} %)", o.u_pl, ex.u_star, 100.0 * (o.u_pl / ex.u_star - 1.0));
    eprintln!("  ρ* gauche   : {:9.4}      exact {:9.4}   ({:+.2} %)", o.rho_l, ex.rho_star_l(), 100.0 * (o.rho_l / ex.rho_star_l() - 1.0));
    eprintln!("  ρ* droite   : {:9.4}      exact {:9.4}   ({:+.2} %)", o.rho_r, ex.rho_star_r(), 100.0 * (o.rho_r / ex.rho_star_r() - 1.0));
    eprintln!("  choc        : x = {:?} m, exact {xs:.4} (vitesse exacte {:.1} m/s)", o.x_shock.map(|v| (v * 1e4).round() / 1e4), ex.right_shock_speed().unwrap_or(f64::NAN));
    eprintln!("  contact     : x = {:?} m, exact {xc:.4}", o.x_contact.map(|v| (v * 1e4).round() / 1e4));
    let span = |f: &dyn Fn(&Prim) -> f64| {
        let (a, b) = o.prof.iter().map(|q| f(&q.2)).fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(v), b.max(v)));
        (b - a).max(1e-30)
    };
    eprintln!(
        "  écarts L1   : ρ {:.4}  u {:.4}  p {:.4} (rapportés aux sauts ; × longueur en m ; au-delà de x = {:.3} m)",
        l1(&|q| q.rho, span(&|q| q.rho)),
        l1(&|q| q.u, span(&|q| q.u)),
        l1(&|q| q.p, span(&|q| q.p)),
        o.x_wall
    );
    eprintln!("  quantité de mouvement : pesée Σm {:+.2e}, pesée rho_mix {:+.2e} de l'impulsion des parois", o.mom_err, o.mom_err_rho);
    eprintln!(
        "  masse {:+.2e}, énergie {:+.2e} (écrêtée {:.2e} J/m), pas refaits {} (état) + {} (Courant)",
        o.mass_err, o.energy_err, o.pw_clip, o.redone.0, o.redone.1
    );
}

/// Les tubes à choc, sonde : profils et bilans imprimés (`TUBE` : sod, lax ou mach3 ; `SOD_NX` : mailles par mètre ; `SOD_CAC` :
/// Courant acoustique ; `SOD_CSV` : fichier des profils).
#[test]
#[ignore]
fn sod_shock_tube_probe() {
    let (nx, cac) = (env_or("SOD_NX", 400), env_or("SOD_CAC", 0.5));
    let which: String = env_or("TUBE", "sod".to_string());
    let o = match which.as_str() {
        "lax" => run_lax(nx, cac),
        "mach3" => run_mach3(nx, cac),
        _ => run_sod(nx, cac),
    };
    report(&which, &o);
    if let Ok(path) = std::env::var("SOD_CSV") {
        let mut out = String::from("x;rho;u;p;rho_exact;u_exact;p_exact\n");
        for (x, a, b) in &o.prof {
            out += &format!("{x};{};{};{};{};{};{}\n", a.rho, a.u, a.p, b.rho, b.u, b.p);
        }
        std::fs::write(path, out).unwrap();
    }
}

/// Une seule masse de face (FORLATER.md, S1) : la projection divise ∇p par Σ m, la masse que transporte la quantité de mouvement.
/// Le tube de Sod (400 mailles, (|u| + c) dt/dx = 0.5) converge alors vers la bonne solution faible : plateau de pression à 0.1 %,
/// masse volumique derrière le choc à 0.1 % de Rankine–Hugoniot, choc à moins d'une maille de sa place exacte, quantité de
/// mouvement égale à l'impulsion des parois, masse et énergie gardées à l'arrondi. Avec Σ m / V, le choc allait 1.1 % trop vite
/// (plateau −0.7 %, quantité de mouvement +0.9 %), et l'écart ne diminuait pas avec la maille.
#[test]
fn a_shock_tube_conserves_momentum_and_energy_and_matches_the_exact_solution() {
    let o = run_sod(400, 0.5);
    let ex = &o.ex;
    let xs = 0.5 + ex.right_shock_speed().unwrap() * o.t;
    eprintln!(
        "Sod 400 mailles : plateau p {:+.2e}, ρ* droite {:+.2e}, choc à {:?} m (exact {xs:.5}), quantité de mouvement {:+.2e}, masse {:+.2e}, énergie {:+.2e}",
        o.p_pl / ex.p_star - 1.0,
        o.rho_r / ex.rho_star_r() - 1.0,
        o.x_shock,
        o.mom_err,
        o.mass_err,
        o.energy_err
    );
    assert!((o.p_pl / ex.p_star - 1.0).abs() < 1e-3, "plateau de pression {} pour {}", o.p_pl, ex.p_star);
    assert!((o.u_pl / ex.u_star - 1.0).abs() < 1e-3, "plateau de vitesse {} pour {}", o.u_pl, ex.u_star);
    assert!((o.rho_r / ex.rho_star_r() - 1.0).abs() < 1e-3, "ρ derrière le choc {} pour {}", o.rho_r, ex.rho_star_r());
    let x_shock = o.x_shock.expect("choc introuvable");
    assert!((x_shock - xs).abs() < o.dx, "choc à {x_shock} m pour {xs} m");
    assert!(o.mom_err.abs() < 1e-9 && o.mom_err_rho.abs() < 1e-9, "quantité de mouvement {:e} / {:e}", o.mom_err, o.mom_err_rho);
    assert!(o.mass_err.abs() < 1e-12 && o.energy_err.abs() < 1e-12, "masse {:e}, énergie {:e}", o.mass_err, o.energy_err);
    assert_eq!(o.redone, (0, 0), "pas refaits");
    assert_eq!(o.pw_clip, 0.0, "travail de pression écrêté");
}

/// Borne acoustique du pas (FORLATER.md S2, réglage `cfl_acoustique`) : les tubes de Lax (choc et contact forts, gaz de gauche en
/// mouvement) et de Mach 3 (choc de Mach 3, air derrière lui à 2.7 fois sa température) suivent leur solution exacte — plateaux
/// à 0.1 %, choc à moins d'une maille —, masse et énergie gardées à l'arrondi, quantité de mouvement égale à l'impulsion des
/// parois.
/// Tube de Mach 3 : un pas refait au départ — à la membrane (60 bar contre 1), le gaz moteur qui entre dans la première maille
/// d'air y occupe, à sa pression, 7 fois sa place, au-delà de la compression qu'un pas peut faire (γ/(γ − 1) ≈ 3.5 avec le
/// travail de pression du pas, BUGFIXES.md) ; le pas refait au quart passe. La densité du gaz moteur détendu reste 1 % basse
/// (erreur d'entropie du départ, comme celle de Sod, 0.5 %).
#[test]
fn lax_and_mach_3_shock_tubes_follow_their_exact_solutions_with_the_acoustic_bound() {
    for (name, o) in [("Lax", run_lax(400, 0.5)), ("Mach 3", run_mach3(400, 0.5))] {
        report(name, &o);
        let ex = &o.ex;
        let xs = o.x0 + ex.right_shock_speed().unwrap() * o.t;
        assert!((o.cour_max - 0.5).abs() < 0.02, "{name} : Courant acoustique {}", o.cour_max);
        assert!((o.p_pl / ex.p_star - 1.0).abs() < 1e-3, "{name} : plateau de pression {} pour {}", o.p_pl, ex.p_star);
        assert!((o.u_pl / ex.u_star - 1.0).abs() < 1e-3, "{name} : plateau de vitesse {} pour {}", o.u_pl, ex.u_star);
        assert!((o.rho_r / ex.rho_star_r() - 1.0).abs() < 1e-3, "{name} : ρ derrière le choc {} pour {}", o.rho_r, ex.rho_star_r());
        assert!((o.rho_l / ex.rho_star_l() - 1.0).abs() < 1.5e-2, "{name} : ρ du gaz détendu {} pour {}", o.rho_l, ex.rho_star_l());
        let x_shock = o.x_shock.expect("choc introuvable");
        assert!((x_shock - xs).abs() < o.dx, "{name} : choc à {x_shock} m pour {xs} m");
        assert!(o.mom_err.abs() < 1e-6 && o.mom_err_rho.abs() < 1e-6, "{name} : quantité de mouvement {:e}", o.mom_err);
        let (m, e) = (o.mass_err, o.energy_err);
        assert!(m.abs() < 1e-12 && e.abs() < 1e-12, "{name} : masse {m:e}, énergie {e:e}");
        assert_eq!(o.pw_clip, 0.0, "{name} : travail de pression écrêté");
        assert!(o.redone.1 == 0 && o.redone.0 <= if name == "Lax" { 0 } else { 1 }, "{name} : pas refaits {:?}", o.redone);
    }
    // contact de Lax (rapport de masses volumiques 3.8), à moins d'une maille
    let o = run_lax(400, 0.5);
    let xc = o.x0 + o.ex.u_star * o.t;
    assert!((o.x_contact.unwrap() - xc).abs() < o.dx, "contact à {:?} pour {xc}", o.x_contact);
}


/// Tube de longueur 1 m, `nx` mailles, état uniforme (ρ, u, p) d'air, réglages des écoulements rapides (borne acoustique 0.5,
/// limite de vitesse et température maximale relevées)
fn fast_tube(nx: usize, rho: f64, u: f64, p: f64) -> (MultiphaseSim, usize) {
    let (mut s, air) = air_tube(nx, 4, 1.0 / nx as f64);
    set_pt(&mut s, air, |_| (p, p / (rho * R_AIR)));
    for j in 0..s.ny {
        for i in 1..s.nx {
            let f = s.uidx(i, j);
            s.u[f] = u;
        }
    }
    (s.cfl_acoustic, s.speed_limit, s.t_max) = (0.5, 5000.0, 1e4);
    (s, air)
}

/// avance jusqu'à `t_end` (pas bornés pour finir à l'heure)
fn run_to(s: &mut MultiphaseSim, t_end: f64) -> usize {
    let dt_free = s.dt_max;
    let mut steps = 0;
    while s.time < t_end - 1e-15 {
        s.dt_max = dt_free.min(t_end - s.time);
        assert!(s.step() > 0.0, "le calcul s'arrête à t = {}", s.time);
        steps += 1;
    }
    steps
}

/// moyenne d'une grandeur de la rangée du milieu entre x = a et x = b
fn row_mean(s: &MultiphaseSim, a: f64, b: f64, f: impl Fn(usize) -> f64) -> f64 {
    let j = s.ny / 2;
    let v: Vec<f64> = (0..s.nx).filter(|&i| (a..b).contains(&s.center(i, j).0)).map(|i| f(s.idx(i, j))).collect();
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

/// Choc fort (FORLATER.md S3, S4) : de l'air à 293.15 K et 1 bar entre par le bord droit à 2830 m/s (Mach 8.3, entrée
/// supersonique : vitesse, température et pression imposées) et frappe la paroi de gauche ; le choc réfléchi, de Mach 10 dans
/// l'air qui arrive, laisse derrière lui l'air au repos à 6000 K et 116 bar. Mesuré à 0.5 ms (400 mailles par mètre) contre la
/// solution exacte (problème de Riemann symétrique) : plateau, position du choc, masse entrée.
#[test]
fn a_mach_10_reflected_shock_matches_rankine_hugoniot() {
    let (t1, p1, u_in) = (293.15, 1e5, 2830.0);
    let rho1 = p1 / (R_AIR * t1);
    let (mut s, air) = fast_tube(400, rho1, -u_in, p1);
    s.bc[1] = super::multiphase::Bc::Wall;
    s.inlet[1] = Some(super::mp_cells::MpInlet { vx: -u_in, vy: 0.0, phase: air, temp: t1, offset: 0, p: p1, free: false });
    let m0 = s.total_mass_all();
    let t_end = 0.5e-3;
    let steps = run_to(&mut s, t_end);
    let ex = tube_exact(Prim { rho: rho1, u: u_in, p: p1 }, Prim { rho: rho1, u: -u_in, p: p1 });
    let sh = ex.right_shock_speed().unwrap() * s.time;
    let (p_pl, r_pl) = (row_mean(&s, 0.3 * sh, 0.8 * sh, |c| s.p[c]), row_mean(&s, 0.3 * sh, 0.8 * sh, |c| s.rho_mix[c]));
    let t_pl = row_mean(&s, 0.3 * sh, 0.8 * sh, |c| s.temp[c]);
    let t_exact = ex.p_star / (ex.rho_star_r() * R_AIR);
    let j = s.ny / 2;
    let half = 0.5 * (ex.p_star + p1);
    let pj = |i: usize| s.p[s.idx(i, j)];
    let x_shock = (1..s.nx).rev().find(|&i| pj(i - 1) >= half && pj(i) < half).map(|i| i as f64 * s.dx).unwrap();
    let inflow: f64 = s.boundary_flux.iter().sum();
    let mass_err = (s.total_mass_all() - m0 - inflow) / s.total_mass_all();
    eprintln!(
        "Mach 10 réfléchi : {steps} pas ; plateau p {:.4e} (exact {:.4e}, {:+.2} %), ρ {:.4} ({:.4}, {:+.2} %), T {:.0} K ({:.0}) ; \
         choc à {x_shock:.4} m (exact {sh:.4}) ; masse {mass_err:+.1e} ; pas refaits {} + {}, écrêtages {}",
        p_pl, ex.p_star, 100.0 * (p_pl / ex.p_star - 1.0), r_pl, ex.rho_star_r(), 100.0 * (r_pl / ex.rho_star_r() - 1.0), t_pl, t_exact,
        s.diag.rollback_state, s.diag.rollback_courant, s.diag.pw_clipped
    );
    assert!((p_pl / ex.p_star - 1.0).abs() < 1e-2, "plateau de pression {p_pl} pour {}", ex.p_star);
    assert!((r_pl / ex.rho_star_r() - 1.0).abs() < 2e-2, "ρ derrière le choc {r_pl} pour {}", ex.rho_star_r());
    assert!((x_shock - sh).abs() < 2.0 * s.dx, "choc à {x_shock} pour {sh}");
    assert!(mass_err.abs() < 1e-10, "masse {mass_err:e}");
}

/// Problème « 1-2-3 » (Toro 2009, essai 2) : deux détentes qui s'écartent laissent au milieu un quasi-vide (p* = 189 Pa pour
/// 0.4 bar). Air à 0.25 kg/m³, 0.4 bar (557 K), ±1265 m/s ; sorties libres aux deux bouts (le gaz y sort à Mach 2.8 : rien ne
/// revient). Mesuré à 0.237 ms : pression et vitesse le long du tube contre la solution exacte, masse et énergie sorties.
#[test]
fn the_123_problem_empties_its_middle_and_its_free_outlets_reflect_nothing() {
    let (rho0, p0, u0) = (0.25, 0.4e5, 2.0 * (1e5f64 / 0.25).sqrt());
    let (mut s, air) = fast_tube(400, rho0, 0.0, p0);
    let _ = air;
    for j in 0..s.ny {
        for i in 1..s.nx {
            let x = i as f64 * s.dx;
            let f = s.uidx(i, j);
            s.u[f] = if (x - 0.5).abs() < 0.5 * s.dx { 0.0 } else if x < 0.5 { -u0 } else { u0 };
        }
    }
    for side in [0, 1] {
        s.bc[side] = super::multiphase::Bc::Wall;
        let phase = s.ambient_phase;
        s.inlet[side] = Some(super::mp_cells::MpInlet { vx: 0.0, vy: 0.0, phase, temp: 293.15, offset: 0, p: f64::NAN, free: true });
    }
    let m0 = s.total_mass_all();
    let t_end = 0.15 / (1e5f64 / 0.25).sqrt();
    let steps = run_to(&mut s, t_end);
    let ex = tube_exact(Prim { rho: rho0, u: -u0, p: p0 }, Prim { rho: rho0, u: u0, p: p0 });
    let j = s.ny / 2;
    let (mut err_p, mut err_u) = (0.0, 0.0);
    for i in 0..s.nx {
        let x = s.center(i, j).0;
        let e = ex.sample((x - 0.5) / s.time);
        let u = 0.5 * (s.u[s.uidx(i, j)] + s.u[s.uidx(i + 1, j)]);
        err_p += (s.p[s.idx(i, j)] - e.p).abs() * s.dx / p0;
        err_u += (u - e.u).abs() * s.dx / (2.0 * u0);
    }
    let p_mid = s.p[s.idx(s.nx / 2, j)];
    let out: f64 = s.boundary_flux.iter().sum();
    let mass_err = (s.total_mass_all() - m0 - out) / m0;
    // bords : l'état de départ, à l'écart près que la détente de droite étale en aval (balayage PLIC dans l'ordre des indices :
    // −5e-5 à 12 mailles du bord droit, −1e-13 à gauche, BUGFIXES.md ; −3e-3 et −6e-5 sans la pression aux faces) ; l'écart
    // décroît jusqu'au bord, rien n'y est réfléchi
    let dev = |i: usize| (s.p[s.idx(i, j)] / p0 - 1.0).abs();
    let (first, last) = (0, s.nx - 1);
    let edge = |x: f64| s.p[s.idx((x * s.nx as f64) as usize, j)] / p0 - 1.0;
    eprintln!(
        "1-2-3 : {steps} pas ; p au milieu {p_mid:.1} Pa (exact {:.1}) ; écarts L1 p {err_p:.4}, u {err_u:.4} ; masse {mass_err:+.1e} \
         (sortie {:.3} de la masse) ; bords {:+.1e} {:+.1e} ; pas refaits {} + {}, écrêtages {}",
        ex.p_star, -out / m0, edge(0.03), edge(0.97), s.diag.rollback_state, s.diag.rollback_courant, s.diag.pw_clipped
    );
    assert!(err_p < 0.02 && err_u < 0.02, "écarts L1 p {err_p}, u {err_u}");
    assert!(p_mid < 0.05 * p0, "le milieu ne se vide pas : {p_mid} Pa");
    assert!(dev(first) < 1e-3 && dev(last) < 1e-3, "état des mailles du bord : {:e}, {:e}", dev(first), dev(last));
    assert!(dev(first) <= dev(first + 8) && dev(last) <= dev(last - 8), "un bord libre réfléchit");
    assert!(mass_err.abs() < 1e-10, "masse {mass_err:e}");
}

// ------------------------------------------------------------------------------------------------ validations 2D (S5)

/// Protocole d'exemple d'`experiences/`, des paramètres réécrits (« paramètre NOM = valeur »), mené jusqu'au bout sur le CPU.
fn run_example(file: &str, set: &[(&str, &str)]) -> super::mp_experiment::Runner {
    use super::mp_experiment::{RunState, Runner};
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("experiences");
    let mut text = std::fs::read_to_string(dir.join(file)).unwrap();
    for (name, value) in set {
        let head = format!("paramètre {name} = ");
        let at = text.find(&head).unwrap_or_else(|| panic!("{file} : pas de « {head} »"));
        let end = text[at..].find('\n').map_or(text.len(), |e| at + e);
        text.replace_range(at..end, &format!("{head}{value}"));
    }
    let mut ps = super::mp_script::parse_all_in(&text, &dir).unwrap_or_else(|e| panic!("{file} : {e:?}"));
    let mut r = Runner::new(ps.remove(0), &dir, None, Some(false)).unwrap_or_else(|e| panic!("{file} : {e}"));
    loop {
        match r.advance(std::time::Duration::from_secs(3600)).clone() {
            RunState::Running => {}
            RunState::Paused(_) => r.resume(),
            RunState::Finished => return r,
            RunState::Failed(e) => panic!("{file} : {e}\n{}", r.log.join("\n")),
        }
    }
}

/// Angle β du choc oblique faible d'un dièdre d'angle θ à Mach M (relation θ–β–M, gaz parfait de rapport γ) : racine de
/// tan θ = 2 cot β (M² sin²β − 1) / (M² (γ + cos 2β) + 2) entre l'angle de Mach et le β du θ maximal (bissection).
fn oblique_shock_angle(m: f64, theta: f64, g: f64) -> f64 {
    let f = |b: f64| 2.0 / b.tan() * (m * m * b.sin().powi(2) - 1.0) / (m * m * (g + (2.0 * b).cos()) + 2.0) - theta.tan();
    // θ(β) croît de 0 (angle de Mach) jusqu'à son maximum : bissection sur la branche faible
    let (mut lo, mut hi) = ((1.0 / m).asin() + 1e-9, std::f64::consts::FRAC_PI_2);
    let bm = (0..2000).map(|k| lo + (hi - lo) * k as f64 / 2000.0).max_by(|a, b| f(*a).total_cmp(&f(*b))).unwrap();
    hi = bm;
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > 0.0 { hi = mid } else { lo = mid }
    }
    0.5 * (lo + hi)
}

/// Choc oblique sur un dièdre (FORLATER.md S5, `experiences/diedre.exp`) : Mach 3, rampe de 15° (corps fixe aux bords lissés),
/// 160 × 80 mailles de 6.25 mm. L'angle du choc, relevé sur le saut de pression des rangées de 6 à 26 cm, et la pression derrière
/// lui, le long de la rampe, contre la relation θ–β–M et Rankine–Hugoniot : β = 32.24° et p₂ = 2.82 p₁. Schéma du premier ordre :
/// β 34.44° et p₂ +3.5 % à 6.25 mm, 33.24° et +1.5 % à 3.125 mm (`MAILLE_FINE`) — l'écart diminue de moitié avec la maille.
#[test]
fn an_oblique_shock_on_a_wedge_follows_the_theta_beta_mach_relation() {
    let fine = std::env::var("MAILLE_FINE").is_ok();
    let (tol_b, tol_p) = if fine { (1.2, 0.02) } else { (2.5, 0.045) };
    let r = if fine {
        run_example("diedre.exp", &[("NX", "320"), ("NY", "160"), ("MAILLE", "3.125 mm"), ("DUREE", "3 ms")])
    } else {
        run_example("diedre.exp", &[("NX", "160"), ("NY", "80"), ("MAILLE", "6.25 mm"), ("DUREE", "3 ms")])
    };
    let s = &r.sim;
    let (m, theta, x0, p1) = (3.0, 15f64.to_radians(), 0.25, 1e5);
    let beta = oblique_shock_angle(m, theta, G_AIR);
    let mn2 = (m * beta.sin()).powi(2);
    let p2 = p1 * (1.0 + 2.0 * G_AIR / (G_AIR + 1.0) * (mn2 - 1.0));
    // pied du saut de pression de chaque rangée, au-dessus de la rampe
    let half = 0.5 * (p1 + p2);
    let mut pts = vec![];
    for j in 0..s.ny {
        let y = (j as f64 + 0.5) * s.dx;
        if !(0.06..0.26).contains(&y) {
            continue;
        }
        let row: Vec<(f64, f64)> = (0..s.nx).map(|i| ((i as f64 + 0.5) * s.dx, s.p[s.idx(i, j)])).collect();
        if let Some(w) = row.windows(2).find(|w| w[0].0 > x0 && w[0].1 < half && w[1].1 >= half) {
            pts.push((y, w[0].0 + (w[1].0 - w[0].0) * (half - w[0].1) / (w[1].1 - w[0].1)));
        }
    }
    let n = pts.len() as f64;
    let (my, mx) = (pts.iter().map(|q| q.0).sum::<f64>() / n, pts.iter().map(|q| q.1).sum::<f64>() / n);
    let slope = pts.iter().map(|q| (q.0 - my) * (q.1 - mx)).sum::<f64>() / pts.iter().map(|q| (q.0 - my).powi(2)).sum::<f64>();
    let beta_sim = (1.0 / slope).atan();
    // pression derrière le choc, deux mailles au-dessus de la rampe, de 10 à 40 cm de sa pointe
    let mut ps = vec![];
    for i in 0..s.nx {
        let x = (i as f64 + 0.5) * s.dx;
        if (x0 + 0.1..x0 + 0.4).contains(&x) {
            let j = (((x - x0) * theta.tan()) / s.dx).floor() as usize + 2;
            ps.push(s.p[s.idx(i, j)]);
        }
    }
    let p2_sim = ps.iter().sum::<f64>() / ps.len() as f64;
    eprintln!(
        "dièdre Mach 3, 15° : β {:.2}° (θ–β–M {:.2}°, {} rangées), p₂ {:.4e} Pa ({:.4e}, {:+.2} %)",
        beta_sim.to_degrees(), beta.to_degrees(), pts.len(), p2_sim, p2, 100.0 * (p2_sim / p2 - 1.0)
    );
    assert!(pts.len() >= 10, "choc introuvable : {pts:?}");
    assert!((beta_sim - beta).to_degrees().abs() < tol_b, "β {} pour {}", beta_sim.to_degrees(), beta.to_degrees());
    assert!((p2_sim / p2 - 1.0).abs() < tol_p, "p₂ {p2_sim} pour {p2}");
}

/// Tuyère de Laval plane (FORLATER.md S5, `experiences/tuyere_laval.exp`) : réservoir à 10 bar et 293 K, col de 2 cm, sortie de
/// 4 cm, mailles de 2 mm. Débit bloqué au col (47.2 kg/s/m en écoulement unidimensionnel) et Mach de sortie de la relation
/// aire–Mach (2.20), relevés sur la dernière milliseconde d'un régime établi. Mesuré : débit −7.4 % et Mach 1.97 à 2 mm, −6.0 %
/// et 2.08 à 1 mm (`MAILLE_FINE`) ; extrapolés (Richardson, premier ordre) : −4.5 % — le coefficient de décharge d'un col plan à
/// angle vif, ~0.96 — et Mach 2.19. (Densité transportée prise à la donneuse, avant la pression aux faces : −6.3 % et −5.1 %. Dans
/// la détente du col, ρ décroît vers l'aval : la donneuse surestimait le flux ρ u de la face, ce qui compensait en partie la
/// couche de paroi du premier ordre le long des parois inclinées.)
#[test]
fn a_laval_nozzle_chokes_and_reaches_its_area_mach_number() {
    let r = if std::env::var("MAILLE_FINE").is_ok() {
        run_example("tuyere_laval.exp", &[("MAILLE", "1 mm"), ("NX", "250"), ("NY", "80"), ("X_RES", "3 cm"), ("DUREE", "3 ms")])
    } else {
        run_example("tuyere_laval.exp", &[("MAILLE", "2 mm"), ("NX", "125"), ("NY", "40"), ("X_RES", "3 cm"), ("DUREE", "3 ms")])
    };
    let s = &r.sim;
    let (p0, t0, h_col) = (1e6, 293.15, 0.01);
    let g = G_AIR;
    let m_dot = 2.0 * h_col * p0 * (g / (R_AIR * t0)).sqrt() * (2.0 / (g + 1.0)).powf((g + 1.0) / (2.0 * (g - 1.0)));
    // Mach de sortie : A/A* = 2, branche supersonique (bissection)
    let area = |m: f64| (2.0 / (g + 1.0) * (1.0 + 0.5 * (g - 1.0) * m * m)).powf((g + 1.0) / (2.0 * (g - 1.0))) / m;
    let (mut lo, mut hi) = (1.0, 5.0);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if area(mid) < 2.0 { lo = mid } else { hi = mid }
    }
    let m_exit = 0.5 * (lo + hi);
    let col = |name: &str| r.columns.iter().position(|c| c.starts_with(name)).unwrap_or_else(|| panic!("colonne {name} : {:?}", r.columns));
    let last = |k: usize| {
        let v: Vec<f64> = r.rows.iter().rev().take(10).map(|row| row[k]).collect();
        v.iter().sum::<f64>() / v.len() as f64
    };
    let (q_col, q_out) = (last(col("débit au col")), last(col("débit en sortie")));
    let (pe, ue, te) = (last(col("p sortie")), last(col("vx sortie")), last(col("T sortie")));
    let mach = ue / (g * R_AIR * te).sqrt();
    eprintln!(
        "tuyère : débit au col {q_col:.2} kg/s/m, en sortie {q_out:.2} (bloqué {m_dot:.2}, {:+.2} %) ; sortie : Mach {mach:.3} (aire–Mach {m_exit:.3}), p {pe:.0} Pa",
        100.0 * (q_col / m_dot - 1.0)
    );
    let (tol_q, tol_m) = if std::env::var("MAILLE_FINE").is_ok() { (0.065, 0.06) } else { (0.08, 0.11) };
    assert!((q_col / m_dot - 1.0).abs() < tol_q && (q_out / q_col - 1.0).abs() < 0.01, "débits {q_col}, {q_out} pour {m_dot}");
    assert!((mach / m_exit - 1.0).abs() < tol_m, "Mach de sortie {mach} pour {m_exit}");
    assert!(s.diag.rollback_state + s.diag.rollback_courant < 20, "pas refaits {}", s.diag.rollback_state);
}

/// Marche à Mach 3 (Woodward & Colella 1984, FORLATER.md S5, `experiences/marche_mach3.exp`), 40 mailles sur la hauteur : devant
/// la marche, au fond, l'air s'arrête derrière le choc détaché à la pression d'arrêt de Rayleigh (12.1 p₁ à Mach 3).
#[test]
fn the_mach_3_step_stops_the_flow_at_the_rayleigh_pitot_pressure() {
    let r = run_example("marche_mach3.exp", &[("NY", "40")]);
    let g = G_AIR;
    let m: f64 = 3.0;
    // pression d'arrêt derrière un choc droit (formule de Rayleigh)
    let pitot = (0.5 * (g + 1.0) * m * m).powf(g / (g - 1.0)) * ((g + 1.0) / (2.0 * g * m * m - (g - 1.0))).powf(1.0 / (g - 1.0));
    // le long de la face de la marche (la rangée de mailles juste devant elle) : la plus haute pression, au point d'arrêt
    let s = &r.sim;
    let (l, ny) = (0.1, s.ny);
    let i_face = (0.6 * l / s.dx).round() as usize - 1;
    let p_face = (0..ny).filter(|&j| ((j as f64 + 0.5) * s.dx) < 0.2 * l).map(|j| s.p[s.idx(i_face, j)]).fold(0.0, f64::max);
    eprintln!("marche Mach 3 : point d'arrêt {:.3} p₁ (Rayleigh {pitot:.3} p₁), {} pas", p_face / 1e5, s.step_count);
    assert!((p_face / 1e5 / pitot - 1.0).abs() < 0.03, "pression d'arrêt {} p₁ pour {pitot}", p_face / 1e5);
}

/// Résonateur de Helmholtz plan (FORLATER.md A5, `experiences/resonateur_helmholtz.exp`) : cavité de 10 × 10 cm, col de 2 cm de
/// large et de long, bords non réfléchissants, schéma θ = 0.51 (à θ = ½, le bruit des coins du col grandit et le calcul diverge
/// vers 8 ms), mailles de 2.5 mm. La pression de la cavité oscille à
/// f = (c/2π) √(W/(S L_eff)) : 315.7 Hz mesurés (`son`), soit L_eff = L + 2δ, δ = 1.00 W — la correction d'extrémité d'une
/// fente plane est de l'ordre de sa largeur (logarithmique en 2D, ≈ 1.4 W côté rayonnement à cette fréquence) ; sans correction,
/// 546 Hz. Le son rayonné sort : l'amplitude décroît (rayonnement et viscosité), sans bruit qui grandit.
#[test]
fn a_helmholtz_resonator_rings_at_its_frequency() {
    let r = run_example("resonateur_helmholtz.exp", &[]);
    let col = |name: &str| r.columns.iter().position(|c| c.starts_with(name)).unwrap();
    let k = col("p cavité");
    let samples: Vec<(f64, f64)> = r.rows.iter().map(|row| (row[0], row[k])).collect();
    let a = super::mp_sound::analyse(&samples).unwrap();
    let (f, _) = a.peak.unwrap();
    let c = (G_AIR * R_AIR * 293.15).sqrt();
    let (w, s, l) = (0.02, 0.01, 0.02);
    let l_eff = w / (s * (2.0 * std::f64::consts::PI * f / c).powi(2));
    let delta = 0.5 * (l_eff - l) / w;
    // enveloppe : |p′| max des 3 premières et des 3 dernières millisecondes
    let env = |t0: f64, t1: f64| samples.iter().filter(|(t, _)| (t0..t1).contains(t)).map(|(_, p)| (p - 101325.0).abs()).fold(0.0, f64::max);
    let (first, last) = (env(0.0, 3e-3), env(27e-3, 30.1e-3));
    eprintln!(
        "Helmholtz : pic à {f:.1} Hz, L_eff {:.2} cm (δ = {delta:.2} W) ; |p′| {first:.0} Pa → {last:.0} Pa ; {} pas",
        100.0 * l_eff,
        r.sim.steps_done()
    );
    assert!((0.6..1.4).contains(&delta), "correction d'extrémité {delta} W (pic à {f} Hz)");
    assert!(last < 0.5 * first, "le son ne décroît pas : {first} → {last} Pa");
    assert!(r.sim.steps_done() < 700, "pas refaits ou réduits : {}", r.sim.steps_done());
    assert!(r.log.iter().any(|l| l.contains("son « p cavité")), "relevé du son absent du journal");
}

/// Son dans l'eau (FORLATER.md A5) : onde stationnaire de 1 kPa dans un tube d'eau fermé de 1 m (100 mailles), θ = 0.51,
/// c dt/dx = 1 : sa fréquence est celle de la loi de Tait, c = √(n (p + B)/ρ) = 1483 m/s à 20 °C — 741 Hz (grille et pas
/// compris : 741.48 Hz mesurés pour 741.48) —, et elle garde 0.998 de son amplitude par période, comme dans l'air.
#[test]
fn sound_travels_in_water_at_the_tait_speed() {
    let (r, f, de, r_th, f_th) = standing_wave_in(true, 0.51, 1.0, 10.0);
    eprintln!("eau : {r:.5} par période (schéma {r_th:.5}), f {f:.2} Hz ({f_th:.2}), énergie {de:+.1e}");
    assert!((f / f_th - 1.0).abs() < 1e-3, "{f} Hz pour {f_th}");
    assert!((r / r_th - 1.0).abs() < 2e-3, "{r} par période pour {r_th}");
    assert!(de.abs() < 1e-12, "énergie {de:e}");
}

/// Énergie exacte au schéma θ (BUGFIXES.md § 2, faces fixes) : le tube de Lax à θ = 0.6 garde son énergie totale à 1e-12 près
/// (3.5e-10 avant que l'énergie cinétique entrée dans les faces des murs ne soit rendue en chaleur), avec ses plateaux.
#[test]
fn a_shock_tube_keeps_its_energy_with_the_theta_scheme() {
    TUBE_THETA.with(|t| t.set(0.6));
    let o = run_lax(400, 0.5);
    TUBE_THETA.with(|t| t.set(1.0));
    eprintln!("Lax à θ = 0.6 : masse {:+.1e}, énergie {:+.1e}", o.mass_err, o.energy_err);
    assert!(o.mass_err.abs() < 1e-12 && o.energy_err.abs() < 1e-12, "masse {:e}, énergie {:e}", o.mass_err, o.energy_err);
}

