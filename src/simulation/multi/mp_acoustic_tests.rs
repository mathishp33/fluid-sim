//! Essais de référence de l'acoustique et des chocs (docs/FORLATER.md, « Acoustique et supersonique ») : ce que le schéma fait
//! aujourd'hui d'une onde sonore et d'un choc, mesuré contre la théorie. Diagnostics ignorés, qui impriment leurs mesures :
//!
//! `cargo test --release -- --ignored --nocapture acoustic_standing_wave_probe sod_shock_tube_probe` ; essai : le tube de Sod
//! depuis la masse de face unique (S1).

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
/// nombres de Courant acoustiques C = c dt/dx, comparés au schéma d'Euler implicite (même mode, même pas) : par pas, le
/// facteur d'amplification λ = 1/(1 + i a), a = ω_h dt, ω_h = (2c/dx) sin(k dx/2) la pulsation de la grille MAC.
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
    eprintln!("onde stationnaire : {nx} mailles, c = {c:.2} m/s, f exacte c/2L = {:.3} Hz, f de la grille = {:.3} Hz", c / (2.0 * len), wh / (2.0 * std::f64::consts::PI));
    eprintln!("     C |  pas/période | rapport par période : mesuré   Euler implicite |  f mesurée   f Euler impl. (Hz) | énergie");
    for cc in list.split(',').filter_map(|v| v.trim().parse::<f64>().ok()) {
        let (mut s, air) = air_tube(nx, 4, dx);
        // onde isentropique : T = T0 (p/p0)^((γ−1)/γ)
        set_pt(&mut s, air, |x| {
            let p = p0 + amp * (k * x).cos();
            (p, t0 * (p / p0).powf((G_AIR - 1.0) / G_AIR))
        });
        let dt = cc * dx / c;
        s.dt_max = dt;
        let period = 2.0 * std::f64::consts::PI / wh;
        let t_end = 4.0 * period;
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
        let a = wh * dt;
        let ratio_be = (1.0 + a * a).powf(-0.5 * period / dt);
        let f_be = a.atan() / dt / (2.0 * std::f64::consts::PI);
        eprintln!(
            "{cc:6.2} | {:12.1} | {:27.4} {:17.4} | {f_meas:10.3} {f_be:13.3}      | {:+.2e}",
            period / dt,
            ratio,
            ratio_be,
            (total_energy(&s) - e0) / e0
        );
    }
}

/// Tube à choc de Sod (1978) : tube d'air de 1 m, membrane au milieu, 1 bar et 1.2 kg/m³ à gauche, 0.1 bar et 0.15 kg/m³ à
/// droite, `nx` mailles, au bout de 0.55 ms ; `c_ac` : nombre de Courant acoustique (|u| + c) dt/dx visé (0 : le pas libre du
/// solveur, borné par l'advection). Profils comparés à la solution exacte (choc, contact, détente), conservation de la masse, de la
/// quantité de mouvement et de l'énergie.
struct Sod {
    nx: usize,
    dx: f64,
    t: f64,
    steps: usize,
    cour_max: f64,
    ex: Riemann,
    /// (x, état calculé, état exact) au milieu du tube
    prof: Vec<(f64, Prim, Prim)>,
    /// plateaux mesurés au milieu de leur étendue exacte : p, u, ρ* à gauche et à droite du contact
    p_pl: f64,
    u_pl: f64,
    rho_l: f64,
    rho_r: f64,
    /// choc : dernière maille (depuis la droite) où p dépasse la moitié du saut ; contact : là où ρ passe le milieu des plateaux
    x_shock: Option<f64>,
    x_contact: Option<f64>,
    /// quantité de mouvement rapportée à l'impulsion des parois, faces pesées par Σ m et par `rho_mix`, moins 1
    mom_err: f64,
    mom_err_rho: f64,
    mass_err: f64,
    energy_err: f64,
    pw_clip: f64,
    redone: u64,
}

fn run_sod(nx: usize, c_ac: f64) -> Sod {
    let (mut s, air) = air_tube(nx, 4, 1.0 / nx as f64);
    let (l, r) = (Prim { rho: 1.2, u: 0.0, p: 1e5 }, Prim { rho: 0.15, u: 0.0, p: 1e4 });
    set_pt(&mut s, air, |x| if x < 0.5 { (l.p, l.p / (l.rho * R_AIR)) } else { (r.p, r.p / (r.rho * R_AIR)) });
    let ex = Riemann::new(l, r, G_AIR);
    let (e0, m0) = (total_energy(&s), s.total_mass_all());
    let t_end = 0.55e-3;
    let dt_free = s.dt_max;
    let (mut steps, mut cour_max) = (0usize, 0.0f64);
    while s.time < t_end - 1e-15 {
        let sp = max_signal_speed(&s);
        let cap = if c_ac > 0.0 { c_ac * s.dx / sp } else { dt_free };
        s.dt_max = cap.min(t_end - s.time);
        let dt = s.step();
        cour_max = cour_max.max(sp * dt / s.dx);
        steps += 1;
    }
    let j = s.ny / 2;
    let t = s.time;
    let prof: Vec<(f64, Prim, Prim)> = (0..s.nx)
        .map(|i| {
            let c = s.idx(i, j);
            let x = s.center(i, j).0;
            let u = 0.5 * (s.u[s.uidx(i, j)] + s.u[s.uidx(i + 1, j)]);
            (x, Prim { rho: s.rho_mix[c], u, p: s.p[c] }, ex.sample((x - 0.5) / t))
        })
        .collect();
    let (xs, xt, xc) = (0.5 + ex.right_shock_speed().unwrap() * t, 0.5 + ex.left_fan_tail().unwrap() * t, 0.5 + ex.u_star * t);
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
    let x_contact = prof.windows(2).find(|w| w[0].0 > xt && w[0].1.rho >= half_r && w[1].1.rho < half_r).map(|w| {
        w[0].0 + (w[1].0 - w[0].0) * (w[0].1.rho - half_r) / (w[0].1.rho - w[1].1.rho)
    });
    // quantité de mouvement : les ondes n'ont pas encore atteint les bouts du tube, les parois ont poussé de (p_L − p_R) t H
    let (pm, pr) = momentum_x(&s);
    let imp = (l.p - r.p) * t * s.ny as f64 * s.dx;
    Sod {
        nx,
        dx: s.dx,
        t,
        steps,
        cour_max,
        ex,
        prof,
        p_pl,
        u_pl,
        rho_l,
        rho_r,
        x_shock,
        x_contact,
        mom_err: pm / imp - 1.0,
        mom_err_rho: pr / imp - 1.0,
        mass_err: s.total_mass_all() / m0 - 1.0,
        energy_err: (total_energy(&s) - e0) / e0,
        pw_clip: s.diag.pw_clip_energy,
        redone: s.diag.rollback_state + s.diag.rollback_courant,
    }
}

/// Le tube à choc de Sod, sonde : profils et bilans imprimés (`SOD_NX`, `SOD_CAC`, `SOD_CSV` : fichier des profils).
#[test]
#[ignore]
fn sod_shock_tube_probe() {
    let o = run_sod(env_or("SOD_NX", 400), env_or("SOD_CAC", 0.5));
    let ex = &o.ex;
    let (l, r) = (Prim { rho: 1.2, u: 0.0, p: 1e5 }, Prim { rho: 0.15, u: 0.0, p: 1e4 });
    let xs = 0.5 + ex.right_shock_speed().unwrap() * o.t;
    let xc = 0.5 + ex.u_star * o.t;
    let l1 = |f: &dyn Fn(&Prim) -> f64, scale: f64| o.prof.iter().map(|q| (f(&q.1) - f(&q.2)).abs()).sum::<f64>() * o.dx / scale;
    eprintln!("Sod : {} mailles, t = {:.4} ms, {} pas, (|u|+c) dt/dx max {:.2}", o.nx, o.t * 1e3, o.steps, o.cour_max);
    eprintln!("  plateau p   : {:9.1} Pa   exact {:9.1}   ({:+.2} %)", o.p_pl, ex.p_star, 100.0 * (o.p_pl / ex.p_star - 1.0));
    eprintln!("  plateau u   : {:9.2} m/s  exact {:9.2}   ({:+.2} %)", o.u_pl, ex.u_star, 100.0 * (o.u_pl / ex.u_star - 1.0));
    eprintln!("  ρ* gauche   : {:9.4}      exact {:9.4}   ({:+.2} %) (détente isentropique)", o.rho_l, ex.rho_star_l(), 100.0 * (o.rho_l / ex.rho_star_l() - 1.0));
    eprintln!("  ρ* droite   : {:9.4}      exact {:9.4}   ({:+.2} %) (Rankine–Hugoniot)", o.rho_r, ex.rho_star_r(), 100.0 * (o.rho_r / ex.rho_star_r() - 1.0));
    eprintln!("  choc        : x = {:?} m, exact {xs:.4} (vitesse exacte {:.1} m/s)", o.x_shock.map(|v| (v * 1e4).round() / 1e4), ex.right_shock_speed().unwrap());
    eprintln!("  contact     : x = {:?} m, exact {xc:.4}", o.x_contact.map(|v| (v * 1e4).round() / 1e4));
    eprintln!(
        "  écarts L1   : ρ {:.4}  u {:.4}  p {:.4} (rapportés aux sauts ; × longueur du tube en m)",
        l1(&|q| q.rho, l.rho - r.rho),
        l1(&|q| q.u, ex.u_star),
        l1(&|q| q.p, l.p - r.p)
    );
    eprintln!("  quantité de mouvement : pesée Σm {:+.2e}, pesée rho_mix {:+.2e} de l'impulsion des parois", o.mom_err, o.mom_err_rho);
    eprintln!("  masse {:+.2e}, énergie {:+.2e} (écrêtée {:.2e} J/m), pas refaits {}", o.mass_err, o.energy_err, o.pw_clip, o.redone);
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
    assert_eq!(o.redone, 0, "pas refaits");
    assert_eq!(o.pw_clip, 0.0, "travail de pression écrêté");
}
