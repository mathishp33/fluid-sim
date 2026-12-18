//! Tests des expériences reproductibles : lecture du script, zones, champs de valeurs, déroulement exact et reproductible, sorties,
//! ligne de commande.

use std::path::{Path, PathBuf};
use std::time::Duration;

use super::mp_experiment::{
    apply_action, fmt_num, initial_state, Action, BoundarySpec, FieldQty, FieldSource, Measure, Quantity, Reduce, RunState, Runner, Start, Step,
    Zone,
};
use super::mp_fields::{read_csv, Formula};
use super::mp_script::{insert_initial_line, parse, parse_all, parse_all_in, zone_text};
use super::mp_view::{brush_cells, build_scenario, MpScenario};
use super::multiphase::{Bc, MultiphaseSim};
use super::mp_video::legend_height;

fn proto(text: &str) -> super::mp_experiment::Protocol {
    match parse_all(text) {
        Ok(mut v) => v.remove(0),
        Err(e) => panic!("{}", e.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\n")),
    }
}

/// dossier temporaire propre à un test
fn tmp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("phasme-exp-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// exécute un protocole jusqu'au bout (les pauses sont reprises)
fn run_to_end(r: &mut Runner) {
    loop {
        match r.advance(Duration::from_secs(3600)).clone() {
            RunState::Running => {}
            RunState::Paused(_) => r.resume(),
            RunState::Finished => return,
            RunState::Failed(e) => panic!("échec : {e}\n{}", r.log.join("\n")),
        }
    }
}

fn run(text: &str, out: Option<PathBuf>) -> Runner {
    let mut r = Runner::new(proto(text), Path::new("."), out, Some(false)).unwrap_or_else(|e| panic!("{e}"));
    run_to_end(&mut r);
    r
}

#[test]
fn script_reads_commands_units_and_reports_errors_with_their_line() {
    let text = "\
# essai complet
départ scénario \"barrage\" grille 40 x 30 maille 1 cm gravité 9.81 m/s²
mesurer toutes les 10 ms : stats, T en (20 cm, 10 cm), moyenne p dans rect (0, 0) (0.1, 0.05), masse \"eau\" comme \"eau totale\"
remplir disque (0.2, 0.1) rayon 2 cm avec \"eau\" à 20 °C
température rect (0, 0) (0.4, 0.1) 350 K
solide rect (0.3, 0) (0.32, 0.05) \"acier\" isotherme 400 K
chauffer disque (0.1, 0.2) rayon 1 cm à 600 K pendant 0.5 s
accélérer rect (0, 0) (0.1, 0.05) de (5, 0) m/s² pendant 200 ms
vitesse point (0.2, 0.2) (0.5, -0.5) m/s
bord haut ouvert
bord gauche entrée (0.3, 0) m/s à 15 °C \"eau\"
champ T formule \"300 + 50*x/lx\" dans rect (0, 0) (0.4, 0.3)
champ fraction \"eau\" fichier \"f.csv\" origine bas
gravité (0, -9.81)
pas max 2 ms
simuler 1 s
marque \"fin de la chauffe\"
sauver état \"fin\"
simuler jusqu'à 2.5 s
";
    let p = proto(text);
    assert_eq!(p.start, Some((Start::Scenario { name: "barrage".into(), nx: 40, ny: 30, dx: 0.01, g: 9.81 }, 2)));
    assert_eq!(p.period, Some(0.01));
    assert_eq!(p.measures.len(), 4);
    assert_eq!(p.measures[1].0, Measure::Probe { q: Quantity::T, reduce: Reduce::At, zone: Zone::Point([0.2, 0.1]), label: None });
    assert!(matches!(&p.measures[2].0, Measure::Probe { q: Quantity::P, reduce: Reduce::Mean, .. }));
    assert!(matches!(&p.measures[3].0, Measure::Mass { label: Some(l), .. } if l == "eau totale"));
    let acts: Vec<&Action> = p.steps.iter().filter_map(|(s, _)| if let Step::Do(a) = s { Some(a) } else { None }).collect();
    match acts[0] {
        Action::Fill { zone: Zone::Disque { c, r }, fluid, temp, p: None } => {
            assert_eq!((*c, *r, fluid.as_str()), ([0.2, 0.1], 0.02, "eau"));
            assert!((temp.unwrap() - 293.15).abs() < 1e-9);
        }
        a => panic!("{a:?}"),
    }
    assert!(matches!(acts[3], Action::Heat { temp, duration: Some(d), .. } if *temp == 600.0 && *d == 0.5));
    assert!(matches!(acts[4], Action::Accelerate { a, duration: Some(d), .. } if *a == [5.0, 0.0] && (*d - 0.2).abs() < 1e-12));
    assert!(matches!(acts[5], Action::Velocity { v, .. } if *v == [0.5, -0.5]));
    assert!(matches!(acts[6], Action::Boundary { side: 3, spec: BoundarySpec::Open(p) } if *p == 101325.0));
    assert!(matches!(acts[7], Action::Boundary { side: 0, spec: BoundarySpec::Inlet { v, temp: Some(t), fluid: Some(f), p: None } } if *v == [0.3, 0.0] && (*t - 288.15).abs() < 1e-9 && f == "eau"));
    assert!(matches!(acts[8], Action::Field { qty: FieldQty::T, source: FieldSource::Formula(_), .. }));
    assert!(matches!(acts[9], Action::Field { qty: FieldQty::Fraction(_), source: FieldSource::File { top_origin: false, .. }, zone: Zone::Partout, .. }));
    assert!(matches!(acts[11], Action::DtMax(d) if (*d - 0.002).abs() < 1e-15));
    assert_eq!(p.steps.iter().filter(|(s, _)| matches!(s, Step::Simulate(d) if *d == 1.0)).count(), 1);
    assert!(matches!(p.steps.last().unwrap(), (Step::Until(t), 19) if *t == 2.5));
    assert_eq!(p.planned_end(0.0), 2.5);
    assert_eq!(p.first_advance(), 12);

    // erreurs : toutes, chacune avec sa ligne
    let bad = "départ scénario \"barrage\"\nremplir disque (0.2, 0.1) rayon 2,5 cm avec \"eau\"\nvoler partout\nchauffer partout à 300 m\nremplir partout avec \"eau";
    let errs = parse(bad, None).unwrap_err();
    let lines: Vec<usize> = errs.iter().map(|e| e.line).collect();
    assert_eq!(lines, vec![2, 3, 4, 5], "{errs:?}");
    assert!(errs[0].msg.contains("rayon") || errs[0].msg.contains("virgule"), "{}", errs[0]);
    assert!(errs[1].msg.contains("inconnue"));
    assert!(errs[2].msg.contains("température"));
    assert!(errs[3].msg.contains("guillemet"));
    // pas de départ
    assert!(parse("simuler 1 s", None).unwrap_err()[0].msg.contains("départ"));
    // nom inconnu : signalé au lancement, avec sa ligne et la liste des noms
    let e = Runner::new(proto("départ scénario \"barrage\" grille 16 x 16\nremplir partout avec \"mercure\"\nsimuler 1 ms"), Path::new("."), None, Some(false)).err().unwrap();
    assert!(e.starts_with("ligne 2") && e.contains("mercure") && e.contains("eau"), "{e}");
}

#[test]
fn a_sweep_gives_one_protocol_per_value_with_the_same_line_numbers() {
    let text = "départ scénario \"cuve vide\" grille 16 x 16\nbalayage T0 = 300 K, 350 K, 40 °C\nremplir partout avec \"eau\" à $T0\nsimuler 1 ms\n";
    let ps = parse_all(text).unwrap();
    assert_eq!(ps.len(), 3);
    let temps: Vec<f64> = ps
        .iter()
        .map(|p| match &p.steps[0] {
            (Step::Do(Action::Fill { temp: Some(t), .. }), 3) => *t,
            s => panic!("{s:?}"),
        })
        .collect();
    assert_eq!(temps[..2], [300.0, 350.0]);
    assert!((temps[2] - 313.15).abs() < 1e-9);
    assert_eq!(ps[1].variant, Some(("T0".into(), "350 K".into())));
    assert!(parse_all("départ scénario \"cuve vide\"\nremplir partout avec \"eau\" à $T1").is_err());
}

#[test]
fn zones_take_the_cells_whose_centre_is_inside_and_a_disc_reproduces_the_brush() {
    let (nx, ny, dx) = (40usize, 30usize, 0.01f64);
    let set = |v: Vec<(usize, usize)>| {
        let mut v = v;
        v.sort();
        v
    };
    for (ci, cj, r) in [(10usize, 12usize, 0usize), (5, 5, 1), (20, 15, 3), (0, 29, 4), (39, 0, 6), (7, 22, 12)] {
        let c = [(ci as f64 + 0.5) * dx, (cj as f64 + 0.5) * dx];
        let z = Zone::Disque { c, r: r as f64 * dx };
        assert_eq!(set(z.cells(nx, ny, dx)), set(brush_cells(nx, ny, ci, cj, r, true)), "disque r = {r} en ({ci}, {cj})");
        // relu depuis son écriture dans le script : mêmes mailles
        let text = format!("départ scénario \"cuve vide\"\nremplir {} avec \"eau\"", zone_text(&z));
        let p = proto(&text);
        let Step::Do(Action::Fill { zone, .. }) = &p.steps[0].0 else { panic!() };
        assert_eq!(set(zone.cells(nx, ny, dx)), set(z.cells(nx, ny, dx)));
    }
    assert_eq!(Zone::Partout.cells(nx, ny, dx).len(), nx * ny);
    assert_eq!(Zone::Rect { a: [0.0, 0.0], b: [0.1, 0.05] }.cells(nx, ny, dx).len(), 10 * 5);
    assert_eq!(Zone::Point([0.215, 0.299]).cells(nx, ny, dx), vec![(21, 29)]);
    // trop petit pour un centre de maille : la maille du centre
    assert_eq!(Zone::Disque { c: [0.103, 0.204], r: 0.001 }.cells(nx, ny, dx), vec![(10, 20)]);
    // hors du domaine : rien
    assert!(Zone::Rect { a: [1.0, 1.0], b: [2.0, 2.0] }.cells(nx, ny, dx).is_empty());
    // trait : les mailles à moins de r de la ligne brisée, sans trou entre deux points éloignés
    let t = Zone::Trait { pts: vec![[0.055, 0.155], [0.255, 0.155]], r: 0.01 };
    let cells = t.cells(nx, ny, dx);
    for i in 5..=25 {
        assert!(cells.contains(&(i, 15)) && cells.contains(&(i, 14)) && cells.contains(&(i, 16)), "trou en {i}");
    }
    assert!(!cells.contains(&(15, 17)));
    assert_eq!(fmt_num(0.155), "0.155");
    assert_eq!(fmt_num(2.0), "2");
}

#[test]
fn value_fields_from_csv_png_and_formulas_set_a_consistent_initial_state() {
    let dir = tmp_dir("champs");
    let mut s = build_scenario(MpScenario::Empty, 8, 8, 0.01, 9.81);
    let air = s.ambient_phase;
    let eau = s.reg.phases.iter().position(|p| p.name == "eau").unwrap();
    // CSV 2 × 2 sur tout le domaine : 300 | 400 (haut), 500 | case vide (bas) ; au centre des cases, valeurs exactes
    std::fs::write(dir.join("t.csv"), "300; 400\n500;\n").unwrap();
    let g = read_csv("300; 400\n500;\n").unwrap();
    assert_eq!((g.w, g.h), (2, 2));
    assert!(g.v[3].is_nan());
    let t0 = s.temp.clone();
    let field = |q: FieldQty, src: FieldSource| Action::Field { qty: q, source: src, zone: Zone::Partout, temp: None };
    let n = apply_action(&mut s, &field(FieldQty::T, FieldSource::File { path: "t.csv".into(), top_origin: true, range: None }), &dir).unwrap();
    assert!(n > 0);
    let t_at = |s: &MultiphaseSim, i: usize, j: usize| s.temp[s.idx(i, j)];
    // maille (1, 6) (en haut à gauche) : centre de la case 300 → 300 ; maille (5, 6) : entre 300 et 400 (bilinéaire)
    assert!((t_at(&s, 1, 6) - 300.0).abs() < 1e-9, "{}", t_at(&s, 1, 6));
    assert!(t_at(&s, 4, 6) > 300.0 && t_at(&s, 4, 6) < 400.0);
    assert!((t_at(&s, 1, 1) - 500.0).abs() < 1e-9);
    // la case vide du bas à droite : la maille la plus proche n'a pas de valeur → inchangée
    assert_eq!(t_at(&s, 7, 0), t0[s.idx(7, 0)]);
    // la fermeture reste juste : Σ α = 1 (les masses suivent la nouvelle température)
    for c in 0..64 {
        let sa: f64 = (0..s.reg.phases.len()).map(|k| s.alpha[k][c]).sum();
        assert!((sa - 1.0).abs() < 1e-9, "Σα = {sa} en {c}");
    }
    // formule : T linéaire en x
    apply_action(&mut s, &field(FieldQty::T, FieldSource::Formula("300 + 100*x/lx".into())), &dir).unwrap();
    assert!((t_at(&s, 0, 3) - 306.25).abs() < 1e-9 && (t_at(&s, 7, 3) - 393.75).abs() < 1e-9);
    // fraction d'eau 0.5 : la moitié de la maille, le reste garde sa composition (air)
    apply_action(
        &mut s,
        &Action::Field { qty: FieldQty::Fraction("eau".into()), source: FieldSource::Formula("si(y - 0.04, 0, 0.5)".into()), zone: Zone::Partout, temp: Some(293.15) },
        &dir,
    )
    .unwrap();
    let c = s.idx(3, 1);
    assert!((s.alpha[eau][c] - 0.5).abs() < 1e-9 && (s.alpha[air][c] - 0.5).abs() < 1e-9);
    assert!(s.alpha[eau][s.idx(3, 6)] < 1e-12);
    // vitesse : faces intérieures seulement (les parois restent fermées)
    apply_action(&mut s, &field(FieldQty::Vx, FieldSource::Formula("0.25".into())), &dir).unwrap();
    assert_eq!(s.u[s.uidx(4, 4)], 0.25);
    assert_eq!(s.u[s.uidx(0, 4)], 0.0);
    // PNG : murs dessinés en noir sur blanc (valeurs 1 0 : noir = 1 = solide), pixels transparents ignorés
    {
        let f = std::fs::File::create(dir.join("murs.png")).unwrap();
        let mut enc = png::Encoder::new(std::io::BufWriter::new(f), 4, 4);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().unwrap();
        let mut px = vec![];
        for y in 0..4 {
            for x in 0..4 {
                let (v, a) = if y == 3 { (0u8, 255u8) } else if x == 3 { (0, 0) } else { (255, 255) };
                px.extend([v, v, v, a]);
            }
        }
        w.write_image_data(&px).unwrap();
    }
    let solid = Action::Field {
        qty: FieldQty::Solid("acier".into()),
        source: FieldSource::File { path: "murs.png".into(), top_origin: true, range: Some((1.0, 0.0)) },
        zone: Zone::Partout,
        temp: None,
    };
    apply_action(&mut s, &solid, &dir).unwrap();
    // la rangée du bas de l'image (y = 3) couvre les deux rangées du bas du domaine 8 × 8
    for i in 0..8 {
        assert!(s.is_solid(s.idx(i, 0)) && s.is_solid(s.idx(i, 1)), "maille ({i}, 0)");
        assert!(!s.is_solid(s.idx(i, 4)));
    }
    assert!(Formula::parse("exp(-x^2) + max(1, 2, 3) * pi").is_ok());
    assert!(Formula::parse("foo(x)").is_err() && Formula::parse("1 +").is_err());
    assert_eq!(Formula::parse("-2^2").unwrap().eval(0.0, 0.0, 1.0, 1.0), -4.0);
}

const TIMING: &str = "\
départ scénario \"barrage\" grille 40 x 30 maille 1 cm
pas max 1 ms
mesurer toutes les 4 ms : stats, T en (0.05, 0.05), max vitesse dans partout, débit massique \"eau\" à travers ligne (0.1, 0) (0.1, 0.3)
simuler 12.3 ms
chauffer disque (0.05, 0.05) rayon 2 cm à 330 K pendant 7 ms
accélérer rect (0.2, 0) (0.3, 0.05) de (0, 20) pendant 3 ms
simuler 20 ms
";

#[test]
fn actions_land_exactly_on_their_time_and_measuring_does_not_change_the_result() {
    let r = run(TIMING, None);
    assert!((r.sim.time - 0.0323).abs() < 1e-8, "t final {}", r.sim.time);
    let joined = r.log.join("\n");
    assert!(joined.contains("[t = 0.012300 s] ligne 5 : chauffer"), "{joined}");
    assert!(joined.contains("[t = 0.015300 s] fin d'une accélération"), "{joined}");
    assert!(joined.contains("[t = 0.019300 s] fin d'un chauffage"), "{joined}");
    assert!(!r.sim.heat_active && r.sim.special_count() == 0, "chauffage ou accélérateurs restés en place");
    // mesures : au départ, puis au premier pas qui atteint chaque multiple de 4 ms (pas ≤ 1 ms), et à la fin ; temps croissants
    let t: Vec<f64> = r.rows.iter().map(|row| row[0]).collect();
    assert_eq!(t[0], 0.0);
    assert!(t.windows(2).all(|w| w[1] > w[0]) && (t.last().unwrap() - 0.0323).abs() < 1e-8);
    // 0, 4, …, 32 ms, plus la fin (32.3 ms) si le relevé de 32 ms n'est pas déjà tombé sur le dernier pas
    assert!(t.len() == 9 || t.len() == 10, "{t:?}");
    for (k, &tk) in t.iter().enumerate().skip(1).take(8) {
        let due = 0.004 * k as f64;
        assert!(tk >= due - 1e-9 && tk < due + 1e-3 + 1e-9, "relevé {k} à {tk} s pour {due} s : {t:?}");
    }
    assert_eq!(r.columns.len(), r.rows[0].len());
    assert!(r.columns[2].starts_with("T en (0.05, 0.05)"), "{:?}", r.columns);
    // la même expérience sans mesures (le débit fait compter le transport sur ses faces) : état final identique au bit près
    let quiet = run(&TIMING.replace("mesurer toutes les 4 ms : stats, T en (0.05, 0.05), max vitesse dans partout, débit massique \"eau\" à travers ligne (0.1, 0) (0.1, 0.3)\n", ""), None);
    assert!(r.rows.iter().any(|row| row[4] > 0.1), "l'eau passe x = 10 cm : {:?}", r.rows.iter().map(|row| row[4]).collect::<Vec<_>>());
    assert_eq!(bincode::serialize(&quiet.sim).unwrap(), bincode::serialize(&r.sim).unwrap(), "mesurer a changé le résultat");
    // rejouée : mêmes nombres
    let again = run(TIMING, None);
    assert_eq!(again.rows, r.rows);
}

#[test]
fn the_gpu_follows_the_same_protocol_with_the_same_deadlines() {
    let cpu = run(TIMING, None);
    // jeton GPU des tests (au plus deux à la fois) ; sans adaptateur, test ignoré
    let probe = build_scenario(MpScenario::DamBreak, 40, 30, 0.01, 9.81);
    if super::mp_gpu_tests::gpu_or_skip(&probe).is_none() {
        return;
    }
    let mut r = Runner::new(proto(TIMING), Path::new("."), None, Some(true)).unwrap();
    assert!(r.gpu.is_some(), "{}", r.log.join("\n"));
    run_to_end(&mut r);
    assert!((r.sim.time - 0.0323).abs() < 1e-8, "t final {}", r.sim.time);
    let joined = r.log.join("\n");
    for s in ["[t = 0.012300 s] ligne 5 : chauffer", "[t = 0.015300 s] fin d'une accélération", "[t = 0.019300 s] fin d'un chauffage"] {
        assert!(joined.contains(s), "{s}\n{joined}");
    }
    r.sync_host();
    assert!(!r.sim.heat_active && r.sim.special_count() == 0);
    // f32 contre f64 : la température sondée et la vitesse maximale finales restent proches
    let (a, b) = (cpu.rows.last().unwrap(), r.rows.last().unwrap());
    assert!((a[2] - b[2]).abs() < 0.5, "T sondée : CPU {} / GPU {}", a[2], b[2]);
    assert!((a[3] - b[3]).abs() < 0.05 * a[3].abs().max(0.1), "vitesse max : CPU {} / GPU {}", a[3], b[3]);
}

#[test]
fn a_protocol_gives_the_same_numbers_whatever_the_number_of_cpu_threads() {
    super::mp_par::set_threads(1);
    let a = run(TIMING, None);
    super::mp_par::set_threads(3);
    let b = run(TIMING, None);
    super::mp_par::set_threads(0);
    assert_eq!(a.rows, b.rows);
    assert_eq!(bincode::serialize(&a.sim).unwrap(), bincode::serialize(&b.sim).unwrap());
}

#[test]
fn heating_holds_its_target_for_its_duration_then_lets_go() {
    let text = "\
départ scénario \"cuve vide\" grille 12 x 12 maille 1 cm
mesurer toutes les 20 ms : moyenne T dans rect (0.03, 0.03) (0.09, 0.09)
chauffer rect (0.03, 0.03) (0.09, 0.09) à 400 K pendant 0.3 s
simuler 0.3 s
simuler 0.2 s
";
    let p = proto(text);
    let mut r = Runner::new(p, Path::new("."), None, Some(false)).unwrap();
    // jusqu'à la fin du chauffage
    while r.sim.time < 0.299 {
        assert_eq!(r.advance(Duration::from_millis(1)).clone(), RunState::Running);
        if r.sim.time > 0.0 && r.sim.time < 0.299 {
            assert!(r.sim.heat_active, "cible de chauffage perdue à t = {}", r.sim.time);
        }
    }
    run_to_end(&mut r);
    assert!(!r.sim.heat_active);
    let mean: Vec<f64> = r.rows.iter().map(|row| row[2]).collect();
    let at = |t: f64| r.rows.iter().position(|row| row[0] >= t - 1e-9).map(|k| mean[k]).unwrap();
    // l'air chauffé tend vers 400 K (constante de temps 0.2 s) puis se refroidit / se mélange après l'arrêt
    assert!(at(0.3) > 330.0 && at(0.3) < 400.0, "T moyenne à 0.3 s : {}", at(0.3));
    assert!(mean[0] < 300.0);
    assert!(r.sim.energy_input > 0.0);
}

#[test]
fn results_are_written_and_a_saved_state_starts_a_new_experiment() {
    let dir = tmp_dir("sorties");
    let out = dir.join("résultats");
    let text = "\
départ scénario \"barrage\" grille 24 x 18 maille 1 cm
mesurer toutes les 5 ms : T en (0.05, 0.05), masse \"eau\"
simuler 10 ms
marque \"milieu\"
sauver état \"milieu\"
simuler 10 ms
";
    let r = run(text, Some(out.clone()));
    for f in ["protocole.exp", "mesures.csv", "journal.txt", "milieu.mps"] {
        assert!(out.join(f).exists(), "{f} manquant");
    }
    let csv = std::fs::read_to_string(out.join("mesures.csv")).unwrap();
    let lines: Vec<&str> = csv.lines().collect();
    assert!(lines[0].starts_with("t (s);pas;T en (0.05, 0.05) (K);masse eau partout (kg/m)"), "{}", lines[0]);
    assert_eq!(lines.len(), r.rows.len() + 1);
    assert!(std::fs::read_to_string(out.join("journal.txt")).unwrap().contains("repère « milieu »"));
    // nouvelle expérience depuis l'état enregistré : elle repart de t = 10 ms et rejoint la première au bit près
    let p2 = proto("départ état \"milieu.mps\"\nsimuler 10 ms\n");
    let mut r2 = Runner::new(p2, &out, None, Some(false)).unwrap();
    assert!((r2.sim.time - 0.01).abs() < 1e-8);
    run_to_end(&mut r2);
    assert_eq!(r2.sim.mass, r.sim.mass);
    assert_eq!(r2.sim.u, r.sim.u);
}

#[test]
fn the_initial_state_is_the_start_plus_the_actions_before_the_first_simulate() {
    let text = "départ scénario \"cuve vide\" grille 20 x 20 maille 1 cm\nremplir rect (0, 0) (0.2, 0.05) avec \"eau\" à 20 °C\nsimuler 1 ms\nremplir partout avec \"huile\"\n";
    let p = proto(text);
    let (s, lib, sc) = initial_state(&p, Path::new(".")).unwrap();
    let eau = s.reg.phases.iter().position(|p| p.name == "eau").unwrap();
    let huile = s.reg.phases.iter().position(|p| p.name == "huile").unwrap();
    assert!(s.mass[eau][s.idx(10, 2)] > 900.0 && s.mass[huile].iter().all(|&m| m == 0.0));
    assert!(lib.is_some() && sc == Some(MpScenario::Empty.index()));
    // une ligne de conditions initiales s'insère avant le premier « simuler »
    let (t2, line) = insert_initial_line(text, "solide rect (0, 0.1) (0.2, 0.12) \"acier\"");
    assert_eq!(line, 3);
    assert_eq!(t2.lines().nth(2).unwrap(), "solide rect (0, 0.1) (0.2, 0.12) \"acier\"");
    assert_eq!(t2.lines().nth(3).unwrap(), "simuler 1 ms");
    let (t3, line3) = insert_initial_line("départ scénario \"cuve vide\"\n\n", "effacer partout");
    assert_eq!((t3.as_str(), line3), ("départ scénario \"cuve vide\"\neffacer partout\n", 2));
    // les bords du scénario sont gardés tant qu'aucune ligne « bord » ne les change
    assert!(matches!(s.bc[3], Bc::Open { .. }));
}

#[test]
fn the_corps_command_places_fixed_rigid_bodies() {
    let text = "\
départ scénario \"cuve vide\" grille 30 x 30 maille 1 cm
corps disque (0.1, 0.1) rayon 2 cm \"acier\"
corps rect (0.15, 0.05) (0.25, 0.08) \"verre\" angle 45
corps polygone (0.05, 0.2) (0.12, 0.2) (0.08, 0.27) \"acier\" fixe
simuler 5 ms
";
    let p = proto(text);
    let (s, _, _) = initial_state(&p, Path::new(".")).unwrap();
    assert_eq!(s.bodies.len(), 3);
    assert!((s.bodies[1].angle - std::f64::consts::FRAC_PI_4).abs() < 1e-12);
    let area: f64 = s.body_frac.iter().sum::<f64>() * s.dx * s.dx;
    let expect = std::f64::consts::PI * 4e-4 + 0.1 * 0.03 + 0.5 * 0.07 * 0.07;
    assert!((area - expect).abs() < 1e-9, "aire {area} pour {expect}");
    // le protocole tourne (le GPU refuse les scènes avec des corps : voir mp_bodies)
    let mut r = Runner::new(p, Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    assert!((r.sim.time - 0.005).abs() < 1e-9 && r.sim.bodies.len() == 3);
    assert!(r.log.iter().any(|l| l.contains("corps fixe « verre »") && l.contains("tourné de 45°")), "{}", r.log.join("\n"));
    // mouvements imposés : vitesse, rotation (°/s par défaut), oscillation sur une période, pivot
    let m = proto(
        "départ scénario \"cuve vide\" grille 30 x 30 maille 1 cm\n\
         corps rect (0.02, 0.05) (0.04, 0.25) \"acier\" oscillation (0.1, 0) m/s période 1 s\n\
         corps disque (0.2, 0.2) rayon 2 cm \"acier\" vitesse (5 cm/s, 0)\n\
         corps rect (0.1, 0.19) (0.2, 0.21) \"verre\" pivot (0.15, 0.2) rotation 30 tr/min\n",
    );
    let (s, _, _) = initial_state(&m, Path::new(".")).unwrap();
    use super::mp_bodies::Motion;
    assert!(matches!(s.bodies[0].motion, Motion::Imposed { osc_v, period, .. } if osc_v == [0.1, 0.0] && period == 1.0));
    assert!(matches!(s.bodies[1].motion, Motion::Imposed { v, .. } if (v[0] - 0.05).abs() < 1e-15));
    assert!(matches!(s.bodies[2].motion, Motion::Imposed { omega, .. } if (omega - std::f64::consts::PI).abs() < 1e-12));
    assert_eq!(s.bodies[2].pivot, Some([0.15, 0.2]));
    assert!(s.has_moving_bodies());
    // corps libres : axes bloqués, masse volumique propre, vitesse de départ ramenée aux mouvements permis, pivot ; mesures
    let f = proto(
        "départ scénario \"cuve vide\" grille 30 x 30 maille 1 cm\n\
         corps disque (0.2, 0.2) rayon 2 cm \"acier\" libre bloqué x et rotation masse volumique 0.6 g/cm³ vitesse (0.3, 0.1)\n\
         corps rect (0.1, 0.19) (0.2, 0.21) \"verre\" libre pivot (0.1, 0.2) rotation 90\n\
         mesurer toutes les 1 ms : corps 1 y comme \"hauteur\", corps 2 rotation, corps 1 fy\n\
         simuler 3 ms\n",
    );
    let (s, _, _) = initial_state(&f, Path::new(".")).unwrap();
    let (a, b) = (&s.bodies[0], &s.bodies[1]);
    assert!(a.is_free() && !a.dof.x && a.dof.y && !a.dof.rot && a.rho == Some(600.0), "{a:?}");
    assert!(a.vel == [0.0, 0.1] && a.omega == 0.0, "vitesse de départ {:?} {}", a.vel, a.omega);
    // pivot : rotation de 90 °/s autour de (0.1, 0.2), le centre (0.15, 0.2) part vers le haut à ω r
    assert!(b.is_free() && b.pivot == Some([0.1, 0.2]) && (b.omega - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
    assert!(b.vel[0].abs() < 1e-15 && (b.vel[1] - 0.05 * std::f64::consts::FRAC_PI_2).abs() < 1e-12, "{:?}", b.vel);
    let mut r = Runner::new(f, Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    assert!(r.columns.iter().any(|c| c == "hauteur (m)") && r.columns.iter().any(|c| c == "corps 2 rotation (°/s)"), "{:?}", r.columns);
    assert!(r.log.iter().any(|l| l.contains("corps libre « acier »") && l.contains("bloqué en x, rotation") && l.contains("600 kg/m³")), "{}", r.log.join("\n"));
    let last = r.rows.last().unwrap();
    let yc = r.columns.iter().position(|c| c == "hauteur (m)").unwrap();
    assert!(last[yc] < 0.2 + 0.1 * 0.004 && last[yc] > 0.2, "le disque monte à 0.1 m/s : y = {}", last[yc]);
    for (bad, what) in [
        ("corps disque (0.1, 0.1) rayon 2 cm \"acier\" libre oscillation (0.1, 0) période 1 s", "oscillation"),
        ("corps disque (0.1, 0.1) rayon 2 cm \"acier\" bloqué x", "libre"),
        ("corps disque (0.1, 0.1) rayon 2 cm \"acier\" fixe libre", "pas les deux"),
        ("corps disque (0.1, 0.1) rayon 2 cm \"acier\" libre bloqué", "axe"),
        ("corps disque (0.1, 0.1) rayon 2 cm \"acier\" libre masse volumique 0", "positive"),
        ("corps disque (0.1, 0.1) rayon 2 cm \"acier\" oscillation (0.1, 0)", "période"),
        ("corps disque (0.1, 0.1) rayon 2 cm \"acier\" période 1 s", "oscillation"),
        ("corps rect (0, 0) (0.1, 0.02) \"acier\" pivot (0, 0) vitesse (1, 0)", "pivot"),
    ] {
        let e = parse(&format!("départ scénario \"cuve vide\"\n{bad}"), None).unwrap_err();
        assert!(e[0].line == 2 && e[0].msg.contains(what), "{bad} : {e:?}");
    }
    let e = Runner::new(proto("départ scénario \"cuve vide\" grille 16 x 16\ncorps disque (0.05, 0.05) rayon 1 cm \"bois flotté\"\n"), Path::new("."), None, Some(false)).err().unwrap();
    assert!(e.starts_with("ligne 2") && e.contains("acier"), "{e}");
}

#[test]
fn the_example_protocols_read_and_start() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("experiences");
    let mut n = 0;
    for e in std::fs::read_dir(&dir).unwrap() {
        let p = e.unwrap().path();
        if p.extension().map_or(true, |x| x != "exp") {
            continue;
        }
        let text = std::fs::read_to_string(&p).unwrap();
        let protos = parse_all_in(&text, &dir).unwrap_or_else(|e| panic!("{} : {}", p.display(), e.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\n")));
        for pr in protos {
            let mut r = Runner::new(pr, &dir, None, Some(false)).unwrap_or_else(|e| panic!("{} : {e}", p.display()));
            for _ in 0..3 {
                r.advance(Duration::from_millis(1));
            }
            assert!(matches!(r.state, RunState::Running | RunState::Finished), "{} : {:?}", p.display(), r.state);
            assert!(r.sim.state_is_sane());
        }
        n += 1;
    }
    assert!(n >= 3, "{n} protocoles d'exemple");
}

#[test]
fn the_command_line_runs_every_variant_of_a_protocol_file() {
    let dir = tmp_dir("cli");
    let f = dir.join("essai.exp");
    std::fs::write(
        &f,
        "départ scénario \"cuve vide\" grille 12 x 12 maille 1 cm\nbalayage T = 300 K, 320 K\nremplir rect (0, 0) (0.12, 0.03) avec \"eau\" à $T\nmesurer toutes les 2 ms : T en (0.06, 0.01)\nsimuler 4 ms\n",
    )
    .unwrap();
    let out = dir.join("sorties");
    let code = super::mp_experiment::run_cli(&[f.display().to_string(), "--cpu".into(), "--sortie".into(), out.display().to_string()]);
    assert_eq!(code, 0);
    for v in ["T=300_K", "T=320_K"] {
        let csv = std::fs::read_to_string(out.join("essai").join(v).join("mesures.csv")).unwrap_or_else(|e| panic!("{v} : {e}"));
        assert!(csv.lines().count() >= 3, "{csv}");
    }
    // fichier absent, protocole faux : code d'erreur
    assert_ne!(super::mp_experiment::run_cli(&[dir.join("absent.exp").display().to_string()]), 0);
    std::fs::write(dir.join("faux.exp"), "départ scénario \"cuve vide\"\nvoler\n").unwrap();
    assert_ne!(super::mp_experiment::run_cli(&[dir.join("faux.exp").display().to_string()]), 0);
}

#[test]
fn a_simulation_can_run_until_a_reading_crosses_a_threshold() {
    use super::mp_experiment::{BodyQty, Clause, Cmp};
    // lecture : relevé comme une mesure, comparaison, seuil avec son unité, durée maximale facultative
    let p = proto(
        "départ scénario \"cuve vide\"
         simuler jusqu'à ce que max T dans partout < 400 K au plus 5 s
         simuler jusqu'à ce que corps 1 angle ≥ 0.5 rad
         simuler jusqu'à ce que T en (0.1, 0.1) > 20 °C
         simuler jusqu'à 2 s
",
    );
    // une seule comparaison : la clause et le seuil
    let one = |k: usize| match &p.steps[k].0 {
        Step::UntilCond { clauses, logic: super::mp_experiment::Logic::Leaf(0), limit } if clauses.len() == 1 => (clauses[0].clone(), *limit),
        s => panic!("{s:?}"),
    };
    match one(0) {
        (Clause { measure: Measure::Probe { q: Quantity::T, reduce: Reduce::Max, zone: Zone::Partout, .. }, cmp: Cmp::Lt, value: super::mp_experiment::Threshold::Num(value) }, Some(l)) => {
            assert!(value == 400.0 && l == 5.0)
        }
        s => panic!("{s:?}"),
    }
    match one(1) {
        (Clause { measure: Measure::Body { who: super::mp_experiment::Who::Rank(0), q: BodyQty::Angle, .. }, cmp: Cmp::Ge, value: super::mp_experiment::Threshold::Num(value) }, None) => {
            assert!((value - 0.5f64.to_degrees()).abs() < 1e-9, "angle en degrés comme la mesure : {value}")
        }
        s => panic!("{s:?}"),
    }
    assert!(matches!(one(2).0, Clause { cmp: Cmp::Gt, value: super::mp_experiment::Threshold::Num(value), .. } if (value - 293.15).abs() < 1e-9));
    assert!(matches!(&p.steps[3].0, Step::Until(t) if *t == 2.0));
    assert_eq!(p.planned_end(0.0), 5.0);
    for (bad, what) in [
        ("simuler jusqu'à ce que max T dans partout 400 K", "comparaison"),
        ("simuler jusqu'à ce que stats < 3", "stats"),
        ("simuler jusqu'à ce que corps 1 y < 0.1 au plus", "durée maximale"),
        ("simuler jusqu'à ce que corps 1 y < 0.1 au plus -1 s", "positive"),
    ] {
        let e = parse_all(&format!("départ scénario \"cuve vide\"\n{bad}\n")).unwrap_err();
        assert!(e[0].line == 2 && e[0].msg.contains(what), "{bad} : {e:?}");
    }

    // déroulement : un disque d'acier tombe dans l'air ; l'expérience s'arrête au pas où il passe sous y = 0.1 m (chute libre :
    // t = √(2 × 0.05 / g) = 0.101 s), puis continue normalement
    let mut r = Runner::new(
        proto(
            "départ scénario \"cuve vide\" grille 20 x 40 maille 5 mm
             corps disque (0.05, 0.15) rayon 1 cm \"acier\" libre
             simuler jusqu'à ce que corps 1 y < 0.1 au plus 1 s
             mesurer toutes les 1 ms : corps 1 y
             simuler 10 ms
             simuler jusqu'à ce que corps 1 y < -1 au plus 20 ms
             simuler jusqu'à ce que corps 1 y < 1
",
        ),
        Path::new("."),
        None,
        Some(false),
    )
    .unwrap();
    run_to_end(&mut r);
    let log = r.log.join("\n");
    // [t = … s] ligne 3 : corps 1 y < 0.1 m atteint (y m)
    let hit = r.log.iter().find(|l| l.contains("corps 1 y < 0.1 m atteint")).unwrap_or_else(|| panic!("{log}"));
    let num = |s: &str| s.trim().parse::<f64>().unwrap();
    let t1 = num(&hit[hit.find("t = ").unwrap() + 4..hit.find(" s]").unwrap()]);
    let y1 = num(&hit[hit.rfind('(').unwrap() + 1..hit.rfind(" m)").unwrap()]);
    let t_free = (2.0 * 0.05 / 9.81f64).sqrt();
    eprintln!("condition atteinte à t = {t1:.5} s (chute libre : {t_free:.5}), y = {y1:.5} m");
    // arrêt au premier pas sous le seuil : moins d'une maille de chute au-delà
    assert!(y1 < 0.1 && y1 > 0.1 - r.sim.dx, "arrêt au pas où y passe sous 0.1 : y = {y1}");
    // le corps avance à la vitesse du pas précédent : retard de ½ g t dt (2.5 % à des pas de 3 ms)
    assert!((t1 / t_free - 1.0).abs() < 0.05, "temps de chute {t1} pour {t_free}");
    assert!(log.contains("corps 1 y < -1 m non atteint au bout du temps permis"), "{log}");
    assert!(log.contains("corps 1 y < 1 m déjà vrai"), "{log}");
    assert!((r.sim.time - (t1 + 0.01 + 0.02)).abs() < 2e-6, "durées suivantes : t = {} (attendu {})", r.sim.time, t1 + 0.03);
}

#[test]
fn a_pump_moves_a_fixed_volume_flow_and_compresses_the_gas_downstream() {
    let p = proto("départ scénario \"cuve vide\"\npompe rect (0.1, 0.04) (0.11, 0.06) (0.5, 0)\ncompresseur partout (0, 0)\n");
    let acts: Vec<&Action> = p.steps.iter().filter_map(|(s, _)| if let Step::Do(a) = s { Some(a) } else { None }).collect();
    assert!(matches!(acts[0], Action::Pump { v, .. } if *v == [0.5, 0.0]) && matches!(acts[1], Action::Pump { v, .. } if *v == [0.0, 0.0]));
    // boîte d'air fermée coupée par un mur, sauf une ouverture de 2 cm où souffle la pompe, de gauche à droite à 0.5 m/s : le débit
    // volumique est v A, quoi qu'il arrive ; l'air se comprime à droite et se détend à gauche
    let text = "départ scénario \"cuve vide\" grille 20 x 10 maille 1 cm
bord haut mur
solide rect (0.1, 0) (0.11, 0.1) \"acier\"
effacer rect (0.1, 0.04) (0.11, 0.06)
pompe rect (0.1, 0.04) (0.11, 0.06) (0.5, 0)
mesurer toutes les 10 ms : moyenne p dans rect (0, 0) (0.1, 0.1), moyenne p dans rect (0.11, 0) (0.2, 0.1), débit à travers ligne (0.1, 0.04) (0.1, 0.06)
simuler 0.1 s
";
    let check = |r: &Runner, what: &str| -> f64 {
        let log = r.log.join("\n");
        assert!(log.contains("pompe rect (0.1, 0.04) (0.11, 0.06) à (0.5, 0) m/s — 2 mailles"), "{what}\n{log}");
        for row in &r.rows[1..] {
            assert!((row[4] / (0.5 * 0.02) - 1.0).abs() < 1e-4, "{what} : débit volumique {} pour v A = 0.01 m²/s à t = {}", row[4], row[0]);
        }
        let last = r.rows.last().unwrap();
        let dp = last[3] - last[2];
        eprintln!("{what} : pompe, Δp droite − gauche = {:.0} Pa après {:.2} s", dp, last[0]);
        assert!(dp > 1e4, "{what} : la pompe ne comprime pas l'air de droite (Δp = {dp} Pa)");
        dp
    };
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let cpu = check(&r, "CPU");
    let probe = build_scenario(MpScenario::DamBreak, 40, 30, 0.01, 9.81);
    if super::mp_gpu_tests::gpu_or_skip(&probe).is_none() {
        return;
    }
    let mut g = Runner::new(proto(text), Path::new("."), None, Some(true)).unwrap();
    assert!(g.gpu.is_some(), "{}", g.log.join("\n"));
    run_to_end(&mut g);
    let gpu = check(&g, "GPU");
    assert!((gpu / cpu - 1.0).abs() < 0.05, "Δp : GPU {gpu} / CPU {cpu}");
}

#[test]
fn a_valve_closes_its_cells_to_the_flow_and_opens_like_a_gate() {
    // lecture : fermée (par défaut), ouverte, ouverte en fraction ou en pourcentage
    let p = proto(
        "départ scénario \"cuve vide\"
vanne rect (0.15, 0) (0.16, 0.3) fermée
vanne rect (0.15, 0) (0.16, 0.3) ouverte
vanne rect (0.15, 0) (0.16, 0.3) ouverte 0.4
vanne rect (0.15, 0) (0.16, 0.3) ouverte 40 %
vanne rect (0.15, 0) (0.16, 0.3)
",
    );
    let opens: Vec<f64> = p.steps.iter().filter_map(|(s, _)| if let Step::Do(Action::Valve { open, .. }) = s { Some(*open) } else { None }).collect();
    assert_eq!(opens, [0.0, 1.0, 0.4, 0.4, 0.0]);
    for (bad, what) in [("vanne partout ouverte 1.5", "entre 0"), ("vanne partout entrouverte", "« fermée » ou « ouverte")] {
        let e = parse_all(&format!("départ scénario \"cuve vide\"\n{bad}\n")).unwrap_err();
        assert!(e[0].line == 2 && e[0].msg.contains(what), "{bad} : {e:?}");
    }

    // rupture de barrage (eau à gauche, 15 cm de haut), vanne en travers à x = 15 cm, sur toute la hauteur (30 mailles) : fermée,
    // rien ne passe ; ouverte à moitié (les 15 mailles du bas), l'eau passe par le bas seulement
    let text = |state: &str| {
        format!(
            "départ scénario \"Rupture de barrage\" grille 40 x 30 maille 1 cm
vanne rect (0.15, 0) (0.16, 0.3) {state}
mesurer toutes les 10 ms : masse \"eau\" dans rect (0.16, 0) (0.4, 0.3), débit massique \"eau\" à travers ligne (0.15, 0) (0.15, 0.15), débit massique \"eau\" à travers ligne (0.15, 0.15) (0.15, 0.3)
simuler 0.4 s
"
        )
    };
    let run = |state: &str, gpu: bool| -> Runner {
        let mut r = Runner::new(proto(&text(state)), Path::new("."), None, Some(gpu)).unwrap();
        assert!(r.gpu.is_some() == gpu, "{}", r.log.join("\n"));
        run_to_end(&mut r);
        r
    };
    let closed = run("fermée", false);
    let log = closed.log.join("\n");
    assert!(log.contains("vanne rect (0.15, 0) (0.16, 0.3) fermée — 30 mailles fermées"), "{log}");
    let last = closed.rows.last().unwrap();
    assert!(last[2].abs() < 1e-9 && closed.rows.iter().all(|r| r[3] == 0.0 && r[4] == 0.0), "fermée : {} kg/m passés", last[2]);
    let half = |r: &Runner, what: &str| -> f64 {
        let log = r.log.join("\n");
        assert!(log.contains("ouverte à 50 % — 15 mailles fermées"), "{what}\n{log}");
        let passed = r.rows.last().unwrap()[2];
        let low: f64 = r.rows.iter().map(|row| row[3]).fold(0.0, f64::max);
        assert!(r.rows.iter().all(|row| row[4] == 0.0), "{what} : la moitié fermée laisse passer");
        eprintln!("{what} : vanne ouverte à moitié, {passed:.4} kg/m passés (débit du bas jusqu'à {low:.3} kg/(m·s))");
        assert!(passed > 1.0 && low > 1.0, "{what} : {passed} kg/m passés");
        passed
    };
    let cpu = half(&run("ouverte 0.5", false), "CPU");
    let probe = build_scenario(MpScenario::DamBreak, 40, 30, 0.01, 9.81);
    if super::mp_gpu_tests::gpu_or_skip(&probe).is_none() {
        return;
    }
    let gpu = half(&run("ouverte 0.5", true), "GPU");
    assert!((gpu / cpu - 1.0).abs() < 0.1, "GPU {gpu} / CPU {cpu}");
}

#[test]
fn a_check_valve_reads_its_direction_and_threshold() {
    use super::mp_cells::MpEffect;
    let p = proto(
        "départ scénario \"cuve vide\"
clapet rect (0.1, 0) (0.11, 0.3) vers la droite
clapet rect (0.1, 0) (0.11, 0.3) vers le haut seuil 2 kPa
clapet rect (0.1, 0) (0.11, 0.3) vers (1, -1)
clapet rect (0.1, 0) (0.11, 0.3) retiré
",
    );
    let acts: Vec<(&[f64; 2], f64)> =
        p.steps.iter().filter_map(|(s, _)| if let Step::Do(Action::CheckValve { dir, crack, .. }) = s { Some((dir, *crack)) } else { None }).collect();
    assert_eq!(acts, [(&[1.0, 0.0], 0.0), (&[0.0, 1.0], 2000.0), (&[1.0, -1.0], 0.0), (&[0.0, 0.0], 0.0)]);
    assert_eq!(MpEffect::check_valve([1.0, -1.0], 0.0), Some(MpEffect::CheckValve { sx: 1, sy: -1, crack: 0.0 }));
    assert_eq!(MpEffect::check_valve([0.0, 0.0], 5.0), None);
    for (bad, what) in [
        ("clapet partout", "« vers »"),
        ("clapet partout vers devant", "sens"),
        ("clapet partout vers (0, 0)", "nul"),
        ("clapet partout vers la droite seuil -3 Pa", "positive"),
        ("clapet partout vers la droite ouvert", "option"),
    ] {
        let e = parse_all(&format!("départ scénario \"cuve vide\"\n{bad}\n")).unwrap_err();
        assert!(e[0].line == 2 && e[0].msg.contains(what), "{bad} : {e:?}");
    }
    // posé : mailles fluides seulement, un clapet remplacé par le suivant, retiré ; la scène l'enregistre
    let text = "départ scénario \"cuve vide\" grille 20 x 10 maille 1 cm
solide rect (0.1, 0) (0.11, 0.03) \"acier\"
clapet rect (0.1, 0) (0.11, 0.1) vers la gauche
clapet rect (0.1, 0.05) (0.11, 0.1) vers le bas seuil 300 Pa
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let log = r.log.join("\n");
    assert!(log.contains("clapet rect (0.1, 0) (0.11, 0.1) vers la gauche — 7 mailles"), "{log}");
    assert!(log.contains("clapet rect (0.1, 0.05) (0.11, 0.1) vers le bas, seuil 300 Pa — 5 mailles"), "{log}");
    let s = &r.sim;
    assert_eq!(s.special[s.idx(10, 4)], Some(MpEffect::CheckValve { sx: -1, sy: 0, crack: 0.0 }));
    assert_eq!(s.special[s.idx(10, 7)], Some(MpEffect::CheckValve { sx: 0, sy: -1, crack: 300.0 }));
    assert!(s.special[s.idx(10, 1)].is_none());
    let json = super::mp_view::scene_to_json(s).unwrap();
    let mut t = initial_state(&proto("départ scénario \"cuve vide\" grille 20 x 10 maille 1 cm\n"), Path::new(".")).unwrap().0;
    super::mp_view::scene_from_json(&mut t, &json).unwrap();
    assert_eq!(t.special, s.special);
}

#[test]
fn a_check_valve_lets_water_through_one_way_only() {
    // rupture de barrage, haut ouvert, clapet sur toute la hauteur à x = 15 cm : l'eau passe à droite et n'en revient jamais —
    // le ballottement la pompe d'un côté (sans clapet, les niveaux s'égalisent : 62 % de l'eau à droite). Le reflux se lit sur le
    // débit à la sortie du clapet, compté par le solveur : la masse de droite peut baisser sans reflux, quand une gerbe sort par le
    // haut ouvert (0.0099 kg/m vers 1.07 s depuis la pesanteur aux interfaces, AUDIT.md N3)
    let text = |dir: &str, t: &str| {
        format!(
            "départ scénario \"Rupture de barrage\" grille 40 x 30 maille 1 cm
bord haut ouvert
clapet rect (0.15, 0) (0.16, 0.3) vers {dir}
mesurer toutes les 20 ms : masse \"eau\" dans rect (0.16, 0) (0.4, 0.3), masse \"eau\" dans rect (0, 0) (0.15, 0.3), débit massique \"eau\" à travers ligne (0.16, 0) (0.16, 0.3)
simuler {t}
"
        )
    };
    let run = |dir: &str, t: &str, gpu: bool| -> Runner {
        let mut r = Runner::new(proto(&text(dir, t)), Path::new("."), None, Some(gpu)).unwrap();
        assert!(r.gpu.is_some() == gpu, "{}", r.log.join("\n"));
        run_to_end(&mut r);
        r
    };
    let check = |r: &Runner, what: &str| -> f64 {
        // débit moyen depuis le relevé précédent (20 ms) : pas plus de 1e-4 kg/m à rebours
        for row in &r.rows {
            assert!(row[4] * 0.02 >= -1e-4, "{what} : l'eau repasse le clapet à t = {} ({} kg/(m·s))", row[0], row[4]);
        }
        let last = r.rows.last().unwrap();
        let (right, left) = (last[2] / 0.24, last[3] / 0.15);
        eprintln!("{what} : {:.3} kg/m passés ({:.0} %), hauteurs {:.1} mm à droite, {:.1} mm à gauche", last[2], 100.0 * last[2] / (last[2] + last[3]), right, left);
        assert!(last[2] > 0.75 * (last[2] + last[3]) && right > 2.0 * left, "{what} : {} kg/m à droite, {} à gauche", last[2], last[3]);
        last[2]
    };
    let cpu = check(&run("la droite", "2 s", false), "CPU");
    // dans l'autre sens, rien ne passe
    let back = run("la gauche", "0.5 s", false);
    assert!(back.rows.iter().all(|row| row[2] == 0.0), "clapet vers la gauche : {:?}", back.rows.last());
    let probe = build_scenario(MpScenario::DamBreak, 40, 30, 0.01, 9.81);
    if super::mp_gpu_tests::gpu_or_skip(&probe).is_none() {
        return;
    }
    let gpu = check(&run("la droite", "2 s", true), "GPU");
    assert!((gpu / cpu - 1.0).abs() < 0.02, "GPU {gpu} / CPU {cpu}");
}

#[test]
fn a_check_valve_holds_a_pumped_chamber_when_the_pump_stops() {
    // boîte d'air fermée coupée par un mur, sauf un passage de 2 cm : une pompe y souffle vers la droite à 0.5 m/s, suivie d'un
    // clapet ; la pompe s'arrête à 50 ms. Le clapet garde la surpression de droite (sans clapet, elle retombe à 0 en quelques ms) ;
    // fermé avant la projection, il la garde entière — fermé après, la chambre se détendait de 2.4 % sans perdre d'air.
    let text = |valve: &str| {
        format!(
            "départ scénario \"cuve vide\" grille 20 x 10 maille 1 cm
bord haut mur
solide rect (0.09, 0) (0.11, 0.1) \"acier\"
effacer rect (0.09, 0.04) (0.11, 0.06)
pompe rect (0.09, 0.04) (0.1, 0.06) (0.5, 0)
{valve}
à 0.05 s : pompe rect (0.09, 0.04) (0.1, 0.06) (0, 0)
mesurer toutes les 5 ms : moyenne p dans rect (0, 0) (0.09, 0.1), moyenne p dans rect (0.11, 0) (0.2, 0.1), masse \"air\" dans rect (0.11, 0) (0.2, 0.1)
simuler 0.15 s
"
        )
    };
    let valve = "clapet rect (0.1, 0.04) (0.11, 0.06) vers la droite";
    let run = |v: &str, gpu: bool| -> Runner {
        let mut r = Runner::new(proto(&text(v)), Path::new("."), None, Some(gpu)).unwrap();
        assert!(r.gpu.is_some() == gpu, "{}", r.log.join("\n"));
        run_to_end(&mut r);
        r
    };
    let check = |r: &Runner, what: &str| -> f64 {
        let at = |t: f64| r.rows.iter().filter(|row| row[0] <= t + 1e-9).last().unwrap();
        let (stop, last) = (at(0.05), r.rows.last().unwrap());
        let (dp0, dp1) = (stop[3] - stop[2], last[3] - last[2]);
        eprintln!("{what} : Δp {dp0:.0} Pa à l'arrêt de la pompe, {dp1:.0} Pa à {:.2} s ; air à droite {:.6} puis {:.6} kg/m", last[0], stop[4], last[4]);
        assert!(dp0 > 1e4, "{what} : la pompe ne comprime pas ({dp0} Pa)");
        assert!(dp1 > 0.97 * dp0 && last[4] >= 0.999 * stop[4], "{what} : le clapet ne tient pas ({dp0} → {dp1} Pa)");
        dp1
    };
    let cpu = check(&run(valve, false), "CPU");
    let open = run("", false);
    let dp_open = open.rows.last().unwrap()[3] - open.rows.last().unwrap()[2];
    assert!(dp_open.abs() < 0.01 * cpu, "sans clapet, la surpression reste : {dp_open} Pa");
    let probe = build_scenario(MpScenario::DamBreak, 40, 30, 0.01, 9.81);
    if super::mp_gpu_tests::gpu_or_skip(&probe).is_none() {
        return;
    }
    // (le GPU pompe 7 % de moins que le CPU, avec ou sans clapet)
    let gpu = check(&run(valve, true), "GPU");
    assert!((gpu / cpu - 1.0).abs() < 0.2, "Δp tenu : GPU {gpu} / CPU {cpu}");
}

#[test]
fn a_check_valve_opens_only_above_its_threshold() {
    // l'air de gauche, chauffé à volume constant, monte en pression ; un clapet de seuil 50 kPa ne s'ouvre jamais (34 kPa au plus),
    // un clapet de 10 kPa s'ouvre dès que l'écart l'atteint, laisse passer, puis se referme quand l'écoulement s'inverse
    let text = |seuil: &str| {
        format!(
            "départ scénario \"cuve vide\" grille 20 x 10 maille 1 cm
bord haut mur
solide rect (0.09, 0) (0.11, 0.1) \"acier\"
effacer rect (0.09, 0.04) (0.11, 0.06)
clapet rect (0.09, 0.04) (0.11, 0.06) vers la droite seuil {seuil}
chauffer rect (0, 0) (0.09, 0.1) à 400 K
mesurer toutes les 5 ms : moyenne p dans rect (0, 0) (0.09, 0.1), moyenne p dans rect (0.11, 0) (0.2, 0.1), masse \"air\" dans rect (0.11, 0) (0.2, 0.1)
simuler 0.3 s
"
        )
    };
    let run = |seuil: &str, gpu: bool| -> Runner {
        let mut r = Runner::new(proto(&text(seuil)), Path::new("."), None, Some(gpu)).unwrap();
        assert!(r.gpu.is_some() == gpu, "{}", r.log.join("\n"));
        run_to_end(&mut r);
        r
    };
    let shut = run("50 kPa", false);
    let last = shut.rows.last().unwrap();
    let m0 = shut.rows[0][4];
    let drift = shut.rows.iter().map(|row| (row[4] / m0 - 1.0).abs()).fold(0.0, f64::max);
    assert!(drift < 1e-9 && last[2] - last[3] > 2.5e4, "seuil 50 kPa : masse à droite ±{drift:e}, {last:?}");
    // ouvert ni trop tôt (le chauffage met 0.09 s à creuser 10 kPa d'écart) ni au-delà du seuil ; écart de pression qui ne dépasse
    // jamais le seuil de plus de 15 % (le GPU relève moins souvent : ses lots de pas)
    let opens = |r: &Runner, what: &str| -> f64 {
        let m0 = r.rows[0][4];
        let first = r.rows.iter().position(|row| row[4] > m0 * 1.001).unwrap_or_else(|| panic!("{what} : le clapet ne s'ouvre pas"));
        let t_open = r.rows[first][0];
        let dp_before = r.rows[..first].iter().map(|row| row[2] - row[3]).fold(0.0, f64::max);
        let dp_max = r.rows.iter().map(|row| row[2] - row[3]).fold(0.0, f64::max);
        let m1 = r.rows.last().unwrap()[4];
        eprintln!(
            "{what} : ouvert vers t = {t_open:.3} s (écart relevé avant : {dp_before:.0} Pa), écart au plus {dp_max:.0} Pa ; air passé {:.2} %",
            100.0 * (m1 / m0 - 1.0)
        );
        assert!((0.06..0.13).contains(&t_open) && dp_max < 1.15e4 && m1 > 1.03 * m0, "{what} : t = {t_open}, écart {dp_max} Pa, masse {m0} → {m1}");
        dp_before
    };
    // (relevés à chaque pas sur le CPU : l'écart juste avant l'ouverture)
    let before = opens(&run("10 kPa", false), "CPU");
    assert!(before > 9e3, "CPU : ouvert dès {before} Pa d'écart");
    let probe = build_scenario(MpScenario::DamBreak, 40, 30, 0.01, 9.81);
    if super::mp_gpu_tests::gpu_or_skip(&probe).is_none() {
        return;
    }
    opens(&run("10 kPa", true), "GPU");
}

/// plaque d'acier chauffée (une rangée de 10 mailles) entre deux plaques isothermes à 20 °C, régulée par « réguler … à {reg} »
fn hot_plate(reg: &str, before: &str, run: &str) -> String {
    format!(
        "départ scénario \"cuve vide\" grille 12 x 6 maille 1 cm
solide rect (0.01, 0.01) (0.11, 0.02) \"acier\" isotherme 293.15 K
solide rect (0.01, 0.03) (0.11, 0.04) \"acier\" isotherme 293.15 K
solide rect (0.01, 0.02) (0.11, 0.03) \"acier\"
{before}réguler moyenne T dans rect (0.01, 0.02) (0.11, 0.03) à {reg} : chauffage rect (0.01, 0.02) (0.11, 0.03) {{u}} W/m3
mesurer toutes les 0.1 s : moyenne T dans rect (0.01, 0.02) (0.11, 0.03), u
simuler {run}
"
    )
}

#[test]
fn contact_groups_are_read_described_and_given_to_bodies_and_pieces() {
    let text = "départ scénario \"cuve vide\" grille 30 x 20 maille 1 cm
corps disque (0.05, 0.1) rayon 0.02 \"acier\" libre groupe 2
corps rect (0.1, 0.05) (0.14, 0.09) \"acier\" groupes 1 et 3
corps disque (0.05, 0.16) rayon 0.02 \"acier\" libre groupes 1, 2, 4 groupe 32
mécanisme \"m\" rotation 60 tr/min
roue (0.2, 0.05) rayon 0.03 sur \"m\" groupe 5
pièce rect (0.24, 0.12) (0.26, 0.16) sur \"m\" groupe 6
vilebrequin (0.1, 0.15) rayon 0.01 bielle 0.03 rotation 60 tr/min groupe 7
corps disque (0.25, 0.04) rayon 0.01 \"acier\"
simuler 0.01 s
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let log = r.log.join("\n");
    let masks: Vec<u32> = r.sim.bodies.iter().map(|b| b.contact_groups).collect();
    // disque, rect, disque, roue, pièce, manivelle, bielle, piston, disque sans groupe
    assert_eq!(masks, [0b10, 0b101, 0b1011 | 1 << 31, 1 << 4, 1 << 5, 1 << 6, 1 << 6, 1 << 6, 1], "{log}");
    assert!(r.sim.bodies[0].touches(&r.sim.bodies[2]) && !r.sim.bodies[0].touches(&r.sim.bodies[1]) && r.sim.bodies[1].touches(&r.sim.bodies[8]));
    for line in [
        "corps libre « acier » disque (0.05, 0.1) rayon 0.02, groupe 2",
        "corps fixe « acier » rect (0.1, 0.05) (0.14, 0.09), groupes 1 et 3",
        "rayon 0.02, groupes 1, 2, 4 et 32",
        "« acier », sur « m », groupe 5",
        "pièce « acier » sur « m », groupe 6 (immobile)",
        "bielle 0.03 m, « acier », groupe 7 — mené",
    ] {
        assert!(log.contains(line), "{line}\n{log}");
    }
    for (bad, what) in [
        ("corps disque (0.05, 0.1) rayon 0.02 \"acier\" groupe 0", "entier positif"),
        ("corps disque (0.05, 0.1) rayon 0.02 \"acier\" groupe 33", "de 1 à 32"),
        ("corps disque (0.05, 0.1) rayon 0.02 \"acier\" groupe 1.5", "entier positif"),
        ("corps disque (0.05, 0.1) rayon 0.02 \"acier\" groupe", "groupe de contact"),
        ("corps disque (0.05, 0.1) rayon 0.02 \"acier\" groupes 1 et", "groupe de contact"),
    ] {
        let e = parse_all(&format!("départ scénario \"cuve vide\"\n{bad}\n")).unwrap_err();
        assert!(e[0].line == 2 && e[0].msg.contains(what), "{bad} : {e:?}");
    }
}

#[test]
fn a_pi_regulator_reads_its_options() {
    use super::mp_experiment::{RegSpec, Threshold};
    let p = proto(
        "départ scénario \"cuve vide\"
réguler T en (0.1, 0.1) à 37 °C par u gain 2e4 intégrale 30 s entre 0 et 1e6 départ 5 toutes les 0.1 s jusqu'à 60 s : chauffage rect (0, 0) (0.1, 0.01) {u} W/m3
réguler p en (0.1, 0.1) à 1.1 bar par q gain -1e-4
mesurer toutes les 10 ms : u, q
chauffage rect (0, 0) (0.1, 0.01) à 2 kW/m3
",
    );
    let regs: Vec<(f64, Option<f64>, &RegSpec)> = p
        .steps
        .iter()
        .filter_map(|(s, _)| match s {
            Step::Do(Action::Periodic { period, end, action, .. }) => match action.as_ref() {
                Action::Regulate(r) => Some((*period, *end, r.as_ref())),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(regs.len(), 2);
    let (period, end, r) = regs[0];
    assert!((period - 0.1).abs() < 1e-12 && end == Some(60.0), "{period} {end:?}");
    assert!(r.name == "u" && r.gain == 2e4 && r.ti == Some(30.0) && r.min == 0.0 && r.max == 1e6 && r.u0 == 5.0, "{r:?}");
    assert!(matches!(r.setpoint, Threshold::Num(c) if (c - 310.15).abs() < 1e-9), "{r:?}");
    assert!(matches!(r.action.as_deref(), Some(Action::Deferred { .. })), "{r:?}");
    // par défaut : toutes les 10 ms, sans fin, proportionnel seul, commande libre, sans action
    let (period, end, r) = regs[1];
    assert!((period - 0.01).abs() < 1e-12 && end.is_none(), "{period} {end:?}");
    assert!(r.name == "q" && r.gain == -1e-4 && r.ti.is_none() && r.min == f64::NEG_INFINITY && r.max == f64::INFINITY && r.u0 == 0.0 && r.action.is_none(), "{r:?}");
    assert!(matches!(r.setpoint, Threshold::Num(c) if (c - 1.1e5).abs() < 1e-6), "{r:?}");
    assert_eq!(p.vars, ["u", "q"]);
    assert_eq!(p.measures.len(), 2);
    assert!(p.steps.iter().any(|(s, _)| matches!(s, Step::Do(Action::HeatPower { power, .. }) if *power == 2000.0)));
    for (bad, what) in [
        ("réguler T en (0.1, 0.1) par u gain 1", "« à <consigne> »"),
        ("réguler T en (0.1, 0.1) à 300 K gain 1", "« par <variable> »"),
        ("réguler T en (0.1, 0.1) à 300 K par u", "il faut le gain"),
        ("réguler T en (0.1, 0.1) à 300 K par u gain 0", "nul"),
        ("réguler T en (0.1, 0.1) à 300 K par u gain 1 intégrale 0 s", "positif"),
        ("réguler T en (0.1, 0.1) à 300 K par u gain 1 entre 1 et 0", "min < max"),
        ("réguler T en (0.1, 0.1) à 300 K par u gain 1 toutes les 0 s", "positive"),
        ("réguler T en (0.1, 0.1) à 300 K par u gain 1 dérivée 2 s", "option « derivee » inconnue"),
        ("réguler T en (0.1, 0.1) à 300 K par max gain 1", "mot du protocole"),
        ("réguler stats à 300 K par u gain 1", "stats"),
        ("réguler T en (0.1, 0.1) à 300 Pa par u gain 1", "unité"),
        ("réguler T en (0.1, 0.1) à 300 K par u gain 1 : simuler 1 s", "une seule action"),
        ("chauffage rect (0, 0) (0.1, 0.01) à -5 W/m3", "positive ou nulle"),
        ("chauffage rect (0, 0) (0.1, 0.01) 5 K", "unité"),
    ] {
        let e = parse_all(&format!("départ scénario \"cuve vide\"\n{bad}\n")).unwrap_err();
        assert!(e[0].line == 2 && e[0].msg.contains(what), "{bad} : {e:?}");
    }
    // déroulé : la ligne posée, la commande relevée comme une variable, plus de mise à jour après « jusqu'à »
    let mut r = Runner::new(proto(&hot_plate("313.15 K par u gain 1e7 intégrale 1 s entre 0 et 1e8 toutes les 50 ms jusqu'à 0.5 s", "", "1 s")), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let log = r.log.join("\n");
    assert!(log.contains("ligne 5 : toutes les 0.05 s jusqu'à 0.5 s : réguler u (gain 1e7, intégrale 1 s, entre 0 et 1e8) : action aux valeurs calculées"), "{log}");
    assert!(log.contains("ligne 5 : réguler u — moyenne T rect (0.01, 0.02) (0.11, 0.03) = 293.15 K pour 313.15 K : u = 1e8"), "{log}");
    assert!(log.contains("ligne 5 : chauffage rect (0.01, 0.02) (0.11, 0.03) à 1e8 W/m³ — 10 mailles"), "{log}");
    assert!(log.contains("ligne 5 : réguler u — 11 mises à jour, dernière commande u = "), "{log}");
    let u_end = r.rows.last().unwrap()[3];
    assert!(r.rows.iter().filter(|row| row[0] > 0.5 + 1e-9).all(|row| row[3] == u_end) && u_end > 0.0 && u_end < 1e8, "{:?}", r.rows);
    // le chauffage règle la puissance des solides, sans toucher leur température ; sans solide dans la zone, l'expérience échoue
    let s = &r.sim;
    assert_eq!(s.thermal[s.idx(5, 2)], super::mp_cells::MpThermal::Heater(u_end));
    let mut r = Runner::new(proto("départ scénario \"cuve vide\" grille 12 x 6 maille 1 cm\nchauffage rect (0, 0) (0.03, 0.03) 1e5 W/m3\n"), Path::new("."), None, Some(false)).unwrap();
    let e = loop {
        match r.advance(Duration::from_secs(60)).clone() {
            RunState::Failed(e) => break e,
            RunState::Finished => panic!("{}", r.log.join("\n")),
            _ => {}
        }
    };
    assert!(e.contains("aucune maille solide"), "{e}");
}

#[test]
fn a_pi_regulator_holds_a_hot_plate_at_its_setpoint() {
    // il faut une puissance pour tenir la plaque 20 K au-dessus des plaques froides (la conduction, 2 k ΔT / dx²) : le PI la trouve
    // et tient la consigne ; le proportionnel seul garde l'écart qui donne cette puissance (u = K e)
    let run = |reg: &str| -> Runner {
        let mut r = Runner::new(proto(&hot_plate(reg, "", "6 s")), Path::new("."), None, Some(false)).unwrap();
        run_to_end(&mut r);
        r
    };
    let pi = run("313.15 K par u gain 1e7 intégrale 1 s entre 0 et 1e8");
    let p = run("313.15 K par u gain 1e7 entre 0 et 1e8");
    for r in [&pi, &p] {
        assert!(r.rows[0][3] == 1e8 && r.rows.iter().all(|row| (0.0..=1e8).contains(&row[3])), "{:?}", r.rows);
    }
    let (t_pi, u_pi) = (pi.rows.last().unwrap()[2], pi.rows.last().unwrap()[3]);
    let (t_p, u_p) = (p.rows.last().unwrap()[2], p.rows.last().unwrap()[3]);
    let s = &pi.sim;
    let k = s.reg.solids.iter().find(|m| m.name == "acier").unwrap().conductivity;
    let need = 2.0 * k * 20.0 / (s.dx * s.dx);
    eprintln!("PI : {t_pi:.4} K, {u_pi:.4e} W/m³ (conduction : {need:.4e}) ; P : {t_p:.4} K, {u_p:.4e} W/m³");
    assert!((t_pi - 313.15).abs() < 0.05, "PI : {t_pi} K");
    assert!((u_pi / need - 1.0).abs() < 0.15, "PI : {u_pi} W/m³ pour {need}");
    let e_p = 313.15 - t_p;
    // (u de la dernière mise à jour, 10 ms avant le dernier relevé)
    assert!(e_p > 0.5 && e_p < 3.0 && (u_p / (1e7 * e_p) - 1.0).abs() < 1e-6, "P : écart {e_p} K, {u_p} W/m³");
    // la même installation : la puissance par kelvin au-dessus des plaques froides, relevée par le PI, explique l'écart du P
    let per_k = u_pi / (t_pi - 293.15);
    assert!((u_p / (per_k * (t_p - 293.15)) - 1.0).abs() < 0.01, "P : {u_p} W/m³, attendu {}", per_k * (t_p - 293.15));
}

#[test]
fn a_pi_regulator_leaves_saturation_at_once() {
    // consigne hors d'atteinte pendant 3 s (330 K : 1e7 W/m³ au plus n'en donnent qu'une dizaine de K), puis 297 K, sous la plaque
    // (299 K) : l'intégrale n'a rien accumulé pendant la saturation, le chauffage se coupe dès la mise à jour suivante (3 s d'un écart
    // de 30 K l'auraient tenu au maximum près d'une minute) et la plaque redescend à la nouvelle consigne
    let text = hot_plate("c par u gain 1e7 intégrale 1 s entre 0 et 1e7", "soit c = 330\n", "3 s\nsoit c = 297\nsimuler 5 s");
    let mut r = Runner::new(proto(&text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let at = |t: f64| r.rows.iter().find(|row| (row[0] - t).abs() < 1e-9).unwrap_or_else(|| panic!("pas de relevé à {t} s"));
    let (before, after, end) = (at(2.9), at(3.1), r.rows.last().unwrap());
    eprintln!("avant : {before:?} ; après : {after:?} ; fin : {end:?}");
    assert!(before[3] == 1e7 && before[2] < 310.0, "saturé : {before:?}");
    assert!(after[3] == 0.0, "commande gardée après le changement de consigne : {after:?}");
    assert!((end[2] - 297.0).abs() < 0.2 && end[3] > 0.0 && end[3] < 1e7, "{end:?}");
}

#[test]
fn a_pi_regulator_holds_a_tank_pressure_with_a_pump() {
    // cuve d'air fermée, une pompe réversible dans sa paroi (de −1 à 1 m/s) : le PI la gonfle à 110 kPa et l'y tient (toutes les
    // 10 ms, la période par défaut) ; le GPU, relu et réécrit à chaque mise à jour, suit le CPU
    let text = "départ scénario \"Cuve vide\" grille 30 x 24 maille 1 cm
bord haut ouvert
pas max 2 ms
solide rect (0.05, 0.02) (0.25, 0.2) \"acier\"
effacer rect (0.06, 0.03) (0.24, 0.19)
effacer rect (0.05, 0.1) (0.06, 0.12)
réguler moyenne p dans rect (0.06, 0.03) (0.24, 0.19) à 110 kPa par u gain 2e-4 intégrale 0.2 s entre -1 et 1 : pompe rect (0.05, 0.1) (0.06, 0.12) ({u}, 0) m/s
mesurer toutes les 20 ms : moyenne p dans rect (0.06, 0.03) (0.24, 0.19), u
simuler 0.5 s
";
    let run = |gpu: bool| -> Runner {
        let mut r = Runner::new(proto(text), Path::new("."), None, Some(gpu)).unwrap();
        assert!(r.gpu.is_some() == gpu, "{}", r.log.join("\n"));
        run_to_end(&mut r);
        r
    };
    let cpu = run(false);
    let p_max = cpu.rows.iter().map(|row| row[2]).fold(0.0, f64::max);
    let last = cpu.rows.last().unwrap().clone();
    eprintln!("CPU : au plus {p_max:.0} Pa, {:.0} Pa à 0.5 s, commande {:.4} m/s", last[2], last[3]);
    assert!(cpu.rows[0][3] == 1.0 && cpu.rows.iter().all(|row| (-1.0..=1.0).contains(&row[3])), "{:?}", cpu.rows);
    assert!(p_max > 110e3 && p_max < 111e3 && (last[2] - 110e3).abs() < 400.0 && last[3].abs() < 0.02, "au plus {p_max} Pa, fin {last:?}");
    let probe = initial_state(&proto(text), Path::new(".")).unwrap().0;
    if super::mp_gpu_tests::gpu_or_skip(&probe).is_none() {
        return;
    }
    let gpu = run(true);
    let g = gpu.rows.last().unwrap();
    eprintln!("GPU : {:.0} Pa à 0.5 s, commande {:.4} m/s", g[2], g[3]);
    assert!((g[2] - last[2]).abs() < 50.0 && (g[3] - last[3]).abs() < 5e-3, "GPU {g:?} / CPU {last:?}");
}

#[test]
fn a_dated_action_happens_once_on_time() {
    let p = proto("départ scénario \"cuve vide\"\nà 0.05 s : marque \"x\"\nà 20 ms : remplir rect (0, 0) (0.1, 0.02) avec \"eau\"\n");
    let acts: Vec<&Action> = p.steps.iter().filter_map(|(s, _)| if let Step::Do(a) = s { Some(a) } else { None }).collect();
    assert!(
        matches!(acts[0], Action::Periodic { period, start: Some(s), end: Some(e), action } if period.is_infinite() && *s == 0.05 && *e == 0.05 && matches!(**action, Action::Mark(_))),
        "{:?}",
        acts[0]
    );
    assert!(matches!(acts[1], Action::Periodic { start: Some(s), action, .. } if (*s - 0.02).abs() < 1e-15 && matches!(**action, Action::Fill { .. })));
    for (bad, what) in [("à 1 s marque \"x\"", "« : »"), ("à 1 s : simuler 1 s", "une seule action"), ("à : marque \"x\"", "instant")] {
        let e = parse_all(&format!("départ scénario \"cuve vide\"\n{bad}\n")).unwrap_err();
        assert!(e[0].line == 2 && e[0].msg.contains(what), "{bad} : {e:?}");
    }
    // à l'heure pile, une seule fois ; un instant déjà passé quand la ligne est atteinte : tout de suite, noté
    let text = "départ scénario \"cuve vide\" grille 20 x 20 maille 1 cm
à 0.05 s : marque \"top\"
simuler 0.1 s
à 0.05 s : marque \"tard\"
simuler 0.05 s
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let log = r.log.join("\n");
    assert!(log.contains("[t = 0.050000 s] ligne 2 : repère « top »") && log.matches("repère « top »").count() == 1, "{log}");
    assert!(log.contains("[t = 0.100000 s] ligne 4 : à 0.05 s — instant déjà passé") && log.contains("[t = 0.100000 s] ligne 4 : repère « tard »"), "{log}");
    assert!(log.contains("ligne 2 : à 0.05 s — faite"), "{log}");
}

#[test]
fn periodic_actions_repeat_on_time_alongside_the_protocol() {
    // lecture : période, début et fin facultatifs, puis l'action après « : »
    let p = proto(
        "départ scénario \"cuve vide\"
toutes les 0.5 s à partir de 1 s jusqu'à 3 s : chauffer rect (0, 0) (0.1, 0.02) à 600 K pendant 0.1 s
chaque 20 ms : bord haut ouvert
",
    );
    let acts: Vec<&Action> = p.steps.iter().filter_map(|(s, _)| if let Step::Do(a) = s { Some(a) } else { None }).collect();
    assert!(
        matches!(acts[0], Action::Periodic { period, start: Some(s), end: Some(e), action } if *period == 0.5 && *s == 1.0 && *e == 3.0 && matches!(**action, Action::Heat { duration: Some(d), .. } if d == 0.1)),
        "{:?}",
        acts[0]
    );
    assert!(matches!(acts[1], Action::Periodic { period, start: None, end: None, action } if (*period - 0.02).abs() < 1e-15 && matches!(**action, Action::Boundary { side: 3, .. })));
    for (bad, what) in [
        ("toutes les 0 s : effacer partout", "positive"),
        ("toutes les 1 s effacer partout", "« : »"),
        ("toutes les 1 s :", "il manque l'action"),
        ("toutes les 1 s : simuler 1 s", "une seule action"),
        ("toutes les 1 s : toutes les 2 s : effacer partout", "une seule action"),
        ("toutes les 1 s : mesurer toutes les 1 ms : stats", "une seule action"),
        ("toutes 1 s : effacer partout", "toutes les"),
        ("toutes les 1 s : voler", "commande"),
    ] {
        let e = parse_all(&format!("départ scénario \"cuve vide\"\n{bad}\n")).unwrap_err();
        assert!(e[0].line == 2 && e[0].msg.contains(what), "{bad} : {e:?}");
    }

    // à l'heure pile : repères à 0.05, 0.15, 0.25 et 0.35 s (le pas s'arrête sur chaque échéance) ; trois notés, puis le compte
    let text = "départ scénario \"cuve vide\" grille 20 x 20 maille 1 cm
toutes les 0.1 s à partir de 0.05 s jusqu'à 0.35 s : marque \"top\"
simuler 0.5 s
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let log = r.log.join("\n");
    for t in ["0.050000", "0.150000", "0.250000"] {
        assert!(log.contains(&format!("[t = {t} s] ligne 2 : repère « top »")), "{t}\n{log}");
    }
    assert!(!log.contains("[t = 0.350000 s] ligne 2 : repère") && log.contains("répétitions suivantes non notées"), "{log}");
    assert!(log.contains("ligne 2 : toutes les 0.1 s — 4 fois"), "{log}");

    // vanne : la sortie du fond est ouverte 0.1 s sur 0.2 s — la cuve perd la moitié de ce qu'elle perdrait toujours ouverte
    let text = "départ scénario \"cuve vide\" grille 20 x 30 maille 1 cm
remplir rect (0, 0) (0.2, 0.2) avec \"eau\"
toutes les 0.2 s : bord bas sortie (0, -0.05)
toutes les 0.2 s à partir de 0.1 s : bord bas mur
mesurer toutes les 0.1 s : masse \"eau\"
simuler 1 s
";
    let check = |r: &Runner, what: &str| {
        let log = r.log.join("\n");
        assert!(log.contains("ligne 3 : toutes les 0.2 s — 6 fois") && log.contains("ligne 4 : toutes les 0.2 s — 5 fois"), "{what}\n{log}");
        assert!(log.contains("[t = 0.100000 s] ligne 4 : bord bas : mur") && log.contains("[t = 0.200000 s] ligne 3 : bord bas : sortie"), "{what}\n{log}");
        let eau = r.sim.reg.phases.iter().position(|p| p.name == "eau").unwrap();
        let full = r.sim.reg.phases[eau].rho(101325.0, 293.15) * 0.05 * 0.2 * 1.0;
        let lost = r.rows[0][2] - r.rows.last().unwrap()[2];
        eprintln!("{what} : vanne ouverte une demi-période sur deux, {lost:.4} kg/m sortis (moitié du débit continu : {:.4})", 0.5 * full);
        assert!((lost / (0.5 * full) - 1.0).abs() < 0.02, "{what} : {lost} kg/m sortis pour {}", 0.5 * full);
    };
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    check(&r, "CPU");
    let probe = build_scenario(MpScenario::DamBreak, 40, 30, 0.01, 9.81);
    if super::mp_gpu_tests::gpu_or_skip(&probe).is_none() {
        return;
    }
    let mut g = Runner::new(proto(text), Path::new("."), None, Some(true)).unwrap();
    assert!(g.gpu.is_some(), "{}", g.log.join("\n"));
    run_to_end(&mut g);
    check(&g, "GPU");
}

#[test]
fn a_teleporter_carries_what_it_draws_in_to_its_destination() {
    use super::mp_cells::MpEffect;
    // téléporteur au fond de l'eau, destination dans l'air en haut à droite : ses mailles visent la maille de destination, et l'eau
    // aspirée y réapparaît
    let text = "départ scénario \"cuve vide\" grille 24 x 24 maille 1 cm
remplir rect (0, 0) (0.24, 0.12) avec \"eau\" à 20 °C
téléporteur rect (0.04, 0.03) (0.06, 0.05) vers (0.185, 0.185) 0.3 m/s rayon 1 cm
mesurer toutes les 0.1 s : masse \"eau\" dans disque (0.185, 0.185) rayon 4 cm comme \"arrivée\"
simuler 0.3 s
";
    let p = proto(text);
    let (s, _, _) = initial_state(&p, Path::new(".")).unwrap();
    let dst = s.idx(18, 18);
    let src: Vec<Option<MpEffect>> = s.special.iter().copied().filter(|e| matches!(e, Some(MpEffect::Teleporter { .. }))).collect();
    assert_eq!(src.len(), 4);
    assert!(src.iter().all(|e| *e == Some(MpEffect::Teleporter { dest: dst, speed: 0.3, radius: 1 })), "{src:?}");
    let mut r = Runner::new(p, Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let c = r.columns.iter().position(|c| c.starts_with("arrivée")).unwrap();
    let (first, last) = (r.rows[0][c], r.rows.last().unwrap()[c]);
    eprintln!("téléporteur : eau autour de la destination {first:.2e} → {last:.4} kg/m");
    assert!(first < 1e-6 && last > 1e-2, "rien n'est arrivé à destination : {first} → {last}");
    assert!(r.log.iter().any(|l| l.contains("téléporteur") && l.contains("vers (0.185, 0.185)")), "{}", r.log.join("\n"));
    // erreurs de lecture, puis de pose (destination hors du domaine, dans un solide, sous la zone)
    for (bad, what) in [
        ("téléporteur rect (0, 0) (0.02, 0.02)", "vers (x, y)"),
        ("téléporteur rect (0, 0) (0.02, 0.02) vers (0.1, 0.1) rayon -1 cm", "positif"),
        ("téléporteur rect (0, 0) (0.02, 0.02) vers (0.1, 0.1) vite", "vitesse d'aspiration"),
    ] {
        let e = parse(&format!("départ scénario \"cuve vide\"\n{bad}"), None).unwrap_err();
        assert!(e[0].line == 2 && e[0].msg.contains(what), "{bad} : {e:?}");
    }
    for (bad, what) in [
        ("téléporteur rect (0, 0) (0.02, 0.02) vers (0.5, 0.1)", "hors du domaine"),
        ("solide rect (0.1, 0.1) (0.12, 0.12) \"acier\"\ntéléporteur rect (0, 0) (0.02, 0.02) vers (0.11, 0.11)", "dans un solide"),
        ("puits rect (0.1, 0.1) (0.12, 0.12)
téléporteur rect (0, 0) (0.02, 0.02) vers (0.11, 0.11)", "autre cellule spéciale"),
    ] {
        let p = proto(&format!("départ scénario \"cuve vide\" grille 24 x 24 maille 1 cm\n{bad}\nsimuler 1 ms\n"));
        let e = initial_state(&p, Path::new(".")).err().unwrap_or_else(|| panic!("{bad} : pas d'erreur"));
        assert!(e.contains(what), "{bad} : {e}");
    }
}

#[test]
fn a_body_follows_motion_and_force_laws_written_as_formulas() {
    use super::mp_bodies::{LinLaw, RotLaw};
    // lecture : lois de translation, de rotation, force et couple d'un corps libre ; formules vérifiées à la lecture
    let p = proto(
        "départ scénario \"cuve vide\"
corps disque (0.1, 0.1) rayon 1 cm \"acier\" position formule \"x0 + 0.02*sin(2*pi*t/0.4)\" \"y0\" angle formule \"90*t\"
corps disque (0.2, 0.1) rayon 1 cm \"acier\" accélération formule \"-2*vx\" \"-9.81\" vitesse (0.3, 0) rotation formule \"360\"
corps disque (0.3, 0.1) rayon 1 cm \"acier\" libre force formule \"-100*(x - x0)\" \"-0.5*ay\" couple formule \"0\"
",
    );
    let motions: Vec<&super::mp_experiment::BodyMotion> =
        p.steps.iter().filter_map(|(s, _)| if let Step::Do(Action::Body { motion, .. }) = s { Some(motion) } else { None }).collect();
    assert!(matches!(&motions[0].lin_law, Some(LinLaw::Position(f)) if f[1] == "y0") && matches!(&motions[0].rot_law, Some(RotLaw::Angle(_))));
    assert!(matches!(&motions[1].lin_law, Some(LinLaw::Acceleration(_))) && motions[1].v == [0.3, 0.0] && matches!(&motions[1].rot_law, Some(RotLaw::Rate(_))));
    assert!(motions[2].free && motions[2].force.is_some() && motions[2].torque.as_deref() == Some("0"));
    let body = "corps disque (0.1, 0.1) rayon 1 cm \"acier\"";
    for (bad, what) in [
        ("position formule \"x0 + z\" \"y0\"", "« z » inconnu"),
        ("position \"x0\" \"y0\"", "il faut « position formule"),
        ("position formule \"x0\" \"y0\" vitesse formule \"1\" \"0\"", "une seule loi de translation"),
        ("angle formule \"t\" rotation formule \"1\"", "une seule loi de rotation"),
        ("libre position formule \"x0\" \"y0\"", "un corps libre suit l'écoulement"),
        ("force formule \"0\" \"0\"", "corps « libre »"),
        ("position formule \"x0\" \"y0\" vitesse (1, 0)", "deux translations"),
        ("rotation 30 angle formule \"t\"", "deux rotations"),
        ("position formule \"x0\" \"y0\" oscillation rotation 10 période 1 s", "oscillation"),
        ("pivot (0.1, 0.11) vitesse formule \"1\" \"0\"", "sur un pivot"),
    ] {
        let e = parse_all(&format!("départ scénario \"cuve vide\"\n{body} {bad}\n")).unwrap_err();
        assert!(e[0].line == 2 && e[0].msg.contains(what), "{bad} : {e:?}");
    }

    // mouvements imposés, comparés à leur solution exacte au bout de 0.1 s : position et angle posés à leur valeur, vitesse qui
    // dépend de la position et accélération qui dépend de la vitesse intégrées (Runge–Kutta 4)
    let text = "départ scénario \"cuve vide\" grille 40 x 20 maille 1 cm
corps disque (0.1, 0.1) rayon 1 cm \"acier\" position formule \"x0 + 0.02*sin(2*pi*t/0.4)\" \"y0\" angle formule \"90*t\"
corps disque (0.25, 0.15) rayon 1 cm \"acier\" accélération formule \"-2*vx\" \"-9.81\" vitesse (0.3, 0)
corps disque (0.35, 0.05) rayon 1 cm \"acier\" vitesse formule \"-5*(x - 0.32)\" \"0\" rotation formule \"360\"
simuler 0.1 s
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let b = &r.sim.bodies;
    let close = |a: f64, b: f64, tol: f64, what: &str| assert!((a - b).abs() < tol, "{what} : {a} au lieu de {b}");
    close(b[0].pos[0], 0.12, 1e-12, "position imposée");
    close(b[0].vel[0], 0.0, 1e-6, "vitesse d'une position imposée (dérivée)");
    close(b[0].angle, 9f64.to_radians(), 1e-12, "angle imposé");
    close(b[1].pos[0], 0.25 + 0.15 * (1.0 - (-0.2f64).exp()), 1e-9, "x d'une accélération -2 vx");
    close(b[1].pos[1], 0.15 - 0.5 * 9.81 * 0.01, 1e-9, "chute à g");
    close(b[1].vel[0], 0.3 * (-0.2f64).exp(), 1e-9, "vitesse amortie");
    close(b[1].vel[1], -0.981, 1e-9, "vitesse de chute");
    close(b[1].acc[1], -9.81, 1e-6, "accélération mesurée sur le pas");
    close(b[2].pos[0], 0.32 + 0.03 * (-0.5f64).exp(), 1e-9, "vitesse rappelée vers x = 0.32");
    close(b[2].angle, 36f64.to_radians(), 1e-12, "rotation imposée");

    // corps libre rappelé par un ressort (force en formule), lancé à 0.2 m/s dans l'air : il s'arrête au quart de période
    // T/4 = (π/2) √(m/k), à A = v₀ √(m/k) de son départ
    let text = "départ scénario \"cuve vide\" grille 40 x 20 maille 1 cm
corps disque (0.2, 0.1) rayon 1 cm \"acier\" libre bloqué y et rotation vitesse (0.2, 0) force formule \"-100*(x - x0)\" \"0\"
simuler jusqu'à ce que corps 1 vx < 0 au plus 1 s
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let b = &r.sim.bodies[0];
    let m = b.mass(b.density(r.sim.reg.solids[b.material].rho));
    let w = (100.0 / m).sqrt();
    let hit = r.log.iter().find(|l| l.contains("corps 1 vx < 0 m/s atteint")).unwrap_or_else(|| panic!("{}", r.log.join("\n")));
    let t = hit[hit.find("t = ").unwrap() + 4..hit.find(" s]").unwrap()].trim().parse::<f64>().unwrap();
    eprintln!("ressort : arrêt à t = {t:.4} s (T/4 = {:.4}), x − x0 = {:.5} m (A = {:.5})", 0.5 * std::f64::consts::PI / w, b.pos[0] - 0.2, 0.2 / w);
    // (condition lue en fin de pas : vue au plus un pas après le passage par zéro de la vitesse — relevée à l'instant de la
    // position, sans le demi-pas d'avance du saute-mouton)
    let (t4, h) = (0.5 * std::f64::consts::PI / w, r.sim.last_dt);
    assert!(t > t4 * 0.995 && t < t4 * 1.005 + h, "quart de période {t} pour {t4} (pas {h})");
    assert!(((b.pos[0] - 0.2) * w / 0.2 - 1.0).abs() < 0.02, "amplitude {} pour {}", b.pos[0] - 0.2, 0.2 / w);
}

#[test]
fn an_outlet_draws_the_fluid_out_at_its_imposed_speed() {
    // lecture : vitesse dirigée vers l'extérieur du bord ; « sortie » seule reste un bord ouvert
    let p = proto("départ scénario \"cuve vide\"\nbord bas sortie (0, -0.05)\nbord droite sortie\nbord haut sortie (0.1, 2 cm/s)\n");
    let acts: Vec<&Action> = p.steps.iter().filter_map(|(s, _)| if let Step::Do(a) = s { Some(a) } else { None }).collect();
    assert!(matches!(acts[0], Action::Boundary { side: 2, spec: BoundarySpec::Outlet { v } } if *v == [0.0, -0.05]), "{:?}", acts[0]);
    assert!(matches!(acts[1], Action::Boundary { side: 1, spec: BoundarySpec::Open(p) } if *p == 101325.0), "{:?}", acts[1]);
    assert!(matches!(acts[2], Action::Boundary { side: 3, spec: BoundarySpec::Outlet { v } } if (v[1] - 0.02).abs() < 1e-12), "{:?}", acts[2]);
    for bad in ["bord bas sortie (0, 0.05)", "bord gauche sortie (0.1, 0)", "bord droite sortie (0, 0.3)"] {
        let e = parse_all(&format!("départ scénario \"cuve vide\"\n{bad}\n")).unwrap_err();
        assert!(e[0].line == 2 && e[0].msg.contains("vers l'extérieur"), "{bad} : {e:?}");
    }
    // vidange par le fond, haut ouvert : l'eau sort à ρ v L (le débit mesuré au bord du bas), quelle que soit la hauteur
    let text = "départ scénario \"cuve vide\" grille 20 x 30 maille 1 cm
remplir rect (0, 0) (0.2, 0.2) avec \"eau\"
bord bas sortie (0, -0.05)
mesurer toutes les 50 ms : masse \"eau\", débit massique \"eau\" à travers ligne (0, 0) (0.2, 0)
simuler 1 s
";
    let check = |r: &Runner, what: &str| {
        let log = r.log.join("\n");
        assert!(log.contains("bord bas : sortie à (0, -0.05) m/s"), "{log}");
        let eau = r.sim.reg.phases.iter().position(|p| p.name == "eau").unwrap();
        let rho = r.sim.reg.phases[eau].rho(101325.0, 293.15);
        let q = -rho * 0.05 * 0.2;
        // (premier intervalle : la mise en route de l'écoulement, sa vitesse partant de zéro)
        assert!((r.rows[1][3] / q - 1.0).abs() < 2e-2, "{what} : débit {} pour {q} au premier relevé", r.rows[1][3]);
        for row in &r.rows[2..] {
            assert!((row[3] / q - 1.0).abs() < 2e-3, "{what} : débit {} pour {q} à t = {}", row[3], row[0]);
        }
        let (first, last) = (&r.rows[0], r.rows.last().unwrap());
        let lost = first[2] - last[2];
        eprintln!("{what} : {lost:.5} kg/m sortis en {:.3} s (ρ v L t = {:.5})", last[0], -q * last[0]);
        assert!((lost / (-q * last[0]) - 1.0).abs() < 2e-3, "{what} : {lost} kg/m sortis pour {}", -q * last[0]);
    };
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    check(&r, "CPU");
    let probe = build_scenario(MpScenario::DamBreak, 40, 30, 0.01, 9.81);
    if super::mp_gpu_tests::gpu_or_skip(&probe).is_none() {
        return;
    }
    let mut g = Runner::new(proto(text), Path::new("."), None, Some(true)).unwrap();
    assert!(g.gpu.is_some(), "{}", g.log.join("\n"));
    run_to_end(&mut g);
    check(&g, "GPU");
}

#[test]
fn the_flow_rate_through_a_line_is_measured_along_the_faces() {
    // lecture
    let p = proto("départ scénario \"cuve vide\"\nmesurer toutes les 1 ms : débit massique \"eau\" à travers ligne (0.1, 0) (0.1, 0.2) comme \"q\", débit à travers ligne (0, 0.1) (0.3, 0.1)\n");
    assert_eq!(p.measures[0].0, Measure::Flux { fluid: Some("eau".into()), mass: true, a: [0.1, 0.0], b: [0.1, 0.2], label: Some("q".into()) });
    assert_eq!(p.measures[1].0, Measure::Flux { fluid: None, mass: false, a: [0.0, 0.1], b: [0.3, 0.1], label: None });
    for (bad, what) in [
        ("débit à travers ligne (0.1, 0) (0.2, 0.1)", "horizontale ou verticale"),
        ("débit \"eau\" ligne (0.1, 0) (0.1, 0.1)", "à travers ligne"),
        ("débit à travers (0.1, 0) (0.1, 0.1)", "à travers ligne"),
    ] {
        let e = parse_all(&format!("départ scénario \"cuve vide\"\nmesurer toutes les 1 ms : {bad}\n")).unwrap_err();
        assert!(e[0].line == 2 && e[0].msg.contains(what), "{bad} : {e:?}");
    }
    let e = Runner::new(proto("départ scénario \"cuve vide\" grille 10 x 10 maille 1 cm\nmesurer toutes les 1 ms : débit à travers ligne (0.5, 0) (0.5, 0.1)\nsimuler 1 ms\n"), Path::new("."), None, Some(false)).err().unwrap();
    assert!(e.contains("hors du domaine"), "{e}");

    // champ de vitesse uniforme au départ, eau au fond (5 rangées), air au-dessus : débits exacts
    let text = "départ scénario \"cuve vide\" grille 10 x 10 maille 1 cm
remplir rect (0, 0) (0.1, 0.05) avec \"eau\"
champ vx formule \"0.2\"
champ vy formule \"-0.1\"
mesurer toutes les 1 ms : débit à travers ligne (0.05, 0) (0.05, 0.1), débit \"eau\" à travers ligne (0.05, 0) (0.05, 0.1), débit massique \"eau\" à travers ligne (0.05, 0) (0.05, 0.1), débit à travers ligne (0, 0.03) (0.1, 0.03), débit \"air\" à travers ligne (0, 0.03) (0.1, 0.03), débit à travers ligne (0.02, 0.06) (0.08, 0.06) comme \"q\"
simuler 1 ms
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    assert_eq!(r.columns[3], "débit eau à travers ligne (0.05, 0) (0.05, 0.1) (m²/s)", "{:?}", r.columns);
    assert_eq!(r.columns[4], "débit massique eau à travers ligne (0.05, 0) (0.05, 0.1) (kg/(m·s))");
    assert_eq!(r.columns[7], "q (m²/s)");
    let row = &r.rows[0];
    assert_eq!(row[0], 0.0);
    // tout le fluide : 0.2 m/s sur 10 cm ; l'eau : sur 5 cm ; à travers y = 3 cm, l'eau descend (maille amont : celle du dessus) ; à
    // travers y = 6 cm, de x = 2 à 8 cm, l'air descend
    for (k, w) in [(2, 0.02), (3, 0.01), (5, -0.01), (6, 0.0), (7, -0.006)] {
        assert!((row[k] - w).abs() < 1e-12, "{} : {} au lieu de {w}", r.columns[k], row[k]);
    }
    assert!(row[4] / row[3] > 990.0 && row[4] / row[3] < 1005.0, "masse volumique de l'eau : {}", row[4] / row[3]);

    // le débit relevé est le débit moyen depuis le relevé précédent, compté par le transport : débit × durée, sommé sur les intervalles,
    // donne exactement la masse passée. Bilan (masse passée au plus, plus grand écart) ; `sign` : −1 pour une zone du côté −
    let balance = |r: &Runner, sign: f64| -> (f64, f64) {
        let (m0, mut acc, mut worst, mut m_max) = (r.rows[0][2], 0.0f64, 0.0f64, 0.0f64);
        for w in r.rows.windows(2) {
            acc += sign * w[1][3] * (w[1][0] - w[0][0]);
            worst = worst.max((acc - (w[1][2] - m0)).abs());
            m_max = m_max.max((w[1][2] - m0).abs());
        }
        (m_max, worst)
    };
    // rupture de barrage : l'eau qui passe x = 20 cm est celle qui s'accumule à droite
    let dam = "départ scénario \"Rupture de barrage\" grille 40 x 30 maille 1 cm
mesurer toutes les 2 ms : masse \"eau\" dans rect (0.2, 0) (0.4, 0.3), débit massique \"eau\" à travers ligne (0.2, 0) (0.2, 0.3)
simuler 0.3 s
";
    let mut r = Runner::new(proto(dam), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let (m_max, worst) = balance(&r, 1.0);
    eprintln!("barrage (CPU) : {m_max:.4} kg/m passés à droite au plus, écart au débit intégré {worst:.2e} kg/m");
    assert!(m_max > 2.0, "l'eau n'est pas arrivée à droite : {m_max}");
    assert!(worst < 1e-9 * m_max, "débit intégré et masse accumulée : écart {worst} pour {m_max}");
    // sable qui tombe dans l'eau : le débit des grains compte aussi leur chute à travers le fluide (sédimentation)
    let sand = "départ scénario \"sédimentation\" grille 15 x 20 maille 2 cm
mesurer toutes les 10 ms : masse \"sable\" dans rect (0, 0) (0.3, 0.12), débit massique \"sable\" à travers ligne (0, 0.12) (0.3, 0.12)
simuler 1.5 s
";
    let mut s = Runner::new(proto(sand), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut s);
    let (s_max, s_worst) = balance(&s, -1.0);
    eprintln!("sédimentation (CPU) : {s_max:.4} kg/m de sable passés sous 12 cm au plus, écart {s_worst:.2e} kg/m");
    assert!(s_max > 0.5, "le sable n'est pas descendu sous 12 cm : {s_max}\n{}", s.log.join("\n"));
    assert!(s_worst < 1e-9 * s_max, "sable : écart {s_worst} pour {s_max}");
    // disque poussé à travers la ligne : l'eau qu'il chasse de maille en maille est comptée aussi
    let body = "départ scénario \"cuve vide\" grille 30 x 20 maille 1 cm
remplir rect (0, 0) (0.3, 0.12) avec \"eau\"
corps disque (0.08, 0.06) rayon 2 cm \"acier\" vitesse (0.3, 0)
mesurer toutes les 5 ms : masse \"eau\" dans rect (0.15, 0) (0.3, 0.2), débit massique \"eau\" à travers ligne (0.15, 0) (0.15, 0.2)
simuler 0.3 s
";
    let mut b = Runner::new(proto(body), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut b);
    let (b_max, b_worst) = balance(&b, 1.0);
    eprintln!("corps poussé (CPU) : {b_max:.4} kg/m d'écart de masse à droite au plus, écart au débit intégré {b_worst:.2e} kg/m");
    assert!(b.sim.bodies[0].pos[0] > 0.16 && b_max > 0.1, "le disque n'a pas passé la ligne : x = {}, {b_max}", b.sim.bodies[0].pos[0]);
    assert!(b_worst < 1e-9 * b_max, "corps : écart {b_worst} pour {b_max}");
    // lit fluidisé : l'air traverse le lit tassé par ses pores (percolation) ; entre deux lignes, la masse d'air et de sable change de
    // ce qui entre par l'une moins ce qui sort par l'autre
    let bed = "départ scénario \"lit fluidisé\" grille 20 x 40 maille 1 cm
mesurer toutes les 5 ms : masse \"air\" dans rect (0, 0.05) (0.2, 0.1), débit massique \"air\" à travers ligne (0, 0.05) (0.2, 0.05), débit massique \"air\" à travers ligne (0, 0.1) (0.2, 0.1), masse \"sable grossier\" dans rect (0, 0.05) (0.2, 0.1), débit massique \"sable grossier\" à travers ligne (0, 0.05) (0.2, 0.05), débit massique \"sable grossier\" à travers ligne (0, 0.1) (0.2, 0.1)
simuler 0.2 s
";
    let between = |r: &Runner, c: usize| -> (f64, f64, f64) {
        let (m0, mut acc, mut worst, mut m_max, mut through) = (r.rows[0][c], 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for w in r.rows.windows(2) {
            let dt = w[1][0] - w[0][0];
            acc += (w[1][c + 1] - w[1][c + 2]) * dt;
            through += w[1][c + 1].abs() * dt;
            worst = worst.max((acc - (w[1][c] - m0)).abs());
            m_max = m_max.max((w[1][c] - m0).abs());
        }
        (m_max, through, worst)
    };
    let mut f = Runner::new(proto(bed), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut f);
    for (c, what) in [(2, "air"), (5, "sable")] {
        let (m_max, through, worst) = between(&f, c);
        eprintln!("lit fluidisé (CPU), {what} : passé {through:.4e} kg/m, variation {m_max:.4e} kg/m, écart {worst:.2e} kg/m");
        assert!(through > 1e-3 && worst < 1e-9 * through.max(m_max), "lit, {what} : écart {worst} pour {through}");
    }

    // GPU : mêmes comptes (cumuls en f32 sur le GPU, repris en f64 à chaque relecture)
    let probe = build_scenario(MpScenario::DamBreak, 40, 30, 0.01, 9.81);
    if super::mp_gpu_tests::gpu_or_skip(&probe).is_none() {
        return;
    }
    for (text, sign, cpu_max, what) in [(dam, 1.0, m_max, "barrage"), (sand, -1.0, s_max, "sédimentation"), (body, 1.0, b_max, "corps poussé")] {
        let mut g = Runner::new(proto(text), Path::new("."), None, Some(true)).unwrap();
        assert!(g.gpu.is_some(), "{}", g.log.join("\n"));
        run_to_end(&mut g);
        let (g_max, g_worst) = balance(&g, sign);
        eprintln!("{what} (GPU) : {g_max:.4} kg/m au plus (CPU {cpu_max:.4}), écart au débit intégré {g_worst:.2e} kg/m");
        assert!(g_worst < 1e-3 * g_max, "{what} (GPU) : écart {g_worst} pour {g_max}");
        assert!((g_max / cpu_max - 1.0).abs() < 0.1, "{what} : GPU {g_max} / CPU {cpu_max}");
    }
    let mut g = Runner::new(proto(bed), Path::new("."), None, Some(true)).unwrap();
    assert!(g.gpu.is_some(), "{}", g.log.join("\n"));
    run_to_end(&mut g);
    for (c, what) in [(2, "air"), (5, "sable")] {
        let (m_max, through, worst) = between(&g, c);
        eprintln!("lit fluidisé (GPU), {what} : passé {through:.4e} kg/m, variation {m_max:.4e} kg/m, écart {worst:.2e} kg/m");
        assert!(through > 1e-3 && worst < 1e-3 * through.max(m_max), "lit (GPU), {what} : écart {worst} pour {through}");
    }
}

#[test]
fn two_measures_of_the_same_name_are_refused_with_the_other_line() {
    // deux colonnes du même nom ne se distingueraient que par l'unité (ou pas du tout) : refusées comme deux vidéos du même nom
    let start = "départ scénario \"cuve vide\" grille 10 x 10 maille 1 cm\n";
    let err = |measures: &str| {
        Runner::new(proto(&format!("{start}{measures}simuler 1 ms\n")), Path::new("."), None, Some(false)).err().unwrap_or_else(|| panic!("{measures}"))
    };
    for (measures, what) in [
        ("mesurer toutes les 1 ms : p en (0.05, 0.05) comme \"a\", T en (0.02, 0.02) comme \"a\"\n", "ligne 2 : deux mesures nommées « a » sur cette ligne"),
        ("mesurer toutes les 1 ms : p en (0.05, 0.05) comme \"a\"\nmesurer : T en (0.02, 0.02) comme \"a\"\n", "ligne 3 : deux mesures nommées « a » (l'autre à la ligne 2)"),
        // noms par défaut identiques
        ("mesurer toutes les 1 ms : p en (0.05, 0.05), p en (0.05, 0.05)\n", "deux mesures nommées"),
        ("mesurer toutes les 1 ms : p en (0.05, 0.05) comme \"t\"\n", "(le temps et les pas ont leurs colonnes)"),
        ("mesurer toutes les 1 ms : p en (0.05, 0.05) comme \"pas\"\n", "(le temps et les pas ont leurs colonnes)"),
        ("mesurer toutes les 1 ms : stats, p en (0.05, 0.05) comme \"dt\"\n", "ligne 2 : la mesure « dt (Pa) » porte le nom d'une colonne de « stats »"),
        ("mesurer toutes les 1 ms : p en (0.05, 0.05) comme \"p max\"\nmesurer : stats\n", "ligne 2 : la mesure « p max (Pa) »"),
    ] {
        let e = err(measures);
        assert!(e.contains(what) && e.contains("comme"), "{measures} : {e}");
    }
    // majuscules comprises : la température « T » n'est pas le temps « t »
    let r = run(&format!("{start}mesurer toutes les 1 ms : stats, T en (0.05, 0.05) comme \"T\", p en (0.05, 0.05) comme \"P max\"\nsimuler 1 ms\n"), None);
    assert!(r.columns.iter().any(|c| c == "T (K)") && r.columns.iter().any(|c| c == "P max (Pa)"), "{:?}", r.columns);
}

#[test]
fn the_front_of_a_fluid_is_the_furthest_point_of_its_half_fraction_line() {
    // cuve de 10 × 10 mailles de 1 cm, relevé au départ : bords d'un bloc d'eau sur des faces (le front y est), dans les quatre
    // directions ; contre une paroi (sur la paroi) ; deux blocs, un seul dans la zone ; bord au milieu d'une maille (α = ½ au
    // centre : le front y est), aux 7/10 d'une maille (interpolé entre les centres : à moins d'une demi-maille) ; pas d'eau : NaN
    let front = |fill: &str, m: &str| {
        let text = format!("départ scénario \"cuve vide\" grille 10 x 10 maille 1 cm\n{fill}mesurer toutes les 1 ms : {m}\nsimuler 1 ms\n");
        let r = run(&text, None);
        (r.rows[0][2], r.columns[2].clone())
    };
    let block = "remplir rect (0.03, 0.02) (0.07, 0.05) avec \"eau\"\n";
    for (m, want, name) in [
        ("front \"eau\"", 0.07, "front eau à droite (m)"),
        ("front \"eau\" vers la droite", 0.07, "front eau à droite (m)"),
        ("front \"eau\" vers la gauche", 0.03, "front eau à gauche (m)"),
        ("front \"eau\" vers le haut", 0.05, "front eau en haut (m)"),
        ("front \"eau\" vers bas", 0.02, "front eau en bas (m)"),
    ] {
        let (v, col) = front(block, m);
        assert!((v - want).abs() < 1e-12 && col == name, "{m} : {v} {col}");
    }
    let two = "remplir rect (0, 0) (0.03, 0.03) avec \"eau\"\nremplir rect (0.06, 0) (0.1, 0.03) avec \"eau\"\n";
    assert!((front(two, "front \"eau\"").0 - 0.1).abs() < 1e-12);
    let (v, col) = front(two, "front \"eau\" dans rect (0, 0) (0.05, 0.1)");
    assert!((v - 0.03).abs() < 1e-12 && col == "front eau à droite dans rect (0, 0) (0.05, 0.1) (m)", "{v} {col}");
    assert!((front(two, "front \"eau\" vers la gauche dans rect (0.05, 0) (0.1, 0.1)").0 - 0.06).abs() < 1e-12);
    assert!(front("", "front \"eau\"").0.is_nan());
    // (`remplir` remplit des mailles entières : fractions posées à la main) une seule maille d'eau, (5, 0), entre deux mailles
    // d'air : α = ½ met le front en son centre, 0.7 aux 2/7 de sa demi-maille, 1 sur sa face ; sous ½, pas de front
    let mut s = build_scenario(MpScenario::Empty, 10, 10, 0.01, 9.81);
    let k = s.reg.phases.iter().position(|p| p.name == "eau").unwrap();
    let cells: Vec<usize> = (0..100).collect();
    for (alpha, want) in [(0.5, 0.055), (0.7, 0.055 + 0.2 / 0.7 * 0.01), (1.0, 0.06), (0.4, f64::NAN)] {
        let c = s.idx(5, 0);
        s.alpha[k][c] = alpha;
        let v = super::mp_experiment::front_value(&s, k, 0, &cells);
        assert!((v - want).abs() < 1e-12 || (v.is_nan() && want.is_nan()), "α = {alpha} : {v}");
        let left = super::mp_experiment::front_value(&s, k, 1, &cells);
        assert!((left - (0.11 - want)).abs() < 1e-12 || (left.is_nan() && want.is_nan()), "α = {alpha} vers la gauche : {left}");
    }
    for (bad, what) in [("front", "le fluide"), ("front \"eau\" vers devant", "direction « devant » du front : droite, gauche, haut ou bas")] {
        let e = parse_all(&format!("départ scénario \"cuve vide\"\nmesurer toutes les 1 ms : {bad}\n")).unwrap_err();
        assert!(e[0].msg.contains(what), "{bad} : {e:?}");
    }
}

#[test]
fn a_dam_break_front_runs_like_martin_and_moyce_with_the_known_lead() {
    // Martin & Moyce (1952) : colonne d'eau de largeur a = 2¼ po et de hauteur 2a (n² = 2) qui s'effondre sur un fond sec ; front
    // Z = x/a selon T = t √(2g/a), série du tableau 2 (a = 2¼ po) telle que la reprennent les validations numériques. Maille a/12
    // (experiences/martin_moyce.exp est à a/24 ; de a/12 à a/48 l'avance bouge de moins de 0.06 en T) : même vitesse du front en
    // fin de course (dZ/dT 1.32 pour 1.33), mais le front simulé passe chaque position 0.14 à 0.23 plus tôt en T (+5 à +15 % en
    // Z) — l'avance connue des calculs sur cette expérience (ouverture de la vanne, frottement du fond)
    let a: f64 = 0.05715;
    let text = format!(
        "départ scénario \"cuve vide\" grille 63 x 30 maille {} mm gravité 9.81\nremplir rect (0, 0) ({a}, {}) avec \"eau\"\n\
         mesurer toutes les 1 ms : front \"eau\"\nsimuler jusqu'à ce que front \"eau\" > {} cm au plus 0.3 s\n",
        a / 12.0 * 1e3,
        2.0 * a,
        4.5 * a * 100.0
    );
    let r = run(&text, None);
    let k = (2.0 * 9.81 / a).sqrt();
    let (ts, zs): (Vec<f64>, Vec<f64>) = r.rows.iter().map(|row| (row[0] * k, row[2] / a)).unzip();
    // T simulé où le front passe Z, interpolé entre deux relevés
    let t_at = |z: f64| {
        let i = zs.iter().position(|&v| v >= z).unwrap_or_else(|| panic!("Z = {z} jamais atteint : {zs:?}"));
        ts[i - 1] + (z - zs[i - 1]) / (zs[i] - zs[i - 1]) * (ts[i] - ts[i - 1])
    };
    let mm = [
        (0.41, 1.11),
        (0.84, 1.22),
        (1.19, 1.44),
        (1.43, 1.67),
        (1.63, 1.89),
        (1.83, 2.11),
        (1.98, 2.33),
        (2.20, 2.56),
        (2.32, 2.78),
        (2.51, 3.00),
        (2.65, 3.22),
        (2.83, 3.44),
        (2.98, 3.67),
        (3.11, 3.89),
        (3.33, 4.11),
    ];
    // (au premier point, T = 0.41, le front simulé est encore juste derrière : 0.08 plus tard)
    for (t, z) in &mm[1..] {
        let lead = t_at(*z) - t;
        assert!((-0.26..=-0.12).contains(&lead), "Z = {z} : T simulé {:.3} pour {t}", t_at(*z));
    }
    let slope = 2.0 / (t_at(4.0) - t_at(2.0));
    assert!((slope / (2.0 / 1.5) - 1.0).abs() < 0.03, "pente {slope}");
    // arrêt sur le seuil : dernier relevé juste au-delà de 4.5 a
    let last = *zs.last().unwrap();
    assert!((4.5..4.6).contains(&last), "{last}");
}

#[test]
fn a_point_probe_interpolates_between_the_neighbouring_cells() {
    // champs linéaires : l'interpolation bilinéaire les rend exactement, entre les centres des mailles pour T, entre les faces pour
    // les vitesses ; au centre d'une maille, sa valeur ; à moins d'une demi-maille du bord, la rangée de mailles la plus proche
    let text = "départ scénario \"cuve vide\" grille 10 x 10 maille 1 cm
champ T formule \"300 + 1000*x + 2000*y\"
champ vx formule \"0.1 + 2*y\"
champ vy formule \"0.05 + 3*x\"
mesurer toutes les 1 ms : T en (0.033, 0.047), T en (0.035, 0.045), T en (0.002, 0.047), vx en (0.033, 0.047), vy en (0.033, 0.047), vitesse en (0.033, 0.047)
simuler 1 ms
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let row = &r.rows[0];
    assert_eq!(row[0], 0.0, "{:?}", r.columns);
    let want = [427.0, 425.0, 399.0, 0.194, 0.149, 0.194f64.hypot(0.149)];
    for (k, w) in want.iter().enumerate() {
        assert!((row[2 + k] - w).abs() < 1e-9 * w.max(1.0), "{} : {} au lieu de {w}", r.columns[2 + k], row[2 + k]);
    }

    // maille solide voisine : écartée pour p (poids des autres renormalisés), comptée pour T ; point dans le solide : pas de pression
    let text = "départ scénario \"cuve vide\" grille 10 x 10 maille 1 cm
remplir rect (0, 0) (0.1, 0.05) avec \"eau\"
solide rect (0.04, 0) (0.06, 0.03) \"acier\" à 350 K
mesurer toutes les 1 ms : p en (0.038, 0.012), p en (0.045, 0.015), T en (0.038, 0.012)
simuler 1 ms
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let row = r.rows.last().unwrap();
    let s = &r.sim;
    assert!(s.is_solid(s.idx(4, 1)) && !s.is_solid(s.idx(3, 1)), "solide mal placé");
    // (0.038, 0.012) : colonnes 3 (0.7) et 4 (0.3, solide), rangées 0 (0.3) et 1 (0.7)
    let at = |f: &[f64], i: usize, j: usize| f[s.idx(i, j)];
    let p = 0.3 * at(&s.p, 3, 0) + 0.7 * at(&s.p, 3, 1);
    assert!((row[2] - p).abs() < 1e-9 * p.abs(), "p : {} au lieu de {p}", row[2]);
    assert!(row[3].is_nan(), "p dans le solide : {}", row[3]);
    let t = 0.7 * (0.3 * at(&s.temp, 3, 0) + 0.7 * at(&s.temp, 3, 1)) + 0.3 * (0.3 * at(&s.temp, 4, 0) + 0.7 * at(&s.temp, 4, 1));
    assert!((row[4] - t).abs() < 1e-9 * t, "T : {} au lieu de {t}", row[4]);
    assert!(at(&s.temp, 4, 1) > at(&s.temp, 3, 1) + 10.0, "le solide est plus chaud que l'eau : {} / {}", at(&s.temp, 4, 1), at(&s.temp, 3, 1));
}

#[test]
fn a_condition_can_combine_comparisons_with_and_or() {
    use super::mp_experiment::{BodyQty, Clause, Cmp};
    // lecture : comparaisons reliées par « et » ou par « ou » (sans mélange), durée maximale à la fin
    let p = proto(
        "départ scénario \"cuve vide\"
         simuler jusqu'à ce que max T dans partout > 400 K ou corps 1 y < 5 cm ou corps 1 angle > 1.5 rad au plus 2 s
         simuler jusqu'à ce que corps 1 vy > -0.01 et corps 1 y < 0.05
",
    );
    match &p.steps[0].0 {
        Step::UntilCond { clauses, logic: super::mp_experiment::Logic::Any(_), limit: Some(l) } if clauses.len() == 3 && *l == 2.0 => {
            assert!(matches!(clauses[0], Clause { measure: Measure::Probe { q: Quantity::T, reduce: Reduce::Max, .. }, cmp: Cmp::Gt, value: super::mp_experiment::Threshold::Num(value) } if value == 400.0));
            assert!(matches!(clauses[1], Clause { measure: Measure::Body { who: super::mp_experiment::Who::Rank(0), q: BodyQty::Y, .. }, cmp: Cmp::Lt, value: super::mp_experiment::Threshold::Num(value) } if (value - 0.05).abs() < 1e-12));
            assert!(matches!(clauses[2], Clause { measure: Measure::Body { q: BodyQty::Angle, .. }, cmp: Cmp::Gt, value: super::mp_experiment::Threshold::Num(value) } if (value - 1.5f64.to_degrees()).abs() < 1e-9));
        }
        s => panic!("{s:?}"),
    }
    assert!(matches!(&p.steps[1].0, Step::UntilCond { clauses, logic: super::mp_experiment::Logic::All(_), limit: None } if clauses.len() == 2));
    for (bad, what) in [
        ("simuler jusqu'à ce que corps 1 y < 0.1 et corps 1 x > 0 ou corps 1 vy < 0", "mettez des parenthèses"),
        ("simuler jusqu'à ce que (corps 1 y < 0.1 ou corps 1 x > 0", "il manque « ) »"),
        ("simuler jusqu'à ce que corps 1 y < 0.1 et stats < 3", "stats"),
        ("simuler jusqu'à ce que corps 1 y < 0.1 ou corps 1 x 0.2", "comparaison"),
        ("simuler jusqu'à ce que corps 1 y < 0.1 et", ""),
    ] {
        let e = parse_all(&format!("départ scénario \"cuve vide\"\n{bad}\n")).unwrap_err();
        assert!(e[0].line == 2 && e[0].msg.contains(what), "{bad} : {e:?}");
    }

    // déroulement : le disque d'acier qui tombe dans l'air ; « ou » s'arrête à la première comparaison vraie, « et » attend toutes
    let mut r = Runner::new(
        proto(
            "départ scénario \"cuve vide\" grille 20 x 40 maille 5 mm
             corps disque (0.05, 0.15) rayon 1 cm \"acier\" libre
             simuler jusqu'à ce que corps 1 y < -1 ou corps 1 y < 0.1 au plus 1 s
             simuler jusqu'à ce que corps 1 y < 0.08 et corps 1 x > 1 au plus 20 ms
             simuler jusqu'à ce que corps 1 y < 0.09 et corps 1 x > 0.04
",
        ),
        Path::new("."),
        None,
        Some(false),
    )
    .unwrap();
    run_to_end(&mut r);
    let log = r.log.join("\n");
    let num = |s: &str| s.trim().parse::<f64>().unwrap_or_else(|e| panic!("« {s} » : {e}"));
    // [t = … s] ligne 3 : corps 1 y < -1 m ou corps 1 y < 0.1 m atteint (y m ; y m)
    let hit = r.log.iter().find(|l| l.contains("corps 1 y < -1 m ou corps 1 y < 0.1 m atteint (")).unwrap_or_else(|| panic!("{log}"));
    let t1 = num(&hit[hit.find("t = ").unwrap() + 4..hit.find(" s]").unwrap()]);
    let t_free = (2.0 * 0.05 / 9.81f64).sqrt();
    assert!((t1 / t_free - 1.0).abs() < 0.05, "temps de chute {t1} pour {t_free}");
    // « et » : le disque passe sous 8 cm, mais x reste à 5 cm : la condition court jusqu'au bout des 20 ms
    let miss = r
        .log
        .iter()
        .find(|l| l.contains("corps 1 y < 0.08 m et corps 1 x > 1 m non atteint au bout du temps permis ("))
        .unwrap_or_else(|| panic!("{log}"));
    let vals: Vec<f64> = miss[miss.rfind('(').unwrap() + 1..miss.rfind(')').unwrap()].split(" ; ").map(|v| num(v.trim_end_matches(" m"))).collect();
    assert!(vals.len() == 2 && vals[0] < 0.08 && (vals[1] - 0.05).abs() < 1e-3, "{miss}");
    assert!(log.contains("corps 1 y < 0.09 m et corps 1 x > 0.04 m déjà vrai"), "{log}");
    assert!((r.sim.time - (t1 + 0.02)).abs() < 2e-6, "t = {} (attendu {})", r.sim.time, t1 + 0.02);
}

#[test]
fn a_condition_stops_the_gpu_run_like_the_cpu_run() {
    // eau chauffée par le fond : la condition sur la température d'une sonde arrête le calcul au même moment sur le CPU et le GPU
    // (« et » avec une comparaison toujours vraie : le GPU repasse au pas unique à l'approche du seuil de l'autre)
    let text = "départ scénario \"cuve vide\" grille 12 x 12 maille 1 cm
remplir rect (0, 0) (0.12, 0.08) avec \"eau\" à 20 °C
chauffer rect (0.03, 0) (0.09, 0.02) à 360 K
simuler jusqu'à ce que T en (0.06, 0.015) > 320 K et max T dans partout < 1000 K au plus 5 s
";
    let stop = |r: &Runner| -> f64 {
        let l = r.log.iter().find(|l| l.contains("> 320 K et ") && l.contains("< 1000 K atteint")).unwrap_or_else(|| panic!("{}", r.log.join("\n")));
        l[l.find("t = ").unwrap() + 4..l.find(" s]").unwrap()].trim().parse().unwrap()
    };
    let mut cpu = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut cpu);
    let t_cpu = stop(&cpu);
    assert!(t_cpu > 0.0 && t_cpu < 5.0 && (cpu.sim.time - t_cpu).abs() < 1e-6, "CPU : arrêt à {t_cpu}, t final {}", cpu.sim.time);
    let probe = build_scenario(MpScenario::DamBreak, 40, 30, 0.01, 9.81);
    if super::mp_gpu_tests::gpu_or_skip(&probe).is_none() {
        return;
    }
    let mut gpu = Runner::new(proto(text), Path::new("."), None, Some(true)).unwrap();
    assert!(gpu.gpu.is_some(), "{}", gpu.log.join("\n"));
    run_to_end(&mut gpu);
    let t_gpu = stop(&gpu);
    eprintln!("condition : CPU à {t_cpu:.4} s, GPU à {t_gpu:.4} s");
    // le GPU vérifie après chaque série de pas (au plus 8) : même moment à quelques pas près
    assert!((t_gpu - t_cpu).abs() < 0.05 * t_cpu, "arrêt : CPU {t_cpu} / GPU {t_gpu}");
}

/// instant d'une ligne du journal « [t = … s] … »
fn log_time(l: &str) -> f64 {
    l[l.find("t = ").unwrap() + 4..l.find(" s]").unwrap()].trim().parse().unwrap()
}

#[test]
fn a_when_rule_acts_each_time_its_condition_becomes_true() {
    // disque lâché dans l'air : « y < 15 cm » devient vrai une fois, à t = √(2 × 0.05 m / g) ; « y < 25 cm » l'est dès le départ
    // (faite tout de suite, une seule fois) ; lecture et erreurs
    let text = "départ scénario \"cuve vide\" grille 30 x 30 maille 1 cm
corps disque (0.15, 0.2) rayon 1 cm \"acier\" libre
quand corps 1 y < 25 cm : marque \"déjà\"
quand corps 1 y < 15 cm : marque \"passé\"
simuler 0.15 s
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let marks = |what: &str| -> Vec<f64> { r.log.iter().filter(|l| l.contains(&format!("repère « {what} »"))).map(|l| log_time(l)).collect() };
    let (deja, passe) = (marks("déjà"), marks("passé"));
    let expect = (2.0 * 0.05 / 9.81f64).sqrt();
    eprintln!("quand : « déjà » à {deja:?}, « passé » à {passe:?} (chute de 5 cm : {expect:.4} s)");
    assert!(deja == [0.0], "{deja:?}\n{}", r.log.join("\n"));
    // (au premier pas qui franchit le seuil, jamais avant)
    assert!(passe.len() == 1 && passe[0] >= expect - 2e-4 && passe[0] < expect + 5e-3, "{passe:?}\n{}", r.log.join("\n"));
    assert!(r.log.iter().any(|l| l.contains("ligne 4 : quand corps 1 y < 0.15 m — 1 fois")), "{}", r.log.join("\n"));
    for (bad, what) in [
        ("quand corps 1 y < 0.1 : simuler 1 s", "une seule action"),
        ("quand corps 1 y < 0.1", "« quand » sans son « fin »"),
        ("quand stats < 3 : marque \"x\"", "relevé"),
        ("toutes les 1 s : quand corps 1 y < 0.1 : marque \"x\"", "règle « quand »"),
        ("quand corps 1 y < 0.1 : quand corps 1 y > 0.2 : pause", "autre règle"),
    ] {
        let e = parse(&format!("départ scénario \"cuve vide\"\n{bad}"), None).unwrap_err();
        assert!(e[0].line == 2 && e[0].msg.contains(what), "{bad} : {e:?}");
    }
    // une pause sur un événement est permise
    assert!(parse("départ scénario \"cuve vide\"\nquand max T dans partout > 400 K : pause\n", None).is_ok());
}

/// cuve d'air fermée (18 × 16 mailles) gonflée par un compresseur dans sa paroi gauche (0.5 m/s sur 2 cm : la pression monte
/// d'environ γ p Q / V ≈ 49 kPa/s) ; soupape de 2 cm dans le couvercle, ouverte au-dessus de 104 kPa, refermée sous 102 kPa
const SAFETY_VALVE: &str = "départ scénario \"cuve vide\" grille 30 x 24 maille 1 cm
bord haut ouvert
pas max 2 ms
solide rect (0.05, 0.02) (0.25, 0.2) \"acier\"
effacer rect (0.06, 0.03) (0.24, 0.19)
effacer rect (0.05, 0.1) (0.06, 0.12)
pompe rect (0.05, 0.1) (0.06, 0.12) (0.5, 0) m/s
effacer rect (0.14, 0.19) (0.16, 0.2)
vanne rect (0.14, 0.19) (0.16, 0.2) fermée
quand p en (0.15, 0.1) > 104 kPa : vanne rect (0.14, 0.19) (0.16, 0.2) ouverte
quand p en (0.15, 0.1) < 102 kPa : vanne rect (0.14, 0.19) (0.16, 0.2) fermée
mesurer toutes les 2 ms : p en (0.15, 0.1) comme \"p cuve\"
simuler 0.3 s
";

/// (nombre d'ouvertures de la soupape, pression la plus haute, pression la plus basse après la première ouverture)
fn safety_valve_run(gpu: bool) -> (usize, f64, f64) {
    let mut r = Runner::new(proto(SAFETY_VALVE), Path::new("."), None, Some(gpu)).unwrap();
    assert!(r.gpu.is_some() == gpu, "{}", r.log.join("\n"));
    run_to_end(&mut r);
    let opened = r.log.iter().find(|l| l.contains("ligne 10 : quand") && l.ends_with(" fois")).unwrap_or_else(|| panic!("{}", r.log.join("\n")));
    let n: usize = opened[opened.find("— ").unwrap() + "— ".len()..opened.len() - " fois".len()].parse().unwrap();
    let c = r.columns.iter().position(|c| c.starts_with("p cuve")).unwrap();
    let first = r.log.iter().find(|l| l.contains("ligne 10 : condition vraie")).map(|l| log_time(l)).unwrap_or(f64::INFINITY);
    let pmax = r.rows.iter().map(|row| row[c]).fold(f64::MIN, f64::max);
    let pmin = r.rows.iter().filter(|row| row[0] > first).map(|row| row[c]).fold(f64::MAX, f64::min);
    eprintln!("soupape ({}) : {n} ouvertures, la première à {first:.4} s ; p entre {pmin:.0} et {pmax:.0} Pa", if gpu { "GPU" } else { "CPU" });
    (n, pmax, pmin)
}

#[test]
fn when_rules_make_a_safety_valve_that_holds_the_pressure_of_a_pumped_vessel() {
    // sans soupape la pression monterait à ≈ 116 kPa en 0.3 s ; avec, elle reste dans la fourchette, la soupape s'ouvrant et se
    // refermant plusieurs fois
    let (n, pmax, pmin) = safety_valve_run(false);
    assert!(n >= 5, "la soupape ne s'est ouverte que {n} fois");
    assert!(pmax < 104.5e3 && pmin > 101.5e3, "pression entre {pmin} et {pmax} Pa");
    // le GPU suit les mêmes règles (relevées après chaque série de pas, pas à pas près du seuil et après chaque action)
    let probe = build_scenario(MpScenario::DamBreak, 40, 30, 0.01, 9.81);
    if super::mp_gpu_tests::gpu_or_skip(&probe).is_none() {
        return;
    }
    let (ng, pmax_g, pmin_g) = safety_valve_run(true);
    assert!(ng + 1 >= n && ng <= n + 1, "ouvertures : CPU {n}, GPU {ng}");
    assert!(pmax_g < 104.5e3 && pmin_g > 101.5e3, "GPU : pression entre {pmin_g} et {pmax_g} Pa");
}

/// déroule un protocole jusqu'au bout, ou jusqu'à son échec (sans paniquer) : le message d'échec
fn run_until_failure(r: &mut Runner) -> Option<String> {
    loop {
        match r.advance(Duration::from_secs(3600)).clone() {
            RunState::Running => {}
            RunState::Paused(_) => r.resume(),
            RunState::Finished => return None,
            RunState::Failed(e) => return Some(e),
        }
    }
}

#[test]
fn a_while_loop_repeats_its_body_and_wait_waits_for_a_time_or_a_condition() {
    // disque lâché à 25 cm : « tant que y > 10 cm » attend 20 ms par tour — y(0.16 s) = 12.4 cm, y(0.18 s) = 9.1 cm : 9 tours,
    // sortie à 0.18 s pile ; puis « attendre » une condition (y < 5 cm à t = √(0.4 m / g) ≈ 0.2019 s), un instant, une durée
    let text = "départ scénario \"cuve vide\" grille 30 x 30 maille 1 cm
corps disque (0.15, 0.25) rayon 1 cm \"acier\" libre
mesurer toutes les 0.1 s : temps comme \"horloge\", corps 1 y
tant que corps 1 y > 10 cm
    attendre 20 ms
    marque \"tour\"
fin
marque \"sorti\"
attendre que corps 1 y < 5 cm
marque \"bas\"
attendre jusqu'à 0.3 s
attendre 10 ms
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let marks = |r: &Runner, what: &str| -> Vec<f64> { r.log.iter().filter(|l| l.contains(&format!("repère « {what} »"))).map(|l| log_time(l)).collect() };
    let (tours, sorti, bas) = (marks(&r, "tour"), marks(&r, "sorti"), marks(&r, "bas"));
    eprintln!("tant que : tours à {tours:?}, sortie à {sorti:?}, « bas » à {bas:?}");
    // (trois tours notés, puis le corps se tait au journal, comme une répétition ; le compte des tours est à la sortie)
    assert!(tours.len() == 3 && tours.iter().enumerate().all(|(k, &t)| (t - 0.02 * (k + 1) as f64).abs() < 1e-9), "{tours:?}\n{}", r.log.join("\n"));
    assert!(r.log.iter().any(|l| l.contains("ligne 4 : tours suivants non notés au journal")), "{}", r.log.join("\n"));
    assert!(sorti.len() == 1 && (sorti[0] - 0.18).abs() < 1e-9, "{sorti:?}");
    let expect = (0.4 / 9.81f64).sqrt();
    assert!(bas.len() == 1 && bas[0] >= expect - 2e-4 && bas[0] < expect + 5e-3, "{bas:?} pour {expect}");
    assert!((r.sim.time - 0.31).abs() < 1e-9, "fin à {}", r.sim.time);
    assert!(r.log.iter().any(|l| l.contains("ligne 4 : tant que corps 1 y > 0.1 m") && l.contains("fini après 9 tours")), "{}", r.log.join("\n"));
    // le relevé « temps » redonne l'instant du relevé
    let c = r.columns.iter().position(|c| c == "horloge (s)").unwrap();
    assert!(r.rows.len() >= 3 && r.rows.iter().all(|row| row[c] == row[0]), "{:?}", r.rows);

    // boucles imbriquées, « au plus » ; une règle écrite dans une boucle n'est posée qu'une fois
    let text = "départ scénario \"cuve vide\" grille 20 x 20 maille 1 cm
tant que temps < 0.1 s
    quand temps > 0.02 s : marque \"règle\"
    tant que temps < 0.05 s
        attendre 10 ms
    fin
    attendre 20 ms
fin
tant que temps > 0 au plus 50 ms
    attendre 20 ms
fin tant que
";
    // fin prévue (barre de progression) : corps d'une boucle sans borne compté une fois (10 + 20 ms), boucle bornée pour sa durée
    // permise (50 ms)
    assert!((proto(text).planned_end(0.0) - 0.08).abs() < 1e-12, "{}", proto(text).planned_end(0.0));
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let log = r.log.join("\n");
    let count = |pat: &[&str]| r.log.iter().filter(|l| pat.iter().all(|p| l.contains(p))).count();
    assert!((r.sim.time - 0.17).abs() < 1e-9, "fin à {}\n{log}", r.sim.time);
    assert_eq!(count(&["ligne 2 : tant que temps < 0.1 s", "fini après 3 tours"]), 1, "{log}");
    assert_eq!(count(&["ligne 4 : tant que temps < 0.05 s", "fini après 5 tours"]), 1, "{log}");
    assert_eq!(count(&["ligne 4 : tant que temps < 0.05 s", "aucun tour"]), 2, "{log}");
    assert_eq!(count(&["ligne 9 : tant que temps > 0 s", "fini après 3 tours", "au bout des 0.05 s permises"]), 1, "{log}");
    assert_eq!(count(&["ligne 3 : quand temps > 0.02 s"]), 2, "règle posée une fois (plus son bilan) :\n{log}");
    assert_eq!(marks(&r, "règle").len(), 1, "{log}");

    // lecture : erreurs
    for (bad, line, what) in [
        ("tant que temps < 1 s\nmarque \"x\"\nfin", 2, "faire avancer le temps"),
        ("fin", 2, "sans bloc ouvert"),
        ("tant que temps < 1 s\nattendre 1 ms", 2, "sans son « fin »"),
        ("tant temps < 1 s\nattendre 1 ms\nfin", 2, "il faut « tant que"),
        ("toutes les 1 s : tant que temps < 1 s", 2, "une seule action"),
        ("quand temps > 1 s : attendre 1 ms", 2, "une seule action"),
        ("attendre", 2, "mesure"),
        ("attendre que temps < 1 s au plus 0 s", 2, "positive"),
    ] {
        let e = parse(&format!("départ scénario \"cuve vide\"\n{bad}"), None).unwrap_err();
        assert!(e.len() == 1 && e[0].line == line && e[0].msg.contains(what), "{bad} : {e:?}");
    }
    // une boucle dont les attentes sont déjà atteintes arrête l'expérience au lieu de tourner sans fin
    let p = proto("départ scénario \"cuve vide\" grille 10 x 10 maille 1 cm\ntant que temps < 1 s\n    attendre jusqu'à 0.02 s\nfin\n");
    let mut r = Runner::new(p, Path::new("."), None, Some(false)).unwrap();
    let e = run_until_failure(&mut r).expect("la boucle aurait dû arrêter l'expérience");
    assert!(e.contains("sans que le temps avance") && (r.sim.time - 0.02).abs() < 1e-9, "{e}");
    // un geste de la fenêtre s'inscrit avant la première ligne qui fait avancer le temps : simuler, attendre ou tant que
    for first in ["tant que temps < 1 s\n    attendre 0.1 s\nfin", "attendre 0.1 s", "simuler 0.1 s"] {
        let (t, n) = insert_initial_line(&format!("départ scénario \"cuve vide\"\nremplir partout avec \"air\"\n{first}\n"), "solide rect (0, 0) (0.1, 0.1) \"acier\"");
        assert!(n == 3 && t.lines().nth(2) == Some("solide rect (0, 0) (0.1, 0.1) \"acier\""), "{t}");
    }
}

#[test]
fn if_else_and_repeat_blocks_choose_and_count_their_steps() {
    // « répéter 4 fois » : à 10, 20, 30 et 40 ms, « si temps < 15 ms » (a), « sinon si temps < 35 ms » (b), « sinon » (c) ; un « si »
    // faux sans « sinon » saute son bloc ; blocs imbriqués
    let text = "départ scénario \"cuve vide\" grille 10 x 10 maille 1 cm
répéter 4 fois
    attendre 10 ms
    si temps < 15 ms
        marque \"a\"
    sinon si temps < 35 ms
        marque \"b\"
    sinon
        marque \"c\"
    fin si
    si temps > 1 s
        marque \"jamais\"
    fin
fin répéter
marque \"après\"
";
    // fin prévue : 4 tours de 10 ms
    assert!((proto(text).planned_end(0.0) - 0.04).abs() < 1e-12, "{}", proto(text).planned_end(0.0));
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let marks: Vec<(String, f64)> = r
        .log
        .iter()
        .filter_map(|l| l.find("repère « ").map(|i| (l[i + "repère « ".len()..l.rfind(" »").unwrap()].to_string(), log_time(l))))
        .collect();
    eprintln!("si / sinon : {marks:?}");
    let names: Vec<&str> = marks.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["a", "b", "b", "après"], "{}", r.log.join("\n"));
    for ((_, t), want) in marks.iter().zip([0.01, 0.02, 0.03, 0.04]) {
        assert!((t - want).abs() < 1e-9, "{marks:?}");
    }
    let log = r.log.join("\n");
    // (le quatrième tour se tait au journal : « c » n'est pas noté, mais il a été fait — seul le compte des tours le dit)
    assert!(log.contains("ligne 2 : tours suivants non notés") && log.contains("ligne 2 : répéter 4 fois — fini après 4 tours"), "{log}");
    assert!(log.contains("ligne 4 : si temps < 0.015 s (0.01 s) — vrai") && log.contains("ligne 6 : sinon si temps < 0.035 s (0.02 s) — vrai"), "{log}");
    assert!((r.sim.time - 0.04).abs() < 1e-9);
    // lecture : erreurs
    for (bad, line, what) in [
        ("sinon", 2, "hors d'un « si »"),
        ("si temps < 1 s\nattendre 1 ms\nsinon\nattendre 1 ms\nsinon si temps < 2 s\nfin", 6, "dernière branche"),
        ("répéter 0 fois\nattendre 1 ms\nfin", 2, "entier positif"),
        ("répéter 2\nattendre 1 ms\nfin", 2, "répéter <n> fois"),
        ("si temps < 1 s\nattendre 1 ms", 2, "« si » sans son « fin »"),
        ("répéter 2 fois\nattendre 1 ms", 2, "« répéter » sans son « fin »"),
        ("quand temps > 1 s\nmarque \"x\"", 2, "« quand » sans son « fin »"),
        ("fin", 2, "sans bloc ouvert"),
    ] {
        let e = parse(&format!("départ scénario \"cuve vide\"\n{bad}"), None).unwrap_err();
        assert!(e.len() == 1 && e[0].line == line && e[0].msg.contains(what), "{bad} : {e:?}");
    }
}

#[test]
fn a_when_block_runs_in_parallel_each_time_and_skips_while_still_running() {
    // eau versée puis retirée toutes les 20 ms (trois fois) ; deux règles en bloc sur la masse d'eau : une suite courte (15 ms)
    // reprend à chaque versement ; une longue (25 ms) tourne encore au deuxième : sautée, puis relancée au troisième, que la fin du
    // protocole interrompt. Les attentes des suites tombent à l'heure pile, en parallèle du protocole
    let text = "départ scénario \"cuve vide\" grille 10 x 10 maille 1 cm
pas max 1 ms
quand masse \"eau\" > 0.2
    marque \"court\"
    attendre 15 ms
    marque \"court fini\"
fin quand
quand masse \"eau\" > 0.2
    marque \"long\"
    attendre 25 ms
    marque \"long fini\"
fin
répéter 3 fois
    remplir rect (0, 0) (0.02, 0.02) avec \"eau\"
    attendre 10 ms
    remplir rect (0, 0) (0.02, 0.02) avec \"air\"
    attendre 10 ms
fin
";
    // les conditions initiales sautent le corps des blocs : seul « pas max » (sans ce saut, la marque du premier bloc en serait)
    let p = proto(text);
    assert_eq!(p.initial_actions().0.len(), 1);
    assert!((p.planned_end(0.0) - 0.06).abs() < 1e-12, "{}", p.planned_end(0.0));
    let mut r = Runner::new(p, Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let log = r.log.join("\n");
    let marks = |what: &str| -> Vec<f64> { r.log.iter().filter(|l| l.contains(&format!("repère « {what} »"))).map(|l| log_time(l)).collect() };
    eprintln!("quand en bloc : court {:?} / {:?}, long {:?} / {:?}", marks("court"), marks("court fini"), marks("long"), marks("long fini"));
    let near = |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-9);
    assert!(near(&marks("court"), &[0.001, 0.021, 0.041]) && near(&marks("court fini"), &[0.016, 0.036, 0.056]), "{log}");
    assert!(near(&marks("long"), &[0.001, 0.041]) && near(&marks("long fini"), &[0.026]), "{log}");
    assert!(log.contains("ligne 3 : quand masse eau partout > 0.2 kg/m — 3 fois"), "{log}");
    assert!(log.contains("ligne 8 : quand masse eau partout > 0.2 kg/m — 2 fois, 1 fois sautée"), "{log}");
    assert!(log.contains("ligne 8 : suite de la règle « quand » arrêtée par la fin du protocole (à la ligne 11)"), "{log}");
    assert!((r.sim.time - 0.06).abs() < 1e-9, "fin à {}", r.sim.time);
    // un bloc dont la condition est vraie dès sa ligne démarre tout de suite ; ses lignes ne sont pas des conditions initiales
    let text = "départ scénario \"cuve vide\" grille 10 x 10 maille 1 cm
quand temps >= 0 s
    remplir partout avec \"eau\"
fin
remplir rect (0, 0) (0.02, 0.02) avec \"eau\"
simuler 1 ms
";
    let (s, _, _) = initial_state(&proto(text), Path::new(".")).unwrap();
    let eau = s.reg.phases.iter().position(|p| p.name == "eau").unwrap();
    let cells = s.mass[eau].iter().filter(|&&m| m > 0.0).count();
    assert_eq!(cells, 4, "conditions initiales : seul le remplissage hors du bloc");
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    assert!(r.sim.mass[eau].iter().all(|&m| m > 0.0), "le bloc a rempli tout le domaine au départ");
}

#[test]
fn conditions_take_parentheses_and_variables_count_store_and_compare() {
    use super::mp_experiment::Logic;
    let marks = |r: &Runner| -> Vec<(String, f64)> {
        r.log.iter().filter_map(|l| l.find("repère « ").map(|i| (l[i + "repère « ".len()..l.rfind(" »").unwrap()].to_string(), log_time(l)))).collect()
    };
    // parenthèses : (A et B) ou C, relevé à 20, 30 et 50 ms
    let text = "départ scénario \"cuve vide\" grille 10 x 10 maille 1 cm
attendre 20 ms
si (temps < 0.025 s et temps > 0.015 s) ou temps > 0.045 s
    marque \"a\"
fin
attendre 10 ms
si (temps < 0.025 s et temps > 0.015 s) ou temps > 0.045 s
    marque \"b\"
fin
attendre 20 ms
si (temps < 0.025 s et temps > 0.015 s) ou temps > 0.045 s
    marque \"c\"
fin
";
    let p = proto(text);
    assert!(
        matches!(&p.steps[1].0, Step::If { logic: Logic::Any(v), .. } if v.len() == 2 && v[0] == Logic::All(vec![Logic::Leaf(0), Logic::Leaf(1)]) && v[1] == Logic::Leaf(2)),
        "{:?}",
        p.steps[1].0
    );
    let mut r = Runner::new(p, Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let m = marks(&r);
    assert!(m.len() == 2 && m[0].0 == "a" && (m[0].1 - 0.02).abs() < 1e-9 && m[1].0 == "c" && (m[1].1 - 0.05).abs() < 1e-9, "{m:?}");
    assert!(r.log.iter().any(|l| l.contains("si (temps < 0.025 s et temps > 0.015 s) ou temps > 0.045 s")), "{}", r.log.join("\n"));

    // variables : un compteur qu'une règle incrémente, un instant relevé repris dans des seuils calculés, une colonne de mesure, des
    // repères qui montrent leurs valeurs
    let text = "départ scénario \"cuve vide\" grille 10 x 10 maille 1 cm
pas max 1 ms
soit n = 0
soit t0 = temps
soit fin_attente = \"t0 + 0.02\"
mesurer toutes les 10 ms : n, temps
quand temps > \"fin_attente\" : soit n = \"n + 1\"
répéter 3 fois
    attendre 10 ms
fin
si n >= 1 et n < 2
    marque \"n vaut {n}\"
fin
soit seuil = 104 kPa
soit a = 30 °
attendre que temps > \"t0 + 0.05\"
marque \"fin : n = {n}, seuil = {seuil}, a = {a}\"
";
    let p = proto(text);
    assert_eq!(p.vars, ["n", "t0", "fin_attente", "seuil", "a"]);
    let mut r = Runner::new(p, Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let log = r.log.join("\n");
    let m = marks(&r);
    eprintln!("variables : {m:?}");
    assert!(m.len() == 2 && m[0].0 == "n vaut 1" && (m[0].1 - 0.03).abs() < 1e-9, "{m:?}\n{log}");
    assert_eq!(m[1].0, "fin : n = 1, seuil = 104000, a = 30", "{log}");
    // (premier pas où temps > 0.05 s : celui de 50 ms, à l'arrondi des sommes de pas près)
    assert!(m[1].1 >= 0.05 - 1e-9 && m[1].1 < 0.0515, "{m:?}");
    assert!(log.contains("ligne 7 : soit n = 1") && log.contains("ligne 7 : quand temps > « fin_attente » (0.02 s) — 1 fois"), "{log}");
    // colonne de la variable : 0, puis 1 dès que la règle a joué (juste après 20 ms)
    let c = r.columns.iter().position(|c| c == "n").unwrap_or_else(|| panic!("{:?}", r.columns));
    let at = |t: f64| r.rows.iter().find(|row| (row[0] - t).abs() < 1e-9).map(|row| row[c]);
    assert!(at(0.01) == Some(0.0) && at(0.02) == Some(0.0) && at(0.03) == Some(1.0) && at(0.05) == Some(1.0), "{:?}", r.rows);

    // lecture : erreurs
    for (bad, what) in [
        ("soit t = 3", "mot du protocole"),
        ("soit n 3", "soit n = <valeur>"),
        ("soit n = \"m + 1\"", "formule « m + 1 »"),
        ("soit n = stats", "pas une valeur"),
        ("marque \"{x}\"", "« x » inconnu"),
        ("si n > 0\nattendre 1 ms\nfin", "inconnue"),
    ] {
        let e = parse(&format!("départ scénario \"cuve vide\"\n{bad}"), None).unwrap_err();
        assert!(e[0].line == 2 && e[0].msg.contains(what), "{bad} : {e:?}");
    }
}

#[test]
fn computed_values_in_braces_are_read_when_the_action_is_done() {
    // « répéter {2 + 1} fois » : au tour k, gravité (0, −2k) et attente de k ms — à la fin, (0, −6) au bout de 6 ms
    let text = "départ scénario \"cuve vide\" grille 10 x 10 maille 1 cm
soit k = 0
répéter {2 + 1} fois
    soit k = {k + 1}
    gravité (0, {-2*k})
    attendre {k} ms
fin
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let log = r.log.join("\n");
    assert!((r.sim.time - 0.006).abs() < 1e-9 && r.sim.gravity == [0.0, -6.0], "t = {}, g = {:?}\n{log}", r.sim.time, r.sim.gravity);
    assert!(log.contains("ligne 3 : répéter 3 fois — fini après 3 tours") && log.contains("ligne 5 : gravité"), "{log}");
    // dans une règle, les valeurs sont celles de l'instant où elle joue (vent = 5 posé après elle)
    let text = "départ scénario \"cuve vide\" grille 10 x 10 maille 1 cm
pas max 1 ms
soit vent = 1
quand temps > 0.0025 s : gravité ({vent}, 0)
soit vent = 5
attendre 5 ms
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    assert_eq!(r.sim.gravity, [5.0, 0.0], "{}", r.log.join("\n"));
    // dans une répétition : relue à chaque fois (t en ms), seuil et nombre de tours calculés
    let text = "départ scénario \"cuve vide\" grille 10 x 10 maille 1 cm
toutes les 1 ms : gravité ({1000*t}, 0)
attendre que temps > {0.0025}
répéter {0} fois
    attendre 1 ms
fin
attendre jusqu'à 3.5 ms
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let log = r.log.join("\n");
    // (fois à 0, 1, 2 et 3 ms : la dernière donne 3)
    assert!((r.sim.gravity[0] - 3.0).abs() < 1e-9 && log.contains("ligne 4 : répéter 0 fois — aucun tour"), "{:?}\n{log}", r.sim.gravity);
    // lecture : erreurs
    for (bad, what) in [
        ("toutes les {1} s : marque \"x\"", "ne va pas ici"),
        ("gravité (0, {m})", "formule « m »"),
        ("gravité (0, {-9.81)", "accolade non refermée"),
        ("chauffer {1}", "zone"),
        ("simuler jusqu'à {2} s", "ne va pas ici"),
    ] {
        let e = parse(&format!("départ scénario \"cuve vide\"\n{bad}"), None).unwrap_err();
        assert!(e[0].line == 2 && e[0].msg.contains(what), "{bad} : {e:?}");
    }
    // une valeur qui n'est pas un nombre arrête l'expérience
    let p = proto("départ scénario \"cuve vide\" grille 10 x 10 maille 1 cm\nsoit z = 0\ngravité (0, {1/z})\nattendre 1 ms\n");
    let mut r = Runner::new(p, Path::new("."), None, Some(false)).unwrap();
    let e = run_until_failure(&mut r).expect("la valeur infinie aurait dû arrêter l'expérience");
    assert!(e.contains("« 1/z »") && e.contains("il faut un nombre"), "{e}");
}

/// énergie cinétique (J/m) des pièces du vilebrequin k et de son volant
fn crank_energy(s: &MultiphaseSim, k: usize) -> f64 {
    let ck = &s.mechanisms[k];
    let mut e = 0.5 * ck.inertia * ck.omega * ck.omega;
    for i in ck.bodies() {
        let b = &s.bodies[i];
        let rho = b.density(s.reg.solids[b.material].rho);
        e += 0.5 * rho * b.shape.area() * (b.vel[0].powi(2) + b.vel[1].powi(2)) + 0.5 * rho * b.shape.polar_moment() * b.omega.powi(2);
    }
    e
}

fn column(r: &Runner, name: &str) -> usize {
    r.columns.iter().position(|c| c == name).unwrap_or_else(|| panic!("colonne « {name} » absente : {:?}", r.columns))
}

#[test]
fn a_driven_crank_moves_its_rod_and_piston_along_the_slider_crank_law() {
    // vilebrequin mené à 300 tr/min (1800 °/s) : l'axe du piston à s(θ) = r cos θ + √(l² − r² sin² θ) au-dessus de l'axe du
    // vilebrequin, le centre du piston une demi-hauteur plus haut ; à 0.1 s, point mort bas (θ = 180°)
    let text = "départ scénario \"cuve vide\" grille 30 x 40 maille 1 cm
vilebrequin (0.15, 0.08) rayon 2 cm bielle 6 cm \"acier\" rotation 300 tr/min
mesurer toutes les 10 ms : vilebrequin 1 angle, vilebrequin 1 tours, corps 3 y comme \"piston\"
simuler 0.1 s
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let (rr, l, h) = (0.02, 0.06, 0.02);
    let s = |th: f64| rr * th.cos() + (l * l - (rr * th.sin()).powi(2)).sqrt();
    let (ca, ct, cp) = (column(&r, "vilebrequin 1 angle (°)"), column(&r, "vilebrequin 1 tours (tr)"), column(&r, "piston (m)"));
    for row in &r.rows {
        let th = 1800f64.to_radians() * row[0];
        assert!((row[cp] - (0.08 + s(th) + h / 2.0)).abs() < 1e-9, "t = {} : piston à {} pour {}", row[0], row[cp], 0.08 + s(th) + h / 2.0);
        assert!((row[ca] - th.to_degrees().rem_euclid(360.0)).abs() < 1e-6, "{row:?}");
    }
    let last = r.rows.last().unwrap();
    assert!((last[0] - 0.1).abs() < 1e-9 && (last[ct] - 0.5).abs() < 1e-9 && (last[cp] - 0.13).abs() < 1e-9, "{last:?}");
    // la bielle relie l'axe de manivelle à l'axe du piston ; les trois pièces sont menées
    let ck = &r.sim.mechanisms[0];
    let (a, b) = ck.crank.as_ref().unwrap().pins(ck.theta);
    assert!(((b[0] - a[0]).hypot(b[1] - a[1]) - l).abs() < 1e-12);
    assert!(r.sim.bodies.len() == 3 && r.sim.bodies.iter().all(|b| b.motion == super::mp_bodies::Motion::Driven));
    // lecture : erreurs
    for (bad, what) in [
        ("vilebrequin (0.1, 0.1) rayon 2 cm bielle 2 cm", "plus longue"),
        ("vilebrequin (0.1, 0.1) rayon 2 cm", "bielle"),
        ("vilebrequin (0.1, 0.1) rayon 2 cm bielle 6 cm inertie 0.1", "libre"),
        ("vilebrequin (0.1, 0.1) rayon 2 cm bielle 6 cm libre couple \"-0.1*vitesse\"", "couple"),
        ("vilebrequin (0.1, 0.1) rayon 2 cm bielle 6 cm volant", "option"),
    ] {
        let e = parse(&format!("départ scénario \"cuve vide\"\n{bad}"), None).unwrap_err();
        assert!(e[0].line == 2 && e[0].msg.contains(what), "{bad} : {e:?}");
    }
    let p = proto("départ scénario \"cuve vide\" grille 30 x 30 maille 1 cm\nvilebrequin (0.15, 0.1) rayon 2 cm bielle 6 cm axe 45 cylindre\nsimuler 1 ms\n");
    let e = initial_state(&p, Path::new(".")).err().unwrap();
    assert!(e.contains("0, 90, 180 ou 270"), "{e}");
}

#[test]
fn a_free_crank_keeps_its_kinetic_energy_and_its_speed_follows_its_inertia() {
    // vilebrequin libre lancé à 300 tr/min, sans pesanteur ni cylindre : ½ M(θ) ω² se conserve (l'air ne freine presque pas) ;
    // la vitesse varie au cours du tour, M(θ) avec elle (plus vite aux points morts, où le piston est arrêté)
    let text = "départ scénario \"cuve vide\" grille 30 x 40 maille 1 cm
gravité (0, 0)
vilebrequin (0.15, 0.08) rayon 2 cm bielle 6 cm \"acier\" libre rotation 300 tr/min inertie 0.002
mesurer toutes les 2 ms : vilebrequin 1 rotation, vilebrequin 1 angle
simuler 0.2 s
";
    let p = proto(text);
    let (s0, _, _) = initial_state(&p, Path::new(".")).unwrap();
    let e0 = crank_energy(&s0, 0);
    let mut r = Runner::new(p, Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let e1 = crank_energy(&r.sim, 0);
    let c = column(&r, "vilebrequin 1 rotation (°/s)");
    let (wmin, wmax) = r.rows.iter().map(|row| row[c]).fold((f64::MAX, f64::MIN), |(a, b), w| (a.min(w), b.max(w)));
    eprintln!("vilebrequin libre : énergie {e0:.5} → {e1:.5} J/m, rotation entre {wmin:.0} et {wmax:.0} °/s, {:.3} tour", r.sim.mechanisms[0].theta / std::f64::consts::TAU);
    assert!((e1 / e0 - 1.0).abs() < 1e-2, "énergie {e0} → {e1}");
    assert!(wmax / wmin > 1.1 && r.sim.mechanisms[0].theta > 1.5 * std::f64::consts::PI, "rotation {wmin} … {wmax}");
}

#[test]
fn a_piston_compresses_the_gas_of_its_cylinder_without_leaking() {
    // du point mort bas au point mort haut à 600 tr/min (0.05 s), le volume de la chambre est divisé par ε = (c + 2r)/c = 5 : sans
    // fuite autour du piston, la masse d'air reste, et p monte vers ε^γ ≈ 9.5 fois (adiabatique ; un peu moins, la chaleur passant
    // dans les parois d'acier)
    let text = "départ scénario \"cuve vide\" grille 30 x 40 maille 5 mm
vilebrequin (0.075, 0.05) rayon 2 cm bielle 6 cm \"acier\" alésage 4 cm piston 1 cm cylindre chambre 1 cm angle 180 rotation 600 tr/min
mesurer toutes les 2 ms : p en (0.075, 0.145) comme \"chambre\", masse \"air\" dans rect (0.055, 0.1) (0.095, 0.15) comme \"air haut\", masse \"air\" dans rect (0.055, 0.14) (0.095, 0.15) comme \"air PMH\"
simuler 0.05 s
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let (cp, cm, ct) = (column(&r, "chambre (Pa)"), column(&r, "air haut (kg/m)"), column(&r, "air PMH (kg/m)"));
    let (first, last) = (&r.rows[0], r.rows.last().unwrap());
    let ratio = last[cp] / first[cp];
    let lost = 1.0 - last[ct] / first[cm];
    let t_gas = r.sim.temp[r.sim.idx(15, 28)];
    eprintln!("compression : p {:.0} → {:.0} Pa (× {ratio:.2} ; adiabatique × 9.52), air {:.3e} → {:.3e} kg/m ({:.2} % perdu), T = {t_gas:.0} K", first[cp], last[cp], first[cm], last[ct], 100.0 * lost);
    assert!(ratio > 7.5 && ratio < 9.7, "rapport de pression {ratio}");
    assert!(lost.abs() < 1e-2, "fuite : {:.2} % de l'air", 100.0 * lost);
}

#[test]
fn compressed_air_drives_a_free_crank_and_its_work_becomes_kinetic_energy() {
    // moteur à air comprimé : vilebrequin libre à l'arrêt 20° après le point mort haut ; un compresseur dans la culasse pousse l'air
    // du dehors dans la chambre, la pression monte et pousse le piston, le vilebrequin accélère. L'énergie cinétique gagnée vaut le
    // travail de la force du fluide sur le piston ∫ F dy, et celui de la pression de la chambre ∫ (p − p_atm) A |dy| (relevée en un
    // point)
    let text = "départ scénario \"cuve vide\" grille 30 x 40 maille 5 mm
gravité (0, 0)
pas max 0.2 ms
vilebrequin (0.075, 0.05) rayon 2 cm bielle 6 cm \"acier\" alésage 4 cm piston 1 cm cylindre chambre 1 cm angle 20 libre inertie 0.002
effacer rect (0.07, 0.15) (0.08, 0.155)
pompe rect (0.07, 0.15) (0.08, 0.155) (0, -4) m/s
mesurer toutes les 0.2 ms : p en (0.075, 0.145) comme \"chambre\", corps 3 y comme \"piston\", corps 3 fy comme \"force\", vilebrequin 1 angle
simuler 15 ms
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let (cp, cy, cf, ca) = (column(&r, "chambre (Pa)"), column(&r, "piston (m)"), column(&r, "force (N/m)"), column(&r, "vilebrequin 1 angle (°)"));
    let (mut wf, mut wp) = (0.0, 0.0);
    // (pas de force au premier relevé : aucune projection encore)
    for w in r.rows.windows(2).filter(|w| w[0][cf].is_finite()) {
        let dy = w[1][cy] - w[0][cy];
        wf += 0.5 * (w[0][cf] + w[1][cf]) * dy;
        wp += 0.5 * (w[0][cp] + w[1][cp] - 2.0 * 101325.0) * 0.04 * (-dy);
    }
    let ke = crank_energy(&r.sim, 0);
    let last = r.rows.last().unwrap();
    eprintln!("moteur : angle 20 → {:.1}°, énergie cinétique {ke:.3} J/m ; travail de la force {wf:.3}, de la pression {wp:.3} J/m", last[ca]);
    assert!(last[ca] > 40.0 && ke > 0.1, "le vilebrequin n'a pas tourné : {last:?}");
    assert!((wf / ke - 1.0).abs() < 0.03, "travail de la force {wf} pour {ke}");
    assert!((wp / ke - 1.0).abs() < 0.1, "travail de la pression {wp} pour {ke}");
}

#[test]
fn a_rejected_step_gives_back_the_forces_on_the_crank() {
    // pas refusé (ici : toute vitesse dépasse la limite) : l'état du début du pas revient en entier, forces du fluide sur les pièces
    // comprises — un mécanisme libre avance avec elles au pas suivant. Un pas refait à dt/4 gardait celles, NaN, du pas raté : le
    // vilebrequin du moteur 4 temps passait en NaN à 2.41 s, le fluide continuait sans lui (mesures vides). Et un mécanisme en NaN
    // n'est plus un état sain
    let text = "départ scénario \"cuve vide\" grille 30 x 40 maille 5 mm
vilebrequin (0.075, 0.05) rayon 2 cm bielle 6 cm \"acier\" alésage 4 cm piston 1 cm cylindre chambre 1 cm angle 90 libre rotation 600 tr/min inertie 0.5
simuler 1 ms
";
    let (mut s, _, _) = initial_state(&proto(text), Path::new(".")).unwrap();
    for _ in 0..3 {
        s.step();
    }
    assert!(!s.diverged && s.body_force.iter().flatten().any(|&f| f != 0.0));
    let (f0, th0) = (s.body_force.clone(), s.mechanisms[0].theta);
    let limit = s.speed_limit;
    s.speed_limit = 0.0;
    s.step();
    assert!(s.diverged);
    assert_eq!(s.body_force, f0);
    assert_eq!(s.mechanisms[0].theta, th0);
    s.speed_limit = limit;
    assert!(s.state_is_sane());
    s.mechanisms[0].omega = f64::NAN;
    assert!(!s.state_is_sane());
}

#[test]
fn a_refused_step_leaves_the_state_exactly_as_it_was() {
    // pas refusé à chacun de ses essais (dt, puis dt/4 … dt/1024 ; ici toute vitesse dépasse une limite négative) : l'état revient au
    // bit près, champs non sérialisés compris (forces sur les corps, ressorts des contacts, chaleur du frottement des grains, débits
    // suivis). Un champ oublié laisse au pas refait une trace du pas raté : le vilebrequin du moteur 4 temps passait en NaN avec les
    // forces NaN du pas raté. Tous les scénarios, et des scènes avec corps libres en contact, corps chaud, mécanisme dans une flamme
    let with_bodies = [
        "départ scénario \"cuve vide\" grille 40 x 30 maille 5 mm
remplir rect (0, 0) (0.2, 0.08) avec \"eau\" à 20 °C
corps rect (0.06, 0.0015) (0.14, 0.0215) \"acier\" à 80 °C libre
corps rect (0.085, 0.03) (0.115, 0.05) \"acier\" libre
corps disque (0.03, 0.11) rayon 1 cm \"acier\" libre groupe 2 vitesse (0.3, 0)
",
        "départ scénario \"Explosion confinée (hydrogène–air)\" grille 30 x 40 maille 5 mm
remplir partout avec \"air sec (O2 + N2)\" à 20 °C
vilebrequin (0.075, 0.05) rayon 2 cm bielle 6 cm \"acier\" alésage 4 cm piston 1 cm cylindre chambre 1 cm angle 340 libre rotation 600 tr/min inertie 0.5
remplir rect (0.055, 0.1) (0.095, 0.15) avec \"hydrogène–air stœchiométrique\" à 20 °C
allumer disque (0.075, 0.145) rayon 4 mm
",
    ];
    let mut scenes: Vec<(String, MultiphaseSim)> =
        MpScenario::ALL.iter().map(|&sc| (sc.name().to_string(), build_scenario(sc, 80, 60, 0.02, 9.81))).collect();
    for (k, text) in with_bodies.iter().enumerate() {
        scenes.push((format!("scène à corps {k}"), initial_state(&proto(&format!("{text}simuler 1 ms\n")), Path::new(".")).unwrap().0));
    }
    let hidden = |s: &MultiphaseSim| {
        format!(
            "{:?}",
            (&s.body_force, &s.body_force_visc, &s.body_contact, &s.body_applied, &s.contact_springs, s.friction_heat.to_bits(), &s.flux_acc)
        )
    };
    let mut gaps = vec![];
    for (name, mut s) in scenes {
        for _ in 0..4 {
            s.step();
        }
        assert!(!s.diverged, "{name} : divergé avant l'essai");
        let (v0, h0, r0, limit) = (serde_json::to_value(&s).unwrap(), hidden(&s), s.rollbacks, s.speed_limit);
        s.speed_limit = -1.0;
        s.step();
        assert!(s.diverged, "{name} : pas accepté");
        (s.diverged, s.rollbacks, s.speed_limit) = (false, r0, limit);
        let v1 = serde_json::to_value(&s).unwrap();
        let mut diff: Vec<String> =
            v0.as_object().unwrap().iter().filter(|(k, x)| v1.get(k.as_str()) != Some(*x)).map(|(k, _)| k.clone()).collect();
        if hidden(&s) != h0 {
            diff.push("forces des corps, contacts, frottement des grains ou débits suivis".into());
        }
        if !diff.is_empty() {
            gaps.push(format!("{name} : {}", diff.join(", ")));
        }
    }
    assert!(gaps.is_empty(), "champs que le retour en arrière ne rend pas :\n{}", gaps.join("\n"));
}

#[test]
fn filling_a_cell_under_a_body_leaves_the_body_its_place() {
    // disque fixe posé, puis « remplir partout avec eau » : chaque maille reçoit le fluide de la place que le corps lui laisse
    // (Σ m/ρ = 1 − α_corps) ; avant, une maille à demi couverte était remplie en entier (pic de pression au pas suivant)
    let text = "départ scénario \"cuve vide\" grille 20 x 20 maille 1 cm
corps disque (0.1, 0.1) rayon 3 cm \"acier\"
remplir partout avec \"eau\" à 20 °C
simuler 1 ms
";
    let (s, _, _) = initial_state(&proto(text), Path::new(".")).unwrap();
    let mut worst = 0.0f64;
    let mut partial = 0;
    for c in 0..s.nx * s.ny {
        let a = s.body_frac[c];
        if a > 0.0 && a < 1.0 {
            partial += 1;
        }
        let vol: f64 = (0..s.reg.phases.len()).map(|k| s.mass[k][c] / s.reg.phases[k].rho(s.p[c], s.temp[c])).sum();
        worst = worst.max((vol - (1.0 - a.min(1.0 - super::mp_bodies::FLUID_TRACE))).abs());
    }
    assert!(partial > 10 && worst < 1e-9, "{partial} mailles à demi couvertes, écart au volume laissé {worst}");
}

#[test]
fn a_spark_in_the_compressed_charge_drives_the_crank() {
    // temps moteur : mélange hydrogène–air dans le cylindre, vilebrequin libre lancé au point mort bas, compression (≈ 8 atm),
    // étincelle à 340° (un noyau de 4 mm : `allumer` remplace sa charge par des gaz brûlés, un gros noyau la gaspille) ; la
    // combustion fait monter la pression bien au-dessus de la compression, et la détente relance le vilebrequin. Pression relevée
    // toutes les 0.25 ms : le pic, bref, peut tomber entre deux relevés à 1 ms. Étincelle à 355° jusqu'au 2026-12-11 : le noyau
    // y allumait de justesse, et 0.5 K de plus ou de moins sur la charge décidait de la combustion (20.5 °C : pic de 1.46 MPa,
    // 30 % de la charge brûlée en moins ; 21 °C : presque rien). À 340°, toute la charge brûle de 19.5 à 21 °C (3.0 à 3.35 MPa)
    let text = "départ scénario \"Explosion confinée (hydrogène–air)\" grille 30 x 40 maille 5 mm
remplir partout avec \"air sec (O2 + N2)\" à 20 °C
vilebrequin (0.075, 0.05) rayon 2 cm bielle 6 cm \"acier\" alésage 4 cm piston 1 cm cylindre chambre 1 cm angle 180 libre rotation 600 tr/min inertie 0.5
remplir rect (0.055, 0.1) (0.095, 0.15) avec \"hydrogène–air stœchiométrique\" à 20 °C
quand vilebrequin 1 angle > 340 : allumer disque (0.075, 0.145) rayon 4 mm
mesurer toutes les 0.25 ms : p en (0.075, 0.145) comme \"chambre\", vilebrequin 1 rotation, vilebrequin 1 angle
attendre que vilebrequin 1 angle > 60 et vilebrequin 1 angle < 180 au plus 0.15 s
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let (cp, cw, ca) = (column(&r, "chambre (Pa)"), column(&r, "vilebrequin 1 rotation (°/s)"), column(&r, "vilebrequin 1 angle (°)"));
    let spark = r.rows.iter().position(|row| row[ca] > 340.0 && row[ca] < 359.9).unwrap_or_else(|| panic!("pas d'allumage\n{}", r.log.join("\n")));
    let (p_spark, w_spark) = (r.rows[spark][cp], r.rows[spark][cw]);
    let p_max = r.rows[spark..].iter().map(|row| row[cp]).fold(0.0, f64::max);
    let w_end = r.rows.last().unwrap()[cw];
    eprintln!("temps moteur : p {p_spark:.0} Pa à l'étincelle, {p_max:.0} Pa au plus ; rotation {w_spark:.0} → {w_end:.0} °/s");
    assert!(p_max > 2.5 * p_spark, "la charge n'a pas brûlé : p {p_spark} → {p_max}");
    assert!(w_end > 1.2 * w_spark, "la détente n'a pas relancé le vilebrequin : {w_spark} → {w_end}");
}

#[test]
fn the_fluid_force_on_solid_cells_is_archimedes_and_the_hydrostatic_thrust() {
    // bloc de mailles solides entouré d'eau au repos : poussée d'Archimède ρ g A vers le haut, rien de côté ; muret qui retient
    // 10 cm d'eau : poussée horizontale ½ (ρ_eau − ρ_air) g H² (la pression de l'air agit des deux côtés)
    let text = "départ scénario \"cuve vide\" grille 20 x 20 maille 1 cm
remplir rect (0, 0) (0.2, 0.18) avec \"eau\" à 20 °C
solide rect (0.07, 0.06) (0.13, 0.1) \"acier\"
mesurer toutes les 10 ms : force x sur rect (0.07, 0.06) (0.13, 0.1), force y sur rect (0.07, 0.06) (0.13, 0.1) comme \"poussée\"
simuler 50 ms
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    assert_eq!(r.columns[3], "poussée (N/m)");
    let row = r.rows.last().unwrap();
    let eau = r.sim.reg.phases.iter().position(|p| p.name == "eau").unwrap();
    let rho = r.sim.reg.phases[eau].rho(101325.0, 293.15);
    let expect = rho * 9.81 * 0.06 * 0.04;
    eprintln!("bloc immergé : force ({:.4}, {:.4}) N/m, Archimède {expect:.4}", row[2], row[3]);
    assert!(row[2].abs() < 1e-3 * expect, "force de côté {}", row[2]);
    assert!((row[3] / expect - 1.0).abs() < 2e-3, "poussée {} pour {expect}", row[3]);

    let text = "départ scénario \"cuve vide\" grille 20 x 20 maille 1 cm
solide rect (0.1, 0) (0.12, 0.15) \"acier\"
remplir rect (0, 0) (0.1, 0.1) avec \"eau\" à 20 °C
mesurer toutes les 10 ms : force x sur rect (0.1, 0) (0.12, 0.15)
simuler 20 ms
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let fx = r.rows.last().unwrap()[2];
    let air = r.sim.reg.phases.iter().position(|p| p.name == "air").unwrap();
    let expect = 0.5 * (rho - r.sim.reg.phases[air].rho(101325.0, 293.15)) * 9.81 * 0.1 * 0.1;
    eprintln!("muret : force x {fx:.4} N/m, ½ Δρ g H² = {expect:.4}");
    assert!((fx / expect - 1.0).abs() < 1e-2, "poussée sur le muret {fx} pour {expect}");
    // erreur : zone hors du domaine
    let e = Runner::new(proto("départ scénario \"cuve vide\" grille 10 x 10\nmesurer toutes les 1 ms : force y sur rect (2, 2) (3, 3)\nsimuler 1 ms\n"), Path::new("."), None, Some(false)).err().unwrap();
    assert!(e.contains("hors du domaine"), "{e}");
}

#[test]
fn the_forces_on_a_body_split_into_fluid_contacts_law_and_weight() {
    use super::mp_experiment::{BodyQty, ForcePart};
    let col = |r: &Runner, name: &str| -> usize {
        r.columns.iter().position(|c| c == name).unwrap_or_else(|| panic!("colonne « {name} » absente : {:?}", r.columns))
    };
    // moyenne des n derniers relevés d'une colonne
    let tail = |r: &Runner, c: usize, n: usize| -> f64 { r.rows[r.rows.len() - n..].iter().map(|row| row[c]).sum::<f64>() / n as f64 };
    let water = |s: &MultiphaseSim| -> f64 {
        let k = s.reg.phases.iter().position(|p| p.name == "eau").unwrap();
        s.reg.phases[k].rho(101325.0, 293.15)
    };
    let mass = |s: &MultiphaseSim, k: usize| -> f64 {
        let b = &s.bodies[k];
        b.mass(b.density(s.reg.solids[b.material].rho))
    };

    // 1. disque d'acier FIXE dans l'eau au repos : le fluide le pousse vers le haut de ρ g π r² (Archimède), sans force de côté ni
    //    couple ; ni contact ni loi ; avec le poids, la force totale est l'opposé de ce que son support retient
    let text = "départ scénario \"cuve vide\" grille 30 x 30 maille 1 cm
remplir rect (0, 0) (0.3, 0.27) avec \"eau\" à 20 °C
corps disque (0.15, 0.12) rayon 3 cm \"acier\"
mesurer toutes les 10 ms : corps 1 fx, corps 1 fy, corps 1 couple, corps 1 fy contact, corps 1 fy loi, corps 1 fy total comme \"bilan\"
simuler 50 ms
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let (fx, fy, tq) = (col(&r, "corps 1 fx (N/m)"), col(&r, "corps 1 fy (N/m)"), col(&r, "corps 1 couple (N)"));
    let (fc, fl, ft) = (col(&r, "corps 1 fy contact (N/m)"), col(&r, "corps 1 fy loi (N/m)"), col(&r, "bilan (N/m)"));
    let row = r.rows.last().unwrap().clone();
    let g = -r.sim.gravity[1];
    let archi = water(&r.sim) * g * std::f64::consts::PI * 9e-4;
    let w = mass(&r.sim, 0) * g;
    eprintln!(
        "disque fixe : fluide ({:.4}, {:.4}) N/m, couple {:.2e} N, Archimède {archi:.4} ; total {:.4} = fluide − poids ({w:.4})",
        row[fx], row[fy], row[tq], row[ft]
    );
    assert!((row[fy] / archi - 1.0).abs() < 1e-3, "poussée {} pour {archi}", row[fy]);
    assert!(row[fx].abs() < 1e-3 * archi && row[tq].abs() < 1e-3 * archi * 0.03, "force de côté {} ou couple {}", row[fx], row[tq]);
    assert!(row[fc] == 0.0 && row[fl] == 0.0, "contact {} et loi {} sur un corps fixe", row[fc], row[fl]);
    assert!((row[ft] - (row[fy] - w)).abs() < 1e-9 * w, "total {} pour {}", row[ft], row[fy] - w);

    // 2. disque d'acier LIBRE posé au fond de l'eau : le fond porte son poids moins la poussée d'Archimède, et la somme des forces
    //    (M a) s'annule au repos
    let text = "départ scénario \"cuve vide\" grille 40 x 30 maille 5 mm
remplir rect (0, 0) (0.2, 0.12) avec \"eau\" à 20 °C
corps disque (0.1, 0.02) rayon 2 cm \"acier\" libre
mesurer toutes les 10 ms : corps 1 fy, corps 1 fy contact, corps 1 fy total, corps 1 vy
simuler 0.3 s
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut r);
    let (fy, fc, ft) = (col(&r, "corps 1 fy (N/m)"), col(&r, "corps 1 fy contact (N/m)"), col(&r, "corps 1 fy total (N/m)"));
    let g = -r.sim.gravity[1];
    let archi = water(&r.sim) * g * std::f64::consts::PI * 4e-4;
    let w = mass(&r.sim, 0) * g;
    let (f, c, t) = (tail(&r, fy, 10), tail(&r, fc, 10), tail(&r, ft, 10));
    eprintln!("disque posé : fluide {f:.4} (Archimède {archi:.4}), contact {c:.4} (poids − Archimède {:.4}), total {t:.2e} N/m", w - archi);
    assert!((f / archi - 1.0).abs() < 1e-2, "poussée {f} pour {archi}");
    assert!((c / (w - archi) - 1.0).abs() < 1e-2, "le fond porte {c} pour {}", w - archi);
    assert!(t.abs() < 1e-2 * w, "somme des forces {t} sur un corps au repos");

    // 3. bilan exact à chaque pas, M aⁿ = fluide + contacts + loi + poids, en translation comme en rotation, aⁿ = (Vⁿ⁺¹ − Vⁿ) / dt la
    //    poussée de la projection (`RigidBody::kick`), Vⁿ la vitesse qui a déplacé le corps pendant le pas : celle de la fin du pas
    //    précédent plus le complément du saute-mouton à pas variable, ½ (dt − dtⁿ⁻¹) aⁿ⁻¹ (`move_bodies`), vérifié aussi. Disque lancé
    //    de biais dans l'eau, tiré par un ressort et un couple en formules, qui frappe le fond (le pas y change d'un coup)
    let p = proto(
        "départ scénario \"cuve vide\" grille 40 x 30 maille 5 mm
remplir rect (0, 0) (0.2, 0.12) avec \"eau\" à 20 °C
corps disque (0.1, 0.035) rayon 2 cm \"acier\" libre vitesse (0.1, -0.3) force formule \"-20*(x - x0)\" \"3\" couple formule \"0.002\"
",
    );
    let (mut s, _, _) = initial_state(&p, Path::new(".")).unwrap();
    let m = mass(&s, 0);
    let ib = s.bodies[0].density(s.reg.solids[s.bodies[0].material].rho) * s.bodies[0].shape.polar_moment();
    let scale = [m * 9.81, m * 9.81, m * 9.81 * 0.02];
    let inertia = [m, m, ib];
    let (mut touched, mut worst, mut worst_v, mut steps, mut prev) = (false, 0.0f64, 0.0f64, 0, None::<(f64, [f64; 3])>);
    while s.time < 0.15 {
        let v0 = [s.bodies[0].vel[0], s.bodies[0].vel[1], s.bodies[0].omega];
        let dt = s.step();
        assert!(dt > 0.0, "pas refusé à t = {}", s.time);
        steps += 1;
        let b = &s.bodies[0];
        let total = [BodyQty::Fx(ForcePart::Total), BodyQty::Fy(ForcePart::Total), BodyQty::Torque(ForcePart::Total)].map(|q| q.value(&s, 0));
        for r in 0..3 {
            worst = worst.max((total[r] - inertia[r] * b.kick[r]).abs() / scale[r]);
        }
        // (après le départ, dont la demi-poussée vient au troisième pas)
        if let Some((h, a)) = prev.filter(|_| steps > 3) {
            let v1 = [b.vel[0], b.vel[1], b.omega];
            for r in 0..3 {
                let dv = dt * b.kick[r] + 0.5 * (dt - h) * a[r];
                worst_v = worst_v.max((v1[r] - v0[r] - dv).abs() * inertia[r] / dt / scale[r]);
            }
        }
        prev = Some((dt, b.kick));
        let law = [BodyQty::Fy(ForcePart::Law), BodyQty::Torque(ForcePart::Law)].map(|q| q.value(&s, 0));
        assert!(law == [3.0, 0.002], "loi {law:?}");
        touched |= BodyQty::Fy(ForcePart::Contact).value(&s, 0) > 0.0;
    }
    eprintln!("bilan sur {steps} pas : écart relatif au plus {worst:.2e}, vitesses du saute-mouton à {worst_v:.2e} ; contact avec le fond : {touched}");
    assert!(touched, "le disque n'a pas touché le fond");
    assert!(worst < 1e-9, "fluide + contacts + loi + poids s'écartent de M a de {worst} (relatif)");
    assert!(worst_v < 1e-9, "la vitesse change d'autre chose que la poussée et son complément : {worst_v} (relatif)");
}

#[test]
fn a_protocol_saves_png_images_of_its_fields() {
    use super::mp_view::MpDisplay;
    let p = proto("départ scénario \"cuve vide\"\nsauver image \"a\"\nsauver image \"b\" masse volumique\nsauver image \"c\" température\n");
    let disp: Vec<MpDisplay> = p
        .steps
        .iter()
        .filter_map(|(s, _)| match s {
            Step::Do(Action::SaveImage { display, .. }) => Some(*display),
            _ => None,
        })
        .collect();
    assert_eq!(disp, [MpDisplay::Phases, MpDisplay::Density, MpDisplay::Temperature]);
    for (bad, what) in [("sauver image \"x\" couleur", "affichage"), ("sauver image \"../x\"", "sans dossier"), ("sauver image", "nom de l'image")] {
        let e = parse_all(&format!("départ scénario \"cuve vide\"\n{bad}\n")).unwrap_err();
        assert!(e[0].line == 2 && e[0].msg.contains(what), "{bad} : {e:?}");
    }
    // barrage : image des phases au départ, de la vitesse après 0.1 s ; 40 × 30 mailles agrandies 16 fois (au plus)
    let dir = tmp_dir("images");
    let text = "départ scénario \"Rupture de barrage\" grille 40 x 30 maille 1 cm
sauver image \"départ\"
simuler 0.1 s
sauver image \"vitesse\" vitesse
";
    let mut r = Runner::new(proto(text), Path::new("."), Some(dir.clone()), Some(false)).unwrap();
    run_to_end(&mut r);
    for (name, expect_motion) in [("départ", false), ("vitesse", true)] {
        let path = dir.join(format!("{name}.png"));
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{} : {e}\n{}", path.display(), r.log.join("\n")));
        let dec = png::Decoder::new(std::io::Cursor::new(bytes));
        let mut rd = dec.read_info().unwrap();
        let mut buf = vec![0u8; rd.output_buffer_size()];
        let info = rd.next_frame(&mut buf).unwrap();
        assert_eq!((info.width, info.height), (640, 480), "{name}");
        // pixels de couleurs différentes : l'image n'est pas uniforme
        let first = &buf[0..4];
        let distinct = buf[..info.buffer_size()].chunks(4).any(|px| px != first);
        assert!(distinct || !expect_motion, "{name} : image uniforme");
    }
    assert!(r.log.iter().any(|l| l.contains("image vitesse (640 × 480)")), "{}", r.log.join("\n"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_protocol_saves_an_image_series_at_regular_intervals() {
    use super::mp_view::MpDisplay;
    let p = proto("départ scénario \"cuve vide\"\nimages toutes les 50 ms température\nimages chaque 0.1 s\nsimuler 1 s\n");
    assert_eq!(p.images.iter().map(|&(t, d, _)| (t, d)).collect::<Vec<_>>(), [(0.05, MpDisplay::Temperature), (0.1, MpDisplay::Phases)]);
    for (bad, what) in [
        ("images toutes les 0 s", "positive"),
        ("images toutes les 1 s couleur", "affichage"),
        ("images 1 s", "toutes les"),
        ("images toutes les 1 s\nimages toutes les 2 s phases", "une seule série"),
    ] {
        let e = parse_all(&format!("départ scénario \"cuve vide\"\n{bad}\n")).unwrap_err();
        assert!(e[0].msg.contains(what), "{bad} : {e:?}");
    }
    // barrage : une image de la vitesse toutes les 20 ms pendant 0.1 s, au départ compris
    let dir = tmp_dir("serie");
    let text = "départ scénario \"Rupture de barrage\" grille 40 x 30 maille 1 cm
images toutes les 20 ms vitesse
simuler 0.1 s
";
    let mut r = Runner::new(proto(text), Path::new("."), Some(dir.clone()), Some(false)).unwrap();
    run_to_end(&mut r);
    let sub = dir.join("images-vitesse");
    let mut names: Vec<String> = std::fs::read_dir(&sub)
        .unwrap_or_else(|e| panic!("{} : {e}\n{}", sub.display(), r.log.join("\n")))
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names, ["0000.png", "0001.png", "0002.png", "0003.png", "0004.png", "0005.png"], "{}", r.log.join("\n"));
    let bytes = std::fs::read(sub.join("0003.png")).unwrap();
    let rd = png::Decoder::new(std::io::Cursor::new(bytes)).read_info().unwrap();
    assert_eq!((rd.info().width, rd.info().height), (640, 480));
    assert!(r.log.iter().any(|l| l.contains("6 images (vitesse) toutes les 0.02 s dans images-vitesse/")), "{}", r.log.join("\n"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// images d'un GIF : (largeur, hauteur, délai en centièmes de seconde, pixels RGB)
fn gif_frames(path: &Path) -> Vec<(u16, u16, u16, Vec<[u8; 3]>)> {
    let mut o = gif::DecodeOptions::new();
    o.set_color_output(gif::ColorOutput::RGBA);
    let file = std::fs::File::open(path).unwrap_or_else(|e| panic!("{} : {e}", path.display()));
    let mut d = o.read_info(file).unwrap();
    let mut v = vec![];
    while let Some(f) = d.read_next_frame().unwrap() {
        v.push((f.width, f.height, f.delay, f.buffer.chunks_exact(4).map(|p| [p[0], p[1], p[2]]).collect()));
    }
    v
}

#[test]
fn a_protocol_reads_videos_with_their_view_and_overlays() {
    use super::mp_experiment::VideoSpec;
    use super::mp_view::MpDisplay;
    let p = proto(
        "départ scénario \"cuve vide\"
vidéo \"flamme.gif\" 2 ms température zones cellules spéciales
vidéo vue toutes les 0.1 s
vidéo \"c\" 1 ms cellules zones du protocole vitesse
soit d = 2
vidéo \"d\" {d} ms
à 0.5 s : vidéo \"tard\" 10 ms
simuler 1 s
",
    );
    let v: Vec<VideoSpec> = p
        .steps
        .iter()
        .filter_map(|(s, _)| match s {
            Step::Do(Action::Video(v)) => Some(v.clone()),
            Step::Do(Action::Deferred { check, .. }) | Step::Do(Action::Periodic { action: check, .. }) => match check.as_ref() {
                Action::Video(v) => Some(v.clone()),
                _ => None,
            },
            _ => None,
        })
        .collect();
    let spec = |name: &str, period, display, zones, effects| VideoSpec { name: name.into(), mp4: None, period, display, zones, effects, legend: true };
    assert_eq!(
        v,
        [
            VideoSpec { mp4: Some(false), ..spec("flamme", 0.002, MpDisplay::Temperature, true, true) },
            spec("vue", 0.1, MpDisplay::Phases, false, false),
            spec("c", 0.001, MpDisplay::Velocity, true, true),
            // (valeur calculée lue à 1 pour la vérification ; relue à chaque fois qu'elle est faite)
            spec("d", 0.001, MpDisplay::Phases, false, false),
            spec("tard", 0.01, MpDisplay::Phases, false, false),
        ]
    );
    for (bad, what) in [
        ("vidéo", "nom de la vidéo"),
        ("vidéo \"x\"", "temps simulé entre deux images"),
        ("vidéo \"x\" toutes 1 ms", "toutes les"),
        ("vidéo \"x\" 0 s", "positif"),
        ("vidéo \"x\" 1 cm", "unité"),
        ("vidéo \"x\" 1 ms couleur", "affichage"),
        ("vidéo \"x\" 1 ms phases vitesse", "en trop"),
        ("vidéo \"x\" 1 ms sans", "« sans légende »"),
        ("vidéo \"x\" 1 ms sans zones", "« sans légende »"),
        ("vidéo \"../x\" 1 ms", "sans dossier"),
        ("vidéo \"x\" 1 ms\nvidéo \"x.gif\" 2 ms vitesse", "une seule vidéo « x » par protocole (fichier x.mp4 ou .gif ; déjà à la ligne 2)"),
        // derrière « : » et aux valeurs calculées (actions lues à part), majuscules comprises (un seul fichier sous Windows)
        ("vidéo \"x\" 1 ms\nà 1 s : vidéo \"x\" 2 ms", "une seule vidéo « x »"),
        ("vidéo \"Flamme\" 1 ms\nvidéo \"flamme\" {2} ms", "même fichier flamme.mp4 ou .gif que la vidéo « Flamme » de la ligne 2"),
    ] {
        let e = parse_all(&format!("départ scénario \"cuve vide\"\n{bad}\n")).unwrap_err();
        assert!(e[0].msg.contains(what), "{bad} : {e:?}");
    }
}

#[test]
fn a_protocol_films_several_videos_at_once_without_changing_the_run() {
    // barrage : quatre vidéos dont deux commencent plus tard ; la même expérience sans elles (un repère à leur place, même échéance)
    let text = |videos: &str, late: &str| {
        format!(
            "départ scénario \"Rupture de barrage\" grille 40 x 30 maille 1 cm
mesurer toutes les 50 ms : T en (0.1, 0.1)
soit d = 2
{videos}remplir rect (0.3, 0.2) (0.35, 0.25) avec \"eau\"
à 50 ms : {late}
simuler 0.1 s
"
        )
    };
    // (en GIF, que l'essai décode : « .gif » au nom)
    let films = "vidéo \"phases.gif\" 20 ms\nvidéo \"vitesse.gif\" toutes les 10 ms vitesse zones cellules\nvidéo \"fine.gif\" 0.1 ms\nvidéo \"calculée.gif\" {d} ms sans légende\n";
    let dir = tmp_dir("videos");
    let mut r = Runner::new(proto(&text(films, "vidéo \"tard.gif\" 10 ms température")), Path::new("."), Some(dir.clone()), Some(false)).unwrap();
    run_to_end(&mut r);
    let log = r.log.join("\n");
    let plain = run(&text("", "marque \"vidéo\""), None);
    assert_eq!((r.sim.time, r.sim.steps_done()), (plain.sim.time, plain.sim.steps_done()));
    assert!(r.rows == plain.rows && r.sim.p == plain.sim.p && r.sim.mass == plain.sim.mass, "les vidéos ont changé le calcul");
    let steps = r.sim.steps_done();
    // (nom, instants : départ compris ; 0.1 s n'est pas un multiple exact de 0.1 ms en binaire, mais le dernier pas y tombe à eps près)
    for (name, dt, instants, start) in [("phases", 0.02, 6, 0.0), ("vitesse", 0.01, 11, 0.0), ("fine", 1e-4, 1001, 0.0), ("calculée", 0.002, 51, 0.0), ("tard", 0.01, 6, 0.05)] {
        let f = gif_frames(&dir.join(format!("{name}.gif")));
        // bandeau de légende sous l'image : temps seul (phases), temps et barre de couleurs (vitesse, température),
        // aucun (« sans légende »)
        let band = match name { "calculée" => 0, "vitesse" | "tard" => legend_height(640, true), _ => legend_height(640, false) };
        assert!(f.iter().all(|f| (f.0 as usize, f.1 as usize) == (640, 480 + band)), "{name}");
        let total: usize = f.iter().map(|f| f.2 as usize).sum();
        assert_eq!(total, 4 * instants + 100, "{name} : {} images\n{log}", f.len());
        assert_eq!(f.last().unwrap().2 as usize % 4, 0, "{name} : la dernière image tient ses instants, plus 1 s");
        // une image par pas au plus (plus la première) ; à 0.1 ms, bien moins d'images différentes que d'instants
        assert!(f.len() <= steps + 1, "{name}");
        assert!(log.contains(&format!("vidéo « {name} » : {instants} images")), "{name}\n{log}");
        let _ = (dt, start);
    }
    assert!(gif_frames(&dir.join("fine.gif")).len() < 1001);
    assert!(log.contains("vidéo « calculée » : phases, une image toutes les 0.002 s (ralenti ×20 à 25 images/s)"), "{log}");
    assert!(log.contains("vidéo « vitesse » : vitesse avec zones et cellules spéciales, une image toutes les 0.01 s (ralenti ×4"), "{log}");
    // zones tracées (16 pixels par maille de 1 cm, y vers le bas) : le contour gris de « remplir » (bas du rectangle en y = 0.2 m,
    // pixel (520, 160)), la croix cyan de la mesure en (0.1, 0.1) (pixel (160, 320)) ; pas dans la vidéo sans zones
    let first = |name: &str| gif_frames(&dir.join(format!("{name}.gif"))).remove(0).3;
    let (zoned, bare) = (first("vitesse"), first("phases"));
    for (col, x, y) in [(super::mp_experiment::ZONE_ACTION, 520, 160), (super::mp_experiment::ZONE_PROBE, 160, 320)] {
        assert_eq!(zoned[y * 640 + x], col, "({x}, {y})");
        assert_ne!(bare[y * 640 + x], col, "({x}, {y}) sans « zones »");
    }
    // bandeau : fond noir ; la barre de « tard » (température ; à 640 de large, 2 pixels par point de police : marge 6,
    // ligne 14) va du froid au chaud, d'une couleur à l'autre
    assert_eq!(bare[481 * 640 + 1], [0, 0, 0]);
    let late = first("tard");
    let y = 480 + 6 + 14 + 6 + 6;
    let (cold, hot) = (late[y * 640 + 7], late[y * 640 + 632]);
    assert!(cold != [0, 0, 0] && hot != [0, 0, 0] && cold != hot, "{cold:?} {hot:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_video_stopped_with_the_experiment_is_a_readable_file_and_needs_a_results_folder() {
    let text = "départ scénario \"Rupture de barrage\" grille 40 x 30 maille 1 cm\nvidéo \"v.gif\" 10 ms\nsimuler 50 ms\npause\nsimuler 50 ms\n";
    let dir = tmp_dir("video-arret");
    let mut r = Runner::new(proto(text), Path::new("."), Some(dir.clone()), Some(false)).unwrap();
    loop {
        match r.advance(Duration::from_secs(3600)).clone() {
            RunState::Running => {}
            RunState::Paused(_) => break,
            s => panic!("{s:?}\n{}", r.log.join("\n")),
        }
    }
    r.stop();
    // arrêtée à 50 ms : six instants (départ compris), la dernière image tenue une seconde de plus
    let f = gif_frames(&dir.join("v.gif"));
    assert_eq!(f.iter().map(|f| f.2 as usize).sum::<usize>(), 6 * 4 + 100, "{}", r.log.join("\n"));
    assert!(f.len() <= 6 && f.last().unwrap().2 >= 104);
    assert!(r.log.iter().any(|l| l.contains("vidéo « v » : 6 images, 0.24 s à 25 images/s (ralenti ×4)")), "{}", r.log.join("\n"));
    let journal = std::fs::read_to_string(dir.join("journal.txt")).unwrap();
    assert!(journal.contains("vidéo « v » : 6 images"), "{journal}");
    // sans dossier de résultats : rien d'écrit, dit au journal
    let r = run("départ scénario \"cuve vide\" grille 16 x 16\nvidéo \"v\" 1 ms\nsimuler 2 ms\n", None);
    assert!(r.log.iter().any(|l| l.contains("vidéo « v » — pas de dossier de résultats, rien d'écrit")), "{}", r.log.join("\n"));
    let _ = std::fs::remove_dir_all(&dir);
}


// ---------------------------------------------------------------------------------------------------------------- composants

/// protocole lu depuis le dossier `dir` (ses composants y sont cherchés)
fn proto_in(text: &str, dir: &Path) -> super::mp_experiment::Protocol {
    match parse_all_in(text, dir) {
        Ok(mut v) => v.remove(0),
        Err(e) => panic!("{}", e.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\n")),
    }
}

fn errors_in(text: &str, dir: &Path) -> Vec<super::mp_script::ScriptError> {
    parse_all_in(text, dir).err().unwrap_or_else(|| panic!("le protocole devait être refusé :\n{text}"))
}

fn steps_only(p: &super::mp_experiment::Protocol) -> Vec<Step> {
    p.steps.iter().map(|(s, _)| s.clone()).collect()
}

#[test]
fn a_component_is_included_with_its_parameters_and_its_lines_say_where_they_come_from() {
    let dir = tmp_dir("composants");
    std::fs::create_dir_all(dir.join("comp")).unwrap();
    // un bac d'eau au fond, posé deux fois : ses zones et sa colonne nommées d'après NOM
    std::fs::write(
        dir.join("comp/bac.exp"),
        "# bac d'eau au fond
paramètre NOM = \"bac\"
paramètre X = 0.02          # bord gauche
paramètre L = 4 cm
paramètre FLUIDE = \"eau\"
paramètre FIN = $(X + L)
zone \"$NOM.fond\" = rect ($X, 0) ($FIN, 0.02)
remplir zone \"$NOM.fond\" avec $FLUIDE à 20 °C
mesurer : masse $FLUIDE dans zone \"$NOM.fond\" comme \"$NOM\"
quand temps > 1 ms : marque \"$NOM plein\"
",
    )
    .unwrap();
    let text = "départ scénario \"cuve vide\" grille 12 x 12 maille 1 cm
inclure \"comp/bac.exp\" avec NOM = \"a\"
inclure \"comp/bac.exp\" avec NOM = \"b\", X = 6 cm, L = $(0.01 * 3)
mesurer toutes les 1 ms : masse \"eau\" dans zone \"a.fond\" comme \"a encore\"
simuler 2 ms
";
    let p = proto_in(text, &dir);
    let fills: Vec<(&Zone, usize)> =
        p.steps.iter().filter_map(|(s, l)| if let Step::Do(Action::Fill { zone, .. }) = s { Some((zone, *l)) } else { None }).collect();
    assert_eq!(fills.len(), 2);
    assert_eq!(*fills[0].0, Zone::Rect { a: [0.02, 0.0], b: [0.06, 0.02] });
    assert_eq!(*fills[1].0, Zone::Rect { a: [0.06, 0.0], b: [0.09, 0.02] }, "FIN = X + L, L calculé dans le protocole");
    // lignes d'un composant : numérotées après le texte (5 lignes), situées dans leur fichier et à la ligne de leur « inclure »
    assert!(fills[0].1 > 5 && fills[1].1 > fills[0].1);
    assert_eq!(p.includes.place(fills[0].1), "ligne 2 (« comp/bac.exp » ligne 8)");
    assert_eq!(p.includes.place(fills[1].1), "ligne 3 (« comp/bac.exp » ligne 8)");
    assert_eq!(p.includes.place(4), "ligne 4");
    // la copie du protocole se relit seule, aux mêmes étapes
    assert!(p.source.contains("# ─── composant « comp/bac.exp » avec NOM = \"b\", X = 6 cm, L = 0.03"), "{}", p.source);
    assert!(p.source.contains("# paramètre FIN = 0.09"), "{}", p.source);
    assert!(!p.source.contains('$') && !p.source.lines().any(|l| l.starts_with("inclure")), "{}", p.source);
    assert_eq!(steps_only(&proto(&p.source)), steps_only(&p));
    // déroulé : les deux bacs pesés, le journal situe les règles des composants
    let mut r = Runner::new(p, &dir, None, Some(false)).unwrap();
    run_to_end(&mut r);
    let first = &r.rows[0];
    let (a, b, a2) = (first[column(&r, "a (kg/m)")], first[column(&r, "b (kg/m)")], first[column(&r, "a encore (kg/m)")]);
    assert!(a > 0.7 && a < 0.9, "{a}");
    assert_eq!(a.to_bits(), a2.to_bits());
    assert!((b / a - 0.75).abs() < 1e-9, "{b} {a}");
    assert!(r.log.iter().any(|l| l.contains("ligne 3 (« comp/bac.exp » ligne 10) : quand temps")), "{}", r.log.join("\n"));
    assert!(r.log.iter().any(|l| l.contains("b plein")), "{}", r.log.join("\n"));

    // erreurs : à la ligne de l'« inclure », situées dans le composant
    let start = "départ scénario \"cuve vide\" grille 12 x 12 maille 1 cm\n";
    let e = errors_in(&format!("{start}inclure \"comp/bac.exp\" avec NOMM = \"x\"\n"), &dir);
    assert_eq!(e[0].line, 2);
    assert!(e[0].msg.contains("n'a pas de paramètre « NOMM » (paramètres : NOM, X, L, FLUIDE, FIN)"), "{}", e[0].msg);
    let e = errors_in(&format!("{start}inclure \"comp/absent.exp\"\n"), &dir);
    assert!(e[0].line == 2 && e[0].msg.contains("composant « comp/absent.exp »"), "{e:?}");
    std::fs::write(dir.join("comp/faux.exp"), "paramètre N = 1\nremplir rect (0, 0) (0.1, 0.1) avec \"eau\" à $N K\nvoler\n").unwrap();
    let e = errors_in(&format!("{start}\ninclure \"comp/faux.exp\"\n"), &dir);
    assert_eq!(e.len(), 1, "{e:?}");
    assert!(e[0].line == 3 && e[0].msg.starts_with("« comp/faux.exp » ligne 3 : commande « voler » inconnue"), "{e:?}");
    // inclusions imbriquées : chemin relatif au composant, chaîne des inclusions dans le message
    std::fs::write(dir.join("comp/double.exp"), "inclure \"bac.exp\" avec NOM = \"d\"\ninclure \"faux.exp\"\n").unwrap();
    let e = errors_in(&format!("{start}inclure \"comp/double.exp\"\n"), &dir);
    assert!(e[0].line == 2 && e[0].msg.starts_with("« comp/double.exp » ligne 2 → « faux.exp » ligne 3 : commande « voler »"), "{e:?}");
    // valeur inconnue, paramètre sans valeur, inclusion circulaire, balayage dans un composant
    let e = errors_in(&format!("{start}remplir rect (0, 0) ($Y, 0.01) avec \"eau\"\n"), &dir);
    assert!(e[0].line == 2 && e[0].msg.contains("valeur « $Y » inconnue"), "{e:?}");
    std::fs::write(dir.join("comp/requis.exp"), "paramètre Z\nremplir rect (0, 0) ($Z, 0.01) avec \"eau\"\n").unwrap();
    let e = errors_in(&format!("{start}inclure \"comp/requis.exp\"\n"), &dir);
    assert!(e[0].msg.contains("paramètre « Z » sans valeur : il faut « avec Z = … »"), "{e:?}");
    assert!(proto_in(&format!("{start}inclure \"comp/requis.exp\" avec Z = 3 cm\n"), &dir).steps.len() == 1);
    std::fs::write(dir.join("comp/boucle.exp"), "inclure \"boucle.exp\"\n").unwrap();
    let e = errors_in(&format!("{start}inclure \"comp/boucle.exp\"\n"), &dir);
    assert!(e[0].msg.contains("inclusion circulaire"), "{e:?}");
    std::fs::write(dir.join("comp/balaye.exp"), "balayage T = 1, 2\n").unwrap();
    let e = errors_in(&format!("{start}inclure \"comp/balaye.exp\"\n"), &dir);
    assert!(e[0].msg.contains("« balayage » : dans le protocole seulement"), "{e:?}");
    // un bloc s'ouvre et se ferme dans le même fichier
    std::fs::write(dir.join("comp/ouvre.exp"), "si temps > 0 s\nmarque \"x\"\n").unwrap();
    let e = errors_in(&format!("{start}inclure \"comp/ouvre.exp\"\nfin\n"), &dir);
    assert!(e.iter().any(|e| e.line == 3 && e.msg.contains("ferme un bloc ouvert dans un autre fichier")), "{e:?}");
    // des colonnes sans période
    let e = errors_in(&format!("{start}mesurer : temps\nsimuler 1 ms\n"), &dir);
    assert!(e[0].line == 2 && e[0].msg.contains("sans période"), "{e:?}");
    // un paramètre du protocole lui-même, et le balayage qui le remplace
    let ps = parse_all_in(&format!("{start}paramètre T0 = 300 K\nbalayage T0 = 310 K, 320 K\nremplir partout avec \"eau\" à $(T0 + 5)\n"), &dir).unwrap();
    let temps: Vec<Option<f64>> = ps.iter().map(|p| match &p.steps[0].0 { Step::Do(Action::Fill { temp, .. }) => *temp, _ => None }).collect();
    assert_eq!(temps, vec![Some(315.0), Some(325.0)]);
    let p = proto(&format!("{start}paramètre T0 = 300 K\nremplir partout avec \"eau\" à $(T0 + 5)\n"));
    assert!(matches!(p.steps[0].0, Step::Do(Action::Fill { temp: Some(t), .. }) if t == 305.0));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_named_zone_stands_for_its_zone_or_its_point() {
    let text = "départ scénario \"cuve vide\" grille 12 x 12 maille 1 cm
zone \"bas\" = rect (0, 0) (0.12, 3 cm)
zone \"capteur\" = point (0.06, 0.01)
zone \"bas bis\" = zone \"Bas\"
remplir zone \"bas\" avec \"eau\" à 20 °C
chauffer disque zone \"capteur\" rayon 1 cm à 30 °C pendant 1 ms
mesurer toutes les 1 ms : T en zone \"capteur\" comme \"T\", moyenne T dans zone \"bas bis\"
simuler 1 ms
";
    let p = proto(text);
    assert!(matches!(&p.steps[0].0, Step::Do(Action::Fill { zone: Zone::Rect { a, b }, .. }) if *a == [0.0, 0.0] && *b == [0.12, 0.03]));
    assert!(matches!(&p.steps[1].0, Step::Do(Action::Heat { zone: Zone::Disque { c, r }, .. }) if *c == [0.06, 0.01] && *r == 0.01));
    assert!(matches!(&p.measures[0].0, Measure::Probe { zone: Zone::Point(c), reduce: Reduce::At, .. } if *c == [0.06, 0.01]));
    assert!(matches!(&p.measures[1].0, Measure::Probe { zone: Zone::Rect { b, .. }, reduce: Reduce::Mean, .. } if *b == [0.12, 0.03]));
    let start = "départ scénario \"cuve vide\" grille 12 x 12 maille 1 cm\n";
    let bad = |rest: &str| parse(&format!("{start}zone \"bas\" = rect (0, 0) (0.12, 0.03)\n{rest}"), None).unwrap_err();
    let e = bad("remplir zone \"haut\" avec \"eau\"\n");
    assert!(e[0].line == 3 && e[0].msg.contains("zone « haut » inconnue") && e[0].msg.contains("(zones nommées : bas)"), "{e:?}");
    let e = bad("zone \"BAS\" = point (0, 0)\n");
    assert!(e[0].msg.contains("zone « BAS » déjà nommée (ligne 2)"), "{e:?}");
    let e = bad("zone \"t\" = rect ({t}, 0) (1, 1)\n");
    assert!(e[0].msg.contains("fixée à la lecture"), "{e:?}");
    let e = bad("zone \"d\" = disque (0, 0)\n");
    assert!(e[0].line == 3 && e[0].msg.contains("rayon"), "{e:?}");
}

#[test]
fn named_bodies_and_cranks_are_found_by_their_name() {
    let text = "départ scénario \"cuve vide\" grille 30 x 30 maille 1 cm
corps disque (0.05, 0.2) rayon 1 cm \"acier\" libre nom \"bille\"
corps disque (0.15, 0.2) rayon 1 cm \"acier\" nom \"Borne\"
vilebrequin (0.1, 0.05) rayon 1 cm bielle 4 cm rotation 600 tr/min nom \"a\"
vilebrequin (0.22, 0.05) rayon 1 cm bielle 4 cm rotation 300 tr/min angle 90 nom \"b\"
mesurer toutes les 2 ms : corps \"bille\" y, corps \"borne\" y, corps 1 y, vilebrequin \"b\" angle, vilebrequin 2 angle, corps \"b.piston\" y, corps 8 y
simuler 10 ms
";
    let r = run(text, None);
    assert_eq!(r.sim.bodies.iter().map(|b| b.name.as_str()).collect::<Vec<_>>(), [
        "bille", "Borne", "a.manivelle", "a.bielle", "a.piston", "b.manivelle", "b.bielle", "b.piston"
    ]);
    assert_eq!(r.sim.mechanisms.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["a", "b"]);
    let last = r.rows.last().unwrap();
    let col = |n: &str| last[column(&r, n)];
    assert!(col("corps bille y (m)") < 0.2, "la bille tombe");
    assert_eq!(col("corps borne y (m)"), 0.2);
    assert_eq!(col("corps bille y (m)").to_bits(), col("corps 1 y (m)").to_bits());
    assert_eq!(col("vilebrequin b angle (°)").to_bits(), col("vilebrequin 2 angle (°)").to_bits());
    assert!((col("vilebrequin b angle (°)") - 108.0).abs() < 1e-6, "90° + 1800 °/s × 10 ms");
    assert_eq!(col("corps b.piston y (m)").to_bits(), col("corps 8 y (m)").to_bits());
    // un nom que rien ne pose : refusé à la lecture, avec les noms posés
    let e = parse(&text.replace("corps \"bille\" y,", "corps \"bile\" y,"), None).unwrap_err();
    assert!(e[0].line == 6 && e[0].msg.contains("aucun corps ne s'appelle « bile »") && e[0].msg.contains("noms posés : bille, Borne, a.manivelle, a.bielle"), "{e:?}");
    let e = parse(&text.replace("vilebrequin \"b\" angle", "vilebrequin \"c\" angle"), None).unwrap_err();
    assert!(e[0].msg.contains("aucun vilebrequin ne s'appelle « c »"), "{e:?}");
    // deux objets du même nom : refusés à la pose
    let twice = "départ scénario \"cuve vide\" grille 30 x 30 maille 1 cm
corps disque (0.05, 0.2) rayon 1 cm \"acier\" nom \"x\"
corps disque (0.15, 0.2) rayon 1 cm \"acier\" nom \"X\"
";
    let e = initial_state(&proto(twice), Path::new(".")).err().unwrap();
    assert!(e.starts_with("ligne 3 : un corps s'appelle déjà « X »"), "{e}");
    let twice = "départ scénario \"cuve vide\" grille 30 x 30 maille 1 cm
vilebrequin (0.1, 0.05) rayon 1 cm bielle 4 cm nom \"m\"
vilebrequin (0.22, 0.05) rayon 1 cm bielle 4 cm nom \"m\"
";
    let e = initial_state(&proto(twice), Path::new(".")).err().unwrap();
    assert!(e.contains("un vilebrequin s'appelle déjà « m »"), "{e}");
}

/// texte d'un exemple d'avant ses composants, et l'exemple d'aujourd'hui : mêmes relevés, au bit près, sur un début d'expérience
fn same_rows(old: &str, file: &str, short: &[(&str, &str)]) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("experiences");
    let new = std::fs::read_to_string(dir.join(file)).unwrap();
    let (mut old, mut new) = (old.to_string(), new);
    for (a, b) in short {
        assert!(old.contains(a) && new.contains(a), "{file} : « {a} »");
        old = old.replace(a, b);
        new = new.replace(a, b);
    }
    let mut ro = Runner::new(proto(&old), &dir, None, Some(false)).unwrap();
    run_to_end(&mut ro);
    let mut rn = Runner::new(proto_in(&new, &dir), &dir, None, Some(false)).unwrap();
    run_to_end(&mut rn);
    assert_eq!(ro.columns.len(), rn.columns.len(), "{file} : {:?} / {:?}", ro.columns, rn.columns);
    assert!(ro.rows.len() >= 3, "{file} : {} relevés", ro.rows.len());
    assert_eq!(ro.rows.len(), rn.rows.len(), "{file}");
    for (a, b) in ro.rows.iter().zip(&rn.rows) {
        let bits = |r: &Vec<f64>| r.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(a), bits(b), "{file} : {a:?} / {b:?}");
    }
}

#[test]
fn the_examples_built_from_components_give_the_same_experiments_as_before() {
    same_rows(
        "départ scénario \"Explosion confinée (hydrogène–air)\" grille 30 x 40 maille 5 mm
remplir partout avec \"air sec (O2 + N2)\" à 20 °C
bord gauche ouvert
vilebrequin (0.075, 0.05) rayon 2 cm bielle 6 cm \"acier\" alésage 4 cm piston 1 cm cylindre chambre 1 cm angle 180 libre rotation 600 tr/min inertie 0.5 couple \"-0.5*max(rotation - 3600, 0)\"
effacer rect (0.07, 0.15) (0.08, 0.155)
vanne rect (0.07, 0.15) (0.08, 0.155) fermée
remplir rect (0.055, 0.1) (0.095, 0.15) avec \"hydrogène–air stœchiométrique\" à 20 °C
quand vilebrequin 1 angle > 140 et vilebrequin 1 angle < 180 : vanne rect (0.07, 0.15) (0.08, 0.155) ouverte
quand vilebrequin 1 angle > 180 et vilebrequin 1 angle < 270
    remplir rect (0.055, 0.1) (0.095, 0.15) avec \"hydrogène–air stœchiométrique\" à 20 °C
    vanne rect (0.07, 0.15) (0.08, 0.155) fermée
fin
quand vilebrequin 1 angle > 355 : allumer disque (0.075, 0.145) rayon 4 mm
mesurer toutes les 2 ms : vilebrequin 1 rotation, vilebrequin 1 tours, vilebrequin 1 puissance, p en (0.075, 0.145) comme \"chambre\", max T dans rect (0.055, 0.1) (0.095, 0.15) comme \"T chambre\"
simuler 1 s
",
        "moteur_explosion.exp",
        &[("simuler 1 s", "simuler 6 ms")],
    );
    same_rows(
        "départ scénario \"Cuve vide\" grille 30 x 40 maille 5 mm
vilebrequin (0.075, 0.05) rayon 2 cm bielle 6 cm \"acier\" alésage 4 cm piston 1 cm cylindre chambre 1 cm angle 10 libre inertie 0.005 couple \"-0.0002*rotation\"
effacer rect (0.07, 0.15) (0.08, 0.155)
vanne rect (0.07, 0.15) (0.08, 0.155) fermée
quand vilebrequin 1 angle > 5 et vilebrequin 1 angle < 150
    vanne rect (0.07, 0.15) (0.08, 0.155) ouverte
    pompe rect (0.07, 0.15) (0.08, 0.155) (0, -8) m/s
fin
quand vilebrequin 1 angle > 150 et vilebrequin 1 angle < 355
    pompe rect (0.07, 0.15) (0.08, 0.155) (0, 0) m/s
fin
quand vilebrequin 1 angle > 355
    vanne rect (0.07, 0.15) (0.08, 0.155) fermée
fin
mesurer toutes les 5 ms : vilebrequin 1 rotation, vilebrequin 1 tours, vilebrequin 1 puissance, p en (0.075, 0.145) comme \"chambre\"
simuler 1 s
",
        "moteur.exp",
        &[("simuler 1 s", "simuler 15 ms")],
    );
    same_rows(
        "départ scénario \"Cuve vide\" grille 40 x 40 maille 1 cm
solide rect (0.11, 0.21) (0.29, 0.37) \"acier\"
effacer rect (0.12, 0.22) (0.28, 0.37)
effacer rect (0.19, 0.21) (0.21, 0.22)
vanne rect (0.19, 0.21) (0.21, 0.22) fermée
remplir rect (0.12, 0.22) (0.28, 0.34) avec \"eau\" à 20 °C
mesurer toutes les 20 ms : masse \"eau\" dans rect (0.12, 0.22) (0.28, 0.37) comme \"réservoir\", masse \"eau\" dans rect (0, 0) (0.4, 0.21) comme \"bassin\"
tant que masse \"eau\" dans rect (0.12, 0.22) (0.28, 0.37) > 4 au plus 4 s
    vanne rect (0.19, 0.21) (0.21, 0.22) ouverte
    attendre 0.2 s
    vanne rect (0.19, 0.21) (0.21, 0.22) fermée
    attendre 0.3 s
fin
marque \"réservoir presque vide\"
attendre 0.5 s
",
        "bachees.exp",
        &[("au plus 4 s", "au plus 0.25 s"), ("attendre 0.5 s", "attendre 0.02 s")],
    );
    same_rows(
        "départ scénario \"Cuve vide\" grille 40 x 40 maille 1 cm
solide rect (0.11, 0.21) (0.29, 0.37) \"acier\"
effacer rect (0.12, 0.22) (0.28, 0.37)
effacer rect (0.18, 0.21) (0.22, 0.22)
vanne rect (0.18, 0.21) (0.22, 0.22) fermée
émetteur rect (0.13, 0.35) (0.15, 0.36) \"eau\" (0, -0.3) m/s à 20 °C
mesurer toutes les 20 ms : masse \"eau\" dans rect (0.12, 0.22) (0.28, 0.37) comme \"réservoir\", masse \"eau\" dans rect (0, 0) (0.4, 0.21) comme \"bassin\"
quand masse \"eau\" dans rect (0.12, 0.22) (0.28, 0.37) > 10
    marque \"chasse\"
    vanne rect (0.18, 0.21) (0.22, 0.22) ouverte
    attendre que masse \"eau\" dans rect (0.12, 0.22) (0.28, 0.37) < 3 au plus 2 s
    vanne rect (0.18, 0.21) (0.22, 0.22) fermée
fin
simuler 8 s
",
        "chasse.exp",
        &[("simuler 8 s", "simuler 0.1 s")],
    );
    same_rows(
        "départ scénario \"Cuve vide\" grille 30 x 24 maille 1 cm
bord haut ouvert
pas max 2 ms
solide rect (0.05, 0.02) (0.25, 0.2) \"acier\"
effacer rect (0.06, 0.03) (0.24, 0.19)
effacer rect (0.05, 0.1) (0.06, 0.12)
pompe rect (0.05, 0.1) (0.06, 0.12) (0.5, 0) m/s
effacer rect (0.14, 0.19) (0.16, 0.2)
vanne rect (0.14, 0.19) (0.16, 0.2) fermée
quand p en (0.15, 0.1) > 104 kPa : vanne rect (0.14, 0.19) (0.16, 0.2) ouverte
quand p en (0.15, 0.1) < 102 kPa : vanne rect (0.14, 0.19) (0.16, 0.2) fermée
mesurer toutes les 2 ms : p en (0.15, 0.1) comme \"pression dans la cuve\"
simuler 1 s
",
        "soupape.exp",
        &[("simuler 1 s", "simuler 0.12 s")],
    );
    same_rows(
        "départ scénario \"Cuve vide\" grille 30 x 30 maille 1 cm
soit k = 0
mesurer toutes les 20 ms : T en (0.15, 0.08) comme \"air au-dessus\", k comme \"palier\"
répéter 5 fois
    soit k = {k + 1}
    chauffer rect (0.1, 0.01) (0.2, 0.03) à {300 + 20*k} K pendant 0.5 s
    attendre 0.5 s
fin
marque \"dernière consigne : {300 + 20*k} K\"
",
        "rampe.exp",
        &[("0.5 s", "0.04 s")],
    );
}

#[test]
fn one_engine_component_placed_twice_runs_two_engines_on_their_own_rules() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("experiences");
    let text = std::fs::read_to_string(dir.join("deux_moteurs.exp")).unwrap().replace("simuler 1 s", "simuler 4 ms");
    let p = proto_in(&text, &dir);
    // les règles de chaque moteur ne nomment que son vilebrequin ; « droite » s'allume plus tôt
    let rules: Vec<String> = p.steps.iter().filter_map(|(s, _)| if let Step::Do(a @ Action::When { .. }) = s { Some(format!("{a:?}")) } else { None }).collect();
    assert_eq!(rules.len(), 4, "{rules:?}");
    assert!(rules[..2].iter().all(|r| r.contains("Name(\"gauche\")") && !r.contains("droite")), "{rules:?}");
    assert!(rules[2..].iter().all(|r| r.contains("Name(\"droite\")") && !r.contains("gauche")), "{rules:?}");
    assert!(rules[3].contains("Num(330.0)") && rules[1].contains("Num(355.0)"), "{rules:?}");
    let mut r = Runner::new(p, &dir, None, Some(false)).unwrap();
    run_to_end(&mut r);
    assert_eq!(r.sim.mechanisms.len(), 2);
    assert_eq!((r.sim.mechanisms[0].name.as_str(), r.sim.mechanisms[1].name.as_str()), ("gauche", "droite"));
    let pivot = r.sim.mechanisms[1].crank.as_ref().unwrap().pivot;
    assert!((pivot[0] - 0.225).abs() < 1e-12, "{pivot:?}");
    let last = r.rows.last().unwrap();
    for side in ["gauche", "droite"] {
        let w = last[column(&r, &format!("{side} rotation (°/s)"))];
        assert!(w > 3000.0 && w < 4000.0, "{side} : {w} °/s");
        assert!(last[column(&r, &format!("{side} chambre (Pa)"))] > 1e5);
    }
}


// ------------------------------------------------------------------------------------------------- mécanismes : roues et pièces

/// aire commune de deux polygones convexes en sens trigonométrique (Sutherland–Hodgman)
fn overlap_area(a: &[[f64; 2]], b: &[[f64; 2]]) -> f64 {
    let cross = |p: [f64; 2], q: [f64; 2], x: [f64; 2]| (q[0] - p[0]) * (x[1] - p[1]) - (q[1] - p[1]) * (x[0] - p[0]);
    let mut out = a.to_vec();
    for k in 0..b.len() {
        let (p, q) = (b[k], b[(k + 1) % b.len()]);
        let input = std::mem::take(&mut out);
        for i in 0..input.len() {
            let (s, e) = (input[(i + input.len() - 1) % input.len()], input[i]);
            let (ds, de) = (cross(p, q, s), cross(p, q, e));
            let cut = || {
                let t = ds / (ds - de);
                [s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])]
            };
            match (ds >= 0.0, de >= 0.0) {
                (true, true) => out.push(e),
                (true, false) => out.push(cut()),
                (false, true) => {
                    out.push(cut());
                    out.push(e);
                }
                _ => {}
            }
        }
        if out.is_empty() {
            return 0.0;
        }
    }
    let n = out.len();
    (0..n).map(|i| out[i][0] * out[(i + 1) % n][1] - out[(i + 1) % n][0] * out[i][1]).sum::<f64>().abs() / 2.0
}

#[test]
fn gears_mesh_at_the_ratio_of_their_teeth_without_overlapping() {
    // pignon de 12 dents mené à 300 tr/min (1800 °/s), roue de 24 dents qui l'engrène : 900 °/s en sens inverse
    let text = "départ scénario \"cuve vide\" grille 130 x 90 maille 2 mm
mécanisme \"train\" rotation 300 tr/min
roue (0.045, 0.09) rayon 3.6 cm dents 12 \"acier\" sur \"train\" nom \"pignon\"
roue (0.153, 0.09) rayon 7.2 cm dents 24 engrène \"pignon\" nom \"roue\"
mesurer toutes les 2 ms : mécanisme \"train\" angle, corps \"pignon\" angle, corps \"roue\" angle, corps \"roue\" rotation
simuler 12 ms
";
    let r = run(text, None);
    let s = &r.sim;
    assert_eq!(s.bodies.len(), 38);
    assert_eq!((s.bodies[0].name.as_str(), s.bodies[12].name.as_str(), s.bodies[13].name.as_str(), s.bodies[37].name.as_str()), ("pignon", "pignon.dent12", "roue", "roue.dent24"));
    let (ca, cp, cr, cw) = (column(&r, "mécanisme train angle (°)"), column(&r, "corps pignon angle (°)"), column(&r, "corps roue angle (°)"), column(&r, "corps roue rotation (°/s)"));
    for w in r.rows.windows(2) {
        let (d_meca, d_roue) = (w[1][ca] - w[0][ca], w[1][cr] - w[0][cr]);
        assert!((w[1][cp] - w[0][cp] - d_meca).abs() < 1e-9 && (d_roue + 0.5 * d_meca).abs() < 1e-9, "{w:?}");
        assert!((w[1][cw] + 900.0).abs() < 1e-9, "{w:?}");
    }
    // sur une dent du pignon (30°) : aucune dent dans une dent d'en face, aucune dans le disque de l'autre
    let m = &s.mechanisms[0];
    let mut worst: f64 = 0.0;
    for step in 0..=60 {
        let th = m.theta + (step as f64 / 60.0) * 30f64.to_radians();
        let mut bodies = s.bodies.clone();
        for (p, (c, a)) in m.pieces.iter().zip(m.body_poses(th)) {
            bodies[p.body].pos = c;
            bodies[p.body].angle = a;
        }
        let v: Vec<Vec<[f64; 2]>> = bodies.iter().map(|b| b.world_vertices()).collect();
        for i in 0..13 {
            for j in 13..38 {
                worst = worst.max(overlap_area(&v[i], &v[j]));
            }
        }
    }
    assert!(worst < 1e-12, "dents qui se chevauchent : {worst} m²");
    assert!(r.sim.state_is_sane());
}

#[test]
fn a_free_wheel_spins_up_as_its_inertia_says_and_a_pendulum_piece_swings_with_its_period() {
    // couple constant de 0.5 N sur un volant et une roue d'acier : ω = Γ t / I
    let text = "départ scénario \"cuve vide\" grille 40 x 40 maille 5 mm
mécanisme \"m\" libre inertie 0.01 couple \"0.5\"
roue (0.1, 0.1) rayon 4 cm \"acier\" sur \"m\" nom \"volant\"
mesurer toutes les 10 ms : mécanisme \"m\" rotation
simuler 0.2 s
";
    let r = run(text, None);
    let b = &r.sim.bodies[0];
    let inertia = 0.01 + b.density(r.sim.reg.solids[b.material].rho) * b.shape.polar_moment();
    let w = r.rows.last().unwrap()[column(&r, "mécanisme m rotation (°/s)")];
    let expect = (0.5 * 0.2 / inertia).to_degrees();
    assert!((w / expect - 1.0).abs() < 5e-3, "{w} °/s pour {expect}");
    // pendule : une bille de 1 cm au bout d'un bras de 10 cm (pièce en formules, sans rotation propre), lâchée à 0.2 rad ; période
    // 2π √(L/g) (1 + θ0²/16) aux petits angles
    let text = "départ scénario \"cuve vide\" grille 40 x 40 maille 5 mm
mécanisme \"p\" libre
pièce disque (0.1, 0.05) rayon 1 cm \"acier\" sur \"p\" position \"0.1 + 0.1*sin(theta + 0.2)\" \"0.15 - 0.1*cos(theta + 0.2)\" nom \"bille\"
mesurer toutes les 2 ms : mécanisme \"p\" rotation, corps \"bille\" x
simuler 1.4 s
";
    let r = run(text, None);
    let cw = column(&r, "mécanisme p rotation (°/s)");
    // instants où la rotation change de signe (extrêmes du balancement)
    let mut zeros = vec![];
    for w in r.rows.windows(2) {
        let (a, b) = (w[0][cw], w[1][cw]);
        if a != 0.0 && (a > 0.0) != (b > 0.0) {
            zeros.push(w[0][0] + (w[1][0] - w[0][0]) * a / (a - b));
        }
    }
    assert!(zeros.len() >= 4, "{zeros:?}");
    let period = 2.0 * (zeros[zeros.len() - 1] - zeros[0]) / (zeros.len() - 1) as f64;
    let expect = 2.0 * std::f64::consts::PI * (0.1f64 / 9.81).sqrt() * (1.0 + 0.04 / 16.0);
    eprintln!("pendule : période {period:.5} s pour {expect:.5} s");
    assert!((period / expect - 1.0).abs() < 1e-2, "{period} s pour {expect} s");
    // la bille reste à 10 cm de l'axe
    let x = r.rows.iter().map(|row| row[column(&r, "corps bille x (m)")]).fold(f64::MIN, f64::max);
    assert!((x - (0.1 + 0.1 * 0.2f64.sin())).abs() < 2e-3, "{x}");
}

#[test]
fn pieces_ride_a_crank_shaft_and_mechanism_lines_report_their_errors() {
    // une poulie sur l'arbre d'un vilebrequin (rapport −0.5 : une courroie croisée) et une crémaillère en formule
    let text = "départ scénario \"cuve vide\" grille 40 x 30 maille 5 mm
vilebrequin (0.06, 0.05) rayon 1 cm bielle 4 cm rotation 300 tr/min nom \"v\"
roue (0.15, 0.05) rayon 2 cm sur \"v\" rapport -0.5 nom \"poulie\"
pièce rect (0.1, 0.12) (0.14, 0.13) \"acier\" sur \"v\" position \"x0 + 0.01*theta\" \"y0\" nom \"crémaillère\"
mesurer toutes les 5 ms : corps \"crémaillère\" x, corps \"poulie\" rotation, vilebrequin \"v\" tours, mécanisme 1 tours
simuler 20 ms
";
    let r = run(text, None);
    let last = r.rows.last().unwrap();
    let turns = last[column(&r, "vilebrequin v tours (tr)")];
    assert!((turns - 0.1).abs() < 1e-9, "{turns}");
    assert_eq!(turns.to_bits(), last[column(&r, "mécanisme 1 tours (tr)")].to_bits());
    assert!((last[column(&r, "corps crémaillère x (m)")] - (0.12 + 0.01 * turns * std::f64::consts::TAU)).abs() < 1e-12);
    assert!((last[column(&r, "corps poulie rotation (°/s)")] + 900.0).abs() < 1e-9);
    assert_eq!(r.sim.mechanisms[0].pieces.len(), 5);
    // lecture : erreurs
    let start = "départ scénario \"cuve vide\" grille 40 x 30 maille 5 mm\nmécanisme \"m\" rotation 60 tr/min\n";
    for (bad, what) in [
        ("roue (0.1, 0.1) rayon 2 cm", "il faut « sur"),
        ("roue (0.1, 0.1) rayon 2 cm sur \"m\" dents 12 pales 4 longueur 1 cm", "dents ou des pales"),
        ("roue (0.1, 0.1) rayon 2 cm sur \"m\" dents 4", "au moins 6 dents"),
        ("roue (0.1, 0.1) rayon 2 cm sur \"m\" nom \"a\"\nroue (0.14, 0.1) rayon 2 cm engrène \"a\" rapport 2", "« rapport » : pour une roue « sur »"),
        ("roue (0.1, 0.1) rayon 2 cm sur \"zz\"", "aucun mécanisme ne s'appelle « zz »"),
        ("roue (0.1, 0.1) rayon 2 cm engrène \"r\"", "aucune roue ne s'appelle « r »"),
        ("pièce disque (0.1, 0.1) rayon 1 cm \"acier\"", "il faut « sur"),
        ("pièce disque (0.1, 0.1) rayon 1 cm sur \"m\" position \"x0 + vitesse\" \"y0\"", "variables : theta"),
        ("mécanisme \"n\" inertie 1", "pour un mécanisme « libre »"),
        ("mesurer toutes les 1 ms : mécanisme \"q\" angle", "aucun mécanisme ne s'appelle « q »"),
    ] {
        let e = parse(&format!("{start}{bad}\n"), None).unwrap_err();
        assert!(e[0].msg.contains(what), "« {bad} » : {e:?}");
    }
    // pose : des roues qui ne se touchent pas, des dents de tailles différentes, des dents trop fines pour la maille
    for (bad, what) in [
        ("roue (0.1, 0.1) rayon 2 cm sur \"m\" nom \"a\"\nroue (0.16, 0.1) rayon 2 cm engrène \"a\"", "ne se touchent pas"),
        ("roue (0.06, 0.08) rayon 4.5 cm dents 6 sur \"m\" nom \"a\"\nroue (0.15, 0.08) rayon 4.5 cm dents 8 engrène \"a\"", "tailles différentes"),
        ("roue (0.06, 0.08) rayon 2 cm dents 12 sur \"m\"", "trop fines pour la maille"),
        ("roue (0.06, 0.08) rayon 4.5 cm dents 6 sur \"m\" nom \"a\"\nroue (0.15, 0.08) rayon 4.5 cm engrène \"a\"", "une roue dentée engrène une roue dentée"),
    ] {
        let p = proto(&format!("{}{bad}\n", start.replace("grille 40 x 30", "grille 60 x 40")));
        let e = initial_state(&p, Path::new(".")).err().unwrap_or_else(|| panic!("« {bad} » aurait dû être refusé"));
        assert!(e.contains(what), "« {bad} » : {e}");
    }
}

// ------------------------------------------------------------------------------------------------- bords ouverts, pas effondré

#[test]
fn air_drawn_in_through_an_open_side_has_the_total_pressure_of_the_outside_and_settles() {
    // un puits tire 1 m/s par le fond d'une cuve ouverte en haut (sans pesanteur) : l'air entre à 1 m/s, sa pression est celle du
    // dehors moins ½ ρ v² (Bernoulli depuis le repos), dans toute la cuve
    let r = run(
        "départ scénario \"Cuve vide\" grille 20 x 20 maille 1 cm
gravité (0, 0)
puits rect (0, 0) (0.2, 0.01) 1 m/s
mesurer toutes les 50 ms : p en (0.1, 0.195), vy en (0.1, 0.195), p en (0.05, 0.1)
simuler 0.5 s
",
        None,
    );
    let last = r.rows.last().unwrap();
    let (p_top, v_top, p_mid) = (last[column(&r, "p en (0.1, 0.195) (Pa)")], last[column(&r, "vy en (0.1, 0.195) (m/s)")], last[column(&r, "p en (0.05, 0.1) (Pa)")]);
    let expect = 101325.0 - 0.5 * r.sim.ambient_density(101325.0) * v_top * v_top;
    assert!((v_top + 1.0).abs() < 1e-6, "{v_top}");
    assert!((p_top - expect).abs() < 1e-3 && (p_mid - p_top).abs() < 1e-6, "p {p_top} (milieu {p_mid}) pour {expect}");
    // derrière un obstacle, l'écoulement s'établit ; avec la pression statique du dehors, le filet le plus rapide recevait plus
    // d'énergie que ses voisins et accélérait sans fin (vitesse la plus grande de 3.4 à 4.7 m/s en 2 s ; sous un puits fort, une
    // face du bord à 1000 m/s)
    let r = run(
        "départ scénario \"Cuve vide\" grille 30 x 30 maille 1 cm
puits rect (0, 0) (0.3, 0.02) 2 m/s
solide rect (0.1, 0.12) (0.2, 0.15) \"acier\"
mesurer toutes les 0.5 s : max vitesse dans partout
simuler 1.5 s
",
        None,
    );
    let v: Vec<f64> = r.rows.iter().map(|row| row[column(&r, "max vitesse partout (m/s)")]).collect();
    eprintln!("vitesse la plus grande derrière l'obstacle : {v:?}");
    assert!(v.len() == 4 && v[3] < 4.0 && (v[3] / v[1] - 1.0).abs() < 1e-3, "{v:?}");
}

#[test]
fn a_collapsing_time_step_stops_the_run_with_its_reason() {
    // une vitesse qui monte vers la limite (ici abaissée à 0.3 m/s : de l'eau qui tombe) : les pas acceptés raccourcissaient sans fin,
    // sans état invalide, et le temps n'avançait plus
    let p = proto(
        "départ scénario \"Cuve vide\" grille 10 x 20 maille 1 cm
remplir rect (0.03, 0.12) (0.07, 0.18) avec \"eau\" à 20 °C
simuler 1 s
",
    );
    let (mut sim, _, _) = initial_state(&p, Path::new(".")).unwrap();
    sim.speed_limit = 0.3;
    let mut steps = 0;
    while !sim.diverged && steps < 20_000 {
        sim.step();
        steps += 1;
    }
    assert!(sim.diverged && sim.last_dt < super::mp_step::DT_COLLAPSE, "{steps} pas, dt {:e}, t {}", sim.last_dt, sim.time);
    assert!(sim.time < 0.5 && steps < 20_000, "{steps} pas, t {}", sim.time);
    // le protocole s'arrête avec la raison
    let mut r = Runner::new(p, Path::new("."), None, Some(false)).unwrap();
    r.sim.speed_limit = 0.3;
    let e = run_until_failure(&mut r).expect("le pas effondré aurait dû arrêter l'expérience");
    assert!(e.contains("le pas de temps s'effondre") && e.contains("une vitesse s'emballe"), "{e}");
}

#[test]
fn a_sponge_layer_reads_its_options_and_ramps_its_rate_up_from_its_entrance() {
    use super::mp_cells::MpEffect;
    let p = proto("départ scénario \"cuve vide\"\néponge partout\néponge rect (0.1, 0) (0.2, 0.1) temps 50 ms vers (0.1, 0) m/s uniforme\n");
    let acts: Vec<&Action> = p.steps.iter().filter_map(|(s, _)| if let Step::Do(a) = s { Some(a) } else { None }).collect();
    assert!(matches!(acts[0], Action::Sponge { tau, target, uniform: false, .. } if *tau == 0.1 && *target == [0.0, 0.0]), "{:?}", acts[0]);
    assert!(
        matches!(acts[1], Action::Sponge { tau, target, uniform: true, .. } if (*tau - 0.05).abs() < 1e-15 && *target == [0.1, 0.0]),
        "{:?}",
        acts[1]
    );
    for (bad, want) in [("éponge partout temps 0 s", "positif"), ("éponge partout épaisse", "inconnue après « éponge »")] {
        let e = errors_in(&format!("départ scénario \"cuve vide\"\n{bad}\n"), Path::new("."));
        let e = e.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\n");
        assert!(e.contains(want), "{bad} : {e}");
    }
    // bande de 10 mailles le long du bord droit : l'entrée est sa colonne de gauche, le taux monte en ((d + 1) / 10)² jusqu'à 1/τ
    // contre le bord ; un solide dans la zone est laissé, ses voisines ne sont pas une entrée
    let text = "départ scénario \"cuve vide\" grille 40 x 20 maille 1 cm
solide rect (0.39, 0.1) (0.4, 0.11) \"acier\"
éponge rect (0.3, 0) (0.4, 0.2) temps 0.1 s
simuler 1 ms
";
    let r = run(text, None);
    let log = r.log.join("\n");
    assert!(log.contains("éponge rect (0.3, 0) (0.4, 0.2) temps 0.1 s — 199 mailles"), "{log}");
    let sim = &r.sim;
    let rate = |i: usize, j: usize| match sim.special[sim.idx(i, j)] {
        Some(MpEffect::Sponge { rate, ux, uy }) if ux == 0.0 && uy == 0.0 => rate,
        e => panic!("maille ({i}, {j}) : {e:?}"),
    };
    for j in [0, 9, 10, 11, 19] {
        for k in (0..10).filter(|&k| (k, j) != (9, 10)) {
            let x = (k + 1) as f64 / 10.0;
            assert!((rate(30 + k, j) - 10.0 * x * x).abs() < 1e-12, "({}, {j}) : {} pour {}", 30 + k, rate(30 + k, j), 10.0 * x * x);
        }
    }
    assert!(sim.is_solid(sim.idx(39, 10)) && sim.special[sim.idx(39, 10)].is_none() && sim.special[sim.idx(29, 5)].is_none());
    // zone sans entrée (tout le fluide) : uniforme
    let (sim, _, _) = initial_state(&proto("départ scénario \"cuve vide\" grille 10 x 10 maille 1 cm\néponge partout temps 0.5 s\n"), Path::new(".")).unwrap();
    assert!(sim.special.iter().all(|e| *e == Some(MpEffect::Sponge { rate: 2.0, ux: 0.0, uy: 0.0 })));
}

/// tourbillon de Taylor–Green dans une boîte d'eau fermée, sans gravité, avec ou sans une éponge uniforme : (temps, vitesse max)
fn sponge_vortex(sponge: &str, gpu: bool) -> Option<Vec<(f64, f64)>> {
    let text = format!(
        "départ scénario \"cuve vide\" grille 20 x 20 maille 5 mm
gravité (0, 0)
bord haut mur
remplir partout avec \"eau\" à 20 °C
champ vx formule \"0.01*sin(pi*x/0.1)*cos(pi*y/0.1)\"
champ vy formule \"-0.01*cos(pi*x/0.1)*sin(pi*y/0.1)\"
{sponge}
pas max 1 ms
mesurer toutes les 20 ms : max vitesse dans partout comme \"v\"
simuler 0.2 s
"
    );
    if gpu {
        let probe = build_scenario(MpScenario::DamBreak, 40, 30, 0.01, 9.81);
        super::mp_gpu_tests::gpu_or_skip(&probe)?;
    }
    let mut r = Runner::new(proto(&text), Path::new("."), None, Some(gpu)).unwrap();
    assert_eq!(r.gpu.is_some(), gpu, "{}", r.log.join("\n"));
    run_to_end(&mut r);
    let k = column(&r, "v (m/s)");
    Some(r.rows.iter().map(|row| (row[0], row[k])).collect())
}

#[test]
fn a_uniform_sponge_damps_the_flow_as_exp_minus_t_over_tau() {
    // l'éponge (τ = 0.1 s) amortit toutes les vitesses d'un même facteur exp(−t/τ) — rapporté au même tourbillon sans éponge, que le
    // schéma amortit un peu de lui-même ; le pas de 1 ms (implicite) donne 1 % de plus au bout de 0.2 s
    for gpu in [false, true] {
        let (Some(free), Some(damped)) = (sponge_vortex("", gpu), sponge_vortex("éponge partout temps 0.1 s", gpu)) else {
            return;
        };
        let what = if gpu { "GPU" } else { "CPU" };
        assert_eq!(free.len(), damped.len());
        for (f, d) in free.iter().zip(&damped).skip(1) {
            let got = (d.1 / damped[0].1) / (f.1 / free[0].1);
            let want = (-f.0 / 0.1).exp();
            eprintln!("{what} : t = {:.2} s, rapport {got:.4} pour exp(−t/τ) = {want:.4}", f.0);
            assert!((got / want - 1.0).abs() < 0.03, "{what} : t = {} s, vitesse ramenée à {got} au lieu de {want}", f.0);
        }
    }
}

/// gaine d'air de 40 × 4 mailles de 1 cm, sans gravité, ouverte à gauche sur 1 atm, ventilateur de 2 cm (2 m/s à débit libre, 20 Pa à
/// débit nul) à 10 cm de l'entrée, bord droit `right` : (vitesse de l'air, saut de pression à travers le ventilateur, masse volumique)
/// à 2 s
fn fan_duct(right: &str, gpu: bool) -> Option<(f64, f64, f64)> {
    let text = format!(
        "départ scénario \"cuve vide\" grille 40 x 4 maille 1 cm gravité 0
bord gauche ouvert
bord droite {right}
bord haut mur
bord bas mur
ventilateur rect (0.1, 0) (0.12, 0.04) (2, 0) m/s pression 20 Pa
mesurer toutes les 0.5 s : vx en (0.2, 0.015) comme \"u\", p en (0.085, 0.015) comme \"amont\", p en (0.135, 0.015) comme \"aval\", rho en (0.2, 0.015) comme \"rho\"
simuler 2 s
"
    );
    if gpu {
        let probe = build_scenario(MpScenario::DamBreak, 40, 30, 0.01, 9.81);
        super::mp_gpu_tests::gpu_or_skip(&probe)?;
    }
    let mut r = Runner::new(proto(&text), Path::new("."), None, Some(gpu)).unwrap();
    assert_eq!(r.gpu.is_some(), gpu, "{}", r.log.join("\n"));
    run_to_end(&mut r);
    let last = r.rows.last().unwrap();
    let c = |name: &str| last[column(&r, name)];
    Some((c("u (m/s)"), c("aval (Pa)") - c("amont (Pa)"), c("rho (kg/m³)")))
}

#[test]
fn a_fan_sets_its_pressure_jump_on_its_curve_and_the_flow_follows_the_circuit() {
    // ventilateur Δp = Δp₀ (1 − u/U), Δp₀ = 20 Pa, U = 2 m/s. Gaine ouverte aux deux bouts : l'air entre à la pression totale du
    // dehors (sa pression y vaut 1 atm − ½ ρ u²) et sort à la pression du bord droit, p_b au-dessus de 1 atm ; le ventilateur
    // fournit p_b + ½ ρ u², d'où le point de fonctionnement ½ ρ u² + Δp₀ u/U = Δp₀ − p_b : u = 1.804 m/s sans contre-pression,
    // 0.946 contre +10 Pa, 2.595 avec −10 Pa (au-delà du débit libre : le saut devient négatif) ; aval fermé : débit nul, saut Δp₀.
    // À 1e-4 près en vitesse, 0.01 Pa en saut, CPU et GPU (f32 : 0.02 Pa)
    for gpu in [false, true] {
        let what = if gpu { "GPU" } else { "CPU" };
        for (right, back) in [("ouvert", 0.0), ("ouvert 101335 Pa", 10.0), ("ouvert 101315 Pa", -10.0), ("mur", f64::NAN)] {
            let Some((u, jump, rho)) = fan_duct(right, gpu) else {
                return;
            };
            let curve = 20.0 * (1.0 - u / 2.0);
            let tol = if gpu { 0.02 } else { 0.01 };
            eprintln!("{what}, bord droit {right} : u = {u:.5} m/s, saut {jump:.4} Pa (courbe {curve:.4})");
            assert!((jump - curve).abs() < tol, "{what}, {right} : saut {jump} Pa pour {curve} sur la courbe");
            if back.is_nan() {
                assert!(u.abs() < 1e-4 && (jump - 20.0).abs() < tol, "{what}, aval fermé : u = {u}, saut {jump}");
            } else {
                let (a, b, c) = (0.5 * rho, 20.0 / 2.0, -(20.0 - back));
                let want = (-b + (b * b - 4.0 * a * c).sqrt()) / (2.0 * a);
                assert!((u / want - 1.0).abs() < 1e-4, "{what}, {right} : u = {u} m/s pour {want}");
            }
        }
    }
}

#[test]
fn a_fan_reads_its_curve_and_bounds_the_step_by_its_rate() {
    // taux σ = Δp₀ / (ρ L U) : 20 Pa sur 2 cm d'air à 2 m/s ; le pas est borné à 1/σ ; (0, 0) retire le ventilateur
    let text = "départ scénario \"cuve vide\" grille 20 x 4 maille 1 cm\nventilateur rect (0.1, 0) (0.12, 0.04) (2, 0) m/s pression 20 Pa\n";
    let (sim, _, _) = initial_state(&proto(text), Path::new(".")).unwrap();
    let fans: Vec<f64> = sim.special.iter().filter_map(|s| if let Some(super::mp_cells::MpEffect::Fan { rate, .. }) = s { Some(*rate) } else { None }).collect();
    // (masse volumique moyenne des mailles du ventilateur : l'air y est hydrostatique)
    let rho = (0..4).map(|j| sim.rho_mix[sim.idx(10, j)] + sim.rho_mix[sim.idx(11, j)]).sum::<f64>() / 8.0;
    let want = 20.0 / (rho * 0.02 * 2.0);
    assert!(fans.len() == 8 && fans.iter().all(|r| (r / want - 1.0).abs() < 1e-12), "{fans:?} pour {want}");
    assert!((sim.fan_dt_bound() * want - 1.0).abs() < 1e-12);
    let (sim, _, _) = initial_state(&proto(&format!("{text}ventilateur partout (0, 0)\n")), Path::new(".")).unwrap();
    assert!(sim.special.iter().all(|s| s.is_none()) && sim.fan_dt_bound() == f64::INFINITY);
    for (bad, what) in [
        ("ventilateur partout (2, 0) m/s", "il faut « ventilateur <zone> (vx, vy) pression <Δp₀> »"),
        ("ventilateur partout (2, 0) m/s pression 0 Pa", "positif"),
    ] {
        let e = parse_all(&format!("départ scénario \"cuve vide\"\n{bad}\n")).unwrap_err();
        assert!(e[0].msg.contains(what), "{bad} : {e:?}");
    }
}

/// pressions des évents posés (maille, pression)
fn vent_cells(sim: &MultiphaseSim) -> Vec<(usize, f64)> {
    use super::mp_cells::MpEffect;
    (0..sim.nx * sim.ny).filter_map(|c| if let Some(MpEffect::Vent { p }) = sim.special[c] { Some((c, p)) } else { None }).collect()
}

#[test]
fn a_vent_takes_the_outside_pressure_at_its_height_or_its_own() {
    // sans pression : celle du dehors à la hauteur de chaque maille, comme le long d'un bord ouvert (1 atm au haut du domaine,
    // l'hydrostatique de l'air en dessous) — celle de l'air intérieur au repos ; avec p : p au centre de la maille la plus haute de
    // la zone, l'hydrostatique de l'air en dessous ; « retiré » le retire
    let base = "départ scénario \"cuve vide\" grille 10 x 20 maille 1 cm gravité 9.81\nbord haut mur\n";
    let (sim, _, _) = initial_state(&proto(&format!("{base}évent rect (0, 0) (0.01, 0.2)\n")), Path::new(".")).unwrap();
    let vents = vent_cells(&sim);
    assert_eq!(vents.len(), 20);
    let (rho, drho) = (sim.ambient_density(101325.0), sim.ambient_compressibility(101325.0));
    for &(c, p) in &vents {
        let y = (c / sim.nx) as f64 * 0.01 + 0.005;
        assert_eq!(p, sim.open_face_pressure(101325.0, rho, drho, 0.005, y));
        assert!((p - sim.p[c]).abs() < 1e-6, "à y = {y} : évent à {p} Pa, air intérieur à {} Pa", sim.p[c]);
    }
    let (sim, _, _) = initial_state(&proto(&format!("{base}évent rect (0, 0) (0.01, 0.2) 1 bar\n")), Path::new(".")).unwrap();
    let vents = vent_cells(&sim);
    let (top, bottom) = (vents.iter().find(|v| v.0 / sim.nx == 19).unwrap().1, vents.iter().find(|v| v.0 / sim.nx == 0).unwrap().1);
    let want = 1e5 + sim.ambient_density(1e5) * 9.81 * 0.19;
    // (2e-5 Pa de plus : la compressibilité de l'air, que la colonne prend au second ordre)
    assert!(top == 1e5 && (bottom - want).abs() < 1e-4, "haut {top} Pa, bas {bottom} Pa pour {want}");
    let (sim, _, _) = initial_state(&proto(&format!("{base}évent partout\névent rect (0, 0) (0.05, 0.2) retiré\n")), Path::new(".")).unwrap();
    assert_eq!(vent_cells(&sim).len(), 100);
    for (bad, what) in [("évent partout 0 Pa", "positive"), ("évent partout 3 m/s", "pression")] {
        let e = parse_all(&format!("{base}{bad}\n")).unwrap_err();
        assert!(e[0].msg.contains(what), "{bad} : {e:?}");
    }
}

/// déroulement d'un protocole sur CPU ou GPU (None : pas de GPU)
fn vent_run(text: &str, gpu: bool) -> Option<Runner> {
    if gpu {
        let probe = build_scenario(MpScenario::DamBreak, 40, 30, 0.01, 9.81);
        super::mp_gpu_tests::gpu_or_skip(&probe)?;
    }
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(gpu)).unwrap();
    assert_eq!(r.gpu.is_some(), gpu, "{}", r.log.join("\n"));
    run_to_end(&mut r);
    Some(r)
}

#[test]
fn vents_at_both_ends_of_a_duct_pass_the_flow_of_open_ends() {
    // la gaine du ventilateur (Δp = 20 Pa (1 − u/2 m/s)), fermée aux deux bouts par des murs, avec un évent dans la colonne de
    // mailles de chaque bout : comme avec deux bords ouverts, l'air entre à la pression totale du dehors, sa pression y vaut
    // 1 atm − ½ ρ u², et sort à 1 atm, d'où ½ ρ u² + 10 u = 20 : u = 1.804 m/s. À 1e-3 près, la pression d'entrée à 1 %
    // (l'advection de la quantité de mouvement ne touche pas les faces d'un évent : sinon 1.25 ½ ρ u² à l'entrée, u = 1.765)
    let text = "départ scénario \"cuve vide\" grille 40 x 4 maille 1 cm gravité 0
bord haut mur
bord bas mur
évent rect (0, 0) (0.01, 0.04)
évent rect (0.39, 0) (0.4, 0.04)
ventilateur rect (0.1, 0) (0.12, 0.04) (2, 0) m/s pression 20 Pa
mesurer toutes les 0.5 s : vx en (0.2, 0.015) comme \"u\", p en (0.05, 0.015) comme \"entrée\", rho en (0.05, 0.015) comme \"rho\"
simuler 2 s
";
    for gpu in [false, true] {
        let what = if gpu { "GPU" } else { "CPU" };
        let Some(r) = vent_run(text, gpu) else {
            return;
        };
        let last = r.rows.last().unwrap();
        let (u, p_in, rho) = (last[column(&r, "u (m/s)")], last[column(&r, "entrée (Pa)")] - 101325.0, last[column(&r, "rho (kg/m³)")]);
        let want = (-10.0 + (100.0 + 4.0 * 0.5 * rho * 20.0f64).sqrt()) / rho;
        eprintln!("{what} : u = {u:.5} m/s pour {want:.5}, pression d'entrée {p_in:.4} Pa pour {:.4}", -0.5 * rho * u * u);
        assert!((u / want - 1.0).abs() < 1e-3, "{what} : u = {u} m/s pour {want}");
        assert!((p_in / (-0.5 * rho * u * u) - 1.0).abs() < 0.01, "{what} : entrée à {p_in} Pa");
    }
}

#[test]
fn air_and_water_at_rest_stay_at_rest_under_vents_at_several_heights() {
    // eau au fond d'une cuve fermée, évents dans l'air à trois hauteurs (bord gauche, coin du haut, au-dessus de l'eau) : à la
    // pression du dehors à leur hauteur, ils ne font souffler aucun courant (CPU : moins de 1e-6 m/s ; GPU, f32 : le bruit des
    // arrondis, 2e-4 m/s sans évent)
    let text = "départ scénario \"cuve vide\" grille 20 x 40 maille 1 cm gravité 9.81
bord haut mur
remplir rect (0, 0) (0.2, 0.2) avec \"eau\"
évent rect (0, 0.3) (0.01, 0.32)
évent rect (0.15, 0.39) (0.2, 0.4)
évent rect (0.08, 0.22) (0.12, 0.23)
mesurer toutes les 0.5 s : max vitesse dans partout comme \"v\"
simuler 1 s
";
    for gpu in [false, true] {
        let Some(r) = vent_run(text, gpu) else {
            return;
        };
        let v = r.rows.iter().map(|row| row[column(&r, "v (m/s)")]).fold(0.0, f64::max);
        let tol = if gpu { 1e-3 } else { 1e-6 };
        eprintln!("{} : vitesse max {v:.3e} m/s", if gpu { "GPU" } else { "CPU" });
        assert!(v < tol, "vitesse max {v} m/s");
    }
}

#[test]
fn a_chimney_draws_as_much_as_its_draft() {
    // colonne de 12 × 60 cm fermée, évents en bas (prise d'air) et en haut (sortie), air chauffé à 400 K dans le bas : le tirage,
    // g ∫ (ρ_a − ρ) dz entre les deux évents, paie la pression dynamique de l'entrée, ½ ρ_a u_e², et l'accélération de l'air
    // qui se dilate en chauffant, ρ_a u_e (u_s − u_e) (l'air chaud sort en jet, sa pression d'arrivée perdue). Établi après 3 s :
    // 0.6217 Pa de tirage pour 0.6197 Pa ; bilan à 1 % près, CPU et GPU
    let text = "départ scénario \"cuve vide\" grille 12 x 60 maille 1 cm gravité 9.81
bord haut mur
évent rect (0, 0) (0.12, 0.01)
évent rect (0, 0.59) (0.12, 0.6)
chauffer rect (0, 0.02) (0.12, 0.12) à 400 K
mesurer toutes les 0.5 s : masse \"air\" dans rect (0, 0.01) (0.12, 0.59) comme \"M\", débit à travers ligne (0, 0.01) (0.12, 0.01) comme \"Qe\", débit à travers ligne (0, 0.59) (0.12, 0.59) comme \"Qs\"
simuler 3.5 s
";
    for gpu in [false, true] {
        let Some(r) = vent_run(text, gpu) else {
            return;
        };
        let (m, qe, qs) = (column(&r, "M (kg/m)"), column(&r, "Qe (m²/s)"), column(&r, "Qs (m²/s)"));
        // masse volumique ambiante : celle de la colonne au départ, au repos
        let rho_a = r.rows[0][m] / (0.12 * 0.58);
        let last = r.rows.last().unwrap();
        let draft = 9.81 * (rho_a * 0.58 - last[m] / 0.12);
        let (ue, us) = (last[qe] / 0.12, last[qs] / 0.12);
        let paid = 0.5 * rho_a * ue * ue + rho_a * ue * (us - ue);
        eprintln!("{} : tirage {draft:.4} Pa, u entrée {ue:.4} m/s, sortie {us:.4} m/s : {paid:.4} Pa", if gpu { "GPU" } else { "CPU" });
        assert!(ue > 0.8 && us > ue, "pas de tirage : {ue} m/s, {us} m/s");
        assert!((paid / draft - 1.0).abs() < 0.01, "tirage {draft} Pa, payé {paid} Pa");
    }
}

#[test]
fn a_fluid_heater_gives_its_power_to_the_fluid() {
    // 10 cm d'eau sous l'air, cuve ouverte, chauffe-fluide de 1 MW/m³ dans toute l'eau : elle chauffe à P / (ρ c_p) = 0.239 K/s
    // (à pression constante), CPU et GPU ; l'énergie apportée est P × aire × durée
    let text = "départ scénario \"cuve vide\" grille 20 x 20 maille 1 cm gravité 9.81
remplir rect (0, 0) (0.2, 0.1) avec \"eau\" à 20 °C
chauffer rect (0, 0) (0.2, 0.1) à 1 MW/m3
mesurer toutes les 0.5 s : moyenne T dans rect (0, 0) (0.2, 0.1) comme \"T\", rho en (0.1, 0.05) comme \"rho\"
simuler 2 s
";
    for gpu in [false, true] {
        let Some(r) = vent_run(text, gpu) else {
            return;
        };
        let (t, rho) = (column(&r, "T (K)"), column(&r, "rho (kg/m³)"));
        let rate = (r.rows.last().unwrap()[t] - r.rows[0][t]) / 2.0;
        let cp = r.sim.reg.phases.iter().find(|p| p.name == "eau").unwrap().cp;
        let want = 1e6 / (r.rows[0][rho] * cp);
        eprintln!("{} : l'eau chauffe de {rate:.5} K/s pour {want:.5}", if gpu { "GPU" } else { "CPU" });
        assert!((rate / want - 1.0).abs() < 2e-3, "{rate} K/s pour {want}");
        if !gpu {
            let e = r.sim.energy_input;
            assert!((e / (1e6 * 0.02 * 2.0) - 1.0).abs() < 1e-9, "énergie apportée {e} J/m");
        }
    }
    // 0 W/m³ le retire ; ni « refroidir », ni durée, ni puissance négative
    let base = "départ scénario \"cuve vide\" grille 10 x 10 maille 1 cm\n";
    let (sim, _, _) = initial_state(&proto(&format!("{base}chauffer partout à 5 kW/m3\n")), Path::new(".")).unwrap();
    assert!(sim.special.iter().all(|s| matches!(s, Some(super::mp_cells::MpEffect::FluidHeater { w }) if *w == 5000.0)));
    let (sim, _, _) = initial_state(&proto(&format!("{base}chauffer partout à 5 kW/m3\nchauffer rect (0, 0) (0.05, 0.1) à 0 W/m3\n")), Path::new(".")).unwrap();
    assert_eq!(sim.special.iter().filter(|s| s.is_some()).count(), 50);
    for (bad, what) in [
        ("refroidir partout à 5 W/m3", "refroidir"),
        ("chauffer partout à 5 W/m3 pendant 1 s", "à 0 W/m3"),
        ("chauffer partout à -5 W/m3", "positive"),
    ] {
        let e = parse_all(&format!("{base}{bad}\n")).unwrap_err();
        assert!(e[0].msg.contains(what), "{bad} : {e:?}");
    }
}

/// Couche d'air de H = 2 cm (20 mailles), chauffée par le fond à flux imposé (chauffe-fluide dans la rangée du bas, fond adhérent),
/// sous une plaque d'acier isotherme adhérente à 20 °C, côtés glissants, 5 cm de large : Ra = g β q H⁴ / (k ν κ) (propriétés de
/// l'air à 20 °C). Départ : le profil de conduction, plus 1 % de ΔT en un rouleau double (a = 2π H / 2.5 cm ≈ 2.5). Taux de
/// croissance σ (1/s) de la vitesse maximale entre 10 et 30 s.
fn heated_layer_growth(ra: f64, gpu: bool) -> Option<f64> {
    let (k, h): (f64, f64) = (0.0257, 0.02);
    let rho = 101325.0 / (287.05 * 293.15);
    let (nu, kappa, gb) = (1.81e-5 / rho, k / (rho * 1006.0), 9.81 / 293.15);
    let q = ra * nu * kappa * k / (gb * h.powi(4));
    let dt = q * h / k;
    let text = format!(
        "départ scénario \"cuve vide\" grille 50 x 22 maille 1 mm gravité 9.81
bord haut mur
bord bas mur adhérent
solide rect (0, 0.02) (0.05, 0.022) \"acier\" isotherme à 293.15 K adhérent
champ T formule \"293.15 + {dt}*(0.02 - y)/0.02 + {}*cos(2*pi*x/0.05)*sin(pi*y/0.02)\" dans rect (0, 0) (0.05, 0.02)
chauffer rect (0, 0) (0.05, 0.001) à {} W/m3
mesurer toutes les 0.5 s : max vitesse dans partout comme \"v\"
simuler 30 s
",
        0.01 * dt,
        q / 0.001
    );
    let r = vent_run(&text, gpu)?;
    let v = column(&r, "v (m/s)");
    let pts: Vec<(f64, f64)> = r.rows.iter().filter(|row| row[0] >= 10.0 - 1e-9 && row[v] > 0.0).map(|row| (row[0], row[v].ln())).collect();
    let n = pts.len() as f64;
    let (mt, ml) = (pts.iter().map(|p| p.0).sum::<f64>() / n, pts.iter().map(|p| p.1).sum::<f64>() / n);
    Some(pts.iter().map(|p| (p.0 - mt) * (p.1 - ml)).sum::<f64>() / pts.iter().map(|p| (p.0 - mt).powi(2)).sum::<f64>())
}

#[test]
fn a_layer_heated_from_below_at_a_fixed_flux_turns_over_at_the_critical_rayleigh_number() {
    // Rayleigh–Bénard à flux imposé par le fond, température imposée en haut, parois adhérentes : seuil Ra_c = 1295.8 (Sparrow,
    // Goldstein & Jonsson 1964, a_c = 2.55). Une perturbation s'éteint à Ra = 1200 et croît à 1400 ; le zéro du taux de croissance,
    // interpolé, tombe à 1301.3 (GPU : 1301.5) : à 1 % près
    for gpu in [false, true] {
        let Some(lo) = heated_layer_growth(1200.0, gpu) else {
            return;
        };
        let hi = heated_layer_growth(1400.0, gpu).unwrap();
        let ra_c = 1200.0 + 200.0 * (-lo) / (hi - lo);
        eprintln!("{} : σ = {lo:+.4} /s à Ra = 1200, {hi:+.4} /s à 1400 : Ra_c ≈ {ra_c:.1} (1295.8)", if gpu { "GPU" } else { "CPU" });
        assert!(lo < 0.0 && hi > 0.0, "σ {lo} et {hi}");
        assert!((ra_c / 1295.8 - 1.0).abs() < 0.01, "Ra_c = {ra_c}");
    }
}

/// bassin de 1.2 m, 10 cm d'eau : (temps, eau au-dessus de 10 cm entre 0.3 et 0.4 m) après une bosse d'eau lâchée contre le bord gauche
fn sponge_basin(sponge: &str, hump: bool) -> Vec<(f64, f64, f64)> {
    let text = format!(
        "départ scénario \"Cuve vide\" grille 120 x 25 maille 1 cm
remplir rect (0, 0) (1.2, 0.1) avec \"eau\" à 20 °C
{}
{sponge}
mesurer toutes les 20 ms : masse \"eau\" dans rect (0.3, 0.1) (0.4, 0.25) comme \"sonde\", max vitesse dans partout comme \"v\"
simuler {}
",
        if hump { "remplir rect (0, 0.1) (0.15, 0.13) avec \"eau\" à 20 °C" } else { "" },
        if hump { "3 s" } else { "0.5 s" }
    );
    let r = run(&text, None);
    let (k, v) = (column(&r, "sonde (kg/m)"), column(&r, "v (m/s)"));
    r.rows.iter().map(|row| (row[0], row[k], row[v])).collect()
}

#[test]
fn a_sponge_leaves_water_at_rest_alone_and_absorbs_the_waves_that_reach_it() {
    let sponge = "éponge rect (0.7, 0) (1.2, 0.25) temps 0.1 s";
    // au repos : l'éponge n'amortit que la vitesse, l'équilibre hydrostatique reste tel quel — à quelques 1e-8 m/s près (1e-11 sans
    // éponge ; ce reste croît un peu avec le taux, 3e-9 m/s à τ = 1 s, 5e-8 à 0.01 s, et ne grandit pas avec le temps)
    let (still, still_sp) = (sponge_basin("", false), sponge_basin(sponge, false));
    let vmax = |r: &[(f64, f64, f64)]| r.iter().map(|x| x.2).fold(0.0, f64::max);
    eprintln!("eau au repos : vitesse max {:.3e} m/s sans éponge, {:.3e} avec", vmax(&still), vmax(&still_sp));
    assert!(vmax(&still_sp) < 1e-6 && vmax(&still) < 1e-6, "eau au repos : {} m/s avec l'éponge, {} sans", vmax(&still_sp), vmax(&still));
    // une bosse d'eau lâchée au bord gauche : ses vagues courent vers la droite ; contre un mur elles reviennent, dans l'éponge
    // (0.5 m, la moitié de la longueur d'onde des plus longues) elles s'amortissent — l'eau qui oscille à la sonde après leur
    // retour (de 1.5 à 3 s) : écart-type 0.36 kg/m avec un mur, 0.13 avec l'éponge (0.06 dans un bassin trois fois plus long)
    let spread = |r: &[(f64, f64, f64)]| {
        let s: Vec<f64> = r.iter().filter(|x| x.0 >= 1.5).map(|x| x.1).collect();
        let m = s.iter().sum::<f64>() / s.len() as f64;
        (s.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / s.len() as f64).sqrt()
    };
    let (wall, sp) = (spread(&sponge_basin("", true)), spread(&sponge_basin(sponge, true)));
    eprintln!("vagues réfléchies à la sonde : écart-type {wall:.3} kg/m contre un mur, {sp:.3} avec l'éponge");
    assert!(sp < 0.5 * wall, "l'éponge réfléchit les vagues : {sp} contre {wall} pour un mur");
}

/// vitesses des faces u de la colonne x = i dx (rangées j = 0..ny), et des faces v de la rangée y = j dx (colonnes i = 0..nx)
fn u_column(s: &MultiphaseSim, i: usize) -> Vec<f64> {
    (0..s.ny).map(|j| s.u[s.uidx(i, j)]).collect()
}
fn v_row(s: &MultiphaseSim, j: usize) -> Vec<f64> {
    (0..s.nx).map(|i| s.v[s.vidx(i, j)]).collect()
}

/// extremum d'une suite de valeurs régulièrement espacées, affiné par la parabole des trois valeurs qui l'entourent : (rang, valeur)
fn parabolic_peak(v: &[f64], min: bool) -> (f64, f64) {
    let k = (0..v.len()).min_by(|&a, &b| if min { v[a].total_cmp(&v[b]) } else { v[b].total_cmp(&v[a]) }).unwrap();
    if k == 0 || k + 1 == v.len() {
        return (k as f64, v[k]);
    }
    let (a, b, c) = (v[k - 1], v[k], v[k + 1]);
    let den = a - 2.0 * b + c;
    if den == 0.0 {
        return (k as f64, b);
    }
    let d = 0.5 * (a - c) / den;
    (k as f64 + d, b - 0.25 * (a - c) * d)
}

#[test]
fn walls_can_be_made_adhering_or_moving_along_their_side() {
    let p = proto("départ scénario \"cuve vide\"\nbord bas mur adhérent\nbord haut mur mobile (0.1, 0) m/s\nbord gauche paroi mobile (0, -0.2) m/s\nbord droite mur\n");
    let acts: Vec<&Action> = p.steps.iter().filter_map(|(s, _)| if let Step::Do(a) = s { Some(a) } else { None }).collect();
    assert!(matches!(acts[0], Action::Boundary { side: 2, spec: BoundarySpec::NoSlip { v } } if *v == 0.0), "{:?}", acts[0]);
    assert!(matches!(acts[1], Action::Boundary { side: 3, spec: BoundarySpec::NoSlip { v } } if *v == 0.1), "{:?}", acts[1]);
    assert!(matches!(acts[2], Action::Boundary { side: 0, spec: BoundarySpec::NoSlip { v } } if *v == -0.2), "{:?}", acts[2]);
    assert!(matches!(acts[3], Action::Boundary { side: 1, spec: BoundarySpec::Wall }), "{:?}", acts[3]);
    // une paroi mobile glisse le long de son bord
    let e = errors_in("départ scénario \"cuve vide\"\nbord haut mur mobile (0, 0.1) m/s\n", Path::new("."));
    let e = e.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\n");
    assert!(e.contains("vitesse normale est nulle"), "{e}");
    // posée, puis rendue au glissement libre par un autre bord ; un bord ouvert n'adhère pas
    let r = run("départ scénario \"cuve vide\" grille 10 x 10 maille 1 cm\nbord bas mur adhérent\nbord haut mur mobile (0.1, 0) m/s\nbord gauche mur mobile (0, 0.3) m/s\nsimuler 1 ms\nbord gauche ouvert\nsimuler 1 ms\n", None);
    let log = r.log.join("\n");
    assert!(log.contains("bord bas : mur adhérent") && log.contains("bord haut : mur mobile à 0.1 m/s"), "{log}");
    assert_eq!(r.sim.no_slip, [None, None, Some(0.0), Some(0.1)]);
    assert_eq!([r.sim.wall_slide(0), r.sim.wall_slide(2), r.sim.wall_slide(3)], [None, Some(0.0), Some(0.1)]);
}

#[test]
fn a_moving_lid_drags_the_fluid_of_a_closed_channel_into_the_exact_profile() {
    // canal fermé de 5 cm × 1 cm plein d'air, fond adhérent, couvercle qui glisse à U = 5 cm/s : loin des bouts, le débit est nul et
    // u(y) = U (3η² − 2η), η = y / H (un contre-courant de U/3 au tiers de la hauteur) ; à 10 mailles dans la hauteur, à 0.7 % de U
    // (0.15 % à 20 mailles)
    let text = "départ scénario \"cuve vide\" grille 50 x 10 maille 1 mm
gravité (0, 0)
remplir partout avec \"air\" à 20 °C
bord bas mur adhérent
bord haut mur mobile (0.05, 0) m/s
simuler 6 s
";
    let r = run(text, None);
    let u = u_column(&r.sim, 25);
    let mut worst = 0.0f64;
    for (j, &uj) in u.iter().enumerate() {
        let eta = (j as f64 + 0.5) / 10.0;
        let want = 0.05 * (3.0 * eta * eta - 2.0 * eta);
        eprintln!("η = {eta:.3} : u = {uj:+.5} m/s (exact {want:+.5})");
        worst = worst.max((uj - want).abs() / 0.05);
    }
    assert!(worst < 0.01, "écart au profil exact : {worst} U");
}

#[test]
fn air_blown_between_two_adhering_walls_takes_the_poiseuille_profile() {
    // canal de 1 cm entre deux parois adhérentes, air entré à 5 cm/s à gauche (Re = 33), sorti à droite : à 3.5 cm de l'entrée, le
    // profil est établi, parabolique — u = 6 U η (1 − η), 1.5 U au milieu — à 0.5 % de U ; la pression baisse de 12 μ U / H² par m
    let text = "départ scénario \"cuve vide\" grille 120 x 20 maille 0.5 mm
gravité (0, 0)
remplir partout avec \"air\" à 20 °C
bord bas mur adhérent
bord haut mur adhérent
bord gauche entrée (0.05, 0) m/s à 20 °C \"air\"
bord droite sortie (0.05, 0) m/s
simuler 2 s
";
    let r = run(text, None);
    let u = u_column(&r.sim, 70);
    let mut worst = 0.0f64;
    for (j, &uj) in u.iter().enumerate() {
        let eta = (j as f64 + 0.5) / 20.0;
        worst = worst.max((uj - 0.05 * 6.0 * eta * (1.0 - eta)).abs() / 0.05);
    }
    let (_, top) = parabolic_peak(&u, false);
    eprintln!("Poiseuille : vitesse au milieu {:.4} U (1.5 U), écart au profil {worst:.4} U", top / 0.05);
    assert!(worst < 0.005, "écart au profil de Poiseuille : {worst} U");
}

/// cavité carrée de 2 cm pleine d'air, trois parois adhérentes, couvercle à 7.5 cm/s (Re = U L / ν = 100), 40 × 40 mailles, 3 s
fn lid_driven_cavity(gpu: bool) -> Option<MultiphaseSim> {
    let text = "départ scénario \"cuve vide\" grille 40 x 40 maille 0.5 mm
gravité (0, 0)
remplir partout avec \"air\" à 20 °C
bord gauche mur adhérent
bord droite mur adhérent
bord bas mur adhérent
bord haut mur mobile (0.075, 0) m/s
simuler 3 s
";
    if gpu {
        let probe = build_scenario(MpScenario::DamBreak, 40, 30, 0.01, 9.81);
        super::mp_gpu_tests::gpu_or_skip(&probe)?;
    }
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(gpu)).unwrap();
    assert_eq!(r.gpu.is_some(), gpu, "{}", r.log.join("\n"));
    run_to_end(&mut r);
    Some(r.sim)
}

#[test]
fn a_lid_driven_cavity_turns_like_the_reference_solutions_at_re_100() {
    // extrema des vitesses sur les axes de la cavité, rapportés à U : solutions fines u_min −0.2140, v_max 0.1796, v_min −0.2538
    // (Ghia, Ghia et Shin 1982 : −0.2109, 0.1753, −0.2453). À 40 × 40 mailles, à 2.5 % près (mesuré 1.7 à 2.4 % ; 80 × 80 : 0.5 à
    // 0.7 %, ordre 2), et à leur place ; le GPU comme le CPU
    let (u_lid, n) = (0.075, 40.0);
    let mut seen = vec![];
    for gpu in [false, true] {
        let Some(s) = lid_driven_cavity(gpu) else { break };
        let what = if gpu { "GPU" } else { "CPU" };
        // u sur l'axe vertical (faces de la colonne x = L/2, à y = (j + ½) dx), v sur l'axe horizontal (faces de la rangée y = L/2)
        let (yu, umin) = parabolic_peak(&u_column(&s, 20), true);
        let v = v_row(&s, 20);
        let ((xa, vmax), (xb, vmin)) = (parabolic_peak(&v, false), parabolic_peak(&v, true));
        let got = [umin / u_lid, vmax / u_lid, vmin / u_lid];
        let at = [(yu + 0.5) / n, (xa + 0.5) / n, (xb + 0.5) / n];
        eprintln!("{what} : u_min {:+.4} en y = {:.3}, v_max {:+.4} en x = {:.3}, v_min {:+.4} en x = {:.3}", got[0], at[0], got[1], at[1], got[2], at[2]);
        for (k, (want, place)) in [(-0.2140, 0.458), (0.1796, 0.237), (-0.2538, 0.810)].into_iter().enumerate() {
            assert!((got[k] / want - 1.0).abs() < 0.025, "{what} : extremum {k} {} au lieu de {want}", got[k]);
            assert!((at[k] - place).abs() < 0.02, "{what} : extremum {k} en {} au lieu de {place}", at[k]);
        }
        seen.push(got);
    }
    if let [c, g] = &seen[..] {
        for k in 0..3 {
            assert!((g[k] / c[k] - 1.0).abs() < 2e-3, "extremum {k} : GPU {} CPU {}", g[k], c[k]);
        }
    }
}

#[test]
fn solid_surfaces_can_adhere_slide_or_turn() {
    use super::mp_experiment::SurfaceSpec;
    let p = proto(
        "départ scénario \"cuve vide\"\nsolide rect (0, 0) (0.1, 0.01) \"acier\" adhérent\nsolide rect (0, 0.2) (0.1, 0.21) \"acier\" mobile (0.1, 0) m/s à 20 °C\n\
         solide disque (0.2, 0.1) rayon 0.02 \"acier\" rotation 60 tr/min autour de (0.2, 0.1)\nsolide disque (0.3, 0.1) rayon 0.02 \"acier\"\n",
    );
    let acts: Vec<&Action> = p.steps.iter().filter_map(|(s, _)| if let Step::Do(a) = s { Some(a) } else { None }).collect();
    assert!(matches!(acts[0], Action::Solid { surface: Some(SurfaceSpec::Fixed), .. }), "{:?}", acts[0]);
    assert!(matches!(acts[1], Action::Solid { surface: Some(SurfaceSpec::Moving(v)), temp: Some(_), .. } if *v == [0.1, 0.0]), "{:?}", acts[1]);
    assert!(
        matches!(acts[2], Action::Solid { surface: Some(SurfaceSpec::Rotating { omega, center: Some(c) }), .. }
            if (*omega - std::f64::consts::TAU).abs() < 1e-12 && *c == [0.2, 0.1]),
        "{:?}",
        acts[2]
    );
    assert!(matches!(acts[3], Action::Solid { surface: None, .. }), "{:?}", acts[3]);
    // tambour de 2 cm de rayon qui tourne à 1 tr/s autour de son centre (le centre de la zone par défaut) : chaque maille a la vitesse
    // ω ẑ × (r − centre) ; un solide posé sans option glisse librement
    let mut r = run(
        "départ scénario \"cuve vide\" grille 40 x 40 maille 1 cm\nsolide disque (0.2, 0.2) rayon 0.1 \"acier\" rotation 60 tr/min\n\
         solide rect (0, 0) (0.4, 0.01) \"acier\"\nsimuler 1 ms\n",
        None,
    );
    let log = r.log.join("\n");
    assert!(log.contains("solide « acier » disque (0.2, 0.2) rayon 0.1, surface qui tourne à 60 tr/min"), "{log}");
    let s = &mut r.sim;
    let w = std::f64::consts::TAU;
    for (i, j) in [(20, 29), (11, 20), (25, 25)] {
        let (x, y) = ((i as f64 + 0.5) * 0.01 - 0.2, (j as f64 + 0.5) * 0.01 - 0.2);
        let v = s.solid_surface[s.idx(i, j)].expect("surface adhérente");
        assert!((v[0] + w * y).abs() < 1e-12 && (v[1] - w * x).abs() < 1e-12, "({i}, {j}) : {v:?}");
    }
    assert!(s.is_solid(s.idx(5, 0)) && s.solid_surface[s.idx(5, 0)].is_none());
    // la surface suit la maille : effacée, plus de surface
    let c = s.idx(20, 29);
    s.clear_cell(c);
    assert!(s.solid_surface[c].is_none());
}

/// canal de 1 cm entre deux rangées de mailles solides adhérentes (j = 0 et 21), air entré à 5 cm/s : (état au bout de 2 s)
fn poiseuille_between_solids(gpu: bool) -> Option<MultiphaseSim> {
    let text = "départ scénario \"cuve vide\" grille 120 x 22 maille 0.5 mm
gravité (0, 0)
remplir partout avec \"air\" à 20 °C
solide rect (0, 0) (0.06, 0.0005) \"acier\" adhérent
solide rect (0, 0.0105) (0.06, 0.011) \"acier\" adhérent
bord gauche entrée (0.05, 0) m/s à 20 °C \"air\"
bord droite sortie (0.05, 0) m/s
simuler 2 s
";
    if gpu {
        let probe = build_scenario(MpScenario::DamBreak, 40, 30, 0.01, 9.81);
        super::mp_gpu_tests::gpu_or_skip(&probe)?;
    }
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(gpu)).unwrap();
    assert_eq!(r.gpu.is_some(), gpu, "{}", r.log.join("\n"));
    run_to_end(&mut r);
    Some(r.sim)
}

#[test]
fn air_blown_between_two_adhering_solids_takes_the_poiseuille_profile_and_rubs_them() {
    // comme entre deux parois adhérentes du domaine : profil u = 6 U η (1 − η) à 0.5 % de U ; le frottement que mesure `force x`
    // sur 2 cm de la rangée du bas est la contrainte de paroi 6 μ U / H sur cette longueur (mesuré : +0.1 %) ; le GPU comme le CPU
    let mut seen = vec![];
    for gpu in [false, true] {
        let Some(s) = poiseuille_between_solids(gpu) else { break };
        let what = if gpu { "GPU" } else { "CPU" };
        let u = u_column(&s, 70);
        let mut worst = 0.0f64;
        for j in 1..=20 {
            let eta = (j as f64 - 0.5) / 20.0;
            worst = worst.max((u[j] - 0.05 * 6.0 * eta * (1.0 - eta)).abs() / 0.05);
        }
        let cells: Vec<usize> = (50..90).map(|i| s.idx(i, 0)).collect();
        let fx = super::mp_experiment::solid_force(&s, &cells)[0];
        let want = 6.0 * s.mu_cell[s.idx(60, 10)] * 0.05 / 0.01 * 0.02;
        eprintln!("{what} : écart au profil {worst:.4} U ; frottement {fx:.4e} N/m ({want:.4e})");
        assert!(worst < 0.005, "{what} : écart au profil de Poiseuille {worst} U");
        assert!((fx / want - 1.0).abs() < 0.01, "{what} : frottement {fx} N/m au lieu de {want}");
        seen.push(u);
    }
    if let [c, g] = &seen[..] {
        let d = c.iter().zip(g).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(d < 1e-3 * 0.05, "GPU et CPU : écart {d} m/s");
    }
}

#[test]
fn a_sliding_solid_belt_drags_the_fluid_of_a_closed_channel_into_the_exact_profile() {
    // le couvercle mobile, en mailles : rangée solide du haut qui glisse à U (tapis), rangée du bas adhérente immobile ; profil
    // U (3η² − 2η) loin des bouts, à 0.7 % de U comme avec une paroi du domaine
    let text = "départ scénario \"cuve vide\" grille 50 x 12 maille 1 mm
gravité (0, 0)
bord haut mur
remplir partout avec \"air\" à 20 °C
solide rect (0, 0) (0.05, 0.001) \"acier\" adhérent
solide rect (0, 0.011) (0.05, 0.012) \"acier\" mobile (0.05, 0) m/s
simuler 6 s
";
    let r = run(text, None);
    let u = u_column(&r.sim, 25);
    let mut worst = 0.0f64;
    for j in 1..=10 {
        let eta = (j as f64 - 0.5) / 10.0;
        worst = worst.max((u[j] - 0.05 * (3.0 * eta * eta - 2.0 * eta)).abs() / 0.05);
    }
    eprintln!("tapis : écart au profil exact {worst:.4} U");
    assert!(worst < 0.01, "écart au profil exact : {worst} U");
}

/// Force x (N par mètre de profondeur) que le fluide exerce sur ce qu'enferme la boîte de faces [i1, i2] × [j1, j2] (en mailles),
/// par le bilan de quantité de mouvement d'un écoulement établi : ∮ (ρ u (u·n) + p n − τ·n) sur ses quatre côtés, quelle que soit la
/// façon dont l'obstacle est représenté (mailles, corps, bord coupé). Vitesses aux faces de la boîte (moyennées où il le faut),
/// pression et masse volumique moyennées sur les deux mailles de chaque face, contraintes visqueuses en différences centrées.
fn box_drag(s: &MultiphaseSim, i1: usize, i2: usize, j1: usize, j2: usize) -> f64 {
    let (nx, dx) = (s.nx, s.dx);
    let u = |i: usize, j: usize| s.u[j * (nx + 1) + i];
    let v = |i: usize, j: usize| s.v[j * nx + i];
    let cell = |i: usize, j: usize| s.idx(i, j);
    let avg = |f: &dyn Fn(usize) -> f64, a: usize, b: usize| 0.5 * (f(a) + f(b));
    let (p, rho, mu) = (|c: usize| s.p[c], |c: usize| s.rho_mix[c], |c: usize| s.mu_cell[c]);
    // côtés verticaux : ρ u² + p − τxx, à la face u (i, j)
    let side_x = |i: usize| -> f64 {
        (j1..j2)
            .map(|j| {
                let (a, b) = (cell(i - 1, j), cell(i, j));
                let txx = 2.0 * avg(&mu, a, b) * (u(i + 1, j) - u(i - 1, j)) / (2.0 * dx);
                (avg(&rho, a, b) * u(i, j) * u(i, j) + avg(&p, a, b) - txx) * dx
            })
            .sum()
    };
    // côtés horizontaux : ρ u v − τxy, à la face v (i, j)
    let side_y = |j: usize| -> f64 {
        (i1..i2)
            .map(|i| {
                let (a, b) = (cell(i, j - 1), cell(i, j));
                let (ub, ua) = (0.5 * (u(i, j - 1) + u(i + 1, j - 1)), 0.5 * (u(i, j) + u(i + 1, j)));
                let txy = avg(&mu, a, b) * ((ua - ub) / dx + (v(i + 1, j) - v(i - 1, j)) / (2.0 * dx));
                (avg(&rho, a, b) * 0.5 * (ua + ub) * v(i, j) - txy) * dx
            })
            .sum()
    };
    side_x(i1) - side_x(i2) + side_y(j1) - side_y(j2)
}

/// Traînée d'un cylindre de 1 cm dans un écoulement uniforme d'air à Re = 20 (domaine de 30 diamètres de long, `h` de haut, le
/// cylindre au milieu, à 8 diamètres de l'entrée), à `n` mailles par diamètre : en escalier adhérent, ou lisse (frontière
/// immergée) ; (force directe, bilan d'une boîte de 8 × 6 diamètres), en C_D
fn cylinder_drag_in(n: usize, smooth: bool, h: usize) -> (f64, f64) {
    let dx = 0.01 / n as f64;
    let yc = 0.005 * h as f64;
    let r = 0.005;
    let text = format!(
        "départ scénario \"cuve vide\" grille {} x {} maille {dx} m
gravité (0, 0)
remplir partout avec \"air\" à 20 °C
bord haut mur
bord bas mur
bord gauche entrée (0.03, 0) m/s à 20 °C \"air\"
bord droite ouvert
solide disque (0.08, {yc}) rayon {r} \"acier\" {}
simuler 6 s
",
        30 * n,
        h * n,
        if smooth { "lisse" } else { "adhérent" }
    );
    let mut ru = Runner::new(proto(&text), Path::new("."), None, Some(false)).unwrap();
    run_to_end(&mut ru);
    let s = &ru.sim;
    let q = 0.5 * s.rho_mix[s.idx(10, 10)] * 0.03 * 0.03 * 0.01;
    // force directe : contraintes sur les mailles solides de la zone du cylindre, plus le forçage d'un solide lisse
    let cells: Vec<usize> = (0..s.nx * s.ny).filter(|&c| s.is_solid(c)).collect();
    let direct = super::mp_experiment::solid_force(s, &cells)[0] / q;
    let jc = h * n / 2;
    (direct, box_drag(s, 5 * n, 13 * n, jc - 3 * n, jc + 3 * n) / q)
}

/// Traînée d'un cylindre lisse (frontière immergée) et du même en escalier adhérent, à Re = 20, face à Dennis & Chang (1970,
/// 2.05 en milieu libre). Diagnostic (une demi-heure) : `cargo test --release smooth_cylinder_drag -- --ignored --nocapture`
#[test]
#[ignore]
fn smooth_cylinder_drag_diag() {
    for (n, h) in [(10, 15), (20, 15), (10, 40)] {
        let (a, b) = (cylinder_drag_in(n, false, h), cylinder_drag_in(n, true, h));
        eprintln!(
            "{n} mailles par diamètre, domaine de {h} diamètres de haut : escalier adhérent C_D = {:.3} (boîte {:.3}), lisse C_D = {:.3} (boîte {:.3})",
            a.0, a.1, b.0, b.1
        );
    }
}

#[test]
fn smooth_solids_keep_their_exact_shape_and_lose_it_when_erased() {
    use super::mp_ib::SmoothShape;
    let p = proto("départ scénario \"cuve vide\"\nsolide disque (0.2, 0.1) rayon 0.05 \"acier\" lisse\nsolide rect (0, 0) (0.1, 0.012) \"acier\" lisse mobile (0.1, 0) m/s\n");
    let acts: Vec<&Action> = p.steps.iter().filter_map(|(s, _)| if let Step::Do(a) = s { Some(a) } else { None }).collect();
    assert!(matches!(acts[0], Action::Solid { smooth: true, surface: None, .. }), "{:?}", acts[0]);
    assert!(matches!(acts[1], Action::Solid { smooth: true, surface: Some(_), .. }), "{:?}", acts[1]);
    let e = errors_in("départ scénario \"cuve vide\"\nsolide partout \"acier\" lisse\n", Path::new("."));
    let e = e.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\n");
    assert!(e.contains("disque, un rectangle ou un polygone"), "{e}");
    // disque de 5 cm de rayon sur des mailles de 1 cm, et tambour qui tourne : les mailles solides sont celles qu'il couvre
    // entièrement, sa forme et la vitesse de sa surface sont gardées
    let mut r = run(
        "départ scénario \"cuve vide\" grille 40 x 20 maille 1 cm\nsolide disque (0.2, 0.1) rayon 0.05 \"acier\" lisse rotation 60 tr/min\nsimuler 1 ms\n",
        None,
    );
    let log = r.log.join("\n");
    assert!(log.contains("solide « acier » disque (0.2, 0.1) rayon 0.05, lisse, surface qui tourne à 60 tr/min"), "{log}");
    let s = &r.sim;
    assert_eq!(s.smooth_solids.len(), 1);
    assert_eq!(s.smooth_solids[0].shape, SmoothShape::Disc { c: [0.2, 0.1], r: 0.05 });
    let w = s.smooth_solids[0].wall_vel(0.2, 0.15);
    assert!((w[0] + std::f64::consts::TAU * 0.05).abs() < 1e-12 && w[1].abs() < 1e-12, "{w:?}");
    for j in 0..20 {
        for i in 0..40 {
            let (x, y) = s.center(i, j);
            let inside = [(-0.005, -0.005), (0.005, -0.005), (-0.005, 0.005), (0.005, 0.005)].iter().all(|&(a, b)| (x + a - 0.2).hypot(y + b - 0.1) <= 0.05 + 1e-12);
            assert_eq!(s.is_solid(s.idx(i, j)), inside, "maille ({i}, {j})");
        }
    }
    // enregistré avec la scène (forme et surface ; la force du dernier pas ne l'est pas)
    let json = super::mp_view::scene_to_json(s).unwrap();
    let mut t = run("départ scénario \"cuve vide\" grille 40 x 20 maille 1 cm
simuler 1 ms
", None).sim;
    super::mp_view::scene_from_json(&mut t, &json).unwrap();
    assert_eq!(t.smooth_solids.len(), 1);
    assert_eq!((t.smooth_solids[0].shape, t.smooth_solids[0].omega), (s.smooth_solids[0].shape, s.smooth_solids[0].omega));
    // une maille effacée dans sa forme la lui retire (ses autres mailles restent solides)
    let s = &mut r.sim;
    let c = s.idx(20, 10);
    s.clear_cell(c);
    assert!(s.smooth_solids.is_empty() && s.is_solid(s.idx(19, 10)));
}

/// canal fermé d'air de 10.25 mm sous un couvercle qui glisse à 5 cm/s (le bord haut du domaine), au-dessus d'une paroi
/// rectangulaire immobile qui coupe ses mailles en leur milieu (y = 1.25 mm, mailles de 0.5 mm) : plus grand écart au profil exact
/// U (3η² − 2η) de la VRAIE paroi, en U
fn channel_over_a_cut_wall(smooth: bool) -> f64 {
    let opt = if smooth { "lisse" } else { "adhérent" };
    let text = format!(
        "départ scénario \"cuve vide\" grille 50 x 23 maille 0.5 mm
gravité (0, 0)
remplir partout avec \"air\" à 20 °C
bord haut mur mobile (0.05, 0) m/s
solide rect (0, 0) (0.025, 0.00125) \"acier\" {opt}
simuler 6 s
"
    );
    let r = run(&text, None);
    let u = u_column(&r.sim, 25);
    // rangées dont le centre est dans le canal (1.75 à 11.25 mm)
    (3..23)
        .map(|j| {
            let eta = ((j as f64 + 0.5) * 0.0005 - 0.00125) / 0.01025;
            (u[j] - 0.05 * (3.0 * eta * eta - 2.0 * eta)).abs() / 0.05
        })
        .fold(0.0, f64::max)
}

#[test]
fn a_wall_that_cuts_through_cells_keeps_its_true_place_when_smooth() {
    // en mailles, une paroi est au bord d'une maille : à 1.25 mm, elle est à 1.5 mm (la maille dont le centre est sur le bord est
    // solide) ; lisse, elle est à sa place. Mesuré : 1.85 % de U lisse, 4.6 % en mailles (le reste, lisse : la rangée coupée porte le
    // débit de toute la hauteur de sa maille)
    let (smooth, stairs) = (channel_over_a_cut_wall(true), channel_over_a_cut_wall(false));
    eprintln!("canal au-dessus d'une paroi qui coupe les mailles : écart au profil exact {smooth:.4} U lisse, {stairs:.4} U en mailles");
    assert!(smooth < 0.025, "lisse : écart {smooth} U");
    assert!(stairs > 2.0 * smooth, "en mailles : écart {stairs} U, lisse {smooth} U");
}

/// cylindre de 1 cm à 10 mailles par diamètre dans de l'air à Re = 20, domaine de 20 × 10 diamètres : (C_D mesuré par
/// `force x sur`, C_D du bilan de quantité de mouvement d'une boîte de 8 × 6 diamètres)
fn small_cylinder_drag(smooth: bool) -> (f64, f64) {
    let text = format!(
        "départ scénario \"cuve vide\" grille 200 x 100 maille 1 mm
gravité (0, 0)
remplir partout avec \"air\" à 20 °C
bord haut mur
bord bas mur
bord gauche entrée (0.03, 0) m/s à 20 °C \"air\"
bord droite ouvert
solide disque (0.06, 0.05) rayon 0.005 \"acier\" {}
mesurer toutes les 1 s : force x sur disque (0.06, 0.05) rayon 0.006 comme \"Fx\"
simuler 5 s
",
        if smooth { "lisse" } else { "adhérent" }
    );
    let r = run(&text, None);
    let s = &r.sim;
    let q = 0.5 * s.rho_mix[s.idx(5, 5)] * 0.03 * 0.03 * 0.01;
    (r.rows.last().unwrap()[column(&r, "Fx (N/m)")] / q, box_drag(s, 30, 110, 20, 80) / q)
}

#[test]
fn the_force_on_a_solid_is_the_drag_its_wake_shows() {
    // la force mesurée sur l'obstacle (pression, contraintes visqueuses normale et tangentielle sur ses mailles, forçage d'un bord
    // lisse) est celle que donne le bilan de quantité de mouvement d'une boîte qui l'entoure : à 5 % près, en mailles comme lisse
    // (au bout de 5 s, l'écoulement n'est pas tout à fait établi ; à 6 s dans un domaine de 15 diamètres : 1 %)
    for smooth in [false, true] {
        let (direct, bx) = small_cylinder_drag(smooth);
        eprintln!("cylindre {} : C_D = {direct:.3}, bilan de la boîte {bx:.3}", if smooth { "lisse" } else { "en mailles" });
        assert!((direct / bx - 1.0).abs() < 0.05, "force {direct} contre bilan {bx}");
        assert!(direct > 2.0 && direct < 2.8, "C_D {direct}");
    }
}

/// gaine d'air de 30 × 4 mailles d'1 cm sans gravité, murs en haut et en bas, évent à 20 Pa au-dessus du dehors à gauche, évent à la
/// pression du dehors à droite, et une `kind` (grille ou membrane, trous de 1 mm, 40 % ouverte) d'une maille d'épaisseur au milieu :
/// (débit u, saut de pression à travers elle, ρ et μ de l'air, écart de température de l'air juste en amont à l'ambiante)
fn duct_through(kind: &str, gpu: bool) -> Option<(f64, f64, f64, f64, f64)> {
    let text = format!(
        "départ scénario \"cuve vide\" grille 30 x 4 maille 1 cm gravité 0
bord haut mur
bord bas mur
évent rect (0, 0) (0.01, 0.04) 101345 Pa
évent rect (0.29, 0) (0.3, 0.04)
{kind} rect (0.15, 0) (0.16, 0.04) trous 1 mm ouverte 0.4
mesurer toutes les 0.5 s : vx en (0.05, 0.015) comme \"u\", p en (0.145, 0.015) comme \"amont\", p en (0.165, 0.015) comme \"aval\", \
rho en (0.145, 0.015) comme \"rho\", T en (0.145, 0.015) comme \"T\"
simuler 3 s
"
    );
    let r = vent_run(&text, gpu)?;
    let last = r.rows.last().unwrap();
    let mu = r.sim.reg.phases[r.sim.ambient_phase].mu(r.sim.t_ambient);
    let (u, dp, rho) = (last[column(&r, "u (m/s)")], last[column(&r, "amont (Pa)")] - last[column(&r, "aval (Pa)")], last[column(&r, "rho (kg/m³)")]);
    Some((u, dp, rho, mu, last[column(&r, "T (K)")] - r.sim.t_ambient))
}

#[test]
fn a_membrane_lets_gas_through_at_the_ergun_rate_of_a_grille() {
    // dans le gaz seul, une membrane est une grille : loi d'Ergun sur son épaisseur (une maille), Δp / dx = μ/K q + 1.75 ρ (1 − ε) /
    // (ε³ d) q², K = d² ε³ / (150 (1 − ε)²) ; même débit qu'une grille des mêmes trous, et le saut mesuré redonne le débit à 1e-3
    // près (les deux termes comptent : 0.114 m/s sous 20 Pa). Avant le 2026-12-07, 0.126 m/s : la correction d'Ergun était évaluée au
    // gradient Δp/dx des faces poreuse–libre au lieu de celui de la demi-maille poreuse (2 Δp/dx), et `percolate` lisait le fluide de
    // la maille amont en m/α (α d'avant l'advection, maille trop pleine) : 12 % de masse de trop par volume, flux de Darcy différents
    // de part et d'autre de la grille et l'air en amont chauffé de 9.6 K par le travail de pression (vérifié ici à 0.01 K)
    let (d, eps, dx) = (1e-3f64, 0.4f64, 0.01);
    for gpu in [false, true] {
        let what = if gpu { "GPU" } else { "CPU" };
        let Some((u, dp, rho, mu, dt_up)) = duct_through("membrane", gpu) else {
            return;
        };
        let (ug, _, _, _, dt_g) = duct_through("grille", gpu).unwrap();
        let k = d * d * eps.powi(3) / (150.0 * (1.0 - eps).powi(2));
        let (a, b) = (mu / k, 1.75 * rho * (1.0 - eps) / (eps.powi(3) * d));
        let want = (-a + (a * a + 4.0 * b * dp / dx).sqrt()) / (2.0 * b);
        eprintln!("{what} : membrane {u:.5} m/s sous {dp:.3} Pa (Ergun {want:.5}), grille {ug:.5} m/s ; air en amont {dt_up:+.4} K, {dt_g:+.4} K");
        assert!(u > 0.05, "{what} : débit {u}");
        assert!((u / want - 1.0).abs() < 1e-3, "{what} : {u} m/s pour {want}");
        assert!(dt_up.abs() < 0.01 && dt_g.abs() < 0.01, "{what} : air en amont réchauffé de {dt_up} K (grille {dt_g} K)");
        assert!((u / ug - 1.0).abs() < 1e-4, "{what} : membrane {u}, grille {ug}");
    }
}

#[test]
fn a_membrane_holds_a_water_column_that_drains_through_a_grille() {
    // colonne de 6 × 30 mailles d'1 cm ouverte en haut et en bas (à 1 atm) : 15 cm d'eau posés sur une `kind` d'une maille, de l'air
    // dessous. La grille laisse l'eau couler par percolation (ρ g h ≈ 1.5 kPa pousse : toute sortie par le bas en 1 s) ; la membrane
    // la garde toute (rien au-dessous, masse au-dessus intacte à 1e-6), l'air qu'elle contient s'échappant par le bas.
    for gpu in [false, true] {
        let what = if gpu { "GPU" } else { "CPU" };
        let mut res = vec![];
        for kind in ["membrane", "grille"] {
            let text = format!(
                "départ scénario \"cuve vide\" grille 6 x 30 maille 1 cm
bord bas ouvert
bord haut ouvert
remplir rect (0, 0.1) (0.06, 0.25) avec \"eau\"
{kind} rect (0, 0.09) (0.06, 0.1)
mesurer toutes les 0.1 s : masse \"eau\" dans rect (0, 0.1) (0.06, 0.3) comme \"dessus\", masse \"eau\" dans rect (0, 0) (0.06, 0.09) \
comme \"dessous\"
simuler 1 s
"
            );
            let Some(r) = vent_run(&text, gpu) else {
                return;
            };
            let (c_up, c_dn) = (column(&r, "dessus (kg/m)"), column(&r, "dessous (kg/m)"));
            let (first, last) = (&r.rows[0], r.rows.last().unwrap());
            eprintln!("{what} {kind} : eau dessus {:.6} → {:.6} kg/m, dessous {:.3e} kg/m", first[c_up], last[c_up], last[c_dn]);
            res.push((first[c_up], last[c_up], last[c_dn]));
        }
        let ((m0, m1, below), (g0, g1, _)) = (res[0], res[1]);
        assert!((m1 / m0 - 1.0).abs() < 1e-6, "{what} : membrane, eau dessus {m0} → {m1}");
        assert!(below.abs() < 1e-9, "{what} : membrane, {below} kg/m d'eau dessous");
        assert!(g1 < 0.5 * g0, "{what} : grille, eau dessus {g0} → {g1}");
    }
}

/// valeur de la colonne `name` au relevé k (le dernier pour usize::MAX)
fn value_at(r: &Runner, k: usize, name: &str) -> f64 {
    let row = if k == usize::MAX { r.rows.last().unwrap() } else { &r.rows[k] };
    row[column(r, name)]
}

/// boîte d'air fermée de 20 × 20 cm, sans pesanteur, à 1 atm
const CLOSED_AIR_BOX: &str = "départ scénario \"cuve vide\" grille 20 x 20 maille 1 cm gravité 0\nbord haut mur\n";

#[test]
fn a_nozzle_adds_its_fluid_at_the_local_pressure_and_fills_a_closed_box() {
    // buse d'air de 2 × 2 mailles à 1 m/s vers le haut : ses deux faces hautes débitent Q = v·A = 0.02 m²/s par m de profondeur (les
    // autres sont fermées). Elle AJOUTE de l'air : la masse croît de ρ(p du lieu, 20 °C)·Q·t, la pression de la boîte monte, et
    // celle des mailles de la buse la suit (elle restait à sa pression de pose, 1 atm : l'air créé avait la masse volumique d'1 atm)
    let text = format!(
        "{CLOSED_AIR_BOX}émetteur rect (0.095, 0.095) (0.105, 0.105) \"air\" (0, 1) m/s à 20 °C
mesurer toutes les 20 ms : stats, moyenne p dans partout comme \"p moy\", masse \"air\" comme \"m air\"
simuler 0.1 s
"
    );
    let r = run(&text, None);
    let last = usize::MAX;
    let (m0, m1) = (value_at(&r, 0, "m air (kg/m)"), value_at(&r, last, "m air (kg/m)"));
    let (p0, p1) = (value_at(&r, 0, "p moy (Pa)"), value_at(&r, last, "p moy (Pa)"));
    let t = value_at(&r, last, "t (s)");
    assert!(p1 > 1.03 * p0, "la boîte ne s'emplit pas : {p0} → {p1} Pa");
    // ρ(1 atm, 20 °C) : la boîte au départ ; l'air créé l'est à la pression du lieu, entre p0 et p1
    let added = (m1 - m0) / (m0 / 0.04 * 0.02 * t);
    assert!(added > 0.98 && added < 1.02 * p1 / p0, "masse ajoutée / ρ(1 atm)·Q·t = {added} (p1/p0 = {})", p1 / p0);
    let pmin = value_at(&r, last, "p min (Pa)");
    assert!(pmin > 0.995 * p1, "la buse reste à {pmin} Pa dans une boîte à {p1} Pa");
}

#[test]
fn a_reserve_fills_a_closed_box_up_to_its_pressure_and_never_swallows() {
    // réserve d'air à 1.5 bar (émetteur sans vitesse) dans une boîte fermée de 40 × 40 cm : ses faces sont des clapets sans seuil vers
    // le dehors ; l'air en sort jusqu'à ce que la boîte atteigne 1.5 bar (en 5 ms), puis plus rien ne passe. L'élan de l'afflux la
    // laisse un peu au-dessus, que le clapet ne rend pas : 1.2 % ici, 5 % dans une boîte de 20 cm, que la même réserve emplit en
    // 1 ms (elle y est quatre fois plus grande).
    let text = "départ scénario \"cuve vide\" grille 40 x 40 maille 1 cm gravité 0
bord haut mur
émetteur rect (0.195, 0.195) (0.205, 0.205) \"air\" à 20 °C à 1.5 bar
mesurer toutes les 10 ms : stats, moyenne p dans partout comme \"p moy\", masse \"air\" comme \"m air\"
simuler 0.04 s
";
    let r = run(text, None);
    let n = r.rows.len();
    let p = value_at(&r, usize::MAX, "p moy (Pa)");
    assert!(p > 0.995 * 1.5e5 && p < 1.03 * 1.5e5, "p finale {p} Pa");
    let (ma, mb) = (value_at(&r, n - 2, "m air (kg/m)"), value_at(&r, n - 1, "m air (kg/m)"));
    assert!((mb / ma - 1.0).abs() < 1e-6, "la réserve débite encore : {ma} → {mb}");
    // boîte remplie à 1.3 bar, réserve à 1 atm : elle n'avale rien (à faces libres, elle vidait la boîte vers 1 atm)
    let text = format!(
        "{CLOSED_AIR_BOX}remplir partout avec \"air\" à 20 °C à 1.3 bar
émetteur rect (0.095, 0.095) (0.105, 0.105) \"air\" à 20 °C à 1 atm
mesurer toutes les 10 ms : masse \"air\" comme \"m air\", p en (0.05, 0.05) comme \"p boîte\"
simuler 0.06 s
"
    );
    let r = run(&text, None);
    let (m1, m2) = (value_at(&r, 1, "m air (kg/m)"), value_at(&r, usize::MAX, "m air (kg/m)"));
    assert!((m2 / m1 - 1.0).abs() < 1e-9, "la réserve a avalé : {m1} → {m2}");
    let p = value_at(&r, usize::MAX, "p boîte (Pa)");
    assert!(p > 0.999 * 1.3e5, "p de la boîte {p} Pa");
}

/// Boîte d'air fermée (20 × 20 cm) avec une réserve d'hydrogène à sa pression (1 atm, sans `à p`) : rien ne doit en sortir, la
/// boîte restant à la pression de la réserve. Relevés (pression moyenne de la boîte, hydrogène hors de la réserve) au bout de `t`.
fn hydrogen_reserve_in_a_closed_air_box(gpu: bool, t: f64) -> Option<(f64, f64, f64)> {
    let text = format!(
        "départ scénario \"Explosion confinée (hydrogène–air)\" grille 20 x 20 maille 1 cm gravité 0
remplir partout avec \"air sec (O2 + N2)\" à 20 °C
émetteur rect (0.08, 0.08) (0.12, 0.12) \"hydrogène\" à 20 °C
mesurer toutes les 50 ms : moyenne p dans rect (0, 0) (0.2, 0.08) comme \"p boîte\", masse \"hydrogène\" dans rect (0, 0) (0.2, 0.08) comme \"H2 dehors\"
simuler {t} s
"
    );
    if gpu && super::mp_gpu_tests::gpu_or_skip(&build_scenario(MpScenario::DamBreak, 40, 30, 0.01, 9.81)).is_none() {
        return None;
    }
    let mut r = Runner::new(proto(&text), Path::new("."), None, Some(gpu)).unwrap();
    assert_eq!(r.gpu.is_some(), gpu, "{}", r.log.join("\n"));
    run_to_end(&mut r);
    let last = usize::MAX;
    Some((value_at(&r, 0, "p boîte (Pa)"), value_at(&r, last, "p boîte (Pa)"), value_at(&r, last, "H2 dehors (kg/m)")))
}

#[test]
fn a_gas_reserve_does_not_leak_by_diffusion_into_a_closed_box() {
    // La diffusion de Fick échange des MASSES égales à travers une face (Σ_k J_k = 0) : l'hydrogène qui sort de la réserve emporte
    // 14.5 fois plus de moles que l'air qui y entre. Dans le domaine, l'écoulement barycentrique rend cet excès de volume ; à la
    // réserve, dont les faces ne laissent rien entrer, il ne le pouvait pas, et l'air entré par diffusion était détruit à la remise
    // à zéro de sa composition : la boîte montait au-dessus de la pression de la réserve, sans borne tant qu'il y restait de l'air
    // (collecteur fermé de vrai_moteur_4_temps.exp : 1.02 → 1.05 bar en 0.14 s). Les faces d'une source (émetteur, destination
    // d'un téléporteur) ne diffusent plus : elle n'alimente que par l'écoulement.
    let (p0, p1, h2) = hydrogen_reserve_in_a_closed_air_box(false, 0.5).unwrap();
    eprintln!("CPU : p boîte {p0} → {p1} Pa, hydrogène dehors {h2:e} kg/m");
    assert!((p1 / p0 - 1.0).abs() < 1e-4, "CPU : la boîte passe de {p0} à {p1} Pa");
    assert!(h2 < 1e-9, "CPU : {h2} kg/m d'hydrogène sorti de la réserve");
    if let Some((p0, p1, h2)) = hydrogen_reserve_in_a_closed_air_box(true, 0.5) {
        eprintln!("GPU : p boîte {p0} → {p1} Pa, hydrogène dehors {h2:e} kg/m");
        assert!((p1 / p0 - 1.0).abs() < 1e-4, "GPU : la boîte passe de {p0} à {p1} Pa");
        assert!(h2 < 1e-8, "GPU : {h2} kg/m d'hydrogène sorti de la réserve");
    }
}

/// Boîte fermée de 40 × 40 cm, sans pesanteur, d'air à 1 atm et 20 °C, emplie par une réserve d'air à 20 °C et `p_res` posée en
/// son centre (1 cm de côté), maille `dx_cm` : relevés (t, masse d'air, énergie interne, énergie cinétique) toutes les 0.5 ms, et
/// h₀ = h(20 °C) de l'air.
fn box_filled_by_a_reserve(p_res: &str, t_end: f64, gpu: bool, dx_cm: f64) -> (Vec<(f64, f64, f64, f64)>, f64) {
    let nc = (40.0 / dx_cm).round() as usize;
    let grid = format!("grille {nc} x {nc} maille {dx_cm} cm");
    let text = format!(
        "départ scénario \"cuve vide\" {grid} gravité 0
bord haut mur
émetteur rect (0.195, 0.195) (0.205, 0.205) \"air\" à 20 °C à {p_res}
mesurer toutes les 0.5 ms : stats, masse \"air\" comme \"m air\"
simuler {t_end} s
"
    );
    let mut r = Runner::new(proto(&text), Path::new("."), None, Some(gpu)).unwrap();
    assert_eq!(r.gpu.is_some(), gpu, "{}", r.log.join("\n"));
    run_to_end(&mut r);
    let air = r.sim.reg.phases.iter().position(|p| p.name == "air").unwrap();
    let h0 = r.sim.reg.phases[air].h_mass(293.15);
    let (cm, cu, ck) = (column(&r, "m air (kg/m)"), column(&r, "énergie interne (J/m)"), column(&r, "énergie cinétique (J/m)"));
    (r.rows.iter().map(|row| (row[0], row[cm], row[cu], row[ck])).collect(), h0)
}

#[test]
fn a_reserve_gives_a_closed_box_its_total_enthalpy() {
    // Une boîte rigide et adiabatique emplie depuis une réserve (p0, T0) reçoit l'enthalpie d'arrêt h₀(T0) par kilogramme entré :
    // U_f + K_f = U_i + h₀ Δm. Le fluide de la réserve y est au repos (ses faces sont advectées : il entre dans le domaine sans
    // quantité de mouvement), à T0, et l'énergie cinétique du jet naît dans le domaine du travail de la pression. Le GPU
    // n'advectait pas ces faces (comme celles d'un évent) : le fluide sortait avec ½ w² en plus de h₀, +25.6 kJ/kg à 1.5 bar
    // (8.6 % de l'énergie apportée, boîte 7 K trop chaude).
    // Énergie cinétique du schéma (mp_kinetic.rs, 2026-12-11) : sans la rendre à l'énergie interne, l'écart croissait avec la
    // résolution, comme l'énergie cinétique du jet — à 1.5 bar, +193 J/kg en maille de 1 cm, +937 J/kg en 0.5 cm ; avec, −153 et
    // +59 ; à 3 bar, +531 (1 cm), sur le GPU +929. Depuis que l'énergie cinétique entrée dans les faces des murs est rendue en
    // chaleur (2026-12-17, BUGFIXES.md § 2) : à 1.5 bar −284 J/kg (1 cm) et −74 (0.5 cm), à 3 bar −117, sur le GPU −284 et +277 ;
    // un reste de quelques 1e-4 h₀, ouvert (BUGFIXES.md). Tolérance 2e-3 h₀ (590 J/kg), 3.5e-3 h₀ (1.03 kJ/kg) à 3 bar.
    let probe = build_scenario(MpScenario::DamBreak, 40, 30, 0.01, 9.81);
    let gpu = super::mp_gpu_tests::gpu_or_skip(&probe).is_some();
    let mut bad = vec![];
    for (p_res, on_gpu, dx_cm) in [("1.5 bar", false, 1.0), ("3 bar", false, 1.0), ("1.5 bar", false, 0.5), ("1.5 bar", true, 1.0), ("3 bar", true, 1.0)] {
        if on_gpu && !gpu {
            continue;
        }
        let (rows, h0) = box_filled_by_a_reserve(p_res, 0.03, on_gpu, dx_cm);
        let (m0, u0, k0) = (rows[0].1, rows[0].2, rows[0].3);
        let &(_, m, u, k) = rows.last().unwrap();
        let dm = m - m0;
        let gap = ((u + k) - (u0 + k0)) / dm - h0;
        eprintln!("{p_res} (GPU : {on_gpu}, {dx_cm} cm) : Δm {dm:.4e} kg/m, ΔE/Δm − h₀ = {gap:.1} J/kg (h₀ = {h0:.0}), K/Δm {:.1}", k / dm);
        let tol = if p_res == "3 bar" { 3.5e-3 } else { 2e-3 };
        if !(dm > 0.05 && gap.abs() < tol * h0) {
            bad.push(format!("{p_res} (GPU : {on_gpu}) : Δm {dm} kg/m, h₀ {gap:+.1} J/kg"));
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
}

#[test]
fn a_fluid_filled_at_a_pressure_has_it_at_the_top_of_the_zone_and_its_weight_below() {
    let text = "départ scénario \"cuve vide\" grille 10 x 20 maille 1 cm
remplir rect (0, 0) (0.1, 0.1) avec \"eau\" à 20 °C à 2 bar
remplir rect (0, 0.1) (0.1, 0.2) avec \"air\" sous 5 bar
émetteur rect (0.03, 0.12) (0.07, 0.16) \"eau\"
simuler 1 ms
";
    let (s, _, _) = initial_state(&proto(text), Path::new(".")).unwrap();
    let eau = s.reg.phases.iter().position(|p| p.name == "eau").unwrap();
    let g = -s.gravity[1];
    // eau : 2 bar au centre de sa plus haute maille (j = 9), son poids en dessous (9 cm jusqu'à j = 0)
    let (top, bottom) = (s.p[s.idx(5, 9)], s.p[s.idx(5, 0)]);
    assert!((top - 2e5).abs() < 1e-6, "haut de l'eau : {top} Pa");
    let w = s.mass[eau][s.idx(5, 9)] * g * 0.09;
    assert!((bottom - top - w).abs() < 0.005 * w, "poids de l'eau : {} Pa, ρ g h = {w} Pa", bottom - top);
    // air : 5 bar en haut (j = 19), quelques pascals de son poids en dessous
    let (atop, abot) = (s.p[s.idx(5, 19)], s.p[s.idx(5, 10)]);
    assert!((atop - 5e5).abs() < 1e-6 && abot > atop && abot - atop < 10.0, "air : {atop} / {abot} Pa");
    // réserve d'eau posée sans pression : celle du lieu en haut de la zone, le poids de SON fluide en dessous (une cuve pleine)
    let res = |j: usize| s.special[s.idx(5, j)].and_then(|e| e.emitter_reserve()).unwrap();
    assert!((res(15) - s.p[s.idx(5, 15)]).abs() < 1e-6, "haut de la réserve : {} / {} Pa", res(15), s.p[s.idx(5, 15)]);
    let w = 998.0 * g * 0.03;
    assert!((res(12) - res(15) - w).abs() < 0.01 * w, "poids dans la réserve : {} Pa, ≈ {w}", res(12) - res(15));
}

#[test]
fn the_pressure_of_a_fluid_is_read_next_to_its_temperature_and_checked() {
    let read = |line: &str| parse(&format!("départ scénario \"cuve vide\"\n{line}"), None).map(|_| ()).map_err(|e| e[0].msg.clone());
    for line in [
        "remplir partout avec \"eau\" à 2 bar",
        "remplir partout avec \"eau\" à 2 bar à 20 °C",
        "remplir partout avec \"eau\" 300 K sous 2 bar",
        "remplir partout avec \"eau\" pression 200 kPa à 300 K",
        "émetteur rect (0, 0) (0.01, 0.01) \"air\" à 1.5 bar",
        "émetteur rect (0, 0) (0.01, 0.01) \"air\" (0, 0) m/s à 20 °C à 1.5 bar",
    ] {
        assert!(read(line).is_ok(), "{line} : {:?}", read(line));
    }
    for (line, what) in [
        ("remplir partout avec \"eau\" à 2 bar à 3 bar", "deux pressions"),
        ("remplir partout avec \"eau\" à 20 °C à 30 °C", "deux températures"),
        ("remplir partout avec \"eau\" sous 0 bar", "absolue et positive"),
        ("émetteur rect (0, 0) (0.01, 0.01) \"air\" (0, 1) m/s à 1.5 bar", "pas les deux"),
    ] {
        let e = read(line).expect_err(line);
        assert!(e.contains(what), "{line} : {e}");
    }
}

#[test]
fn on_the_gpu_a_reserve_fills_a_closed_box_up_to_its_pressure_too() {
    // la pression d'une réserve, relative à la référence du GPU, est recentrée avec elle ; rangée hors de l'instantané, une série de
    // pas refusée la gardait recentrée en rendant l'ancienne référence : la réserve perdait 15 kPa, la boîte s'arrêtait à 1.39 bar
    let probe = build_scenario(MpScenario::DamBreak, 40, 30, 0.01, 9.81);
    if super::mp_gpu_tests::gpu_or_skip(&probe).is_none() {
        return;
    }
    let text = "départ scénario \"cuve vide\" grille 40 x 40 maille 1 cm gravité 0
bord haut mur
émetteur rect (0.195, 0.195) (0.205, 0.205) \"air\" à 20 °C à 1.5 bar
mesurer toutes les 10 ms : stats, moyenne p dans partout comme \"p moy\"
simuler 0.04 s
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(true)).unwrap();
    assert!(r.gpu.is_some(), "{}", r.log.join("\n"));
    run_to_end(&mut r);
    let p = value_at(&r, usize::MAX, "p moy (Pa)");
    assert!(p > 0.995 * 1.5e5 && p < 1.04 * 1.5e5, "GPU : p finale {p} Pa");
}

/// Poche de gaz pincée entre les pièces d'un mécanisme (AUDIT.md N2) : moteur à air comprimé (`moteur.exp`) sur 0.15 s, trois
/// tours. Là où la manivelle, la bielle et le piston se recouvrent, la place que la projection prévoyait de voir prendre aux
/// corps dépassait celle des mailles presque couvertes : sans la borne de `body_room_rate`, 3 pas refaits pour un état invalide
/// et 3.1e6 Pa dans une maille ; avec, aucun, et 4.3e5 Pa au plus.
#[test]
fn a_gas_pocket_pinched_between_engine_parts_keeps_a_sane_pressure() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("experiences");
    let text = std::fs::read_to_string(dir.join("moteur.exp")).unwrap().replace("simuler 1 s", "simuler 0.15 s");
    let mut r = Runner::new(proto_in(&text, &dir), &dir, None, Some(false)).unwrap();
    let (mut p_top, mut at) = (0.0f64, 0.0f64);
    loop {
        match r.advance(Duration::ZERO).clone() {
            RunState::Running => {}
            RunState::Paused(_) => r.resume(),
            RunState::Finished => break,
            RunState::Failed(e) => panic!("échec : {e}"),
        }
        let s = &r.sim;
        let pm = (0..s.nx * s.ny).filter(|&c| !s.is_solid(c)).map(|c| s.p[c]).fold(0.0f64, f64::max);
        if pm > p_top {
            (p_top, at) = (pm, s.time);
        }
    }
    let s = &r.sim;
    assert!(s.time > 0.149, "arrêté à {} s", s.time);
    assert_eq!(s.diag.rollback_state, 0, "pas refaits pour un état invalide ({} pour le Courant)", s.diag.rollback_courant);
    assert!(p_top < 1e6, "p max {p_top:.3e} Pa à {at:.4} s");
}

/// Poche de gaz écrasée (AUDIT.md N2) : moteur à air comprimé (`moteur.exp`) pas à pas — pas refaits, pas minimal, pression
/// maximale et sa maille, itérations de Newton, mises à jour polytropiques bornées. `MP_N2_T` : durée (défaut 1 s). Diagnostic :
/// `cargo test --release crushed_gas_pocket -- --ignored --nocapture`
#[test]
#[ignore]
fn crushed_gas_pocket_diag() {
    use super::mp_pressure::{GAS_CAP_HITS, NEWTON_TRACE};
    use std::sync::atomic::Ordering;
    let t_end: f64 = std::env::var("MP_N2_T").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
    super::mp_bodies::ROOM_BOUND_OFF.store(std::env::var("MP_N2_NOBOUND").is_ok(), Ordering::Relaxed);
    let quiet = std::env::var("MP_N2_QUIET").is_ok();
    let (mut unconverged, mut far) = (0usize, 0usize);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("experiences");
    let text = std::fs::read_to_string(dir.join("moteur.exp")).unwrap().replace("simuler 1 s", &format!("simuler {t_end} s"));
    let mut r = Runner::new(proto_in(&text, &dir), &dir, None, Some(false)).unwrap();
    let clock = std::time::Instant::now();
    let (mut steps, mut shown, mut dt_min, mut p_top, mut caps) = (0usize, 0usize, f64::MAX, 0.0f64, 0usize);
    let mut rb0 = r.sim.rollbacks;
    let mut newton_hist = [0usize; 8];
    loop {
        GAS_CAP_HITS.store(0, Ordering::Relaxed);
        match r.advance(Duration::ZERO).clone() {
            RunState::Running => {}
            RunState::Paused(_) => r.resume(),
            RunState::Finished => break,
            RunState::Failed(e) => panic!("échec : {e}"),
        }
        let s = &r.sim;
        if s.step_count == steps {
            continue;
        }
        steps = s.step_count;
        let cap = GAS_CAP_HITS.load(Ordering::Relaxed);
        caps += cap;
        let rb = s.rollbacks - rb0;
        rb0 = s.rollbacks;
        newton_hist[s.last_newton_iters.min(7)] += 1;
        let last_move = NEWTON_TRACE.with(|t| t.borrow().last().map_or(0.0, |x| x[1]));
        unconverged += (last_move >= 1.0) as usize;
        far += (last_move >= 1e3) as usize;
        let (nx, n) = (s.nx, s.nx * s.ny);
        let (mut pm, mut cm) = (0.0f64, 0usize);
        for c in 0..n {
            if !s.is_solid(c) && s.p[c] > pm {
                pm = s.p[c];
                cm = c;
            }
        }
        dt_min = dt_min.min(s.last_dt);
        p_top = p_top.max(pm);
        if !quiet && (rb > 0 || cap > 0 || pm > 1e6 || s.last_dt < 1e-5) && shown < 60 {
            shown += 1;
            let gas: f64 = (0..s.reg.phases.len()).filter(|&k| s.reg.phases[k].is_gas()).map(|k| s.alpha[k][cm]).sum();
            let (i, j) = (cm % nx, cm / nx);
            let tr = NEWTON_TRACE.with(|t| t.borrow().clone());
            let trs: Vec<String> = tr.iter().map(|x| format!("({:.1e} {:.1e} {:.1e})", x[0], x[1], x[2])).collect();
            let crank = s.mechanisms.first().map_or(f64::NAN, |k| k.theta.to_degrees().rem_euclid(360.0));
            eprintln!(
                "pas {steps} t {:.5} dt {:.2e} angle {crank:.1}° : {rb} refaits, {} Newton {} ; {cap} plafonds ; p max {pm:.3e} en ({i}, {j}) corps {:.4} gaz {:.3} ouvertures u {:.3} {:.3} v {:.3} {:.3}",
                s.time,
                s.last_dt,
                s.last_newton_iters,
                trs.join(" "),
                s.body_frac.get(cm).copied().unwrap_or(0.0),
                gas,
                s.u_open(i, j),
                s.u_open(i + 1, j),
                s.v_open(i, j),
                s.v_open(i, j + 1)
            );
            eprintln!("    maille {cm} : 1 − corps {:.3e}, trace {}", 1.0 - s.body_frac.get(cm).copied().unwrap_or(0.0), s.body_trace(cm));
        }
    }
    let s = &r.sim;
    eprintln!(
        "moteur, {t_end} s : {steps} pas, {} refaits ({} état, {} Courant), dt min {dt_min:.2e}, p max {p_top:.3e} Pa, {caps} mises à jour plafonnées ; itérations de Newton (pas par nombre) {:?}, {unconverged} pas finis à |Δp| ≥ 1 Pa dont {far} à ≥ 1 kPa ; {:.1} s",
        s.rollbacks,
        s.diag.rollback_state,
        s.diag.rollback_courant,
        newton_hist,
        clock.elapsed().as_secs_f64()
    );
    let m = s.mechanisms.first();
    eprintln!(
        "    vilebrequin : angle {:.1}°, ω {:.3} rad/s",
        m.map_or(f64::NAN, |k| k.theta.to_degrees()),
        m.map_or(f64::NAN, |k| k.omega)
    );
}

#[test]
fn joints_and_springs_are_posed_by_the_protocol_and_measured() {
    // bras d'acier suspendu à une articulation au décor, disque au bout d'une tige sans masse, ressort horizontal au repos à la
    // pose : à l'équilibre au départ, l'articulation porte le poids des deux corps ; puis on écarte le ressort (le disque tiré de
    // côté se met à osciller) — les liaisons tiennent, les relevés sont ceux des liaisons
    let text = "départ scénario \"cuve vide\" grille 40 x 40 maille 1 cm
corps rect (0.195, 0.25) (0.205, 0.35) \"acier\" libre nom \"bras\"
corps disque (0.2, 0.2) rayon 1 cm \"acier\" libre nom \"masse\"
liaison articulation entre \"bras\" et décor en (0.2, 0.35) nom \"épaule\"
liaison tige entre \"bras\" (0.2, 0.25) et \"masse\" nom \"tige\"
ressort entre \"masse\" et décor (0.3, 0.2) raideur 500 longueur 8 cm nom \"r\"
mesurer toutes les 10 ms : liaison \"épaule\" fy, liaison \"tige\" force, ressort \"r\" tension, ressort \"r\" longueur, ressort \"r\" énergie, corps \"masse\" fx liaisons
simuler 0.3 s
";
    let r = run(text, None);
    let s = &r.sim;
    assert_eq!((s.joints.len(), s.springs.len()), (2, 1));
    let weight = 9.81 * (s.body_mass(0) + s.body_mass(1));
    // au départ (relevé à t = 0) : le ressort tire de 2 cm × 500 = 10 N/m vers le décor (+x) ; au premier relevé après un pas
    // (10 ms), l'articulation porte le poids (les corps ne font que commencer à bouger) et le ressort tire le disque vers +x
    let tension = r.rows[0][column(&r, "ressort r tension (N/m)")];
    assert!((tension - 10.0).abs() < 1e-9, "tension du ressort au départ {tension}");
    let next = &r.rows[1];
    let fy = next[column(&r, "liaison épaule fy (N/m)")];
    assert!((fy / weight - 1.0).abs() < 0.02, "l'articulation porte {fy} N/m pour un poids de {weight}");
    let fx_links = next[column(&r, "corps masse fx liaisons (N/m)")];
    assert!(fx_links > 0.0, "le ressort et la tige tirent le disque vers +x : {fx_links}");
    for row in &r.rows {
        for v in row {
            assert!(v.is_finite(), "relevé non fini : {row:?}");
        }
    }
    // les liaisons tiennent ; le ressort a oscillé (sa longueur a changé)
    let err = super::mp_links::constraint_error(&s.bodies, &s.joints, &[0, 1], 0.1);
    let cl = column(&r, "ressort r longueur (m)");
    let (lo, hi) = r.rows.iter().fold((f64::MAX, f64::MIN), |(l, h), row| (l.min(row[cl]), h.max(row[cl])));
    eprintln!("bras, tige et ressort : articulation {fy:.3} N/m (poids {weight:.3}), ressort {tension:.3} N/m, longueur {lo:.4} à {hi:.4} m, écart aux liaisons {err:.1e}");
    assert!(err < 1e-9, "liaisons ouvertes : {err}");
    assert!(lo < 0.098 && hi > 0.099, "le ressort ne bouge pas : {lo} … {hi}");
}

#[test]
fn joint_and_spring_lines_report_their_mistakes() {
    for (bad, what) in [
        ("liaison articulation entre 1 et décor", "se pose en un point"),
        ("liaison glissière entre 1 et décor en (0.1, 0.1)", "il faut son axe"),
        ("liaison pivot glissant entre 1 et décor en (0.1, 0.1)", "il faut son axe"),
        ("liaison tige entre 1 et 2 en (0.1, 0.1)", "d'un point à l'autre"),
        ("liaison rapport entre 1 et 2", "rapport k"),
        ("liaison soudure entre 1 (0.1, 0.1) et 2", "un seul point"),
        ("liaison bielle entre 1 et 2", "inconnue"),
        ("liaison articulation 1 et 2 en (0.1, 0.1)", "entre"),
        ("liaison articulation entre 1 et 2 en (0.1, 0.1) longueur 3 cm", "pour une tige"),
        ("ressort entre 1 et décor (0.1, 0.1)", "raideur k"),
        ("ressort entre 1 et décor (0.1, 0.1) raideur -3", "positif"),
        ("amortisseur entre 1 et décor (0.1, 0.1) raideur 3 amortissement 2", "n'a que"),
        ("ressort de torsion entre 1 (0.1, 0.1) et 2 raideur 2", "pas de point"),
        ("ressort de flexion entre 1 et 2 raideur 2", "ressort de torsion"),
        ("corde entre 1 et 2 longueur 3 cm", "raideur k"),
    ] {
        let e = parse_all(&format!("départ scénario \"cuve vide\"\n{bad}\n")).unwrap_err();
        assert!(e[0].line == 2 && e[0].msg.contains(what), "{bad} : {e:?}");
    }
    // noms désignés sans leur ligne
    let e = parse_all("départ scénario \"cuve vide\"\nmesurer toutes les 10 ms : liaison \"x\" fx, ressort \"y\" tension\n").unwrap_err();
    assert!(e.iter().any(|e| e.msg.contains("aucune liaison ne s'appelle « x »")) && e.iter().any(|e| e.msg.contains("aucun ressort ne s'appelle « y »")), "{e:?}");
    // au départ : deux corps fixes, un corps qui n'existe pas
    for (bad, what) in [
        ("corps disque (0.1, 0.1) rayon 1 cm \"acier\"\nliaison articulation entre 1 et décor en (0.1, 0.12)", "au moins un corps « libre »"),
        ("corps disque (0.1, 0.1) rayon 1 cm \"acier\" libre\nliaison soudure entre 1 et 2", "aucun corps « 2 »"),
        ("corps disque (0.1, 0.1) rayon 1 cm \"acier\" libre\nressort entre 1 et décor raideur 10", "point d'attache"),
    ] {
        let text = format!("départ scénario \"cuve vide\" grille 20 x 20 maille 1 cm\n{bad}\nsimuler 1 ms\n");
        let e = match Runner::new(proto(&text), Path::new("."), None, Some(false)) {
            Err(e) => e,
            Ok(mut r) => match r.advance(Duration::from_secs(60)).clone() {
                RunState::Failed(e) => e,
                s => panic!("{bad} : accepté ({s:?})"),
            },
        };
        assert!(e.contains(what), "{bad} : {e}");
    }
}

#[test]
fn a_weld_and_a_slider_without_a_point_hold_their_bodies_as_they_are_posed() {
    // sans « en », une soudure tient ses deux corps au centre du second, une glissière au décor passe par le centre du corps : la
    // pose de départ vérifie déjà la liaison, rien ne saute ; le couple soudé tombe d'un bloc, le disque sur sa glissière
    // verticale tombe sans dériver
    let text = "départ scénario \"cuve vide\" grille 40 x 40 maille 1 cm
corps disque (0.1, 0.3) rayon 1 cm \"acier\" libre nom \"a\"
corps rect (0.15, 0.29) (0.19, 0.31) \"acier\" libre nom \"b\"
liaison soudure entre \"a\" et \"b\"
corps disque (0.3, 0.3) rayon 1 cm \"acier\" libre nom \"c\"
liaison glissière entre \"c\" et décor angle 90
simuler 50 ms
";
    let r = run(text, None);
    let s = &r.sim;
    let (pa, pb, pc) = (s.bodies[0].pos, s.bodies[1].pos, s.bodies[2].pos);
    let d = (pb[0] - pa[0]).hypot(pb[1] - pa[1]);
    let err = super::mp_links::constraint_error(&s.bodies, &s.joints, &[0, 1, 2], 0.1);
    eprintln!("soudure sans point : écart {:.1e} m, glissière : x {:.6} ; chute {:.4} m ; écart aux liaisons {err:.1e}", d - 0.07, pc[0], 0.3 - pc[1]);
    assert!((d - 0.07).abs() < 1e-9 && (s.bodies[1].angle - s.bodies[0].angle).abs() < 1e-9, "la soudure a bougé : {d}");
    assert!((pc[0] - 0.3).abs() < 1e-9 && s.bodies[2].angle.abs() < 1e-9, "la glissière dérive : {pc:?}");
    assert!(0.3 - pc[1] > 0.01 && 0.3 - pa[1] > 0.01, "rien ne tombe");
    assert!(err < 1e-9, "{err}");
}

#[test]
fn the_settings_table_is_consistent_with_the_solver_defaults() {
    // noms et autres noms uniques ; chaque valeur par défaut du solveur dans ses bornes ; lecture puis écriture sans changement
    use super::mp_settings::{find, table};
    let mut sim = build_scenario(MpScenario::DamBreak, 8, 6, 0.01, 9.81);
    let mut seen = std::collections::HashSet::new();
    for (k, s) in table().iter().enumerate() {
        for n in std::iter::once(&s.name).chain(s.aliases.iter()) {
            assert!(seen.insert(super::mp_experiment::norm(n).replace(['_', ' '], "")), "nom en double : {n}");
            assert_eq!(find(n).map(|f| f.0), Some(k), "{n}");
        }
        let v = (s.get)(&sim);
        s.check(v).unwrap_or_else(|e| panic!("défaut hors bornes : {e}"));
        (s.set)(&mut sim, v);
        assert_eq!((s.get)(&sim).to_bits(), v.to_bits(), "{}", s.name);
        assert!(s.name.len() < 40 && !s.help.is_empty() && !s.label.is_empty());
    }
    assert_eq!(find("Tension de surface").map(|f| f.1.name), Some("tension_de_surface"));
    assert_eq!(find("changements d'état").map(|f| f.1.name), Some("changements_d_état"));
    assert!(find("cfll").is_none());
}

#[test]
fn every_setting_is_documented_in_experiences_md() {
    let doc = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/EXPERIENCES.md")).unwrap();
    for s in super::mp_settings::table() {
        assert!(doc.contains(&format!("`{}`", s.name)), "réglage « {} » absent de EXPERIENCES.md", s.name);
    }
}

#[test]
fn settings_are_read_checked_and_applied_at_their_time() {
    // réglages au départ et datés, noms en plusieurs mots, unités, « infini », valeur calculée ; le journal les note ;
    // réglages.exp, écrit au premier « simuler », se relit et redonne les réglages de cet instant
    let text = "départ scénario \"cuve vide\" grille 16 x 12
réglage cfl = 0.25
réglage tension de surface = non
réglage Échange_entre_phases = infini
réglage pas max = 2 ms
réglage itérations pression = 800
réglage surchauffe nucléation = 6 K
réglage cfl_grains = 0.3
réglage limite vitesse = 3600 km/h
soit k = 0.7
réglage cfl_capillaire = {k / 2}
à 5 ms : réglage cfl = 0.1
simuler 10 ms
";
    let p = proto(text);
    let acts: Vec<&Action> = p.steps.iter().filter_map(|(s, _)| if let Step::Do(a) = s { Some(a) } else { None }).collect();
    let set = |a: &Action| match a {
        Action::Setting { index, value } => Some((super::mp_settings::table()[*index].name, *value)),
        _ => None,
    };
    assert_eq!(set(acts[0]), Some(("cfl", 0.25)));
    assert_eq!(set(acts[1]), Some(("tension_de_surface", 0.0)));
    assert_eq!(set(acts[2]), Some(("échange_entre_phases", f64::INFINITY)));
    assert_eq!(set(acts[3]), Some(("pas_max", 0.002)));
    assert!(matches!(set(acts[7]), Some(("limite_vitesse", v)) if (v - 1000.0).abs() < 1e-9));
    let out = tmp_dir("reglages");
    let r = run(text, Some(out.clone()));
    let s = &r.sim;
    assert_eq!((s.cfl, s.surface_tension, s.dt_max, s.pressure_max_iter), (0.1, false, 0.002, 800));
    assert_eq!((s.phase_heat_exchange, s.nucleation_superheat, s.cfl_grains), (f64::INFINITY, 6.0, 0.3));
    assert!((s.speed_limit - 1000.0).abs() < 1e-9, "{}", s.speed_limit);
    assert!((s.cap_safety - 0.35).abs() < 1e-15, "{}", s.cap_safety);
    let log = r.log.join("\n");
    assert!(log.contains("réglage cfl = 0.1") && log.contains("réglages autres que par défaut : cfl = 0.25"), "{log}");
    let file = std::fs::read_to_string(out.join("réglages.exp")).unwrap();
    assert!(file.contains("réglage cfl = 0.25   # défaut : 0.4"), "{file}");
    assert!(file.contains("réglage multigrille = oui   # CPU seulement"), "{file}");
    let again = run(&format!("départ scénario \"cuve vide\" grille 16 x 12\n{file}\nsimuler 1 ms\n"), None);
    for t in super::mp_settings::table() {
        let want = if t.name == "cfl" { 0.25 } else { (t.get)(s) };
        assert_eq!((t.get)(&again.sim).to_bits(), want.to_bits(), "{}", t.name);
    }
    let _ = std::fs::remove_dir_all(&out);
    // erreurs à la lecture, avec leur ligne
    for (bad, what) in [
        ("réglage cfll = 0.3", "inconnu : cfl"),
        ("réglage nimporte = 1", "inconnu ; réglages : cfl,"),
        ("réglage cfl = 3", "entre 0.01 et 1"),
        ("réglage cfl 0.3", "il faut « = »"),
        ("réglage viscosité = 0.5", "oui ou non"),
        ("réglage viscosité = bof", "oui ou non"),
        ("réglage itérations pression = 10.5", "nombre entier"),
        ("réglage surchauffe nucléation = 4 °C", "écart de température, en K"),
        ("réglage cfl = infini", "valeur du réglage « cfl »"),
        ("réglage pas max = 2 m", "il faut ici une durée"),
        ("réglage = 2", "nom du réglage"),
    ] {
        let e = parse(&format!("départ scénario \"cuve vide\"\n{bad}\n"), None).unwrap_err();
        assert!(e[0].line == 2 && e[0].msg.contains(what), "{bad} : {e:?}");
    }
}

#[test]
fn kinetic_heat_and_the_new_courant_numbers_are_kept_in_saved_states() {
    let mut sim = build_scenario(MpScenario::DamBreak, 8, 6, 0.01, 9.81);
    (sim.kinetic_heat, sim.cfl_bodies, sim.spring_steps, sim.cfl_grains) = (false, 0.07, 40.0, 0.25);
    let bytes = super::mp_state::state_to_bytes(&sim, None, None, None).unwrap();
    let back = super::mp_state::state_from_bytes(&bytes).unwrap().sim;
    assert_eq!((back.kinetic_heat, back.cfl_bodies, back.spring_steps, back.cfl_grains), (false, 0.07, 40.0, 0.25));
}

#[test]
fn the_gpu_takes_the_courant_number_of_a_protocol() {
    // le pas du GPU suit « réglage cfl » (les paramètres du GPU sont refaits du solveur à chaque pas)
    let probe = build_scenario(MpScenario::DamBreak, 40, 30, 0.01, 9.81);
    if super::mp_gpu_tests::gpu_or_skip(&probe).is_none() {
        return;
    }
    let dt = |cfl: f64| {
        let text = format!("départ scénario \"barrage\" grille 40 x 30\nréglage cfl = {cfl}\nsimuler 60 ms\n");
        let mut r = Runner::new(proto(&text), Path::new("."), None, Some(true)).unwrap();
        assert!(r.gpu.is_some(), "{}", r.log.join("\n"));
        run_to_end(&mut r);
        let (dt, u) = (r.gpu.as_ref().unwrap().last.dt, r.sim.max_speed());
        eprintln!("cfl {cfl} : dernier pas {dt:.3e} s, |u| max {u:.3} m/s, Courant {:.3}", u * dt / 0.01);
        u * dt / 0.01
    };
    let (c4, c1) = (dt(0.4), dt(0.1));
    assert!(c1 < 0.13 && c4 > 0.2 && c4 < 0.5, "Courant {c4} et {c1}");
}

#[test]
#[ignore]
fn print_settings_table() {
    // tableau des réglages de EXPERIENCES.md (« Réglages du solveur »), défauts d'une scène avec réactions (rayonnement actif)
    let sim = build_scenario(MpScenario::DamBreak, 8, 6, 0.01, 9.81);
    let mut d = MultiphaseSim::new(1, 1, sim.dx, sim.reg.clone(), sim.ambient_phase);
    d.radiation = true;
    println!("{}", super::mp_settings::markdown_table(&d));
}

#[test]
fn supersonic_boundaries_are_read_and_applied() {
    // entrée supersonique (vitesse, température et pression imposées) et sortie libre : lecture, journal, état du solveur ; le
    // canal, parti de 0.9 bar, prend l'état de l'entrée (Mach 2) et le garde : rien ne remonte de la sortie
    let text = "départ scénario \"cuve vide\" grille 40 x 4 maille 1 cm gravité 0
réglage cfl acoustique = 0.5
réglage limite vitesse = 3000 m/s
bord gauche entrée (686, 0) m/s à 20 °C à 1 bar \"air\"
bord droite sortie libre
bord haut mur
remplir partout avec \"air\" à 20 °C à 0.9 bar
vitesse partout (686, 0) m/s
simuler 2 ms
";
    let p = proto(text);
    let acts: Vec<&Action> = p.steps.iter().filter_map(|(s, _)| if let Step::Do(a) = s { Some(a) } else { None }).collect();
    assert!(acts.iter().any(|a| matches!(a, Action::Boundary { side: 0, spec: BoundarySpec::Inlet { p: Some(p), .. } } if *p == 1e5)));
    assert!(acts.iter().any(|a| matches!(a, Action::Boundary { side: 1, spec: BoundarySpec::FreeOutlet })));
    let r = run(text, None);
    let s = &r.sim;
    let inl = s.inlet[0].unwrap();
    assert!(inl.p == 1e5 && !inl.free && s.inlet[1].unwrap().free, "{:?} {:?}", s.inlet[0], s.inlet[1]);
    let log = r.log.join("\n");
    assert!(log.contains("bord gauche : entrée à (686, 0) m/s sous 100000 Pa") && log.contains("bord droite : sortie libre"), "{log}");
    // écoulement uniforme gardé : pression et vitesse au milieu du canal
    let c = s.idx(20, 2);
    let u = 0.5 * (s.u[s.uidx(20, 2)] + s.u[s.uidx(21, 2)]);
    let worst = (0..s.nx).map(|i| (s.p[s.idx(i, 2)] / 1e5 - 1.0).abs()).fold(0.0, f64::max);
    eprintln!("canal à Mach 2 : p {:.1} Pa, u {u:.2} m/s, écart de pression le plus grand {worst:.1e}", s.p[c]);
    // (au milieu : l'état d'entrée à 1e-7 ; le départ à 0.9 bar sorti, il en reste 1e-4 au plus)
    assert!((s.p[c] / 1e5 - 1.0).abs() < 1e-6 && (u / 686.0 - 1.0).abs() < 1e-6, "p {}, u {u}", s.p[c]);
    assert!(worst < 1e-3, "écart de pression {worst}");
}

/// mesure de la dernière ligne des relevés, par nom de colonne
fn last_col(r: &Runner, name: &str) -> f64 {
    let k = r.columns.iter().position(|c| c.starts_with(name)).unwrap_or_else(|| panic!("colonne {name} : {:?}", r.columns));
    r.rows.last().unwrap()[k]
}

#[test]
fn a_motor_drives_its_joint_at_its_speed_and_a_torque_accelerates_it() {
    // moteur à 60 tr/min sur une articulation au décor : la roue tourne d'un demi-tour en 0.5 s, exactement ; un couple de 0.1 N
    // sur une roue libre lui donne α = τ / I (dans l'air : à 1 % près) ; un moteur de glissière pousse un bloc à 5 cm/s
    let text = "départ scénario \"cuve vide\" grille 40 x 40 maille 1 cm gravité 9.81
corps disque (0.1, 0.25) rayon 3 cm \"acier\" libre nom \"roue\"
liaison articulation entre décor et \"roue\" en (0.1, 0.25) moteur 60 tr/min nom \"axe\"
corps disque (0.3, 0.25) rayon 3 cm \"acier\" libre nom \"volant\"
liaison articulation entre décor et \"volant\" en (0.3, 0.25) couple 0.1
corps rect (0.05, 0.05) (0.09, 0.07) \"acier\" libre nom \"chariot\"
liaison glissière entre décor et \"chariot\" angle 0 moteur 5 cm/s
mesurer toutes les 0.1 s : corps \"roue\" angle, corps \"volant\" rotation, corps \"chariot\" x, liaison \"axe\" couple
simuler 0.5 s
";
    let r = run(text, None);
    let s = &r.sim;
    let (roue, volant, chariot) = (&s.bodies[0], &s.bodies[1], &s.bodies[2]);
    let inertia = s.body_mass3(1)[2];
    let alpha = 0.1 / inertia;
    eprintln!(
        "moteur : angle {:.9} rad (π), couple {:.3e} N ; volant ω {:.4} rad/s (τ/I t = {:.4}) ; chariot x {:.6} m (0.095)",
        roue.angle, last_col(&r, "liaison axe couple"), volant.omega, alpha * s.time, chariot.pos[0]
    );
    assert!((roue.angle - std::f64::consts::PI).abs() < 1e-6, "angle {}", roue.angle);
    assert!((volant.omega / (alpha * s.time) - 1.0).abs() < 0.01, "ω {} pour {}", volant.omega, alpha * s.time);
    assert!((chariot.pos[0] - 0.095).abs() < 1e-6 && (chariot.pos[1] - 0.06).abs() < 1e-6, "chariot {:?}", chariot.pos);
}

#[test]
fn a_hinged_bar_stops_on_its_limit_and_rebounds_with_its_restitution() {
    // barre articulée à un bout, posée à l'horizontale : elle tombe de 45° jusqu'à sa butée et rebondit à la vitesse e × celle
    // du choc (rebond 0.5) ; elle ne passe pas la butée de plus d'un degré
    let text = "départ scénario \"cuve vide\" grille 40 x 40 maille 1 cm gravité 9.81
corps rect (0.1, 0.25) (0.3, 0.26) \"acier\" libre nom \"barre\"
liaison articulation entre décor et \"barre\" en (0.1, 0.255) butées -45 0 rebond 0.5 nom \"charnière\"
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    r.advance(Duration::from_millis(1));
    let s = &mut r.sim;
    let (mut lowest, mut w_in, mut w_out) = (0.0f64, 0.0f64, 0.0f64);
    let mut hit = false;
    while s.time < 0.4 {
        let w0 = s.bodies[0].omega;
        s.step();
        let (a, w) = (s.bodies[0].angle, s.bodies[0].omega);
        lowest = lowest.min(a);
        if !hit && w0 < 0.0 && w >= 0.0 {
            // premier retournement : la vitesse du choc est la plus grande atteinte en descendant
            hit = true;
        }
        if !hit {
            w_in = w_in.min(w);
        } else if w > w_out {
            w_out = w;
        }
        if hit && w < w_out {
            break;
        }
    }
    eprintln!("butée : angle le plus bas {:.3}°, ω au choc {w_in:.3}, au rebond {w_out:.3} rad/s (rapport {:.3})", lowest.to_degrees(), -w_out / w_in);
    assert!(hit, "la barre n'a pas rebondi");
    assert!(lowest.to_degrees() > -46.0, "la barre passe la butée : {}°", lowest.to_degrees());
    assert!((-w_out / w_in - 0.5).abs() < 0.1, "rebond {} pour 0.5", -w_out / w_in);
}

#[test]
fn dry_friction_holds_a_joint_under_its_torque_and_lets_it_slip_beyond() {
    // barre horizontale articulée à un bout : la pesanteur y fait 15.4 N de couple ; un frottement de 20 N la tient (elle ne
    // bouge pas en 0.1 s), un frottement de 10 N la laisse partir — un pas après (le décollage se lit sur l'effort qui la tenait) —
    // à α = (15.4 − 10) / I, relevé entre 40 et 80 ms
    let run_with = |f: f64| {
        let text = format!(
            "départ scénario \"cuve vide\" grille 40 x 40 maille 1 cm gravité 9.81
corps rect (0.1, 0.25) (0.3, 0.26) \"acier\" libre nom \"barre\"
liaison articulation entre décor et \"barre\" en (0.1, 0.255) frottement {f}
pas max 2 ms
mesurer toutes les 40 ms : corps \"barre\" rotation
simuler 80 ms
"
        );
        run(&text, None)
    };
    let held = run_with(20.0);
    let a_held = held.sim.bodies[0].angle;
    let slips = run_with(10.0);
    let s = &slips.sim;
    let m = s.body_mass3(0)[0];
    let i_end = s.body_mass3(0)[2] + m * 0.1f64.powi(2);
    let g_torque = m * 9.81 * 0.1;
    let alpha = (g_torque - 10.0) / i_end;
    let w: Vec<f64> = slips.rows.iter().map(|r| -r[2].to_radians()).collect();
    let alpha_sim = (w[2] - w[1]) / 0.04;
    eprintln!("frottement : 20 N → {:.2e}° ; 10 N → α {alpha_sim:.3} rad/s² ({alpha:.3}), couple de pesanteur {g_torque:.2} N", a_held.to_degrees());
    assert!(a_held.to_degrees().abs() < 1e-6, "la barre tenue bouge de {}°", a_held.to_degrees());
    assert!((alpha_sim / alpha - 1.0).abs() < 0.03, "α {alpha_sim} pour {alpha}");
}

#[test]
fn a_joint_breaks_beyond_its_strength_and_a_rule_can_undo_one() {
    // un bloc soudé au décor par une soudure de 50 N/m de résistance (son poids : 61 N/m) se détache tout de suite (journal) ;
    // un autre, tenu par une goupille, ne tombe qu'après « défaire liaison » à 0.1 s
    let text = "départ scénario \"cuve vide\" grille 40 x 40 maille 1 cm gravité 9.81
corps rect (0.05, 0.3) (0.1, 0.32) \"acier\" libre nom \"faible\"
liaison soudure entre décor et \"faible\" rupture 50 nom \"colle\"
corps rect (0.25, 0.3) (0.3, 0.32) \"acier\" libre nom \"tenu\"
liaison soudure entre décor et \"tenu\" nom \"goupille\"
à 0.1 s : défaire liaison \"goupille\"
mesurer toutes les 0.05 s : corps \"tenu\" y
simuler 0.2 s
";
    let r = run(text, None);
    let s = &r.sim;
    let log = r.log.join("\n");
    let ys: Vec<f64> = r.rows.iter().map(|row| row[2]).collect();
    eprintln!("rupture : y du bloc tenu {ys:?} ; faible à {:.4} m", s.bodies[0].pos[1]);
    assert!(log.contains("liaison « colle » rompue (force au-delà de 50 N/m)") && log.contains("défaire liaison"), "{log}");
    assert!(s.joints[0].broken && s.joints[1].broken);
    assert!(s.bodies[0].pos[1] < 0.2, "le bloc faible n'est pas tombé : {}", s.bodies[0].pos[1]);
    assert!((ys[2] - 0.31).abs() < 1e-6 && ys[4] < 0.29, "le bloc tenu : {ys:?}");
}

#[test]
fn the_trebuchet_example_throws_its_ball() {
    // `experiences/trebuchet.exp` sur 1.2 s : la règle défait la fronde à −100°, le boulet part vers la droite à plus de 3 m/s ;
    // les butées tiennent le bras (150° après sa pose, à 35° : −115°, au degré près)
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("experiences");
    let text = std::fs::read_to_string(dir.join("trebuchet.exp")).unwrap();
    let text = text.replace("paramètre DUREE = 2.5 s", "paramètre DUREE = 1.2 s");
    let mut r = Runner::new(parse_all_in(&text, &dir).unwrap().remove(0), &dir, None, Some(false)).unwrap();
    run_to_end(&mut r);
    let s = &r.sim;
    let fronde = s.joints.iter().position(|j| j.name == "fronde").unwrap();
    let (k_arm, k_ball) = (s.body_named("bras").unwrap(), s.body_named("boulet").unwrap());
    let arm_min = r.rows.iter().map(|row| row[2]).fold(f64::MAX, f64::min);
    let vx_max = r.rows.iter().map(|row| row[5]).fold(f64::MIN, f64::max);
    eprintln!(
        "trébuchet : fronde défaite {}, bras au plus bas {arm_min:.1}°, boulet en ({:.2}, {:.2}) m, vx max {vx_max:.2} m/s",
        s.joints[fronde].broken, s.bodies[k_ball].pos[0], s.bodies[k_ball].pos[1]
    );
    assert!(s.joints[fronde].broken, "la fronde tient encore");
    assert!(vx_max > 3.0 && s.bodies[k_ball].pos[0] > 1.8, "le boulet ne part pas : vx {vx_max}, x {}", s.bodies[k_ball].pos[0]);
    assert!(arm_min > -116.5, "le bras passe sa butée : {arm_min}°");
    let _ = k_arm;
}

#[test]
fn polygon_zones_and_smooth_polygons() {
    use super::mp_ib::SmoothShape;
    // zone polygone : les mailles dont le centre est dedans (triangle rectangle de 10.5 cm de côté sur des mailles de 1 cm :
    // i + j ≤ 9, 55 mailles), réécrite à l'identique
    let z = Zone::Polygone(vec![[0.0, 0.0], [0.105, 0.0], [0.0, 0.105]]);
    assert_eq!(z.cells(20, 20, 0.01).len(), 55);
    let text = format!("départ scénario \"cuve vide\"\nremplir {} avec \"eau\"\n", zone_text(&z));
    assert!(matches!(&proto(&text).steps[0].0, Step::Do(Action::Fill { zone, .. }) if *zone == z));
    // distance signée d'un polygone non convexe (un L) : négative dedans, la distance au bord le plus proche
    let l = SmoothShape::polygon(&[[0.0, 0.0], [0.3, 0.0], [0.3, 0.1], [0.1, 0.1], [0.1, 0.3], [0.0, 0.3]]).unwrap();
    assert!((l.sdf(0.05, 0.2) + 0.05).abs() < 1e-12 && (l.sdf(0.2, 0.2) - 0.1).abs() < 1e-12);
    assert!((l.sdf(0.2, 0.05) + 0.05).abs() < 1e-12 && (l.sdf(0.4, 0.05) - 0.1).abs() < 1e-12);
    // un rectangle lisse posé en polygone donne le même écoulement qu'en rectangle : leurs distances signées sont égales à 3e-17
    // près (obstacle dans un courant d'air lent, Re ≈ 7, sillage stable ; à 5 cm/s, Re ≈ 170, le sillage instable amplifiait ces
    // arrondis jusqu'à 2 cm/s en 0.2 s)
    let flow = |shape: &str| {
        let text = format!(
            "départ scénario \"cuve vide\" grille 40 x 20 maille 1 cm gravité 0
remplir partout avec \"air\" à 20 °C
bord haut mur
bord gauche entrée (0.002, 0) m/s à 20 °C \"air\"
bord droite ouvert
solide {shape} \"acier\" lisse
simuler 0.2 s
"
        );
        run(&text, None).sim
    };
    // (bords hors des centres de faces : sur eux, la distance signée vaut 0 ou ±1e-18 selon la forme)
    let (a, b) = (flow("rect (0.103, 0.072) (0.146, 0.123)"), flow("polygone (0.103, 0.072) (0.146, 0.072) (0.146, 0.123) (0.103, 0.123)"));
    let du = a.u.iter().zip(&b.u).chain(a.v.iter().zip(&b.v)).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
    let umax = a.u.iter().map(|x| x.abs()).fold(0.0, f64::max);
    eprintln!("rectangle lisse en polygone : écart de vitesse {du:.2e} m/s (vitesse max {umax:.3})");
    assert!(umax > 0.0015 && du < 1e-9 * umax, "écart {du}");
    // bords droits sur les centres des faces (y = 7.5 et 12.5 mailles) : les faces du bord prennent la vitesse de la paroi (le
    // forçage y divisait 0 par 0 : vitesse NaN et premier pas qui divergeait)
    for shape in ["rect (0.1, 0.075) (0.145, 0.125)", "polygone (0.1, 0.075) (0.145, 0.075) (0.145, 0.125) (0.1, 0.125)"] {
        let s = flow(shape);
        assert!(s.u.iter().chain(&s.v).all(|x| x.is_finite()) && (s.time - 0.2).abs() < 1e-9, "{shape}");
    }
}

/// Vidéo MP4 (ffmpeg) : un nom sans extension donne un MP4 quand ffmpeg est là (« .gif » le refuse) ; le fichier est un MP4
/// (boîte « ftyp ») et le journal compte ses images. Sans ffmpeg (`mp_video::ffmpeg`), l'essai ne vérifie que le repli en GIF.
#[test]
fn a_protocol_films_mp4_videos_with_ffmpeg() {
    let dir = std::env::temp_dir().join(format!("fluid_sim_mp4_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let text = "départ scénario \"Rupture de barrage\" grille 40 x 30 maille 1 cm\nvidéo \"m\" 10 ms\nvidéo \"g.gif\" 10 ms\nsimuler 50 ms\n";
    let mut r = Runner::new(proto(text), Path::new("."), Some(dir.clone()), Some(false)).unwrap();
    run_to_end(&mut r);
    assert!(dir.join("g.gif").exists());
    eprintln!("ffmpeg : {:?}", super::mp_video::ffmpeg());
    if super::mp_video::ffmpeg().is_some() {
        let b = std::fs::read(dir.join("m.mp4")).unwrap();
        eprintln!("m.mp4 : {} octets", b.len());
        assert!(b.len() > 1000 && &b[4..8] == b"ftyp", "{} octets", b.len());
        assert!(r.log.iter().any(|l| l.contains("vidéo « m » : 6 images") && l.contains("m.mp4")), "{}", r.log.join("\n"));
    } else {
        assert!(dir.join("m.gif").exists());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Micro (FORLATER.md A4) : la pression d'un point relevée à chaque pas, puis spectre, WAV et niveau au journal ; le WAV est écrit.
#[test]
fn a_microphone_records_every_step_and_writes_a_wav() {
    let dir = std::env::temp_dir().join(format!("fluid_sim_micro_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let text = "départ scénario \"cuve vide\" grille 20 x 10 maille 1 cm gravité 0\nremplir rect (0, 0) (0.05, 0.1) avec \"air\" à 20 °C à 1.1 bar\nréglage pas max = 0.02 ms\nmicro (0.15, 0.05) \"m\"\nsimuler 2 ms\n";
    let mut r = Runner::new(proto(text), Path::new("."), Some(dir.clone()), Some(false)).unwrap();
    run_to_end(&mut r);
    let steps = r.sim.steps_done();
    let line = r.log.iter().find(|l| l.contains("micro « m » en (0.15, 0.05)")).unwrap_or_else(|| panic!("{}", r.log.join("\n")));
    assert!(line.contains(&format!(": {steps} relevés")) && line.contains("son-m.wav"), "{line} ({steps} pas)");
    let w = std::fs::read(dir.join("son-m.wav")).unwrap();
    assert_eq!(&w[..4], b"RIFF");
    let _ = std::fs::remove_dir_all(&dir);
}


/// Grille chaude (tube de Rijke) : la puissance cédée par maille suit la loi de King, π k Nu (T_s − T)/(e dx) par kelvin et par m³
/// (Nu de Collis & Williams au Reynolds du fil), le coefficient suit la vitesse avec le retard des fils τ = 0.2 d/|u|, la chaleur
/// est comptée dans les apports ; « éteinte » la retire.
#[test]
fn a_hot_gauze_gives_heat_by_kings_law_with_the_lag_of_its_wires() {
    use super::mp_cells::MpEffect;
    let text = "départ scénario \"cuve vide\" grille 10 x 4 maille 5 mm gravité 0
remplir partout avec \"air\" à 20 °C
grille chaude rect (0.02, 0) (0.025, 0.02) à 900 K fils 0.3 mm écart 1 mm
";
    let (mut s, _, _) = initial_state(&proto(text), Path::new(".")).unwrap();
    let cells: Vec<usize> = (0..s.nx * s.ny).filter(|&c| matches!(s.special[c], Some(MpEffect::HotGauze { .. }))).collect();
    assert_eq!(cells.len(), 4, "une colonne de 4 mailles");
    s.u.iter_mut().for_each(|u| *u = 1.0);
    let king = |s: &super::multiphase::MultiphaseSim, c: usize, speed: f64| {
        let re = s.rho_mix[c] * speed * 0.3e-3 / s.mu_cell[c];
        std::f64::consts::PI * s.k_cell[c] * (0.24 + 0.56 * re.powf(0.45)) / (1e-3 * s.dx)
    };
    let (dt, c) = (1e-7, cells[0]);
    let (e0, t0) = (s.energy_input, s.temp[c]);
    s.heat_hot_gauzes(dt);
    let g = king(&s, c, 1.0);
    let q = (s.energy_input - e0) / (cells.len() as f64 * s.dx * s.dx * dt);
    eprintln!("grille chaude à 1 m/s : {q:.4e} W/m³ pour {:.4e} (h = {g:.4e} W/(m³·K))", g * (900.0 - t0));
    assert!((q / (g * (900.0 - t0)) - 1.0).abs() < 1e-3, "puissance {q} pour {}", g * (900.0 - t0));
    // vitesse doublée : le coefficient suit avec le retard τ = 0.2 d/|u| = 30 µs
    s.u.iter_mut().for_each(|u| *u = 2.0);
    let h_of = |s: &super::multiphase::MultiphaseSim| match s.special[c] {
        Some(MpEffect::HotGauze { h, .. }) => h,
        _ => f64::NAN,
    };
    let dt2: f64 = 30e-6;
    let h0 = h_of(&s);
    s.heat_hot_gauzes(dt2);
    let g2 = king(&s, c, 2.0);
    let expect = g2 + (h0 - g2) * (-dt2 / (0.2 * 0.3e-3 / 2.0)).exp();
    assert!((h_of(&s) / expect - 1.0).abs() < 1e-9 && h_of(&s) > h0 && h_of(&s) < g2, "h {} pour {expect} (de {h0} vers {g2})", h_of(&s));
    // éteinte
    let off = proto("départ scénario \"cuve vide\"\ngrille chaude rect (0.02, 0) (0.025, 0.02) éteinte\n");
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    for (st, _) in &off.steps {
        if let Step::Do(a) = st {
            super::mp_experiment::apply_action(&mut r.sim, a, Path::new(".")).unwrap();
        }
    }
    assert!(!r.sim.special.iter().any(|s| matches!(s, Some(MpEffect::HotGauze { .. }))));
    // erreurs de lecture
    for (bad, what) in [("grille chaude partout", "température des fils"), ("grille chaude partout à 900 K fils 2 mm écart 1 mm", "plus fins")] {
        let e = parse_all(&format!("départ scénario \"cuve vide\"\n{bad}\n")).unwrap_err();
        assert!(e[0].msg.contains(what), "{bad} : {e:?}");
    }
}

/// Diagnostic du jet d'une réserve d'air (1.5 bar, 20 °C, 1 maille de 1 cm) dans une boîte d'air à 1 atm : bilan pas à pas de la
/// face de sortie droite (vitesse, pressions de la réserve et des mailles en aval, vitesse de Bernoulli). `cargo test --release
/// reserve_jet_diag -- --ignored --nocapture`
#[test]
#[ignore]
fn reserve_jet_diag() {
    // (maille `MP_RJ_DX` cm, 1 par défaut ; la réserve garde 1 cm de côté)
    let dx: f64 = std::env::var("MP_RJ_DX").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let n = (40.0 / dx).round() as usize;
    let text = format!(
        "départ scénario \"cuve vide\" grille {n} x {n} maille {dx} cm gravité 0
bord haut mur
émetteur rect (0.195, 0.195) (0.205, 0.205) \"air\" à 20 °C à 1.5 bar
simuler 1 s
"
    );
    let mut r = Runner::new(proto(&text), Path::new("."), None, Some(false)).unwrap();
    r.advance(Duration::from_secs(0));
    let s = &mut r.sim;
    // vitesse la plus grande, et pression la plus basse, au fil du remplissage (2 ms)
    let (mut umax, mut pmin, mut tmax) = (0.0f64, f64::MAX, 0.0);
    while s.time < 2e-3 && !s.diverged {
        s.step();
        let u = (0..s.u.len()).map(|k| s.u[k].abs()).chain((0..s.v.len()).map(|k| s.v[k].abs())).fold(0.0f64, f64::max);
        if u > umax {
            umax = u;
            tmax = s.time;
            pmin = (0..s.nx * s.ny).map(|c| s.p[c]).fold(f64::MAX, f64::min);
        }
    }
    eprintln!("maille {dx} cm : vitesse la plus grande {umax:.1} m/s à {:.2} ms (pression la plus basse alors {pmin:.0} Pa) ; {} pas", 1e3 * tmax, s.step_count);
}

/// Diagnostic : tube de 60 cm (maille 1 cm, 4 de haut, murs en haut et en bas) alimenté à gauche par une réserve d'air à 1.5 bar
/// sur toute sa hauteur, ouvert à droite sur 1 atm : vitesse établie le long du tube (isentropique : 250 m/s ; Bernoulli à ρ de la
/// réserve : 237). `cargo test --release reserve_tube_diag -- --ignored --nocapture`
#[test]
#[ignore]
fn reserve_tube_diag() {
    let text = "départ scénario \"cuve vide\" grille 60 x 4 maille 1 cm gravité 0
bord haut mur
bord bas mur
bord gauche mur
bord droite ouvert
émetteur rect (0, 0) (0.01, 0.04) \"air\" à 20 °C à 1.5 bar
simuler 1 s
";
    let mut r = Runner::new(proto(text), Path::new("."), None, Some(false)).unwrap();
    r.advance(Duration::from_secs(0));
    let s = &mut r.sim;
    let j = 1usize;
    let t_end: f64 = std::env::var("MP_RT_T").ok().and_then(|v| v.parse().ok()).unwrap_or(20e-3);
    while s.time < t_end && !s.diverged {
        s.step();
        if s.step_count % 200 == 0 {
            let uf = |i: usize| s.u[s.uidx(i, j)];
            let pc = |i: usize| s.p[s.idx(i, j)];
            let tc = |i: usize| s.temp[s.idx(i, j)];
            eprintln!(
                "t {:.2} ms : u faces 1 {:.1} 2 {:.1} 5 {:.1} 30 {:.1} 59 {:.1} | p 0 {:.0} 1 {:.0} 5 {:.0} 30 {:.0} 59 {:.0} | T 30 {:.1} K",
                1e3 * s.time, uf(1), uf(2), uf(5), uf(30), uf(59), pc(0), pc(1), pc(5), pc(30), pc(59), tc(30)
            );
        }
    }
}
