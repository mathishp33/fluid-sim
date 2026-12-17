//! Réglages du solveur : la table partagée par les protocoles (`réglage <nom> = <valeur>`, mp_script.rs, EXPERIENCES.md) et par la
//! fenêtre multiphasique (section « Tous les réglages »). Chaque réglage donne son nom, son unité, ses bornes, où il agit (CPU et
//! GPU, ou CPU seul) et le champ du solveur qu'il lit et écrit ; une valeur hors bornes est refusée à la lecture du protocole.
//!
//! Les noms s'écrivent sans casse ni accents obligatoires, les mots séparés par des espaces ou par `_` (« tension de surface » =
//! « tension_de_surface ») ; un oui / non pour une loi ou une option, un nombre (avec son unité s'il en a une) sinon.

use super::multiphase::MultiphaseSim;

/// unité d'un réglage numérique (sa valeur est en unités SI)
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Unit {
    /// sans unité
    None,
    /// durée (s ; ms, µs… écrits)
    Seconds,
    /// vitesse (m/s ; km/h… écrits)
    Speed,
    /// ÉCART de température (K seulement : « 4 °C » serait une température, pas un écart)
    KelvinGap,
    /// température (K ; °C écrits)
    Kelvin,
    /// puissance volumique (W/m³)
    Power,
    /// nombre par m³ (sans unité écrite)
    PerM3,
    /// en mailles (sans unité écrite)
    Cells,
}

impl Unit {
    /// unité affichée (vide : sans unité)
    pub fn symbol(self) -> &'static str {
        match self {
            Unit::None => "",
            Unit::Seconds => "s",
            Unit::Speed => "m/s",
            Unit::KelvinGap | Unit::Kelvin => "K",
            Unit::Power => "W/m³",
            Unit::PerM3 => "/m³",
            Unit::Cells => "mailles",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// oui / non (loi active, option)
    Bool,
    /// nombre réel dans [min ; max] (`log` : la fenêtre le règle sur une échelle logarithmique) ; `infinite` : « infini » permis
    Real { min: f64, max: f64, log: bool, infinite: bool },
    /// entier dans [min ; max]
    Int { min: f64, max: f64 },
}

/// où un réglage agit
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Where {
    /// CPU et GPU
    Both,
    /// CPU seulement (sur le GPU, sans effet : le GPU fait autrement, ou la scène qui s'en sert se calcule sur le CPU)
    Cpu,
}

pub struct Setting {
    /// nom écrit dans les protocoles et les copies (mots liés par `_`, accents compris)
    pub name: &'static str,
    /// autres noms acceptés
    pub aliases: &'static [&'static str],
    /// rubrique de la fenêtre et de la documentation
    pub group: &'static str,
    /// libellé de la fenêtre
    pub label: &'static str,
    pub unit: Unit,
    pub kind: Kind,
    pub on: Where,
    /// ce que fait le réglage (bulle d'aide de la fenêtre)
    pub help: &'static str,
    /// valeur du solveur (oui / non : 1 / 0)
    pub get: fn(&MultiphaseSim) -> f64,
    /// pose la valeur (déjà vérifiée : `check`)
    pub set: fn(&mut MultiphaseSim, f64),
}

const fn real(min: f64, max: f64) -> Kind {
    Kind::Real { min, max, log: false, infinite: false }
}

const fn real_log(min: f64, max: f64) -> Kind {
    Kind::Real { min, max, log: true, infinite: false }
}

const fn int(min: f64, max: f64) -> Kind {
    Kind::Int { min, max }
}

macro_rules! num {
    ($f:ident) => {
        (|s: &MultiphaseSim| s.$f as f64, |s: &mut MultiphaseSim, v: f64| s.$f = v)
    };
}

macro_rules! count {
    ($f:ident) => {
        (|s: &MultiphaseSim| s.$f as f64, |s: &mut MultiphaseSim, v: f64| s.$f = v.round().max(0.0) as usize)
    };
}

macro_rules! flag {
    ($f:ident) => {
        (|s: &MultiphaseSim| if s.$f { 1.0 } else { 0.0 }, |s: &mut MultiphaseSim, v: f64| s.$f = v != 0.0)
    };
}

macro_rules! setting {
    (
        $name:literal, [$($alias:literal),*], $group:expr, $label:literal,
        $unit:expr, $kind:expr, $on:expr, $acc:expr,
        $help:literal $(,)?
    ) => {
        Setting {
            name: $name,
            aliases: &[$($alias),*],
            group: $group,
            label: $label,
            unit: $unit,
            kind: $kind,
            on: $on,
            help: $help,
            get: $acc.0,
            set: $acc.1,
        }
    };
}

const STEP: &str = "Pas de temps";
const GUARDS: &str = "Garde-fous";
const PRESSURE: &str = "Pression et fermeture";
const TRANSPORT: &str = "Transport";
const LAWS: &str = "Lois";
const FLAMES: &str = "Flammes";
const BOILING: &str = "Ébullition";
const HEATING: &str = "Chauffage";

static TABLE: [Setting; 44] = [
    // ---- pas de temps
    setting!(
        "cfl", ["courant"], STEP, "Nombre de Courant de l'écoulement",
        Unit::None, real(0.01, 1.0), Where::Both, num!(cfl),
        "dt ≤ cfl · dx / u_max (vitesse du fluide et de la surface des corps qui bougent)",
    ),
    setting!(
        "cfl_flamme", [], STEP, "Nombre de Courant des flammes",
        Unit::None, real(0.01, 1.0), Where::Both, num!(cfl_flame),
        "flamme présente : dt ≤ cfl_flamme · dx / vitesse_flamme",
    ),
    setting!(
        "vitesse_flamme", [], STEP, "Vitesse d'expansion d'une flamme (borne du pas)",
        Unit::Speed, real_log(0.01, 100.0), Where::Both, num!(flame_speed_floor),
        "vitesse de la borne de pas des flammes, ≈ (σ − 1) S_L d'une flamme d'hydrocarbure ou d'hydrogène",
    ),
    setting!(
        "cfl_corps", [], STEP, "Nombre de Courant des corps libres",
        Unit::None, real(0.01, 1.0), Where::Cpu, num!(cfl_bodies),
        "la surface d'un corps libre ne parcourt pas plus de cfl_corps maille par pas (rotation comprise)",
    ),
    setting!(
        "pas_par_période_ressort", ["pas_ressort"], STEP, "Pas par période d'un ressort",
        Unit::None, real(4.0, 1000.0), Where::Cpu, num!(spring_steps),
        "au moins ce nombre de pas par période propre d'un ressort (raideur explicite)",
    ),
    setting!(
        "cfl_grains", [], STEP, "Nombre de Courant des grains et de la percolation",
        Unit::None, real(0.05, 1.0), Where::Both, num!(cfl_grains),
        "dt ≤ cfl_grains · dx / (dérive des grains ou vitesse de Darcy)",
    ),
    setting!(
        "cfl_capillaire", ["sécurité_capillaire"], STEP, "Facteur de la borne capillaire",
        Unit::None, real(0.01, 1.0), Where::Both, num!(cap_safety),
        "facteur de la borne de Brackbill, dt ≤ f · √((ρ₁ + ρ₂) dx³ / (4π σ))",
    ),
    setting!(
        "cfl_acoustique", [], STEP, "Nombre de Courant acoustique (0 : sans)",
        Unit::None, real(0.0, 10.0), Where::Both, num!(cfl_acoustic),
        "en option : (u_max + c_max) dt/dx ≤ cfl_acoustique, le son résolu en temps (chocs, ondes) ; 0 : sans borne, le son étant \
         implicite",
    ),
    setting!(
        "cfl_refus", [], STEP, "Nombre de Courant de refus d'un pas",
        Unit::None, real(1.0, 100.0), Where::Both, num!(cfl_reject),
        "un pas dont les vitesses dépassent ce nombre de Courant est refait (dt / 4)",
    ),
    setting!(
        "pas_max", [], STEP, "Pas de temps maximal",
        Unit::Seconds, real_log(1e-9, 1.0), Where::Both, num!(dt_max),
        "aussi « pas max <durée> »",
    ),
    setting!(
        "limite_vitesse", [], STEP, "Vitesse aberrante",
        Unit::Speed, real_log(1.0, 1e5), Where::Both, num!(speed_limit),
        "un pas qui produit une vitesse plus grande est jugé aberrant et refait en sous-pas",
    ),
    // ---- garde-fous
    setting!(
        "température_min", [], GUARDS, "Température minimale d'un état valide",
        Unit::Kelvin, real(1.0, 300.0), Where::Both, num!(t_min),
        "un pas qui laisse une maille fluide plus froide est refait en sous-pas",
    ),
    setting!(
        "température_max", [], GUARDS, "Température maximale d'un état valide",
        Unit::Kelvin, real_log(1000.0, 1e5), Where::Both, num!(t_max),
        "un pas qui laisse une maille fluide plus chaude est refait en sous-pas (un choc de Mach 10 dans l'air à 293 K le porte à \
         6000 K)",
    ),
    // ---- pression et fermeture
    setting!(
        "tolérance_pression", [], PRESSURE, "Tolérance de la pression",
        Unit::None, real_log(1e-14, 1e-3), Where::Both, num!(pressure_tol),
        "résidu relatif du gradient conjugué de la pression (au moins 1e-6 sur le GPU, en f32)",
    ),
    setting!(
        "itérations_pression", [], PRESSURE, "Itérations maximales de la pression",
        Unit::None, int(10.0, 100000.0), Where::Both, count!(pressure_max_iter),
        "plafond d'itérations du gradient conjugué de la pression",
    ),
    setting!(
        "multigrille", [], PRESSURE, "Pression : multigrille",
        Unit::None, Kind::Bool, Where::Cpu, flag!(multigrid),
        "préconditionneur multigrille (sinon Cholesky incomplet, ~10 fois plus d'itérations) ; le GPU est toujours en multigrille",
    ),
    setting!(
        "relaxation_fermeture", [], PRESSURE, "Correction d'une grosse erreur de fermeture",
        Unit::None, real(0.01, 1.0), Where::Both, num!(closure_relax),
        "part d'une grosse erreur de fermeture volumique (> 0.1) corrigée par pas dans un liquide (1 : tout en un pas)",
    ),
    setting!(
        "itérations_frottement", [], PRESSURE, "Itérations maximales du frottement des grains",
        Unit::None, int(10.0, 100000.0), Where::Both, count!(friction_max_iter),
        "plafond d'itérations du gradient conjugué du frottement des grains",
    ),
    // ---- transport
    setting!(
        "transport_conservatif", ["quantité_de_mouvement_conservative"], TRANSPORT, "Quantité de mouvement conservative",
        Unit::None, Kind::Bool, Where::Both, flag!(conservative_momentum),
        "transport de la quantité de mouvement par les flux de masse (sinon semi-lagrangien)",
    ),
    setting!(
        "pression_aux_faces", [], TRANSPORT, "Pression reconstruite aux faces",
        Unit::None, Kind::Bool, Where::Both, flag!(face_pressure),
        "la masse volumique transportée est celle de l'état reconstruit à la face, ρ(p, T) (second ordre à travers un choc) ; sinon \
         la pression de la maille donneuse",
    ),
    setting!(
        "maccormack", [], TRANSPORT, "MacCormack (semi-lagrangien)",
        Unit::None, Kind::Bool, Where::Both, flag!(maccormack),
        "semi-lagrangien moins diffusif, qui crée de l'énergie cinétique entre l'eau et l'air (sans transport conservatif \
         seulement)",
    ),
    setting!(
        "theta", ["schéma_theta"], TRANSPORT, "Schéma θ du couple transport–pression",
        Unit::None, real(0.5, 1.0), Where::Cpu, num!(theta),
        "masses, énergie et quantité de mouvement transportées par θ uⁿ + (1 − θ) uⁿ⁻¹, la fermeture anticipant la part θ du \
         transport suivant : 1, Euler implicite (le son s'amortit, 9 % par période à c dt/dx = 1) ; ½, Crank–Nicolson (le son sans \
         perte, mais neutre : rien n'amortit le bruit à l'échelle de la maille, qui grandit au coin vif d'un col) ; 0.51, \
         Crank–Nicolson décalé, pour le son d'une scène (ce bruit perd 4 % par pas, le son résolu 0.2 % par période à 200 pas \
         par période) ; sans effet avec des corps en mouvement ou le prédicteur-correcteur",
    ),
    setting!(
        "prédicteur_correcteur", [], TRANSPORT, "Prédicteur-correcteur",
        Unit::None, Kind::Bool, Where::Both, flag!(predictor_corrector),
        "masses et énergie transportées par la moyenne des vitesses du début et de la fin du pas (≈ 2 fois plus lent)",
    ),
    setting!(
        "chaleur_cinétique", ["énergie_cinétique_du_schéma"], TRANSPORT, "Énergie cinétique du schéma rendue en chaleur",
        Unit::None, Kind::Bool, Where::Both, flag!(kinetic_heat),
        "l'énergie cinétique que le transport et la projection perdent ou créent va à l'énergie interne",
    ),
    setting!(
        "viscosité_implicite", [], TRANSPORT, "Viscosité implicite",
        Unit::None, Kind::Bool, Where::Both, flag!(implicit_viscosity),
        "la part de la viscosité au-delà de la borne explicite est résolue implicitement (un fluide très visqueux ne réduit plus \
         le pas)",
    ),
    // ---- lois
    setting!(
        "tension_de_surface", ["capillarité"], LAWS, "Tension de surface",
        Unit::None, Kind::Bool, Where::Both, flag!(surface_tension),
        "tension de surface des liquides",
    ),
    setting!(
        "viscosité", [], LAWS, "Viscosité",
        Unit::None, Kind::Bool, Where::Both, flag!(viscous),
        "viscosité des fluides",
    ),
    setting!(
        "conduction", [], LAWS, "Conduction thermique",
        Unit::None, Kind::Bool, Where::Both, flag!(conduction),
        "conduction de la chaleur dans les fluides et les solides",
    ),
    setting!(
        "changements_d_état", ["changement_de_phase", "changements_de_phase"], LAWS, "Changements d'état",
        Unit::None, Kind::Bool, Where::Both, flag!(phase_change),
        "ébullition, condensation, cavitation, évaporation, gel et fusion",
    ),
    setting!(
        "chimie", ["réactions"], LAWS, "Réactions chimiques",
        Unit::None, Kind::Bool, Where::Both, flag!(chemistry),
        "cinétique chimique (flammes, explosions, poudres)",
    ),
    setting!(
        "rayonnement", [], LAWS, "Rayonnement des gaz chauds",
        Unit::None, Kind::Bool, Where::Both, flag!(radiation),
        "rayonnement de H2O et CO2, optiquement mince (actif par défaut quand il y a des réactions)",
    ),
    setting!(
        "percolation", [], LAWS, "Percolation",
        Unit::None, Kind::Bool, Where::Both, flag!(percolation),
        "le fluide traverse les lits de grains tassés et les grilles",
    ),
    setting!(
        "échange_entre_phases", [], LAWS, "Échange de chaleur entre phases (×)",
        Unit::None, Kind::Real { min: 0.0, max: 1e6, log: true, infinite: true }, Where::Both, num!(phase_heat_exchange),
        "facteur de l'échange entre les groupes d'une maille mixte (1 : conduction à travers la demi-épaisseur de chaque phase ; \
         0 : aucun ; infini : une seule température par maille)",
    ),
    // ---- flammes
    setting!(
        "sous_pas_flamme", [], FLAMES, "Sous-pas du bloc thermique des flammes",
        Unit::None, int(1.0, 64.0), Where::Both, count!(flame_thermo_substeps),
        "conduction, diffusion des espèces et chimie des flammes épaissies en autant de sous-pas",
    ),
    setting!(
        "épaisseur_flamme", [], FLAMES, "Épaisseur des flammes",
        Unit::Cells, real(2.0, 30.0), Where::Both, num!(flame_resolution),
        "épaisseur visée d'une flamme épaissie, en mailles",
    ),
    setting!(
        "limite_volume_chimie", [], FLAMES, "Dilatation de la chimie par pas",
        Unit::None, real(0.01, 1.0), Where::Both, num!(chem_volume_limit),
        "variation relative de volume que la chimie peut produire en un pas (au-delà, le pas diminue)",
    ),
    // ---- ébullition
    setting!(
        "limite_volume_ébullition", [], BOILING, "Vapeur créée par pas",
        Unit::None, real(0.01, 1.0), Where::Both, num!(phase_volume_limit),
        "fraction du volume d'une maille que l'ébullition peut changer en vapeur en un pas",
    ),
    setting!(
        "relaxation_ébullition", [], BOILING, "Temps de relaxation de l'ébullition",
        Unit::Seconds, real_log(1e-7, 1.0), Where::Both, num!(phase_relaxation_time),
        "temps qui ramène la température vers la saturation (modèle de Lee)",
    ),
    setting!(
        "surchauffe_nucléation", [], BOILING, "Surchauffe de nucléation",
        Unit::KelvinGap, real(0.0, 200.0), Where::Both, num!(nucleation_superheat),
        "surchauffe d'un liquide sans vapeur au-delà de laquelle naissent des germes",
    ),
    setting!(
        "fraction_germes", [], BOILING, "Vapeur des germes",
        Unit::None, real_log(1e-9, 0.1), Where::Both, num!(nucleation_alpha),
        "fraction de vapeur créée à la nucléation",
    ),
    setting!(
        "densité_germes", [], BOILING, "Densité des germes",
        Unit::PerM3, real_log(1.0, 1e20), Where::Both, num!(nuclei_density),
        "nombre de bulles par m³ de liquide (Schnerr–Sauer)",
    ),
    setting!(
        "surchauffe_ébullition", [], BOILING, "Surchauffe d'ébullition en volume",
        Unit::KelvinGap, real(0.0, 500.0), Where::Both, num!(boil_superheat_max),
        "surchauffe au-delà de laquelle un liquide chauffé bout en volume (en dessous : métastable)",
    ),
    // ---- chauffage (« chauffer … à T »)
    setting!(
        "chauffage_temps", [], HEATING, "Temps de chauffe d'une cible",
        Unit::Seconds, real_log(1e-5, 100.0), Where::Both, num!(heat_tau),
        "constante de temps d'un chauffage vers une température (« chauffer … à T »)",
    ),
    setting!(
        "chauffage_puissance_max", [], HEATING, "Puissance maximale d'un chauffage",
        Unit::Power, real_log(1.0, 1e12), Where::Both, num!(heat_power_max),
        "puissance volumique maximale d'un chauffage vers une température",
    ),
];

/// Tous les réglages, dans l'ordre de la documentation.
pub fn table() -> &'static [Setting] {
    &TABLE
}

/// nom comparable : sans casse, accents, apostrophes, espaces ni `_`
fn compact(s: &str) -> String {
    super::mp_experiment::norm(s).chars().filter(|c| !matches!(c, '_' | ' ' | '-')).collect()
}

/// Le réglage de ce nom (ou d'un de ses autres noms) et sa place dans la table.
pub fn find(name: &str) -> Option<(usize, &'static Setting)> {
    let k = compact(name);
    TABLE.iter().enumerate().find(|(_, s)| compact(s.name) == k || s.aliases.iter().any(|a| compact(a) == k))
}

/// Noms proches d'un nom inconnu (même début ou nom contenu), pour le message d'erreur.
pub fn near(name: &str) -> Vec<&'static str> {
    let k = compact(name);
    let mut out: Vec<&'static str> = TABLE
        .iter()
        .filter(|s| {
            let n = compact(s.name);
            !k.is_empty() && (n.starts_with(&k[..k.len().min(3)]) || n.contains(&k) || k.contains(&n))
        })
        .map(|s| s.name)
        .collect();
    out.truncate(6);
    out
}

impl Setting {
    /// Valeur acceptée ? Sinon le message (bornes).
    pub fn check(&self, v: f64) -> Result<(), String> {
        let bad = |min: f64, max: f64| {
            format!("réglage « {} » = {} : il faut une valeur entre {} et {}", self.name, fmt(v), fmt(min), fmt(max))
        };
        match self.kind {
            Kind::Bool => Ok(()),
            Kind::Real { min, max, infinite, .. } => {
                if (infinite && v == f64::INFINITY) || (v >= min && v <= max) {
                    Ok(())
                } else {
                    Err(bad(min, max) + if infinite { " (ou « infini »)" } else { "" })
                }
            }
            Kind::Int { min, max } => {
                if v >= min && v <= max && v.fract() == 0.0 {
                    Ok(())
                } else {
                    Err(format!("{} (un nombre entier)", bad(min, max)))
                }
            }
        }
    }

    /// la valeur écrite comme dans un protocole (« oui », « infini », « 0.002 s »)
    pub fn show(&self, v: f64) -> String {
        match self.kind {
            Kind::Bool => (if v != 0.0 { "oui" } else { "non" }).into(),
            _ if v == f64::INFINITY => "infini".into(),
            _ => match self.unit {
                Unit::Seconds | Unit::Speed | Unit::KelvinGap | Unit::Kelvin | Unit::Power => {
                    format!("{} {}", fmt(v), self.unit.symbol().replace('³', "3"))
                }
                _ => fmt(v),
            },
        }
    }

    /// ligne de protocole qui pose la valeur du solveur
    pub fn line(&self, sim: &MultiphaseSim) -> String {
        format!("réglage {} = {}", self.name, self.show((self.get)(sim)))
    }
}

/// nombre court et exact (17 chiffres significatifs au plus, sans zéros inutiles)
fn fmt(v: f64) -> String {
    if v == 0.0 {
        return "0".into();
    }
    let a = v.abs();
    if (1e-4..1e7).contains(&a) {
        let s = format!("{v}");
        if s.len() <= 12 {
            return s;
        }
    }
    format!("{v:e}")
}

/// Lignes `réglage …` de toutes les valeurs du solveur, par rubrique (`réglages.exp` des résultats d'une expérience) ; `#` après
/// celles qui diffèrent de `default`.
pub fn protocol_text(sim: &MultiphaseSim, default: &MultiphaseSim) -> String {
    let mut out = String::from(
        "# Réglages du solveur au premier « simuler » (protocole, état de départ ou valeurs par défaut).\n\
         # À inclure ou à copier dans un protocole pour refaire le calcul avec ces réglages (docs/EXPERIENCES.md, « Réglages »).\n",
    );
    let mut group = "";
    for s in table() {
        if s.group != group {
            group = s.group;
            out += &format!("\n# {group}\n");
        }
        let (v, d) = ((s.get)(sim), (s.get)(default));
        out += &s.line(sim);
        if v.to_bits() != d.to_bits() {
            out += &format!("   # défaut : {}", s.show(d));
        }
        if s.on == Where::Cpu {
            out += "   # CPU seulement";
        }
        out.push('\n');
    }
    out
}

/// Tableau Markdown des réglages (EXPERIENCES.md, « Réglages du solveur ») : nom et autres noms, défaut, bornes, où, effet ;
/// réécrit par `cargo test --release print_settings_table -- --ignored --nocapture`.
pub fn markdown_table(default: &MultiphaseSim) -> String {
    let mut out = String::from("| Réglage | Défaut | Valeurs | Effet |\n|---|---|---|---|\n");
    let mut group = "";
    for s in table() {
        if s.group != group {
            group = s.group;
            out += &format!("| **{group}** | | | |\n");
        }
        let mut name = format!("`{}`", s.name);
        if !s.aliases.is_empty() {
            name += &format!(" (aussi {})", s.aliases.iter().map(|a| format!("`{a}`")).collect::<Vec<_>>().join(", "));
        }
        let unit = |v: f64| match s.unit {
            Unit::None => fmt(v),
            u => format!("{} {}", fmt(v), u.symbol()),
        };
        let range = match s.kind {
            Kind::Bool => "oui, non".to_string(),
            Kind::Real { min, max, infinite, .. } => {
                format!("{} à {}{}", fmt(min), unit(max), if infinite { ", infini" } else { "" })
            }
            Kind::Int { min, max } => format!("entier, {} à {}", fmt(min), fmt(max)),
        };
        let d = (s.get)(default);
        let shown = match s.kind {
            Kind::Bool => s.show(d),
            _ if d == f64::INFINITY => "infini".into(),
            _ => unit(d),
        };
        let cpu = if s.on == Where::Cpu { " CPU seulement." } else { "" };
        out += &format!("| {name} | {shown} | {range} | {}.{cpu} |\n", s.help);
    }
    out
}
