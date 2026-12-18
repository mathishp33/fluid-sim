//! Chaleur des corps rigides (solides mobiles, étape 5 de SOLID.md) : une température par corps, de capacité M c_p — valable pour un
//! corps dont le nombre de Biot est faible (métal) —, qui échange avec le fluide des mailles que traverse son bord.

use super::mp_bodies::outline_pieces;
use super::multiphase::MultiphaseSim;

impl MultiphaseSim {
    /// Échange de chaleur des corps avec le fluide qui les borde, sur un pas dt.
    ///
    /// À travers le morceau de bord de longueur L dans la maille c, la conductance (par mètre de profondeur) vaut L k_h / dx, k_h
    /// moyenne harmonique des conductivités du corps et du fluide : une demi-maille de chaque côté, comme entre une maille solide et sa
    /// voisine fluide (`conduct`). Elle est partagée entre les groupes de fluide de la maille au prorata de leur part du volume ouvert.
    /// Implicite (Euler arrière, corps et mailles ensemble, forme close) : la trace de fluide d'une maille presque couverte, de capacité
    /// quasi nulle, prend la température du corps sans sous-pas ni instabilité ; l'énergie que cède le corps est exactement celle que
    /// reçoit le fluide. Les corps échangent l'un après l'autre : une maille que borde plus d'un corps (pièces d'un mécanisme qui se
    /// chevauchent) échange avec chacun à partir de sa température après les précédents. (Avec celle du début du pas, chaque corps la
    /// tirait à lui tout entière : la trace d'une maille couverte par un vilebrequin et sa bielle passait de 577 K à −31 K contre de
    /// l'acier à 300 K, et le pas était refusé.)
    pub(crate) fn exchange_body_heat(&mut self, dt: f64) {
        if !self.conduction || !(dt > 0.0) || !self.has_bodies() {
            return;
        }
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        let dx2 = dx * dx;
        let ng = self.groups.len();
        let harm = |a: f64, b: f64| if a + b > 0.0 { 2.0 * a * b / (a + b) } else { 0.0 };
        let mut touched = vec![false; nx * ny];
        // température des nœuds (maille, groupe) après l'échange avec les corps déjà traités
        let mut t_now: std::collections::HashMap<(usize, usize), f64> = std::collections::HashMap::new();
        for k in 0..self.bodies.len() {
            let (kb, cap_b, tb) = (self.reg.solids[self.bodies[k].material].conductivity, self.body_heat_capacity(k), self.bodies[k].temp);
            if !(cap_b > 0.0) {
                continue;
            }
            // longueur du bord dans chaque maille fluide
            let len = self.body_outline_cells(k);
            // coefficient de paroi sous-maille (W/(m²·K)), voir `body_wall_h`
            let (hw, fw) = self.body_wall_h(k, &self.body_wall_nodes(k, &len));
            // nœuds (maille, groupe) : conductance G vers le corps, capacité C, température
            let mut nodes: Vec<(usize, usize, f64, f64, f64)> = vec![];
            for (c, l) in len {
                let open: f64 = (0..ng).filter(|&g| self.group_mass(g, c) > 0.0).map(|g| self.group_alpha(g, c)).sum();
                if !(open > 0.0) {
                    continue;
                }
                for g in 0..ng {
                    if self.group_mass(g, c) <= 0.0 {
                        continue;
                    }
                    let t = t_now.get(&(c, g)).copied().unwrap_or(self.tg[g][c]);
                    // conductance : deux demi-mailles (corps, fluide), ou la loi de paroi en série avec la demi-maille du corps si la
                    // couche limite est plus fine qu'une demi-maille (`body_wall_h`)
                    let kg = self.group_k(g, c);
                    let grid = harm(kb, kg) / dx;
                    let wall = if hw > 0.0 && kb > 0.0 { fw / (1.0 / (hw * kg) + 0.5 * dx / kb) } else { 0.0 };
                    let gc = l * (self.group_alpha(g, c) / open) * grid.max(wall);
                    let cc = self.group_cap_at(g, c, t) * dx2;
                    if gc > 0.0 && cc > 0.0 {
                        nodes.push((c, g, gc, cc, t));
                    }
                }
            }
            if nodes.is_empty() {
                continue;
            }
            // T_b' (C_b + Σ w) = C_b T_b + Σ w T, w = G dt / (1 + G dt / C) ; chaque nœud reçoit alors w (T_b' − T)
            let (mut num, mut den) = (cap_b * tb, cap_b);
            for &(_, _, gc, cc, t) in &nodes {
                let w = dt * gc / (1.0 + gc * dt / cc);
                num += w * t;
                den += w;
            }
            let tb1 = num / den;
            for &(c, g, gc, cc, t) in &nodes {
                let w = dt * gc / (1.0 + gc * dt / cc);
                self.eg[g][c] += w * (tb1 - t) / dx2;
                t_now.insert((c, g), t + w * (tb1 - t) / cc);
                touched[c] = true;
            }
            self.bodies[k].temp = tb1;
        }
        self.sync_cells(|c| touched[c]);
    }

    /// Loi de paroi de l'échange d'un corps avec le fluide : Nu/D (1/m), à multiplier par la conductivité du fluide de chaque nœud —
    /// 0 sans pesanteur ni écoulement. `len` : longueur du bord dans chaque maille (`body_outline_cells`).
    ///
    /// Autour d'un corps, la couche limite thermique a l'épaisseur δ ≈ D/Nu. Quand elle est plus fine qu'une demi-maille
    /// (Nu > 2 D/dx), la conduction de la grille (k/(dx/2) au plus) ne peut pas porter le flux ; la maille voisine, trop chaude, n'est
    /// pas non plus emportée assez vite par un panache qu'elle ne résout pas. Disque d'acier à 80 °C dans l'eau à 20 °C, 10 mailles
    /// par diamètre : h ≈ 250 W/(m²·K) au lieu de ≈ 1400. L'échange prend alors le coefficient des corrélations du cylindre :
    /// * convection naturelle (Churchill & Chu 1975), Ra = g β ΔT D³/(ν a) :
    ///   Nu_n = (0.6 + 0.387 Ra^(1/6) / (1 + (0.559/Pr)^(9/16))^(8/27))² ;
    /// * convection forcée (Churchill & Bernstein 1977), Re = |u − V| D/ν :
    ///   Nu_f = 0.3 + 0.62 Re^½ Pr^⅓ / (1 + (0.4/Pr)^⅔)^¼ (1 + (Re/282000)^(5/8))^(4/5) ;
    /// * mixte : Nu = (Nu_n³ + Nu_f³)^⅓ (Churchill 1977, écoulements qui s'ajoutent).
    /// D = périmètre/π (diamètre du cylindre de même périmètre). Propriétés du fluide, écart de température et vitesse relative :
    /// moyennes des mailles du bord pondérées par sa longueur et leur part libre. La température de référence est celle de ces mailles, non celle du
    /// fluide lointain : un peu moins de flux que la corrélation, jamais plus que ce qui les mène à celle du corps (échange
    /// implicite) : la conductance est multipliée par (T_b − T_∞)/(T_b − T_bord) (au plus 10), T_∞ la température des mailles à deux
    /// de plus de celles du côté du fluide (`body_wall_nodes`). Une maille fine (Nu < 2 D/dx : la grille résout la couche limite)
    /// garde la conduction de la grille seule — un piston qui comprime de l'air sans pesanteur reste adiabatique ; le facteur est
    /// pris en entier à Nu ≥ 4 D/dx, raccordé entre les deux.
    pub(crate) fn body_wall_h(&self, k: usize, nodes: &[(usize, f64, Option<usize>, [f64; 2])]) -> (f64, f64) {
        let nx = self.nx;
        let gn = self.gravity[0].hypot(self.gravity[1]);
        let b = &self.bodies[k];
        let (mut wl, mut t, mut rho, mut mu, mut kf, mut cap, mut beta, mut ur) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut wa, mut ta, mut ww) = (0.0, 0.0, 0.0);
        for &(c, l, far, vb) in nodes {
            let m: f64 = (0..self.reg.phases.len()).map(|p| self.mass[p][c].max(0.0)).sum();
            let cp_v: f64 = (0..self.groups.len()).map(|g| self.group_cap_at(g, c, self.tg[g][c]).max(0.0)).sum();
            // (masses et énergies rapportées à la maille entière, ramenées à sa part libre 1 − α_corps : `add_body`)
            let open = 1.0 - self.body_frac[c];
            if !(m > 0.0) || !(cp_v > 0.0) || !(open > 0.0) || !(self.k_cell[c] > 0.0) || !(self.mu_cell[c] > 0.0) {
                continue;
            }
            // (poids : longueur × part libre de la maille — une maille couverte n'en garde qu'une trace, dont m/(1 − α_corps) n'a
            // pas de sens)
            let w = l * open;
            if let Some(c3) = far {
                wa += w;
                ta += w * self.temp[c3];
            }
            let be: f64 = (0..self.reg.phases.len()).map(|p| self.mass[p][c].max(0.0) * self.reg.phases[p].beta(self.p[c], self.temp[c])).sum::<f64>() / m;
            let (i, j) = (c % nx, c / nx);
            let u = 0.5 * (self.u[self.uidx(i, j)] + self.u[self.uidx(i + 1, j)]);
            let v = 0.5 * (self.v[self.vidx(i, j)] + self.v[self.vidx(i, j + 1)]);
            wl += l;
            ww += w;
            t += l * self.temp[c];
            rho += l * m;
            mu += w * self.mu_cell[c];
            kf += w * self.k_cell[c];
            cap += l * cp_v;
            beta += l * m * be;
            ur += w * (u - vb[0]).hypot(v - vb[1]);
        }
        if !(ww > 0.0) || !(rho > 0.0) {
            return (0.0, 1.0);
        }
        // (ρ et ρ c_p du fluide : masses et capacités rapportées à la maille entière, sur la somme des parts libres)
        let (t, mu, kf, ur, beta, rho, cap) = (t / wl, mu / ww, kf / ww, ur / ww, beta / rho, rho / ww, cap / ww);
        let d = wl / std::f64::consts::PI;
        let (nu_k, a_th) = (mu / rho, kf / cap);
        let pr = nu_k / a_th;
        let t_far = if wa > 0.0 { ta / wa } else { t };
        let ra = gn * beta.abs() * (b.temp - t_far).abs() * d.powi(3) / (nu_k * a_th);
        let nu_n = (0.6 + 0.387 * ra.powf(1.0 / 6.0) / (1.0 + (0.559 / pr).powf(9.0 / 16.0)).powf(8.0 / 27.0)).powi(2);
        let re = ur * d / nu_k;
        let nu_f = 0.3 + 0.62 * re.sqrt() * pr.cbrt() / (1.0 + (0.4 / pr).powf(2.0 / 3.0)).powf(0.25) * (1.0 + (re / 282000.0).powf(0.625)).powf(0.8);
        let nu = (nu_n.powi(3) + nu_f.powi(3)).cbrt();
        // couche limite résolue (δ = D/Nu au-delà d'une demi-maille) : la grille seule
        let r = nu * self.dx / (2.0 * d);
        if !(r > 1.0) {
            return (0.0, 1.0);
        }
        // flux de la corrélation, h (T_b − T_∞), porté par l'écart au fluide des mailles du bord : facteur (T_b − T_∞)/(T_b − T_bord),
        // pris en entier quand la couche limite est plus fine qu'un quart de maille (r ≥ 2), raccordé à 1 entre les deux
        let f = if (b.temp - t).abs() > 1e-9 { ((b.temp - t_far) / (b.temp - t)).clamp(1.0, 10.0) } else { 1.0 };
        let f = 1.0 + (f - 1.0) * (r - 1.0).min(1.0);
        (nu / d, f)
    }

    /// Nœuds de la loi de paroi du corps k (`body_wall_h`, et son miroir GPU k_body_heat) : pour chaque maille du bord (`len`), sa
    /// longueur, sa maille « lointaine » — à deux de plus de celle du côté du fluide (`push_target`), dans la même direction, si elle
    /// est fluide et libre de tout corps — et la vitesse du corps en son centre.
    pub(crate) fn body_wall_nodes(&self, k: usize, len: &[(usize, f64)]) -> Vec<(usize, f64, Option<usize>, [f64; 2])> {
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        let b = &self.bodies[k];
        len.iter()
            .map(|&(c, l)| {
                let far = self.push_target(c).and_then(|m1| {
                    let (di, dj) = ((m1 % nx) as isize - (c % nx) as isize, (m1 / nx) as isize - (c / nx) as isize);
                    let (i3, j3) = ((m1 % nx) as isize + 2 * di, (m1 / nx) as isize + 2 * dj);
                    (i3 >= 0 && j3 >= 0 && (i3 as usize) < nx && (j3 as usize) < ny)
                        .then(|| j3 as usize * nx + i3 as usize)
                        .filter(|&c3| !self.is_solid(c3) && self.body_frac[c3] <= 0.0)
                });
                (c, l, far, b.velocity_at([((c % nx) as f64 + 0.5) * dx, ((c / nx) as f64 + 0.5) * dx]))
            })
            .collect()
    }

    /// énergie thermique du corps k par mètre de profondeur, M c_p T (J/m) : bilans
    pub(crate) fn body_heat(&self, k: usize) -> f64 {
        self.body_heat_capacity(k) * self.bodies[k].temp
    }

    /// capacité calorifique du corps k par mètre de profondeur, M c_p (J/(m·K))
    pub(crate) fn body_heat_capacity(&self, k: usize) -> f64 {
        let b = &self.bodies[k];
        let mat = &self.reg.solids[b.material];
        b.density(mat.rho) * b.shape.area() * mat.cp
    }

    /// Longueur du bord du corps k dans chaque maille non solide qu'il traverse (un morceau posé sur une ligne de la grille compte pour
    /// la maille extérieure), dans l'ordre où le bord les atteint : nœuds de `exchange_body_heat` (et de son miroir GPU, k_body_heat).
    pub(crate) fn body_outline_cells(&self, k: usize) -> Vec<(usize, f64)> {
        let mut len: Vec<(usize, f64)> = vec![];
        for (c, p, q) in outline_pieces(&self.bodies[k].world_outline(), self.nx, self.ny, self.dx) {
            if self.is_solid(c) {
                continue;
            }
            let l = (q[0] - p[0]).hypot(q[1] - p[1]);
            match len.iter_mut().find(|e| e.0 == c) {
                Some(e) => e.1 += l,
                None => len.push((c, l)),
            }
        }
        len
    }
}

#[cfg(test)]
mod tests {
    use crate::simulation::multi::multiphase::MultiphaseSim;

    fn scene(text: &str) -> MultiphaseSim {
        let p = crate::simulation::multi::mp_script::parse_all(text).unwrap_or_else(|e| panic!("{e:?}")).remove(0);
        crate::simulation::multi::mp_experiment::initial_state(&p, std::path::Path::new(".")).unwrap_or_else(|e| panic!("{e}")).0
    }

    /// énergie totale par mètre de profondeur : mailles (fluide et solides) et corps
    fn total_energy(s: &MultiphaseSim) -> f64 {
        let dx2 = s.dx * s.dx;
        s.e.iter().map(|e| e * dx2).sum::<f64>() + (0..s.bodies.len()).map(|k| s.body_heat(k)).sum::<f64>()
    }

    #[test]
    fn a_hot_body_cools_like_the_same_block_of_solid_cells() {
        // Sans pesanteur (conduction seule), eau à 20 °C : à gauche un corps carré d'acier de 1 cm aligné sur la grille, à droite le
        // même carré en mailles solides d'acier, tous deux à 80 °C. Le corps (une seule température) et le bloc (conduction interne,
        // k = 45 W/(m·K) : nombre de Biot ≈ 0.07) refroidissent ensemble ; l'énergie totale (eau, solide, corps) est conservée. La
        // cuve est ouverte en haut : une couche d'air y laisse l'eau se dilater sans qu'elle sorte (avec son énergie) par le bord.
        let mut s = scene(
            "départ scénario \"cuve vide\" grille 40 x 20 maille 2 mm gravité 0
             remplir rect (0, 0) (0.08, 0.036) avec \"eau\" à 20 °C
             corps rect (0.016, 0.014) (0.026, 0.024) \"acier\" à 80 °C
             solide rect (0.054, 0.014) (0.064, 0.024) \"acier\" à 80 °C
",
        );
        let block: Vec<usize> = (0..s.nx * s.ny).filter(|&c| s.is_solid(c)).collect();
        assert_eq!(block.len(), 25);
        let t0 = 293.15;
        let e0 = total_energy(&s);
        let h0 = s.body_heat(0);
        let mut worst = 0.0f64;
        for t_check in [1.0, 2.0, 4.0, 7.0, 10.0] {
            while s.time < t_check && !s.diverged {
                s.step();
            }
            assert!(!s.diverged && s.state_is_sane());
            let tb = s.bodies[0].temp - t0;
            let ts = block.iter().map(|&c| s.temp[c]).sum::<f64>() / block.len() as f64 - t0;
            worst = worst.max((tb / ts - 1.0).abs());
            eprintln!("  t {:.1} s : corps {:.3} K au-dessus de l'eau, bloc de mailles solides {:.3} K (écart {:+.2} %)", s.time, tb, ts, 100.0 * (tb / ts - 1.0));
        }
        let (tb, de, dh) = (s.bodies[0].temp - t0, total_energy(&s) - e0, s.body_heat(0) - h0);
        eprintln!(
            "corps chaud et bloc de mailles solides : écart relatif au plus {:.2} % ; corps refroidi de 60 à {tb:.2} K ; énergie totale à {:.1e} de la chaleur cédée ; {} pas",
            100.0 * worst,
            (de / dh).abs(),
            s.step_count
        );
        assert!(tb < 0.9 * 60.0, "le corps ne refroidit pas : {tb} K");
        assert!(worst < 0.05, "le corps et le bloc ne refroidissent pas ensemble : écart {worst}");
        assert!((de / dh).abs() < 1e-3, "énergie : {de} J/m pour {dh} cédés");
    }

    #[test]
    fn a_trace_between_two_bodies_takes_their_temperature_without_overshooting() {
        // Deux corps d'acier à 300 K qui se chevauchent au milieu d'une colonne de mailles (groupes de contact différents) : ces
        // mailles sont entièrement couvertes, et les deux bords les traversent. Leur trace de fluide, à 600 K, a une capacité quasi
        // nulle : sur un long pas, l'échange avec chaque corps l'amène à leur température, pas au-delà. (Chaque corps échangeait à
        // partir de la température du début du pas et la tirait à lui tout entière : 600 − 2 × 300 K)
        let mut s = scene(
            "départ scénario \"cuve vide\" grille 10 x 10 maille 1 cm gravité 0
             remplir partout avec \"air\" à 600 K
             corps rect (0.03, 0.03) (0.0455, 0.07) \"acier\" à 300 K
             corps rect (0.0445, 0.03) (0.06, 0.07) \"acier\" à 300 K groupe 2
",
        );
        let c = s.idx(4, 5);
        assert!(s.body_trace(c) && s.temp[c] > 590.0, "maille couverte à {}, à {} K", s.body_frac[c], s.temp[c]);
        let e0 = total_energy(&s);
        s.exchange_body_heat(1.0);
        let (t, de) = (s.temp[c], total_energy(&s) - e0);
        eprintln!("trace entre deux corps à 300 K : 600 K → {t:.2} K ; énergie à {:.1e} près", (de / e0).abs());
        assert!(t > 299.0 && t < 600.0, "trace à {t} K");
        assert!((de / e0).abs() < 1e-12, "énergie : {de} J/m sur {e0}");
    }

    /// Diagnostic : disque d'acier à 80 °C dans l'eau à 20 °C (même cuve que l'essai ci-dessous), MP_BH_CELLS mailles par diamètre
    /// (10 par défaut) : coefficient d'échange de 4 à 8 s, et si la loi de paroi agit. `cargo test --release hot_disc_exchange_diag --
    /// --ignored --nocapture`
    #[test]
    #[ignore]
    fn hot_disc_exchange_diag() {
        let n: usize = std::env::var("MP_BH_CELLS").ok().and_then(|v| v.parse().ok()).unwrap_or(10);
        let dx = 0.02 / n as f64;
        let mut s = scene(&format!(
            "départ scénario \"cuve vide\" grille {} x {} maille {dx} m
             remplir rect (0, 0) (0.06, 0.07) avec \"eau\" à 20 °C
             corps disque (0.03, 0.025) rayon 1 cm \"acier\" à 80 °C
",
            3 * n,
            4 * n
        ));
        let mut at4 = None;
        let mut wall = (0.0f64, 1.0f64);
        while s.time < 8.0 && !s.diverged {
            s.step();
            if at4.is_none() && s.time >= 4.0 {
                at4 = Some((s.time, s.bodies[0].temp));
                wall = s.body_wall_h(0, &s.body_wall_nodes(0, &s.body_outline_cells(0)));
            }
        }
        let (t4, tb4) = at4.unwrap();
        let tb = s.bodies[0].temp;
        let cap = s.body_heat_capacity(0);
        let h = cap * (tb4 - tb) / (s.time - t4) / (std::f64::consts::PI * 0.02 * (0.5 * (tb4 + tb) - 293.15));
        eprintln!("{n} mailles par diamètre : h = {h:.0} W/(m²·K) de 4 à 8 s ; loi de paroi à 4 s : Nu/D {:.0} 1/m (0 : grille seule), facteur {:.2} ; {} pas", wall.0, wall.1, s.step_count);
    }

    #[test]
    fn a_hot_steel_disc_warms_the_water_which_rises_above_it() {
        // Disque d'acier fixe à 80 °C dans l'eau à 20 °C, sous la pesanteur : il cède sa chaleur, l'eau chauffée monte en panache
        // au-dessus de lui ; l'énergie totale est conservée (couche d'air en haut de la cuve ouverte, voir l'essai précédent).
        let mut s = scene(
            "départ scénario \"cuve vide\" grille 30 x 40 maille 2 mm
             remplir rect (0, 0) (0.06, 0.07) avec \"eau\" à 20 °C
             corps disque (0.03, 0.025) rayon 1 cm \"acier\" à 80 °C
",
        );
        let (nx, ny) = (s.nx, s.ny);
        let e0 = total_energy(&s);
        let h0 = s.body_heat(0);
        let mut last = s.bodies[0].temp;
        // refroidissement mesuré entre 4 et 8 s : h = C_b |dT_b/dt| / (π D (T_b − 20 °C))
        let mut at4 = None;
        while s.time < 8.0 && !s.diverged {
            s.step();
            assert!(s.bodies[0].temp <= last + 1e-9, "le corps se réchauffe");
            last = s.bodies[0].temp;
            if at4.is_none() && s.time >= 4.0 {
                at4 = Some((s.time, s.bodies[0].temp));
            }
        }
        assert!(!s.diverged && s.state_is_sane());
        // hauteur moyenne de la chaleur reçue par l'eau (mailles hors du corps) : au-dessus du centre du disque si l'eau chauffée monte
        let (mut w, mut wy) = (0.0, 0.0);
        for c in 0..nx * ny {
            if s.is_solid(c) || s.body_frac[c] > 0.0 || s.temp[c] <= 293.15 {
                continue;
            }
            let y = ((c / nx) as f64 + 0.5) * s.dx;
            w += s.temp[c] - 293.15;
            wy += (s.temp[c] - 293.15) * y;
        }
        let y_heat = wy / w;
        let (de, dh) = (total_energy(&s) - e0, s.body_heat(0) - h0);
        let (t4, tb4) = at4.unwrap();
        let tb = s.bodies[0].temp;
        let cap = s.body_heat(0) / tb;
        let d = 0.02;
        let h = cap * (tb4 - tb) / (s.time - t4) / (std::f64::consts::PI * d * (0.5 * (tb4 + tb) - 293.15));
        eprintln!(
            "disque chaud dans l'eau : {:.2} °C après {:.1} s ; chaleur reçue par l'eau centrée à y = {y_heat:.4} m (disque en 0.025) ; h = {h:.0} W/(m²·K) de 4 à 8 s (Churchill–Chu, régime établi : ≈ 1400) ; énergie totale à {:.1e} de la chaleur cédée ; {} pas, {} refaits",
            tb - 273.15,
            s.time,
            (de / dh).abs(),
            s.step_count,
            s.rollbacks
        );
        assert!(tb < 353.15 - 5.0, "le disque ne refroidit pas : {tb} K");
        // l'eau chauffée monte : panache lent, la couche limite thermique (≈ 0.5 mm) est plus fine que la maille (2 mm)
        assert!(y_heat > 0.025 + 0.002, "pas de panache : chaleur centrée à y = {y_heat}");
        assert!((de / dh).abs() < 1e-3, "énergie : {de} J/m pour {dh} cédés");
        // loi de paroi (`body_wall_h`) : h ≈ 1000 W/(m²·K), la corrélation donnant 1230 à 1400 aux écarts du moment ; 250 sans elle
        assert!(h > 700.0, "échange trop faible : h = {h} W/(m²·K)");
    }
}

