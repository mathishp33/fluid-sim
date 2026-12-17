//! Énergie et changement de phase.
//!  * Conduction explicite (k harmonique aux liens, sous-pas stables), fluide ↔ solide inclus.
//!  * Ébullition / condensation : régime résolu (interface) = Hardt–Wondra : la cellule d'interface est ancrée à T_sat(p) et
//!    le taux de transfert est celui qui absorbe la chaleur apportée (dm = C·(T−T_sat)/L(T)), limité par la masse disponible ;
//!    régime sous-maille (germes dans le liquide) = Schnerr–Sauer, plafonné par l'énergie disponible.
//!  * Cavitation : p < p_sat(T) ⇔ T > T_sat(p). Même machinerie (germes créés si surchauffe/dépression > seuil).
//!  * Travail de pression −p ∇·u (appliqué APRÈS la projection) : c'est lui qui, avec les décalages d'énergie e0, restitue
//!    la chaleur latente exacte L(T) (refroidissement du liquide qui bout).

use super::mp_par::MIN_HEAVY;
use super::multiphase::{MultiphaseSim, SyncPtr};
use super::phases::MAX_PHASES;

/// température sous laquelle le travail de détente ne refroidit plus une cellule (voir `pressure_work`)
pub(crate) const T_PW_MIN: f64 = 60.0;

impl MultiphaseSim {
    /// Conduction explicite entre NŒUDS : une cellule solide, ou un groupe de fluide d'une cellule. À travers une face, le groupe g
    /// de la cellule a échange avec le groupe h de la cellule b sur la fraction de face w = α_g,a·α_h,b (Σ w = 1), avec la conductivité
    /// harmonique des deux. Cellules pures : identique à la conduction à une température. L'échange entre groupes d'une même cellule
    /// est fait ensuite (`exchange_heat`).
    pub(crate) fn conduct(&mut self, dt: f64) {
        if !self.conduction {
            return;
        }
        use super::mp_par::{for_ranges, for_rows, map_ranges, MIN_HEAVY, MIN_LIGHT};
        use super::multiphase::SyncPtr;
        use super::phases::MAX_PHASES;
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        let n = nx * ny;
        let ng = self.groups.len();
        let dx2 = dx * dx;
        let harm = |a: f64, b: f64| if a + b > 0.0 { 2.0 * a * b / (a + b) } else { 0.0 };
        let ptrs = |v: &mut Vec<Vec<f64>>| -> Vec<SyncPtr<f64>> { v.iter_mut().map(|a| SyncPtr(a.as_mut_ptr())).collect() };
        // groupes granulaires : diamètre des grains et compaction maximale (rayonnement dans le tas, voir `bed_rad_k`)
        let gran: Vec<bool> = (0..ng).map(|g| self.group_is_granular(g)).collect();
        let gd: Vec<f64> = (0..ng).map(|g| if gran[g] { self.reg.phases[self.groups[g][0]].grain_diameter.max(1e-6) } else { 0.0 }).collect();
        let gmx: Vec<f64> = (0..ng).map(|g| if gran[g] { self.reg.phases[self.groups[g][0]].alpha_max.max(1e-6) } else { 1.0 }).collect();
        let (gran, gd, gmx) = (&gran, &gd, &gmx);
        // corps rigides : la chaleur ne passe que par la part ouverte des faces (comme le fluide, voir `face_velocities`) ; une maille
        // couverte à 1 − φ a toutes ses faces ouvertes à φ au plus, d'où conductance / capacité bornée comme dans le fluide pur (sans cela
        // la trace de fluide d'une maille couverte, de capacité quasi nulle, imposait 2000 sous-pas et divergeait). Sans corps : 1.
        let bodies = self.has_bodies();
        // nœuds : conductivité (×F_eff des flammes épaissies), fraction, capacité, température
        let mut kg = vec![vec![0.0; n]; ng];
        let mut ag = vec![vec![0.0; n]; ng];
        let mut cg = vec![vec![0.0; n]; ng];
        let mut tgn = self.tg.clone();
        let mut ks = vec![0.0; n];
        let mut cs = vec![0.0; n];
        let mut ts = self.temp.clone();
        {
            let (kgp, agp, cgp) = (ptrs(&mut kg), ptrs(&mut ag), ptrs(&mut cg));
            let (ksp, csp) = (SyncPtr(ks.as_mut_ptr()), SyncPtr(cs.as_mut_ptr()));
            let this = &*self;
            for_ranges(n, MIN_HEAVY, |lo, hi| {
                for c in lo..hi {
                    // SAFETY : la cellule c n'est écrite que par sa tranche
                    unsafe {
                        if this.is_solid(c) {
                            *ksp.at(c) = this.k_cell[c];
                            *csp.at(c) = this.heat_capacity(c);
                            continue;
                        }
                        let ff = this.flame_factor[c].max(1.0);
                        for g in 0..ng {
                            if this.group_mass(g, c) <= 0.0 {
                                continue;
                            }
                            *agp[g].at(c) = this.group_alpha(g, c);
                            *kgp[g].at(c) = this.group_k(g, c) * ff;
                            *cgp[g].at(c) = this.group_cap_at(g, c, this.tg[g][c]);
                        }
                    }
                }
            });
        }
        // taux de Gershgorin de chaque nœud : Σ_liens K / (C dx²), avec les conductances K de la boucle des sous-pas (rayonnement du
        // tas avec une marge 2 : il croît comme T³ pendant les sous-pas). ds ≤ 0.9 / max(taux) fait de chaque nouvelle température une
        // combinaison convexe des anciennes : principe du maximum. L'ancienne borne, ds ≤ 0.2 dx² / max(k α / C), laissait ds Σ/C
        // monter à 1.6 (conductance harmonique jusqu'à 2 min(k_a, k_b), sur quatre faces) : une maille d'air dans l'eau tombait 25 K
        // sous l'eau qui la refroidissait, puis oscillait (AUDIT.md D1). Solides isothermes exclus : leur température est imposée à
        // chaque sous-pas (conditions de Dirichlet), et une plaque de cuivre isotherme imposait à l'eau voisine 800 fois trop de sous-pas
        let mut rs = vec![0.0; n];
        let mut rg = vec![vec![0.0; n]; ng];
        let rmax = {
            let rsp = SyncPtr(rs.as_mut_ptr());
            let rgp = ptrs(&mut rg);
            let (kg, ag, cg, ks, cs, tgn) = (&kg, &ag, &cg, &ks, &cs, &tgn);
            let this = &*self;
            map_ranges(n, MIN_HEAVY, |lo, hi| {
                let mut rmax = 0.0f64;
                let ou = |ii: usize, jj: usize| if bodies { this.u_open(ii, jj) } else { 1.0 };
                let ov = |ii: usize, jj: usize| if bodies { this.v_open(ii, jj) } else { 1.0 };
                for c in lo..hi {
                    if this.is_solid(c) && matches!(this.thermal[c], super::mp_cells::MpThermal::Isothermal(_)) {
                        continue;
                    }
                    let (i, j) = (c % nx, c / nx);
                    let mut sr = 0.0;
                    let mut gr = [0.0f64; MAX_PHASES];
                    let faces = [(j > 0, c.wrapping_sub(nx), i, j, false), (i > 0, c.wrapping_sub(1), i, j, true), (i + 1 < nx, c + 1, i + 1, j, true), (j + 1 < ny, c + nx, i, j + 1, false)];
                    for (ok, b, fi, fj, xface) in faces {
                        if !ok {
                            continue;
                        }
                        let op = if xface { ou(fi, fj) } else { ov(fi, fj) };
                        match (this.is_solid(c), this.is_solid(b)) {
                            (true, true) => sr += harm(ks[c], ks[b]),
                            (true, false) => {
                                for h in 0..ng {
                                    if ag[h][b] > 0.0 {
                                        sr += op * harm(ks[c], kg[h][b]) * ag[h][b];
                                    }
                                }
                            }
                            (false, true) => {
                                for g in 0..ng {
                                    if ag[g][c] > 0.0 {
                                        gr[g] += op * harm(ks[b], kg[g][c]) * ag[g][c];
                                    }
                                }
                            }
                            (false, false) => {
                                for g in 0..ng {
                                    if ag[g][c] <= 0.0 {
                                        continue;
                                    }
                                    for h in 0..ng {
                                        if ag[h][b] <= 0.0 {
                                            continue;
                                        }
                                        let mut kf = harm(kg[g][c], kg[h][b]) * ag[g][c] * ag[h][b];
                                        if gran[g] && gran[h] {
                                            let (fa, fb) = ((ag[g][c] / gmx[g]).min(1.0), (ag[h][b] / gmx[h]).min(1.0));
                                            kf += 2.0 * super::mp_granular::bed_rad_k(0.5 * (gd[g] + gd[h]), tgn[g][c], tgn[h][b], fa, fb);
                                        }
                                        gr[g] += op * kf;
                                    }
                                }
                            }
                        }
                    }
                    // SAFETY : la cellule c n'est écrite que par sa tranche
                    unsafe {
                        if this.is_solid(c) {
                            let r = if cs[c] > 0.0 { sr / (cs[c] * dx2) } else { 0.0 };
                            *rsp.at(c) = r;
                            rmax = rmax.max(r);
                        } else {
                            for g in 0..ng {
                                let r = if ag[g][c] > 0.0 && cg[g][c] > 0.0 { gr[g] / (cg[g][c] * dx2) } else { 0.0 };
                                *rgp[g].at(c) = r;
                                rmax = rmax.max(r);
                            }
                        }
                    }
                }
                rmax
            })
            .into_iter()
            .fold(0.0f64, f64::max)
        };
        if rmax <= 0.0 {
            return;
        }
        let need = dt * rmax / 0.9;
        let nsub = (need.ceil() as usize).clamp(1, 2000);
        let ds = dt / nsub as f64;
        // nœuds plus raides que ne le permet le sous-pas, au plafond : leurs liens sont ralentis au taux 0.9 / ds qu'il permet (le
        // lien de deux nœuds, au plus lent des deux : la chaleur échangée reste la même des deux côtés, et chaque nœud garde ds Σ/C ≤
        // 0.9). Une maille presque couverte que le fluide n'a pas encore remplie (moteur à vilebrequin : 1.7e-12 de fluide pour 1.5e-4
        // de place, 48 000 sous-pas demandés) a une capacité quasi nulle derrière des faces ouvertes : explicite, elle divergeait et
        // rendait des NaN dans tout le domaine ; ralentie, elle suit ses voisines sans osciller. Sous le plafond, rien ne change
        let slow: Option<(Vec<Vec<f64>>, Vec<f64>)> = (need > nsub as f64).then(|| {
            let lim = 0.9 / ds;
            let scale = |r: f64| if r > lim { lim / r } else { 1.0 };
            (rg.iter().map(|v| v.iter().map(|&r| scale(r)).collect()).collect(), rs.iter().map(|&r| scale(r)).collect())
        });
        let iso: Vec<usize> = (0..n).filter(|&c| self.is_solid(c) && matches!(self.thermal[c], super::mp_cells::MpThermal::Isothermal(_))).collect();
        let mut des = vec![0.0; n];
        let mut deg = vec![vec![0.0; n]; ng];
        for _ in 0..nsub {
            // flux rassemblés par cellule, faces sud, ouest, est puis nord : l'ordre où l'ancienne boucle (cellules dans l'ordre, faces
            // est puis nord de chacune) les accumulait ; chaque face est calculée des deux côtés avec les mêmes opérations (a : cellule du
            // bas / de gauche, celle qui « visitait » la face) — résultat identique, en parallèle
            {
                let desp = SyncPtr(des.as_mut_ptr());
                let degp = ptrs(&mut deg);
                let (kg, ag, tgn, ks, ts, slow) = (&kg, &ag, &tgn, &ks, &ts, &slow);
                let this = &*self;
                for_rows(ny, nx, MIN_HEAVY, |j| {
                    let mut acc = [0.0f64; MAX_PHASES];
                    for i in 0..nx {
                        let c = j * nx + i;
                        let mut dsc = 0.0;
                        acc[..ng].fill(0.0);
                        // `op` : ouverture de la face aux corps rigides (1 sans corps)
                        let mut face = |a: usize, b: usize, op: f64| match (this.is_solid(a), this.is_solid(b)) {
                            (true, true) => {
                                let mut q = harm(ks[a], ks[b]) * (ts[b] - ts[a]) / dx2;
                                if let Some((_, ss)) = slow {
                                    q *= ss[a].min(ss[b]);
                                }
                                if c == a {
                                    dsc += q
                                } else {
                                    dsc -= q
                                }
                            }
                            (true, false) | (false, true) => {
                                let (sc, fc) = if this.is_solid(a) { (a, b) } else { (b, a) };
                                for h in 0..ng {
                                    if ag[h][fc] <= 0.0 {
                                        continue;
                                    }
                                    let mut q = op * (harm(ks[sc], kg[h][fc]) * ag[h][fc] * (tgn[h][fc] - ts[sc]) / dx2); // vers le solide
                                    if let Some((sg, ss)) = slow {
                                        q *= ss[sc].min(sg[h][fc]);
                                    }
                                    if c == sc {
                                        dsc += q
                                    } else {
                                        acc[h] -= q
                                    }
                                }
                            }
                            (false, false) => {
                                for g in 0..ng {
                                    if ag[g][a] <= 0.0 {
                                        continue;
                                    }
                                    for h in 0..ng {
                                        if ag[h][b] <= 0.0 {
                                            continue;
                                        }
                                        let mut kf = harm(kg[g][a], kg[h][b]) * ag[g][a] * ag[h][b];
                                        if gran[g] && gran[h] {
                                            let (fa, fb) = ((ag[g][a] / gmx[g]).min(1.0), (ag[h][b] / gmx[h]).min(1.0));
                                            kf += super::mp_granular::bed_rad_k(0.5 * (gd[g] + gd[h]), tgn[g][a], tgn[h][b], fa, fb);
                                        }
                                        let mut q = op * (kf * (tgn[h][b] - tgn[g][a]) / dx2);
                                        if let Some((sg, _)) = slow {
                                            q *= sg[g][a].min(sg[h][b]);
                                        }
                                        if c == a {
                                            acc[g] += q
                                        } else {
                                            acc[h] -= q
                                        }
                                    }
                                }
                            }
                        };
                        let ou = |ii: usize, jj: usize| if bodies { this.u_open(ii, jj) } else { 1.0 };
                        let ov = |ii: usize, jj: usize| if bodies { this.v_open(ii, jj) } else { 1.0 };
                        if j > 0 {
                            face(c - nx, c, ov(i, j));
                        }
                        if i > 0 {
                            face(c - 1, c, ou(i, j));
                        }
                        if i + 1 < nx {
                            face(c, c + 1, ou(i + 1, j));
                        }
                        if j + 1 < ny {
                            face(c, c + nx, ov(i, j + 1));
                        }
                        // SAFETY : la cellule c n'est écrite que par sa ligne
                        unsafe {
                            *desp.at(c) = dsc;
                            for g in 0..ng {
                                *degp[g].at(c) = acc[g];
                            }
                        }
                    }
                });
            }
            {
                let ep = SyncPtr(self.e.as_mut_ptr());
                let egp = ptrs(&mut self.eg);
                let tsp = SyncPtr(ts.as_mut_ptr());
                let tgp = ptrs(&mut tgn);
                let (des, deg, cs, cg) = (&des, &deg, &cs, &cg);
                let this = &*self;
                for_ranges(n, MIN_LIGHT, |lo, hi| {
                    for c in lo..hi {
                        // SAFETY : la cellule c n'est écrite que par sa tranche
                        unsafe {
                            if this.is_solid(c) {
                                *ep.at(c) += ds * des[c];
                                *tsp.at(c) += ds * des[c] / cs[c].max(1e-30);
                                continue;
                            }
                            for g in 0..ng {
                                if deg[g][c] != 0.0 {
                                    *egp[g].at(c) += ds * deg[g][c];
                                    *tgp[g].at(c) += ds * deg[g][c] / cg[g][c].max(1e-30);
                                }
                            }
                        }
                    }
                });
            }
            // solides isothermes : température imposée à chaque sous-pas (ils sont des sources / puits de chaleur idéaux)
            for c in iso.iter().copied() {
                if let super::mp_cells::MpThermal::Isothermal(tc) = self.thermal[c] {
                    ts[c] = tc;
                    self.e[c] = cs[c] * tc;
                }
            }
        }
        for c in 0..n {
            if self.is_solid(c) {
                self.temp[c] = ts[c];
            }
        }
        self.sync_cells(|_| true);
    }

    /// Capacité calorifique qui fournit la chaleur latente d'un changement de phase du liquide `liq` dans c : celle du liquide plus
    /// χ × celle des autres groupes (χ = `thermal_coupling`). Celle du liquide d'avant le transfert : `transfer_nosync` ne fait porter
    /// la part du liquide qu'au liquide qui reste (voir `partial_pressure_equilibrium`).
    fn latent_cap(&self, c: usize, liq: usize, t: f64, dt: f64) -> f64 {
        let gl = self.group_of[liq];
        let cl = self.group_cap_at(gl, c, t);
        let others: f64 = (0..self.groups.len()).filter(|&g| g != gl && !self.latent_excluded(g, c)).map(|g| self.group_cap_at(g, c, self.tg[g][c])).sum();
        cl + self.thermal_coupling(c, dt) * others
    }

    /// Groupe tenu hors du partage de la chaleur latente : vapeur verrouillée sur son liquide (λ fini) — elle est maintenue à la
    /// température de l'interface par l'échange (G = ∞), elle n'absorbe pas la chaleur latente (sinon une bulle de vapeur est
    /// refroidie de quelques K à chaque pas d'ébullition, et la boîte fermée perd 14 % de l'énergie latente mise en jeu).
    /// Groupe granulaire aussi (λ fini) : les grains n'échangent avec les fluides que par leur surface (`exchange_grains`, ~1 s pour
    /// des grains de poudre), pas par le nœud commun, qu'`exchange_heat` leur épargne de même. À la part χ·C_g de la chaleur
    /// latente, chaque évaporation d'eau leur prenait autant qu'au gaz, que les fumées voisines réchauffaient aussitôt, eux non :
    /// poudre à 60 K dans des fumées à 2000 K (tas de poudre posé sur un bas ouvert), puis sous 50 K, pas refusé à tout dt.
    /// Liquide très chaud séparé du liquide qui bout par un film de vapeur (`mp_film`) aussi : sa chaleur ne passe que par le film
    /// (`exchange_conductance`) ; à la part χ·C_g, il vaporisait d'un coup l'eau prise dans sa maille.
    fn latent_excluded(&self, g: usize, c: usize) -> bool {
        self.phase_heat_exchange.is_finite() && (self.vapor_locked(g, c) || self.group_is_granular(g) || self.film_conductance(g, c).is_some())
    }

    /// Transfert de masse liquide → vapeur de dm (kg/m³ de cellule, dm<0 : condensation). L'énergie totale est inchangée. La vapeur
    /// formée l'est à `t_vap` (interface), la vapeur qui se condense apporte son énergie à la température de son groupe ; la chaleur
    /// latente est partagée entre le liquide et les autres groupes comme dans `latent_cap` (liquide C_l, autres χ·C_g), mais C_l est
    /// celle du liquide qui RESTE (évaporation : sans la masse qui part ; condensation : avec celle qui arrive) : tous les groupes
    /// qui y participent changent de température d'autant (de χ fois autant). La faire porter au seul liquide quand χ ~ 1 (trace
    /// de liquide fortement couplée au gaz) dépassait l'équilibre : trace d'eau à 560 K après condensation, ou sous 50 K après
    /// évaporation (pas refusé, retours arrière en cascade). Et à la capacité d'avant le transfert, le reste d'un liquide presque
    /// tout évaporé descendait d'autant de fois plus bas que les autres qu'il avait perdu de masse (97 % d'une eau évaporée dans
    /// l'air d'un tas de poudre posé sur un bas ouvert : les autres refroidis de 10 K, le reste d'eau à −35 K, pas refusé à tout dt).
    /// `transfer` sans le recalcul des températures de la cellule (fait ensuite par l'appelant, `sync_cells`)
    fn transfer_nosync(&mut self, c: usize, liq: usize, vap: usize, dm: f64, t_vap: f64, chi: f64) {
        let (gl, gv) = (self.group_of[liq], self.group_of[vap]);
        let tl = self.tg[gl][c];
        // capacités avant transfert (celles de latent_cap)
        let ng = self.groups.len();
        let mut caps = [0.0f64; super::phases::MAX_PHASES];
        let mut ctot = 0.0;
        if gl != gv && chi > 0.0 {
            for g in 0..ng {
                if g != gl && self.group_mass(g, c) > 0.0 && !self.latent_excluded(g, c) {
                    caps[g] = chi * self.group_cap_at(g, c, self.tg[g][c]);
                }
            }
            caps[gl] = (self.group_cap_at(gl, c, tl) - dm * self.reg.phases[liq].c_e_at(tl)).max(0.0);
            ctot = caps[..ng].iter().sum();
        }
        // volume créé / détruit, à p et aux températures de la masse déplacée (vapeur formée à t_vap, condensée à T_v ; brouillard :
        // liquide formé à T_v)
        {
            let p = self.p[c];
            let tv0 = self.tg[gv][c];
            let fog0 = dm < 0.0 && self.mass[liq][c] < -dm;
            let t_v = if dm > 0.0 { t_vap } else { tv0 };
            let t_l = if fog0 { tv0 } else { tl };
            let dvol = dm * (1.0 / self.reg.phases[vap].rho(p, t_v) - 1.0 / self.reg.phases[liq].rho(p, t_l));
            if dvol.is_finite() {
                self.pc_dvol[gl][c] += dvol;
            }
        }
        self.mass[liq][c] -= dm;
        self.mass[vap][c] += dm;
        if gl != gv {
            let tv = self.tg[gv][c];
            // condensation sans liquide pour recevoir la chaleur latente (brouillard) : la goutte naît à la température du gaz,
            // la chaleur latente reste au gaz
            let fog = dm < 0.0 && self.mass[liq][c] + dm < -dm;
            let ev = if dm > 0.0 {
                self.reg.phases[vap].e_int(t_vap)
            } else if fog {
                self.reg.phases[liq].e_int(tv)
            } else {
                self.reg.phases[vap].e_int(tv)
            };
            self.eg[gl][c] -= dm * ev;
            self.eg[gv][c] += dm * ev;
            if !fog && ctot > 0.0 {
                // part latente prise au (> 0) / donnée au (< 0) liquide au-delà de son énergie sensible, répartie
                let lat = dm * (ev - self.reg.phases[liq].e_int(tl));
                for g in 0..ng {
                    if g != gl && caps[g] > 0.0 {
                        let q = lat * caps[g] / ctot;
                        self.eg[g][c] -= q;
                        self.eg[gl][c] += q;
                    }
                }
            }
        }
    }

    /// Décision du changement de phase `pc` dans la cellule c (lecture seule de l'état) : (Some((dm, T de la vapeur, χ)) à transférer, borne
    /// de pas dt_phase de la cellule). Une cellule ne dépend que d'elle-même : décisions en parallèle, transferts ensuite.
    #[allow(clippy::too_many_arguments)]
    fn phase_decision(
        &self, c: usize, pc: &super::phases::PhaseChange, pl: &super::phases::Phase, pv: &super::phases::Phase, others: &[usize], dt: f64,
    ) -> (Option<(f64, f64, f64)>, f64) {
        let (liq, vap) = (pc.liquid, pc.vapor);
        let mut dt_phase = f64::INFINITY;
        if self.is_solid(c) || self.pinned(c) {
            return (None, dt_phase);
        }
        let (ml, mv) = (self.mass[liq][c], self.mass[vap][c]);
        // température du LIQUIDE (son groupe) : c'est sa surchauffe / son sous-refroidissement qui pilote le changement de phase
        let (t, p) = (self.phase_temp(liq, c), self.p[c]);
        let al = self.alpha[liq][c];
        let av = self.alpha[vap][c];
        // tri rapide (T_sat(p) se calcule par dichotomie, p_sat(T) par une exponentielle) : sans vapeur et sous la saturation,
        // ni ébullition, ni nucléation, ni condensation ne sont possibles (sauf évaporation dans un gaz mélangé : voir plus bas)
        if others.is_empty() && mv <= 1e-12 && pc.p_sat(t) <= p {
            return (None, dt_phase);
        }
        if !others.is_empty() {
            let n_o: f64 = others.iter().map(|&k| self.mass[k][c].max(0.0) / self.reg.phases[k].molar_mass).sum();
            if n_o > 1e-9 && pc.p_sat(t) < 0.98 * p && (ml > 1e-12 || mv > 1e-12) {
                if let Some(dm) = self.partial_pressure_equilibrium(c, pc, n_o, ml, mv, al, dt) {
                    if dm != 0.0 {
                        let chi = if ml > 1e-12 { self.thermal_coupling(c, dt) } else { 1.0 };
                        return (Some((dm, t, chi)), dt_phase);
                    }
                }
                return (None, dt_phase);
            }
        }
        let a_other_gas: f64 = (0..self.reg.phases.len()).filter(|&k| k != liq && k != vap && self.reg.phases[k].is_gas()).map(|k| self.alpha[k][c]).sum();
        // candidats : liquide présent (ébullition/cavitation) ou vapeur + liquide (condensation)
        if ml <= 1e-12 && mv <= 1e-12 {
            return (None, dt_phase);
        }
        let tsat = pc.t_sat(p);
        // capacité qui fournit la chaleur latente : le liquide, plus les autres groupes au prorata de leur couplage thermique χ
        // pendant le pas (χ = 1 : modèle à une température, toute la cellule) ; le transfert la prend au liquide, l'échange de
        // fin de phase thermique la répartit
        let cap = self.latent_cap(c, liq, t, dt);
        // chaleur latente pour ESTIMER la masse à changer (le transfert lui-même garde l'énergie exacte) : évaluée dans le
        // domaine de validité de p_sat (≤ 640 K) et bornée par le bas — h_v − h_l extrapolé linéairement devient NÉGATIF vers
        // 1450 K pour l'eau (liquide mêlé à de l'huile à 2000 K) et inversait le sens du transfert (masse de vapeur < 0)
        let latent = self.reg.latent_heat(pc, t.clamp(200.0, 640.0)).max(0.05 * pc.l_ref);
        let rho_v = pv.rho(p, t);
        let mut dm = 0.0;
        let mut bulk_boiling = false;
        // relaxation de l'écart à T_sat sur `phase_relaxation_time` (modèle de Lee) : instantanée pour dt ≫ τ (comportement
        // historique), ∝ dt pour dt ≪ τ — sans elle, ébullition et condensation alternent d'un pas à l'autre dans un liquide confiné
        let relax = 1.0 - (-dt / self.phase_relaxation_time.max(1e-12)).exp();
        let rate_cap = self.phase_volume_limit * dt / self.phase_relaxation_time.max(1e-12);
        if t > tsat && ml > 1e-12 {
            let dm_e = (cap * (t - tsat) / latent * relax).min(ml);
            let gas = av + a_other_gas;
            let resolved = gas > 0.02 || (al < 0.98 && gas > 0.0 && a_other_gas > 0.0);
            if resolved && al > 1e-6 {
                // interface résolue (Hardt–Wondra) : ancrage à T_sat
                dm = dm_e;
            } else if av >= 1e-7 && a_other_gas < 1e-9 {
                // germes sous-maille : Schnerr–Sauer (croissance), plafonné par l'énergie disponible
                let r_b = (av / (1.0 - av).max(1e-9) * 3.0 / (4.0 * std::f64::consts::PI * self.nuclei_density)).cbrt();
                let ps = pc.p_sat(t);
                let rho_m = self.rho_mix[c];
                let rate = rho_v * pl.rho(p, t) / rho_m * av * (1.0 - av) * 3.0 / r_b.max(1e-9) * (2.0 / 3.0 * (ps - p).max(0.0) / pl.rho(p, t)).sqrt();
                // ébullition en volume (liquide chauffé) : la croissance des bulles est limitée par la chaleur disponible, pas par
                // l'inertie ; au-delà de `boil_superheat_max` le liquide ne reste plus métastable (ébullition hétérogène)
                // (surchauffe THERMIQUE, mesurée à max(p, 1 atm) : une dépression — cavitation — reste pilotée par l'inertie)
                let excess = t - pc.t_sat(p.max(101325.0)) - self.boil_superheat_max;
                let thermal = if excess > 0.0 { (cap * excess / latent * relax).min(ml) } else { 0.0 };
                bulk_boiling = excess > 0.0;
                dm = (rate * dt).max(thermal).min(dm_e);
            } else if av < 1e-7 && a_other_gas < 1e-9 && t - tsat > self.nucleation_superheat {
                // création de germes (nucléation) : fraction nucleation_alpha de vapeur
                dm = (self.nucleation_alpha * rho_v).min(dm_e);
            }
        } else if t < tsat && mv > 1e-12 && al > 1e-6 {
            // condensation : interface résolue ancrée à T_sat ; sous-maille par Schnerr–Sauer
            let dm_e = (cap * (tsat - t) / latent * relax).min(mv);
            let gas = av + a_other_gas;
            if gas > 0.02 || a_other_gas > 0.0 {
                dm = -dm_e;
            } else if av > 1e-7 {
                let r_b = (av / (1.0 - av).max(1e-9) * 3.0 / (4.0 * std::f64::consts::PI * self.nuclei_density)).cbrt();
                let ps = pc.p_sat(t);
                let rho_m = self.rho_mix[c];
                let rate = rho_v * pl.rho(p, t) / rho_m * av * (1.0 - av) * 3.0 / r_b.max(1e-9) * (2.0 / 3.0 * (p - ps).max(0.0) / pl.rho(p, t)).sqrt();
                dm = -(rate * dt).max(dm_e * 0.0).min(dm_e).min(mv);
            }
        }
        // cavité discrète (DVCM) : la pression a atteint p_sat (plancher du solveur de pression) et le liquide ne remplit plus la
        // cellule : la vapeur à p_sat comble exactement le déficit de volume (cinématique, pas de limite de vitesse de croissance)
        let mut cavity = 0.0;
        if ml > 1e-12 && al > 1e-3 && dm >= 0.0 {
            let ps = pc.p_sat(t);
            // seulement dans une cellule que le solveur de pression a dû bloquer au plancher p_sat au pas précédent (traction) —
            // pas dans un liquide surchauffé ni à l'équilibre de saturation, qui n'est pas en traction
            if self.pressure_clamped[c] && p <= 1.01 * ps {
                let vv = self.cell_volume(c, ps);
                if vv < 1.0 {
                    let denom = (1.0 / pv.rho(ps, t) - 1.0 / pl.rho(ps, t)).max(1e-12);
                    cavity = ((1.0 - vv) / denom).min(ml - dm);
                    // même débit volumique maximal que la vaporisation (rate_cap ∝ dt) : remplie d'un bloc, la cavité vidait
                    // le liquide (et refroidissait la cellule sous 0 K) quel que soit dt — le filet de sécurité ne pouvait rien
                    // (huile à 2000 K au contact de l'eau chaude, cuve fermée)
                    cavity = cavity.min(rate_cap / denom);
                    let dv = cavity * denom;
                    if dv > 1e-3 {
                        dt_phase = dt_phase.min(0.5 * self.phase_volume_limit * dt / dv);
                    }
                }
            }
        }
        if dm != 0.0 {
            // couplage implicite local : on ne crée/détruit pas plus de vapeur que ce qui ramène la cellule à p = p_sat(T)
            // (sinon un pas explicite dépasse l'équilibre : 1 kg d'eau → 1600 m³ de vapeur)
            let ps = pc.p_sat(t);
            let vv = self.cell_volume(c, ps);
            let denom = 1.0 / pv.rho(ps, t) - 1.0 / pl.rho(ps, t);
            if dm > 0.0 {
                // … sauf ébullition en volume d'un liquide chauffé (surchauffe > boil_superheat_max) : la vapeur y repousse le liquide, ce que
                // fait la projection de pression ; la production est bornée à `phase_volume_limit` du volume de la cellule par pas,
                // et le pas suivant est réduit en conséquence (voir dt_phase)
                let pe = p.max(pc.p_sat(t)); // la vapeur formée est au moins à sa pression de saturation
                let dv_unit = (1.0 / pv.rho(pe, t) - 1.0 / pl.rho(pe, t)).max(1e-12);
                let by_volume = self.phase_volume_limit / dv_unit;
                let closure = ((1.0 - vv) / denom).max(0.0);
                dm = dm.min(if al > 0.98 && bulk_boiling { closure.max(by_volume) } else { closure });
                // débit volumique borné à phase_volume_limit / phase_relaxation_time (≈ 2500 /s) : sans cette borne, un liquide
                // porté bien au-delà de T_sat (eau au contact d'huile à 2000 K, même température dans la cellule) se vaporise d'un
                // bloc quel que soit dt, la vitesse produite varie en 1/dt et réduire le pas ne sert à rien
                dm = dm.min(rate_cap / dv_unit);
                let dv = dm * dv_unit;
                if dv > 1e-3 {
                    dt_phase = dt_phase.min(0.5 * self.phase_volume_limit * dt / dv);
                }
            } else {
                dm = -((-dm).min(((vv - 1.0) / denom).max(0.0)));
                // effondrement d'une bulle dans un liquide froid : au plus `phase_volume_limit` du volume de la cellule par pas
                // (sinon le liquide s'y précipite en un pas : coup de bélier de plusieurs GPa)
                let pe = p.max(pc.p_sat(t)); // la vapeur formée est au moins à sa pression de saturation
                let dv_unit = (1.0 / pv.rho(pe, t) - 1.0 / pl.rho(pe, t)).max(1e-12);
                dm = -((-dm).min(self.phase_volume_limit.min(rate_cap) / dv_unit));
                let dv = -dm * dv_unit;
                if dv > 1e-3 {
                    dt_phase = dt_phase.min(0.5 * self.phase_volume_limit * dt / dv);
                }
            }
        }
        let mut dm = dm + cavity.max(0.0);
        let chi = self.thermal_coupling(c, dt);
        if dm > 0.0 {
            // la chaleur latente prélevée ne peut pas faire tomber T de plus de la moitié de l'écart à T_PW_MIN (cavité remplie de
            // vapeur dense dans une eau très chaude : sinon T < 0). `transfer` la répartit au prorata des capacités : tous les
            // groupes qui y participent baissent d'autant — c'est le plus froid qui borne (air détendu à 130 K à côté d'eau à
            // 430 K : borné par l'eau seule, l'air passait sous 0 K)
            let gl = self.group_of[liq];
            let mut head = t - T_PW_MIN;
            if chi > 0.0 && gl != self.group_of[vap] {
                for g in 0..self.groups.len() {
                    if g != gl && self.group_mass(g, c) > 0.0 && !self.latent_excluded(g, c) {
                        head = head.min(self.tg[g][c] - T_PW_MIN);
                    }
                }
            }
            dm = dm.min(0.5 * cap * head.max(0.0) / latent);
        }
        if dm != 0.0 {
            return (Some((dm, tsat.min(t), chi)), dt_phase);
        }
        (None, dt_phase)
    }

    pub(crate) fn phase_change_step(&mut self, dt: f64) {
        let (ng, nc) = (self.groups.len().max(1), self.nx * self.ny);
        if self.pc_dvol.len() != ng || self.pc_dvol[0].len() != nc {
            self.pc_dvol = vec![vec![0.0; nc]; ng];
        } else {
            self.pc_dvol.iter_mut().for_each(|v| v.fill(0.0));
        }
        if !self.phase_change {
            self.dt_phase = f64::INFINITY;
            return;
        }
        let n = self.nx * self.ny;
        let groups = self.reg.miscible_groups();
        let mut dt_phase = f64::INFINITY;
        for (pi, pc) in self.reg.changes.clone().iter().enumerate() {
            let (liq, vap) = (pc.liquid, pc.vapor);
            let (pl, pv) = (&self.reg.phases[liq].clone(), &self.reg.phases[vap].clone());
            // gaz miscibles avec la vapeur (air humide, fumées) : la saturation se fait à la PRESSION PARTIELLE de la vapeur (loi de Dalton)
            let others: Vec<usize> = groups
                .iter()
                .find(|g| g.contains(&vap))
                .map(|g| g.iter().copied().filter(|&k| k != vap && self.reg.phases[k].is_gas()).collect())
                .unwrap_or_default();
            // décisions cellule par cellule (lecture seule, en parallèle), puis transferts dans l'ordre des cellules (sommes inchangées) ;
            // températures des cellules touchées recalculées ensuite, en parallèle
            let dec: Vec<(Option<(f64, f64, f64)>, f64)> =
                super::mp_par::collect(n, MIN_HEAVY, |c| self.phase_decision(c, pc, pl, pv, &others, dt));
            let mut touched = vec![false; n];
            for (c, &(act, dtp)) in dec.iter().enumerate() {
                dt_phase = dt_phase.min(dtp);
                if let Some((dm, tv, chi)) = act {
                    self.transfer_nosync(c, liq, vap, dm, tv, chi);
                    self.transferred[pi] += dm * self.dx * self.dx;
                    touched[c] = true;
                }
            }
            self.sync_cells(|c| touched[c]);
            if !others.is_empty() {
                self.surface_exchange(pi, &others);
            }
        }
        self.dt_phase = dt_phase.max(1e-8);
    }

    /// Gel / fusion (`Registry::fusions` : eau ↔ glace), méthode enthalpique à la température des groupes : un liquide plus froid que T_f
    /// gèle juste assez pour que sa chaleur latente le ramène à T_f (la glace naît à T_f), un solide plus chaud fond juste assez pour
    /// revenir à T_f (l'eau naît à T_f) ; tout gèle (fond) quand la chaleur latente de tout le liquide (solide) n'y suffit pas. La vitesse
    /// est celle de l'arrivée de la chaleur (conduction, échange entre groupes) : aucun paramètre. Masse et énergie exactement conservées ;
    /// en parallèle (chaque cellule ne dépend que d'elle-même), masses gelées sommées ensuite dans l'ordre des cellules.
    /// Surfusion (ΔT_n = `supercooling` > 0) : le liquide ne gèle que s'il a un GERME — de la glace dans la cellule (fraction
    /// ≥ `FUSION_SEED_ALPHA`), le front de dendrites arrivé d'une voisine (`advance_fusion_front`), ou plus de ΔT_n de surfusion
    /// (germination spontanée) ; il gèle alors d'un coup jusqu'à T_f (une eau à −8 °C laisse 10 % de glace : la neige fondante).
    pub(crate) fn fusion_step(&mut self, dt: f64) {
        use super::mp_par::for_ranges;
        use super::multiphase::SyncPtr;
        use super::phases::FUSION_SEED_ALPHA;
        let nf = self.reg.fusions.len();
        if self.frozen.len() != nf {
            self.frozen = vec![0.0; nf];
        }
        let n = self.nx * self.ny;
        if self.fusion_front.len() != nf || self.fusion_front.iter().any(|v| v.len() != n) {
            self.fusion_front = vec![vec![0.0; n]; nf];
        }
        if !self.phase_change || nf == 0 {
            return;
        }
        let a2 = self.dx * self.dx;
        for fi in 0..nf {
            let fu = self.reg.fusions[fi].clone();
            let (l, s, tm) = (fu.liquid, fu.solid, fu.t_melt);
            let (gl, gs) = (self.group_of[l], self.group_of[s]);
            let dtn = fu.supercooling;
            if dtn > 0.0 {
                self.advance_fusion_front(fi, dt);
            }
            // chaleur latente cohérente avec les énergies du solveur (e_l(T_f) − e_s(T_f) = L_f par construction)
            let (el_m, es_m) = (self.reg.phases[l].e_int(tm), self.reg.phases[s].e_int(tm));
            let lf = (el_m - es_m).max(1.0);
            let members_l: Vec<usize> = self.groups[gl].clone();
            let mut dm_cell = vec![0.0f64; n];
            {
                let mp: Vec<SyncPtr<f64>> = self.mass.iter_mut().map(|v| SyncPtr(v.as_mut_ptr())).collect();
                let egp: Vec<SyncPtr<f64>> = self.eg.iter_mut().map(|v| SyncPtr(v.as_mut_ptr())).collect();
                let dmp = SyncPtr(dm_cell.as_mut_ptr());
                let this = &*self;
                let members_l = &members_l;
                let front = &self.fusion_front[fi];
                for_ranges(n, MIN_HEAVY, |lo, hi| {
                    for c in lo..hi {
                        if this.is_solid(c) || this.pinned(c) {
                            continue;
                        }
                        // germe (surfusion) : glace dans la cellule, front de dendrites arrivé, germination spontanée ; sans surfusion, partout
                        let seeded = dtn <= 0.0 || this.alpha[s][c] >= FUSION_SEED_ALPHA || front[c] >= 1.0 || tm - this.tg[gl][c] > dtn;
                        // SAFETY : la cellule c n'est lue et écrite que par sa tranche
                        unsafe {
                            let ml = *mp[l].at(c);
                            let mut dm = 0.0;
                            // (les deux, indépendamment : une eau à T_f à l'arrondi près ne doit pas empêcher la glace de fondre)
                            if ml > 1e-12 && this.tg[gl][c] < tm && seeded {
                                // gel : la chaleur qui ramènerait le groupe du liquide à T_f vient de sa chaleur latente
                                let e_tm: f64 = members_l.iter().map(|&k| (*mp[k].at(c)).max(0.0) * this.reg.phases[k].e_int(tm)).sum();
                                let d = ((e_tm - *egp[gl].at(c)) / lf).clamp(0.0, ml);
                                *mp[l].at(c) -= d;
                                *mp[s].at(c) += d;
                                *egp[gl].at(c) -= d * es_m;
                                *egp[gs].at(c) += d * es_m;
                                dm += d;
                                // liquide tout gelé : le reste de son énergie (négatif quand sa chaleur latente n'a pas suffi à le ramener à
                                // T_f) passe au solide AVANT le test de fusion ci-dessous. Sans cela le solide, lu sans ce déficit, refondait
                                // un peu, et le liquide qui renaissait héritait du déficit : trace de lave refroidie à 618 K par l'air, gelée,
                                // refondue à −1316 K (pas refusé à tout dt).
                                if members_l.iter().map(|&k| (*mp[k].at(c)).max(0.0)).sum::<f64>() <= 0.0 {
                                    *egp[gs].at(c) += *egp[gl].at(c);
                                    *egp[gl].at(c) = 0.0;
                                }
                            }
                            // (température du solide relue sur son énergie : le gel ci-dessus a pu la changer)
                            let ms = *mp[s].at(c);
                            if ms > 1e-12 && *egp[gs].at(c) > ms * es_m {
                                // fusion (groupe granulaire : cette seule phase ; glace née ci-dessus comprise)
                                let d = ((*egp[gs].at(c) - ms * es_m) / lf).clamp(0.0, ms);
                                *mp[s].at(c) -= d;
                                *mp[l].at(c) += d;
                                *egp[gs].at(c) -= d * el_m;
                                *egp[gl].at(c) += d * el_m;
                                dm -= d;
                            }
                            if dm != 0.0 {
                                // groupe vidé : le reste de son énergie (la chaleur qui n'a pas suffi à tout geler / fondre) passe à l'autre
                                let mgl: f64 = members_l.iter().map(|&k| (*mp[k].at(c)).max(0.0)).sum();
                                if mgl <= 0.0 {
                                    *egp[gs].at(c) += *egp[gl].at(c);
                                    *egp[gl].at(c) = 0.0;
                                } else if *mp[s].at(c) <= 0.0 {
                                    *egp[gl].at(c) += *egp[gs].at(c);
                                    *egp[gs].at(c) = 0.0;
                                }
                                *dmp.at(c) = dm;
                            }
                        }
                    }
                });
            }
            let frozen: f64 = dm_cell.iter().sum();
            self.frozen[fi] += frozen * a2;
            self.sync_cells(|c| dm_cell[c] != 0.0);
        }
    }

    /// Germe de la paire `fi` dans la cellule c (surfusion) : des cristaux du solide s (fraction ≥ `FUSION_SEED_ALPHA` : en dessous, les
    /// traces étalées par le transport avanceraient d'une maille par pas), ou du solide là où le front de dendrites est passé (front ≥ 1).
    pub(crate) fn fusion_germ(&self, s: usize, c: usize, front: &[f64]) -> bool {
        use super::phases::FUSION_SEED_ALPHA;
        self.alpha[s][c] >= FUSION_SEED_ALPHA || (front.get(c).copied().unwrap_or(0.0) >= 1.0 && self.mass[s][c] > 1e-12)
    }

    /// Surfusion : avance pendant dt le front de dendrites de la paire `fi`. Dans une cellule de liquide surfondu (ΔT = T_f − T > 0) sans
    /// germe (`fusion_germ`) dont une voisine a un germe, le front avance de v(ΔT) dt / dx (voisine par une face ; dt / (√2 dx) par un
    /// coin) ; la cellule germe à 1 (elle gèle alors jusqu'à T_f) et garde l'excédent, que ses voisines par une face reprennent au pas
    /// suivant : le front avance à v exactement, quel que soit le pas (≤ dx / v : `front_dt_bound`). Germes relevés sur l'état d'avant ;
    /// une cellule germée n'est pas modifiée (ses voisines lisent son excédent : aucun conflit, en parallèle comme sur le GPU) ; le front
    /// s'efface dans une cellule qui n'est plus surfondue. Sans effet sur la masse et l'énergie (seul `fusion_step` gèle).
    fn advance_fusion_front(&mut self, fi: usize, dt: f64) {
        use super::mp_par::{for_ranges, map_ranges};
        use super::multiphase::SyncPtr;
        let fu = self.reg.fusions[fi].clone();
        let (l, s, tm) = (fu.liquid, fu.solid, fu.t_melt);
        let gl = self.group_of[l];
        let n = self.nx * self.ny;
        let old = std::mem::take(&mut self.fusion_front[fi]);
        let germ: Vec<bool> = map_ranges(n, MIN_HEAVY, |lo, hi| (lo..hi).map(|c| self.fusion_germ(s, c, &old)).collect::<Vec<bool>>()).concat();
        let mut new = old.clone();
        {
            let np_ = SyncPtr(new.as_mut_ptr());
            let this = &*self;
            let (old, fu, germ) = (&old, &fu, &germ);
            for_ranges(n, MIN_HEAVY, |lo, hi| {
                for c in lo..hi {
                    if this.is_solid(c) || this.pinned(c) || germ[c] {
                        continue;
                    }
                    let d_t = tm - this.tg[gl][c];
                    let val = if this.mass[l][c] <= 1e-12 || d_t <= 0.0 {
                        0.0
                    } else {
                        let (face, diag, inh) = this.front_seeds(c, &|q| germ[q], old);
                        let v = fu.dendrite_speed(d_t);
                        let rate = if face { v / this.dx } else if diag { v / (std::f64::consts::SQRT_2 * this.dx) } else { 0.0 };
                        if rate > 0.0 {
                            (old[c].max(inh) + rate * dt).min(2.0)
                        } else {
                            old[c]
                        }
                    };
                    // SAFETY : chaque tranche n'écrit que ses propres cellules
                    unsafe {
                        *np_.at(c) = val;
                    }
                }
            });
        }
        self.fusion_front[fi] = new;
    }

    /// Voisines de c (hors solides) qui ont un germe : par une face, par un coin ; excédent du front (au-delà de 1) le plus grand parmi
    /// les voisines par une face.
    fn front_seeds(&self, c: usize, germ: &dyn Fn(usize) -> bool, front: &[f64]) -> (bool, bool, f64) {
        let (nx, ny) = (self.nx as i64, self.ny as i64);
        let (i, j) = ((c % self.nx) as i64, (c / self.nx) as i64);
        let (mut face, mut diag, mut inh) = (false, false, 0.0f64);
        for (di, dj) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
            let (a, b) = (i + di, j + dj);
            if a < 0 || b < 0 || a >= nx || b >= ny {
                continue;
            }
            let q = (b * nx + a) as usize;
            if self.is_solid(q) || !germ(q) {
                continue;
            }
            if di == 0 || dj == 0 {
                face = true;
                inh = inh.max(front.get(q).copied().unwrap_or(0.0) - 1.0);
            } else {
                diag = true;
            }
        }
        (face, diag, inh)
    }

    /// Borne du pas des fronts de dendrites (surfusion) : le front ne franchit pas plus d'une maille par pas, dt ≤ dx / v(ΔT) dans les
    /// cellules de liquide surfondu (sans germination spontanée) sans germe voisines d'un germe (état du début du pas ; miroir de
    /// `k_burn_dt` sur le GPU).
    pub(crate) fn front_dt_bound(&self) -> f64 {
        if !self.phase_change || !self.reg.fusions.iter().any(|f| f.supercooling > 0.0) {
            return f64::INFINITY;
        }
        let n = self.nx * self.ny;
        let none: Vec<f64> = vec![];
        super::mp_par::map_ranges(n, MIN_HEAVY, |lo, hi| {
            let mut m = f64::INFINITY;
            for c in lo..hi {
                if self.is_solid(c) || self.pinned(c) {
                    continue;
                }
                for (fi, fu) in self.reg.fusions.iter().enumerate() {
                    if fu.supercooling <= 0.0 {
                        continue;
                    }
                    let (l, s) = (fu.liquid, fu.solid);
                    let front: &[f64] = self.fusion_front.get(fi).map(|v| v.as_slice()).unwrap_or(&none);
                    let d_t = fu.t_melt - self.tg[self.group_of[l]][c];
                    if self.mass[l][c] <= 1e-12 || d_t <= 0.0 || d_t > fu.supercooling || self.fusion_germ(s, c, front) {
                        continue;
                    }
                    let (face, diag, _) = self.front_seeds(c, &|q| self.fusion_germ(s, q, front), front);
                    if face || diag {
                        m = m.min(self.dx / fu.dendrite_speed(d_t).max(1e-30));
                    }
                }
            }
            m
        })
        .into_iter()
        .fold(f64::INFINITY, f64::min)
    }

    /// Évaporation / condensation à travers une interface ALIGNÉE sur la grille (cellule de gaz pur voisine d'une cellule de liquide sans gaz :
    /// aucune cellule mixte, donc rien à faire pour le traitement cellule par cellule). La cellule de gaz est amenée à saturation
    /// (x_v·p = p_sat(T_surface)) ; la chaleur latente est prise au LIQUIDE (refroidissement par évaporation), la vapeur entre dans le gaz à
    /// la température du gaz ; la condensation réchauffe le liquide. Masse et énergie exactement conservées.
    pub(crate) fn surface_exchange(&mut self, pi: usize, others: &[usize]) {
        let pc = self.reg.changes[pi].clone();
        let (liq, vap) = (pc.liquid, pc.vapor);
        let (nx, ny) = (self.nx, self.ny);
        let np = self.reg.phases.len();
        let gas_ids: Vec<usize> = (0..np).filter(|&k| self.reg.phases[k].is_gas()).collect();
        for c in 0..nx * ny {
            if self.is_solid(c) || self.pinned(c) || self.alpha[liq][c] > 1e-6 {
                continue;
            }
            let n_o: f64 = others.iter().map(|&k| self.mass[k][c].max(0.0) / self.reg.phases[k].molar_mass).sum();
            if n_o <= 1e-9 {
                continue;
            }
            let (i, j) = (c % nx, c / nx);
            let nb = [(i > 0).then(|| c - 1), (i + 1 < nx).then(|| c + 1), (j > 0).then(|| c - nx), (j + 1 < ny).then(|| c + nx)];
            // voisin liquide « pur » (gaz < 0.1 % : les traces laissées par l'advection ne doivent pas couper l'évaporation de la
            // surface) : interface entre les deux cellules
            let Some(l) = nb.into_iter().flatten().find(|&b| {
                !self.is_solid(b) && !self.pinned(b) && self.alpha[liq][b] > 0.5 && gas_ids.iter().map(|&k| self.alpha[k][b]).sum::<f64>() < 1e-3
            }) else {
                continue;
            };
            let p = self.p[c];
            let (gl, gv) = (self.group_of[liq], self.group_of[vap]);
            let (tg, mv) = (self.tg[gv][c], self.mass[vap][c]);
            let ml = self.mass[liq][l];
            let ev = self.reg.phases[vap].e_int(tg);
            let mvm = self.reg.phases[vap].molar_mass;
            // groupe du liquide dans sa cellule (seul concerné : une autre phase liquide voisine garde sa température)
            let liq_masses: Vec<f64> = (0..np).map(|k| if self.group_of[k] == gl { self.mass[k][l] } else { 0.0 }).collect();
            let el = self.eg[gl][l];
            let phases = &self.reg.phases;
            // T de surface = T du liquide après l'échange (il fournit / reçoit la chaleur latente)
            let t_liq = |dm: f64| {
                let ms = liq_masses.iter().enumerate().map(|(k, &m)| if k == liq { (m - dm).max(0.0) } else { m });
                super::multiphase::temp_from_masses(phases, ms, el - ev * dm).max(150.0)
            };
            let f = |dm: f64| {
                let nv = ((mv + dm) / mvm).max(0.0);
                nv / (nv + n_o) * p - pc.p_sat(t_liq(dm))
            };
            let f0 = f(0.0);
            if f0.abs() < 1e-3 * pc.p_sat(tg).max(1.0) || pc.p_sat(t_liq(0.0)) >= 0.98 * p {
                continue;
            }
            let (lo, hi) = if f0 < 0.0 { (0.0, 0.2 * ml) } else { (-mv, 0.0) };
            let dm = if f(lo) >= 0.0 {
                lo
            } else if f(hi) <= 0.0 {
                hi
            } else {
                let (mut a, mut b) = (lo, hi);
                for _ in 0..50 {
                    let m = 0.5 * (a + b);
                    if f(m) < 0.0 {
                        a = m;
                    } else {
                        b = m;
                    }
                }
                0.5 * (a + b)
            };
            if dm == 0.0 {
                continue;
            }
            self.mass[liq][l] -= dm;
            self.mass[vap][c] += dm;
            self.eg[gl][l] -= ev * dm;
            self.eg[gv][c] += ev * dm;
            self.transferred[pi] += dm * self.dx * self.dx;
            self.cell_sync(l);
            self.cell_sync(c);
        }
    }

    /// Dissolution des gaz dans les liquides (loi de Henry, `Registry::dissolutions`). Là où le gaz G touche le liquide qui porte
    /// son fluide dissous D — dans une maille mixte, ou d'une maille de gaz à sa voisine de liquide par une interface alignée sur la
    /// grille —, l'interface est à l'équilibre avec la pression partielle du gaz, c_s = H(T_L) x_G p (x_G = n_G / n_gaz, Dalton,
    /// gaz du groupe de G ; T_L température du liquide), et le liquide de la maille s'en approche au flux k_L (c_s − c) par unité
    /// de surface (film liquide : c'est le liquide, D ≈ 2e-9 m²/s, qui règle le débit). Surface par unité de volume 1/dx, d'où
    /// la relaxation dm = dm_eq (1 − exp(−λ dt)), λ = k_L / (V_L dx), dm_eq le transfert qui mettrait le liquide de la maille à
    /// l'équilibre ((m_D + dm)/(M_D V_L) = H x_G p, gaz de la maille appauvri d'autant ; V_L volume du liquide par m³ de maille) :
    /// jamais au-delà de l'équilibre, quel que soit dt. k_L = 2 D / (V_L dx) + √(D S) :
    /// - diffusion depuis l'interface jusqu'au centre du liquide de la maille (Fick, condition de Dirichlet à l'interface : la
    ///   discrétisation en volumes finis de la diffusion, exacte quand la maille résout la couche de diffusion — absorption par
    ///   l'eau calme, théorie de la pénétration à quelques % près) ;
    /// - renouvellement de la surface par l'écoulement, sous la maille : modèle de divergence de surface (Banerjee, Lakehal et
    ///   Fulgosi 2004 ; Lamont et Scott 1970), S le taux de déformation de la maille de liquide (1/s). Autour d'une bulle qui monte à
    ///   U, S ≈ U/d donne k_L ≈ √(D U/d), la pénétration de Higbie 1.13 √(D U/d) à 12 % près ; la couche de diffusion (√(D d/U) ≈
    ///   10 µm) est cent fois plus mince que la maille, l'équilibre de toute la maille dissolvait une bulle de 8 mm en 0.1 s.
    /// dm > 0 dissout, dm < 0 dégaze. Comme l'évaporation : au plus `phase_volume_limit` du volume de la maille de gaz échangé par
    /// pas. Énergie : le gaz qui se dissout
    /// emporte e_G(T_G) au liquide, celui qui dégaze naît à la température du liquide, qui lui cède e_G(T_L) ; l'écart e_G − e_D
    /// (pression de la place libérée et chaleur de dissolution, `Registry::add_dissolution`) chauffe ou refroidit le liquide. Masse
    /// et énergie exactement conservées ; pas de germination de bulles dans le liquide sursaturé (il ne dégaze que par sa surface).
    pub(crate) fn dissolution_step(&mut self, dt: f64) {
        let nd = self.reg.dissolutions.len();
        if self.dissolved.len() != nd {
            self.dissolved = vec![0.0; nd];
        }
        if nd == 0 {
            return;
        }
        let (nx, ny) = (self.nx, self.ny);
        let np = self.reg.phases.len();
        for di in 0..nd {
            let d = self.reg.dissolutions[di].clone();
            let (g, s) = (d.gas, d.dissolved);
            let (gg, gl) = (self.group_of[g], self.group_of[s]);
            if gg == gl {
                continue; // (gaz et dissous miscibles : pas d'interface entre eux)
            }
            let gas_k: Vec<usize> = (0..np).filter(|&k| self.group_of[k] == gg).collect();
            let liq_k: Vec<usize> = (0..np).filter(|&k| self.group_of[k] == gl).collect();
            let solvent_k: Vec<usize> = liq_k.iter().copied().filter(|&k| k != s).collect();
            let all_gas: Vec<usize> = (0..np).filter(|&k| self.reg.phases[k].is_gas()).collect();
            let (mg_m, md_m) = (self.reg.phases[g].molar_mass, self.reg.phases[s].molar_mass);
            for c in 0..nx * ny {
                if self.is_solid(c) || self.pinned(c) {
                    continue;
                }
                // gaz du groupe de G dans c (sans lui, rien à équilibrer)
                let n_gas: f64 = gas_k.iter().map(|&k| self.mass[k][c].max(0.0) / self.reg.phases[k].molar_mass).sum();
                if n_gas <= 1e-12 {
                    continue;
                }
                let liq_c: f64 = solvent_k.iter().map(|&k| self.alpha[k][c]).sum();
                // liquide de l'interface : celui de c (maille mixte), puis, si c est surtout du gaz, une voisine de liquide pur (sans
                // gaz : interface alignée sur la grille). Les deux : les traces de liquide qu'y laisse l'advection ne doivent pas
                // couper l'échange avec la nappe voisine (elle restait à 60 % de l'équilibre)
                let (i, j) = (c % nx, c / nx);
                let nb = [(i > 0).then(|| c - 1), (i + 1 < nx).then(|| c + 1), (j > 0).then(|| c - nx), (j + 1 < ny).then(|| c + nx)];
                let pool = (liq_c < 0.5)
                    .then(|| {
                        nb.into_iter().flatten().find(|&b| {
                            !self.is_solid(b)
                                && !self.pinned(b)
                                && solvent_k.iter().map(|&k| self.alpha[k][b]).sum::<f64>() > 0.5
                                && all_gas.iter().map(|&k| self.alpha[k][b]).sum::<f64>() < 1e-3
                        })
                    })
                    .flatten();
                for l in [(liq_c > 1e-6).then_some(c), pool].into_iter().flatten() {
                    let n_gas: f64 = gas_k.iter().map(|&k| self.mass[k][c].max(0.0) / self.reg.phases[k].molar_mass).sum();
                    let (p, pl) = (self.p[c], self.p[l]);
                    let (tgas, tliq) = (self.tg[gg][c], self.tg[gl][l]);
                    let (mg, md) = (self.mass[g][c].max(0.0), self.mass[s][l].max(0.0));
                    if mg <= 0.0 && md <= 0.0 {
                        continue;
                    }
                    let v_solvent: f64 = solvent_k.iter().map(|&k| self.mass[k][l].max(0.0) / self.reg.phases[k].rho(pl, tliq)).sum();
                    if v_solvent <= 1e-9 {
                        continue;
                    }
                    let rho_d = self.reg.phases[s].rho(pl, tliq);
                    let h = d.henry_at(tliq);
                    let v_l = (v_solvent + md / rho_d).min(1.0);
                    let dif = self.reg.phases[s].diffusivity_at(tliq, pl);
                    let k_l = 2.0 * dif / (v_l * self.dx) + (dif * self.strain_rate(l)).sqrt();
                    let relax = 1.0 - (-k_l * dt / (v_l * self.dx)).exp();
                    let f = |dm: f64| {
                        let c_d = (md + dm) / md_m / (v_solvent + (md + dm) / rho_d);
                        let x_g = ((mg - dm) / mg_m).max(0.0) / (n_gas - dm / mg_m).max(1e-300);
                        c_d - h * x_g * p
                    };
                    let f0 = f(0.0);
                    if f0.abs() <= 1e-6 * h * p {
                        continue;
                    }
                    // volume de gaz échangé borné à phase_volume_limit de la maille
                    let rho_g = self.reg.phases[g].rho(p, if f0 < 0.0 { tgas } else { tliq }).max(1e-9);
                    let cap = self.phase_volume_limit * rho_g;
                    let (lo, hi) = if f0 < 0.0 { (0.0, mg.min(cap)) } else { (-md.min(cap), 0.0) };
                    let dm = if f(lo) >= 0.0 {
                        lo
                    } else if f(hi) <= 0.0 {
                        hi
                    } else {
                        let (mut a, mut b) = (lo, hi);
                        for _ in 0..60 {
                            let m = 0.5 * (a + b);
                            if f(m) < 0.0 {
                                a = m;
                            } else {
                                b = m;
                            }
                        }
                        0.5 * (a + b)
                    };
                    let dm = dm * relax;
                    if dm == 0.0 {
                        continue;
                    }
                    let e = self.reg.phases[g].e_int(if dm > 0.0 { tgas } else { tliq });
                    self.mass[g][c] -= dm;
                    self.mass[s][l] += dm;
                    self.eg[gg][c] -= e * dm;
                    self.eg[gl][l] += e * dm;
                    self.dissolved[di] += dm * self.dx * self.dx;
                    self.cell_sync(c);
                    if l != c {
                        self.cell_sync(l);
                    }
                }
            }
        }
    }

    /// Taux de déformation de la maille c, S = √(2 (∂u/∂x)² + 2 (∂v/∂y)² + (∂u/∂y + ∂v/∂x)²) (1/s) : vitesses des faces ; dérivées
    /// croisées centrées sur les vitesses moyennes des voisines (décentrées au bord)
    pub(crate) fn strain_rate(&self, c: usize) -> f64 {
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        let (i, j) = (c % nx, c / nx);
        let uc = |i: usize, j: usize| 0.5 * (self.u[self.uidx(i, j)] + self.u[self.uidx(i + 1, j)]);
        let vc = |i: usize, j: usize| 0.5 * (self.v[self.vidx(i, j)] + self.v[self.vidx(i, j + 1)]);
        let dudx = (self.u[self.uidx(i + 1, j)] - self.u[self.uidx(i, j)]) / dx;
        let dvdy = (self.v[self.vidx(i, j + 1)] - self.v[self.vidx(i, j)]) / dx;
        let (j0, j1) = (j.saturating_sub(1), (j + 1).min(ny - 1));
        let (i0, i1) = (i.saturating_sub(1), (i + 1).min(nx - 1));
        let dudy = if j1 > j0 { (uc(i, j1) - uc(i, j0)) / ((j1 - j0) as f64 * dx) } else { 0.0 };
        let dvdx = if i1 > i0 { (vc(i1, j) - vc(i0, j)) / ((i1 - i0) as f64 * dx) } else { 0.0 };
        (2.0 * dudx * dudx + 2.0 * dvdy * dvdy + (dudy + dvdx).powi(2)).sqrt()
    }

    /// Équilibre liquide ↔ vapeur dans un gaz mélangé (Dalton) : cherche dm (kg/m³, > 0 = évaporation) tel que la pression partielle de
    /// vapeur x_v·p égale p_sat(T') après le refroidissement / réchauffement latent (énergie interne conservée : c·ΔT = −dm·(e_v − e_l)).
    /// Évaporation : seulement s'il y a du liquide ; condensation : sur du liquide, ou en brouillard au-delà de 5 % de sursaturation.
    /// La cellule d'interface est ainsi saturée ; l'évaporation est ensuite limitée par la diffusion de la vapeur (loi de Fick).
    fn partial_pressure_equilibrium(&self, c: usize, pc: &super::phases::PhaseChange, n_o: f64, ml: f64, mv: f64, al: f64, dt: f64) -> Option<f64> {
        let (t, p) = (self.phase_temp(pc.liquid, c), self.p[c]);
        let (pl, pv) = (&self.reg.phases[pc.liquid], &self.reg.phases[pc.vapor]);
        // la chaleur latente vient du liquide et des groupes qui lui sont couplés ; sans liquide (brouillard) : de la cellule entière.
        // Liquide : celui qui reste après le transfert (`transfer_nosync`), C − dm·c_l
        let cap = if ml > 1e-12 { self.latent_cap(c, pc.liquid, t, dt) } else { self.heat_capacity(c) }.max(1e-30);
        let cl = if ml > 1e-12 { pl.c_e_at(t) } else { 0.0 };
        let lat_u = (pv.e_int(t) - pl.e_int(t)).max(1.0);
        let mvm = pv.molar_mass;
        let f = |dm: f64| {
            let tn = (t - lat_u * dm / (cap - dm * cl).max(1e-30)).max(150.0);
            let nv = ((mv + dm) / mvm).max(0.0);
            nv / (nv + n_o) * p - pc.p_sat(tn)
        };
        let f0 = f(0.0);
        let (lo, hi) = if f0 < 0.0 && ml > 1e-12 && al > 1e-6 {
            (0.0, ml)
        } else if f0 > 0.0 && mv > 1e-12 && (al > 1e-6 || f0 > 0.05 * pc.p_sat(t)) {
            (-mv, 0.0)
        } else {
            return Some(0.0);
        };
        // f croît avec dm : bracketing puis dichotomie
        let (flo, fhi) = (f(lo), f(hi));
        if flo >= 0.0 {
            return Some(lo);
        }
        if fhi <= 0.0 {
            return Some(hi);
        }
        let (mut a, mut b) = (lo, hi);
        for _ in 0..50 {
            let m = 0.5 * (a + b);
            if f(m) < 0.0 {
                a = m;
            } else {
                b = m;
            }
            if (b - a).abs() <= 1e-12 * (ml + mv).max(1e-12) {
                break;
            }
        }
        Some(0.5 * (a + b))
    }

    /// Travail de pression : e −= dt · p · ∇·u (u^{n+1}, p^{n+1}). Corps en mouvement : `p_before`, pression d'avant la projection,
    /// pour la place qu'ils balaient ; `body_room`, place qu'ils ont rendue au fluide pendant le pas au-delà de celle que la
    /// projection précédente avait prévue (fraction de maille, voir `step_raw`)
    /// (en parallèle : chaque cellule ne dépend que d'elle-même ; énergies de groupe mises à jour puis températures, comme `cell_sync`)
    /// `theta_flux` (schéma θ < 1) : flux d'énergie p̄_f Δ_f des faces, Δ = uⁿ⁺¹ − ŵ — voir `theta_energy_flux`.
    pub(crate) fn pressure_work(
        &mut self, dt: f64, p_before: Option<&[f64]>, body_room: Option<&[f64]>, theta_flux: Option<(&[f64], &[f64])>,
    ) {
        let (nx, ny) = (self.nx, self.ny);
        let ng = self.groups.len();
        // corps en mouvement : divergence de la vitesse du mélange fluide + corps (voir `body_mixture_extra`)
        let extra = self.body_mixture_extra();
        // (et place que prend l'union de corps qui se recouvrent là où l'un passe le bord de l'autre, `body_overlap_source`)
        let overlap = self.body_overlap_source();
        let dx2 = self.dx * self.dx;
        let ep = SyncPtr(self.e.as_mut_ptr());
        let tp = SyncPtr(self.temp.as_mut_ptr());
        let egp: Vec<SyncPtr<f64>> = self.eg.iter_mut().map(|v| SyncPtr(v.as_mut_ptr())).collect();
        let tgp: Vec<SyncPtr<f64>> = self.tg.iter_mut().map(|v| SyncPtr(v.as_mut_ptr())).collect();
        // bornes actives par ligne : (mailles, énergie créée J/m³, mailles qui ne sont pas presque vides) — NumDiag::pw_clip*,
        // AUDIT.md D5 ; borne acoustique active : une maille écrêtée dont la capacité dépasse `cap_trace` rend le pas invalide
        let mut rows = vec![(0u64, 0.0f64, 0u64); ny];
        let cap_trace = if self.cfl_acoustic > 0.0 { self.trace_capacity() } else { f64::INFINITY };
        let rp = SyncPtr(rows.as_mut_ptr());
        let this = &*self;
        super::mp_par::for_rows(ny, nx, MIN_HEAVY, |j| {
            let mut egn = [0.0f64; MAX_PHASES];
            let mut tgn = [0.0f64; MAX_PHASES];
            let (mut n_clip, mut e_clip, mut n_real) = (0u64, 0.0f64, 0u64);
            for i in 0..nx {
                let c = this.idx(i, j);
                // (maille entièrement couverte par les corps : sa trace de fluide n'est pas résolue. Là où deux corps se recouvrent, la
                // part des corps du mélange n'y est pas rigide — la partie commune n'a pas de vitesse, `for_face_shares` — et la fausse
                // compression chauffait sans fin la trace d'air d'un bloc entré dans un autre)
                if this.is_solid(c) || this.pinned(c) || this.body_trace(c) {
                    continue;
                }
                // dt·∇·u = variation relative de volume du pas : au-delà de ±50 % la cellule est quasi vide / en cavitation violente,
                // où p·∇·u n'a plus de sens physique (et divise par une capacité calorifique qui tend vers 0)
                // (+ divergence du flux de percolation : le fluide des pores se détend ou se comprime aussi)
                let dq = if this.percolation { this.divergence_of(&this.q_u, &this.q_v, i, j) } else { 0.0 };
                // (corps en mouvement : divergence du mélange, la compression du fluide une fois ôtée la place que les corps prennent ou
                // rendent — le travail d'un piston sur le gaz qu'il comprime)
                // (bornée par la place de la maille, comme dans la projection, `body_room_rate`)
                let mut da = if extra.is_some() || overlap.is_some() { this.body_room_rate(c, dt, extra.as_ref(), overlap.as_deref()) } else { 0.0 };
                // (et l'écart entre la place qu'ils ont rendue pendant ce pas et celle que la projection précédente avait prévue)
                if let Some(r) = body_room {
                    if r[c] != 0.0 {
                        da += r[c] / dt;
                    }
                }
                let pc = this.p[c].max(0.0);
                let mut raw = this.divergence_of(&this.u, &this.v, i, j) + da + dq;
                // (schéma θ : la compression que la fermeture a réalisée, ∇·ŵ, et non ∇·uⁿ⁺¹ — le travail −p ∇·u avec la divergence du
                // flux p̄ Δ, conservatif, `theta_energy_flux`)
                if let Some((fu, fv)) = theta_flux {
                    if pc > 0.0 {
                        raw -= this.divergence_of(fu, fv, i, j) / pc;
                    }
                }
                let d = (dt * raw).clamp(-0.5, 0.5) / dt;
                // au plus −50 % / +100 % de T par pas, et pas de refroidissement sous T_PW_MIN : une cellule presque vide (liquide
                // arraché, poche de gaz raréfiée par un écoulement violent) a une capacité calorifique quasi nulle et p·∇·u y donnerait des
                // températures absurdes (< 50 K → pas refusé à tout dt). L'énergie ainsi écrêtée est négligeable (capacité ~0).
                // répartition entre groupes comme dans la fermeture de la projection (C_g·dT_g/dp) : sans couplage, c'est le gaz qui se
                // détend / se comprime, pas le liquide qui l'entoure ; groupes couplés : au prorata des capacités (température commune)
                let mut tgs = [0.0f64; super::phases::MAX_PHASES];
                let mut gam = [0.0f64; super::phases::MAX_PHASES];
                let mut ks = [0.0f64; super::phases::MAX_PHASES];
                for g in 0..ng {
                    tgs[g] = this.tg[g][c];
                }
                let chi = this.thermal_coupling(c, dt);
                this.cell_closure_g(c, this.p[c], &tgs[..ng], chi, &mut gam[..ng], &mut ks[..ng]);
                let ksum: f64 = (0..ng).map(|g| ks[g].max(0.0)).sum();
                let asum: f64 = (0..ng).map(|g| this.group_alpha(g, c)).sum::<f64>().max(1e-300);
                // (place que les corps balaient, da : à la pression moyenne du pas, ½ (p avant + p après la projection). La projection
                // l'anticipe — p^{n+1} est la pression une fois le corps passé — et le travail au seul p^{n+1} (Euler implicite)
                // chauffait trop le gaz qu'un piston comprime à grands pas. Le reste, le fluide redistribué entre les mailles, garde
                // p^{n+1}, comme sans corps)
                let de_tot = match p_before {
                    Some(pb) if da != 0.0 && raw != 0.0 => {
                        let db = da * d / raw;
                        -dt * pc * (d - db) - dt * 0.5 * (pb[c].max(0.0) + pc) * db
                    }
                    _ => -dt * pc * d,
                };
                // part due au changement de phase du pas (−p·ΔV_pc) : revient au groupe du liquide qui a changé d'état, partagée comme
                // la chaleur latente (liquide C_l, autres χ·C_g, voir `transfer`) — répartie par compressibilité, le p·ΔV d'une vapeur
                // qui se condense chauffait l'air voisin (air d'une cellule air + eau porté à 5000 K, huile à 2000 K sur l'eau chaude).
                // Bornée au signe et à l'amplitude de −p∇·u dt (la projection ne réalise pas forcément tout ΔV_pc).
                let mut de_pc = [0.0f64; super::phases::MAX_PHASES];
                let mut pc_sum = 0.0;
                for g in 0..ng.min(this.pc_dvol.len()) {
                    de_pc[g] = -pc * this.pc_dvol[g][c];
                    pc_sum += de_pc[g];
                }
                let scale = if pc_sum != 0.0 && pc_sum * de_tot > 0.0 { (de_tot / pc_sum).min(1.0) } else { 0.0 };
                let de_rest = de_tot - scale * pc_sum;
                let mut de_g = [0.0f64; super::phases::MAX_PHASES];
                for g in 0..ng {
                    if this.group_mass(g, c) > 0.0 {
                        de_g[g] = de_rest * if ksum > 0.0 { ks[g].max(0.0) / ksum } else { this.group_alpha(g, c) / asum };
                    }
                }
                if scale > 0.0 {
                    for gs in 0..ng {
                        if de_pc[gs] == 0.0 {
                            continue;
                        }
                        let q = scale * de_pc[gs];
                        let mut caps = [0.0f64; super::phases::MAX_PHASES];
                        for g in 0..ng {
                            if this.group_mass(g, c) > 0.0 && (g == gs || !this.latent_excluded(g, c)) {
                                caps[g] = this.group_cap_at(g, c, tgs[g].max(1.0)) * if g == gs { 1.0 } else { chi };
                            }
                        }
                        let ctot: f64 = caps[..ng].iter().sum();
                        for g in 0..ng {
                            if ctot > 0.0 {
                                de_g[g] += q * caps[g] / ctot;
                            } else if g == gs {
                                de_g[g] += q;
                            }
                        }
                    }
                }
                for g in 0..ng {
                    egn[g] = this.eg[g][c];
                }
                // (énergie appliquée, comparée au travail exact — sans les bornes — là où une borne a agi)
                let mut applied = 0.0;
                let mut clipped = (dt * raw).abs() > 0.5;
                let mut cap_cell = 0.0;
                for g in 0..ng {
                    if this.group_mass(g, c) <= 0.0 {
                        continue;
                    }
                    let t = tgs[g].max(1.0);
                    let cap = this.group_cap_at(g, c, t);
                    cap_cell += cap;
                    let de_min = (-0.5 * cap * t).max(cap * (T_PW_MIN - t)).min(0.0);
                    let de = de_g[g].clamp(de_min, cap * t);
                    clipped |= de != de_g[g];
                    applied += de;
                    egn[g] += de;
                }
                if clipped {
                    let exact = match p_before {
                        Some(pb) if da != 0.0 && raw != 0.0 => -dt * pc * (raw - da) - dt * 0.5 * (pb[c].max(0.0) + pc) * da,
                        _ => -dt * pc * raw,
                    };
                    n_clip += 1;
                    e_clip += applied - exact;
                    if cap_cell >= cap_trace {
                        n_real += 1;
                    }
                }
                let e: f64 = egn[..ng].iter().fold(0.0, |a, &b| a + b);
                let (ec, tc) = this.sync_finish(c, &mut egn, &mut tgn, e);
                // SAFETY : la cellule c n'est écrite que par sa ligne
                unsafe {
                    *ep.at(c) = ec;
                    *tp.at(c) = tc;
                    for g in 0..ng {
                        *egp[g].at(c) = egn[g];
                        *tgp[g].at(c) = tgn[g];
                    }
                }
            }
            // SAFETY : la case j n'est écrite que par sa ligne
            unsafe {
                *rp.at(j) = (n_clip, e_clip, n_real);
            }
        });
        for (n_clip, e_clip, n_real) in rows {
            self.diag.pw_clipped += n_clip;
            self.diag.pw_clip_energy += e_clip * dx2;
            self.diag.pw_unresolved += n_real;
        }
    }

    /// Capacité calorifique (J/(m³ K)) sous laquelle une maille est « presque vide » pour le travail de pression : 1e-3 de celle de
    /// l'ambiant à 1 atm et à la température ambiante (air : 0.9 J/(m³ K), un gaz raréfié à 100 Pa). Ses écrêtages restent permis
    /// avec la borne acoustique (traces, cavités), ceux des autres mailles refont le pas.
    pub(crate) fn trace_capacity(&self) -> f64 {
        let ph = &self.reg.phases[self.ambient_phase.min(self.reg.phases.len() - 1)];
        1e-3 * ph.rho(101325.0, self.t_ambient) * ph.c_e()
    }

    /// Cavités sans liquide volatil : une cellule dont la pression est bloquée au plancher alors que son contenu n'occupe plus tout
    /// son volume (liquide non volatil arraché — huile, ou cellule vidée par un écoulement violent) est complétée par du gaz ambiant
    /// à cette pression (≈ 10 Pa : ~1e-4 kg/m³, dégazage). Sans cela la cellule reste « vide » : α normalisé la fait voir pleine de
    /// liquide à l'advection, l'erreur de volume s'accumule et finit en coup de bélier. Les liquides à changement de phase sont traités
    /// par la cavité de vapeur (DVCM, voir `phase_change_step`).
    pub(crate) fn fill_cavities(&mut self) {
        let n = self.nx * self.ny;
        let amb = self.ambient_alpha();
        for c in 0..n {
            if self.is_solid(c) || self.pinned(c) || !self.pressure_clamped[c] {
                continue;
            }
            if self.phase_change && self.reg.changes.iter().any(|pc| self.alpha[pc.liquid][c] > 1e-3) {
                continue;
            }
            let p = self.p[c];
            let t = self.temp[c];
            let t = if t.is_finite() { t.clamp(150.0, 5000.0) } else { self.t_ambient };
            let deficit = 1.0 - self.cell_volume(c, p);
            if deficit <= 1e-6 {
                continue;
            }
            for k in 0..self.reg.phases.len() {
                if amb[k] > 0.0 {
                    let m = deficit * amb[k] * self.reg.phases[k].rho(p, t);
                    self.add_mass_at(k, c, m, t);
                }
            }
            self.cell_sync(c);
        }
    }
}
