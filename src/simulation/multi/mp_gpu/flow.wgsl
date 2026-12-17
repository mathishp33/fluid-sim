// ===== Écoulement : propriétés, pas de temps, forces, advection PLIC (groupes miscibles, MUSCL), QDM, pression =====

// pas de temps des noyaux : dt × fraction (sous-pas du bloc thermique ; fraction nulle = D pas encore initialisé → 1)
fn dtv() -> f32 { let fr = D[D_DTF]; return D[D_DT] * select(1.0, fr, fr > 0.0); }

// ---------------------------------------------------------------- refresh : T, α, ρ_mix, μ, k depuis (m, ε, p)
@compute @workgroup_size(64)
fn k_refresh(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    let n = ncell();
    if (c >= n) { return; }
    let s = solid_id(c);
    if (s >= 0) {
        S[O_temp + c] = P.t0 + S[O_eps + c] / solid_rhocp(u32(s));
        S[O_rho_mix + c] = solid_rho(u32(s));
        S[O_k_cell + c] = solid_k(u32(s));
        S[O_mu_cell + c] = 0.0;
        return;
    }
    // énergies / températures des groupes (traces alignées), ε = Σ ε_g, T de mélange
    cell_sync(c);
    let pr = S[O_prel + c];
    var vol = 0.0;
    var vk: array<f32, NPMAX>;
    var mt = 0.0;
    for (var k = 0u; k < P.np; k++) {
        let m = mass(k, c);
        if (m > 0.0) { vk[k] = m / rho_k(k, pr, ptemp(k, c)); } else { vk[k] = 0.0; }
        vol += vk[k];
        mt += m;
    }
    let inv = 1.0 / max(vol, 1e-30);
    var kc = 0.0;
    for (var k = 0u; k < P.np; k++) {
        let a = vk[k] * inv;
        S[O_alpha + k * n + c] = a;
        if (a > 0.0) { let tk = ptemp(k, c); kc += a * cond_k(k, tk); }
    }
    // (loi de mélange : `visc_w`, miroir de mix_viscosity)
    var mu = 0.0;
    for (var k = 0u; k < P.np; k++) { mu += visc_w(k, c); }
    // Σ m rapportée à la place du fluide : la masse que transporte la quantité de mouvement (miroir de refresh_props, S1)
    S[O_rho_mix + c] = mt / fluid_room(c);
    S[O_mu_cell + c] = mu;
    S[O_k_cell + c] = kc;
}

// vitesses du début de pas (second membre de la pression)
@compute @workgroup_size(64)
fn k_copy_un(@builtin(global_invocation_id) g: vec3<u32>) {
    let f = g.x;
    if (f < nfu()) { S[O_Un + f] = S[O_U + f]; }
    if (f < nfv()) { S[O_Vn + f] = S[O_V + f]; }
}

// Corps : glissement que garde le fluide des faces intérieures au moins à moitié ouvertes (½ ≤ A < 1) au bord d'un corps,
// (1 − A)(u/A − V) avec u le débit du début du pas et V la vitesse du corps (0 s'il est fixe), ajouté au débit prédit après le
// transport (miroir de cut_face_slip). La projection donne à ces faces A (u* − dt ∇p/ρ) (+ A (1 − A) V) : sans cet ajout, leur
// fluide perdait à chaque pas la part 1 − A de son glissement.
@compute @workgroup_size(64)
fn k_cut_slip(@builtin(global_invocation_id) g: vec3<u32>) {
    let f = g.x;
    if (f < nfu()) {
        let i = f % (P.nx + 1u); let j = f / (P.nx + 1u);
        if (i >= 1u && i < P.nx) {
            let a = open_u(i, j);
            if (a >= 0.5 && a < 1.0 && !is_solid(cidx(i - 1u, j)) && !is_solid(cidx(i, j))) {
                S[O_Us + f] += (1.0 - a) * (S[O_Un + f] / a - body_vu(f));
            }
        }
    }
    if (f < nfv()) {
        let i = f % P.nx; let j = f / P.nx;
        if (j >= 1u && j < P.ny) {
            let a = open_v(i, j);
            if (a >= 0.5 && a < 1.0 && !is_solid(cidx(i, j - 1u)) && !is_solid(cidx(i, j))) {
                S[O_Vs + f] += (1.0 - a) * (S[O_Vn + f] / a - body_vv(f));
            }
        }
    }
}

// Corps en mouvement, début du pas (miroir de mixture_velocity et de body_attached_flux) : U devient la vitesse du MÉLANGE fluide +
// corps, w = u + (1 − A) V, celle que voient la viscosité et le transport de la quantité de mouvement ; Un garde le débit u du début
// du pas. O_atu / O_atv : débit collé aux corps, A V aux faces intérieures entre deux mailles non solides (0 ailleurs), que le
// transport des masses retire du débit (`adv_u`, `adv_v`)
@compute @workgroup_size(64)
fn k_body_mix(@builtin(global_invocation_id) g: vec3<u32>) {
    let f = g.x;
    if (f < nfu()) {
        let i = f % (P.nx + 1u); let j = f / (P.nx + 1u);
        let vb = S[O_bvu + f];
        var at = 0.0;
        if (vb != 0.0) {
            let a = open_u(i, j);
            S[O_U + f] += (1.0 - a) * vb;
            if (i >= 1u && i < P.nx && !is_solid(cidx(i - 1u, j)) && !is_solid(cidx(i, j))) { at = a * vb; }
        }
        S[O_atu + f] = at;
    }
    if (f < nfv()) {
        let i = f % P.nx; let j = f / P.nx;
        let vb = S[O_bvv + f];
        var at = 0.0;
        if (vb != 0.0) {
            let a = open_v(i, j);
            S[O_V + f] += (1.0 - a) * vb;
            if (j >= 1u && j < P.ny && !is_solid(cidx(i, j - 1u)) && !is_solid(cidx(i, j))) { at = a * vb; }
        }
        S[O_atv + f] = at;
    }
}
// Corps en mouvement, après leur pas (le CPU a renvoyé leur place O_room et leur vitesse O_bvu / O_bvv ; miroir de
// mixture_to_flux) : débits déduits des vitesses du mélange avec la nouvelle position des corps, prédits (Us) et courants (U)
@compute @workgroup_size(64)
fn k_body_unmix(@builtin(global_invocation_id) g: vec3<u32>) {
    let f = g.x;
    if (f < nfu()) {
        let vb = S[O_bvu + f];
        if (vb != 0.0) {
            let d = (1.0 - open_u(f % (P.nx + 1u), f / (P.nx + 1u))) * vb;
            S[O_Us + f] -= d;
            S[O_U + f] -= d;
        }
    }
    if (f < nfv()) {
        let vb = S[O_bvv + f];
        if (vb != 0.0) {
            let d = (1.0 - open_v(f % P.nx, f / P.nx)) * vb;
            S[O_Vs + f] -= d;
            S[O_V + f] -= d;
        }
    }
}
// Corps en mouvement : bande de mailles autour d'eux, relue et réécrite par le CPU au milieu du pas (`move_bodies_mid_step`).
// O_band_idx : ses mailles (indices en f32, exacts jusqu'à 2^24) ; O_band_n : leur nombre nb ; O_band_pack : les champs que le CPU
// y lit et réécrit, champ par champ (nb valeurs chacun) : masses et fractions de chaque phase, ε, énergies et températures des
// groupes, pression relative, température, masse volumique. Le même ordre que `band_field` dans gpu_multiphase.rs.
fn band_nf() -> u32 { return 2u * P.np + 2u * P.ng + 4u; }
fn band_field(f: u32) -> u32 {
    let n = ncell();
    if (f < P.np) { return O_mass + f * n; }
    if (f < 2u * P.np) { return O_alpha + (f - P.np) * n; }
    if (f == 2u * P.np) { return O_eps; }
    let g = f - 2u * P.np - 1u;
    if (g < P.ng) { return O_epsg + g * n; }
    if (g < 2u * P.ng) { return O_tg + (g - P.ng) * n; }
    let r = g - 2u * P.ng;
    if (r == 0u) { return O_prel; }
    if (r == 1u) { return O_temp; }
    return O_rho_mix;
}
// rangement de la bande, avant la relecture du milieu du pas
@compute @workgroup_size(64)
fn k_band_gather(@builtin(global_invocation_id) g: vec3<u32>) {
    let nb = u32(S[O_band_n]);
    let q = g.x;
    if (q >= nb * band_nf()) { return; }
    S[O_band_pack + q] = S[band_field(q / nb) + u32(S[O_band_idx + q % nb])];
}
// remise en place de la bande renvoyée par le CPU (les mailles qu'il n'a pas changées reviennent au bit près)
@compute @workgroup_size(64)
fn k_band_scatter(@builtin(global_invocation_id) g: vec3<u32>) {
    let nb = u32(S[O_band_n]);
    let q = g.x;
    if (q >= nb * band_nf()) { return; }
    S[band_field(q / nb) + u32(S[O_band_idx + q % nb])] = S[O_band_pack + q];
}
// Corps en mouvement, viscosité implicite (miroir de choose_dt) : elle ne voit pas leur vitesse ; dans une maille fluide qu'un corps
// touche, ou dont une voisine est touchée, le pas reste sous la borne explicite 0.99 VISC_EXPLICIT ρ_min dx²/μ, ρ_min la plus petite
// masse volumique de la maille et de ses voisines fluides. Une maille entièrement couverte n'y entre pas (ses faces sont fermées).
// Opposé de la borne (réduction par max), −3e38 sans borne.
fn moving_visc_bound(c: u32, i: u32, j: u32, r: f32, mu: f32) -> f32 {
    if (body_trace(c)) { return -3.0e38; }
    var near = body_in(c);
    var rn = r;
    if (i > 0u) { let q = c - 1u; near = near || body_in(q); if (!is_solid(q) && !body_trace(q)) { rn = min(rn, S[O_rho_mix + q]); } }
    if (i + 1u < P.nx) { let q = c + 1u; near = near || body_in(q); if (!is_solid(q) && !body_trace(q)) { rn = min(rn, S[O_rho_mix + q]); } }
    if (j > 0u) { let q = c - P.nx; near = near || body_in(q); if (!is_solid(q) && !body_trace(q)) { rn = min(rn, S[O_rho_mix + q]); } }
    if (j + 1u < P.ny) { let q = c + P.nx; near = near || body_in(q); if (!is_solid(q) && !body_trace(q)) { rn = min(rn, S[O_rho_mix + q]); } }
    if (!near) { return -3.0e38; }
    return -(0.99 * VISC_EXPLICIT * rn * P.dx * P.dx / mu);
}

// ---------------------------------------------------------------- pas de temps (miroir de choose_dt)
@compute @workgroup_size(64)
fn k_red_dt(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) w: vec3<u32>) {
    var v: array<f32, 8>;
    for (var q = 0u; q < 8u; q++) { v[q] = -3.0e38; }
    let i = g.x;
    if (i < nfu()) { v[0] = abs(S[O_U + i]); }
    if (i < nfv()) { v[0] = max(v[0], abs(S[O_V + i])); }
    if (i < ncell() && !is_solid(i)) {
        let r = S[O_rho_mix + i];
        v[1] = -r; v[2] = r;
        // viscosité entièrement explicite : plafonds de la maille et du nœud de son coin haut-droit (miroir de explicit_viscous_dt)
        let mu = S[O_mu_cell + i];
        let ix = i % P.nx; let jy = i / P.nx;
        if (has(F_IMPVISC) && has(F_MOVING)) {
            // (viscosité implicite et corps en mouvement : seule borne de viscosité du pas, autour des corps)
            if (mu > 0.0) { v[3] = moving_visc_bound(i, ix, jy, r, mu); }
        } else {
            if (mu > 0.0) { v[3] = -(VISC_EXPLICIT * mu_face_rho(i) * P.dx * P.dx / mu); }
            if (ix + 1u < P.nx && jy + 1u < P.ny) {
                let c1 = i + 1u; let c2 = i + P.nx; let c3 = i + P.nx + 1u;
                if (!is_solid(c1) && !is_solid(c2) && !is_solid(c3)) {
                    let mn = harm4(mu, S[O_mu_cell + c1], S[O_mu_cell + c2], S[O_mu_cell + c3]);
                    let rn = min(min(r, S[O_rho_mix + c1]), min(S[O_rho_mix + c2], S[O_rho_mix + c3]));
                    if (mn > 0.0) { v[3] = max(v[3], -(VISC_EXPLICIT * rn * P.dx * P.dx / mn)); }
                }
            }
        }
        var sg = 0.0;
        for (var k = 0u; k < P.np; k++) { if (sigma_k(k) > sg && mass(k, i) > 1e-9) { sg = sigma_k(k); } }
        v[4] = sg;
        if (has(F_HEAT)) {
            let tt = S[O_heat_t + i];
            if (tt > 0.0) {
                let cap = max(heat_cap(i), 1e-30);
                v[5] = min(abs(tt - S[O_temp + i]), P.heat_pmax * P.heat_tau / cap);
            }
        }
        if (S[O_flame + i] > 1.0) { v[6] = 1.0; }
        if (has(F_GRAN)) { v[7] = max_settling_at(i); }
        // percolation : |q| dt ≤ 0.4 du fluide (du gaz, à travers une membrane) de la cellule amont (faces droite et haut de la cellule ;
        // miroir de max_darcy_speed)
        if (perc_on()) {
            let ci = i % P.nx; let cj = i / P.nx;
            if (ci + 1u < P.nx) {
                let q = S[O_qu + uidx(ci + 1u, cj)];
                if (q != 0.0) {
                    let dn = select(i + 1u, i, q > 0.0);
                    v[7] = max(v[7], 1.25 * abs(q) / max(perc_pool(dn, select(i, i + 1u, q > 0.0)), 0.05));
                }
            }
            if (cj + 1u < P.ny) {
                let q = S[O_qv + vidx(ci, cj + 1u)];
                if (q != 0.0) {
                    let dn = select(i + P.nx, i, q > 0.0);
                    v[7] = max(v[7], 1.25 * abs(q) / max(perc_pool(dn, select(i, i + P.nx, q > 0.0)), 0.05));
                }
            }
        }
    }
    wg_reduce(v, 8u, 1u, l.x, w.x, 0u);
    // borne acoustique en option (miroir de max_sound_speed) : c² = place / (ρ κ_eff), κ_eff de la dernière projection (0 avant la
    // première : maille sautée) ; neuvième grandeur, rangée après les huit premières
    if (P.cfl_ac > 0.0) {
        var a: array<f32, 8>;
        a[0] = -3.0e38;
        if (i < ncell() && !is_solid(i) && !pinned(i) && !body_trace(i)) {
            let k = S[O_kappa + i];
            let r = S[O_rho_mix + i];
            if (k > 1e-29 && r > 0.0) { a[0] = fluid_room(i) / (r * k); }
        }
        wg_reduce(a, 1u, 1u, l.x, w.x, 8u);
    }
}
@compute @workgroup_size(256)
fn k_dt_final(@builtin(local_invocation_id) l: vec3<u32>) {
    let nw = (max(max(nfu(), nfv()), ncell()) + 63u) / 64u;
    let umax = final_reduce(0u, nw, 1u, l.x);
    let rmin = -final_reduce(1u, nw, 1u, l.x);
    let rmax = final_reduce(2u, nw, 1u, l.x);
    let dtvis = -final_reduce(3u, nw, 1u, l.x);
    let sig = final_reduce(4u, nw, 1u, l.x);
    let gap = final_reduce(5u, nw, 1u, l.x);
    let flame = final_reduce(6u, nw, 1u, l.x);
    let wset = final_reduce(7u, nw, 1u, l.x);
    var c2 = 0.0;
    if (P.cfl_ac > 0.0) { c2 = final_reduce(8u, nw, 1u, l.x); }
    if (l.x == 0u) {
        var dt = min(min(P.dt_max, D[D_DTCHEM]), min(D[D_DTPHASE], P.dt_cap));
        // borne des poudres (k_burn_dt, recalculée à chaque pas quand une poudre peut brûler ; 0 = aucune : une série de pas remet à
        // zéro les emplacements D_B_TSUM et suivants)
        if (D[D_DTBURN] > 0.0) { dt = min(dt, D[D_DTBURN]); }
        if (gap > 0.0) { dt = min(dt, max(P.heat_tau * 20.0 / gap, 1e-6)); }
        // (corps en mouvement : la vitesse de leur surface entre dans le CFL, miroir de choose_dt ; 0 sans corps qui bouge)
        dt = min(dt, P.cfl * P.dx / max(max(umax, P.body_speed), 1e-9));
        // borne acoustique en option (miroir de choose_dt)
        if (P.cfl_ac > 0.0 && c2 > 0.0) { dt = min(dt, P.cfl_ac * P.dx / (max(umax, P.body_speed) + sqrt(c2))); }
        // grains : la dérive explicite ne traverse pas plus de cfl_grains maille par pas (0.5) ; percolation : |q| dt ≤ 0.4 du fluide amont
        if ((has(F_GRAN) || has(F_PERC)) && wset > 0.0) { dt = min(dt, P.cfl_grains * P.dx / wset); }
        // flamme présente (miroir de choose_dt)
        if (has(F_FLAME) && flame > 0.5) { dt = min(dt, P.cfl_flame * P.dx / P.flame_u_floor); }
        let gg = sqrt(P.gx * P.gx + P.gy * P.gy);
        if (gg > 0.0) { dt = min(dt, 0.5 * sqrt(P.dx / gg)); }
        // (viscosité active et entièrement explicite, comme `if self.viscous && !self.implicit_viscosity` de choose_dt ; viscosité
        // implicite : borne autour des corps en mouvement seulement, `moving_visc_bound`)
        if (has(F_VISC) && (!has(F_IMPVISC) || has(F_MOVING)) && dtvis > 0.0 && dtvis < 1e37) { dt = min(dt, dtvis); }
        if (has(F_ST) && sig > 0.0 && rmax > 0.0) {
            dt = min(dt, P.cap_safety * sqrt((rmin + rmax) * P.dx * P.dx * P.dx / (4.0 * PI * sig)));
        }
        // croissance du pas bornée à ×2 (miroir de choose_dt, DT_GROWTH) : D[D_DT] est encore le pas précédent
        let prev = D[D_DT];
        if (prev > 0.0) { dt = min(dt, 2.0 * prev); }
        D[D_DT] = dt;
        D[D_DTF] = 1.0;
        D[D_SUB_C] = 0.0; D[D_SUB_S] = 0.0;
        D[D_NEWTON_DONE] = 0.0; D[D_NEWTON_IT] = 0.0; D[D_NEWTON_MAX] = 0.0; D[D_NEWTON_DP] = 0.0; D[D_SK_MOVED] = 0.0;
        D[D_PCG_DONE] = 0.0; D[D_PCG_IT] = 0.0; D[D_PCG_ITN] = 0.0; D[D_MAXPCG_N] = 0.0;
        D[D_DTCHEM_NEW] = 3.0e38; D[D_DTPHASE_NEW] = 3.0e38;
        D[D_REDO] = 0.0; D[D_NSUB_S_MAX] = 0.0; D[D_PCG_UNCONV] = 0.0; D[D_NSUB_C] = 0.0; D[D_NSUB_S] = 0.0;
        D[D_FR_UNCONV] = 0.0; D[D_FR_IT] = 0.0; D[D_PW_BAD] = 0.0;
    }
}

// ---------------------------------------------------------------- sous-pas du bloc thermique des flammes (miroir de step_raw)
@compute @workgroup_size(64)
fn k_dtf_sub(@builtin(global_invocation_id) g: vec3<u32>) { if (g.x == 0u) { D[D_DTF] = 1.0 / f32(max(P.thermo_k, 1u)); } }
@compute @workgroup_size(64)
fn k_dtf_one(@builtin(global_invocation_id) g: vec3<u32>) { if (g.x == 0u) { D[D_DTF] = 1.0; } }

// ---------------------------------------------------------------- prédicteur-correcteur (miroir de step_pc)
// instantané de l'état persistant (S) et des scalaires (D) au début du pas ; boucle à pas fixe (dispatch de PC_GROUPS groupes, pas SNAP_STRIDE)
const SNAP_STRIDE: u32 = 65536u;   // = 1024 groupes × 64 fils
@compute @workgroup_size(64)
fn k_pc_save(@builtin(global_invocation_id) g: vec3<u32>) {
    for (var i = g.x; i < PERS_LEN; i += SNAP_STRIDE) { S[O_pcs + i] = S[PERS_START + i]; }
    if (g.x < D_LEN) { S[O_pcd + g.x] = D[g.x]; }
}
@compute @workgroup_size(64)
fn k_pc_restore(@builtin(global_invocation_id) g: vec3<u32>) {
    for (var i = g.x; i < PERS_LEN; i += SNAP_STRIDE) { S[PERS_START + i] = S[O_pcs + i]; }
    if (g.x < D_LEN) { D[g.x] = S[O_pcd + g.x]; }
}
// fin de la prédiction : u^{n+1} prédit ; budgets / refus de la prédiction gardés (la restauration de D et k_dt_final du correcteur
// les effaceraient : une prédiction qui dépasse un budget de sous-pas sautait sa diffusion sans que le budget ne grandisse)
@compute @workgroup_size(64)
fn k_pc_keep(@builtin(global_invocation_id) g: vec3<u32>) {
    let f = g.x;
    if (f < nfu()) { S[O_Up + f] = S[O_U + f]; }
    if (f < nfv()) { S[O_Vp + f] = S[O_V + f]; }
    if (f == 0u) {
        S[O_pcf + 0u] = D[D_SUB_C]; S[O_pcf + 1u] = D[D_NSUB_S_MAX]; S[O_pcf + 2u] = D[D_REDO];
        S[O_pcf + 3u] = D[D_MAXPCG_N]; S[O_pcf + 4u] = D[D_PCG_UNCONV]; S[O_pcf + 5u] = D[D_BAD];
    }
}
// fin du correcteur : maxima des deux passes
@compute @workgroup_size(64)
fn k_pc_merge(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x == 0u) {
        D[D_SUB_C] = max(D[D_SUB_C], S[O_pcf + 0u]); D[D_NSUB_S_MAX] = max(D[D_NSUB_S_MAX], S[O_pcf + 1u]);
        D[D_REDO] = max(D[D_REDO], S[O_pcf + 2u]); D[D_MAXPCG_N] = max(D[D_MAXPCG_N], S[O_pcf + 3u]);
        D[D_PCG_UNCONV] = max(D[D_PCG_UNCONV], S[O_pcf + 4u]);
    }
}
// correcteur, avant l'advection masse / énergie : U ← (u^n + u^{n+1})/2 (et Un, second membre de la pression), u^n gardé dans Up
@compute @workgroup_size(64)
fn k_pc_adv(@builtin(global_invocation_id) g: vec3<u32>) {
    let f = g.x;
    if (f < nfu()) { let un = S[O_U + f]; let ua = 0.5 * (un + S[O_Up + f]); S[O_Up + f] = un; S[O_U + f] = ua; S[O_Un + f] = ua; }
    if (f < nfv()) { let vn = S[O_V + f]; let va = 0.5 * (vn + S[O_Vp + f]); S[O_Vp + f] = vn; S[O_V + f] = va; S[O_Vn + f] = va; }
}
// après l'advection masse / énergie : U ← u^n (quantité de mouvement transportée, flux de masse de l'advection)
@compute @workgroup_size(64)
fn k_pc_back(@builtin(global_invocation_id) g: vec3<u32>) {
    let f = g.x;
    if (f < nfu()) { S[O_U + f] = S[O_Up + f]; }
    if (f < nfv()) { S[O_V + f] = S[O_Vp + f]; }
}

// ---------------------------------------------------------------- forces
@compute @workgroup_size(64)
fn k_force_init(@builtin(global_invocation_id) g: vec3<u32>) {
    let f = g.x;
    if (f < nfu()) { S[O_Fx + f] = dtv() * P.gx; }
    if (f < nfv()) { S[O_Fy + f] = dtv() * P.gy; }
}
// accélérateurs : moyenne des cellules accélératrices adjacentes à la face ; couches éponges : −σ (u − u_cible), implicite, σ moyenne
// des deux mailles (0 hors de l'éponge), u la vitesse du début du pas ; ventilateurs (taux compté négatif) : la même force, explicite
// (miroir de add_sponges)
@compute @workgroup_size(64)
fn k_accel(@builtin(global_invocation_id) g: vec3<u32>) {
    let f = g.x;
    if (f < nfu()) {
        let i = f % (P.nx + 1u); let j = f / (P.nx + 1u);
        if (i >= 1u && i < P.nx) {
            let a = cidx(i - 1u, j); let b = cidx(i, j);
            if (!is_solid(a) && !is_solid(b)) {
                var s = 0.0; var cnt = 0.0;
                if (S[O_acc_on + a] > 0.5) { s += S[O_acc_x + a]; cnt += 1.0; }
                if (S[O_acc_on + b] > 0.5) { s += S[O_acc_x + b]; cnt += 1.0; }
                if (cnt > 0.0) { S[O_Fx + f] += dtv() * s / cnt; }
                let sg = 0.5 * (S[O_sp_r + a] + S[O_sp_r + b]);
                if (sg > 0.0) { S[O_Fx + f] -= dtv() * (sg * S[O_U + f] - 0.5 * (S[O_sp_x + a] + S[O_sp_x + b])) / (1.0 + sg * dtv()); }
                if (sg < 0.0) { S[O_Fx + f] += dtv() * (sg * S[O_U + f] - 0.5 * (S[O_sp_x + a] + S[O_sp_x + b])); }
            }
        }
    }
    if (f < nfv()) {
        let i = f % P.nx; let j = f / P.nx;
        if (j >= 1u && j < P.ny) {
            let a = cidx(i, j - 1u); let b = cidx(i, j);
            if (!is_solid(a) && !is_solid(b)) {
                var s = 0.0; var cnt = 0.0;
                if (S[O_acc_on + a] > 0.5) { s += S[O_acc_y + a]; cnt += 1.0; }
                if (S[O_acc_on + b] > 0.5) { s += S[O_acc_y + b]; cnt += 1.0; }
                if (cnt > 0.0) { S[O_Fy + f] += dtv() * s / cnt; }
                let sg = 0.5 * (S[O_sp_r + a] + S[O_sp_r + b]);
                if (sg > 0.0) { S[O_Fy + f] -= dtv() * (sg * S[O_V + f] - 0.5 * (S[O_sp_y + a] + S[O_sp_y + b])) / (1.0 + sg * dtv()); }
                if (sg < 0.0) { S[O_Fy + f] += dtv() * (sg * S[O_V + f] - 0.5 * (S[O_sp_y + a] + S[O_sp_y + b])); }
            }
        }
    }
}

// tension de surface : w1 = marqueur liquide ℓ, w3 = courbure de la 1re passe en 1/maille (1e30 : pas d'interface ; 2e30 : à
// compléter), w2 = courbure finale en 1/m (1e30 = pas d'interface), w4 = σ(cellule). Courbure par fonctions de hauteur, miroir de
// mp_curvature.rs (k_curv : hauteurs puis ajustement sur les hauteurs mixtes ; k_curv_avg : moyenne des voisines, sinon ajustement
// sur les centres des segments PLIC, sinon 0)
fn mk(i: i32, j: i32, ci_: u32, cj_: u32) -> f32 {
    let ii = u32(clamp(i, 0, i32(P.nx) - 1)); let jj = u32(clamp(j, 0, i32(P.ny) - 1));
    let c = cidx(ii, jj);
    if (is_solid(c)) { return S[O_w1 + cidx(ci_, cj_)]; }
    return S[O_w1 + c];
}
@compute @workgroup_size(64)
fn k_marker(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x; let n = ncell();
    if (c >= n) { return; }
    var l = 0.0; var sg = 0.0;
    if (!is_solid(c)) {
        // liquides seuls, comme liquid_marker (les grains ne font pas partie du liquide)
        for (var k = 0u; k < P.np; k++) { if (!is_gas(k) && !gran_k(k)) { l += alpha(k, c); sg += alpha(k, c) * sigma_k(k); } }
    }
    S[O_w1 + c] = clamp(l, 0.0, 1.0);
    if (l < 1e-12) { S[O_w4 + c] = 0.0; } else { S[O_w4 + c] = sg / l; }
}
// maille fluide (i, j) du domaine : son indice, sinon -1
fn cv_fluid(i: i32, j: i32) -> i32 {
    if (i < 0 || j < 0 || i >= i32(P.nx) || j >= i32(P.ny)) { return -1; }
    let c = cidx(u32(i), u32(j));
    if (is_solid(c)) { return -1; }
    return i32(c);
}
fn cv_iface(c: u32) -> bool {
    let a = S[O_w1 + c];
    return !is_solid(c) && a > 1e-6 && a < 1.0 - 1e-6;
}
// gradient de Youngs de ℓ (voisines solides à la valeur de la maille, hors du domaine à l'indice ramené)
fn cv_youngs(iu: u32, ju: u32) -> vec2<f32> {
    let i = i32(iu); let j = i32(ju);
    let gx = ((mk(i + 1, j + 1, iu, ju) + 2.0 * mk(i + 1, j, iu, ju) + mk(i + 1, j - 1, iu, ju)) - (mk(i - 1, j + 1, iu, ju) + 2.0 * mk(i - 1, j, iu, ju) + mk(i - 1, j - 1, iu, ju))) / 8.0;
    let gy = ((mk(i + 1, j + 1, iu, ju) + 2.0 * mk(i, j + 1, iu, ju) + mk(i - 1, j + 1, iu, ju)) - (mk(i + 1, j - 1, iu, ju) + 2.0 * mk(i, j - 1, iu, ju) + mk(i - 1, j - 1, iu, ju))) / 8.0;
    return vec2<f32>(gx, gy);
}
// colonne de 7 mailles le long de y (vert) ou de x, décalée de off, centrée sur la ligne de (i, j) ; mailles hors du domaine ou
// solides : fraction de la maille fluide la plus proche de la colonne (à distance égale, du côté du centre). false si toute la
// colonne est dans la paroi
fn cv_column(i: i32, j: i32, vert: bool, off: i32, col: ptr<function, array<f32, 7>>) -> bool {
    var raw: array<f32, 7>;
    var ok: array<bool, 7>;
    var any = false;
    for (var k = 0; k < 7; k++) {
        var ii = i + off; var jj = j + k - 3;
        if (!vert) { ii = i + k - 3; jj = j + off; }
        let c = cv_fluid(ii, jj);
        ok[k] = c >= 0;
        raw[k] = 0.0;
        if (c >= 0) { raw[k] = S[O_w1 + u32(c)]; any = true; }
    }
    if (!any) { return false; }
    for (var k = 0; k < 7; k++) {
        if (ok[k]) { (*col)[k] = raw[k]; continue; }
        var found = 0.0;
        for (var d = 1; d < 7; d++) {
            var nr = k + d; var fr = k - d;
            if (k >= 3) { nr = k - d; fr = k + d; }
            if (nr >= 0 && nr < 7 && ok[nr]) { found = raw[nr]; break; }
            if (fr >= 0 && fr < 7 && ok[fr]) { found = raw[fr]; break; }
        }
        (*col)[k] = found;
    }
    return true;
}
// hauteur Σ ℓ d'une colonne qui contient toute l'interface (bout plein côté liquide, bout vide, monotone), sinon -1
fn cv_height(col: ptr<function, array<f32, 7>>, liq_low: bool) -> f32 {
    var w: array<f32, 7>;
    var s = 0.0;
    for (var k = 0; k < 7; k++) {
        if (liq_low) { w[k] = (*col)[k]; } else { w[k] = (*col)[6 - k]; }
        s += (*col)[k];
    }
    if (w[0] < 1.0 - 1e-2 || w[6] > 1e-2) { return -1.0; }
    for (var k = 0; k < 6; k++) { if (w[k + 1] > w[k] + 1e-2) { return -1.0; } }
    return s;
}
fn cv_col_height(i: i32, j: i32, vert: bool, off: i32, liq_low: bool) -> f32 {
    var col: array<f32, 7>;
    if (!cv_column(i, j, vert, off, &col)) { let ok0 = cv_column(i, j, vert, 0, &col); }
    return cv_height(&col, liq_low);
}
// milieu (xy) et longueur (z) du segment PLIC dans la maille unité ; z = 0 sans segment
fn cv_segment(pl: vec3<f32>) -> vec3<f32> {
    var q: array<vec2<f32>, 4>;
    var nq = 0;
    if (abs(pl.y) > 1e-6) {
        for (var s = 0; s < 2; s++) {
            let x = f32(s); let y = (pl.z - pl.x * x) / pl.y;
            if (y >= -1e-6 && y <= 1.0 + 1e-6) { q[nq] = vec2<f32>(x, clamp(y, 0.0, 1.0)); nq++; }
        }
    }
    if (abs(pl.x) > 1e-6) {
        for (var s = 0; s < 2; s++) {
            let y = f32(s); let x = (pl.z - pl.y * y) / pl.x;
            if (x >= -1e-6 && x <= 1.0 + 1e-6) { q[nq] = vec2<f32>(clamp(x, 0.0, 1.0), y); nq++; }
        }
    }
    var best = vec3<f32>(0.0);
    var bd = -1.0;
    for (var a = 0; a < nq; a++) {
        for (var b = a + 1; b < nq; b++) {
            let d = dot(q[a] - q[b], q[a] - q[b]);
            if (d > bd) { bd = d; best = vec3<f32>(0.5 * (q[a] + q[b]), sqrt(d)); }
        }
    }
    if (bd <= 1e-12) { return vec3<f32>(0.0); }
    return best;
}
// origine du repère d'ajustement : milieu du segment PLIC de la maille, relatif à son centre
fn cv_origin(a: f32, gr: vec2<f32>) -> vec2<f32> {
    let sg = cv_segment(plic_new(a, gr.x, gr.y));
    if (sg.z > 0.0) { return sg.xy - vec2<f32>(0.5); }
    return vec2<f32>(0.0);
}
// courbure (1/maille) de la parabole des moindres carrés pondérés par les points (x, y, poids), repère d'origine o et de normale
// sortante n : κ = −2a/(1 + b²)^{3/2}, bornée à ±2 ; 1e30 si les points ne la déterminent pas (miroir de parabola_kappa)
fn cv_parabola(p: ptr<function, array<vec3<f32>, 9>>, np: i32, o: vec2<f32>, n: vec2<f32>) -> f32 {
    let t = vec2<f32>(-n.y, n.x);
    var s0 = 0.0; var s1 = 0.0; var s2 = 0.0; var s3 = 0.0; var s4 = 0.0;
    var r0 = 0.0; var r1 = 0.0; var r2 = 0.0;
    for (var k = 0; k < np; k++) {
        let pk = (*p)[k];
        let d = pk.xy - o;
        let xp = dot(d, t); let zp = dot(d, n); let w = pk.z;
        let x2 = xp * xp;
        s0 += w; s1 += w * xp; s2 += w * x2; s3 += w * x2 * xp; s4 += w * x2 * x2;
        r0 += w * zp; r1 += w * zp * xp; r2 += w * zp * x2;
    }
    let c0 = vec3<f32>(s4, s3, s2); let c1 = vec3<f32>(s3, s2, s1); let c2 = vec3<f32>(s2, s1, s0);
    let rh = vec3<f32>(r2, r1, r0);
    let det = determinant(mat3x3<f32>(c0, c1, c2));
    if (!(abs(det) > 1e-5 * max(s4 * s2 * s0, 1e-30))) { return 1e30; }
    let a = determinant(mat3x3<f32>(rh, c1, c2)) / det;
    let b = determinant(mat3x3<f32>(c0, rh, c2)) / det;
    return clamp(-2.0 * a / pow(1.0 + b * b, 1.5), -2.0, 2.0);
}
@compute @workgroup_size(64)
fn k_curv(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= ncell()) { return; }
    let iu = c % P.nx; let ju = c / P.nx;
    let i = i32(iu); let j = i32(ju);
    var kap = 1e30;
    if (cv_iface(c)) {
        kap = 2e30;
        let gr = cv_youngs(iu, ju);
        // directions par composante de la normale décroissante
        var dv: array<bool, 2>; var dg: array<f32, 2>;
        if (abs(gr.y) >= abs(gr.x)) { dv[0] = true; dg[0] = gr.y; dv[1] = false; dg[1] = gr.x; }
        else { dv[0] = false; dg[0] = gr.x; dv[1] = true; dg[1] = gr.y; }
        var hts: array<f32, 6>;
        for (var q = 0; q < 6; q++) { hts[q] = -1.0; }
        var done = false;
        for (var d = 0; d < 2; d++) {
            if (done || dg[d] == 0.0) { continue; }
            let liq_low = dg[d] < 0.0;
            for (var q = 0; q < 3; q++) { hts[d * 3 + q] = cv_col_height(i, j, dv[d], q - 1, liq_low); }
            if (hts[d * 3] >= 0.0 && hts[d * 3 + 1] >= 0.0 && hts[d * 3 + 2] >= 0.0) {
                let h1 = 0.5 * (hts[d * 3 + 2] - hts[d * 3]);
                let h2 = hts[d * 3 + 2] - 2.0 * hts[d * 3 + 1] + hts[d * 3];
                kap = -h2 / pow(1.0 + h1 * h1, 1.5);
                done = true;
            }
        }
        let gl = length(gr);
        if (!done && gl > 1e-12) {
            // hauteurs mixtes : positions d'interface indépendantes (à 0.5 maille au moins les unes des autres) à 1.5 maille au plus
            let n = -gr / gl;
            var p: array<vec3<f32>, 9>;
            var np = 0;
            for (var d = 0; d < 2; d++) {
                if (dg[d] == 0.0) { continue; }
                let liq_low = dg[d] < 0.0;
                for (var q = 0; q < 3; q++) {
                    let h = hts[d * 3 + q];
                    if (h < 0.0) { continue; }
                    var z = 3.5 - h;
                    if (liq_low) { z = h - 3.5; }
                    if (abs(z) > 1.5) { continue; }
                    var pt = vec2<f32>(f32(q - 1), z);
                    if (!dv[d]) { pt = vec2<f32>(z, f32(q - 1)); }
                    var indep = true;
                    for (var m = 0; m < np; m++) { if (dot(p[m].xy - pt, p[m].xy - pt) < 0.25) { indep = false; } }
                    if (indep) { p[np] = vec3<f32>(pt, 1.0); np++; }
                }
            }
            if (np >= 3) {
                let kf = cv_parabola(&p, np, cv_origin(S[O_w1 + c], gr), n);
                if (kf < 1e29) { kap = kf; }
            }
        }
    }
    S[O_w3 + c] = kap;
}
// ajustement sur les centres des segments PLIC des mailles interfaciales du bloc 3 × 3, pondérés par leur longueur (1/maille ;
// 1e30 si impossible)
fn cv_centroid_fit(iu: u32, ju: u32) -> f32 {
    let gr = cv_youngs(iu, ju);
    let gl = length(gr);
    if (!(gl > 1e-12)) { return 1e30; }
    let n = -gr / gl;
    var p: array<vec3<f32>, 9>;
    var np = 0;
    for (var dj = -1; dj <= 1; dj++) {
        for (var di = -1; di <= 1; di++) {
            let b = cv_fluid(i32(iu) + di, i32(ju) + dj);
            if (b < 0) { continue; }
            let bu = u32(b);
            if (!cv_iface(bu)) { continue; }
            let gb = cv_youngs(bu % P.nx, bu / P.nx);
            let sg = cv_segment(plic_new(S[O_w1 + bu], gb.x, gb.y));
            if (sg.z > 0.0) { p[np] = vec3<f32>(f32(di) + sg.x - 0.5, f32(dj) + sg.y - 0.5, sg.z); np++; }
        }
    }
    if (np < 3) { return 1e30; }
    return cv_parabola(&p, np, cv_origin(S[O_w1 + cidx(iu, ju)], gr), n);
}
@compute @workgroup_size(64)
fn k_curv_avg(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= ncell()) { return; }
    let k0 = S[O_w3 + c];
    var kap = 1e30;
    if (k0 < 1e29) {
        kap = k0 / P.dx;
    } else if (k0 > 1.5e30) {
        // moyenne des courbures estimées dans le bloc 3 × 3, sinon ajustement sur les centres des segments, sinon 0
        let iu = c % P.nx; let ju = c / P.nx;
        var s = 0.0; var w = 0.0;
        for (var dj = -1; dj <= 1; dj++) {
            for (var di = -1; di <= 1; di++) {
                let b = cv_fluid(i32(iu) + di, i32(ju) + dj);
                if (b < 0) { continue; }
                let kb = S[O_w3 + u32(b)];
                if (cv_iface(u32(b)) && kb < 1e29) { s += kb; w += 1.0; }
            }
        }
        if (w > 0.0) {
            kap = s / w / P.dx;
        } else {
            let kf = cv_centroid_fit(iu, ju);
            kap = 0.0;
            if (kf < 1e29) { kap = kf / P.dx; }
        }
    }
    S[O_w2 + c] = kap;
}
fn st_face(a: u32, b: u32) -> f32 {
    let la = S[O_w1 + a]; let lb = S[O_w1 + b];
    let wa = la * (1.0 - la); let wb = lb * (1.0 - lb);
    let w = wa + wb;
    if (w < 1e-12) { return 0.0; }
    var ka = S[O_w2 + a]; if (ka > 1e29) { ka = 0.0; }
    var kb = S[O_w2 + b]; if (kb > 1e29) { kb = 0.0; }
    let kf = (ka * wa + kb * wb) / w;
    let sg = (S[O_w4 + a] * wa + S[O_w4 + b] * wb) / w;
    return sg * kf * (lb - la) / P.dx;
}
// force capillaire de l'interface transportée, juste avant la projection : u* += dt σ κ ∇ℓ / ρ_f avec la masse volumique de face de
// la projection (miroir de capillary_force et apply_face_force)
@compute @workgroup_size(64)
fn k_force_st(@builtin(global_invocation_id) g: vec3<u32>) {
    let f = g.x;
    if (f < nfu()) {
        let i = f % (P.nx + 1u); let j = f / (P.nx + 1u);
        if (i >= 1u && i < P.nx) {
            let a = cidx(i - 1u, j); let b = cidx(i, j);
            if (!is_solid(a) && !is_solid(b)) { S[O_Us + f] += dtv() * st_face(a, b) / frho_x(i, j); }
        }
    }
    if (f < nfv()) {
        let i = f % P.nx; let j = f / P.nx;
        if (j >= 1u && j < P.ny) {
            let a = cidx(i, j - 1u); let b = cidx(i, j);
            if (!is_solid(a) && !is_solid(b)) { S[O_Vs + f] += dtv() * st_face(a, b) / frho_y(i, j); }
        }
    }
}
// pesanteur aux interfaces liquide–gaz (miroir de interface_potential_offsets et interface_gravity_force, AUDIT.md N3).
// k_grav_psi : w3 = ψ = g·(x_s − x_c) des mailles d'interface (0 < ℓ < 1, sans grains), x_s milieu du segment PLIC du marqueur ℓ
// (w1, normale MYC) ; 3e38 ailleurs. Après k_force_st, qui a fini de lire la courbure brute de w3
@compute @workgroup_size(64)
fn k_grav_psi(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= ncell()) { return; }
    var psi = 3.0e38;
    let a = S[O_w1 + c];
    var grains = false;
    if (has(F_GRAN)) { for (var k = 0u; k < P.np; k++) { if (gran_k(k) && alpha(k, c) > 0.0) { grains = true; } } }
    if (!is_solid(c) && a > 1e-6 && a < 1.0 - 1e-6 && !grains) {
        let iu = c % P.nx; let ju = c / P.nx;
        let i = i32(iu); let j = i32(ju);
        let gr = myc_vals(mk(i - 1, j - 1, iu, ju), mk(i, j - 1, iu, ju), mk(i + 1, j - 1, iu, ju), mk(i - 1, j, iu, ju),
                          mk(i + 1, j, iu, ju), mk(i - 1, j + 1, iu, ju), mk(i, j + 1, iu, ju), mk(i + 1, j + 1, iu, ju));
        let sg = cv_segment(plic_new(a, gr.x, gr.y));
        if (sg.z > 0.0) { psi = (P.gx * (sg.x - 0.5) + P.gy * (sg.y - 0.5)) * P.dx; }
    }
    S[O_w3 + c] = psi;
}
// écart φ_f − φ̃_f du potentiel de pesanteur entre le centre de la face (a | b) et l'interface (miroir de interface_potential_gap) ;
// half = ½ g·e dx, e de a vers b
fn grav_gap(a: u32, b: u32, half: f32) -> f32 {
    let pa = S[O_w3 + a]; let pb = S[O_w3 + b];
    let ia = pa < 1e38; let ib = pb < 1e38;
    if (ia && ib) { return -0.5 * (pa + pb); }
    if (ia) { return half - pa; }
    if (ib) { return -half - pb; }
    return 0.0;
}
// u* += dt (φ_f − φ̃_f)(ρ_b − ρ_a) / (dx ρ_f), masse volumique de face de la projection
@compute @workgroup_size(64)
fn k_force_grav(@builtin(global_invocation_id) g: vec3<u32>) {
    let f = g.x;
    if (f < nfu()) {
        let i = f % (P.nx + 1u); let j = f / (P.nx + 1u);
        if (i >= 1u && i < P.nx) {
            let a = cidx(i - 1u, j); let b = cidx(i, j);
            if (!is_solid(a) && !is_solid(b)) {
                let fx = grav_gap(a, b, 0.5 * P.gx * P.dx) * (S[O_rho_mix + b] - S[O_rho_mix + a]) / P.dx;
                if (fx != 0.0) { S[O_Us + f] += dtv() * fx / frho_x(i, j); }
            }
        }
    }
    if (f < nfv()) {
        let i = f % P.nx; let j = f / P.nx;
        if (j >= 1u && j < P.ny) {
            let a = cidx(i, j - 1u); let b = cidx(i, j);
            if (!is_solid(a) && !is_solid(b)) {
                let fy = grav_gap(a, b, 0.5 * P.gy * P.dx) * (S[O_rho_mix + b] - S[O_rho_mix + a]) / P.dx;
                if (fy != 0.0) { S[O_Vs + f] += dtv() * fy / frho_y(i, j); }
            }
        }
    }
}
// viscosité : w2 = τxx, w3 = τyy (centres), w5 = τxy (nœuds)
// plafond de la viscosité traitée explicitement (au-delà : implicite, friction.wgsl), miroir de explicit_mu_cap
// (bornée par la masse volumique de ses faces, ½ (ρ_c + ρ_voisine))
// borne de stabilité de la viscosité explicite (miroir de mp_friction::VISC_EXPLICIT, AUDIT.md B4)
const VISC_EXPLICIT: f32 = 0.15;
// masse volumique minimale des faces de la maille c, ½ (ρ_c + ρ_voisine la plus légère)
fn mu_face_rho(c: u32) -> f32 {
    let i = c % P.nx; let j = c / P.nx;
    let rc = S[O_rho_mix + c];
    var rn = rc;
    if (i > 0u && !is_solid(c - 1u)) { rn = min(rn, S[O_rho_mix + c - 1u]); }
    if (i + 1u < P.nx && !is_solid(c + 1u)) { rn = min(rn, S[O_rho_mix + c + 1u]); }
    if (j > 0u && !is_solid(c - P.nx)) { rn = min(rn, S[O_rho_mix + c - P.nx]); }
    if (j + 1u < P.ny && !is_solid(c + P.nx)) { rn = min(rn, S[O_rho_mix + c + P.nx]); }
    return 0.5 * (rc + rn);
}
fn mu_exp_cap(c: u32) -> f32 {
    if (!has(F_IMPVISC)) { return 3.0e38; }
    return VISC_EXPLICIT * mu_face_rho(c) * P.dx * P.dx / D[D_DT];
}
// plafond de la viscosité explicite d'un nœud : VISC_EXPLICIT ρ_min dx² / dt sur ses quatre cellules (miroir de explicit_node_mu_cap)
fn mu_node_cap(c0: u32, c1: u32, c2: u32, c3: u32) -> f32 {
    if (!has(F_IMPVISC)) { return 3.0e38; }
    let r = min(min(S[O_rho_mix + c0], S[O_rho_mix + c1]), min(S[O_rho_mix + c2], S[O_rho_mix + c3]));
    return VISC_EXPLICIT * r * P.dx * P.dx / D[D_DT];
}
fn mu_exp(c: u32) -> f32 { return min(S[O_mu_cell + c], mu_exp_cap(c)); }
// moyenne harmonique de quatre viscosités, 0 si l'une est nulle (miroir de harmonic_mean)
fn harm4(a: f32, b: f32, c: f32, d: f32) -> f32 {
    if (!(a > 0.0 && b > 0.0 && c > 0.0 && d > 0.0)) { return 0.0; }
    return 4.0 / (1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d);
}
@compute @workgroup_size(64)
fn k_visc_diag(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= ncell()) { return; }
    let i = c % P.nx; let j = c / P.nx;
    // 2 μ ∂u/∂x − ⅔ μ ∇·u (miroir de add_forces)
    let ex = (S[O_U + uidx(i + 1u, j)] - S[O_U + uidx(i, j)]) / P.dx;
    let ey = (S[O_V + vidx(i, j + 1u)] - S[O_V + vidx(i, j)]) / P.dx;
    let mu = mu_exp(c);
    let dil = 2.0 / 3.0 * mu * (ex + ey);
    S[O_w2 + c] = 2.0 * mu * ex - dil;
    S[O_w3 + c] = 2.0 * mu * ey - dil;
}
@compute @workgroup_size(64)
fn k_visc_xy(@builtin(global_invocation_id) g: vec3<u32>) {
    let q = g.x;
    let W = P.nx + 1u;
    if (q >= W * (P.ny + 1u)) { return; }
    let i = q % W; let j = q / W;
    var t = 0.0;
    var inner = false;
    // dissipation du nœud (AUDIT.md D4), w6 : > 0 à un nœud intérieur (μ γ² / Σ 1/μ_c, la maille c en prend w6/μ_c : couches en
    // série), < 0 contre une paroi ou à un coin (−part de chaque maille fluide, à parts égales)
    var e6 = 0.0;
    if (i >= 1u && i < P.nx && j >= 1u && j < P.ny) {
        let c0 = cidx(i - 1u, j - 1u); let c1 = cidx(i, j - 1u); let c2 = cidx(i - 1u, j); let c3 = cidx(i, j);
        if (!(is_solid(c0) || is_solid(c1) || is_solid(c2) || is_solid(c3))) {
            // moyenne harmonique des viscosités totales, partagée au nœud (miroir de add_forces et implicit_node_mu)
            let mu = min(harm4(S[O_mu_cell + c0], S[O_mu_cell + c1], S[O_mu_cell + c2], S[O_mu_cell + c3]), mu_node_cap(c0, c1, c2, c3));
            let gam = (S[O_U + uidx(i, j)] - S[O_U + uidx(i, j - 1u)]) / P.dx + (S[O_V + vidx(i, j)] - S[O_V + vidx(i - 1u, j)]) / P.dx;
            t = mu * gam;
            if (mu > 0.0) {
                let inv = 1.0 / S[O_mu_cell + c0] + 1.0 / S[O_mu_cell + c1] + 1.0 / S[O_mu_cell + c2] + 1.0 / S[O_mu_cell + c3];
                e6 = mu * gam * gam / inv;
            }
            inner = true;
        }
    }
    let oc = open_node(i, j);
    if (!inner && oc.z != 0u) {
        // bord ouvert : cisaillement de l'écoulement lui-même, ∂u_t/∂n = 0 (miroir de add_forces) ; donnée de la frontière, sans
        // dissipation
        if (!is_solid(oc.x) && !is_solid(oc.y)) {
            let ma = S[O_mu_cell + oc.x]; let mb = S[O_mu_cell + oc.y];
            let mu = min(harm4(ma, ma, mb, mb), mu_node_cap(oc.x, oc.y, oc.x, oc.y));
            var gam = 0.0;
            if (oc.z == 1u) { gam = (S[O_U + uidx(i, j)] - S[O_U + uidx(i, j - 1u)]) / P.dx; }
            else { gam = (S[O_V + vidx(i, j)] - S[O_V + vidx(i - 1u, j)]) / P.dx; }
            t = mu * gam;
        }
    } else if (!inner) {
        // paroi adhérente (bord du domaine, surface d'un solide) : non-glissement à sa vitesse, la face voisine à une demi-maille
        // (miroir de wall_node_txy) ; glissement libre ailleurs
        let wn = wall_node(i, j);
        let k = u32(wn.x + 0.5);
        if (k != 0u) {
            var a = 0u; var b = 0u; var d = 0.0;
            if (k == 1u) { a = cidx(i - 1u, j); b = cidx(i, j); d = S[O_U + uidx(i, j)] - wn.y; }
            else if (k == 2u) { a = cidx(i - 1u, j - 1u); b = cidx(i, j - 1u); d = wn.y - S[O_U + uidx(i, j - 1u)]; }
            else if (k == 3u) { a = cidx(i, j - 1u); b = cidx(i, j); d = S[O_V + vidx(i, j)] - wn.y; }
            else { a = cidx(i - 1u, j - 1u); b = cidx(i - 1u, j); d = wn.y - S[O_V + vidx(i - 1u, j)]; }
            if (!is_solid(a) && !is_solid(b)) {
                let mu = min(0.5 * (mu_exp(a) + mu_exp(b)), mu_node_cap(a, b, a, b));
                t = 2.0 * mu * d / P.dx;
                // aire ½ (face voisine à une demi-maille), deux mailles fluides
                if (mu > 0.0) { e6 = -0.25 * t * t / mu; }
            }
        } else {
            // coin saillant d'un solide adhérent (miroir de corner_node_shear) : μ des trois mailles fluides
            let cq = corner_node(i, j);
            if (cq != 0u) {
                let c0 = cidx(i - 1u, j - 1u); let c1 = cidx(i, j - 1u); let c2 = cidx(i - 1u, j); let c3 = cidx(i, j);
                var f0 = c1; var f1 = c2; var f2 = c3;
                if (cq == 2u) { f0 = c0; f1 = c2; f2 = c3; } else if (cq == 3u) { f0 = c0; f1 = c1; f2 = c3; } else if (cq == 4u) { f0 = c0; f1 = c1; f2 = c2; }
                let mu = min((mu_exp(f0) + mu_exp(f1) + mu_exp(f2)) / 3.0, mu_node_cap(f0, f1, f2, f0));
                t = mu * corner_gamma(S[O_U + uidx(i, j - 1u)], S[O_U + uidx(i, j)], S[O_V + vidx(i - 1u, j)], S[O_V + vidx(i, j)], i, j, cq, true);
                if (mu > 0.0) { e6 = -t * t / (3.0 * mu); }
            }
        }
    }
    S[O_w5 + q] = t;
    S[O_w6 + q] = e6;
}
// dissipation visqueuse explicite Φ = τ : D de la maille (miroir de add_forces, AUDIT.md D4) : τxx ex + τyy ey, plus sa part des
// quatre nœuds (w6) ; initialise vheat, rendu à l'énergie avant la projection (k_vheat_apply). Sélections plutôt que branches
// (lavapipe)
@compute @workgroup_size(64)
fn k_visc_heat(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= ncell()) { return; }
    let i = c % P.nx; let j = c / P.nx;
    let ex = (S[O_U + uidx(i + 1u, j)] - S[O_U + uidx(i, j)]) / P.dx;
    let ey = (S[O_V + vidx(i, j + 1u)] - S[O_V + vidx(i, j)]) / P.dx;
    var phi = S[O_w2 + c] * ex + S[O_w3 + c] * ey;
    let W = P.nx + 1u;
    let muc = max(S[O_mu_cell + c], 1e-30);
    for (var q = 0u; q < 4u; q++) {
        let e = S[O_w6 + (j + (q >> 1u)) * W + i + (q & 1u)];
        phi += select(-e, e / muc, e > 0.0);
    }
    S[O_vheat + c] = select(phi, 0.0, is_solid(c));
}
// ajoute q à ε_g de la maille c et renvoie l'erreur d'arrondi exacte de l'addition (TwoSum de Knuth, sans hypothèse sur les
// grandeurs) : une source plus petite qu'un demi-ulp de ε_g (≈ ρc |T − T_STD| · 6e-8) disparaîtrait sinon entièrement en f32
fn epsg_add(g: u32, c: u32, q: f32) -> f32 {
    let o = O_epsg + g * ncell() + c;
    let a = S[o];
    let s = a + q;
    let bb = s - a;
    S[o] = s;
    return (a - (s - bb)) + (q - bb);
}
// chaleur dt·Φ (parts explicite et implicite) rendue aux groupes de la maille au prorata de Σ α_k μ_k(T_g) (miroir de
// add_viscous_heat, AUDIT.md D4), en sommation compensée : l'arrondi de chaque ajout est reporté au pas suivant (hcarry), la chaleur
// n'est que différée de moins d'un demi-ulp, jamais perdue (en f32 l'huile à 293 K perdait toute sa chaleur visqueuse : 8e-8 K/pas)
@compute @workgroup_size(64)
fn k_vheat_apply(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= ncell()) { return; }
    // (maille couverte en partie par un corps fixe : au prorata de sa part fluide, miroir de add_viscous_heat)
    let q = D[D_DT] * S[O_vheat + c] * body_free(c) + S[O_hcarry + c];
    S[O_vheat + c] = 0.0;
    S[O_hcarry + c] = 0.0;
    if (q == 0.0 || is_solid(c)) { return; }
    var s = 0.0;
    for (var gq = 0u; gq < P.ng; gq++) { s += vheat_weight(gq, c); }
    if (!(s > 0.0)) { S[O_hcarry + c] = q; return; }
    var err = 0.0;
    for (var gq = 0u; gq < P.ng; gq++) { err += epsg_add(gq, c, q * vheat_weight(gq, c) / s); }
    S[O_hcarry + c] = err;
    cell_sync(c);
}
// poids du groupe g dans la chaleur visqueuse de la maille : Σ α_k μ_k(T_g) de ses phases (boucle à borne uniforme et sélections,
// sans tableau privé : lavapipe)
fn vheat_weight(g: u32, c: u32) -> f32 {
    var s = 0.0;
    for (var k = 0u; k < P.np; k++) {
        s += select(0.0, visc_w(k, c), group_k(k) == g);
    }
    return s;
}
// Part de la phase k dans la viscosité de la maille c (miroir de mix_viscosity, multiphase.rs) : moyenne arithmétique aux interfaces,
// loi des émulsions de Taylor pour des traces (fraction minoritaire sous 0.1 %, toute la part à la phase continue), raccord continu
// jusqu'à 1 %
fn visc_cont(c: u32) -> u32 {
    var best = 0u; var am = -1.0;
    for (var k = 0u; k < P.np; k++) { let a = alpha(k, c); if (a > am) { am = a; best = k; } }
    return best;
}
fn visc_w(k: u32, c: u32) -> f32 {
    let a = alpha(k, c);
    let kc = visc_cont(c);
    let ad = max(1.0 - alpha(kc, c), 0.0);
    let s = clamp((ad - 1e-3) / 9e-3, 0.0, 1.0);
    let blend = s * s * (3.0 - 2.0 * s);
    var w = select(0.0, blend * a * mu_k(k, ptemp(k, c)), a > 0.0);
    if (k == kc && blend < 1.0) {
        let mc = mu_k(kc, ptemp(kc, c));
        var f = 1.0;
        for (var j = 0u; j < P.np; j++) {
            let aj = alpha(j, c);
            if (j != kc && aj > 0.0) {
                let mj = mu_k(j, ptemp(j, c));
                let den = mc + mj;
                f += aj * select(1.0, (mc + 2.5 * mj) / den, den > 0.0);
            }
        }
        w += (1.0 - blend) * mc * f;
    }
    return w;
}
@compute @workgroup_size(64)
fn k_visc_apply(@builtin(global_invocation_id) g: vec3<u32>) {
    let f = g.x;
    let W = P.nx + 1u;
    if (f < nfu()) {
        let i = f % (P.nx + 1u); let j = f / (P.nx + 1u);
        if (i >= 1u && i < P.nx) {
            let a = cidx(i - 1u, j); let b = cidx(i, j);
            if (!is_solid(a) && !is_solid(b)) {
                let fx = (S[O_w2 + b] - S[O_w2 + a]) / P.dx + (S[O_w5 + (j + 1u) * W + i] - S[O_w5 + j * W + i]) / P.dx;
                S[O_Fx + f] += dtv() * fx / frho_x(i, j);
            }
        }
    }
    if (f < nfv()) {
        let i = f % P.nx; let j = f / P.nx;
        if (j >= 1u && j < P.ny) {
            let a = cidx(i, j - 1u); let b = cidx(i, j);
            if (!is_solid(a) && !is_solid(b)) {
                let fy = (S[O_w3 + b] - S[O_w3 + a]) / P.dx + (S[O_w5 + j * W + i + 1u] - S[O_w5 + j * W + i]) / P.dx;
                S[O_Fy + f] += dtv() * fy / frho_y(i, j);
            }
        }
    }
}

// ---------------------------------------------------------------- advection PLIC par groupes miscibles
fn gcount(gi: u32) -> u32 { return u32(T[T_GRP + gi * GRP_STRIDE]); }
fn gmember(gi: u32, q: u32) -> u32 { return u32(T[T_GRP + gi * GRP_STRIDE + 1u + q]); }
fn gorder(pos: u32) -> u32 { return u32(T[T_GORD + pos]); }
fn ag(gi: u32, c: u32) -> f32 { return S[O_ag + gi * ncell() + c]; }

@compute @workgroup_size(64)
fn k_adv_init(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x; let n = ncell();
    if (i < n) {
        var mt = 0.0;
        // corps fixes : α est la part de chaque phase dans le FLUIDE de la maille, le balayage compte en fractions de la MAILLE :
        // α (1 − α_corps) (miroir de advect_mass_energy)
        let room = fluid_room(i);
        for (var k = 0u; k < P.np; k++) { mt += mass(k, i); S[O_aw + k * n + i] = alpha(k, i) * room; }
        S[O_mtot_old + i] = mt;
    }
    if (i < nfu()) { S[O_mfx + i] = 0.0; }
    if (i < nfv()) { S[O_mfy + i] = 0.0; }
}
// α normalisé (an) et α des groupes (ag) à partir de α de travail (aw)
@compute @workgroup_size(64)
fn k_an(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x; let n = ncell();
    if (c >= n) { return; }
    var s = 0.0;
    for (var k = 0u; k < P.np; k++) { s += clamp(S[O_aw + k * n + c], 0.0, 1.0); }
    s = max(s, 1e-30);
    for (var gi = 0u; gi < P.ng; gi++) { S[O_ag + gi * n + c] = 0.0; }
    for (var k = 0u; k < P.np; k++) {
        let a = clamp(S[O_aw + k * n + c], 0.0, 1.0) / s;
        S[O_an + k * n + c] = a;
        S[O_ag + group_k(k) * n + c] += a;
    }
    for (var gi = 0u; gi < P.ng; gi++) { S[O_ag + gi * n + c] = min(S[O_ag + gi * n + c], 1.0); }
    // grains : fractions des groupes non dispersés RENORMALISÉES hors grains (leurs interfaces), 0 pour les groupes dispersés
    if (has(F_GRAN)) {
        var ad = 0.0;
        for (var gi = 0u; gi < P.ng; gi++) { ad += select(0.0, S[O_ag + gi * n + c], gdisp(gi)); }
        let rr = 1.0 - min(ad, 1.0);
        for (var gi = 0u; gi < P.ng; gi++) {
            S[O_agn + gi * n + c] = select(min(S[O_ag + gi * n + c] / max(rr, 1e-30), 1.0), 0.0, gdisp(gi) || rr <= 1e-10);
        }
    }
}
// fraction du groupe vue par la reconstruction d'interface : renormalisée hors grains s'il y a des phases granulaires
fn agr(gi: u32, c: u32) -> f32 {
    if (has(F_GRAN)) { return S[O_agn + gi * ncell() + c]; }
    return ag(gi, c);
}

fn a_from_vol(m1: f32, m2: f32, v: f32) -> f32 {
    if (v <= 0.0) { return 0.0; }
    if (v >= 1.0) { return 1.0; }
    if (m1 < 1e-6) { return v; }
    if (v <= 0.5 * m1 / m2) { return sqrt(2.0 * m1 * m2 * v); }
    if (v <= 1.0 - 0.5 * m1 / m2) { return v * m2 + 0.5 * m1; }
    return 1.0 - sqrt(2.0 * m1 * m2 * (1.0 - v));
}
fn plic_new(a: f32, gx: f32, gy: f32) -> vec3<f32> {
    var nx = -gx; var ny = -gy;
    let s = abs(nx) + abs(ny);
    if (s < 1e-7) { nx = 0.0; ny = 1.0; } else { nx = nx / s; ny = ny / s; }
    let ax = abs(nx); let ay = abs(ny);
    let aa = a_from_vol(min(ax, ay), max(ax, ay), a);
    return vec3<f32>(nx, ny, aa + min(nx, 0.0) + min(ny, 0.0));
}
fn plic_area(pl: vec3<f32>, x0i: f32, x1i: f32, y0i: f32, y1i: f32) -> f32 {
    var x0 = x0i; var x1 = x1i; var y0 = y0i; var y1 = y1i;
    let neg = min(pl.x, 0.0) + min(pl.y, 0.0);
    if (pl.x < 0.0) { let t = x0; x0 = 1.0 - x1; x1 = 1.0 - t; }
    if (pl.y < 0.0) { let t = y0; y0 = 1.0 - y1; y1 = 1.0 - t; }
    let a = pl.z - neg;
    let mx = abs(pl.x); let my = abs(pl.y);
    // interface parallèle à un axe à moins de 1e-7 près : son inclinaison change l'aire de moins de ½·m ≤ 5e-8, la résolution du
    // f32 (au seuil 1e-4 d'avant, elle était négligée jusqu'à 5e-5 ; AUDIT.md A7). Au-dessus, la formule de bande perd ~ε²/m
    if (mx < 1e-7) { return (x1 - x0) * (clamp(a / my, y0, y1) - y0); }
    if (my < 1e-7) { return (y1 - y0) * (clamp(a / mx, x0, x1) - x0); }
    // intégrale de la hauteur de la droite le long de l'axe de plus petite composante normale (pente ≤ 1) : exacte et stable (miroir
    // de vof::area). L'inclusion-exclusion des triangles (Σ ± s²/(2 m_x m_y)) perdait ~1 % sur une bande étroite en f32 quand
    // l'interface est presque parallèle à un axe (m ~ 1e-3 : termes ~ 400 pour une aire ~ 1e-3)
    if (mx <= my) { return band_area(a, mx, my, x0, x1, y0, y1); }
    return band_area(a, my, mx, y0, y1, x0, x1);
}
// aire de {mu·u + mv·v ≤ a} ∩ [u0, u1] × [v0, v1] (mu, mv > 0) = ∫ (clamp((a − mu u)/mv, v0, v1) − v0) du
fn band_area(a: f32, mu: f32, mv: f32, u0: f32, u1: f32, v0: f32, v1: f32) -> f32 {
    let l = clamp((a - mv * v1) / mu, u0, u1);   // u < l : hauteur pleine
    let r = clamp((a - mv * v0) / mu, u0, u1);   // u > r : rien
    let lin = (r - l) * ((a - mu * 0.5 * (l + r)) / mv - v0);
    return max((l - u0) * (v1 - v0) + lin, 0.0);
}
fn ag_at(gi: u32, i: i32, j: i32, ci_: u32, cj_: u32) -> f32 {
    let ii = u32(clamp(i, 0, i32(P.nx) - 1));
    let jj = u32(clamp(j, 0, i32(P.ny) - 1));
    let c = cidx(ii, jj);
    if (is_solid(c)) { return agr(gi, cidx(ci_, cj_)); }
    return agr(gi, c);
}
// normale MYC rendue en gradient −n (miroir de myc_grad, AUDIT.md A6) : colonnes centrées ou Youngs, la plus pentue des deux
fn myc_g(gi: u32, i: u32, j: u32) -> vec2<f32> {
    let I = i32(i); let J = i32(j);
    return myc_vals(ag_at(gi, I - 1, J - 1, i, j), ag_at(gi, I, J - 1, i, j), ag_at(gi, I + 1, J - 1, i, j), ag_at(gi, I - 1, J, i, j),
                    ag_at(gi, I + 1, J, i, j), ag_at(gi, I - 1, J + 1, i, j), ag_at(gi, I, J + 1, i, j), ag_at(gi, I + 1, J + 1, i, j));
}
// normale MYC du bloc 3 × 3 (sud-ouest, sud, sud-est, ouest, est, nord-ouest, nord, nord-est), rendue en gradient −n
fn myc_vals(sw: f32, so: f32, se: f32, we: f32, ea: f32, nw: f32, no: f32, ne: f32) -> vec2<f32> {
    var mx0 = 0.5 * ((sw + we + nw) - (se + ea + ne));
    var my0 = 0.5 * ((sw + so + se) - (nw + no + ne));
    let rows = abs(mx0) <= abs(my0);
    my0 = select(my0, select(-1.0, 1.0, my0 > 0.0), rows);
    mx0 = select(select(-1.0, 1.0, mx0 > 0.0), mx0, rows);
    let mx1 = (sw + 2.0 * we + nw) - (se + 2.0 * ea + ne) + 1e-30;
    let my1 = (sw + 2.0 * so + se) - (nw + 2.0 * no + ne) + 1e-30;
    let youngs = select(abs(my1) / abs(mx1) > abs(my0), abs(mx1) / abs(my1) > abs(mx0), rows);
    return select(vec2<f32>(-mx0, -my0), vec2<f32>(-mx1, -my1), youngs);
}
fn van_leer(a: f32, b: f32) -> f32 { if (a * b > 0.0) { return 2.0 * a * b / (a + b); } return 0.0; }
// groupe présent à 99 % dans la cellule (sinon ng = aucun) ; avec des grains : groupe non dispersé à 99 % hors grains
fn single_g(c: u32) -> u32 {
    if (has(F_GRAN)) {
        for (var gi = 0u; gi < P.ng; gi++) { if (!gdisp(gi) && agr(gi, c) > 0.99) { return gi; } }
        return 9999u;
    }
    for (var gi = 0u; gi < P.ng; gi++) { if (ag(gi, c) > 0.99) { return gi; } }
    return 9999u;
}

// vitesse qui transporte les masses (balayages) : le débit u ; corps en mouvement : le débit RELATIF aux corps, u − A V, u le débit du
// début du pas (Un ; U porte alors la vitesse du mélange, k_body_mix) — miroir de advect_mass_energy_rel
fn adv_u(f: u32) -> f32 { if (has(F_MOVING)) { return S[O_Un + f] - S[O_atu + f]; } return S[O_U + f]; }
fn adv_v(f: u32) -> f32 { if (has(F_MOVING)) { return S[O_Vn + f] - S[O_atv + f]; } return S[O_V + f]; }
struct FaceInfo { uf: f32, lo: i32, hi: i32, fi: u32, fj: u32, valid: bool };
fn face_info(f: u32, dir: u32) -> FaceInfo {
    var r: FaceInfo;
    r.valid = false; r.lo = -1; r.hi = -1; r.uf = 0.0;
    var fiw = P.nx + 1u; var fjh = P.ny;
    if (dir == 1u) { fiw = P.nx; fjh = P.ny + 1u; }
    r.fi = f % fiw; r.fj = f / fiw;
    if (r.fj >= fjh) { return r; }
    if (dir == 0u) {
        r.uf = adv_u(uidx(r.fi, r.fj));
        if (r.fi > 0u) { r.lo = i32(cidx(r.fi - 1u, r.fj)); }
        if (r.fi < P.nx) { r.hi = i32(cidx(r.fi, r.fj)); }
    } else {
        r.uf = adv_v(vidx(r.fi, r.fj));
        if (r.fj > 0u) { r.lo = i32(cidx(r.fi, r.fj - 1u)); }
        if (r.fj < P.ny) { r.hi = i32(cidx(r.fi, r.fj)); }
    }
    if (r.uf == 0.0) { return r; }
    if (r.lo >= 0 && is_solid(u32(r.lo))) { return r; }
    if (r.hi >= 0 && is_solid(u32(r.hi))) { return r; }
    r.valid = true;
    return r;
}
fn nfaces_dir(dir: u32) -> u32 { if (dir == 0u) { return nfu(); } return nfv(); }

// donneuse qu'un corps couvre en partie et que le balayage vide de plus de moitié (sa bande sortante dépasse la moitié de son fluide) :
// son fluide part à SA température et à SA composition, sans reconstruction MUSCL (miroir de plic_sweep)
fn drained(c: u32, dir: u32) -> bool {
    if (!body_in(c) || is_solid(c)) { return false; }
    let i = c % P.nx; let j = c / P.nx;
    var ul = adv_u(uidx(i, j)); var uh = adv_u(uidx(i + 1u, j));
    if (dir == 1u) { ul = adv_v(vidx(i, j)); uh = adv_v(vidx(i, j + 1u)); }
    let band = min(max(-ul, 0.0) * dtv() / P.dx, 1.0) + min(max(uh, 0.0) * dtv() / P.dx, 1.0);
    var fl = 0.0;
    for (var k = 0u; k < P.np; k++) { fl += max(S[O_aw + k * ncell() + c], 0.0); }
    return band > 0.5 * fl;
}
// flux de volume par phase à travers la face f (direction Q.a) ; donneuse / receveuse / fantôme / T reconstruite
@compute @workgroup_size(64)
fn k_sweep_flux(@builtin(global_invocation_id) g: vec3<u32>) {
    let dir = Q.a;
    let f = g.x;
    if (f >= nfaces_dir(dir)) { return; }
    let np = P.np; let n = ncell(); let ng = P.ng;
    for (var k = 0u; k < np; k++) { S[O_fl_vol + f * np + k] = 0.0; }
    S[O_fdon + f] = -1.0; S[O_frcv + f] = -1.0; S[O_fghost + f] = 0.0; S[O_ftf + f] = -1.0; S[O_ftg + f] = -1.0;
    let info = face_info(f, dir);
    if (!info.valid) { return; }
    let xi = min(abs(info.uf) * dtv() / P.dx, 1.0);
    var d = info.lo; var r = info.hi;
    if (info.uf < 0.0) { d = info.hi; r = info.lo; }
    S[O_fdon + f] = f32(d); S[O_frcv + f] = f32(r);
    if (d < 0) {
        // entrée par le bord : ambiant (pur ou mélange) ou fluide de l'entrée du côté
        var side = 0u;
        if (dir == 0u) { if (info.fi != 0u) { side = 1u; } } else { if (info.fj == 0u) { side = 2u; } else { side = 3u; } }
        let ib = T_INL + side * 8u;
        var bc = P.bc_l; if (side == 1u) { bc = P.bc_r; } else if (side == 2u) { bc = P.bc_b; } else if (side == 3u) { bc = P.bc_t; }
        var gt = P.t_amb;
        if (T[ib] > 0.5 && bc == 0u) {
            gt = T[ib + 2u];
            if (T[ib + 3u] > 0.5) {
                for (var k = 0u; k < np; k++) { S[O_fl_vol + f * np + k] = xi * amb_alpha(k); }
            } else {
                S[O_fl_vol + f * np + u32(T[ib + 1u])] = xi;
            }
        } else {
            for (var k = 0u; k < np; k++) { S[O_fl_vol + f * np + k] = xi * amb_alpha(k); }
        }
        S[O_fghost + f] = 1.0; S[O_ftf + f] = gt;
        return;
    }
    let dc = u32(d);
    var s0 = 0.0; var s1 = xi; if (info.uf > 0.0) { s0 = 1.0 - xi; s1 = 1.0; }
    // cellule amont de la donneuse (pentes MUSCL)
    var up = -1;
    if (dir == 0u) {
        if (info.uf > 0.0) { if (info.fi >= 2u) { up = i32(cidx(info.fi - 2u, info.fj)); } }
        else { if (info.fi + 1u < P.nx) { up = i32(cidx(info.fi + 1u, info.fj)); } }
    } else {
        if (info.uf > 0.0) { if (info.fj >= 2u) { up = i32(cidx(info.fi, info.fj - 2u)); } }
        else { if (info.fj + 1u < P.ny) { up = i32(cidx(info.fi, info.fj + 1u)); } }
    }
    var fg: array<f32, NPMAX>;
    var spare: array<f32, NPMAX>;
    for (var gi = 0u; gi < ng; gi++) { fg[gi] = 0.0; spare[gi] = 0.0; }
    if (has(F_GRAN)) {
        // groupes DISPERSÉS d'abord (miroir de plic_sweep) : part ξ·α de la bande, α reconstruit à la face (MUSCL / van Leer)
        let ci_ = dc % P.nx; let cj_ = dc / P.nx;
        var rem = xi;
        let edge = up >= 0 && r >= 0 && !is_solid(u32(max(up, 0))) && !is_solid(u32(max(r, 0)));
        for (var gi = 0u; gi < ng; gi++) {
            let a = ag(gi, dc);
            if (gdisp(gi) && a > 0.0) {
                var af = a;
                if (edge) { af = clamp(a + 0.5 * (1.0 - xi) * van_leer(a - ag(gi, u32(up)), ag(gi, u32(r)) - a), 0.0, 1.0); }
                let fk = max(min(min(xi * af, a), rem), 0.0);
                fg[gi] = fk;
                rem -= fk;
                spare[gi] = a - fk;
            }
        }
        // reste de la bande : groupes non dispersés, géométrie PLIC renormalisée hors grains
        let scale = rem / xi;
        var pure = 9999u;
        for (var gi = 0u; gi < ng; gi++) { if (!gdisp(gi) && agr(gi, dc) >= 1.0 - 1e-6) { pure = gi; break; } }
        if (pure < 9999u) {
            fg[pure] = rem;
            rem = 0.0;
        } else {
            var last = 9999u;
            for (var pos = 0u; pos < ng; pos++) { if (!gdisp(gorder(pos))) { last = pos; } }
            for (var pos = 0u; pos < ng; pos++) {
                let gi = gorder(pos);
                if (!gdisp(gi)) {
                    let a = ag(gi, dc);
                    let an_ = agr(gi, dc);
                    var want = 0.0;
                    if (pos == last) { want = rem; }
                    else if (an_ > 1e-6 && an_ < 1.0 - 1e-6) {
                        let gr = myc_g(gi, ci_, cj_);
                        let pl = plic_new(an_, gr.x, gr.y);
                        if (dir == 0u) { want = scale * plic_area(pl, s0, s1, 0.0, 1.0); } else { want = scale * plic_area(pl, 0.0, 1.0, s0, s1); }
                    }
                    let fk = max(min(min(want, rem), a), 0.0);
                    fg[gi] = fk;
                    rem -= fk;
                    spare[gi] = a - fk;
                }
            }
        }
        if (rem > 1e-9) {
            var tot = 0.0;
            for (var gi = 0u; gi < ng; gi++) { tot += max(spare[gi], 0.0); }
            if (tot > 0.0) { for (var gi = 0u; gi < ng; gi++) { fg[gi] += rem * max(spare[gi], 0.0) / tot; } }
        }
    } else {
    var pure = 9999u;
    for (var gi = 0u; gi < ng; gi++) { if (ag(gi, dc) >= 1.0 - 1e-6) { pure = gi; break; } }
    if (pure < 9999u) {
        fg[pure] = xi;
    } else {
        let ci_ = dc % P.nx; let cj_ = dc / P.nx;
        var rem = xi;
        for (var pos = 0u; pos < ng; pos++) {
            let gi = gorder(pos);
            let a = ag(gi, dc);
            var want = 0.0;
            if (pos == ng - 1u) { want = rem; }
            else if (a > 1e-6 && a < 1.0 - 1e-6) {
                let gr = myc_g(gi, ci_, cj_);
                let pl = plic_new(a, gr.x, gr.y);
                if (dir == 0u) { want = plic_area(pl, s0, s1, 0.0, 1.0); } else { want = plic_area(pl, 0.0, 1.0, s0, s1); }
            }
            let fk = max(min(min(want, rem), a), 0.0);
            fg[gi] = fk;
            rem -= fk;
            spare[gi] = a - fk;
        }
        if (rem > 1e-9) {
            var tot = 0.0;
            for (var gi = 0u; gi < ng; gi++) { tot += max(spare[gi], 0.0); }
            if (tot > 0.0) { for (var gi = 0u; gi < ng; gi++) { fg[gi] += rem * max(spare[gi], 0.0) / tot; } }
        }
    }
    }
    // MUSCL : cellule amont de la donneuse et receveuse, toutes trois dans un même groupe à 99 %
    var musc = false; var gs = 9999u;
    var uc = 0u; var rc = 0u;
    if (up >= 0 && r >= 0) {
        uc = u32(up); rc = u32(r);
        if (!is_solid(uc) && !is_solid(rc) && !drained(dc, dir)) {
            let gd = single_g(dc);
            if (gd < 9999u && single_g(uc) == gd && single_g(rc) == gd) { musc = true; gs = gd; }
        }
    }
    if (musc) {
        // reconstruction de la température DU groupe présent dans les trois cellules
        let tu = tgrp(gs, uc); let td = tgrp(gs, dc); let tr = tgrp(gs, rc);
        S[O_ftf + f] = td + 0.5 * (1.0 - xi) * van_leer(td - tu, tr - td);
        S[O_ftg + f] = f32(gs);
        // pression aussi (réglage `face_pressure`, miroir de plic_sweep) : la masse volumique du flux est ρ(p_f, T_f)
        if (P.face_p > 0.5) {
            let pu = S[O_prel + uc]; let pd = S[O_prel + dc]; let pr = S[O_prel + rc];
            S[O_ffp + f] = pd + 0.5 * (1.0 - xi) * van_leer(pd - pu, pr - pd);
        }
    }
    for (var gi = 0u; gi < ng; gi++) {
        if (fg[gi] <= 0.0) { continue; }
        let tot = max(ag(gi, dc), 1e-30);
        let cnt = gcount(gi);
        if (musc && gs == gi && cnt > 1u) {
            let tu = max(ag(gi, uc), 1e-30); let tr = max(ag(gi, rc), 1e-30);
            var phi: array<f32, NPMAX>;
            var sphi = 0.0;
            for (var q = 0u; q < cnt; q++) {
                let k = gmember(gi, q);
                let pu = S[O_an + k * n + uc] / tu; let pd = S[O_an + k * n + dc] / tot; let pr_ = S[O_an + k * n + rc] / tr;
                phi[q] = max(pd + 0.5 * (1.0 - xi) * van_leer(pd - pu, pr_ - pd), 0.0);
                sphi += phi[q];
            }
            sphi = max(sphi, 1e-30);
            for (var q = 0u; q < cnt; q++) { S[O_fl_vol + f * np + gmember(gi, q)] = fg[gi] * phi[q] / sphi; }
        } else {
            for (var q = 0u; q < cnt; q++) { let k = gmember(gi, q); S[O_fl_vol + f * np + k] = fg[gi] * S[O_an + k * n + dc] / tot; }
        }
    }
}

// limiteur : sortie totale de chaque phase ≤ 0.999 α de travail
@compute @workgroup_size(64)
fn k_sweep_scale(@builtin(global_invocation_id) g: vec3<u32>) {
    let dir = Q.a;
    let c = g.x; let n = ncell(); let np = P.np;
    if (c >= n) { return; }
    let i = c % P.nx; let j = c / P.nx;
    var f_lo = uidx(i, j); var f_hi = uidx(i + 1u, j);
    if (dir == 1u) { f_lo = vidx(i, j); f_hi = vidx(i, j + 1u); }
    let fc = f32(c);
    for (var k = 0u; k < np; k++) {
        var out = 0.0;
        if (S[O_fdon + f_lo] == fc) { out += S[O_fl_vol + f_lo * np + k]; }
        if (S[O_fdon + f_hi] == fc) { out += S[O_fl_vol + f_hi * np + k]; }
        let cap = max(S[O_aw + k * n + c], 0.0) * 0.999;
        var sc = 1.0;
        if (out > cap && out > 0.0) { sc = cap / out; }
        S[O_scale + k * n + c] = sc;
    }
}
// mise à jour conservative (α de travail, m_k, ε) face par face DANS L'ORDRE des indices, comme le CPU : la masse volumique m/α de la
// donneuse est lue sur l'état courant (flux entrants des faces précédentes compris). Un fil par ligne (balayage x) ou par colonne
// (balayage y) : les lignes (colonnes) sont indépendantes, l'ordre dans une ligne (colonne) est celui du CPU.
@compute @workgroup_size(64)
fn k_sweep_seq(@builtin(global_invocation_id) g: vec3<u32>) {
    let dir = Q.a;
    let t = g.x;
    let np = P.np; let n = ncell();
    var nline = P.ny; var nface = P.nx + 1u;
    if (dir == 1u) { nline = P.nx; nface = P.ny + 1u; }
    if (t >= nline) { return; }
    let a2 = P.dx * P.dx;
    for (var q = 0u; q < nface; q++) {
        var f = 0u;
        if (dir == 0u) { f = uidx(q, t); } else { f = vidx(t, q); }
        let d = i32(S[O_fdon + f]); let r = i32(S[O_frcv + f]);
        let ghost = S[O_fghost + f] > 0.5;
        if (d < 0 && !ghost) { continue; }
        var eng: array<f32, NPMAX>;
        for (var gq = 0u; gq < P.ng; gq++) { eng[gq] = 0.0; }
        var mt = 0.0;
        // face suivie par une mesure de débit : volume et masse de chaque phase, signés vers +x / +y (miroir de plic_sweep)
        var fw = 0u; var fsg = 1.0;
        if (dir == 0u) { fw = u32(S[O_fw_u + f]); if (adv_u(f) < 0.0) { fsg = -1.0; } }
        else { fw = u32(S[O_fw_v + f]); if (adv_v(f) < 0.0) { fsg = -1.0; } }
        // température moyenne COURANTE de chaque groupe de la donneuse (flux entrants des faces précédentes compris), l'état dont la
        // masse volumique m/α est lue (miroir de plic_sweep ; −1 : groupe absent)
        var tbar: array<f32, NPMAX>;
        for (var gq = 0u; gq < P.ng; gq++) {
            tbar[gq] = -1.0;
            if (d >= 0) { if (group_mass(gq, u32(d)) > 0.0) { tbar[gq] = group_temp_from(gq, u32(d), epsg(gq, u32(d))); } }
        }
        for (var k = 0u; k < np; k++) {
            var fk = S[O_fl_vol + f * np + k];
            if (fk == 0.0) { continue; }
            var mf = 0.0; var t_d = 0.0;
            if (ghost) {
                var pr = 0.0; if (r >= 0) { pr = S[O_prel + u32(r)]; }
                // (entrée supersonique : la pression imposée du fluide entrant, miroir de inlet_pressure)
                var side = 0u;
                if (dir == 0u) { if (q != 0u) { side = 1u; } } else { if (q == 0u) { side = 2u; } else { side = 3u; } }
                let pin = inlet_p_abs(side);
                if (pin > 0.0) { pr = pin - p0(); }
                t_d = S[O_ftf + f];
                mf = fk * rho_k(k, pr, t_d);
                if (r >= 0) { S[O_bflux + k * n + u32(r)] += mf * a2; }
            } else {
                let dc = u32(d);
                fk = fk * S[O_scale + k * n + dc];
                // température du groupe de la phase dans la donneuse (reconstruite si la face est celle de ce groupe)
                let told = ptemp(k, dc);
                t_d = told; if (S[O_ftf + f] > 0.0 && S[O_ftg + f] == f32(group_k(k))) { t_d = S[O_ftf + f]; }
                let aw = S[O_aw + k * n + dc];
                var rho_d = rho_k(k, S[O_prel + dc], t_d);
                if (aw > 1e-8) {
                    let qq = mass(k, dc) / aw;
                    if (qq > 0.0 && qq < 1e30) {
                        rho_d = qq;
                        // masse du flux cohérente avec son énergie (AUDIT.md A1) : volume f_k à t_d, écart de remplissage gardé
                        let tb = tbar[group_k(k)];
                        // (pression reconstruite à la face, celle de la donneuse sinon)
                        let pdc = S[O_prel + dc];
                        var pf = pdc;
                        if (P.face_p > 0.5 && S[O_ftf + f] > 0.0 && S[O_ftg + f] == f32(group_k(k))) { pf = S[O_ffp + f]; }
                        if (tb > 0.0 && (t_d != tb || pf != pdc)) {
                            let q = rho_k(k, pf, t_d) / rho_k(k, pdc, tb);
                            if (q > 0.0 && q < 1e30) { rho_d = qq * q; }
                        }
                    }
                }
                mf = min(fk * rho_d, max(mass(k, dc), 0.0));
                S[O_aw + k * n + dc] -= fk;
                S[O_mass + k * n + dc] -= mf;
                if (r < 0) { S[O_bflux + k * n + dc] -= mf * a2; }
            }
            if (r >= 0) {
                S[O_aw + k * n + u32(r)] += fk;
                S[O_mass + k * n + u32(r)] += mf;
            }
            eng[group_k(k)] += mf * erel_k(k, t_d);
            mt += mf;
            if (fw > 0u) {
                let b = (fw - 1u) * 2u * np;
                S[O_flacc + b + k] += fsg * fk * a2;
                S[O_flacc + b + np + k] += fsg * mf * a2;
            }
        }
        for (var gq = 0u; gq < P.ng; gq++) {
            let en = eng[gq];
            if (en == 0.0) { continue; }
            if (d >= 0) { S[O_epsg + gq * n + u32(d)] -= en; S[O_eps + u32(d)] -= en; }
            if (r >= 0) { S[O_epsg + gq * n + u32(r)] += en; S[O_eps + u32(r)] += en; }
        }
        if (dir == 0u) { var sg = 1.0; if (adv_u(f) < 0.0) { sg = -1.0; } S[O_mfx + f] += sg * mt; }
        else { var sg = 1.0; if (adv_v(f) < 0.0) { sg = -1.0; } S[O_mfy + f] += sg * mt; }
    }
}
@compute @workgroup_size(64)
fn k_temp_update(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= ncell() || is_solid(c)) { return; }
    // plancher d'énergie par groupe (T_g ≥ T_PW_MIN) : cellule presque vide dont le flux d'énergie sortant dépasse le contenu
    let n = ncell();
    for (var gq = 0u; gq < P.ng; gq++) {
        if (group_mass(gq, c) > 0.0) {
            let emin = group_erel_at(gq, c, T_PW_MIN);
            if (epsg(gq, c) < emin) { S[O_epsg + gq * n + c] = emin; }
        }
    }
    cell_sync(c);
}
// erreur de fermeture héritée Σ m/ρ(p, T) − 1 au début du pas (sous-relaxée dans k_rhs)
@compute @workgroup_size(64)
fn k_err0(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= ncell()) { return; }
    if (is_solid(c) || pinned(c)) { S[O_err0 + c] = 0.0; return; }
    // (corps fixes : Σ m/ρ + α_corps − 1 = Σ m/ρ − place du fluide)
    S[O_err0 + c] = cell_vol_at(c, S[O_prel + c]) - fluid_room(c);
}

// ---------------------------------------------------------------- quantité de mouvement conservative (Rudman)
fn ux_(i: i32, j: i32) -> f32 { return S[O_U + u32(clamp(j, 0, i32(P.ny) - 1)) * (P.nx + 1u) + u32(clamp(i, 0, i32(P.nx)))]; }
fn vy_(i: i32, j: i32) -> f32 { return S[O_V + u32(clamp(j, 0, i32(P.ny))) * P.nx + u32(clamp(i, 0, i32(P.nx) - 1))]; }
fn minmod(a: f32, b: f32) -> f32 { if (a * b <= 0.0) { return 0.0; } if (abs(a) < abs(b)) { return a; } return b; }
fn mnew(c: u32) -> f32 { var s = 0.0; for (var k = 0u; k < P.np; k++) { s += mass(k, c); } return s; }
// masses des volumes de contrôle des faces au début du pas, indices bornés comme ux_, vy_ (miroir de mu_cv, mv_cv)
fn mu_cv(i: i32, j: i32) -> f32 {
    let ic = u32(clamp(i, 0, i32(P.nx))); let jc = u32(clamp(j, 0, i32(P.ny) - 1));
    return 0.5 * (S[O_mtot_old + jc * P.nx + max(ic, 1u) - 1u] + S[O_mtot_old + jc * P.nx + min(ic, P.nx - 1u)]);
}
fn mv_cv(i: i32, j: i32) -> f32 {
    let ic = u32(clamp(i, 0, i32(P.nx) - 1)); let jc = u32(clamp(j, 0, i32(P.ny)));
    return 0.5 * (S[O_mtot_old + (max(jc, 1u) - 1u) * P.nx + ic] + S[O_mtot_old + min(jc, P.ny - 1u) * P.nx + ic]);
}
// pente MC, facteur ½(1 − ξ), ξ = |f|/m (miroir de muscl_carry, AUDIT.md A3), écrit ½ max(m − af, 0)/m avec af = |f| que les
// appelants connaissent par branche. Écrit `min(abs(f) / m, 1.0)` (ou `min(-f / m, 1.0)`), il perdait la valeur absolue (la
// négation) sur le GPU AMD Radeon intégré du développement, pilote 32.0.21030 : facteur ½(1 + |f|/m) pour f < 0 (BUGFIXES.md)
fn muscl_carry(af: f32, m: f32, um: f32, u0: f32, up: f32) -> f32 {
    let w = select(0.0, max(m - af, 0.0) / m, m > 0.0);
    let a = u0 - um; let b = up - u0;
    return u0 + 0.5 * w * minmod(minmod(2.0 * a, 2.0 * b), 0.5 * (a + b));
}
fn carry_ux(f: f32, lo: i32, j: i32) -> f32 {
    if (f >= 0.0) { return muscl_carry(f, mu_cv(lo, j), ux_(lo - 1, j), ux_(lo, j), ux_(lo + 1, j)); }
    return muscl_carry(-f, mu_cv(lo + 1, j), ux_(lo + 2, j), ux_(lo + 1, j), ux_(lo, j));
}
fn carry_uy(f: f32, i: i32, lo: i32) -> f32 {
    if (f >= 0.0) { return muscl_carry(f, mu_cv(i, lo), ux_(i, lo - 1), ux_(i, lo), ux_(i, lo + 1)); }
    return muscl_carry(-f, mu_cv(i, lo + 1), ux_(i, lo + 2), ux_(i, lo + 1), ux_(i, lo));
}
fn carry_vy(f: f32, i: i32, lo: i32) -> f32 {
    if (f >= 0.0) { return muscl_carry(f, mv_cv(i, lo), vy_(i, lo - 1), vy_(i, lo), vy_(i, lo + 1)); }
    return muscl_carry(-f, mv_cv(i, lo + 1), vy_(i, lo + 2), vy_(i, lo + 1), vy_(i, lo));
}
fn carry_vx(f: f32, lo: i32, j: i32) -> f32 {
    if (f >= 0.0) { return muscl_carry(f, mv_cv(lo, j), vy_(lo - 1, j), vy_(lo, j), vy_(lo + 1, j)); }
    return muscl_carry(-f, mv_cv(lo + 1, j), vy_(lo + 2, j), vy_(lo + 1, j), vy_(lo, j));
}
// vitesse tangentielle du fluide qui entre par le côté `side` à travers le bord voisin des mailles a et b (indices le long du côté) :
// pression absolue du fluide d'une entrée supersonique du côté (0 : aucune ; miroir de inlet_pressure)
fn inlet_p_abs(side: u32) -> f32 {
    let ib = T_INL + side * 8u;
    var bc = P.bc_l; if (side == 1u) { bc = P.bc_r; } else if (side == 2u) { bc = P.bc_b; } else if (side == 3u) { bc = P.bc_t; }
    if (T[ib] > 0.5 && bc == 0u && T[ib + 6u] < 0.5) { return T[ib + 7u]; }
    return 0.0;
}
// celle de l'entrée de bord (rampe `offset_factor`), 0 pour l'ambiant d'un bord ouvert (miroir de advect_momentum, AUDIT.md A2)
fn offset_f(x: u32, size: u32, off: f32) -> f32 {
    if (off < 0.5) { return 1.0; }
    if (size <= 2u || off >= f32(size)) { return 0.0; }
    return clamp(f32(min(x, size - 1u - x)) / off, 0.0, 1.0);
}
fn inlet_tang(side: u32, a: u32, b: u32, size: u32) -> f32 {
    let ib = T_INL + side * 8u;
    var bc = P.bc_l; if (side == 1u) { bc = P.bc_r; } else if (side == 2u) { bc = P.bc_b; } else if (side == 3u) { bc = P.bc_t; }
    if (T[ib] > 0.5 && bc == 0u) { return 0.5 * T[ib + 4u] * (offset_f(a, size, T[ib + 5u]) + offset_f(b, size, T[ib + 5u])); }
    return 0.0;
}
// Faces FIXES (face d'un mur du domaine, face d'un solide ; miroir de la passe des faces fixes d'advect_momentum) : l'énergie
// cinétique ½ F c² que leurs voisines transportées leur envoient à travers le bord commun de leurs volumes de contrôle (au centre
// d'une maille) s'y arrête ; elle est rendue en chaleur à la face fixe. Chaque face fixe recalcule le flux et la valeur transportée
// de ses voisines (comme elles), sans écrire chez elles.
fn solid_uf(i: i32, j: i32) -> bool {
    return (i > 0 && is_solid(cidx(u32(i - 1), u32(j)))) || (i < i32(P.nx) && is_solid(cidx(u32(i), u32(j))));
}
fn solid_vf(i: i32, j: i32) -> bool {
    return (j > 0 && is_solid(cidx(u32(i), u32(j - 1)))) || (j < i32(P.ny) && is_solid(cidx(u32(i), u32(j))));
}
// face u (i, j) transportée : intérieure, sans maille solide ; ni maille épinglée (puits, émetteur) ni évent, dont le fluide part
// avec son énergie cinétique
fn quiet_c(c: u32) -> bool { return !pinned(c) && !is_vent(c); }
fn moved_u(i: i32, j: i32) -> bool { return i >= 1 && i < i32(P.nx) && j >= 0 && j < i32(P.ny) && !solid_uf(i, j); }
fn moved_v(i: i32, j: i32) -> bool { return j >= 1 && j < i32(P.ny) && i >= 0 && i < i32(P.nx) && !solid_vf(i, j); }
fn heats_u(i: i32, j: i32) -> bool {
    return moved_u(i, j) && quiet_c(cidx(u32(i - 1), u32(j))) && quiet_c(cidx(u32(i), u32(j)));
}
fn heats_v(i: i32, j: i32) -> bool {
    return moved_v(i, j) && quiet_c(cidx(u32(i), u32(j - 1))) && quiet_c(cidx(u32(i), u32(j)));
}
// côté du domaine fermé (mur, sans entrée de bord)
fn wall_side(side: u32) -> bool {
    var bc = P.bc_l; if (side == 1u) { bc = P.bc_r; } else if (side == 2u) { bc = P.bc_b; } else if (side == 3u) { bc = P.bc_t; }
    return bc == 0u && T[T_INL + side * 8u] < 0.5;
}
fn fixed_heat_u(i: i32, j: i32) -> f32 {
    let W = i32(P.nx) + 1;
    let nxi = i32(P.nx);
    var dk = 0.0;
    let solid = i >= 1 && i < nxi && solid_uf(i, j);
    if ((i == 0 && wall_side(0u)) || solid) {
        if (heats_u(i + 1, j)) {
            let fl = 0.5 * (S[O_mfx + u32(j * W + i)] + S[O_mfx + u32(j * W + i + 1)]);
            let cl = carry_ux(fl, i, j);
            dk += -0.5 * fl * cl * cl;
        }
    }
    if ((i == nxi && wall_side(1u)) || solid) {
        if (heats_u(i - 1, j)) {
            let fr = 0.5 * (S[O_mfx + u32(j * W + i - 1)] + S[O_mfx + u32(j * W + i)]);
            let cr = carry_ux(fr, i - 1, j);
            dk += 0.5 * fr * cr * cr;
        }
    }
    if (solid) {
        if (heats_u(i, j + 1)) {
            let fb = 0.5 * (S[O_mfy + u32((j + 1) * nxi + i - 1)] + S[O_mfy + u32((j + 1) * nxi + i)]);
            let cb = carry_uy(fb, i, j);
            dk += -0.5 * fb * cb * cb;
        }
        if (heats_u(i, j - 1)) {
            let ft = 0.5 * (S[O_mfy + u32(j * nxi + i - 1)] + S[O_mfy + u32(j * nxi + i)]);
            let ct = carry_uy(ft, i, j - 1);
            dk += 0.5 * ft * ct * ct;
        }
    }
    return dk;
}
fn fixed_heat_v(i: i32, j: i32) -> f32 {
    let W = i32(P.nx) + 1;
    let nxi = i32(P.nx); let nyi = i32(P.ny);
    var dk = 0.0;
    let solid = j >= 1 && j < nyi && solid_vf(i, j);
    if ((j == 0 && wall_side(2u)) || solid) {
        if (heats_v(i, j + 1)) {
            let fb = 0.5 * (S[O_mfy + u32(j * nxi + i)] + S[O_mfy + u32((j + 1) * nxi + i)]);
            let cb = carry_vy(fb, i, j);
            dk += -0.5 * fb * cb * cb;
        }
    }
    if ((j == nyi && wall_side(3u)) || solid) {
        if (heats_v(i, j - 1)) {
            let ft = 0.5 * (S[O_mfy + u32((j - 1) * nxi + i)] + S[O_mfy + u32(j * nxi + i)]);
            let ct = carry_vy(ft, i, j - 1);
            dk += 0.5 * ft * ct * ct;
        }
    }
    if (solid) {
        if (heats_v(i + 1, j)) {
            let fl = 0.5 * (S[O_mfx + u32(j * W + i + 1)] + S[O_mfx + u32((j - 1) * W + i + 1)]);
            let cl = carry_vx(fl, i, j);
            dk += -0.5 * fl * cl * cl;
        }
        if (heats_v(i - 1, j)) {
            let fr = 0.5 * (S[O_mfx + u32(j * W + i)] + S[O_mfx + u32((j - 1) * W + i)]);
            let cr = carry_vx(fr, i - 1, j);
            dk += 0.5 * fr * cr * cr;
        }
    }
    return dk;
}
@compute @workgroup_size(64)
fn k_mom(@builtin(global_invocation_id) g: vec3<u32>) {
    let f = g.x;
    let W = P.nx + 1u;
    if (f < nfu()) {
        let i = f % (P.nx + 1u); let j = f / (P.nx + 1u);
        var out = S[O_U + f];
        var dk = 0.0;
        if (i >= 1u && i < P.nx) {
            let a = cidx(i - 1u, j); let b = cidx(i, j);
            // (face entre un évent et une maille qui n'en est pas un : pas d'advection, comme au bord ouvert ; miroir de keep_vent_faces.
            // Une réserve d'émetteur, vent_on = 2, est advectée comme sur le CPU : sans advection, son fluide sortait avec ½ w² en plus
            // de l'enthalpie d'arrêt, et une boîte emplie à 1.5 bar recevait 8.6 % d'énergie de trop. Les flux de la face d'un évent
            // sont calculés quand même : l'énergie cinétique qu'ils emportent entre dans D, miroir de kept_faces_kinetic)
            if (!is_solid(a) && !is_solid(b)) {
                let ii = i32(i); let jj = i32(j);
                let rho_old = 0.5 * (S[O_mtot_old + a] + S[O_mtot_old + b]);
                let rho_new = 0.5 * (mnew(a) + mnew(b));
                let fr = 0.5 * (S[O_mfx + j * W + i] + S[O_mfx + j * W + i + 1u]);
                let fl = 0.5 * (S[O_mfx + j * W + i - 1u] + S[O_mfx + j * W + i]);
                let fb = 0.5 * (S[O_mfy + j * P.nx + i - 1u] + S[O_mfy + j * P.nx + i]);
                let ft = 0.5 * (S[O_mfy + (j + 1u) * P.nx + i - 1u] + S[O_mfy + (j + 1u) * P.nx + i]);
                let cr = carry_ux(fr, ii, jj); let cl = carry_ux(fl, ii - 1, jj);
                // bords du domaine : flux décentré (sortie : la face elle-même ; entrée : vitesse tangentielle du dehors)
                let uf = S[O_U + f];
                var ct = uf; var cb = uf;
                if (j + 1u < P.ny) { ct = carry_uy(ft, ii, jj); } else if (ft <= 0.0) { ct = inlet_tang(3u, i - 1u, i, P.nx); }
                if (j > 0u) { cb = carry_uy(fb, ii, jj - 1); } else if (fb >= 0.0) { cb = inlet_tang(2u, i - 1u, i, P.nx); }
                let q = rho_old * uf - (fr * cr - fl * cl) - (ft * ct - fb * cb);
                var lo = min(min(min(min(ux_(ii, jj), ux_(ii - 1, jj)), ux_(ii + 1, jj)), ux_(ii, jj - 1)), ux_(ii, jj + 1));
                var hi = max(max(max(max(ux_(ii, jj), ux_(ii - 1, jj)), ux_(ii + 1, jj)), ux_(ii, jj - 1)), ux_(ii, jj + 1));
                if (j + 1u == P.ny && ft < 0.0) { lo = min(lo, ct); hi = max(hi, ct); }
                if (j == 0u && fb > 0.0) { lo = min(lo, cb); hi = max(hi, cb); }
                if (rho_new > 1e-8 && is_vent(a) == is_vent(b)) { out = clamp(q / rho_new, lo, hi); }
                // dissipation du transport D = ½ ρ_n u_n² − ½ Σ F c² − ½ ρ_{n+1} u_{n+1}² (miroir de advect_momentum)
                dk = 0.5 * (rho_old * uf * uf - ((fr * cr * cr - fl * cl * cl) + (ft * ct * ct - fb * cb * cb)) - rho_new * out * out);
            }
        }
        if (!moved_u(i32(i), i32(j))) { dk = fixed_heat_u(i32(i), i32(j)); }
        S[O_Us + f] = out + S[O_Fx + f];
        // (corps en mouvement : la vitesse transportée est celle du mélange avec les corps, sa dissipation n'est pas comptée ; miroir
        // de step_raw)
        if (has(F_KH) && !has(F_MOVING)) { S[O_kh_u + f] += dk; }
    }
    if (f < nfv()) {
        let i = f % P.nx; let j = f / P.nx;
        var out = S[O_V + f];
        var dk = 0.0;
        if (j >= 1u && j < P.ny) {
            let a = cidx(i, j - 1u); let b = cidx(i, j);
            if (!is_solid(a) && !is_solid(b)) {
                let ii = i32(i); let jj = i32(j);
                let rho_old = 0.5 * (S[O_mtot_old + a] + S[O_mtot_old + b]);
                let rho_new = 0.5 * (mnew(a) + mnew(b));
                let ft = 0.5 * (S[O_mfy + j * P.nx + i] + S[O_mfy + (j + 1u) * P.nx + i]);
                let fb = 0.5 * (S[O_mfy + (j - 1u) * P.nx + i] + S[O_mfy + j * P.nx + i]);
                let fr = 0.5 * (S[O_mfx + j * W + i + 1u] + S[O_mfx + (j - 1u) * W + i + 1u]);
                let fl = 0.5 * (S[O_mfx + j * W + i] + S[O_mfx + (j - 1u) * W + i]);
                let ct = carry_vy(ft, ii, jj); let cb = carry_vy(fb, ii, jj - 1);
                let vf = S[O_V + f];
                var cr = vf; var cl = vf;
                if (i + 1u < P.nx) { cr = carry_vx(fr, ii, jj); } else if (fr <= 0.0) { cr = inlet_tang(1u, j - 1u, j, P.ny); }
                if (i > 0u) { cl = carry_vx(fl, ii - 1, jj); } else if (fl >= 0.0) { cl = inlet_tang(0u, j - 1u, j, P.ny); }
                let q = rho_old * vf - (ft * ct - fb * cb) - (fr * cr - fl * cl);
                var lo = min(min(min(min(vy_(ii, jj), vy_(ii, jj - 1)), vy_(ii, jj + 1)), vy_(ii - 1, jj)), vy_(ii + 1, jj));
                var hi = max(max(max(max(vy_(ii, jj), vy_(ii, jj - 1)), vy_(ii, jj + 1)), vy_(ii - 1, jj)), vy_(ii + 1, jj));
                if (i + 1u == P.nx && fr < 0.0) { lo = min(lo, cr); hi = max(hi, cr); }
                if (i == 0u && fl > 0.0) { lo = min(lo, cl); hi = max(hi, cl); }
                if (rho_new > 1e-8 && is_vent(a) == is_vent(b)) { out = clamp(q / rho_new, lo, hi); }
                dk = 0.5 * (rho_old * vf * vf - ((ft * ct * ct - fb * cb * cb) + (fr * cr * cr - fl * cl * cl)) - rho_new * out * out);
            }
        }
        if (!moved_v(i32(i), i32(j))) { dk = fixed_heat_v(i32(i), i32(j)); }
        S[O_Vs + f] = out + S[O_Fy + f];
        if (has(F_KH) && !has(F_MOVING)) { S[O_kh_v + f] += dk; }
    }
}

// ---------------------------------------------------------------- énergie cinétique du schéma (miroir de mp_kinetic.rs)
// chaleur de chaque face (J/m³, signée) accumulée pendant le pas dans kh_u / kh_v, rendue à la fin (k_kh_pool, k_kh_apply)
fn kh_ok(c: u32) -> bool { return !is_solid(c) && !pinned(c); }
fn kh_src(c: u32) -> bool { return is_source(c) && !is_solid(c); }
@compute @workgroup_size(64)
fn k_kh_zero(@builtin(global_invocation_id) g: vec3<u32>) {
    let f = g.x;
    if (f < nfu()) { S[O_kh_u + f] = 0.0; }
    if (f < nfv()) { S[O_kh_v + f] = 0.0; }
}
// masse volumique de chaque maille avant une remise à zéro des mailles épinglées
@compute @workgroup_size(64)
fn k_kh_rho(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= ncell()) { return; }
    S[O_kh_r0 + c] = mnew(c);
}
// masses volumiques avant les forces et après le transport des masses (travail d'écoulement des sources, `flow_work`)
@compute @workgroup_size(64)
fn k_kh_f0(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= ncell()) { return; }
    S[O_kh_f0 + c] = mnew(c);
}
@compute @workgroup_size(64)
fn k_kh_f1(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= ncell()) { return; }
    S[O_kh_f1 + c] = mnew(c);
}
// énergie cinétique créée par la remise à zéro des sources, ½ Δρ_f u², prise à la face (miroir de refill_kinetic) : vitesse du
// début du pas (k_kh_refill_n) ou transportée (k_kh_refill_s, après k_kh_ua)
fn kh_drf(a: u32, b: u32, has_a: bool, has_b: bool) -> f32 {
    let da = select(0.0, mnew(a) - S[O_kh_r0 + a], has_a);
    let db = select(0.0, mnew(b) - S[O_kh_r0 + b], has_b);
    return select(da + db, 0.5 * (da + db), has_a && has_b);
}
fn kh_refill(f: u32, pred: bool) {
    if (f < nfu()) {
        let i = f % (P.nx + 1u); let j = f / (P.nx + 1u);
        let ha = i > 0u; let hb = i < P.nx;
        let a = select(0u, cidx(i - 1u, j), ha); let b = select(0u, cidx(min(i, P.nx - 1u), j), hb);
        if ((ha && kh_src(a)) || (hb && kh_src(b))) {
            let u = select(S[O_U + f], S[O_kh_ua + f], pred);
            S[O_kh_u + f] -= 0.5 * kh_drf(a, b, ha, hb) * u * u;
        }
    }
    if (f < nfv()) {
        let i = f % P.nx; let j = f / P.nx;
        let ha = j > 0u; let hb = j < P.ny;
        let a = select(0u, cidx(i, j - 1u), ha); let b = select(0u, cidx(i, min(j, P.ny - 1u)), hb);
        if ((ha && kh_src(a)) || (hb && kh_src(b))) {
            let v = select(S[O_V + f], S[O_kh_va + f], pred);
            S[O_kh_v + f] -= 0.5 * kh_drf(a, b, ha, hb) * v * v;
        }
    }
}
@compute @workgroup_size(64)
fn k_kh_refill_n(@builtin(global_invocation_id) g: vec3<u32>) { kh_refill(g.x, false); }
@compute @workgroup_size(64)
fn k_kh_refill_s(@builtin(global_invocation_id) g: vec3<u32>) { kh_refill(g.x, true); }
// vitesse transportée, avant les forces (u_a = Us − Fx, juste après le transport : k_mom ou semi-lagrangien)
@compute @workgroup_size(64)
fn k_kh_ua(@builtin(global_invocation_id) g: vec3<u32>) {
    let f = g.x;
    if (f < nfu()) { S[O_kh_ua + f] = S[O_Us + f] - S[O_Fx + f]; }
    if (f < nfv()) { S[O_kh_va + f] = S[O_Vs + f] - S[O_Fy + f]; }
}
// dissipation des forces et de la projection, ½ ρ_f (u_{n+1} − u_a)² (miroir de projection_dissipation) ; faces bordées par une maille
// où entre un corps exclues : leur vitesse y est imposée, le changement n'est pas une dissipation du schéma
@compute @workgroup_size(64)
fn k_kh_proj(@builtin(global_invocation_id) g: vec3<u32>) {
    let f = g.x;
    if (f < nfu()) {
        let i = f % (P.nx + 1u); let j = f / (P.nx + 1u);
        let a = cidx(select(i, i - 1u, i > 0u), j); let b = cidx(min(i, P.nx - 1u), j);
        let rf = select(select(S[O_rho_mix + a], S[O_rho_mix + b], i == 0u), 0.5 * (S[O_rho_mix + a] + S[O_rho_mix + b]), i > 0u && i < P.nx);
        let du = S[O_U + f] - S[O_kh_ua + f];
        if (!body_in(a) && !body_in(b)) { S[O_kh_u + f] += 0.5 * rf * du * du; }
    }
    if (f < nfv()) {
        let i = f % P.nx; let j = f / P.nx;
        let a = cidx(i, select(j, j - 1u, j > 0u)); let b = cidx(i, min(j, P.ny - 1u));
        let rf = select(select(S[O_rho_mix + a], S[O_rho_mix + b], j == 0u), 0.5 * (S[O_rho_mix + a] + S[O_rho_mix + b]), j > 0u && j < P.ny);
        let dv = S[O_V + f] - S[O_kh_va + f];
        if (!body_in(a) && !body_in(b)) { S[O_kh_v + f] += 0.5 * rf * dv * dv; }
    }
}
// les quatre faces d'une maille (gauche, droite, bas, haut) : chaleur, voisine (existe ?), débit sortant vers elle
fn kh_face_q(c: u32, s: u32) -> f32 {
    let i = c % P.nx; let j = c / P.nx;
    if (s == 0u) { return S[O_kh_u + uidx(i, j)]; }
    if (s == 1u) { return S[O_kh_u + uidx(i + 1u, j)]; }
    if (s == 2u) { return S[O_kh_v + vidx(i, j)]; }
    return S[O_kh_v + vidx(i, j + 1u)];
}
fn kh_has_nb(c: u32, s: u32) -> bool {
    let i = c % P.nx; let j = c / P.nx;
    return select(select(select(j + 1u < P.ny, j > 0u, s == 2u), i + 1u < P.nx, s == 1u), i > 0u, s == 0u);
}
fn kh_nb(c: u32, s: u32) -> u32 {
    return select(select(select(c + P.nx, c - P.nx, s == 2u), c + 1u, s == 1u), c - 1u, s == 0u);
}
fn kh_out(c: u32, s: u32) -> f32 {
    let i = c % P.nx; let j = c / P.nx;
    if (s == 0u) { return -S[O_U + uidx(i, j)]; }
    if (s == 1u) { return S[O_U + uidx(i + 1u, j)]; }
    if (s == 2u) { return -S[O_V + vidx(i, j)]; }
    return S[O_V + vidx(i, j + 1u)];
}
// réserve d'une maille épinglée : faces dont l'autre côté n'est pas une maille du domaine (moitié pour une face entre deux mailles
// épinglées), travail d'écoulement d'une source au volume réellement sorti, p_R (Δm/ρ_R − dt ∇·u_{n+1}) (miroir de
// kinetic_cell_heat, flow_work) ; écrite dans kh_pool
@compute @workgroup_size(64)
fn k_kh_pool(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= ncell()) { return; }
    var pool = 0.0;
    if (pinned(c) && !is_solid(c)) {
        for (var s = 0u; s < 4u; s++) {
            let q = kh_face_q(c, s);
            if (!kh_has_nb(c, s)) { pool += q; continue; }
            let d = kh_nb(c, s);
            if (kh_ok(d)) { continue; }
            pool += select(q, 0.5 * q, pinned(d) && !is_solid(d));
        }
        let r0 = S[O_kh_f0 + c];
        if (has(F_EXTRAS) && kh_src(c) && r0 > 0.0) {
            let i = c % P.nx; let j = c / P.nx;
            let div = (S[O_U + uidx(i + 1u, j)] - S[O_U + uidx(i, j)] + S[O_V + vidx(i, j + 1u)] - S[O_V + vidx(i, j)]) / P.dx;
            pool += max(S[O_prel + c] + p0(), 0.0) * ((r0 - S[O_kh_f1 + c]) / r0 - dtv() * div);
        }
    }
    S[O_kh_pool + c] = pool;
}
// chaleur rendue à une maille du domaine : ses faces au prorata des masses (toute la chaleur si l'autre côté n'est pas du domaine),
// la part des réserves des mailles épinglées voisines au prorata du débit qui sort vers elle ; puis aux groupes au prorata des
// capacités, une perte bornée à la moitié de Σ C T, en sommation compensée (reste dans hcarry, comme k_vheat_apply)
@compute @workgroup_size(64)
fn k_kh_apply(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= ncell() || !kh_ok(c)) { return; }
    let rc = max(mnew(c), 0.0);
    var h = 0.0;
    for (var s = 0u; s < 4u; s++) {
        let q = kh_face_q(c, s);
        var w = 1.0;
        if (kh_has_nb(c, s)) {
            let d = kh_nb(c, s);
            if (kh_ok(d)) {
                let rd = max(mnew(d), 0.0);
                w = select(0.5, rc / (rc + rd), rc + rd > 0.0);
            } else if (pinned(d) && !is_solid(d)) {
                let pd = S[O_kh_pool + d];
                if (pd != 0.0) {
                    // part de c dans la réserve de d : débit sortant de d vers c, sur celui vers toutes ses voisines du domaine
                    var ws = 0.0; var cnt = 0.0; var mine = 0.0;
                    for (var t = 0u; t < 4u; t++) {
                        if (!kh_has_nb(d, t)) { continue; }
                        let e = kh_nb(d, t);
                        if (!kh_ok(e)) { continue; }
                        let o = max(kh_out(d, t), 0.0);
                        ws += o; cnt += 1.0;
                        if (e == c) { mine = o; }
                    }
                    h += pd * select(1.0 / max(cnt, 1.0), mine / ws, ws > 0.0);
                }
            }
        }
        h += w * q;
    }
    let qt = h + S[O_hcarry + c];
    S[O_hcarry + c] = 0.0;
    if (qt == 0.0) { return; }
    var ctot = 0.0; var ct = 0.0;
    for (var gq = 0u; gq < P.ng; gq++) {
        if (group_mass(gq, c) > 0.0) {
            let t = max(tgrp(gq, c), 1.0);
            let cap = group_cap_at(gq, c, t);
            ctot += cap; ct += cap * t;
        }
    }
    if (!(ctot > 0.0)) { S[O_hcarry + c] = qt; return; }
    let q = max(qt, -0.5 * ct);
    var err = 0.0;
    for (var gq = 0u; gq < P.ng; gq++) {
        if (group_mass(gq, c) > 0.0) {
            let t = max(tgrp(gq, c), 1.0);
            err += epsg_add(gq, c, q * group_cap_at(gq, c, t) / ctot);
        }
    }
    S[O_hcarry + c] = err;
    cell_sync(c);
}

// ---------------------------------------------------------------- pression : Newton + MG-PCG
fn psat_q(q: u32, t_in: f32) -> f32 {
    let b = T_PC + q * PC_STRIDE;
    let lref = T[b + 2u]; let tref = T[b + 3u]; let pref = T[b + 4u]; let rv = T[b + 5u]; let dcp = T[b + 6u];
    let t = clamp(t_in, 200.0, 640.0);
    let a = (lref - dcp * tref) / rv;
    return pref * exp(a * (1.0 / tref - 1.0 / t) + dcp / rv * log(t / tref));
}
@compute @workgroup_size(64)
fn k_save_p(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x; let n = ncell();
    if (c >= n) { return; }
    let p0 = S[O_prel + c];
    S[O_p_start + c] = p0;
    for (var gq = 0u; gq < P.ng; gq++) { S[O_tst + gq * n + c] = tgrp(gq, c); }
    S[O_chi + c] = thermal_coupling(c, dtv());
    S[O_clamped + c] = 0.0;
    // plancher : P_FLOOR ou p_sat d'un liquide présent (cavité discrète), à la température de ce liquide
    var fl = P_FLOOR;
    if (has(F_PC) && !is_solid(c)) {
        for (var q = 0u; q < P.npc; q++) {
            let liq = u32(T[T_PC + q * PC_STRIDE]);
            if (alpha(liq, c) > 1e-3) { fl = max(fl, min(psat_q(q, ptemp(liq, c)), 0.95 * max(p0 + p0(), P_FLOOR))); }
        }
    }
    S[O_floor + c] = fl - p0();
}
// Volume V et κ_eff à la pression relative pr, groupe g à la température t[g], couplage χ (miroir de cell_closure_g) ; gam[g] =
// dT_g/dp = p ΣVκ_T / (C + p ΣVβ) (réponse adiabatique cohérente avec e = e(T), AUDIT.md C5), wpw[g] = C_g gam[g], part du groupe
// dans le travail de pression
fn closure_g(c: u32, pr: f32, t: ptr<function, array<f32, NPMAX>>, chi_in: f32, gam: ptr<function, array<f32, NPMAX>>, wpw: ptr<function, array<f32, NPMAX>>) -> vec2<f32> {
    var v = 0.0; var kt = 0.0; var own = 0.0; var vb_all = 0.0; var mc_all = 0.0;
    var mcg: array<f32, NPMAX>; var gog: array<f32, NPMAX>;
    let pw = max(pr + p0(), 1.0);
    for (var g = 0u; g < P.ng; g++) {
        let tg = (*t)[g];
        var vb = 0.0; var kv = 0.0; var mc = 0.0;
        // borne uniforme (P.np) et appartenance testée, sans « continue » (lavapipe)
        for (var k = 0u; k < P.np; k++) {
            let m = mass(k, c);
            if (group_k(k) == g && m > 0.0) {
                let vk = m / rho_k(k, pr, tg);
                v += vk; kv += vk * kappa_k(k, pr); vb += vk * beta_k(k, tg); mc += m * max(cet_k(k, tg), 1.0);
            }
        }
        var go = 0.0; if (mc > 0.0) { go = pw * kv / max(mc + pw * vb, 0.5 * mc); }
        mcg[g] = mc; gog[g] = go;
        own += vb * go;
        kt += kv; vb_all += vb; mc_all += mc;
    }
    let chi = clamp(chi_in, 0.0, 1.0);
    var gm = 0.0;
    if (mc_all > 0.0) { gm = pw * kt / max(mc_all + pw * vb_all, 0.5 * mc_all); }
    let mix = gm * vb_all;
    for (var g = 0u; g < P.ng; g++) {
        (*gam)[g] = chi * gm + (1.0 - chi) * gog[g];
        (*wpw)[g] = max(mcg[g] * (*gam)[g], 0.0);
    }
    return vec2<f32>(v, kt - (chi * mix + (1.0 - chi) * own));
}
fn newton_done() -> bool { return D[D_NEWTON_DONE] > 0.5; }
@compute @workgroup_size(64)
fn k_closure(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= ncell() || newton_done()) { return; }
    if (is_solid(c)) { S[O_vol + c] = 1.0; S[O_kappa + c] = 1e-30; return; }
    // (maille épinglée ou entièrement couverte par un corps : δp = 0, miroir de solve_pressure)
    if (pinned(c) || body_trace(c)) { S[O_vol + c] = fluid_room(c); S[O_kappa + c] = 1.0; return; }
    let n = ncell();
    var ts: array<f32, NPMAX>; var gam: array<f32, NPMAX>; var wp: array<f32, NPMAX>;
    for (var gq = 0u; gq < P.ng; gq++) { ts[gq] = S[O_tst + gq * n + c]; }
    let chi = S[O_chi + c];
    _ = closure_g(c, S[O_p_start + c], &ts, chi, &gam, &wp);
    var tk: array<f32, NPMAX>;
    for (var gq = 0u; gq < P.ng; gq++) {
        tk[gq] = ts[gq] + gam[gq] * (S[O_prel + c] - S[O_p_start + c]);
        S[O_tk + gq * n + c] = tk[gq];
    }
    let cl = closure_g(c, S[O_prel + c], &tk, chi, &gam, &wp);
    S[O_vol + c] = cl.x;
    S[O_kappa + c] = max(cl.y, 1e-30);
}
// pression (relative) qui pousse le mélange : p + σ' (lits perméables : fluide des pores + contacts ; σ' = 0 ailleurs)
fn ptot(c: u32) -> f32 { return S[O_prel + c] + S[O_sig + c]; }
// pression (relative) imposée à une face de bord ouvert de centre (x, y) : celle du bord plus le poids de la colonne d'ambiant
// (compressible, au second ordre) depuis le coin le plus haut du domaine (miroir de open_face_pressure)
fn open_p(pb: f32, rho: f32, drho: f32, x: f32, y: f32) -> f32 {
    let xr = select(0.0, f32(P.nx) * P.dx, P.gx < 0.0);
    let yr = select(0.0, f32(P.ny) * P.dx, P.gy < 0.0);
    let phi = P.gx * (x - xr) + P.gy * (y - yr);
    let half = select(0.0, 0.125 * rho * drho * (P.gx * P.gx + P.gy * P.gy) * P.dx * P.dx, phi > 0.0);
    return pb + rho * phi * (1.0 + 0.5 * drho * phi) + half;
}
// pression d'une face de bord ouvert où le fluide du dehors ENTRE à v_in (> 0, vitesse de la face au début du pas) : sa pression
// totale est celle du dehors (miroir de `face_velocities`)
fn open_in(pb: f32, rho: f32, v_in: f32) -> f32 { let w = max(v_in, 0.0); return pb - 0.5 * rho * w * w; }
// … où il SORT à w (vitesse prédite de la face) alors que le centre de la maille sort à wc (moyenne prédite de ses deux faces) :
// Bernoulli depuis le centre, quand le jet accélère vers le bord (miroir de `face_velocities`)
fn open_out(pb: f32, rho: f32, w: f32, wc: f32) -> f32 { let a = max(w, 0.0); let b = max(wc, 0.0); return pb + 0.5 * rho * max(a * a - b * b, 0.0); }
fn face_u(f: u32) -> f32 {
    if (S[O_pfu_on + f] > 0.5) { return S[O_pfu + f]; }
    let i = f % (P.nx + 1u); let j = f / (P.nx + 1u);
    let us = S[O_Us + f];
    if (i > 0u && i < P.nx) {
        let a = cidx(i - 1u, j); let b = cidx(i, j);
        if (is_solid(a) || is_solid(b)) { return 0.0; }
        return body_blend(open_u(i, j), us - dtv() / frho_x(i, j) * (ptot(b) - ptot(a)) / P.dx, body_vu(f));
    }
    if (i == 0u) {
        let b = cidx(0u, j);
        if (P.bc_l == 1u && !is_solid(b)) {
            let pb = open_in(open_p(pb_rel(P.pb_l, P.pblo_l), P.rho_l, P.drho_l, 0.0, (f32(j) + 0.5) * P.dx), P.rho_l, S[O_U + f]);
            let po = open_out(pb, S[O_rho_mix + b], -us, -0.5 * (us + S[O_Us + f + 1u]));
            return body_blend(open_u(0u, j), us - dtv() / S[O_rho_mix + b] * (ptot(b) - po) / (0.5 * P.dx), body_vu(f));
        }
        return 0.0;
    }
    let a = cidx(P.nx - 1u, j);
    if (P.bc_r == 1u && !is_solid(a)) {
        let pb = open_in(open_p(pb_rel(P.pb_r, P.pblo_r), P.rho_r, P.drho_r, f32(P.nx) * P.dx, (f32(j) + 0.5) * P.dx), P.rho_r, -S[O_U + f]);
        let po = open_out(pb, S[O_rho_mix + a], us, 0.5 * (us + S[O_Us + f - 1u]));
        return body_blend(open_u(P.nx, j), us - dtv() / S[O_rho_mix + a] * (po - ptot(a)) / (0.5 * P.dx), body_vu(f));
    }
    return 0.0;
}
fn face_v(f: u32) -> f32 {
    if (S[O_pfv_on + f] > 0.5) { return S[O_pfv + f]; }
    let i = f % P.nx; let j = f / P.nx;
    let vs = S[O_Vs + f];
    if (j > 0u && j < P.ny) {
        let a = cidx(i, j - 1u); let b = cidx(i, j);
        if (is_solid(a) || is_solid(b)) { return 0.0; }
        return body_blend(open_v(i, j), vs - dtv() / frho_y(i, j) * (ptot(b) - ptot(a)) / P.dx, body_vv(f));
    }
    if (j == 0u) {
        let b = cidx(i, 0u);
        if (P.bc_b == 1u && !is_solid(b)) {
            let pb = open_in(open_p(pb_rel(P.pb_b, P.pblo_b), P.rho_b, P.drho_b, (f32(i) + 0.5) * P.dx, 0.0), P.rho_b, S[O_V + f]);
            let po = open_out(pb, S[O_rho_mix + b], -vs, -0.5 * (vs + S[O_Vs + f + P.nx]));
            return body_blend(open_v(i, 0u), vs - dtv() / S[O_rho_mix + b] * (ptot(b) - po) / (0.5 * P.dx), body_vv(f));
        }
        return 0.0;
    }
    let a = cidx(i, P.ny - 1u);
    if (P.bc_t == 1u && !is_solid(a)) {
        let pb = open_in(open_p(pb_rel(P.pb_t, P.pblo_t), P.rho_t, P.drho_t, (f32(i) + 0.5) * P.dx, f32(P.ny) * P.dx), P.rho_t, -S[O_V + f]);
        let po = open_out(pb, S[O_rho_mix + a], vs, 0.5 * (vs + S[O_Vs + f - P.nx]));
        return body_blend(open_v(i, P.ny), vs - dtv() / S[O_rho_mix + a] * (po - ptot(a)) / (0.5 * P.dx), body_vv(f));
    }
    return 0.0;
}
@compute @workgroup_size(64)
fn k_face_tmp(@builtin(global_invocation_id) g: vec3<u32>) {
    let f = g.x;
    if (newton_done()) { return; }
    if (f < nfu()) { S[O_Fx + f] = face_u(f); }
    if (f < nfv()) { S[O_Fy + f] = face_v(f); }
}
@compute @workgroup_size(64)
fn k_face_final(@builtin(global_invocation_id) g: vec3<u32>) {
    let f = g.x;
    if (f < nfu()) { S[O_U + f] = face_u(f); }
    if (f < nfv()) { S[O_V + f] = face_v(f); }
}
@compute @workgroup_size(64)
fn k_rhs(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= ncell() || newton_done()) { return; }
    if (is_solid(c) || pinned(c) || body_trace(c)) { S[O_rhs + c] = 0.0; return; }
    let i = c % P.nx; let j = c / P.nx;
    var dn = (S[O_Fx + uidx(i + 1u, j)] - S[O_Fx + uidx(i, j)] + S[O_Fy + vidx(i, j + 1u)] - S[O_Fy + vidx(i, j)]) / P.dx;
    var d0 = (S[O_Un + uidx(i + 1u, j)] - S[O_Un + uidx(i, j)] + S[O_Vn + vidx(i, j + 1u)] - S[O_Vn + vidx(i, j)]) / P.dx;
    // percolation : flux de Darcy à la pression courante, et celui qui a servi au transport de ce pas (miroir de solve_pressure)
    if (perc_on()) { dn += darcy_div_now(i, j); d0 += darcy_div_old(i, j); }
    // corps en mouvement (miroir de step_raw et solve_pressure) : la vitesse qui a transporté les masses est le débit relatif u − A V
    // plus le fluide porté par les corps (O_atu, O_bcu) ; la place qu'ils rendront au fluide par seconde compte avec la divergence de
    // fin de pas (O_brate, `body_room_rate`), celle qu'ils ont prise sans que les faces la voient passer avec l'erreur héritée
    var er0 = S[O_err0 + c];
    if (has(F_MOVING)) {
        d0 += (S[O_bcu + uidx(i + 1u, j)] - S[O_atu + uidx(i + 1u, j)] - S[O_bcu + uidx(i, j)] + S[O_atu + uidx(i, j)]
            + S[O_bcv + vidx(i, j + 1u)] - S[O_atv + vidx(i, j + 1u)] - S[O_bcv + vidx(i, j)] + S[O_atv + vidx(i, j)]) / P.dx;
        dn += S[O_brate + c];
        er0 += S[O_bunseen + c];
    }
    // part corrigée de l'erreur héritée (miroir de mp_pressure::closure_correction)
    var ag = 0.0;
    for (var k = 0u; k < P.np; k++) { if (is_gas(k)) { ag += alpha(k, c); } }
    ag = clamp(ag, 0.0, 1.0);
    // erreur qui restera après l'advection du pas (miroir de solve_pressure : f = err0 − dt·∇·u^n)
    let e0 = er0 - dtv() * d0;
    let r = clamp(P.closure_relax, 0.0, 1.0);
    let small = 0.1 * P.closure_small_scale;   // mp_pressure::CLOSURE_SMALL
    var liq = e0;
    if (abs(e0) > small) { liq = sign(e0) * max(small, r * abs(e0)); }
    let corr = ag * e0 + (1.0 - ag) * liq;
    S[O_rhs + c] = (S[O_vol + c] - fluid_room(c) - (er0 - corr)) / dtv() - (dn - d0);
}
// couplage : 0 aucun (solide, face imposée), 1 complet, 2 Dirichlet (voisin épinglé)
fn link(a: u32, b: u32, fixed: bool) -> u32 {
    if (fixed || is_solid(a) || is_solid(b)) { return 0u; }
    if (pinned(a) || pinned(b)) { return 2u; }
    return 1u;
}
// matrice de la correction de pression sous forme différence (mg.wgsl, AUDIT.md N4) : sd = part propre s de la diagonale (κ/dt,
// couplages de Dirichlet : voisine épinglée ou solide d'une face poreuse, bord ouvert), sae / san = couplages vers les voisines
// actives (écrits par la maille de l'ouest et du sud de chaque face) ; diagonale d = s + Σ a. Corps fixes : couplage de chaque face
// multiplié par son ouverture A (comme les vitesses de face), maille entièrement couverte hors de la résolution (miroir de
// build_stencil)
@compute @workgroup_size(64)
fn k_stencil(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= ncell() || newton_done()) { return; }
    S[O_sae + c] = 0.0; S[O_san + c] = 0.0; S[O_sd + c] = 1.0;
    S[O_sact + c] = 0.0;
    if (is_solid(c) || pinned(c) || body_trace(c)) { return; }
    S[O_sact + c] = 1.0;
    let i = c % P.nx; let j = c / P.nx;
    let dx2 = P.dx * P.dx;
    let dt = dtv();
    var s = S[O_kappa + c] / dt;
    // percolation : conductance de Darcy C/dx² ajoutée au couplage (y compris des faces fermées au mélange : grilles)
    let pc = perc_on();
    if (i + 1u < P.nx) {
        let k = link(c, c + 1u, S[O_pfu_on + uidx(i + 1u, j)] > 0.5);
        let td = select(0.0, S[O_dcu + uidx(i + 1u, j)] / dx2, pc);
        let t = open_u(i + 1u, j) * dt / (frho_x(i + 1u, j) * dx2) + td;
        if (k == 1u) { S[O_sae + c] = t; } else if (k == 2u) { s += t; } else if (td > 0.0) { S[O_sae + c] = td; }
    } else if (P.bc_r == 1u) { s += open_u(P.nx, j) * 2.0 * dt / (S[O_rho_mix + c] * dx2); }
    // (ouest et sud : le couplage est écrit par la voisine, sauf si elle est épinglée ou solide)
    if (i > 0u) {
        let k = link(c - 1u, c, S[O_pfu_on + uidx(i, j)] > 0.5);
        let td = select(0.0, S[O_dcu + uidx(i, j)] / dx2, pc);
        if (k == 2u) { s += open_u(i, j) * dt / (frho_x(i, j) * dx2) + td; }
        else if (k == 0u && (is_solid(c - 1u) || pinned(c - 1u))) { s += td; }
    } else if (P.bc_l == 1u) { s += open_u(0u, j) * 2.0 * dt / (S[O_rho_mix + c] * dx2); }
    if (j + 1u < P.ny) {
        let k = link(c, c + P.nx, S[O_pfv_on + vidx(i, j + 1u)] > 0.5);
        let td = select(0.0, S[O_dcv + vidx(i, j + 1u)] / dx2, pc);
        let t = open_v(i, j + 1u) * dt / (frho_y(i, j + 1u) * dx2) + td;
        if (k == 1u) { S[O_san + c] = t; } else if (k == 2u) { s += t; } else if (td > 0.0) { S[O_san + c] = td; }
    } else if (P.bc_t == 1u) { s += open_v(i, P.ny) * 2.0 * dt / (S[O_rho_mix + c] * dx2); }
    if (j > 0u) {
        let k = link(c - P.nx, c, S[O_pfv_on + vidx(i, j)] > 0.5);
        let td = select(0.0, S[O_dcv + vidx(i, j)] / dx2, pc);
        if (k == 2u) { s += open_v(i, j) * dt / (frho_y(i, j) * dx2) + td; }
        else if (k == 0u && (is_solid(c - P.nx) || pinned(c - P.nx))) { s += td; }
    } else if (P.bc_b == 1u) { s += open_v(i, 0u) * 2.0 * dt / (S[O_rho_mix + c] * dx2); }
    S[O_sd + c] = s;
}
// mise à jour de Newton d'une cellule contenant du gaz quand |δp| > 50 % de p : loi polytropique tangente au même κ
// (miroir de MultiphaseSim::gas_newton_update ; pr = pression relative)
fn gas_newton_update(c: u32, pr: f32, kap: f32, dp: f32) -> f32 {
    let pa = pr + p0();
    if (abs(dp) <= 0.5 * max(pa, P_FLOOR)) { return dp; }
    var vg = 0.0; var kl = 0.0;
    let n = ncell();
    for (var k = 0u; k < P.np; k++) {
        let m = mass(k, c);
        if (m <= 0.0) { continue; }
        let vk = m / rho_k(k, pr, S[O_tk + group_k(k) * n + c]);
        if (is_gas(k)) { vg += vk; } else { kl += vk * kappa_k(k, pr); }
    }
    let kg = kap - kl;
    if (vg <= 1e-9 || kg <= 0.0) { return dp; }
    let npoly = clamp(vg / (max(pa, 1.0) * kg), 1.0, 2.0);
    let vgt = max(vg - kg * dp, 0.02 * vg);
    let d = pa * (pow(vg / vgt, npoly) - 1.0);
    // au plus 4 fois la tangente à la compression (le reste du système est linéarisé autour de p_k)
    if (dp > 0.0) { return min(d, 4.0 * dp); }
    return d;
}
// pk += δp, plancher (cavité), |δp| max par groupe
@compute @workgroup_size(64)
fn k_p_update(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) w: vec3<u32>) {
    let c = g.x;
    var v: array<f32, 8>;
    v[0] = 0.0;
    if (c < ncell() && !newton_done() && !is_solid(c) && !pinned(c) && !body_trace(c)) {
        let p_old = S[O_prel + c];
        let dp = gas_newton_update(c, p_old, S[O_kappa + c], S[O_cx + c]);
        var pk = p_old + dp;
        let fl = S[O_floor + c];
        if (!(pk == pk) || abs(pk) > 1e30) { pk = max(S[O_p_start + c], fl); }
        else if (pk < fl) { pk = fl; S[O_clamped + c] = 1.0; }
        else { S[O_clamped + c] = 0.0; }
        S[O_prel + c] = pk;
        // f32 : |δp| rapporté au bruit d'arrondi (0.1 Pa, 2e-6 p)
        v[0] = abs(pk - p_old) / max(0.1, 2e-6 * max(pk + p0(), 0.0));
    }
    wg_reduce(v, 1u, 1u, l.x, w.x, 0u);
}
// |δp| max de l'itération (sommes partielles de k_p_update), itérations du gradient conjugué de la pression
@compute @workgroup_size(256)
fn k_newton_dp(@builtin(local_invocation_id) l: vec3<u32>) {
    let dmax = final_reduce(0u, nwg_cells(), 1u, l.x);
    if (l.x == 0u && D[D_NEWTON_DONE] < 0.5) {
        D[D_NEWTON_DP] = dmax;
        D[D_PCG_IT] += D[D_PCG_ITN];
        D[D_MAXPCG_N] = max(D[D_MAXPCG_N], D[D_PCG_ITN]);
        if (D[D_PCG_DONE] < 0.5) { D[D_PCG_UNCONV] = 1.0; }
    }
}
@compute @workgroup_size(64)
fn k_newton_check(@builtin(local_invocation_id) l: vec3<u32>) {
    if (l.x == 0u) {
        if (D[D_NEWTON_DONE] < 0.5) {
            D[D_NEWTON_IT] += 1.0;
            // f32 : |δp| < max(0.1 Pa, 2e-6 p) (le CPU f64 utilise 1e-3 Pa), et pression de contact des lits perméables stable
            if (D[D_NEWTON_DP] < 1.0 && D[D_SK_MOVED] < 0.5) { D[D_NEWTON_DONE] = 1.0; }
            D[D_SK_MOVED] = 0.0;
        }
        D[D_PCG_DONE] = 0.0; D[D_PCG_ITN] = 0.0;
    }
}
// travail de pression −p ∇·u (u^{n+1}), |dt ∇·u| ≤ 0.5
@compute @workgroup_size(64)
fn k_pressure_work(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    // (maille entièrement couverte par un corps : sa trace de fluide n'est pas résolue, miroir de pressure_work)
    if (c >= ncell() || is_solid(c) || pinned(c) || body_trace(c)) { return; }
    let i = c % P.nx; let j = c / P.nx;
    let dt = dtv();
    // (+ divergence du flux de percolation : le fluide des pores se détend ou se comprime aussi)
    var dq = 0.0;
    if (perc_on()) { dq = darcy_div_old(i, j); }
    // (corps en mouvement : place qu'ils rendent au fluide de la maille par seconde — prévue, `body_room_rate`, plus l'écart de la
    // place rendue pendant ce pas à celle que la projection précédente avait prévue ; miroir de pressure_work)
    var da = 0.0;
    if (has(F_MOVING)) { da = S[O_brate + c] + S[O_broom + c] / dt; }
    let raw = div_uv(i, j) + da + dq;
    let d = clamp(dt * raw, -0.5, 0.5) / dt;
    // répartition entre groupes comme dans la fermeture (C_g dT_g/dp, couplage χ) ; par groupe : au plus −50 % / +100 % de T et pas
    // de refroidissement sous T_PW_MIN (miroir de pressure_work)
    let n = ncell();
    var ts: array<f32, NPMAX>; var gam: array<f32, NPMAX>; var wp: array<f32, NPMAX>;
    for (var gq = 0u; gq < P.ng; gq++) { ts[gq] = tgrp(gq, c); }
    _ = closure_g(c, S[O_prel + c], &ts, S[O_chi + c], &gam, &wp);
    var ksum = 0.0; var asum = 0.0;
    for (var gq = 0u; gq < P.ng; gq++) { ksum += wp[gq]; asum += group_alpha(gq, c); }
    asum = max(asum, 1e-30);
    let pc = max(S[O_prel + c] + p0(), 0.0);
    // (place que les corps balaient : à la pression moyenne du pas, ½ (p avant + p après la projection) ; le reste à p^{n+1})
    var de_tot = -dt * pc * d;
    if (has(F_MOVING) && da != 0.0 && raw != 0.0) {
        let db = da * d / raw;
        let pb = max(S[O_p_start + c] + p0(), 0.0);
        de_tot = -dt * pc * (d - db) - dt * 0.5 * (pb + pc) * db;
    }
    // part due au changement de phase (−p·ΔV_pc) : au groupe du liquide, partagée comme la chaleur latente, bornée au signe et à
    // l'amplitude de −p∇·u dt (miroir de pressure_work) ; ΔV_pc remis à zéro pour le pas suivant
    var pc_sum = 0.0;
    for (var gq = 0u; gq < P.ng; gq++) { pc_sum += -pc * S[O_pc_dv + gq * n + c]; }
    var scale = 0.0;
    if (pc_sum != 0.0 && pc_sum * de_tot > 0.0) { scale = min(de_tot / pc_sum, 1.0); }
    let de_rest = de_tot - scale * pc_sum;
    let chi = S[O_chi + c];
    var de_g: array<f32, NPMAX>;
    for (var gq = 0u; gq < P.ng; gq++) {
        let w = select(group_alpha(gq, c) / asum, wp[gq] / ksum, ksum > 0.0);
        de_g[gq] = select(0.0, de_rest * w, group_mass(gq, c) > 0.0);
    }
    for (var gs = 0u; gs < P.ng; gs++) {
        let q = scale * (-pc * S[O_pc_dv + gs * n + c]);
        var ctot = 0.0;
        for (var gq = 0u; gq < P.ng; gq++) {
            let part = group_mass(gq, c) > 0.0 && (gq == gs || !latent_excluded(gq, c));
            ctot += select(0.0, group_cap_at(gq, c, max(ts[gq], 1.0)) * select(chi, 1.0, gq == gs), part);
        }
        for (var gq = 0u; gq < P.ng; gq++) {
            let part = group_mass(gq, c) > 0.0 && (gq == gs || !latent_excluded(gq, c));
            let cw = select(0.0, group_cap_at(gq, c, max(ts[gq], 1.0)) * select(chi, 1.0, gq == gs), part);
            de_g[gq] += select(select(0.0, q, gq == gs), q * cw / ctot, ctot > 0.0);
        }
        S[O_pc_dv + gs * n + c] = 0.0;
    }
    var clipped = abs(dt * raw) > 0.5;
    var cap_cell = 0.0;
    for (var gq = 0u; gq < P.ng; gq++) {
        let t = max(ts[gq], 1.0);
        let cap = group_cap_at(gq, c, t);
        let de_min = min(max(-0.5 * cap * t, cap * (T_PW_MIN - t)), 0.0);
        let present = group_mass(gq, c) > 0.0;
        let de = clamp(de_g[gq], de_min, cap * t);
        clipped = clipped || (present && de != de_g[gq]);
        cap_cell += select(0.0, cap, present);
        S[O_epsg + gq * n + c] += select(0.0, de, present);
    }
    // borne acoustique : un écrêtage hors d'une maille presque vide refait le pas (miroir de pressure_work ; écriture d'une même
    // valeur par plusieurs fils)
    if (clipped && cap_cell >= P.cap_trace) { D[D_PW_BAD] = 1.0; }
    cell_sync(c);
}
// cavités sans liquide volatil : cellule bloquée au plancher dont le contenu n'occupe plus tout le volume → gaz ambiant à cette
// pression (miroir de MultiphaseSim::fill_cavities)
@compute @workgroup_size(64)
fn k_fill_cav(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x; let n = ncell();
    if (c >= n || is_solid(c) || pinned(c) || S[O_clamped + c] < 0.5) { return; }
    if (has(F_PC)) {
        for (var q = 0u; q < P.npc; q++) {
            let liq = u32(T[T_PC + q * PC_STRIDE]);
            if (alpha(liq, c) > 1e-3) { return; }
        }
    }
    let pr = S[O_prel + c];
    var t = S[O_temp + c];
    if (t == t && abs(t) < 1e30) { t = clamp(t, 150.0, 5000.0); } else { t = P.t_amb; }
    let deficit = fluid_room(c) - cell_vol_at(c, pr);
    if (deficit <= 1e-6) { return; }
    for (var k = 0u; k < P.np; k++) {
        let a = amb_alpha(k);
        if (a > 0.0) {
            let m = deficit * a * rho_k(k, pr, t);
            S[O_mass + k * n + c] += m;
            S[O_epsg + group_k(k) * n + c] += m * erel_k(k, t);
        }
    }
    cell_sync(c);
}

// recentrage de la pression relative à la fin d'un pas accepté : prel −= Δ, pressions d'évent comprises (Δ = D[D_PSHIFT], écrit par
// k_pref_final ; 0 : rien à faire)
@compute @workgroup_size(64)
fn k_shift_p(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    let d = D[D_PSHIFT];
    if (c >= ncell() || d == 0.0) { return; }
    S[O_prel + c] -= d;
    if (S[O_vent_on + c] > 0.5) { S[O_vent_p + c] -= d; }
}
// classe de masse volumique d'une maille : facteur 4 par classe, [1, 4) kg/m³ en 2, ≥ 1024 en 7 (miroir de rho_bin)
fn rho_bin(rho: f32) -> u32 { return u32(clamp(floor(0.5 * log2(max(rho, 1e-30))) + 2.0, 0.0, f32(NPB - 1u))); }
// pressions relatives extrêmes des mailles fluides par classe de masse volumique (k_pref_final en tire la référence)
@compute @workgroup_size(64)
fn k_pref(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) w: vec3<u32>) {
    var lo: array<f32, 8>; var hi: array<f32, 8>;
    for (var q = 0u; q < NPB; q++) { lo[q] = -3.0e38; hi[q] = -3.0e38; }
    let c = g.x;
    if (c < ncell() && !is_solid(c)) {
        let r = S[O_prel + c];
        let b = rho_bin(S[O_rho_mix + c]);
        lo[b] = -r; hi[b] = r;
    }
    wg_reduce(lo, NPB, 1u, l.x, w.x, 0u);
    wg_reduce(hi, NPB, 1u, l.x, w.x, NPB);
}
// Recentrage de la référence à la fin d'un pas accepté (miroir de reference_pressure). Le f32 de prel résout |prel| à 6e-8 près,
// d'où un bruit de vitesse dt δp/(ρ dx) d'autant plus fort que le fluide est léger : la référence minimise f(x) = max w |p − x| sur
// les pressions extrêmes de chaque classe de masse volumique (w = 1/ρ de sa borne basse), centre pondéré de la paire qui maximise
// w_i w_j |p_j − p_i|/(w_i + w_j). Quand la pression a dérivé (l'air d'un canal à 5 cm/s monte de 152 Pa en se mettant en mouvement),
// f(p0()) dépasse 1.5 fois l'optimum plus 1 Pa dans la classe la plus légère : Δ (au plus p0()/2, pour que pr + Δ − pr soit exact)
// est retranché de prel et des pressions d'évent (k_shift_p) et ajouté à D_PREF — la pression absolue ne change pas. Fait sur le
// GPU à chaque pas, la décision est la même pas à pas et en série ; un pas refusé ne recentre pas (son instantané sera repris).
@compute @workgroup_size(256)
fn k_pref_final(@builtin(local_invocation_id) l: vec3<u32>) {
    let nw = nwg_cells();
    var lo: array<f32, 8>; var hi: array<f32, 8>;
    for (var q = 0u; q < NPB; q++) {
        lo[q] = -final_reduce(q, nw, 1u, l.x);
        hi[q] = final_reduce(NPB + q, nw, 1u, l.x);
    }
    if (l.x != 0u) { return; }
    for (var q = 0u; q < NPB; q++) { D[D_PBIN + q] = lo[q]; D[D_PBIN + NPB + q] = hi[q]; }
    D[D_PSHIFT] = 0.0;
    if (D[D_BAD] > 0.5) { return; }
    var pp: array<f32, 16>; var pw: array<f32, 16>;
    var npt = 0u; var wmax = 0.0;
    for (var b = 0u; b < NPB; b++) {
        if (lo[b] <= hi[b]) {
            let w = exp2(4.0 - 2.0 * f32(b));
            pp[npt] = lo[b]; pw[npt] = w; npt += 1u;
            pp[npt] = hi[b]; pw[npt] = w; npt += 1u;
            wmax = max(wmax, w);
        }
    }
    if (npt == 0u) { return; }
    var fopt = -1.0; var x = 0.0; var f0 = 0.0;
    for (var a = 0u; a < npt; a++) {
        f0 = max(f0, pw[a] * abs(pp[a]));
        for (var c = a; c < npt; c++) {
            let f = pw[a] * pw[c] * abs(pp[c] - pp[a]) / (pw[a] + pw[c]);
            if (f > fopt) { fopt = f; x = (pw[a] * pp[a] + pw[c] * pp[c]) / (pw[a] + pw[c]); }
        }
    }
    if (f0 <= 1.5 * fopt + wmax) { return; }
    let pr = D[D_PREF];
    let pn = pr + clamp(x, -0.5 * pr, 0.5 * pr);
    D[D_PSHIFT] = pn - pr;
    D[D_PREF] = pn;
}
// ---------------------------------------------------------------- contrôle de fin de pas (miroir de state_is_sane) + extrema
@compute @workgroup_size(64)
fn k_sanity(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) w: vec3<u32>) {
    var v: array<f32, 8>;
    for (var q = 0u; q < 8u; q++) { v[q] = -3.0e38; }
    v[0] = 0.0;
    let i = g.x;
    if (i < nfu()) { let u = S[O_U + i]; if (!(u == u) || abs(u) > P.speed_limit) { v[0] = 1.0; } v[1] = abs(u); }
    if (i < nfv()) { let u = S[O_V + i]; if (!(u == u) || abs(u) > P.speed_limit) { v[0] = 1.0; } v[1] = max(v[1], abs(u)); }
    if (i < ncell()) {
        let t = S[O_temp + i]; let e = S[O_eps + i]; let p = S[O_prel + i] + p0();
        if (!(t == t) || !(e == e) || !(p == p) || abs(t) > 1e30 || abs(e) > 1e37 || abs(p) > 1e37) { v[0] = 1.0; }
        if (!is_solid(i)) {
            if (t < P.t_min || t > P.t_max || p < 0.0) { v[0] = 1.0; }
            for (var gq = 0u; gq < P.ng; gq++) {
                if (group_mass(gq, i) > 0.0) { let tq = tgrp(gq, i); if (!(tq == tq) || tq < P.t_min || tq > P.t_max) { v[0] = 1.0; } }
            }
            for (var k = 0u; k < P.np; k++) { let m = mass(k, i); if (!(m == m) || m < -1e-6 || abs(m) > 1e30) { v[0] = 1.0; } }
            v[2] = -p; v[3] = p;
        }
        v[4] = -t; v[5] = t;
    }
    wg_reduce(v, 6u, 1u, l.x, w.x, 0u);
}
@compute @workgroup_size(256)
fn k_sanity_final(@builtin(local_invocation_id) l: vec3<u32>) {
    let nw = (max(max(nfu(), nfv()), ncell()) + 63u) / 64u;
    let bad = final_reduce(0u, nw, 1u, l.x);
    let um = final_reduce(1u, nw, 1u, l.x);
    let pmin = -final_reduce(2u, nw, 1u, l.x);
    let pmax = final_reduce(3u, nw, 1u, l.x);
    let tmin = -final_reduce(4u, nw, 1u, l.x);
    let tmax = final_reduce(5u, nw, 1u, l.x);
    if (l.x == 0u) {
        // vitesses produites par le pas trop grandes pour son dt (choc thermique, effondrement de poche) : pas refait à dt/4
        var b = bad;
        if (um * dtv() > P.cfl_reject * P.dx) { b = 1.0; }
        // borne acoustique : compression ou détente qu'un pas ne résout pas (k_pressure_work)
        if (D[D_PW_BAD] > 0.5) { b = 1.0; }
        D[D_BAD] = b; D[D_UMAX] = um; D[D_PMIN] = pmin; D[D_PMAX] = pmax; D[D_TMIN] = tmin; D[D_TMAX] = tmax;
        D[D_DTCHEM] = D[D_DTCHEM_NEW];
        D[D_DTPHASE] = D[D_DTPHASE_NEW];
    }
}

// cumul d'un pas d'une série (un fil)
@compute @workgroup_size(1)
fn k_batch_acc() {
    D[D_B_BAD] = max(D[D_B_BAD], D[D_BAD]);
    D[D_B_REDO] = max(D[D_B_REDO], D[D_REDO]);
    // temps de la série en somme compensée (TwoSum, comme epsg_add) : en f32 seule, chaque ajout perdait jusqu'à ½ ulp de la somme
    // (3e-8 relatif), quand les pas un par un s'ajoutent en f64 sur l'hôte ; D_B_TLO garde ce reste, l'hôte ajoute les deux
    let a = D[D_B_TSUM];
    let q = D[D_DT];
    let s = a + q;
    let bb = s - a;
    D[D_B_TSUM] = s;
    D[D_B_TLO] += (a - (s - bb)) + (q - bb);
    D[D_B_NSTEPS] += 1.0;
    D[D_B_SUBC] = max(D[D_B_SUBC], D[D_SUB_C]);
    D[D_B_NSUBS] = max(D[D_B_NSUBS], D[D_NSUB_S_MAX]);
    D[D_B_MAXPCG] = max(D[D_B_MAXPCG], D[D_MAXPCG_N]);
    D[D_B_NEWTON] = max(D[D_B_NEWTON], D[D_NEWTON_IT]);
    D[D_B_UNCONV] = max(D[D_B_UNCONV], D[D_PCG_UNCONV]);
}
