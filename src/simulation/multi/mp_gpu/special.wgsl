// ===== Cellules spéciales (miroir de mp_cells.rs) : faces imposées, cellules épinglées, téléporteurs =====
// Tables statiques (calculées par l'hôte à l'envoi, comme prepare_special) :
//   pin_kind : 0 libre, 1 puits / source de téléporteur, 2 émetteur / destination ; pin_phase : phase pure (−1 = fluide ambiant) ;
//   pin_temp : T de remplissage ; pin_tp : case du mélange absorbé (destination de téléporteur, −1 sinon) ;
//   pfu_on / pfu, pfv_on / pfv : faces à vitesse imposée.
// Mélanges absorbés (persistants) : O_tpmix + s·(np + 2) = [valide, T, α_0 … α_np−1] ; paires (source, case) dans T_TP.

// Clapets anti-retour (miroir de check_valve_open, mp_cells.rs) : au début du pas, chaque face de clapet (descripteur d = σ (1 + seuil)
// dans cvu / cvv, 0 ailleurs) est libre ou fermée (vitesse imposée nulle). Fermée, elle s'ouvre si la poussée vers l'aval Δ (poids du
// fluide déduit) dépasse le seuil ; ouverte, elle le reste sauf si Δ < −10⁻³ p et w + dt Δ / (ρ dx) < 0 (D[D_DT] : le pas
// précédent, k_dt_final ne l'a pas encore remplacé). pa, pb : pressions relatives (p − p0) ; gap : écart φ_f − φ̃_f du potentiel de
// pesanteur à une interface liquide–gaz voisine (grav_gap sur les ψ de k_grav_psi, lancé juste avant ; 0 sans pesanteur ni liquide).
fn cv_open(d: f32, w: f32, pa: f32, pb: f32, rho_a: f32, rho_b: f32, g: f32, gap: f32) -> bool {
    let s = sign(d);
    let rho = 0.5 * (rho_a + rho_b);
    let drive = s * (pa - pb + rho * g * P.dx + gap * (rho_b - rho_a));
    if (s * w > 0.0) {
        let noise = CV_NOISE * abs(0.5 * (pa + pb) + p0());
        return !(drive < -noise && s * w + D[D_DT] * drive / (max(rho, 1e-9) * P.dx) < 0.0);
    }
    return drive > abs(d) - 1.0;
}
const CV_NOISE: f32 = 1e-3;

// Juste après la projection (miroir de close_reversed_check_valves) : une face de clapet où la nouvelle vitesse remonte le sens permis
// est remise à zéro et fermée pour la fin du pas (le travail de pression voit la vitesse que le transport du pas suivant verra).
@compute @workgroup_size(64)
fn k_cv_close(@builtin(global_invocation_id) g: vec3<u32>) {
    let f = g.x;
    if (f < nfu() && S[O_cvu + f] * S[O_U + f] < 0.0) {
        S[O_U + f] = 0.0;
        S[O_pfu_on + f] = 1.0;
        S[O_pfu + f] = 0.0;
    }
    if (f < nfv() && S[O_cvv + f] * S[O_V + f] < 0.0) {
        S[O_V + f] = 0.0;
        S[O_pfv_on + f] = 1.0;
        S[O_pfv + f] = 0.0;
    }
}

@compute @workgroup_size(64)
fn k_check_valves(@builtin(global_invocation_id) g: vec3<u32>) {
    let f = g.x;
    if (f < nfu()) {
        let d = S[O_cvu + f];
        if (d != 0.0) {
            let i = f % (P.nx + 1u);
            let j = f / (P.nx + 1u);
            let b = j * P.nx + i;
            let a = b - 1u;
            var gap = 0.0;
            if (has(F_IGRAV)) { gap = grav_gap(a, b, 0.5 * P.gx * P.dx); }
            let open = cv_open(d, S[O_U + f], S[O_prel + a], S[O_prel + b], S[O_rho_mix + a], S[O_rho_mix + b], P.gx, gap);
            S[O_pfu_on + f] = select(1.0, 0.0, open);
            S[O_pfu + f] = 0.0;
        }
    }
    if (f < nfv()) {
        let d = S[O_cvv + f];
        if (d != 0.0) {
            let i = f % P.nx;
            let j = f / P.nx;
            let b = j * P.nx + i;
            let a = b - P.nx;
            var gap = 0.0;
            if (has(F_IGRAV)) { gap = grav_gap(a, b, 0.5 * P.gy * P.dx); }
            let open = cv_open(d, S[O_V + f], S[O_prel + a], S[O_prel + b], S[O_rho_mix + a], S[O_rho_mix + b], P.gy, gap);
            S[O_pfv_on + f] = select(1.0, 0.0, open);
            S[O_pfv + f] = 0.0;
        }
    }
}

@compute @workgroup_size(64)
fn k_apply_pf(@builtin(global_invocation_id) g: vec3<u32>) {
    let f = g.x;
    if (f < nfu() && S[O_pfu_on + f] > 0.5) { S[O_U + f] = S[O_pfu + f]; }
    if (f < nfv() && S[O_pfv_on + f] > 0.5) { S[O_V + f] = S[O_pfv + f]; }
}

// remplissage d'une cellule par des fractions volumiques (mélange absorbé d'un téléporteur) à (p courant, T)
fn fill_mix_tp(c: u32, slot: u32, t: f32) {
    let pr = S[O_prel + c];
    let n = ncell();
    let b = O_tpmix + slot * (P.np + 2u);
    let room = fluid_room(c);
    for (var k = 0u; k < P.np; k++) {
        S[O_mass + k * n + c] = room * S[b + 2u + k] * rho_k(k, pr, t);
    }
    set_cell_temp(c, t);
}

@compute @workgroup_size(64)
fn k_pin_reset(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x; let n = ncell();
    if (c >= n) { return; }
    let kind = S[O_pin_kind + c];
    if (kind < 0.5) { return; }
    var before: array<f32, NPMAX>;
    for (var k = 0u; k < P.np; k++) { before[k] = mass(k, c); }
    // évent (1) ou réserve d'émetteur (2) : pression p − ½ ρ w², w la plus grande vitesse de sortie de ses faces, ρ celle du fluide
    // ambiant ou du fluide émis (miroir de vent_pressure, reservoir_pressure, pin_density) ; autre cellule épinglée : pression du
    // fluide qui l'entoure, moyenne de ses voisines fluides non épinglées (miroir de surrounding_pressure ; aucune n'est écrite ici)
    let von = S[O_vent_on + c];
    let i = c % P.nx; let j = c / P.nx;
    if (von > 0.5) {
        let w = max(max(max(S[O_U + uidx(i + 1u, j)], -S[O_U + uidx(i, j)]), max(S[O_V + vidx(i, j + 1u)], -S[O_V + vidx(i, j)])), 0.0);
        let pv = S[O_vent_p + c];
        let ph_r = i32(S[O_pin_phase + c]);
        let tr = select(P.t_amb, S[O_pin_temp + c], von > 1.5);
        var rho = 0.0;
        if (von > 1.5 && ph_r >= 0) {
            rho = rho_k(u32(ph_r), pv, tr);
        } else {
            for (var k = 0u; k < P.np; k++) { rho += amb_alpha(k) * rho_k(k, pv, tr); }
        }
        S[O_prel + c] = pv - 0.5 * rho * w * w;
    } else {
        var sum = 0.0; var cnt = 0.0;
        if (i > 0u && S[O_solid + c - 1u] < 0.0 && S[O_pin_kind + c - 1u] < 0.5) { sum += S[O_prel + c - 1u]; cnt += 1.0; }
        if (i + 1u < P.nx && S[O_solid + c + 1u] < 0.0 && S[O_pin_kind + c + 1u] < 0.5) { sum += S[O_prel + c + 1u]; cnt += 1.0; }
        if (j > 0u && S[O_solid + c - P.nx] < 0.0 && S[O_pin_kind + c - P.nx] < 0.5) { sum += S[O_prel + c - P.nx]; cnt += 1.0; }
        if (j + 1u < P.ny && S[O_solid + c + P.nx] < 0.0 && S[O_pin_kind + c + P.nx] < 0.5) { sum += S[O_prel + c + P.nx]; cnt += 1.0; }
        if (cnt > 0.0) { S[O_prel + c] = sum / cnt; }
    }
    let slot = i32(S[O_pin_tp + c]);
    var done = false;
    if (kind > 1.5 && slot >= 0) {
        let b = O_tpmix + u32(slot) * (P.np + 2u);
        if (S[b] > 0.5) { fill_mix_tp(c, u32(slot), S[b + 1u]); done = true; }
    }
    if (!done) {
        let ph_ = i32(S[O_pin_phase + c]);
        let t = S[O_pin_temp + c];
        if (ph_ < 0) { fill_ambient(c, t); } else { fill_alpha(c, u32(ph_), t); }
    }
    let a2 = P.dx * P.dx;
    for (var k = 0u; k < P.np; k++) { S[O_bflux + k * n + c] += (mass(k, c) - before[k]) * a2; }
}

// composition absorbée par chaque GROUPE de téléporteurs (toutes les sources d'une même destination : masses, énergie, capacité et
// p·masse additionnées, puis composition et température du mélange ; miroir de absorb_teleporters). Un seul fil.
@compute @workgroup_size(1)
fn k_tp_absorb() {
    let np = P.np;
    let st = np + 4u;   // [m_0 … m_np−1, ε, capacité, pente, Σ p_rel·m]
    for (var s = 0u; s < P.ntd; s++) {
        for (var q = 0u; q < st; q++) { S[O_tpacc + s * st + q] = 0.0; }
    }
    for (var q = 0u; q < P.ntp; q++) {
        let c = u32(T[T_TP + 2u * q]);
        let slot = u32(T[T_TP + 2u * q + 1u]);
        let pr = S[O_prel + c];
        let ta = P.t_amb;
        var ma: array<f32, NPMAX>;
        var tot = 0.0;
        var eps = S[O_eps + c];
        var cap = 0.0; var sl = 0.0;
        for (var k = 0u; k < np; k++) {
            let base = amb_alpha(k) * rho_k(k, pr, ta);
            let d = mass(k, c) - base;
            ma[k] = max(d, 0.0);
            tot += ma[k];
            // e_abs = e − e_base ⇒ ε' = ε − Σ base·erel(T_a) + Σ min(m − base, 0)·h0
            eps -= base * erel_k(k, ta);
            eps += min(d, 0.0) * h0_k(k);
            cap += ma[k] * ce_k(k); sl += ma[k] * slope_k(k);
        }
        if (tot < 1e-9) { continue; }
        let b = O_tpacc + slot * st;
        for (var k = 0u; k < np; k++) { S[b + k] += ma[k]; }
        S[b + np] += eps; S[b + np + 1u] += cap; S[b + np + 2u] += sl; S[b + np + 3u] += pr * tot;
    }
    for (var s = 0u; s < P.ntd; s++) {
        let b = O_tpacc + s * st;
        var tot = 0.0;
        for (var k = 0u; k < np; k++) { tot += S[b + k]; }
        if (tot < 1e-9) { continue; }
        let t = clamp(P.t0 + tau_from(S[b + np + 1u], S[b + np + 2u], S[b + np]), 100.0, 3000.0);
        let pr = S[b + np + 3u] / tot;
        var vs = 0.0;
        for (var k = 0u; k < np; k++) { vs += S[b + k] / rho_k(k, pr, t); }
        if (vs > 0.0) {
            let m = O_tpmix + s * (np + 2u);
            S[m] = 1.0; S[m + 1u] = t;
            for (var k = 0u; k < np; k++) { S[m + 2u + k] = S[b + k] / rho_k(k, pr, t) / vs; }
        }
    }
}

// Sorties libres (supersoniques) : chaque face du bord, imposée (pfu_on), prend la vitesse sortante de sa voisine intérieure, 0 si
// elle rentre — rien d'imposé au fluide, la pression à gradient nul (miroir de special_tables_cv, MpInlet::free)
fn free_side(side: u32) -> bool {
    let ib = T_INL + side * 8u;
    var bc = P.bc_l; if (side == 1u) { bc = P.bc_r; } else if (side == 2u) { bc = P.bc_b; } else if (side == 3u) { bc = P.bc_t; }
    return T[ib] > 0.5 && bc == 0u && T[ib + 6u] > 0.5;
}
@compute @workgroup_size(64)
fn k_free_outlet(@builtin(global_invocation_id) g: vec3<u32>) {
    let f = g.x;
    if (f < nfu() && P.nx >= 2u) {
        let i = f % (P.nx + 1u); let j = f / (P.nx + 1u);
        if (i == 0u && free_side(0u) && S[O_pfu_on + f] > 0.5) { S[O_pfu + f] = min(S[O_U + uidx(1u, j)], 0.0); }
        if (i == P.nx && free_side(1u) && S[O_pfu_on + f] > 0.5) { S[O_pfu + f] = max(S[O_U + uidx(P.nx - 1u, j)], 0.0); }
    }
    if (f < nfv() && P.ny >= 2u) {
        let i = f % P.nx; let j = f / P.nx;
        if (j == 0u && free_side(2u) && S[O_pfv_on + f] > 0.5) { S[O_pfv + f] = min(S[O_V + vidx(i, 1u)], 0.0); }
        if (j == P.ny && free_side(3u) && S[O_pfv_on + f] > 0.5) { S[O_pfv + f] = max(S[O_V + vidx(i, P.ny - 1u)], 0.0); }
    }
}
