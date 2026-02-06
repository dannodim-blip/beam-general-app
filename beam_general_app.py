import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="General Beam Analyzer (FE)", layout="wide")

# =========================================================
# Beam FE core (Euler-Bernoulli) with optional end releases
# DOFs per node: [v, theta]
# =========================================================

def beam_k_local(EI, L):
    """4x4 local stiffness for Euler-Bernoulli beam element (v1,th1,v2,th2)."""
    L2, L3 = L*L, L*L*L
    k = EI / L3 * np.array([
        [ 12,   6*L, -12,   6*L],
        [6*L, 4*L2, -6*L, 2*L2],
        [-12,  -6*L,  12,  -6*L],
        [6*L, 2*L2, -6*L, 4*L2]
    ], dtype=float)
    return k

def consistent_load_udl(w, L):
    """Consistent nodal load vector for uniform downward w over full element length L."""
    # Sign convention: downward loads are +w in input, but nodal load vector acts on DOFs:
    # [Fv1, M1, Fv2, M2] with downward forces negative in our global equilibrium (upward +).
    # We'll return nodal forces with upward positive => downward is negative.
    f = np.array([
        -w*L/2,
        -w*L*L/12,
        -w*L/2,
        +w*L*L/12
    ], dtype=float)
    return f

def consistent_load_trap(w1, w2, L):
    """Consistent nodal load vector for linearly varying downward load w(x) from w1 at i to w2 at j."""
    # Standard consistent load for linearly varying load:
    f1 = -(L/20)*(7*w1 + 3*w2)
    m1 = -(L*L/60)*(3*w1 + 2*w2)
    f2 = -(L/20)*(3*w1 + 7*w2)
    m2 = +(L*L/60)*(2*w1 + 3*w2)
    return np.array([f1, m1, f2, m2], dtype=float)

def consistent_load_point(P, a, L):
    """
    Consistent nodal load vector for a point load P (downward positive input) located at distance a from i-end.
    Returns [Fv1, M1, Fv2, M2] with upward positive => downward negative.
    """
    # Using Hermite shape functions at x=a
    x = a
    r = x / L
    N1 = 1 - 3*r**2 + 2*r**3
    N2 = L*(r - 2*r**2 + r**3)
    N3 = 3*r**2 - 2*r**3
    N4 = L*(-r**2 + r**3)

    # point load contributes -P * N to nodal vector (upward +)
    return -P * np.array([N1, N2, N3, N4], dtype=float)

def consistent_moment_point(M0, a, L):
    """
    Consistent nodal loads for an applied concentrated moment M0 at x=a (positive produces +jump in M).
    We model it as equivalent nodal moments via shape functions for rotation DOF influence:
    Using virtual work: moment couples to rotation field theta = dv/dx, but exact point-moment in EB beam
    is best handled by splitting element at that point. We'll do that automatically by snapping x to a node.
    So here: return zeros (handled by node snapping).
    """
    return np.zeros(4)

def apply_end_release(k, f, release_i, release_j):
    """
    Condense out rotational DOF at released end(s) by setting its stiffness to zero moment transfer.
    Approach: static condensation on the released rotational DOF(s).
    DOF order: [v1, th1, v2, th2]
    release_i -> release th1
    release_j -> release th2
    """
    keep = [0,1,2,3]
    rel = []
    if release_i: rel.append(1)
    if release_j: rel.append(3)
    rel = sorted(rel)
    if not rel:
        return k, f

    keep = [d for d in range(4) if d not in rel]
    Kaa = k[np.ix_(keep, keep)]
    Kab = k[np.ix_(keep, rel)]
    Kba = k[np.ix_(rel, keep)]
    Kbb = k[np.ix_(rel, rel)]
    fa  = f[keep]
    fb  = f[rel]

    # If release, end moment = 0 => the released DOF has no resisting moment; enforce internal moment = 0
    # Condensation: da = solve( Kaa - Kab*Kbb^-1*Kba ) etc. Equivalent reduced stiffness:
    # Kred = Kaa - Kab*Kbb^-1*Kba, fred = fa - Kab*Kbb^-1*fb
    # (Kbb should be invertible for beam element; if numeric issues, regularize)
    try:
        Kbb_inv = np.linalg.inv(Kbb)
    except np.linalg.LinAlgError:
        Kbb_inv = np.linalg.pinv(Kbb)

    Kred = Kaa - Kab @ Kbb_inv @ Kba
    fred = fa - Kab @ Kbb_inv @ fb

    return Kred, fred, keep

def assemble_global(nodes_x, elements, E, I, loads, temp, settlements):
    """
    nodes_x: sorted array of node x
    elements: list of dict {i, j, release_i, release_j, E, I}
    loads: list of load dicts
    temp: list of temp gradient dicts
    settlements: dict node_index-> prescribed v
    """
    n = len(nodes_x)
    ndof = 2*n
    K = np.zeros((ndof, ndof), dtype=float)
    F = np.zeros(ndof, dtype=float)  # global nodal loads (upward +, moments +)

    # Element assembly
    for e in elements:
        i, j = e["i"], e["j"]
        xi, xj = nodes_x[i], nodes_x[j]
        L = xj - xi
        EI = e.get("E", E) * e.get("I", I)
        k_full = beam_k_local(EI, L)
        f_full = np.zeros(4)

        # Temperature gradients as imposed curvature (if any) for this element:
        # κ = α * (ΔT_top - ΔT_bot) / h
        # Equivalent nodal moments vector for uniform κ over element:
        # fe = EI*κ * [0, -1, 0, +1]
        for tg in temp:
            if tg["a"] <= xi + 1e-12 and tg["b"] >= xj - 1e-12:
                alpha = tg["alpha"]
                dT = tg["dT_top_minus_bot"]
                h = tg["depth_h"]
                kappa = alpha * dT / h
                f_full += (EI * kappa) * np.array([0.0, -1.0, 0.0, +1.0])

        # Distributed + point loads that fully cover this element segment (we pre-snap loads to nodes)
        for ld in loads:
            if ld["type"] == "udl":
                if abs(ld["a"] - xi) < 1e-9 and abs(ld["b"] - xj) < 1e-9:
                    f_full += consistent_load_udl(ld["w"], L)
            elif ld["type"] == "trap":
                if abs(ld["a"] - xi) < 1e-9 and abs(ld["b"] - xj) < 1e-9:
                    f_full += consistent_load_trap(ld["w1"], ld["w2"], L)
            elif ld["type"] == "point":
                if ld["a"] >= xi - 1e-12 and ld["a"] <= xj + 1e-12:
                    a = ld["a"] - xi
                    f_full += consistent_load_point(ld["P"], a, L)

        # Apply end releases (moment releases) by condensation if needed
        rel_i = bool(e.get("release_i", False))
        rel_j = bool(e.get("release_j", False))

        if rel_i or rel_j:
            Kred, fred, keep = apply_end_release(k_full, f_full, rel_i, rel_j)

            # Map reduced dofs back to global dofs
            dof_map_full = [2*i, 2*i+1, 2*j, 2*j+1]
            dof_map = [dof_map_full[idx] for idx in keep]

            # Assemble reduced
            for a_local, A in enumerate(dof_map):
                F[A] += fred[a_local]
                for b_local, B in enumerate(dof_map):
                    K[A, B] += Kred[a_local, b_local]
        else:
            dof_map = [2*i, 2*i+1, 2*j, 2*j+1]
            for a_local, A in enumerate(dof_map):
                F[A] += f_full[a_local]
                for b_local, B in enumerate(dof_map):
                    K[A, B] += k_full[a_local, b_local]

    # Point moments at nodes (handled as nodal moment load)
    for ld in loads:
        if ld["type"] == "moment":
            ni = ld["node"]
            F[2*ni + 1] += ld["M0"]

    # Prescribed settlements (v)
    prescribed = {}
    for ni, v in settlements.items():
        prescribed[2*ni] = v

    return K, F, prescribed

def solve_system(K, F, fixed_dofs, prescribed):
    """
    fixed_dofs: list of dof indices fixed to 0 unless also in prescribed.
    prescribed: dict dof-> value
    """
    ndof = len(F)
    all_prescribed = dict(prescribed)
    for d in fixed_dofs:
        if d not in all_prescribed:
            all_prescribed[d] = 0.0

    free = [i for i in range(ndof) if i not in all_prescribed]
    pres = sorted(all_prescribed.keys())

    Kff = K[np.ix_(free, free)]
    Kfp = K[np.ix_(free, pres)]
    Ff = F[free]
    dp = np.array([all_prescribed[i] for i in pres], dtype=float)

    # Kff * df = Ff - Kfp*dp
    rhs = Ff - Kfp @ dp

    try:
        df = np.linalg.solve(Kff, rhs)
    except np.linalg.LinAlgError:
        df = np.linalg.lstsq(Kff, rhs, rcond=None)[0]

    d = np.zeros(ndof, dtype=float)
    d[free] = df
    d[pres] = dp

    # reactions
    R = K @ d - F
    return d, R

def element_response(nodes_x, E, I, e, d_global, loads_on_element):
    """
    Returns sampled x, V(x), M(x) along element using:
    M = EI * d2v/dx2 (sign per DOF convention), V = dM/dx.
    For diagram purposes we compute internal forces from stiffness relation + subtract applied loads
    by integrating numerically from shape functions (simple & robust).
    """
    i, j = e["i"], e["j"]
    xi, xj = nodes_x[i], nodes_x[j]
    L = xj - xi
    EI = e.get("E", E) * e.get("I", I)

    dof = np.array([d_global[2*i], d_global[2*i+1], d_global[2*j], d_global[2*j+1]], dtype=float)

    # sample points
    xs = np.linspace(xi, xj, 80)
    xloc = xs - xi
    r = xloc / L

    # Hermite shape functions for v
    N1 = 1 - 3*r**2 + 2*r**3
    N2 = L*(r - 2*r**2 + r**3)
    N3 = 3*r**2 - 2*r**3
    N4 = L*(-r**2 + r**3)

    # second derivatives d2N/dx2 (from symbolic derivation)
    d2N1 = 6*(-L + 2*xloc)/L**3
    d2N2 = 2*(-2*L + 3*xloc)/L**2
    d2N3 = 6*( L - 2*xloc)/L**3
    d2N4 = 2*( -L + 3*xloc)/L**2

    kappa = d2N1*dof[0] + d2N2*dof[1] + d2N3*dof[2] + d2N4*dof[3]
    M = EI * kappa

    # Approx shear by numerical derivative
    V = np.gradient(M, xs)

    return xs, V, M

# =========================================================
# UI / Model builder
# =========================================================

st.title("General Beam Analyzer (Overhangs • Multi-span • Hinges • Settlements • Temperature • Moving loads)")
st.caption("Matrix stiffness / beam FE. Units are consistent (you choose). Upward forces positive; downward loads are entered positive and applied downward.")

with st.sidebar:
    st.header("Geometry & Properties")
    L = st.number_input("Total beam length", min_value=0.1, value=60.0, step=1.0)
    E = st.number_input("Elastic modulus E", min_value=1.0, value=29000.0, step=100.0)  # e.g. ksi
    I = st.number_input("Moment of inertia I", min_value=1e-9, value=5000.0, step=100.0)

    st.markdown("### Node locations")
    st.write("Provide x-positions. The app will sort them and use adjacent nodes as elements.")
    nodes_df = st.data_editor(
        pd.DataFrame({"x": [0.0, 20.0, 40.0, float(L)]}),
        num_rows="dynamic",
        use_container_width=True
    )

# Clean nodes
xs = sorted(set([float(x) for x in nodes_df["x"].dropna().tolist()]))
xs = [max(0.0, min(float(L), x)) for x in xs]
xs = sorted(set(xs))
if len(xs) < 2:
    st.error("Need at least two node locations.")
    st.stop()
if xs[0] != 0.0:
    xs = [0.0] + xs
if xs[-1] != float(L):
    xs = xs + [float(L)]
xs = sorted(set(xs))

# Supports / restraints
st.subheader("Supports / Restraints (at nodes)")
st.write("Set restraints per node. Common simple support = fix v, free θ. Fixed = fix v and θ. Free end = free v and θ.")
support_df = pd.DataFrame({
    "node_x": xs,
    "fix_v": [True] + [False]*(len(xs)-2) + [False],
    "fix_theta": [False]*len(xs),
    "settlement_v": [0.0]*len(xs),
})
support_df = st.data_editor(support_df, num_rows="fixed", use_container_width=True)

# Element releases / hinges
st.subheader("Internal hinges / moment releases")
st.write("Release moment at element ends. To make an internal hinge at a node, release the moment at that node for the adjacent elements (left end of right element AND right end of left element).")
elem_rows = []
for k in range(len(xs)-1):
    elem_rows.append({"i_x": xs[k], "j_x": xs[k+1], "release_i": False, "release_j": False})
elem_df = st.data_editor(pd.DataFrame(elem_rows), num_rows="fixed", use_container_width=True)

# Loads
st.subheader("Loads")
tabP, tabU, tabT, tabM = st.tabs(["Point loads", "UDL", "Trapezoid", "Point moments"])

with tabP:
    st.write("Point load P at x (downward positive).")
    dfP = st.data_editor(pd.DataFrame([{"P": 10.0, "x": L/2}]), num_rows="dynamic", use_container_width=True)

with tabU:
    st.write("UDL w over [a,b] (downward positive).")
    dfU = st.data_editor(pd.DataFrame([{"w": 0.5, "a": 10.0, "b": 30.0}]), num_rows="dynamic", use_container_width=True)

with tabT:
    st.write("Trapezoid load from w1 at a to w2 at b (downward positive).")
    dfT = st.data_editor(pd.DataFrame([{"w1": 0.0, "w2": 1.0, "a": 0.0, "b": float(L)}]), num_rows="dynamic", use_container_width=True)

with tabM:
    st.write("Point moment M0 at x (positive adds + to nodal θ equilibrium). For best accuracy, put moments at a node x.")
    dfM = st.data_editor(pd.DataFrame([{"M0": 0.0, "x": L/2}]), num_rows="dynamic", use_container_width=True)

# Temperature
st.subheader("Temperature gradients (through-depth)")
st.write("Uniform temperature gradient over [a,b] causes imposed curvature κ = α(ΔT_top−ΔT_bot)/h. The app converts this to equivalent nodal moments for each fully covered element.")
temp_df = st.data_editor(
    pd.DataFrame([{"a": 0.0, "b": float(L), "alpha": 6.5e-6, "dT_top_minus_bot": 0.0, "depth_h": 36.0}]),
    num_rows="dynamic",
    use_container_width=True
)

# Moving load
st.subheader("Moving load (envelope)")
mv = st.checkbox("Compute moving point-load envelope", value=False)
mvP = st.number_input("Moving load magnitude P (downward +)", value=20.0, step=1.0, disabled=not mv)
mv_step = st.number_input("Step size along beam", value=1.0, step=0.5, disabled=not mv)

# =========================================================
# Preprocess: snap load breakpoints to nodes by inserting nodes at load a/b/x
# (FE is most accurate when load changes occur at nodes; we auto-refine)
# =========================================================
def snap_and_refine_nodes(xs, L, dfP, dfU, dfT, dfM, temp_df):
    pts = set(xs)
    for _, r in dfP.iterrows():
        if pd.notna(r.get("x")): pts.add(float(r["x"]))
    for _, r in dfU.iterrows():
        if pd.notna(r.get("a")) and pd.notna(r.get("b")):
            pts.add(float(r["a"])); pts.add(float(r["b"]))
    for _, r in dfT.iterrows():
        if pd.notna(r.get("a")) and pd.notna(r.get("b")):
            pts.add(float(r["a"])); pts.add(float(r["b"]))
    for _, r in dfM.iterrows():
        if pd.notna(r.get("x")): pts.add(float(r["x"]))
    for _, r in temp_df.iterrows():
        if pd.notna(r.get("a")) and pd.notna(r.get("b")):
            pts.add(float(r["a"])); pts.add(float(r["b"]))
    pts = [max(0.0, min(float(L), p)) for p in pts]
    return sorted(set(pts))

xs_ref = snap_and_refine_nodes(xs, L, dfP, dfU, dfT, dfM, temp_df)

# Map old support table onto refined nodes by nearest x match
def map_supports_to_nodes(xs_ref, support_df):
    s = {}
    for _, r in support_df.iterrows():
        x = float(r["node_x"])
        s[x] = (bool(r["fix_v"]), bool(r["fix_theta"]), float(r["settlement_v"]))
    fix_v = []
    fix_t = []
    sett = []
    for x in xs_ref:
        if x in s:
            fv, ft, sv = s[x]
        else:
            fv, ft, sv = (False, False, 0.0)
        fix_v.append(fv); fix_t.append(ft); sett.append(sv)
    return fix_v, fix_t, sett

fix_v_ref, fix_t_ref, sett_ref = map_supports_to_nodes(xs_ref, support_df)

# Element releases: we only keep releases where original element existed.
# If we inserted new nodes inside an element, releases default False on new element ends.
release_map = {}
for _, r in elem_df.iterrows():
    release_map[(float(r["i_x"]), float(r["j_x"]))] = (bool(r["release_i"]), bool(r["release_j"]))

elements = []
for k in range(len(xs_ref)-1):
    xi, xj = xs_ref[k], xs_ref[k+1]
    rel_i, rel_j = release_map.get((xi, xj), (False, False))
    elements.append({"i": k, "j": k+1, "release_i": rel_i, "release_j": rel_j})

# Loads: split UDL/trap to element-aligned segments
loads = []

# point loads
for _, r in dfP.iterrows():
    if pd.isna(r.get("P")) or pd.isna(r.get("x")): 
        continue
    loads.append({"type": "point", "P": float(r["P"]), "a": float(r["x"])})

# UDL -> element segments
for _, r in dfU.iterrows():
    if any(pd.isna(r.get(k)) for k in ["w","a","b"]): 
        continue
    w = float(r["w"])
    a = max(0.0, min(float(L), float(r["a"])))
    b = max(0.0, min(float(L), float(r["b"])))
    a, b = min(a,b), max(a,b)
    if b - a < 1e-12: 
        continue
    for k in range(len(xs_ref)-1):
        xi, xj = xs_ref[k], xs_ref[k+1]
        if xi >= a - 1e-12 and xj <= b + 1e-12:
            loads.append({"type":"udl","w":w,"a":xi,"b":xj})

# Trapezoid -> element segments (linear interpolation per segment)
for _, r in dfT.iterrows():
    if any(pd.isna(r.get(k)) for k in ["w1","w2","a","b"]): 
        continue
    w1 = float(r["w1"]); w2 = float(r["w2"])
    a = max(0.0, min(float(L), float(r["a"])))
    b = max(0.0, min(float(L), float(r["b"])))
    a, b = min(a,b), max(a,b)
    if b - a < 1e-12: 
        continue
    for k in range(len(xs_ref)-1):
        xi, xj = xs_ref[k], xs_ref[k+1]
        if xi >= a - 1e-12 and xj <= b + 1e-12:
            # linear variation across [a,b]
            def w_at(x):
                if abs(b-a) < 1e-12: return w1
                t = (x-a)/(b-a)
                return w1 + t*(w2-w1)
            loads.append({"type":"trap","w1":w_at(xi),"w2":w_at(xj),"a":xi,"b":xj})

# Point moments: snap to nearest node
for _, r in dfM.iterrows():
    if pd.isna(r.get("M0")) or pd.isna(r.get("x")):
        continue
    x0 = float(r["x"])
    M0 = float(r["M0"])
    ni = int(np.argmin([abs(x-x0) for x in xs_ref]))
    loads.append({"type":"moment","M0":M0,"node":ni})

# Temperature gradients
temp = []
for _, r in temp_df.iterrows():
    if any(pd.isna(r.get(k)) for k in ["a","b","alpha","dT_top_minus_bot","depth_h"]):
        continue
    a = max(0.0, min(float(L), float(r["a"])))
    b = max(0.0, min(float(L), float(r["b"])))
    a, b = min(a,b), max(a,b)
    if b - a < 1e-12:
        continue
    temp.append({
        "a": a, "b": b,
        "alpha": float(r["alpha"]),
        "dT_top_minus_bot": float(r["dT_top_minus_bot"]),
        "depth_h": float(r["depth_h"])
    })

# Settlements dict
settlements = {}
for i, x in enumerate(xs_ref):
    if abs(sett_ref[i]) > 0:
        settlements[i] = float(sett_ref[i])

# Fixed DOFs
fixed = []
for i in range(len(xs_ref)):
    if fix_v_ref[i]:
        fixed.append(2*i)
    if fix_t_ref[i]:
        fixed.append(2*i+1)

# =========================================================
# Solve main case
# =========================================================
K, F, prescribed = assemble_global(xs_ref, elements, E, I, loads, temp, settlements)
d, R = solve_system(K, F, fixed, prescribed)

# =========================================================
# Postprocess: diagrams
# =========================================================
st.divider()
st.subheader("Results")

# Reactions summary at restrained DOFs
rx_rows = []
for i, x in enumerate(xs_ref):
    if (2*i in fixed) or (2*i in prescribed):
        rx_rows.append({"node_x": x, "Reaction_V": R[2*i]})
    if (2*i+1 in fixed) or (2*i+1 in prescribed):
        rx_rows.append({"node_x": x, "Reaction_M": R[2*i+1]})
if rx_rows:
    st.write("**Reactions (upward +, moment +):**")
    st.dataframe(pd.DataFrame(rx_rows), use_container_width=True)

# Displacements
disp_df = pd.DataFrame({
    "node_x": xs_ref,
    "v": [d[2*i] for i in range(len(xs_ref))],
    "theta": [d[2*i+1] for i in range(len(xs_ref))]
})
st.write("**Nodal displacements/rotations:**")
st.dataframe(disp_df, use_container_width=True)

# Build full beam diagram by stitching element samples
X_all, V_all, M_all = [], [], []
for e in elements:
    xs_e, V_e, M_e = element_response(xs_ref, E, I, e, d, loads)
    if len(X_all) and abs(xs_e[0] - X_all[-1]) < 1e-9:
        xs_e, V_e, M_e = xs_e[1:], V_e[1:], M_e[1:]
    X_all.extend(xs_e.tolist())
    V_all.extend(V_e.tolist())
    M_all.extend(M_e.tolist())

X_all = np.array(X_all)
V_all = np.array(V_all)
M_all = np.array(M_all)

col1, col2 = st.columns(2)
with col1:
    fig = plt.figure()
    plt.plot(X_all, V_all)
    plt.axhline(0.0)
    plt.xlabel("x")
    plt.ylabel("V(x)")
    plt.title("Shear Diagram")
    st.pyplot(fig, clear_figure=True)

with col2:
    fig = plt.figure()
    plt.plot(X_all, M_all)
    plt.axhline(0.0)
    plt.xlabel("x")
    plt.ylabel("M(x)")
    plt.title("Moment Diagram")
    st.pyplot(fig, clear_figure=True)

st.write(f"**Max M** = {np.max(M_all):.6g} at x ≈ {X_all[int(np.argmax(M_all))]:.6g}")
st.write(f"**Min M** = {np.min(M_all):.6g} at x ≈ {X_all[int(np.argmin(M_all))]:.6g}")

# =========================================================
# Moving load envelope (point load)
# =========================================================
if mv:
    st.divider()
    st.subheader("Moving Load Envelope (point load)")

    step = max(0.1, float(mv_step))
    positions = np.arange(0.0, float(L)+1e-9, step)

    Mmax = np.full_like(X_all, -1e100, dtype=float)
    Mmin = np.full_like(X_all, +1e100, dtype=float)

    for xp in positions:
        loads_mv = [ld for ld in loads if ld["type"] != "point"]  # remove existing point loads from envelope run
        loads_mv.append({"type": "point", "P": float(mvP), "a": float(xp)})

        K2, F2, prescribed2 = assemble_global(xs_ref, elements, E, I, loads_mv, temp, settlements)
        d2, _ = solve_system(K2, F2, fixed, prescribed2)

        X_tmp, M_tmp = [], []
        for e in elements:
            xs_e, _, M_e = element_response(xs_ref, E, I, e, d2, loads_mv)
            if len(X_tmp) and abs(xs_e[0] - X_tmp[-1]) < 1e-9:
                xs_e, M_e = xs_e[1:], M_e[1:]
            X_tmp.extend(xs_e.tolist())
            M_tmp.extend(M_e.tolist())

        M_tmp = np.array(M_tmp)
        Mmax = np.maximum(Mmax, M_tmp)
        Mmin = np.minimum(Mmin, M_tmp)

    fig = plt.figure()
    plt.plot(X_all, Mmax)
    plt.plot(X_all, Mmin)
    plt.axhline(0.0)
    plt.xlabel("x")
    plt.ylabel("M envelope")
    plt.title("Moment Envelope (Moving Point Load)")
    st.pyplot(fig, clear_figure=True)

st.divider()
st.caption("Notes: This is vertical bending only (Euler–Bernoulli). For best accuracy, load breakpoints are auto-snapped to nodes. Internal hinges are modeled as moment releases at element ends.")
