import streamlit as st
import pulp
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Programmation Linéaire - Approche Graphique", layout="centered")
st.title("Résolution Graphique d'un Programme Linéaire")
st.write("Résolvez un problème d'optimisation à deux variables ($x \ge 0, y \ge 0$) avec **PuLP**.")

# --- 1. Saisie de la fonction objectif ---
st.header("1. Fonction Objectif")
col1, col2, col3 = st.columns(3)
with col1:
    sens = st.selectbox("Objectif", ["Maximiser", "Minimiser"])
with col2:
    c_x = st.number_input("Coefficient de x", value=3.0)
with col3:
    c_y = st.number_input("Coefficient de y", value=5.0)

# --- 2. Saisie des contraintes ---
st.header("2. Contraintes ($ax + by \le / \ge c$)")
nb_contraintes = st.number_input("Nombre de contraintes", min_value=1, max_value=8, value=3, step=1)

contraintes = []
for i in range(int(nb_contraintes)):
    st.subheader(f"Contrainte {i+1}")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        a = st.number_input(f"a{i+1} (x)", value=1.0 if i==0 else (0.0 if i==1 else 3.0), key=f"a_{i}")
    with c2:
        b = st.number_input(f"b{i+1} (y)", value=0.0 if i==0 else (2.0 if i==1 else 2.0), key=f"b_{i}")
    with c3:
        op = st.selectbox("Signe", ["<=", ">=", "="], key=f"op_{i}")
    with c4:
        rhs = st.number_input(f"Second membre c{i+1}", value=4.0 if i==0 else (12.0 if i==1 else 18.0), key=f"rhs_{i}")
    contraintes.append((a, b, op, rhs))

# --- 3. Résolution avec PuLP ---
if st.button("Résoudre et Tracer"):
    sense_pulp = pulp.LpMaximize if sens == "Maximiser" else pulp.LpMinimize
    prob = pulp.LpProblem("PL_Graphique", sense_pulp)

    x = pulp.LpVariable("x", lowBound=0)
    y = pulp.LpVariable("y", lowBound=0)

    # Objectif
    prob += c_x * x + c_y * y, "Z"

    # Contraintes
    for idx, (a, b, op, rhs) in enumerate(contraintes):
        if op == "<=":
            prob += (a * x + b * y <= rhs), f"C{idx+1}"
        elif op == ">=":
            prob += (a * x + b * y >= rhs), f"C{idx+1}"
        else:
            prob += (a * x + b * y == rhs), f"C{idx+1}"

    prob.solve()
    statut = pulp.LpStatus[prob.status]

    st.header("3. Résultats")
    if statut == "Optimal":
        x_opt = pulp.value(x)
        y_opt = pulp.value(y)
        z_opt = pulp.value(prob.objective)
        st.success(f"**Solution Optimale trouvée !** $Z = {z_opt:.2f}$ pour $x = {x_opt:.2f}$ et $y = {y_opt:.2f}$")
    else:
        st.error(f"Statut du problème : **{statut}** (Pas de solution optimale unique bornée).")
        x_opt, y_opt = None, None

    # --- 4. Représentation Graphique ---
    st.header("4. Approche Graphique")
    
    # Déterminer les bornes du graphique
    max_val = 10.0
    for a, b, op, rhs in contraintes:
        if a > 0 and rhs > 0:
            max_val = max(max_val, (rhs / a) * 1.2)
        if b > 0 and rhs > 0:
            max_val = max(max_val, (rhs / b) * 1.2)
    if x_opt is not None:
        max_val = max(max_val, x_opt * 1.3, y_opt * 1.3)

    x_vals = np.linspace(0, max_val, 400)
    fig, ax = plt.subplots(figsize=(8, 6))

    # Tracer chaque droite de contrainte
    for idx, (a, b, op, rhs) in enumerate(contraintes):
        label = f"{a}x + {b}y {op} {rhs}"
        if b != 0:
            y_vals = (rhs - a * x_vals) / b
            ax.plot(x_vals, y_vals, label=label)
        elif a != 0:
            ax.axvline(x=rhs / a, linestyle="--", label=label)

    # Hachurer la zone réalisable (grille de points)
    X, Y = np.meshgrid(np.linspace(0, max_val, 300), np.linspace(0, max_val, 300))
    feasible = np.ones(X.shape, dtype=bool)
    for a, b, op, rhs in contraintes:
        if op == "<=":
            feasible &= (a * X + b * Y <= rhs + 1e-5)
        elif op == ">=":
            feasible &= (a * X + b * Y >= rhs - 1e-5)
        else:
            feasible &= np.isclose(a * X + b * Y, rhs, atol=max_val*0.02)

    ax.imshow(feasible.astype(int), extent=(0, max_val, 0, max_val), origin="lower", cmap="Greens", alpha=0.25, aspect="auto")

    # Afficher le point optimal et la droite iso-valeur
    if x_opt is not None:
        ax.scatter([x_opt], [y_opt], color="red", zorder=5, s=80, label=f"Optimum ({x_opt:.2f}, {y_opt:.2f})")
        if c_y != 0:
            y_obj = (z_opt - c_x * x_vals) / c_y
            ax.plot(x_vals, y_obj, "r--", alpha=0.7, label=f"Objectif Z = {z_opt:.2f}")

    ax.set_xlim(0, max_val)
    ax.set_ylim(0, max_val)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")
    st.pyplot(fig)
