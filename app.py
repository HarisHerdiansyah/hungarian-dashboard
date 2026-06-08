import streamlit as st
import numpy as np
import pandas as pd

# import plotly.express as px
from scipy.optimize import linear_sum_assignment

# ==========================================
# SESSION STATE MANAGEMENT
# ==========================================


def init_session_state():
    if "matrix" not in st.session_state:
        np.random.seed(42)
        st.session_state.matrix = np.array(
            [np.random.permutation(13) + 1 for _ in range(13)]
        )
    if "lecturers" not in st.session_state:
        st.session_state.lecturers = [f"Dosen {i}" for i in range(1, 14)]
    if "courses" not in st.session_state:
        st.session_state.courses = [
            "Algoritma Pemograman",
            "Operational Research",
            "Object Oriented Programming",
            "Kalkulus",
            "Logika Informatika",
            "Aljabar Linear",
            "Matematika Diskret",
            "Statistika",
            "Artificial Intelligence",
            "Metode Numerik",
            "Sistem Informasi",
            "Analisis Algoritma",
            "Etika Profesi",
        ]
    if "optimization_result" not in st.session_state:
        st.session_state.optimization_result = None


def randomize_matrix():
    st.session_state.matrix = np.array(
        [np.random.permutation(13) + 1 for _ in range(13)]
    )
    st.session_state.optimization_result = None


def reset_matrix():
    np.random.seed(42)
    st.session_state.matrix = np.array(
        [np.random.permutation(13) + 1 for _ in range(13)]
    )
    st.session_state.optimization_result = None
    st.session_state.optimization_result = None


# ==========================================
# HUNGARIAN ALGORITHM LOGIC
# ==========================================


def solve_assignment(cost_matrix, lecturers, courses):
    """
    1. Row Reduction:    Subtract row minimum from each row
    2. Column Reduction: Subtract column minimum from each column
    3. Zero Covering:    Cover all zeros with minimum lines
    4. Matrix Adjustment: If lines < n, modify matrix and repeat
    5. Optimal Assignment: Select one independent zero per row/column

    Parameters:
        cost_matrix : np.ndarray (13,13) - Preference scores (lower=better)
        lecturers   : list - 13 lecturer names
        courses     : list - 13 course names

    Returns:
        dict containing assignments, total_cost, and index mappings
    """
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    total_cost = int(cost_matrix[row_ind, col_ind].sum())

    assignments = []
    for r, c in zip(row_ind, col_ind):
        assignments.append(
            {
                "Lecturer": lecturers[r],
                "Assigned Course": courses[c],
                "Preference Score": int(cost_matrix[r, c]),
                "Row": r,
                "Col": c,
            }
        )

    return {
        "assignments": assignments,
        "total_cost": total_cost,
        "row_ind": row_ind,
        "col_ind": col_ind,
    }


# ==========================================
# UI RENDERING
# ==========================================


def render_header():
    st.set_page_config(
        page_title="Hungarian Assignment System",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("Lecturer Course Assignment System")
    st.subheader("Hungarian Method")


def render_sidebar():
    st.sidebar.header("Simulation Controls")

    # Randomization controls
    st.sidebar.markdown("###  Randomization")
    c1, c2 = st.sidebar.columns(2)
    with c1:
        if st.button("Randomize", use_container_width=True, on_click=randomize_matrix):
            st.rerun()
    with c2:
        if st.button("Reset", use_container_width=True, on_click=reset_matrix):
            st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Current Matrix Stats")
    mat = st.session_state.matrix
    st.sidebar.metric("Shape", f"{mat.shape[0]}×{mat.shape[1]}")
    st.sidebar.metric("Minimum Score", int(mat.min()))
    st.sidebar.metric("Maximum Score", int(mat.max()))
    st.sidebar.metric("Average Score", round(float(mat.mean()), 2))

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Import / Export")

    # Export current matrix
    matrix_df = pd.DataFrame(
        mat, index=st.session_state.lecturers, columns=st.session_state.courses
    )
    csv_data = matrix_df.to_csv().encode("utf-8")
    st.sidebar.download_button(
        "Download Matrix",
        data=csv_data,
        file_name="preference_matrix.csv",
        mime="text/csv",
        use_container_width=True,
    )

    # Upload custom matrix
    uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        try:
            df_up = pd.read_csv(uploaded, index_col=0)
            if df_up.shape == (13, 13):
                st.session_state.matrix = df_up.values
                st.session_state.lecturers = list(df_up.index)
                st.session_state.courses = list(df_up.columns)
                st.session_state.optimization_result = None
                st.sidebar.success("Upload successful!")
                st.rerun()
            else:
                st.sidebar.error("CSV must be 13×13")
        except Exception as e:
            st.sidebar.error(f"Error: {e}")


def render_matrix_input():
    st.write("### Step 1: Lecturer Preference Matrix (Cost Matrix)")
    st.caption(
        "Double-click any cell to manually edit. Lower values = higher preference."
    )

    # Create editable dataframe from session state
    df = pd.DataFrame(
        st.session_state.matrix,
        index=st.session_state.lecturers,
        columns=st.session_state.courses,
    )

    # st.data_editor allows inline editing and returns the modified dataframe
    edited_df = st.data_editor(
        df, use_container_width=True, num_rows="fixed", key="preference_editor"
    )

    # CRITICAL: Sync manual edits back to session state so they persist
    if not edited_df.equals(df):
        st.session_state.matrix = edited_df.values
        st.session_state.optimization_result = None  # Invalidate old results


def render_results():
    st.write("---")

    # Run button
    col_btn, _ = st.columns([1, 3])
    with col_btn:
        if st.button(
            "Run Hungarian Optimization", type="primary", use_container_width=True
        ):
            with st.spinner("Executing Kuhn-Munkres algorithm..."):
                result = solve_assignment(
                    st.session_state.matrix,
                    st.session_state.lecturers,
                    st.session_state.courses,
                )
                st.session_state.optimization_result = result

    # Display results
    if st.session_state.optimization_result:
        res = st.session_state.optimization_result
        st.write("### Step 2: Optimal Assignment Results")
        st.success(
            "Mathematical optimum achieved! Each lecturer assigned exactly one unique course."
        )

        col_left, col_right = st.columns([3, 1])

        with col_left:
            # Results table
            df_res = pd.DataFrame(res["assignments"])
            st.dataframe(
                df_res[["Lecturer", "Assigned Course", "Preference Score"]],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Preference Score": st.column_config.NumberColumn(
                        "Score", help="Lower = Better", format="%d"
                    )
                },
            )

        with col_right:
            # Metrics
            st.metric(
                "Total Cost (Z)", res["total_cost"], help="Sum of all assigned scores"
            )
            avg = res["total_cost"] / len(res["assignments"])
            st.metric("Average Cost", round(avg, 2))

            # Score distribution
            scores = [a["Preference Score"] for a in res["assignments"]]
            dist = pd.Series(scores).value_counts().sort_index()
            st.write("**Score Distribution**")
            st.bar_chart(dist)

            # Export results
            csv_res = df_res.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Results",
                data=csv_res,
                file_name="optimal_assignments.csv",
                mime="text/csv",
                use_container_width=True,
            )


def main():
    init_session_state()
    render_header()
    render_sidebar()
    render_matrix_input()
    render_results()
    st.write("---")


if __name__ == "__main__":
    main()
