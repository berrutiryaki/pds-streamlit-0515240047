import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="Cybersecurity Intrusion Detection", layout="wide")

DATA_PATH = "data/cybersecurity_intrusion_data.csv"
KAGGLE_URL = "https://www.kaggle.com/datasets/dnkumars/cybersecurity-intrusion-detection-dataset"
TARGET = "attack_detected"
ID_COL = "session_id"
CAT_COLS = ["protocol_type", "encryption_used", "browser_type"]
NUM_COLS = [
    "network_packet_size",
    "login_attempts",
    "session_duration",
    "ip_reputation_score",
    "failed_logins",
    "unusual_time_access",
]
# Consistent palette: Normal = blue, Attack = red
C_NORMAL, C_ATTACK = "#2E86AB", "#D1495B"
PALETTE = {0: C_NORMAL, 1: C_ATTACK}
LABELS = {0: "Normal", 1: "Attack"}
sns.set_theme(style="whitegrid")


# ----------------------------------------------------------------- data/model
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def train_model():
    df = load_data()
    X = df.drop(columns=[TARGET, ID_COL])[NUM_COLS + CAT_COLS]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pre = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), NUM_COLS),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CAT_COLS,
            ),
        ]
    )
    model = Pipeline(
        [
            ("preprocess", pre),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    # Feature importance: fitted strictly on the training set.
    names = list(model.named_steps["preprocess"].get_feature_names_out())
    names = [n.replace("num__", "").replace("cat__", "") for n in names]
    imp = pd.DataFrame(
        {"feature": names, "importance": model.named_steps["clf"].feature_importances_}
    ).sort_values("importance", ascending=False).reset_index(drop=True)
    return model, X_train, X_test, y_train, y_test, acc, cm, imp


df = load_data()
model, X_train, X_test, y_train, y_test, acc, cm, imp_df = train_model()
err = 1 - acc

# -------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🛡️ Model Summary")
    st.markdown("**Model:** Random Forest Classifier")
    st.metric("Test Accuracy", f"{acc:.4f}")
    st.metric("Test Error Rate (1 - accuracy)", f"{err:.4f}")
    st.caption(
        "Train/test split: 80/20, `random_state=42`, `stratify=y`. "
        f"Train rows: {len(X_train)}, test rows: {len(X_test)}."
    )

st.title("🛡️ Cybersecurity Intrusion Detection")

tabs = st.tabs(
    [
        "Data Overview",
        "Data Visualization",
        "Data Pre-processing",
        "Feature Importance",
        "Classification Model",
        "Make a Prediction",
    ]
)

# ============================================================== TAB 1 OVERVIEW
with tabs[0]:
    st.header("Cybersecurity Intrusion Detection Dataset")
    st.markdown(f"Source: [Kaggle - Cybersecurity Intrusion Detection Dataset by dnkumars]({KAGGLE_URL})")
    st.subheader("The real-world problem")
    st.write(
        "Organizations constantly face malicious activity on their networks, such as brute-force logins, "
        "credential stuffing and abnormal traffic. This project detects network intrusions from traffic "
        "characteristics and user login behavior. It matters today because attacks are increasingly "
        "automated and the volume of network sessions is far too large for humans to inspect manually. "
        "Security Operations Center (SOC) analysts, IT security teams and organizations in general benefit "
        "from a model that flags suspicious sessions so they can focus on the highest-risk events."
    )
    st.subheader("What the data represents")
    st.markdown(
        f"""
- **Each row** is one network session.
- **Target variable:** `{TARGET}` (0 = Normal, 1 = Attack).
- **Identifier:** `{ID_COL}` is only an ID, so it is **dropped before modeling**.
- **Predictive variables (9):** `network_packet_size`, `protocol_type`, `login_attempts`, `session_duration`,
  `encryption_used`, `ip_reputation_score`, `failed_logins`, `browser_type`, `unusual_time_access`.
"""
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Predictive features", len(NUM_COLS) + len(CAT_COLS))

    st.subheader("Data preview")
    st.dataframe(df.head(20), width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Data types")
        dt = pd.DataFrame(
            {"column": df.columns, "dtype": df.dtypes.astype(str).values, "missing": df.isna().sum().values}
        )
        st.dataframe(dt, width="stretch", hide_index=True)
    with col_b:
        st.subheader("Target class distribution")
        vc = df[TARGET].value_counts().sort_index()
        dist = pd.DataFrame(
            {
                "class": [LABELS[i] for i in vc.index],
                "count": vc.values,
                "percent": (vc.values / len(df) * 100).round(2),
            }
        )
        st.dataframe(dist, width="stretch", hide_index=True)
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.bar(dist["class"], dist["count"], color=[C_NORMAL, C_ATTACK])
        ax.set_ylabel("Number of sessions")
        ax.set_title("Class distribution")
        st.pyplot(fig)
        plt.close(fig)
    st.subheader("Summary statistics (numeric columns)")
    st.dataframe(df.describe().T, width="stretch")

# ======================================================== TAB 2 VISUALIZATION
with tabs[1]:
    st.header("Data Visualization")
    numeric_options = [c for c in NUM_COLS]
    df_plot = df.copy()
    df_plot["class"] = df_plot[TARGET].map(LABELS)

    # --- Box plot
    st.subheader("1. Box plot across target classes")
    box_feat = st.selectbox(
        "Numeric variable", numeric_options, index=numeric_options.index("ip_reputation_score"), key="box"
    )
    left, right = st.columns([3, 2])
    with left:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df_plot, x="class", y=box_feat, order=["Normal", "Attack"],
                    palette=[C_NORMAL, C_ATTACK], hue="class", legend=False, ax=ax)
        ax.set_title(f"{box_feat} by class")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        med = df.groupby(TARGET)[box_feat].median()
        mean = df.groupby(TARGET)[box_feat].mean()
        diff = med[1] - med[0]
        direction = "higher" if diff > 0 else ("lower" if diff < 0 else "the same")
        st.write(
            f"The median `{box_feat}` is **{med[0]:.3f}** for Normal sessions and **{med[1]:.3f}** for Attack "
            f"sessions (means: {mean[0]:.3f} vs. {mean[1]:.3f}). Attack sessions therefore have a {direction} "
            f"typical value. The box shows the middle 50% of sessions and the dots are outliers. "
            + ("The boxes overlap strongly, so this feature alone separates the classes only weakly."
               if abs(diff) < 0.1 * (df[box_feat].std() + 1e-9)
               else "The shift between the boxes suggests this feature carries useful signal.")
        )

    # --- Histogram
    st.subheader("2. Histogram of a numeric variable")
    hist_feat = st.selectbox(
        "Numeric variable", numeric_options, index=numeric_options.index("session_duration"), key="hist"
    )
    left, right = st.columns([3, 2])
    with left:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(df[hist_feat], bins=30, kde=True, color=C_NORMAL, ax=ax)
        ax.axvline(df[hist_feat].median(), color=C_ATTACK, linestyle="--", label="median")
        ax.legend()
        ax.set_title(f"Distribution of {hist_feat}")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        s = df[hist_feat]
        skew = s.skew()
        shape = ("right-skewed (a long tail of large values)" if skew > 0.5
                 else "left-skewed" if skew < -0.5 else "roughly symmetric")
        st.write(
            f"`{hist_feat}` ranges from **{s.min():.3f}** to **{s.max():.3f}**, with a mean of "
            f"**{s.mean():.3f}** and a median of **{s.median():.3f}** (dashed line). The distribution is "
            f"{shape} (skewness = {skew:.2f}). Knowing the shape helps us judge outliers and why a "
            "robust, tree-based model is a good fit."
        )

    # --- Scatter
    st.subheader("3. Scatter plot colored by target")
    sc1, sc2 = st.columns(2)
    x_feat = sc1.selectbox("X axis", numeric_options, index=numeric_options.index("network_packet_size"), key="sx")
    y_feat = sc2.selectbox("Y axis", numeric_options, index=numeric_options.index("ip_reputation_score"), key="sy")
    left, right = st.columns([3, 2])
    with left:
        samp = df_plot.sample(min(2000, len(df_plot)), random_state=42)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=samp, x=x_feat, y=y_feat, hue="class", hue_order=["Normal", "Attack"],
                        palette=[C_NORMAL, C_ATTACK], alpha=0.5, s=20, ax=ax)
        ax.set_title(f"{y_feat} vs. {x_feat} (sample of {len(samp)})")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        g = df.groupby(TARGET)[[x_feat, y_feat]].mean()
        corr = df[x_feat].corr(df[y_feat])
        st.write(
            f"Average `{x_feat}`: **{g.loc[0, x_feat]:.2f}** (Normal) vs. **{g.loc[1, x_feat]:.2f}** (Attack). "
            f"Average `{y_feat}`: **{g.loc[0, y_feat]:.2f}** (Normal) vs. **{g.loc[1, y_feat]:.2f}** (Attack). "
            f"The correlation between the two variables is **{corr:.2f}**. "
            "If the colors are heavily mixed, no single pair of features separates the classes, which is "
            "why a model combining all features is needed."
        )

# ===================================================== TAB 3 PRE-PROCESSING
with tabs[2]:
    st.header("Data Pre-processing")

    st.info(
        "**Data leakage prevention:** all learned transformations (median imputation, constant imputation, "
        "one-hot encoding) and the feature importance are fitted **only on `X_train`** inside a scikit-learn "
        "`Pipeline`. The test set is only transformed with what was learned from the training data, so no "
        "information from the test set reaches the model. The Before/After views below are for illustration."
    )

    # Step 1
    st.subheader("Step 1 - Drop the identifier column (`session_id`)")
    st.write(
        "`session_id` is a unique label for each session. It has no predictive meaning and could only let a "
        "model memorize rows, so it is removed together with the target to form `X`."
    )
    b, a = st.columns(2)
    b.markdown(f"**Before** ({df.shape[1]} columns)")
    b.dataframe(df.head(5), width="stretch")
    X_all = df.drop(columns=[TARGET, ID_COL])
    a.markdown(f"**After** ({X_all.shape[1]} predictive columns)")
    a.dataframe(X_all.head(5), width="stretch")

    # Step 2
    st.subheader("Step 2 - Missing value inspection and handling")
    miss_before = df.drop(columns=[ID_COL]).isna().sum()
    filled = df.copy()
    filled["encryption_used"] = filled["encryption_used"].fillna("None")
    miss_after = filled.drop(columns=[ID_COL]).isna().sum()
    mt = pd.DataFrame({"missing before": miss_before, "missing after": miss_after})
    b, a = st.columns([3, 2])
    with b:
        st.dataframe(mt, width="stretch")
    with a:
        cols_with_missing = miss_before[miss_before > 0].index.tolist()
        st.write(
            f"Columns with missing values: **{', '.join(cols_with_missing) if cols_with_missing else 'none'}**. "
            "In `encryption_used`, a missing entry means no encryption was used, so we fill it with the "
            "category `\"None\"`. All other columns have **zero** missing values. In the final pipeline "
            "the numeric columns still get a median imputer as a safety net for unseen data."
        )
    fig, ax = plt.subplots(figsize=(6, 3))
    x = np.arange(len(mt))
    ax.bar(x - 0.2, mt["missing before"], 0.4, label="Before", color=C_ATTACK)
    ax.bar(x + 0.2, mt["missing after"], 0.4, label="After", color=C_NORMAL)
    ax.set_xticks(x)
    ax.set_xticklabels(mt.index, rotation=45, ha="right")
    ax.set_ylabel("Missing values")
    ax.legend()
    st.pyplot(fig)

    plt.close(fig)
    # Step 3
    st.subheader("Step 3 - Correlation analysis of numeric variables")
    corr_mat = df[NUM_COLS + [TARGET]].corr()
    left, right = st.columns([3, 2])
    with left:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
        ax.set_title("Correlation heatmap")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        feat_corr = corr_mat.drop(index=[TARGET], columns=[TARGET])
        pairs = feat_corr.where(~np.eye(len(feat_corr), dtype=bool)).abs().stack().sort_values(ascending=False)
        (f1, f2), top_val = pairs.index[0], pairs.iloc[0]
        tcorr = corr_mat[TARGET].drop(TARGET)
        strongest = tcorr.abs().idxmax()
        st.write(
            f"The strongest correlation between two predictors is **{f1}** and **{f2}** "
            f"(|r| = {top_val:.2f}). "
            + ("This is low, so there is no serious redundancy between numeric features. "
               if top_val < 0.5 else "This is high, so these features partly carry the same information. ")
            + f"The numeric feature most correlated with the target is **{strongest}** "
              f"(r = {tcorr[strongest]:.2f}). Linear correlations with the target are modest overall, which "
              "suggests that non-linear interactions matter and motivates a tree-based model."
        )

    # Step 4
    st.subheader("Step 4 - Categorical encoding (One-Hot)")
    st.write(
        "Machine-learning models need numbers, so `protocol_type`, `encryption_used` and `browser_type` are "
        "one-hot encoded. `handle_unknown=\"ignore\"` makes the encoder safe for unseen categories."
    )
    sample = filled[CAT_COLS].head(5)
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(X_train[CAT_COLS].fillna("None"))
    enc = pd.DataFrame(ohe.transform(sample), columns=ohe.get_feature_names_out(), index=sample.index).astype(int)
    b, a = st.columns([2, 3])
    b.markdown("**Before**")
    b.dataframe(sample, width="stretch")
    a.markdown("**After** (encoder fitted on the training set only)")
    a.dataframe(enc, width="stretch")

    # Scale check
    st.subheader("Scale Check and normalization decision")
    desc = df[NUM_COLS].describe().T[["min", "max", "mean", "std"]]
    st.dataframe(desc, width="stretch")
    st.write(
        "The features have **very different scales**: `ip_reputation_score` lies between 0 and 1, while "
        "`network_packet_size` and `session_duration` span hundreds or thousands of units. "
        "**Decision:** because we use a **Random Forest**, a tree-based algorithm that only compares values "
        "against split thresholds and is therefore invariant to monotonic feature scaling, "
        "**normalization is NOT required**. A distance-based model such as **kNN** would require "
        "`StandardScaler` inside a `Pipeline`, otherwise large-scale features would dominate the distance."
    )

# ===================================================== TAB 4 FEATURE IMPORTANCE
with tabs[3]:
    st.header("Feature Importance (Random Forest)")
    st.write(
        "Importances come from the `RandomForestClassifier(random_state=42)` in the fitted pipeline. The "
        "preprocessor and the forest were fitted **only on `X_train` / `y_train`**, so the test set has no "
        "influence on the ranking. One-hot categories appear as separate features (e.g. `encryption_used_AES`)."
    )
    left, right = st.columns([2, 3])
    with left:
        st.dataframe(imp_df.style.format({"importance": "{:.4f}"}), width="stretch", hide_index=True)
    with right:
        fig, ax = plt.subplots(figsize=(7, 5))
        d = imp_df.sort_values("importance")
        ax.barh(d["feature"], d["importance"], color=C_NORMAL)
        ax.set_xlabel("Importance")
        ax.set_title("Random Forest feature importance (training set)")
        st.pyplot(fig)
        plt.close(fig)
    st.subheader("Why Random Forest importance?")
    st.write(
        "Random Forest importance works naturally with mixed numeric and categorical data (after one-hot "
        "encoding), needs no scaling, and captures non-linear effects and interactions. It measures how much "
        "each feature reduces impurity across all trees."
    )
    top3 = imp_df.head(3)
    bottom3 = imp_df.tail(3)
    st.subheader("Interpretation")
    st.write(
        f"The most important features are "
        + ", ".join(f"**{r.feature}** ({r.importance:.3f})" for r in top3.itertuples())
        + ". The least important are "
        + ", ".join(f"**{r.feature}** ({r.importance:.3f})" for r in bottom3.itertuples())
        + ". Top-ranked numeric features are those whose distributions differed between Normal and Attack "
        "sessions in the box plots and scatter plots of the Data Visualization tab, while features with "
        "nearly identical class distributions there (and individual one-hot categories) contribute little. "
        "Note that importance shows predictive usefulness, not causation."
    )

# ===================================================== TAB 5 CLASSIFICATION
with tabs[4]:
    st.header("Classification Model")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Model summary")
        st.markdown(
            """
- **Split:** `train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)`
- **Numeric features:** `SimpleImputer(strategy="median")`
- **Categorical features:** `SimpleImputer(strategy="constant", fill_value="None")` + `OneHotEncoder(handle_unknown="ignore")`
- **Classifier:** `RandomForestClassifier(n_estimators=200, random_state=42)`
- All steps are wrapped in one `Pipeline` with a `ColumnTransformer`, so nothing is learned from the test set.
"""
        )
        st.subheader("Why Random Forest?")
        st.write(
            "It handles mixed numeric and categorical features, captures non-linear interactions (for example "
            "many failed logins combined with a poor IP reputation score), is robust to outliers, and needs "
            "no feature scaling."
        )
    with right:
        st.subheader("Test performance")
        m1, m2 = st.columns(2)
        m1.metric("Test Accuracy", f"{acc:.4f}")
        m2.metric("Test Error Rate", f"{err:.4f}")
        fig, ax = plt.subplots(figsize=(4.5, 3.8))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=["Normal", "Attack"], yticklabels=["Normal", "Attack"], ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion matrix (test set)")
        st.pyplot(fig)
        plt.close(fig)
        tn, fp, fn, tp = cm.ravel()
        st.caption(f"Correct: {tn + tp} of {cm.sum()} test sessions. Missed attacks (FN): {fn}. False alarms (FP): {fp}.")

# ===================================================== TAB 6 PREDICTION
with tabs[5]:
    st.header("Make a Prediction")
    st.write("Enter the characteristics of a network session. The trained pipeline applies identical preprocessing.")
    protos = sorted(df["protocol_type"].dropna().unique())
    browsers = sorted(df["browser_type"].dropna().unique())
    encs = ["None"] + sorted(df["encryption_used"].dropna().unique())
    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            pkt = st.number_input("network_packet_size (bytes)", min_value=0, max_value=int(df["network_packet_size"].max() * 3),
                                  value=int(df["network_packet_size"].median()), step=10)
            login_att = st.number_input("login_attempts", min_value=0, max_value=100,
                                        value=int(df["login_attempts"].median()), step=1)
            failed = st.number_input("failed_logins", min_value=0, max_value=100,
                                     value=int(df["failed_logins"].median()), step=1)
        with c2:
            dur = st.number_input("session_duration (seconds)", min_value=0.0,
                                  max_value=float(df["session_duration"].max() * 3),
                                  value=float(round(df["session_duration"].median(), 1)), step=10.0)
            ip = st.slider("ip_reputation_score (0 = good, 1 = bad)", 0.0, 1.0,
                           float(round(df["ip_reputation_score"].median(), 2)), 0.01)
            unusual = st.selectbox("unusual_time_access", [0, 1], format_func=lambda v: "Yes (1)" if v else "No (0)")
        with c3:
            proto = st.selectbox("protocol_type", protos)
            enc_used = st.selectbox("encryption_used", encs)
            browser = st.selectbox("browser_type", browsers)
        submitted = st.form_submit_button("Predict")

    if submitted:
        row = pd.DataFrame(
            [{
                "network_packet_size": pkt, "login_attempts": login_att, "session_duration": dur,
                "ip_reputation_score": ip, "failed_logins": failed, "unusual_time_access": unusual,
                "protocol_type": proto, "encryption_used": enc_used, "browser_type": browser,
            }]
        )[X_train.columns]
        pred = int(model.predict(row)[0])
        proba = model.predict_proba(row)[0]
        classes = list(model.classes_)
        p_normal, p_attack = proba[classes.index(0)], proba[classes.index(1)]
        if pred == 1:
            st.error("🚨 Prediction: **Attack Detected**")
        else:
            st.success("✅ Prediction: **Normal Session**")
        p1, p2 = st.columns(2)
        p1.metric("Probability: Normal Session", f"{p_normal:.1%}")
        p2.metric("Probability: Attack Detected", f"{p_attack:.1%}")
        fig, ax = plt.subplots(figsize=(5, 2.2))
        ax.barh(["Normal", "Attack"], [p_normal, p_attack], color=[C_NORMAL, C_ATTACK])
        ax.set_xlim(0, 1)
        ax.set_xlabel("Probability")
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Model test accuracy and error rate are shown in the sidebar.")

