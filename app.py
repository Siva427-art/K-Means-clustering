import streamlit as st
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, make_blobs, load_wine, load_digits, load_breast_cancer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import plotly.express as px
import matplotlib.pyplot as plt

st.set_page_config(layout="wide", page_title="K-Means Explorer")

st.title("K-Means Explorer")

@st.cache_data
def load_dataset(name: str, n_samples: int = 400, random_state: int = 42):
    if name == "iris":
        data = load_iris()
        X = pd.DataFrame(data.data, columns=data.feature_names)
        y = pd.Series(data.target)
        return X, y
    elif name == "blobs":
        X, y = make_blobs(n_samples=n_samples, centers=4, cluster_std=1.0, random_state=random_state)
        X = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
        y = pd.Series(y)
        return X, y
    elif name == "wine":
        data = load_wine()
        X = pd.DataFrame(data.data, columns=data.feature_names)
        y = pd.Series(data.target)
        return X, y
    elif name == "digits":
        data = load_digits()
        X = pd.DataFrame(data.data, columns=[f"pixel_{i}" for i in range(data.data.shape[1])])
        y = pd.Series(data.target)
        return X, y
    elif name == "breast_cancer":
        data = load_breast_cancer()
        X = pd.DataFrame(data.data, columns=data.feature_names)
        y = pd.Series(data.target)
        return X, y
    else:
        raise ValueError("Unknown dataset")

st.sidebar.header("Data Source")
data_source = st.sidebar.radio("Choose data source", ["Built-in Dataset", "Upload CSV"])

if data_source == "Built-in Dataset":
    dataset_name = st.sidebar.selectbox("Dataset", ["iris", "blobs", "wine", "digits", "breast_cancer"])
    if dataset_name == "blobs":
        n_samples = st.sidebar.slider("Samples", 100, 2000, 400)
    else:
        n_samples = 150
    X, y_true = load_dataset(dataset_name, n_samples=n_samples)
else:
    uploaded_file = st.sidebar.file_uploader("Upload CSV file", type="csv")
    if uploaded_file is not None:
        df_upload = pd.read_csv(uploaded_file)
        # Assume last column is label if present, else no labels
        if df_upload.shape[1] > 1:
            X = df_upload.iloc[:, :-1]
            if df_upload.iloc[:, -1].dtype in ['int64', 'object']:
                y_true = df_upload.iloc[:, -1]
            else:
                y_true = pd.Series([0] * len(df_upload))  # dummy
        else:
            X = df_upload
            y_true = pd.Series([0] * len(df_upload))
        st.sidebar.write(f"Loaded {X.shape[0]} rows, {X.shape[1]} features")
    else:
        st.info("Please upload a CSV file.")
        st.stop()

k = st.sidebar.slider("Number of clusters (k)", 2, 10, 3)
use_3d = st.sidebar.checkbox("Use 3D projection", value=False)
detect_anomalies = st.sidebar.checkbox("Detect Anomalies", value=False)
run_button = st.sidebar.button("Run K-Means")

st.sidebar.markdown("---")
st.sidebar.write("Rows:", X.shape[0])

if run_button:
    with st.spinner("Running K-Means..."):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        centers = km.cluster_centers_

        # Compute distances to centroids for anomaly detection
        distances = np.min([np.linalg.norm(X - centers[i], axis=1) for i in range(k)], axis=0)
        threshold = np.percentile(distances, 95)  # top 5% as anomalies
        anomalies = distances > threshold

        # PCA for plotting
        n_comp = 3 if use_3d else 2
        pca = PCA(n_components=n_comp)
        X_pca = pca.fit_transform(X)
        centers_pca = pca.transform(centers)

        pc_cols = [f"PC{i+1}" for i in range(n_comp)]
        df = pd.DataFrame(X_pca, columns=pc_cols)
        df["label"] = labels.astype(str)
        if detect_anomalies:
            df["anomaly"] = anomalies.astype(int)

        tab1, tab2, tab3, tab4 = st.tabs(["Scatter Plot", "Elbow Plot", "Silhouette Plot", "Cluster Stats"])

        with tab1:
            st.header(f"PCA {n_comp}D Scatter Plot")
            if use_3d:
                fig = px.scatter_3d(df, x="PC1", y="PC2", z="PC3", color="label", title=f"K-Means (k={k}, 3D)", width=800, height=500)
                centers_df = pd.DataFrame(centers_pca, columns=["PC1", "PC2", "PC3"])
                fig.add_scatter3d(x=centers_df["PC1"], y=centers_df["PC2"], z=centers_df["PC3"], mode="markers", marker=dict(size=8, color="black", symbol="x"), name="centers")
                if detect_anomalies:
                    anomaly_df = df[df["anomaly"] == 1]
                    fig.add_scatter3d(x=anomaly_df["PC1"], y=anomaly_df["PC2"], z=anomaly_df["PC3"], mode="markers", marker=dict(size=6, color="red", symbol="diamond"), name="anomalies")
            else:
                fig = px.scatter(df, x="PC1", y="PC2", color="label", title=f"K-Means (k={k})", width=800, height=500)
                centers_df = pd.DataFrame(centers_pca, columns=["PC1", "PC2"])
                fig.add_scatter(x=centers_df["PC1"], y=centers_df["PC2"], mode="markers", marker=dict(size=12, color="black", symbol="x"), name="centers")
                if detect_anomalies:
                    anomaly_df = df[df["anomaly"] == 1]
                    fig.add_scatter(x=anomaly_df["PC1"], y=anomaly_df["PC2"], mode="markers", marker=dict(size=8, color="red", symbol="diamond"), name="anomalies")
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            st.header("Elbow Method (Inertia vs k)")
            inertias = []
            ks = list(range(1, 11))
            for ki in ks:
                inertias.append(KMeans(n_clusters=ki, random_state=42, n_init=5).fit(X).inertia_)
            fig2 = px.line(x=ks, y=inertias, markers=True, labels={"x":"k", "y":"inertia"}, title="Elbow: inertia vs k")
            st.plotly_chart(fig2, use_container_width=True)

        with tab3:
            st.header("Silhouette Analysis")
            if k == 1 or k >= X.shape[0]:
                st.write("Silhouette score not defined for k=1 or k >= n_samples")
            else:
                s = silhouette_score(X, labels)
                st.write(f"Silhouette score for k={k}: **{s:.4f}**")
                # Add silhouette plot
                from sklearn.metrics import silhouette_samples
                silhouette_vals = silhouette_samples(X, labels)
                y_lower = 10
                fig, ax = plt.subplots(figsize=(8, 6))
                for i in range(k):
                    cluster_silhouette_vals = silhouette_vals[labels == i]
                    cluster_silhouette_vals.sort()
                    size_cluster_i = cluster_silhouette_vals.shape[0]
                    y_upper = y_lower + size_cluster_i
                    color = plt.cm.nipy_spectral(float(i) / k)
                    ax.fill_betweenx(np.arange(y_lower, y_upper), 0, cluster_silhouette_vals, facecolor=color, edgecolor=color, alpha=0.7)
                    ax.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i))
                    y_lower = y_upper + 10
                ax.set_title("Silhouette plot for clusters")
                ax.set_xlabel("Silhouette coefficient values")
                ax.set_ylabel("Cluster label")
                ax.axvline(x=s, color="red", linestyle="--")
                ax.set_yticks([])
                st.pyplot(fig)

        with tab4:
            st.header("Cluster Statistics")
            cluster_sizes = pd.Series(labels).value_counts().sort_index()
            st.write("Cluster Sizes:")
            st.bar_chart(cluster_sizes)
            st.write("Centroids (in original space):")
            centroids_df = pd.DataFrame(centers, columns=X.columns)
            st.dataframe(centroids_df)
            st.write("Variance explained by PCs:")
            st.write(f"PC1: {pca.explained_variance_ratio_[0]:.4f}")
            if n_comp > 1:
                st.write(f"PC2: {pca.explained_variance_ratio_[1]:.4f}")
            if n_comp > 2:
                st.write(f"PC3: {pca.explained_variance_ratio_[2]:.4f}")

        # Data and download
        st.header("Download Results")
        out_df = pd.DataFrame(X_pca, columns=pc_cols)
        out_df["label"] = labels
        out_df["true_label"] = y_true.values
        if detect_anomalies:
            out_df["anomaly"] = anomalies.astype(int)
        csv = out_df.to_csv(index=False).encode("utf-8")
        dataset_label = 'custom' if data_source == 'Upload CSV' else dataset_name
        st.download_button("Download CSV", data=csv, file_name=f"kmeans_{dataset_label}_k{k}{'_3d' if use_3d else ''}{'_anomaly' if detect_anomalies else ''}.csv", mime="text/csv")

        st.success("Done")
else:
    st.info("Choose settings and press 'Run K-Means' in the sidebar.")
