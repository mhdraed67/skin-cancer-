"""
Skin Cancer Detection System — Streamlit App
CNN + MobileNetV2 + Ensemble
Tabs: Prediction | Model Comparison | Performance | About
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import json, os
from PIL import Image

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Skin Cancer Detection AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem; border-radius: 12px; margin-bottom: 1.5rem;
        text-align: center;
    }
    .main-header h1 { color: #e94560; font-size: 2.2rem; margin: 0; }
    .main-header p  { color: #a8b2d8; font-size: 1rem; margin-top: 0.5rem; }

    .metric-card {
        background: #1e1e2e; border: 1px solid #3a3a5c;
        border-radius: 10px; padding: 1.2rem; text-align: center;
    }
    .metric-card .label  { font-size: 0.8rem; color: #a8b2d8; text-transform: uppercase; letter-spacing: 1px; }
    .metric-card .value  { font-size: 2rem;   color: #e94560; font-weight: bold; }
    .metric-card .desc   { font-size: 0.75rem; color: #667; margin-top: 0.2rem; }

    .result-benign    { background: linear-gradient(135deg,#1a3a1a,#0d2a0d); border:1px solid #2d7a2d; border-radius:10px; padding:1rem; }
    .result-malignant { background: linear-gradient(135deg,#3a1a1a,#2a0d0d); border:1px solid #7a2d2d; border-radius:10px; padding:1rem; }

    .tab-content { padding-top: 1rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; }
    .stTabs [data-baseweb="tab"]      { border-radius: 8px 8px 0 0; padding: 8px 16px; }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🔬 Skin Cancer Detection AI</h1>
    <p>CNN · MobileNetV2 · Ensemble — Benign vs Malignant Classification</p>
</div>
""", unsafe_allow_html=True)

# ── Load models (cached) ───────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading AI models…")
def load_models():
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    from tensorflow.keras.layers import Dense
    from tensorflow.keras import layers

    # Patch Dense to silently drop 'quantization_config' if the installed
    # Keras version doesn't support it (version mismatch between save/load env).
    _original_dense_init = Dense.__init__

    def _patched_dense_init(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        _original_dense_init(self, *args, **kwargs)

    Dense.__init__ = _patched_dense_init

    models = {}
    for name, path in [("CNN", "model_cnn.keras"), ("MobileNetV2", "model_mobilenet.keras")]:
        if os.path.exists(path):
            try:
                models[name] = load_model(path, compile=False)
                # Re-compile with same settings used during training
                models[name].compile(
                    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
                    loss="sparse_categorical_crossentropy",
                    metrics=["accuracy"],
                )
            except Exception as e:
                models[name] = None
                st.warning(f"⚠️ Could not load {path}: {e}", icon="⚠️")
        else:
            models[name] = None
            st.warning(f"⚠️ {path} not found. Train the notebook first.", icon="⚠️")

    # Restore original Dense.__init__
    Dense.__init__ = _original_dense_init

    return models

@st.cache_data(show_spinner=False)
def load_histories():
    if os.path.exists("training_histories.json"):
        with open("training_histories.json") as f:
            return json.load(f)
    return None

models   = load_models()
histories = load_histories()

# ── Helpers ─────────────────────────────────────────────────────────────────
CLASS_NAMES = ["Benign", "Malignant"]
CLASS_COLORS = {"Benign": "#2d7a2d", "Malignant": "#e94560"}

def preprocess_image(pil_image, size=(224, 224)):
    from tensorflow.keras.preprocessing.image import img_to_array
    img = pil_image.convert("RGB").resize(size)
    arr = img_to_array(img) / 255.0
    return arr

def predict_single(model, arr):
    import numpy as np
    return model.predict(np.expand_dims(arr, axis=0), verbose=0)[0]

def ensemble_prob(arr):
    probs = []
    for m in models.values():
        if m is not None:
            probs.append(predict_single(m, arr))
    if not probs:
        return None
    return np.mean(probs, axis=0)

def metrics_from_probs(probs, true_label=None):
    pred_class = int(np.argmax(probs))
    confidence = float(probs[pred_class])
    uncertainty = 1 - confidence
    entropy = -np.sum(probs * np.log(probs + 1e-9))
    return {
        "Predicted": CLASS_NAMES[pred_class],
        "Confidence": confidence,
        "Uncertainty": uncertainty,
        "Entropy": entropy,
        "Benign Prob": float(probs[0]),
        "Malignant Prob": float(probs[1]),
    }

def plot_probability_bar(probs_dict, title="Prediction Probabilities"):
    """Bar chart of benign vs malignant probabilities for all models."""
    fig, ax = plt.subplots(figsize=(8, 3.5))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")

    models_list = list(probs_dict.keys())
    x = np.arange(len(models_list))
    w = 0.35

    benign_vals    = [probs_dict[m][0] for m in models_list]
    malignant_vals = [probs_dict[m][1] for m in models_list]

    b1 = ax.bar(x - w/2, benign_vals,    w, label="Benign",    color="#2d7a2d", alpha=0.9)
    b2 = ax.bar(x + w/2, malignant_vals, w, label="Malignant", color="#e94560", alpha=0.9)

    ax.bar_label(b1, labels=[f'{v*100:.1f}%' for v in benign_vals], padding=3, color="white", fontsize=9)
    ax.bar_label(b2, labels=[f'{v*100:.1f}%' for v in malignant_vals], padding=3, color="white", fontsize=9)

    ax.set_xticks(x); ax.set_xticklabels(models_list, color="white")
    ax.set_ylabel("Probability", color="white"); ax.set_ylim(0, 1.15)
    ax.set_title(title, color="white", fontweight="bold")
    ax.legend(facecolor="#2a2a3e", labelcolor="white")
    ax.tick_params(colors="white"); ax.spines[:].set_color("#3a3a5c")
    ax.yaxis.tick_right()
    plt.tight_layout()
    return fig

def plot_gauge(value, title="Confidence"):
    """Semicircle gauge chart."""
    fig, ax = plt.subplots(figsize=(4, 2.5), subplot_kw=dict(aspect="equal"))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")

    theta1, theta2 = 180, 180 - int(value * 180)
    bg   = mpatches.Wedge((0.5, 0), 0.4, 0, 180, width=0.15, color="#2a2a3e")
    fill = mpatches.Wedge((0.5, 0), 0.4, theta2, 180, width=0.15,
                           color="#2d7a2d" if value < 0.5 else "#e94560")
    ax.add_patch(bg); ax.add_patch(fill)
    ax.text(0.5, 0.15, f"{value:.1%}", ha="center", va="center",
            color="white", fontsize=16, fontweight="bold", transform=ax.transAxes)
    ax.text(0.5, 0.05, title, ha="center", color="#a8b2d8",
            fontsize=9, transform=ax.transAxes)
    ax.set_xlim(0.05, 0.95); ax.set_ylim(-0.05, 0.5)
    ax.axis("off")
    plt.tight_layout()
    return fig

def dark_fig(nrows=1, ncols=1, **kw):
    fig, axes = plt.subplots(nrows, ncols, **kw)
    fig.patch.set_facecolor("#1e1e2e")
    for ax in (np.array(axes).flat if hasattr(axes, "__iter__") else [axes]):
        ax.set_facecolor("#1e1e2e")
        ax.tick_params(colors="white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")
        for spine in ax.spines.values():
            spine.set_color("#3a3a5c")
    return fig, axes

# ═══════════════════════════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Predict",
    "🤖 Model Comparison",
    "📊 Performance",
    "📖 About",
])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — PREDICT
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Upload a Dermoscopy Image")

    col_up, col_res = st.columns([1, 2])

    with col_up:
        uploaded = st.file_uploader(
            "Drop or browse image",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )
        if uploaded:
            img = Image.open(uploaded)
            st.image(img, caption="Uploaded Image", use_column_width=True)
            model_choice = st.radio(
                "Primary model for detailed metrics:",
                ["CNN", "MobileNetV2", "Ensemble"],
                horizontal=True,
            )

    if uploaded:
        with st.spinner("Analysing…"):
            arr = preprocess_image(img)

            all_probs = {}
            for name, model in models.items():
                if model is not None:
                    all_probs[name] = predict_single(model, arr)

            ens = ensemble_prob(arr)
            if ens is not None:
                all_probs["Ensemble"] = ens

            # Primary result
            primary_probs = all_probs.get(model_choice, ens)
            result = metrics_from_probs(primary_probs)
            pred   = result["Predicted"]
            conf   = result["Confidence"]

        with col_res:
            # ── Verdict card
            css_cls = "result-benign" if pred == "Benign" else "result-malignant"
            icon    = "✅" if pred == "Benign" else "⚠️"
            st.markdown(f"""
            <div class="{css_cls}">
                <h2 style="color:{'#2ecc71' if pred=='Benign' else '#e94560'};margin:0">
                    {icon} {pred}
                </h2>
                <p style="color:#a8b2d8;margin:0.3rem 0 0">
                    Model: <b>{model_choice}</b> &nbsp;|&nbsp; Confidence: <b>{conf:.1%}</b>
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("### Key Metrics")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Confidence",      f"{conf:.1%}")
            m2.metric("Benign Prob",     f"{result['Benign Prob']:.1%}")
            m3.metric("Malignant Prob",  f"{result['Malignant Prob']:.1%}")
            m4.metric("Uncertainty",     f"{result['Uncertainty']:.1%}")

            # ── Probability bar
            st.markdown("### Model Probability Breakdown")
            st.pyplot(plot_probability_bar(all_probs), use_container_width=True)

            # ── Gauge + entropy
            g1, g2 = st.columns(2)
            g1.pyplot(plot_gauge(conf, "Confidence"), use_container_width=True)
            g2.pyplot(plot_gauge(1 - result["Entropy"] / np.log(2), "Certainty"),
                      use_container_width=True)

            # ── Full per-model table
            st.markdown("### Per-Model Predictions")
            rows = []
            for name, probs in all_probs.items():
                pc = int(np.argmax(probs))
                rows.append({
                    "Model": name,
                    "Prediction": CLASS_NAMES[pc],
                    "Confidence": f"{probs[pc]:.1%}",
                    "Benign %": f"{probs[0]:.1%}",
                    "Malignant %": f"{probs[1]:.1%}",
                })
            st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True)

            # ── Disclaimer
            st.info(
                "⚕️ **Medical Disclaimer:** This tool is for research and educational "
                "purposes only. Always consult a certified dermatologist for diagnosis.",
                icon="⚕️",
            )

    else:
        st.info("Upload a dermoscopy image to begin analysis.", icon="🖼️")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — MODEL COMPARISON (on uploaded image)
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Per-Model Comparison on Uploaded Image")

    if not uploaded:
        st.info("Upload an image in the **Predict** tab first.", icon="📸")
    else:
        arr = preprocess_image(img)

        # Compute
        probs_dict = {}
        for name, model in models.items():
            if model is not None:
                probs_dict[name] = predict_single(model, arr)
        ens = ensemble_prob(arr)
        if ens is not None:
            probs_dict["Ensemble"] = ens

        # Build metrics rows
        rows = []
        for name, probs in probs_dict.items():
            pc = int(np.argmax(probs))
            conf_val = float(probs[pc])
            rows.append({
                "Model":        name,
                "Prediction":   CLASS_NAMES[pc],
                "Confidence":   conf_val,
                "Benign Prob":  float(probs[0]),
                "Malignant %":  float(probs[1]),
                "Uncertainty":  1 - conf_val,
                "Entropy":      float(-np.sum(probs * np.log(probs + 1e-9))),
            })
        df = pd.DataFrame(rows).set_index("Model")

        # ── Table
        fmt = {c: "{:.1%}" for c in df.select_dtypes("float").columns}
        st.dataframe(df.style.format(fmt).background_gradient(
            subset=["Confidence"], cmap="Greens"),
            use_container_width=True)

        # ── Charts
        c1, c2 = st.columns(2)

        with c1:
            st.markdown("**Confidence per Model**")
            fig, ax = dark_fig(figsize=(6, 3.5))
            colors = ["#4C72B0", "#55A868", "#C44E52"]
            names = list(probs_dict.keys())
            confs = [float(probs_dict[n][np.argmax(probs_dict[n])]) for n in names]
            bars = ax.bar(names, confs, color=colors[:len(names)], alpha=0.9, edgecolor="white")
            ax.bar_label(bars, labels=[f'{v*100:.1f}%' for v in confs], padding=3, color="white")
            ax.set_ylim(0, 1.15)
            ax.set_title("Confidence Score", color="white", fontweight="bold")
            ax.set_ylabel("Confidence", color="white")
            ax.grid(True, alpha=0.2, axis="y")
            st.pyplot(fig, use_container_width=True)

        with c2:
            st.markdown("**Benign vs Malignant Probability**")
            st.pyplot(plot_probability_bar(probs_dict), use_container_width=True)

        # ── Uncertainty vs Entropy scatter
        st.markdown("**Uncertainty & Entropy per Model**")
        fig2, ax2 = dark_fig(figsize=(7, 3))
        for i, (name, probs) in enumerate(probs_dict.items()):
            unc  = 1 - float(probs[np.argmax(probs)])
            entr = float(-np.sum(probs * np.log(probs + 1e-9)))
            ax2.scatter(unc, entr, s=200, label=name,
                        color=colors[i % len(colors)], zorder=5)
            ax2.annotate(name, (unc, entr), textcoords="offset points",
                         xytext=(8, 4), color="white", fontsize=9)

        ax2.set_xlabel("Uncertainty (1 - Confidence)", color="white")
        ax2.set_ylabel("Entropy (nats)", color="white")
        ax2.set_title("Model Uncertainty Map", color="white", fontweight="bold")
        ax2.grid(True, alpha=0.2)
        st.pyplot(fig2, use_container_width=True)

        # ── Agreement indicator
        preds = [CLASS_NAMES[int(np.argmax(probs_dict[n]))] for n in probs_dict]
        if len(set(preds)) == 1:
            st.success(f"✅ All models agree: **{preds[0]}**")
        else:
            st.warning(f"⚠️ Models disagree — CNN: {preds[0]}, MobileNetV2: {preds[1]}, Ensemble: {preds[2]}")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — MODEL PERFORMANCE (from training histories)
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Model Performance — Training History & Test Metrics")

    if histories is None:
        st.warning(
            "No `training_histories.json` found. "
            "Run the notebook to generate training data, then restart the app.",
            icon="📁",
        )
    else:
        metrics_data = histories.get("metrics", {})
        cnn_h = histories.get("cnn", {})
        mob_h = histories.get("mobilenet", {})

        # ── Summary metrics comparison
        st.markdown("### Test-Set Metrics Summary")
        metric_cols = st.columns(5)
        metric_names = ["accuracy", "precision", "recall", "f1", "auc_roc"]
        metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]

        best_model_row = []
        for i, (mname, mlabel) in enumerate(zip(metric_names, metric_labels)):
            with metric_cols[i]:
                vals = {m: metrics_data.get(m, {}).get(mname, 0)
                        for m in ["cnn", "mobilenet", "ensemble"]}
                best = max(vals, key=vals.get)
                st.markdown(f"""
                <div class="metric-card">
                    <div class="label">{mlabel}</div>
                    <div class="value">{vals.get('ensemble', 0):.3f}</div>
                    <div class="desc">Best: {best.upper()} ({vals[best]:.3f})</div>
                </div>
                """, unsafe_allow_html=True)
                best_model_row.append(best)

        st.markdown("---")

        # ── Training curves
        st.markdown("### Training Curves")
        fig, axes = dark_fig(2, 2, figsize=(14, 9))
        colors_pair = ["#4C72B0", "#DD8452"]

        def plot_hist(ax, history, key, title):
            if key in history and f"val_{key}" in history:
                ax.plot(history[key],         label="Train", lw=2, color=colors_pair[0])
                ax.plot(history[f"val_{key}"],label="Val",   lw=2, color=colors_pair[1], linestyle="--")
                ax.set_title(title, fontweight="bold")
                ax.legend(facecolor="#2a2a3e", labelcolor="white")
                ax.grid(True, alpha=0.2)
                ax.set_xlabel("Epoch")
            else:
                ax.text(0.5, 0.5, "No data", ha="center", va="center",
                        color="white", transform=ax.transAxes)

        plot_hist(axes[0, 0], cnn_h, "accuracy", "CNN — Accuracy")
        plot_hist(axes[0, 1], cnn_h, "loss",     "CNN — Loss")
        plot_hist(axes[1, 0], mob_h, "accuracy", "MobileNetV2 — Accuracy")
        plot_hist(axes[1, 1], mob_h, "loss",     "MobileNetV2 — Loss")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)

        # ── Confusion Matrices
        st.markdown("### Confusion Matrices (Test Set)")
        cm_data = metrics_data.get("confusion_matrices", {})

        if cm_data:
            fig_cm, ax_cm = dark_fig(1, 3, figsize=(16, 5))
            for ax, key, title in zip(ax_cm,
                                      ["cnn", "mobilenet", "ensemble"],
                                      ["CNN", "MobileNetV2", "Ensemble"]):
                cm = np.array(cm_data.get(key, [[0,0],[0,0]]))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                            cbar_kws={"shrink": 0.8})
                ax.set_title(f"{title} — Confusion Matrix", color="white", fontweight="bold")
                ax.set_xlabel("Predicted", color="white")
                ax.set_ylabel("Actual", color="white")
                ax.tick_params(colors="white")
            plt.tight_layout()
            st.pyplot(fig_cm, use_container_width=True)

        # ── Grouped metric comparison bar
        st.markdown("### All Metrics Comparison")
        fig_mc, ax_mc = dark_fig(figsize=(12, 5))
        model_names = ["CNN", "MobileNetV2", "Ensemble"]
        model_keys  = ["cnn", "mobilenet", "ensemble"]
        x = np.arange(len(metric_names))
        w = 0.25
        bar_colors = ["#4C72B0", "#55A868", "#C44E52"]

        for i, (mkey, mname, color) in enumerate(zip(model_keys, model_names, bar_colors)):
            vals = [metrics_data.get(mkey, {}).get(m, 0) for m in metric_names]
            bars = ax_mc.bar(x + (i - 1) * w, vals, w, label=mname, color=color, alpha=0.9)
            ax_mc.bar_label(bars, fmt="%.3f", fontsize=7, padding=2, color="white")

        ax_mc.set_xticks(x)
        ax_mc.set_xticklabels(metric_labels, color="white")
        ax_mc.set_ylim(0, 1.15)
        ax_mc.set_ylabel("Score", color="white")
        ax_mc.set_title("Model Comparison — All Metrics", color="white", fontweight="bold")
        ax_mc.legend(facecolor="#2a2a3e", labelcolor="white")
        ax_mc.grid(True, alpha=0.2, axis="y")
        st.pyplot(fig_mc, use_container_width=True)

        # ── Radar chart
        st.markdown("### Radar Comparison")
        import math
        fig_r = plt.figure(figsize=(6, 6), facecolor="#1e1e2e")
        ax_r = fig_r.add_subplot(111, polar=True)
        ax_r.set_facecolor("#1e1e2e")

        N = len(metric_names)
        angles = [n / float(N) * 2 * math.pi for n in range(N)]
        angles += angles[:1]

        for mkey, mname, color in zip(model_keys, model_names, bar_colors):
            vals = [metrics_data.get(mkey, {}).get(m, 0) for m in metric_names]
            vals += vals[:1]
            ax_r.plot(angles, vals, "o-", lw=2, color=color, label=mname)
            ax_r.fill(angles, vals, alpha=0.08, color=color)

        ax_r.set_xticks(angles[:-1])
        ax_r.set_xticklabels(metric_labels, color="white", fontsize=9)
        ax_r.set_ylim(0, 1)
        ax_r.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax_r.set_yticklabels(["0.2","0.4","0.6","0.8","1.0"], color="#666", fontsize=7)
        ax_r.tick_params(colors="white")
        ax_r.spines["polar"].set_color("#3a3a5c")
        ax_r.grid(color="#3a3a5c", alpha=0.5)
        ax_r.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15),
                     facecolor="#2a2a3e", labelcolor="white")
        ax_r.set_title("Radar — Model Metrics", color="white",
                        fontweight="bold", pad=20)
        st.pyplot(fig_r, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — ABOUT
# ─────────────────────────────────────────────────────────────────────────────
with tab4:
    st.markdown("""
## 🔬 Skin Cancer Detection System

### 📋 Project Overview
This application uses **deep learning** to classify skin lesion images as  
**Benign (non-cancerous)** or **Malignant (cancerous)** using three models working together.

---

### 🗄️ Dataset
| Property | Details |
|---|---|
| **Source** | [Kaggle — Melanoma Skin Cancer Dataset](https://www.kaggle.com/datasets/hasnainjaved/melanoma-skin-cancer-dataset-of-10000-images) |
| **Total Images** | ~10,000 dermoscopy images |
| **Classes** | Benign · Malignant |
| **Train split** | 9,605 images (80% train / 20% val) |
| **Test set** | 1,000 images |
| **Image size** | 224 × 224 RGB |
| **License** | CC0-1.0 (Public Domain) |

---

### 🤖 Models

#### 1. Custom CNN
A 5-block convolutional neural network built from scratch:
- **5× Conv2D blocks** with BatchNorm + MaxPool
- Filters: 32 → 64 → 128 → 128 → 256
- **Fully-connected head**: 512 → 256 → 2 (softmax)
- **Dropout** regularisation (50%, 30%)
- **Data augmentation**: horizontal/vertical flip, rotation, zoom, contrast

#### 2. MobileNetV2 (Transfer Learning)
Google's lightweight CNN pre-trained on **ImageNet (1.4M images)**:
- **Phase 1** — Frozen base, only head trained (10 epochs, LR=1e-3)
- **Phase 2** — Top 50 layers unfrozen for fine-tuning (LR=1e-5)
- Global Average Pooling → 256-D Dense → Dropout → 128-D Dense → 2 (softmax)

#### 3. Ensemble (Average Fusion)
- **Probability averaging** of CNN + MobileNetV2 outputs
- Reduces individual model errors
- Typically achieves the highest accuracy

---

### 📈 Training Strategy
| Technique | Value |
|---|---|
| Optimizer | Adam |
| Loss | Sparse Categorical Cross-Entropy |
| Early Stopping | Patience = 5, monitor val_accuracy |
| LR Scheduler | ReduceLROnPlateau (factor 0.5, min 1e-7) |
| Best-weight checkpointing | ✅ |
| Max epochs | 25 |

---

### 📊 Metrics Explained
| Metric | What it measures |
|---|---|
| **Accuracy** | % of correctly classified samples |
| **Precision** | Of all malignant predictions, how many are correct? |
| **Recall** | Of all actual malignant cases, how many did we catch? |
| **F1-Score** | Harmonic mean of precision and recall |
| **AUC-ROC** | Ability to distinguish classes across all thresholds |
| **Confidence** | Model's probability for its predicted class |
| **Entropy** | Information-theoretic measure of prediction uncertainty |

> ⚕️ In clinical settings, **Recall** is prioritised over Precision — missing a  
> malignant case (false negative) is far more dangerous than a false alarm.

---

### 🏗️ Tech Stack
`TensorFlow 2.x` · `Keras` · `MobileNetV2` · `Streamlit` · `scikit-learn`  
`NumPy` · `Pandas` · `Matplotlib` · `Seaborn`

---

### ⚕️ Medical Disclaimer
> This tool is for **research and educational purposes only**.  
> It is **not a substitute** for professional medical diagnosis.  
> Always consult a certified dermatologist or oncologist.
    """)


# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔬 Skin Cancer AI")
    st.markdown("**Models loaded:**")
    for name, model in models.items():
        status = "✅" if model is not None else "❌"
        st.markdown(f"{status} {name}")
    st.markdown("---")
    st.markdown("**Ensemble:** ✅ Always active")
    st.markdown("---")
    st.markdown("**Classes:**")
    st.markdown("🟢 Benign (non-cancerous)")
    st.markdown("🔴 Malignant (cancerous)")
    st.markdown("---")
    st.caption("Dataset: Melanoma Skin Cancer 10k (Kaggle)")
    st.caption("Model: CNN + MobileNetV2 + Ensemble")
