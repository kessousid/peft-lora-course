import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(page_title="Fine-Tuning Basics | PEFT Course", page_icon="⚙️", layout="wide")

if "completed" not in st.session_state:
    st.session_state.completed = set()
st.session_state.completed.add("2_Fine_Tuning_Basics")

st.markdown("""
<style>
.step-box{background:#f8fafc;border-left:4px solid #6366f1;padding:1rem;border-radius:6px;margin:0.5rem 0;}
.highlight{background:#fef3c7;padding:0.2rem 0.5rem;border-radius:4px;font-weight:600;}
</style>
""", unsafe_allow_html=True)

st.title("⚙️ Fine-Tuning Basics")
st.caption("Module 2 of 7 · Core Concept")

# ── What is a neural network layer? ──────────────────────────────────────────
st.markdown("## 🏗️ How a Neural Network Actually Works")

st.markdown("""
Before understanding fine-tuning, we need a quick mental model of how neural networks store knowledge.

A neural network is made of **layers**. Each layer transforms its input using a **weight matrix**.
""")

with st.expander("🔢 The Math (don't worry, it's simple!)", expanded=True):
    st.markdown("""
    Each layer does essentially this operation:

    ```
    Output = Input × Weight_Matrix + Bias
    ```

    - **Input**: The data flowing through (numbers representing text, images, etc.)
    - **Weight_Matrix (W)**: The "knowledge" of that layer — a grid of numbers
    - **Bias**: A small adjustment term

    During training, the model learns the *best values* for W and Bias.

    > 🧠 **Key insight:** When we say a model has "175 billion parameters",
    > we mean all the W and Bias values across all layers add up to 175 billion numbers.
    """)

# ── Interactive weight matrix visualization ───────────────────────────────────
st.markdown("## 🔍 Visualizing a Weight Matrix")
st.markdown("Below is a tiny weight matrix (5×5) with random values — in real models these can be 4096×4096 or larger!")

np.random.seed(42)
size = st.slider("Matrix size (N×N)", 3, 10, 5)
W = np.random.randn(size, size)

fig = px.imshow(
    W,
    color_continuous_scale="RdBu",
    title=f"Weight Matrix W ({size}×{size}) — each cell is one parameter",
    aspect="equal",
    color_continuous_midpoint=0,
)
fig.update_layout(height=350, coloraxis_showscale=True)
st.plotly_chart(fig, use_container_width=True)
st.caption(f"This tiny matrix has {size*size} parameters. A real transformer layer might have 4096×4096 = {4096*4096:,} parameters!")

st.markdown("---")

# ── Training loop ─────────────────────────────────────────────────────────────
st.markdown("## 🔄 The Training Loop (Simplified)")

steps = [
    ("1️⃣ Forward Pass",    "Feed input data through all layers to get a prediction (output)."),
    ("2️⃣ Compute Loss",    "Compare prediction to the true answer. The loss measures how wrong we are."),
    ("3️⃣ Backward Pass",   "Calculate how each parameter contributed to the error (called gradients)."),
    ("4️⃣ Update Weights",  "Nudge each parameter slightly in the direction that reduces the loss."),
    ("5️⃣ Repeat",          "Do this millions of times on millions of examples until loss is small."),
]

for step, desc in steps:
    st.markdown(f"""
    <div class="step-box">
    <strong>{step}</strong>: {desc}
    </div>
    """, unsafe_allow_html=True)

# ── Loss curve animation ───────────────────────────────────────────────────────
st.markdown("### 📉 What a Loss Curve Looks Like")

epochs = np.linspace(0, 50, 200)
loss_pretrain  = 3.5 * np.exp(-0.08 * epochs) + 0.5 + 0.05 * np.random.randn(200)
loss_finetune  = 2.2 * np.exp(-0.15 * epochs) + 0.2 + 0.04 * np.random.randn(200)

fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=epochs, y=np.clip(loss_pretrain, 0.3, None), mode="lines",
                          name="Pre-training loss", line=dict(color="#ef4444", width=2)))
fig2.add_trace(go.Scatter(x=epochs, y=np.clip(loss_finetune, 0.1, None), mode="lines",
                          name="Fine-tuning loss (starts lower!)", line=dict(color="#3b82f6", width=2)))
fig2.update_layout(
    title="Loss during training vs fine-tuning",
    xaxis_title="Training Steps (epochs)",
    yaxis_title="Loss (lower = better)",
    height=320,
    legend=dict(x=0.6, y=0.95),
)
st.plotly_chart(fig2, use_container_width=True)
st.caption("Fine-tuning starts from a pre-trained model, so loss starts lower and converges faster.")

st.markdown("---")

# ── Full fine-tuning cost ──────────────────────────────────────────────────────
st.markdown("## 💸 The Real Cost of Full Fine-Tuning")

st.markdown("""
During full fine-tuning, for **every parameter** in the model, you must store:
""")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Model Weights", "1× model size", help="The parameters themselves")
with col2:
    st.metric("Gradients", "1× model size", help="How much to change each weight")
with col3:
    st.metric("Optimizer States", "2× model size", help="Adam optimizer needs momentum + variance")
with col4:
    st.metric("Total GPU Memory", "~4× model size", "Just to TRAIN (not count activations!)")

st.markdown("---")

# ── Model size calculator ──────────────────────────────────────────────────────
st.markdown("## 🧮 Memory Calculator")
st.markdown("See how much GPU RAM you'd need to fully fine-tune different models:")

model_params = st.select_slider(
    "Model size (parameters)",
    options=[110e6, 1e9, 7e9, 13e9, 70e9, 175e9],
    format_func=lambda x: f"{x/1e9:.0f}B" if x >= 1e9 else f"{x/1e6:.0f}M",
    value=7e9,
)

bytes_per_param = 4  # float32
weights_gb  = model_params * bytes_per_param / 1e9
gradient_gb = weights_gb
optimizer_gb = weights_gb * 2
total_gb = weights_gb + gradient_gb + optimizer_gb

col_a, col_b, col_c, col_d = st.columns(4)
with col_a:
    st.metric("Weights", f"{weights_gb:.0f} GB")
with col_b:
    st.metric("Gradients", f"{gradient_gb:.0f} GB")
with col_c:
    st.metric("Optimizer (Adam)", f"{optimizer_gb:.0f} GB")
with col_d:
    st.metric("Total Required", f"{total_gb:.0f} GB", delta=None)

gpu_vram = {"RTX 3090 (24GB)": 24, "A100 (40GB)": 40, "A100 (80GB)": 80, "8× A100 (640GB)": 640}
num_gpus_needed = {name: max(1, int(np.ceil(total_gb / vram))) for name, vram in gpu_vram.items()}

st.markdown("**GPUs needed for full fine-tuning:**")
gcols = st.columns(4)
for i, (gpu, n) in enumerate(num_gpus_needed.items()):
    with gcols[i]:
        color = "🟢" if n == 1 else ("🟡" if n <= 4 else "🔴")
        st.metric(gpu, f"{color} {n} GPU(s)")

if total_gb > 200:
    st.error(f"⚠️ This model requires ~{total_gb:.0f} GB of GPU memory for full fine-tuning — that's enterprise-grade hardware costing hundreds of thousands of dollars!")
elif total_gb > 80:
    st.warning(f"⚠️ This model needs ~{total_gb:.0f} GB — requires multiple high-end GPUs.")
else:
    st.info(f"ℹ️ This model needs ~{total_gb:.0f} GB — still requires professional GPUs.")

st.markdown("---")
st.markdown("## 🎯 The Solution Preview")

st.markdown("""
<div style="background:linear-gradient(135deg,#667eea20,#764ba220);border-radius:12px;padding:1.5rem;border:2px solid #667eea40;">
<h3 style="color:#667eea;margin-top:0">What if we could fine-tune using only 0.1% of the parameters?</h3>

That's exactly what PEFT does. Instead of updating all 7 billion parameters,
we <strong>freeze</strong> them and only train a tiny set of new parameters added to the model.

<br><br>
Result: Training needs only a fraction of the memory, time, and cost — while achieving
comparable performance to full fine-tuning!
</div>
""", unsafe_allow_html=True)

st.markdown("---")
st.success("✅ Module 2 complete! Head to **What is PEFT?** in the sidebar next.")
