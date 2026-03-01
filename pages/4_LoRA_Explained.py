import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

st.set_page_config(page_title="LoRA Explained | PEFT Course", page_icon="🔢", layout="wide")

if "completed" not in st.session_state:
    st.session_state.completed = set()
st.session_state.completed.add("4_LoRA_Explained")

st.title("🔢 LoRA: Low-Rank Adaptation")
st.caption("Module 4 of 7 · Core Concept")

st.markdown("""
> **LoRA** is the most popular and widely-used PEFT method. It's used in almost every
> serious LLM fine-tuning project (Stable Diffusion fine-tuning, LLaMA-2 fine-tuning, etc.)

Let's understand it from scratch — no advanced math required!
""")

# ── The key insight ────────────────────────────────────────────────────────────
st.markdown("## 💡 The Key Insight Behind LoRA")

with st.expander("Start here: What does 'low-rank' mean?", expanded=True):
    st.markdown("""
    ### The hypothesis:
    > When we fine-tune a large model, the *change* in the weight matrices has a **low intrinsic rank**.

    What does this mean?

    - A weight matrix W might be **4096 × 4096** (16 million parameters)
    - But the **update ΔW** (how much it should change) can often be well-approximated by a much simpler structure
    - Specifically, ΔW can be written as the product of two **thin matrices**: **A × B**

    This is the **low-rank approximation** idea!
    """)

    col1, col2, col3 = st.columns([2, 1, 2])
    with col1:
        st.markdown("""
        ```
        Full update ΔW:
        ┌──────────────────┐
        │ × × × × × × × × │  4096
        │ × × × × × × × × │  rows
        │ × × × × × × × × │
        │      ...         │
        └──────────────────┘
             4096 cols
        = 16,777,216 numbers!
        ```
        """)
    with col2:
        st.markdown("""
        <div style="text-align:center;padding-top:4rem;font-size:2rem;">≈</div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        ```
        LoRA: A × B
        ┌──┐           ┌──────────────────┐
        │  │           │ × × × × × × × × │
        │  │  4096     │ × × × × × × × × │
        │A │  × r   ×  │       B          │
        │  │           │ × × × × × × × × │
        │  │           └──────────────────┘
        └──┘            r × 4096
        = 4096×r + r×4096 numbers (r << 4096!)
        ```
        """)

st.markdown("---")

# ── Interactive rank visualization ────────────────────────────────────────────
st.markdown("## 🔬 Interactive: The Rank Effect")

col_ctrl, col_viz = st.columns([1, 2])
with col_ctrl:
    d = st.slider("Matrix dimension (d)", 8, 64, 32, help="Think of this as 4096 in real models")
    r = st.slider("LoRA rank (r)", 1, 16, 4, help="Rank controls how many 'concepts' LoRA can capture")
    noise_level = st.slider("Target complexity", 1, 8, 3, help="How complex is the true weight update?")

np.random.seed(42)
# Simulate a "true" low-rank update
U_true = np.random.randn(d, noise_level)
V_true = np.random.randn(noise_level, d)
delta_W_true = U_true @ V_true / np.sqrt(noise_level)
noise = 0.05 * np.random.randn(d, d)
delta_W_true += noise

# LoRA approximation using SVD
U, S, Vt = np.linalg.svd(delta_W_true)
# Rank-r approximation
delta_W_lora = (U[:, :r] * S[:r]) @ Vt[:r, :]

# Reconstruction error
error = np.linalg.norm(delta_W_true - delta_W_lora) / np.linalg.norm(delta_W_true) * 100
params_full = d * d
params_lora = 2 * d * r

with col_viz:
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=["True ΔW (target)", f"LoRA approx (rank={r})", "Reconstruction error"],
    )
    fig.add_trace(go.Heatmap(z=delta_W_true, colorscale="RdBu", zmid=0, showscale=False), row=1, col=1)
    fig.add_trace(go.Heatmap(z=delta_W_lora, colorscale="RdBu", zmid=0, showscale=False), row=1, col=2)
    fig.add_trace(go.Heatmap(z=delta_W_true - delta_W_lora, colorscale="RdBu", zmid=0, showscale=False), row=1, col=3)
    fig.update_layout(height=280, margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

col_m1, col_m2, col_m3 = st.columns(3)
col_m1.metric("Full ΔW parameters", f"{params_full:,}")
col_m2.metric("LoRA parameters", f"{params_lora:,}", delta=f"-{params_full - params_lora:,}")
col_m3.metric("Approximation error", f"{error:.1f}%", delta=None)

if error < 15:
    st.success(f"✅ With rank={r}, LoRA captures the update with only {error:.1f}% error using {params_lora/params_full*100:.1f}% of the parameters!")
else:
    st.warning(f"⚠️ With rank={r}, error is {error:.1f}%. Try increasing rank or decreasing complexity.")

st.markdown("---")

# ── LoRA architecture ──────────────────────────────────────────────────────────
st.markdown("## 🏗️ LoRA Architecture: How It's Applied")

st.markdown("""
LoRA is applied **in parallel** to the original weight matrix, not in series.
The original weights stay frozen; the LoRA branch is what gets trained.
""")

st.markdown("""
```
Input (x)
    │
    ├──── Original Path ────────────────────────────────────►│
    │     W (frozen, 4096×4096)                              │
    │                                                         │   + (sum)  →  Output
    └──── LoRA Path ─────────────────────────────────────────►│
          B (4096×r, init=0) → A (r×4096, random init)
          ↑ only these two small matrices are trained! ↑
```

**The math:**
```
Output = W·x + (B·A)·x · α/r
       = W·x + ΔW·x

where ΔW = B·A  (this is the low-rank update)
      α   = scaling hyperparameter (usually 16 or 32)
      r   = rank (usually 4, 8, or 16)
```
""")

st.markdown("---")

# ── Initialization trick ───────────────────────────────────────────────────────
st.markdown("## 🎲 The Clever Initialization Trick")

st.markdown("""
<div style="background:#d1fae5;border-left:4px solid #10b981;padding:1rem;border-radius:6px;">
<strong>Question:</strong> When we first add LoRA, we don't want it to change anything yet.
How do we ensure ΔW = B·A = 0 at the start?

<br><br>
<strong>Answer:</strong> Initialize B = 0 (all zeros) and A = random (Gaussian).
Then B·A = 0 regardless of A! 🎉

As training proceeds, B gradually becomes non-zero and learns the useful adaptation.
</div>
""", unsafe_allow_html=True)

# ── Rank intuition ────────────────────────────────────────────────────────────
st.markdown("## 🎛️ Choosing the Right Rank")

st.markdown("""
The rank `r` is the most important LoRA hyperparameter. Here's how to think about it:
""")

rank_data = {
    "Rank": [1, 2, 4, 8, 16, 32, 64],
    "Params (%)": [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64],
    "Memory": ["Tiny", "Tiny", "Very Low", "Low", "Low", "Moderate", "Moderate"],
    "Capacity": ["Minimal", "Very Low", "Good for simple tasks", "Sweet spot", "Good for complex tasks", "Complex", "Very Complex"],
    "Typical Use": ["Topic classification", "Sentiment", "Style adaptation", "General NLP tasks", "Complex reasoning", "Domain shift", "Strong domain shift"],
}

st.table(rank_data)

st.markdown("""
> **Practical tip:** Start with **r = 8** for most tasks. Only increase if quality is insufficient.
> Common values in production: r = 4, 8, 16, 32.
""")

st.markdown("---")

# ── Scaling factor ─────────────────────────────────────────────────────────────
st.markdown("## ⚖️ The Scaling Factor (α)")

st.markdown("""
LoRA uses a scaling factor: the update is multiplied by **α/r**.

```python
# In code, the effective update is:
delta_W_effective = (B @ A) * (alpha / rank)
```

**Why?** This lets you keep the same `alpha` while changing `rank`, making
hyperparameter search more predictable.

**Common setting:** `alpha = 2 × rank` (so α/r = 2, doubling the update magnitude)
""")

col_alpha, col_rank = st.columns(2)
with col_alpha:
    alpha = st.slider("Alpha (α)", 1, 64, 16)
with col_rank:
    rank_vis = st.slider("Rank (r)", 1, 32, 8)

scale = alpha / rank_vis
st.metric("Effective scale (α/r)", f"{scale:.2f}", help="Multiplied by ΔW = BA")

if scale == 1:
    st.info("Scale = 1: Standard update magnitude")
elif scale > 1:
    st.info(f"Scale = {scale:.2f}: LoRA update amplified by {scale:.2f}×")
else:
    st.info(f"Scale = {scale:.2f}: LoRA update dampened")

st.markdown("---")

# ── Where LoRA is applied ──────────────────────────────────────────────────────
st.markdown("## 🎯 Where in the Transformer Does LoRA Go?")

st.markdown("""
A transformer has many weight matrices. LoRA can be applied to any of them:
""")

col1, col2 = st.columns(2)
with col1:
    st.markdown("""
    **Attention layers** (most common targets):
    - **Q (Query)** matrix — what are we looking for?
    - **K (Key)** matrix — what do tokens offer?
    - **V (Value)** matrix — what information to pass?
    - **O (Output)** projection

    **Feed-Forward layers:**
    - **Up-projection** (expands dimension)
    - **Down-projection** (contracts dimension)
    - **Gate projection** (in some architectures)
    """)
with col2:
    st.markdown("""
    **Common choices in practice:**

    | Target matrices | Performance | Params |
    |----------------|-------------|--------|
    | Q + V only | Good | Fewest |
    | Q + K + V + O | Better | More |
    | All attention + FFN | Best | Most |

    > 💡 **Default recommendation:** Target `q_proj` and `v_proj` in attention layers.
    > This is what the original LoRA paper used and works well for most tasks.
    """)

st.markdown("---")

# ── Merge and unload ──────────────────────────────────────────────────────────
st.markdown("## 🔗 Merging LoRA Weights (Zero Inference Overhead)")

st.markdown("""
After training, you have two options for deployment:

**Option 1: Keep LoRA separate (flexible)**
```
Output = W·x + B·A·x  (run both paths every forward pass)
```
- Slightly slower (two matrix multiplications)
- Can swap LoRA modules without reloading base model

**Option 2: Merge LoRA into W (faster)**
```python
W_merged = W + B @ A  # do this once after training
# Then inference is just:
Output = W_merged · x  # same speed as original model!
```
- No inference overhead — LoRA "disappears" into the weights
- Cannot easily swap adapters without reloading

> **In practice:** Keep separate during development, merge for production deployment.
""")

st.markdown("---")

# ── LoRA in code ──────────────────────────────────────────────────────────────
st.markdown("## 💻 LoRA in Code (with HuggingFace PEFT)")

st.code("""
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

# 1. Load base model
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")

# 2. Define LoRA configuration
lora_config = LoraConfig(
    r=8,                        # Rank
    lora_alpha=16,              # Scaling factor α
    target_modules=[            # Which matrices to apply LoRA to
        "q_proj", "v_proj"
    ],
    lora_dropout=0.05,          # Regularization
    bias="none",                # Don't train biases
    task_type="CAUSAL_LM",      # Task type
)

# 3. Wrap model with LoRA
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# Output: trainable params: 4,194,304 || all params: 6,742,609,920 (0.06%)

# 4. Train normally (only LoRA params get gradients)
# ... your training loop here ...

# 5. Save LoRA weights only
model.save_pretrained("./my-lora-adapter")  # saves only ~16MB!

# 6. Later: reload and merge
from peft import PeftModel
base_model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
model = PeftModel.from_pretrained(base_model, "./my-lora-adapter")
model = model.merge_and_unload()  # merge LoRA into base weights
""", language="python")

st.markdown("---")
st.success("✅ Module 4 complete! You now understand LoRA deeply. Head to **PEFT Methods** to compare it with other techniques.")
