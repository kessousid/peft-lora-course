import streamlit as st
import plotly.graph_objects as go
import numpy as np

st.set_page_config(page_title="What is PEFT? | PEFT Course", page_icon="💡", layout="wide")

if "completed" not in st.session_state:
    st.session_state.completed = set()
st.session_state.completed.add("3_What_is_PEFT")

st.title("💡 What is PEFT?")
st.caption("Module 3 of 7 · Core Concept")

# ── Core Idea ──────────────────────────────────────────────────────────────────
st.markdown("## 🎯 The Core Idea")

col1, col2 = st.columns(2)
with col1:
    st.markdown("""
    ### 🔴 Full Fine-Tuning
    ```
    ┌─────────────────────────────┐
    │   Pre-trained Model         │
    │   (billions of parameters)  │
    │                             │
    │   🔄 ALL weights updated    │
    │   during training           │
    └─────────────────────────────┘
    Storage: FULL model × tasks
    Memory:  ~4× model size
    ```
    """)
with col2:
    st.markdown("""
    ### 🟢 PEFT (Parameter-Efficient)
    ```
    ┌─────────────────────────────┐
    │   Pre-trained Model         │
    │   (billions of parameters)  │
    │   🔒 FROZEN — never updated │
    │         +                   │
    │   [tiny trainable module]   │
    └─────────────────────────────┘
    Storage: frozen model + tiny modules
    Memory:  << 4× model size
    ```
    """)

st.markdown("---")

# ── The freezing concept ───────────────────────────────────────────────────────
st.markdown("## 🧊 Understanding 'Frozen' Weights")

with st.expander("What does freezing mean? (Click to expand)", expanded=True):
    st.markdown("""
    When we say model weights are **frozen**, we mean:

    1. **No gradients computed** for those parameters — saves memory
    2. **No updates applied** to those parameters — they stay exactly as they were from pre-training
    3. The frozen model acts as a **fixed feature extractor** — still does all the heavy lifting

    The only thing that changes during PEFT training is the **tiny module** we add.

    > 🎸 **Analogy:** Imagine a master guitarist (pre-trained model). Instead of retraining them
    > from scratch to play jazz, you give them a small effects pedal (the PEFT module) that shapes
    > the sound. The guitarist's core skill is preserved — you just add a specialized layer on top.
    """)

# ── Parameter efficiency visualization ────────────────────────────────────────
st.markdown("## 📊 How Few Parameters Does PEFT Actually Train?")

methods = ["Full Fine-Tuning", "Adapter Tuning", "Prefix Tuning", "LoRA (rank=8)", "LoRA (rank=4)", "Prompt Tuning"]
pct_trained = [100, 3.6, 0.1, 0.8, 0.4, 0.01]
colors = ["#ef4444", "#f97316", "#eab308", "#3b82f6", "#6366f1", "#10b981"]

fig = go.Figure(go.Bar(
    x=pct_trained,
    y=methods,
    orientation="h",
    marker_color=colors,
    text=[f"{p}%" for p in pct_trained],
    textposition="outside",
))
fig.update_layout(
    title="% of Parameters Trained (lower = more efficient)",
    xaxis_title="Trainable Parameters (%)",
    xaxis_type="log",
    height=350,
    xaxis=dict(range=[-1, 2.3]),
    margin=dict(l=20, r=80, t=50, b=40),
)
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ── PEFT family ────────────────────────────────────────────────────────────────
st.markdown("## 🗂️ The PEFT Family of Methods")
st.markdown("PEFT is an umbrella term for several techniques. Here's a quick map:")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    ### 🔌 Addition-Based
    *Add new trainable parameters to the model*

    - **Adapters**: Insert small bottleneck layers between existing layers
    - **LoRA**: Add low-rank matrices parallel to existing weight matrices
    - **IA³**: Add learned scaling vectors to attention/FFN
    """)

with col2:
    st.markdown("""
    ### 📝 Prompt-Based
    *Learn special input tokens instead of changing model weights*

    - **Prompt Tuning**: Learn soft tokens prepended to input
    - **Prefix Tuning**: Learn prefix vectors for every layer's attention
    - **P-Tuning**: Learn continuous prompt embeddings
    """)

with col3:
    st.markdown("""
    ### ✂️ Selection-Based
    *Select a sparse subset of existing parameters to train*

    - **BitFit**: Only train bias terms
    - **Sparse Tuning**: Train top-k% most important parameters
    - **Diff Pruning**: Learn a sparse diff on weights
    """)

st.markdown("---")

# ── How PEFT works step by step ────────────────────────────────────────────────
st.markdown("## 🔄 PEFT Training: Step by Step")

st.markdown("""
Here's what happens during PEFT training (using LoRA as example):
""")

steps = [
    ("🏁 Start", "Load the pre-trained model (e.g., LLaMA-2 7B). All weights are fixed."),
    ("➕ Inject", "Add tiny trainable matrices (the LoRA modules) to specific layers. Only these have gradients."),
    ("📚 Train", "Run the training loop on your task data. Only LoRA weights get updated."),
    ("💾 Save", "Save ONLY the LoRA weights (~10-100MB). The base model is shared, not stored again."),
    ("🔗 Merge (optional)", "Merge LoRA weights back into the base model for fast inference (no overhead)."),
    ("🚀 Deploy", "Use the model for your task. It behaves like a fully fine-tuned model."),
]

for i, (title, desc) in enumerate(steps):
    arrow = "↓" if i < len(steps) - 1 else ""
    arrow_div = "<div style='margin-left:45px;color:#667eea;font-size:1.2rem;'>↓</div>" if arrow else ""
    st.markdown(f"""
    <div style="display:flex;align-items:flex-start;gap:1rem;margin-bottom:0.5rem;">
      <div style="background:#667eea;color:white;padding:0.3rem 0.8rem;border-radius:20px;
                  white-space:nowrap;font-weight:600;min-width:90px;text-align:center;">
        {title}
      </div>
      <div style="padding:0.3rem 0;">{desc}</div>
    </div>
    {arrow_div}
    """, unsafe_allow_html=True)

st.markdown("---")

# ── Memory comparison ──────────────────────────────────────────────────────────
st.markdown("## 💾 Storage Comparison")
st.markdown("Suppose you need 10 fine-tuned variants of a 7B model:")

n_tasks = st.slider("Number of fine-tuned task variants", 1, 20, 10)

full_ft_gb = n_tasks * 28   # 7B × 4 bytes ≈ 28 GB per model
lora_gb    = 28 + n_tasks * 0.02  # 1 base + n_tasks × 20MB LoRA

fig2 = go.Figure()
fig2.add_trace(go.Bar(name="Full Fine-Tuning", x=["Full FT", "PEFT / LoRA"],
                      y=[full_ft_gb, lora_gb], marker_color=["#ef4444", "#10b981"],
                      text=[f"{full_ft_gb:.0f} GB", f"{lora_gb:.1f} GB"],
                      textposition="outside"))
fig2.update_layout(
    title=f"Storage needed for {n_tasks} task variants (7B model)",
    yaxis_title="Storage (GB)",
    showlegend=False,
    height=350,
)
st.plotly_chart(fig2, use_container_width=True)

savings = (1 - lora_gb / full_ft_gb) * 100
st.success(f"✅ PEFT saves **{savings:.0f}%** of storage compared to full fine-tuning!")

st.markdown("---")

# ── When to use PEFT ──────────────────────────────────────────────────────────
st.markdown("## ✅ When Should You Use PEFT?")

st.markdown("""
| Situation | PEFT? | Reason |
|-----------|-------|--------|
| Limited GPU memory (< 24GB) | ✅ Yes | Full FT requires much more RAM |
| Multiple tasks from one base model | ✅ Yes | Share base, only store tiny modules |
| Rapid experimentation / prototyping | ✅ Yes | Trains 10–100× faster |
| Production deployment at scale | ✅ Yes | Smaller storage, easier updates |
| You have 1000s of A100 GPUs | ⚖️ Maybe | Full FT might squeeze out a tiny bit more quality |
| Domain is *very* different from pre-training data | ⚖️ Maybe | Consider full FT or continued pre-training first |
""")

st.markdown("---")
st.success("✅ Module 3 complete! Head to **LoRA Explained** in the sidebar next — this is the most important module!")
