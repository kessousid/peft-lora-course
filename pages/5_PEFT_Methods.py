import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import numpy as np

st.set_page_config(page_title="PEFT Methods | PEFT Course", page_icon="🗂️", layout="wide")

if "completed" not in st.session_state:
    st.session_state.completed = set()
st.session_state.completed.add("5_PEFT_Methods")

st.title("🗂️ PEFT Methods Compared")
st.caption("Module 5 of 7 · Advanced")

st.markdown("""
There are many PEFT methods. This module gives you a clear mental model of each,
so you can make informed decisions about which to use for your task.
""")

# ── Methods overview ───────────────────────────────────────────────────────────
method = st.selectbox("Select a method to explore in depth:", [
    "🔌 Adapter Tuning",
    "🔢 LoRA (Low-Rank Adaptation)",
    "📝 Prefix Tuning",
    "🪄 Prompt Tuning",
    "⚡ IA³ (Infused Adapter by Inhibiting and Amplifying Inner Activations)",
    "🎯 BitFit",
])

st.markdown("---")

if "Adapter" in method:
    st.markdown("## 🔌 Adapter Tuning")
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("""
        ### What it is
        Adapters insert **small bottleneck neural network modules** between the existing
        layers of a transformer (e.g., after the attention block and after the FFN block).

        ### Architecture
        ```
        Transformer Layer (frozen):
        ┌─────────────────────────┐
        │   Multi-Head Attention  │
        └───────────┬─────────────┘
                    ↓
        ┌─────────────────────────┐  ← Adapter module (trainable)
        │  Down-project (d → m)   │     where m << d
        │  Non-linearity (ReLU)   │
        │  Up-project   (m → d)   │
        │  + Residual connection  │
        └───────────┬─────────────┘
                    ↓
        ┌─────────────────────────┐
        │  Feed-Forward Network   │
        └───────────┬─────────────┘
                    ↓
        ┌─────────────────────────┐  ← Another Adapter module
        │  (same structure)       │
        └─────────────────────────┘
        ```
        """)
    with col2:
        st.markdown("""
        ### Key properties
        - **Parameters**: ~3-5% of model size (more than LoRA)
        - **Inference**: Adds latency (extra layers in path)
        - **Modular**: Easy to swap adapters per task

        ### The bottleneck idea
        The down-projection compresses from `d → m` (e.g., 768 → 64),
        forcing the adapter to learn a compressed representation.
        The up-projection expands back to `d`.

        **Trainable params per adapter**: `2 × d × m + 2m`

        ### When to use
        - ✅ You need strict modularity (swap tasks at inference)
        - ✅ Task-specific routing (multiple tasks, one model)
        - ❌ Avoid if inference latency is critical

        ### Code
        ```python
        from peft import AdapterConfig, get_peft_model
        config = AdapterConfig(
            bottleneck_size=64,
            non_linearity="relu",
        )
        ```
        """)

elif "LoRA" in method:
    st.markdown("## 🔢 LoRA (Low-Rank Adaptation)")
    st.markdown("""
    *(You covered LoRA in depth in the previous module — here's a summary for comparison)*
    """)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        ### Architecture
        ```
        Input (x)
            │
            ├── W (frozen) ──────────────────→ +
            │                                  │ → Output
            └── B(d×r) → A(r×d) → ×(α/r) ──→ +
               ↑ only these are trained ↑
        ```

        ### Key formula
        ```
        Output = (W + αr × B·A) · x
        ```
        """)
    with col2:
        st.markdown("""
        ### Key properties
        - **Parameters**: 0.01% – 1% (very few)
        - **Inference**: Can be merged → zero overhead
        - **Quality**: Matches or beats full fine-tuning on many tasks
        - **Flexibility**: Apply to any weight matrix

        ### When to use
        - ✅ Best default PEFT choice for LLMs
        - ✅ Tight memory constraints
        - ✅ Need fast iteration
        - ✅ Production deployment
        """)

elif "Prefix" in method:
    st.markdown("## 📝 Prefix Tuning")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        ### What it is
        Instead of modifying weight matrices, Prefix Tuning prepends **trainable vectors**
        to the Key and Value sequences at **every layer** of the transformer.

        ### Architecture
        ```
        Normal attention:
        Attention(Q, K, V)

        With Prefix Tuning:
        Attention(Q, [P_k; K], [P_v; V])
               ↑ prefix ↑  ↑ prefix ↑
               (trainable)  (trainable)
        ```
        These prefix vectors P_k and P_v are prepended to K and V in every layer.

        The model learns to use them as "virtual context" that steers its behavior.
        """)
    with col2:
        st.markdown("""
        ### Key properties
        - **Parameters**: ~0.1% (prefix length × layers × 2 × dim)
        - **Inference**: Adds slight overhead (longer attention sequences)
        - **No architecture change**: Works directly via attention

        ### Intuition
        Think of prefixes as **soft instructions** embedded into every layer.
        Instead of "Generate a formal summary:", the model learns
        actual vectors that cause it to be formal and summarize.

        ### When to use
        - ✅ Generation tasks (summarization, translation, dialogue)
        - ✅ When you want to steer generation style
        - ❌ Less effective for classification tasks
        - ❌ Harder to interpret than prompt tuning

        ### Code
        ```python
        from peft import PrefixTuningConfig
        config = PrefixTuningConfig(
            num_virtual_tokens=20,
            task_type="SEQ_2_SEQ_LM",
        )
        ```
        """)

elif "Prompt Tuning" in method:
    st.markdown("## 🪄 Prompt Tuning")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        ### What it is
        Prompt Tuning learns **soft prompt tokens** that are prepended
        to the *input layer only* (unlike Prefix Tuning which adds to every layer).

        ### Architecture
        ```
        Input: "Classify this review: [text]"

        With Prompt Tuning:
        Input: [P1][P2][P3][P4] + "Classify this review: [text]"
                ↑ these are not real tokens ↑
                They are learned continuous vectors
        ```

        **Hard prompts** (manual): "Classify this as positive or negative:"
        **Soft prompts** (learned): [P1][P2]...[Pk] — arbitrary vectors that work better!
        """)
    with col2:
        st.markdown("""
        ### Key properties
        - **Parameters**: Tiny! Just `num_tokens × embedding_dim`
        - **Inference**: Adds `num_tokens` to sequence length (small cost)
        - **Scalability**: Gets better with larger models

        ### The scaling law
        Research shows Prompt Tuning approaches full fine-tuning quality
        as model size grows to 10B+ parameters.

        ```
        Model Size    FT Quality   PT Quality
        Small (100M)  100%         ~70%
        Medium (1B)   100%         ~85%
        Large (10B+)  100%         ~98%  ← competitive!
        ```

        ### When to use
        - ✅ Very large models (10B+)
        - ✅ Minimal parameter budget
        - ✅ Simple classification/generation tasks
        - ❌ Smaller models (LoRA is better)

        ### Code
        ```python
        from peft import PromptTuningConfig
        config = PromptTuningConfig(
            num_virtual_tokens=20,
            prompt_tuning_init="TEXT",
            prompt_tuning_init_text="Classify into positive/negative:",
            task_type="SEQ_CLS",
        )
        ```
        """)

elif "IA³" in method:
    st.markdown("## ⚡ IA³ (Infused Adapter by Inhibiting and Amplifying Inner Activations)")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        ### What it is
        IA³ introduces **learned scaling vectors** that element-wise multiply
        (scale) the activations at key points in each transformer layer.

        ### Architecture
        ```
        Normal attention computation:
        Attention_out = softmax(QK^T/√d) · V

        With IA³:
        K_scaled = lk ⊙ K      (scale Keys)
        V_scaled = lv ⊙ V      (scale Values)
        FFN_scaled = lff ⊙ FFN  (scale FFN activations)

        where ⊙ = element-wise multiplication
        lk, lv, lff = learned vectors (tiny!)
        ```
        """)
    with col2:
        st.markdown("""
        ### Key properties
        - **Parameters**: Extremely few — just vectors (not matrices!)
        - **~0.01%** of parameters for T0 (11B) model
        - **Inference**: Can be merged (multiply into weights directly)
        - **Training**: 2-10× fewer parameters than LoRA

        ### Why it works
        Instead of adding a whole new matrix, IA³ just learns
        *how much to amplify or suppress* each dimension.
        Simple scaling is surprisingly powerful!

        ### When to use
        - ✅ Extreme parameter budget constraints
        - ✅ In-context learning setup
        - ✅ Few-shot scenarios
        - ❌ Complex domain adaptation (LoRA is better)

        ### Code
        ```python
        from peft import IA3Config
        config = IA3Config(
            target_modules=["k_proj", "v_proj", "down_proj"],
            feedforward_modules=["down_proj"],
            task_type="CAUSAL_LM",
        )
        ```
        """)

elif "BitFit" in method:
    st.markdown("## 🎯 BitFit")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        ### What it is
        The simplest PEFT method: only train the **bias terms** of each layer.

        ```
        y = W·x + b

        Full FT:  train W and b
        BitFit:   freeze W, only train b ← that's it!
        ```

        Bias terms are a tiny fraction of parameters (~0.1%)
        but surprisingly effective for many tasks.
        """)
    with col2:
        st.markdown("""
        ### Key properties
        - **Parameters**: ~0.1% (just biases)
        - **Inference**: Zero overhead (biases are always there)
        - **Simplicity**: Trivial to implement

        ### When to use
        - ✅ Quick baseline to beat
        - ✅ Very limited compute
        - ✅ Small datasets
        - ❌ Complex tasks (less expressive than LoRA)

        ### Code
        ```python
        # Just freeze all params except biases
        for name, param in model.named_parameters():
            if "bias" not in name:
                param.requires_grad = False
        ```
        """)

st.markdown("---")

# ── Comparison table ────────────────────────────────────────────────────────────
st.markdown("## 📊 Side-by-Side Comparison")

comparison = {
    "Method": ["Full Fine-Tuning", "Adapter Tuning", "LoRA", "Prefix Tuning", "Prompt Tuning", "IA³", "BitFit"],
    "Trainable Params": ["100%", "~3-5%", "~0.01-1%", "~0.1%", "~0.01%", "~0.01%", "~0.1%"],
    "Inference Overhead": ["None", "Yes (extra layers)", "None (if merged)", "Small (longer seq)", "Small (longer seq)", "None (if merged)", "None"],
    "Task Performance": ["⭐⭐⭐⭐⭐", "⭐⭐⭐⭐", "⭐⭐⭐⭐⭐", "⭐⭐⭐⭐", "⭐⭐⭐", "⭐⭐⭐⭐", "⭐⭐⭐"],
    "Memory During Training": ["Very High", "Medium", "Low", "Low", "Very Low", "Very Low", "Very Low"],
    "Complexity": ["Low", "Medium", "Low", "Medium", "Low", "Medium", "Very Low"],
}

st.dataframe(comparison, use_container_width=True)

# ── Radar chart ────────────────────────────────────────────────────────────────
st.markdown("## 🕸️ Method Comparison Radar")

categories = ["Performance", "Param Efficiency", "Inference Speed", "Simplicity", "Modularity"]
methods_radar = {
    "LoRA":          [95, 90, 100, 85, 80],
    "Adapters":      [85, 70,  70, 75, 95],
    "Prefix Tuning": [80, 85,  85, 65, 70],
    "Prompt Tuning": [70, 95,  90, 90, 60],
    "IA³":           [80, 98,  98, 75, 70],
}

colors = ["#3b82f6", "#f97316", "#10b981", "#8b5cf6", "#ef4444"]
fig = go.Figure()
for i, (mname, values) in enumerate(methods_radar.items()):
    fig.add_trace(go.Scatterpolar(
        r=values + [values[0]],
        theta=categories + [categories[0]],
        fill="toself",
        name=mname,
        line_color=colors[i],
        opacity=0.6,
    ))

fig.update_layout(
    polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
    showlegend=True,
    height=450,
    title="PEFT Method Comparison (higher = better)",
)
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ── Decision guide ────────────────────────────────────────────────────────────
st.markdown("## 🧭 Which Method Should I Use?")

st.markdown("""
```
START
  │
  ├─ Is inference latency critical? (e.g., real-time API)
  │   └─ YES → Use LoRA (merge after training) or IA³
  │
  ├─ Do you need to serve many tasks from ONE model at runtime?
  │   └─ YES → Use Adapters (hot-swappable modules)
  │
  ├─ Is your model very large (10B+)?
  │   └─ YES → Prompt Tuning or LoRA both work well
  │
  ├─ Extreme memory constraint (< 8GB GPU)?
  │   └─ YES → LoRA with very low rank (r=4) or Prompt Tuning
  │
  └─ DEFAULT: USE LoRA (r=8, alpha=16, target q+v projections)
               It's the best balance of all factors.
```
""")

st.info("💡 **TL;DR:** When in doubt, use LoRA. It's the community's default for good reason.")
st.markdown("---")
st.success("✅ Module 5 complete! Head to **Hands-On Playground** to experiment interactively.")
