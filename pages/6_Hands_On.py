import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

st.set_page_config(page_title="Hands-On Playground | PEFT Course", page_icon="🛠️", layout="wide")

if "completed" not in st.session_state:
    st.session_state.completed = set()
st.session_state.completed.add("6_Hands_On")

st.title("🛠️ Hands-On Playground")
st.caption("Module 6 of 7 · Practice")

st.markdown("""
This playground lets you **experiment interactively** with PEFT concepts.
No real model needed — we simulate the key ideas so you can build intuition.
""")

tab1, tab2, tab3, tab4 = st.tabs([
    "🔢 LoRA Matrix Explorer",
    "📊 Parameter Budget Calculator",
    "🎛️ Training Simulator",
    "🔬 Rank vs Quality",
])

# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("## 🔢 LoRA Matrix Explorer")
    st.markdown("See how LoRA decomposes a weight update into two small matrices.")

    col1, col2 = st.columns([1, 2])
    with col1:
        d_in  = st.slider("Input dimension (d_in)", 4, 32, 8)
        d_out = st.slider("Output dimension (d_out)", 4, 32, 8)
        rank  = st.slider("LoRA rank (r)", 1, min(d_in, d_out), 2)
        seed  = st.number_input("Random seed", 0, 999, 42)

    np.random.seed(int(seed))
    W = np.random.randn(d_out, d_in) * 0.1  # original frozen weight

    # LoRA matrices
    A = np.random.randn(rank, d_in) * 0.01
    B = np.zeros((d_out, rank))  # initialized to zero

    # After some training (simulate partial training)
    train_steps = st.slider("Simulated training steps", 0, 100, 30, key="train_lora")
    scale = train_steps / 100
    B_trained = np.random.randn(d_out, rank) * scale * 0.3
    delta_W = B_trained @ A

    with col2:
        fig = make_subplots(
            rows=1, cols=4,
            subplot_titles=[
                f"W (frozen)\n{d_out}×{d_in}",
                f"B (trained)\n{d_out}×{rank}",
                f"A (trained)\n{rank}×{d_in}",
                f"ΔW = B·A\n{d_out}×{d_in}",
            ],
        )
        kwargs = dict(colorscale="RdBu", zmid=0, showscale=False)
        fig.add_trace(go.Heatmap(z=W, **kwargs), row=1, col=1)
        fig.add_trace(go.Heatmap(z=B_trained, **kwargs), row=1, col=2)
        fig.add_trace(go.Heatmap(z=A, **kwargs), row=1, col=3)
        fig.add_trace(go.Heatmap(z=delta_W, **kwargs), row=1, col=4)
        fig.update_layout(height=300, margin=dict(t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("W params",  f"{d_out * d_in:,}")
    c2.metric("B params",  f"{d_out * rank:,}")
    c3.metric("A params",  f"{rank * d_in:,}")
    c4.metric("LoRA params", f"{(d_out + d_in) * rank:,}",
              delta=f"-{d_out*d_in - (d_out+d_in)*rank:,} vs full")

    reduction = (d_out + d_in) * rank / (d_out * d_in) * 100
    if reduction < 100:
        st.success(f"LoRA uses only **{reduction:.1f}%** of the parameters compared to updating W directly!")

# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("## 📊 Parameter Budget Calculator")
    st.markdown("Calculate exactly how many parameters each PEFT method uses for your model.")

    arch_col, params_col = st.columns(2)
    with arch_col:
        st.markdown("### Model Architecture")
        hidden_dim     = st.select_slider("Hidden dimension", [256, 512, 768, 1024, 2048, 4096, 8192], value=4096)
        num_layers     = st.slider("Number of transformer layers", 1, 80, 32)
        num_heads      = st.slider("Number of attention heads", 1, 64, 32)
        intermediate   = hidden_dim * 4  # typical FFN expansion

        head_dim = hidden_dim // num_heads
        total_attn_params = num_layers * 4 * hidden_dim * hidden_dim  # Q,K,V,O
        total_ffn_params  = num_layers * 2 * hidden_dim * intermediate
        total_params      = total_attn_params + total_ffn_params

        st.metric("Attention params", f"{total_attn_params/1e9:.2f}B")
        st.metric("FFN params",       f"{total_ffn_params/1e9:.2f}B")
        st.metric("Total params",     f"{total_params/1e9:.2f}B")

    with params_col:
        st.markdown("### PEFT Configuration")
        lora_rank        = st.slider("LoRA rank (r)", 1, 64, 8, key="budget_rank")
        lora_targets     = st.multiselect("LoRA target matrices",
                                          ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
                                          default=["q_proj", "v_proj"])
        adapter_bottleneck = st.slider("Adapter bottleneck size", 8, 512, 64)
        prefix_length    = st.slider("Prefix length (tokens)", 1, 100, 20)

    st.markdown("### Results")
    rcols = st.columns(3)

    n_lora_targets = len(lora_targets)
    # Q,K,V,O are d×d; up/down are d×(4d) or (4d)×d
    attn_targets = sum(1 for t in lora_targets if t in ["q_proj","k_proj","v_proj","o_proj"])
    ffn_targets  = sum(1 for t in lora_targets if t in ["up_proj","down_proj","gate_proj"])
    lora_attn_params = num_layers * attn_targets * 2 * hidden_dim * lora_rank
    lora_ffn_params  = num_layers * ffn_targets  * (hidden_dim + intermediate) * lora_rank
    lora_total = lora_attn_params + lora_ffn_params

    adapter_params   = num_layers * 2 * (2 * hidden_dim * adapter_bottleneck + 2 * adapter_bottleneck)
    prefix_params    = num_layers * 2 * prefix_length * hidden_dim
    prompt_params    = prefix_length * hidden_dim
    bitfit_params    = num_layers * (4 * hidden_dim + 2 * intermediate)

    with rcols[0]:
        st.metric("LoRA", f"{lora_total/1e6:.1f}M", f"{lora_total/total_params*100:.3f}% of model")
    with rcols[1]:
        st.metric("Adapters", f"{adapter_params/1e6:.1f}M", f"{adapter_params/total_params*100:.2f}% of model")
    with rcols[2]:
        st.metric("Prefix Tuning", f"{prefix_params/1e6:.1f}M", f"{prefix_params/total_params*100:.3f}% of model")

    rcols2 = st.columns(3)
    with rcols2[0]:
        st.metric("Prompt Tuning", f"{prompt_params/1e3:.1f}K", f"{prompt_params/total_params*100:.5f}% of model")
    with rcols2[1]:
        st.metric("BitFit", f"{bitfit_params/1e6:.2f}M", f"{bitfit_params/total_params*100:.3f}% of model")
    with rcols2[2]:
        st.metric("Full Fine-Tuning", f"{total_params/1e9:.2f}B", "100% of model")

    # Bar chart
    methods_b  = ["Full FT", "Adapters", "LoRA", "Prefix", "BitFit", "Prompt"]
    params_b   = [total_params, adapter_params, lora_total, prefix_params, bitfit_params, prompt_params]
    fig = go.Figure(go.Bar(
        x=methods_b, y=[p/1e6 for p in params_b],
        marker_color=["#ef4444","#f97316","#3b82f6","#10b981","#8b5cf6","#06b6d4"],
        text=[f"{p/1e6:.1f}M" if p < 1e9 else f"{p/1e9:.1f}B" for p in params_b],
        textposition="outside",
    ))
    fig.update_layout(
        title="Trainable Parameters per Method (log scale)",
        yaxis_title="Parameters (Millions)", yaxis_type="log",
        height=350,
    )
    st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("## 🎛️ Training Simulator")
    st.markdown("Simulate and compare training runs for different PEFT methods.")

    sim_col1, sim_col2 = st.columns([1, 2])
    with sim_col1:
        dataset_size  = st.select_slider("Dataset size", [100, 500, 1000, 5000, 10000, 50000], value=5000)
        batch_size    = st.slider("Batch size", 4, 64, 16)
        epochs        = st.slider("Training epochs", 1, 20, 5)
        learning_rate = st.select_slider("Learning rate", [1e-5, 3e-5, 1e-4, 3e-4, 1e-3], value=3e-4)

    steps_per_epoch = dataset_size // batch_size
    total_steps = steps_per_epoch * epochs

    # Simulate loss curves
    np.random.seed(0)
    step_arr = np.arange(total_steps)

    def sim_loss(start, decay, noise_scale, floor=0.05):
        loss = start * np.exp(-decay * step_arr / total_steps) + floor
        loss += noise_scale * np.random.randn(total_steps)
        return np.clip(loss, floor, None)

    losses = {
        "Full FT":       sim_loss(2.5, 4.0, 0.05, 0.05),
        "LoRA (r=8)":    sim_loss(2.5, 3.8, 0.06, 0.07),
        "LoRA (r=4)":    sim_loss(2.5, 3.5, 0.07, 0.09),
        "Adapters":      sim_loss(2.5, 3.6, 0.06, 0.08),
        "Prefix Tuning": sim_loss(2.5, 3.0, 0.08, 0.12),
        "Prompt Tuning": sim_loss(2.5, 2.5, 0.09, 0.18),
    }

    colors_sim = {"Full FT":"#ef4444","LoRA (r=8)":"#3b82f6","LoRA (r=4)":"#6366f1",
                  "Adapters":"#f97316","Prefix Tuning":"#10b981","Prompt Tuning":"#8b5cf6"}

    with sim_col2:
        selected_methods = st.multiselect("Methods to compare",
            list(losses.keys()), default=["Full FT", "LoRA (r=8)", "Adapters"])

        fig = go.Figure()
        smooth_window = max(1, total_steps // 50)
        for m in selected_methods:
            smoothed = np.convolve(losses[m], np.ones(smooth_window)/smooth_window, mode="valid")
            x = step_arr[:len(smoothed)]
            fig.add_trace(go.Scatter(x=x, y=smoothed, mode="lines",
                                     name=m, line=dict(color=colors_sim.get(m, "gray"), width=2)))
        fig.update_layout(
            title="Training Loss Curves",
            xaxis_title="Training Steps",
            yaxis_title="Loss",
            height=350,
            legend=dict(x=0.6, y=0.95),
        )
        st.plotly_chart(fig, use_container_width=True)

    # Training stats table
    st.markdown("### Estimated Training Statistics")
    base_model_gb = 28  # 7B in fp32

    train_memory = {
        "Full FT":       base_model_gb * 4,
        "LoRA (r=8)":    base_model_gb + 0.5,
        "LoRA (r=4)":    base_model_gb + 0.25,
        "Adapters":      base_model_gb + 1.5,
        "Prefix Tuning": base_model_gb + 0.3,
        "Prompt Tuning": base_model_gb + 0.05,
    }
    train_time = {
        "Full FT":       total_steps * 0.5,
        "LoRA (r=8)":    total_steps * 0.18,
        "LoRA (r=4)":    total_steps * 0.15,
        "Adapters":      total_steps * 0.22,
        "Prefix Tuning": total_steps * 0.16,
        "Prompt Tuning": total_steps * 0.12,
    }

    table_data = {
        "Method": list(train_memory.keys()),
        "GPU Memory (GB)": [f"{v:.1f}" for v in train_memory.values()],
        "Est. Train Time (min)": [f"{v/60:.0f}" for v in train_time.values()],
        "Saved Checkpoint": ["28 GB","~16 MB","~8 MB","~100 MB","~1 MB","~0.1 MB"],
    }
    st.table(table_data)

# ═══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("## 🔬 LoRA Rank vs. Quality Trade-off")
    st.markdown("Explore how rank affects approximation quality and parameter count.")

    d_size = st.slider("Matrix dimension d", 16, 256, 64, key="rank_quality_d")
    ranks_to_test = [1, 2, 4, 8, 16, 32, min(64, d_size)]

    np.random.seed(42)
    # Create a "true" low-rank update
    true_rank = 10
    U = np.random.randn(d_size, true_rank)
    V = np.random.randn(true_rank, d_size)
    delta_W_true = U @ V / np.sqrt(true_rank)

    errors, params, param_pcts = [], [], []
    for r in ranks_to_test:
        if r >= d_size:
            errors.append(0)
            params.append(d_size * d_size)
            param_pcts.append(100)
            continue
        U2, S2, Vt2 = np.linalg.svd(delta_W_true)
        approx = (U2[:,:r] * S2[:r]) @ Vt2[:r,:]
        err = np.linalg.norm(delta_W_true - approx) / np.linalg.norm(delta_W_true) * 100
        p = 2 * d_size * r
        errors.append(err)
        params.append(p)
        param_pcts.append(p / (d_size * d_size) * 100)

    fig = make_subplots(rows=1, cols=2, subplot_titles=["Approximation Error (%)", "Parameters Used (%)"])
    fig.add_trace(go.Scatter(x=ranks_to_test, y=errors, mode="lines+markers",
                             marker=dict(size=10, color="#ef4444"), line=dict(color="#ef4444", width=2),
                             name="Error"), row=1, col=1)
    fig.add_trace(go.Scatter(x=ranks_to_test, y=param_pcts, mode="lines+markers",
                             marker=dict(size=10, color="#3b82f6"), line=dict(color="#3b82f6", width=2),
                             name="Params %"), row=1, col=2)
    fig.update_layout(height=350, showlegend=False)
    fig.update_xaxes(title_text="LoRA Rank")
    fig.update_yaxes(title_text="Error (%)", row=1, col=1)
    fig.update_yaxes(title_text="% of Full Params", row=1, col=2)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Key Observations")
    st.markdown(f"""
    | Rank | Approx Error | Parameters | Insight |
    |------|-------------|------------|---------|
    | {ranks_to_test[0]} | {errors[0]:.1f}% | {params[0]:,} ({param_pcts[0]:.2f}%) | Minimal capacity |
    | {ranks_to_test[2]} | {errors[2]:.1f}% | {params[2]:,} ({param_pcts[2]:.2f}%) | Good for simple tasks |
    | {ranks_to_test[3]} | {errors[3]:.1f}% | {params[3]:,} ({param_pcts[3]:.2f}%) | Sweet spot (r=8) |
    | {ranks_to_test[4]} | {errors[4]:.1f}% | {params[4]:,} ({param_pcts[4]:.2f}%) | Complex tasks |
    """)

    st.info("""
    💡 **Key insight**: Error drops quickly with small rank increases, but eventually plateaus.
    Beyond rank 8-16, you get diminishing returns for most tasks.
    The sweet spot is where error is low AND parameters are few.
    """)

st.markdown("---")
st.success("✅ Module 6 complete! Test your knowledge in the **Quiz** module.")
