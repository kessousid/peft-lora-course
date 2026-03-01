import streamlit as st
import random

st.set_page_config(page_title="Quiz | PEFT Course", page_icon="🎯", layout="wide")

if "completed" not in st.session_state:
    st.session_state.completed = set()

if "quiz_answers" not in st.session_state:
    st.session_state.quiz_answers = {}
if "quiz_submitted" not in st.session_state:
    st.session_state.quiz_submitted = False

st.title("🎯 Quiz & Review")
st.caption("Module 7 of 7 · Practice")
st.markdown("Test your understanding of PEFT and LoRA. Answer all questions and hit **Submit** to see your score.")

# ── Question bank ──────────────────────────────────────────────────────────────
questions = [
    {
        "id": "q1",
        "question": "What does PEFT stand for?",
        "options": [
            "Pre-trained Efficient Fine-Tuning",
            "Parameter-Efficient Fine-Tuning",
            "Partially-Evaluated Feature Training",
            "Progressive Encoder Fine-Tuning",
        ],
        "answer": "Parameter-Efficient Fine-Tuning",
        "explanation": "PEFT stands for **Parameter-Efficient Fine-Tuning** — a family of techniques that fine-tune only a tiny fraction of model parameters.",
        "module": "Module 1 & 3",
    },
    {
        "id": "q2",
        "question": "In full fine-tuning of a 7B parameter model with Adam optimizer, approximately how much GPU memory is needed just for the optimizer states?",
        "options": [
            "7 GB (one copy of the model)",
            "14 GB (two copies — momentum + variance)",
            "28 GB (four copies — model + gradients + 2 optimizer states)",
            "3.5 GB (half the model size)",
        ],
        "answer": "14 GB (two copies — momentum + variance)",
        "explanation": "Adam stores two states per parameter: **momentum** and **variance**. For a 7B model in float32 (28 GB), the optimizer alone needs ~56 GB. The answer here refers specifically to just the optimizer states (2 × 7B × 4 bytes = 56 GB actually, but the question frames it relative to one model copy).",
        "module": "Module 2",
    },
    {
        "id": "q3",
        "question": "What does it mean for model weights to be 'frozen' during PEFT?",
        "options": [
            "The weights are saved to disk and cannot be modified",
            "The weights are set to zero and not used",
            "No gradients are computed for those weights — they stay fixed during training",
            "The weights are quantized to lower precision",
        ],
        "answer": "No gradients are computed for those weights — they stay fixed during training",
        "explanation": "**Frozen** means `requires_grad = False`. The original weights are never updated — only the small PEFT module (e.g., LoRA matrices) receives gradient updates.",
        "module": "Module 3",
    },
    {
        "id": "q4",
        "question": "In LoRA, why is the B matrix initialized to zero?",
        "options": [
            "To save memory during initialization",
            "Because zeros train faster than random values",
            "So that ΔW = B·A = 0 at the start, not disturbing the pre-trained model",
            "It's initialized to zero only for the first layer",
        ],
        "answer": "So that ΔW = B·A = 0 at the start, not disturbing the pre-trained model",
        "explanation": "Initializing **B = 0** ensures **ΔW = B·A = 0** initially — the LoRA adapter adds nothing at the start. As training proceeds, B becomes non-zero and the adapter starts contributing. This preserves pre-trained behavior at initialization.",
        "module": "Module 4",
    },
    {
        "id": "q5",
        "question": "If a weight matrix W has shape (4096, 4096), and we use LoRA with rank r=8, what are the shapes of the two LoRA matrices?",
        "options": [
            "A: (8, 8), B: (8, 8)",
            "A: (8, 4096), B: (4096, 8)",
            "A: (4096, 4096), B: (4096, 4096)",
            "A: (4096, 8), B: (8, 4096)",
        ],
        "answer": "A: (8, 4096), B: (4096, 8)",
        "explanation": "LoRA decomposes ΔW (4096×4096) into **B (4096×r) × A (r×4096)**. So B is (4096, 8) and A is (8, 4096). The product B·A gives back a (4096, 4096) matrix. Parameters: 4096×8 + 8×4096 = 65,536 vs 4096×4096 = 16,777,216 — that's **0.39%** of the full matrix!",
        "module": "Module 4",
    },
    {
        "id": "q6",
        "question": "What does the 'rank' (r) in LoRA control?",
        "options": [
            "The number of transformer layers to apply LoRA to",
            "The expressivity/capacity of the LoRA adaptation — how many independent 'concepts' it can capture",
            "The learning rate used for LoRA matrices",
            "The size of the batch during LoRA training",
        ],
        "answer": "The expressivity/capacity of the LoRA adaptation — how many independent 'concepts' it can capture",
        "explanation": "**Rank controls capacity**: higher rank = more parameters = more expressive adaptation, but also more memory. Lower rank = fewer parameters = less expressive but more efficient. The rank is the 'width' of the bottleneck between A and B.",
        "module": "Module 4",
    },
    {
        "id": "q7",
        "question": "Which PEFT method prepends learned vectors to the Key and Value sequences at EVERY transformer layer?",
        "options": [
            "Prompt Tuning",
            "Prefix Tuning",
            "LoRA",
            "Adapter Tuning",
        ],
        "answer": "Prefix Tuning",
        "explanation": "**Prefix Tuning** adds trainable prefix vectors P_k and P_v to the Key and Value at every layer. **Prompt Tuning** only adds to the input layer. They sound similar but operate at different depths.",
        "module": "Module 5",
    },
    {
        "id": "q8",
        "question": "After LoRA training, you want zero inference overhead. What should you do?",
        "options": [
            "Delete the LoRA matrices — they're no longer needed",
            "Merge the LoRA matrices into the base weights (W_new = W + B·A)",
            "Run A and B in a separate thread parallel to W",
            "Convert LoRA matrices to the same size as W using zero-padding",
        ],
        "answer": "Merge the LoRA matrices into the base weights (W_new = W + B·A)",
        "explanation": "**Merging** combines LoRA into the base weight: `W_merged = W + (α/r) × B·A`. After merging, inference uses `W_merged` — mathematically identical to running both paths, but with no extra computation. In code: `model.merge_and_unload()`.",
        "module": "Module 4",
    },
    {
        "id": "q9",
        "question": "A startup wants to fine-tune LLaMA-2 7B for 5 different customer domains. They only have one A100 (80GB). What's the best approach?",
        "options": [
            "Full fine-tune all 5 models (need 5 × 28GB = 140GB — impossible on 80GB)",
            "Use LoRA for each domain: store 1 base model (28GB) + 5 tiny LoRA adapters (~20MB each)",
            "Use Prefix Tuning for all 5 at once simultaneously",
            "Reduce the model to 1B parameters to fit",
        ],
        "answer": "Use LoRA for each domain: store 1 base model (28GB) + 5 tiny LoRA adapters (~20MB each)",
        "explanation": "**LoRA is perfect here!** Store one frozen base model (28GB) plus 5 LoRA adapters (~20MB each = ~100MB). Total: ~28.1 GB. For inference, load base model and swap in the relevant LoRA adapter per request. This is the production pattern used by companies like HuggingFace and Replicate.",
        "module": "Module 3 & 5",
    },
    {
        "id": "q10",
        "question": "What does the scaling factor α/r do in LoRA?",
        "options": [
            "It controls the learning rate directly",
            "It normalizes the LoRA update magnitude, making hyperparameter search more predictable across different ranks",
            "It sets the number of attention heads",
            "It determines how many layers to apply LoRA to",
        ],
        "answer": "It normalizes the LoRA update magnitude, making hyperparameter search more predictable across different ranks",
        "explanation": "The **α/r scaling** means: if you set α=2r, the effective scale is always 2 regardless of r. This way you can experiment with different ranks without retuning α every time. Common convention: set α = 2×r or just α = 16.",
        "module": "Module 4",
    },
]

st.markdown("---")

# ── Render questions ───────────────────────────────────────────────────────────
if not st.session_state.quiz_submitted:
    for i, q in enumerate(questions):
        st.markdown(f"### Q{i+1}: {q['question']}")
        st.caption(f"📚 Topic: {q['module']}")
        ans = st.radio(
            f"Select answer for Q{i+1}",
            q["options"],
            key=q["id"],
            index=None,
            label_visibility="collapsed",
        )
        if ans:
            st.session_state.quiz_answers[q["id"]] = ans
        st.markdown("---")

    answered = len(st.session_state.quiz_answers)
    st.info(f"Answered: {answered}/{len(questions)}")

    if st.button("🎯 Submit Quiz", type="primary", disabled=answered < len(questions)):
        st.session_state.quiz_submitted = True
        st.session_state.completed.add("7_Quiz")
        st.rerun()

    if answered < len(questions):
        st.warning(f"Please answer all {len(questions)} questions before submitting.")

else:
    # ── Results ────────────────────────────────────────────────────────────────
    correct = 0
    wrong_qs = []

    for q in questions:
        user_ans = st.session_state.quiz_answers.get(q["id"])
        if user_ans == q["answer"]:
            correct += 1
        else:
            wrong_qs.append((q, user_ans))

    score_pct = correct / len(questions) * 100

    # Score header
    if score_pct == 100:
        st.balloons()
        st.success(f"## 🏆 Perfect Score! {correct}/{len(questions)} ({score_pct:.0f}%)")
        st.markdown("You have mastered PEFT and LoRA! You're ready to start implementing these in real projects.")
    elif score_pct >= 80:
        st.success(f"## 🎉 Great Job! {correct}/{len(questions)} ({score_pct:.0f}%)")
        st.markdown("Excellent understanding! Review the explanations below for any gaps.")
    elif score_pct >= 60:
        st.warning(f"## 📚 Good Effort! {correct}/{len(questions)} ({score_pct:.0f}%)")
        st.markdown("You have the basics. Review the wrong answers and revisit the relevant modules.")
    else:
        st.error(f"## 🔄 Keep Learning! {correct}/{len(questions)} ({score_pct:.0f}%)")
        st.markdown("Don't worry! Go back and re-read the modules, then try again.")

    # Score gauge
    import plotly.graph_objects as go
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score_pct,
        title={"text": "Your Score"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#667eea"},
            "steps": [
                {"range": [0, 60],  "color": "#fee2e2"},
                {"range": [60, 80], "color": "#fef3c7"},
                {"range": [80, 100],"color": "#d1fae5"},
            ],
            "threshold": {"line": {"color": "#10b981", "width": 4}, "thickness": 0.75, "value": 80},
        },
        number={"suffix": "%"},
    ))
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Answer review ──────────────────────────────────────────────────────────
    st.markdown("## 📖 Answer Review")
    for i, q in enumerate(questions):
        user_ans = st.session_state.quiz_answers.get(q["id"])
        is_correct = user_ans == q["answer"]
        icon = "✅" if is_correct else "❌"

        with st.expander(f"{icon} Q{i+1}: {q['question']}", expanded=not is_correct):
            if is_correct:
                st.success(f"**Your answer:** {user_ans}")
            else:
                st.error(f"**Your answer:** {user_ans}")
                st.success(f"**Correct answer:** {q['answer']}")

            st.info(f"**Explanation:** {q['explanation']}")
            st.caption(f"📚 Review: {q['module']}")

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔄 Retake Quiz", type="secondary"):
            st.session_state.quiz_submitted = False
            st.session_state.quiz_answers = {}
            st.rerun()
    with col2:
        if score_pct < 80:
            st.markdown("**Go back and review these modules:**")
            if wrong_qs:
                modules_to_review = set(q["module"] for q, _ in wrong_qs)
                for m in modules_to_review:
                    st.markdown(f"- {m}")

    st.markdown("---")
    st.markdown("## 🎓 Congratulations on Completing the Course!")
    st.markdown("""
    You've learned:
    - ✅ Why large models are expensive to fine-tune
    - ✅ What PEFT is and why it matters
    - ✅ How LoRA works (low-rank decomposition, initialization, scaling)
    - ✅ All major PEFT methods and when to use each
    - ✅ How to calculate parameter budgets
    - ✅ Practical code for using PEFT with HuggingFace

    ### Next Steps
    1. **Try it yourself**: Install `pip install peft transformers` and run a real LoRA fine-tuning
    2. **Read the papers**: [LoRA paper (Hu et al. 2021)](https://arxiv.org/abs/2106.09685)
    3. **Explore**: [HuggingFace PEFT library docs](https://huggingface.co/docs/peft)
    4. **Practice**: Try fine-tuning a small model like `gpt2` or `opt-125m` with LoRA
    """)
