import streamlit as st

st.set_page_config(page_title="Introduction | PEFT Course", page_icon="🌱", layout="wide")

# Mark module visited
if "completed" not in st.session_state:
    st.session_state.completed = set()
st.session_state.completed.add("1_Introduction")

st.markdown("""
<style>
.callout{padding:1rem 1.2rem;border-radius:10px;margin:1rem 0;}
.callout-blue{background:#dbeafe;border-left:4px solid #3b82f6;}
.callout-green{background:#d1fae5;border-left:4px solid #10b981;}
.callout-yellow{background:#fef3c7;border-left:4px solid #f59e0b;}
.callout-red{background:#fee2e2;border-left:4px solid #ef4444;}
.big-stat{font-size:2.5rem;font-weight:800;color:#667eea;}
</style>
""", unsafe_allow_html=True)

st.title("🌱 Introduction: The Problem with Giant AI Models")
st.caption("Module 1 of 7 · Beginner")

# ── Why does this matter? ─────────────────────────────────────────────────────
st.markdown("## 🤔 Why Are We Here?")

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("""
    <div style="text-align:center;padding:1.5rem;background:#f3f4f6;border-radius:12px;">
      <div class="big-stat">175B</div>
      <div>Parameters in GPT-3</div>
    </div>
    """, unsafe_allow_html=True)
with col2:
    st.markdown("""
    <div style="text-align:center;padding:1.5rem;background:#f3f4f6;border-radius:12px;">
      <div class="big-stat">700GB</div>
      <div>Storage for GPT-3 weights</div>
    </div>
    """, unsafe_allow_html=True)
with col3:
    st.markdown("""
    <div style="text-align:center;padding:1.5rem;background:#f3f4f6;border-radius:12px;">
      <div class="big-stat">$4.6M</div>
      <div>Estimated GPT-3 training cost</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ── Story-based intro ─────────────────────────────────────────────────────────
st.markdown("## 📖 Let's Start with a Story")

with st.expander("🏥 Imagine you are a hospital...", expanded=True):
    st.markdown("""
    You've hired a **brilliant doctor** (a large language model like GPT or LLaMA) who knows
    almost everything about medicine, law, cooking, history, and science.

    But you need this doctor to **specialize** in diagnosing rare tropical diseases.

    You have two options:

    **Option A — Full Retraining:**
    Send the doctor back to medical school for 4 more years.
    ❌ Extremely expensive
    ❌ The doctor might *forget* other skills (called "catastrophic forgetting")
    ❌ You need to store a completely new doctor for every specialty

    **Option B — Targeted Training (PEFT):**
    Give the doctor a short, focused crash course on tropical diseases.
    ✅ Cheap and fast
    ✅ The doctor retains all existing knowledge
    ✅ You only store a tiny "specialty module" on top of the original doctor

    **PEFT is Option B.** It's the smart, efficient approach.
    """)

st.markdown("---")

# ── What is a Language Model? ─────────────────────────────────────────────────
st.markdown("## 🧩 What Exactly is a Language Model?")

tab1, tab2, tab3 = st.tabs(["📦 What it contains", "🎓 How it's trained", "🔧 Why we fine-tune"])

with tab1:
    st.markdown("""
    A large language model (LLM) is essentially a **huge collection of numbers** called **parameters** or **weights**.

    These numbers encode everything the model has learned:
    - Grammar and language structure
    - World knowledge (facts, relationships)
    - Reasoning patterns
    - Code, math, and more

    ```
    GPT-3:    175,000,000,000 parameters  (175 billion!)
    LLaMA-2:   70,000,000,000 parameters  (70 billion)
    BERT:         110,000,000 parameters  (110 million — tiny by comparison!)
    ```

    Each parameter is a floating-point number. Storing 175B float32 numbers = **~700 GB** of storage.
    """)

with tab2:
    st.markdown("""
    **Pre-training** is when the model learns from a massive dataset:

    1. Show the model billions of text examples
    2. Ask it to predict the next word (or fill in masked words)
    3. Adjust all parameters slightly when it's wrong
    4. Repeat **trillions** of times

    This process takes **weeks to months** on **thousands of GPUs**.

    The result: a model with broad, general knowledge — called a **foundation model** or **base model**.

    > 💡 Pre-training is done *once* by large companies (OpenAI, Meta, Google).
    > You and I just *use* the resulting model.
    """)

with tab3:
    st.markdown("""
    The pre-trained base model is a generalist. For specific tasks, we need to adapt it:

    | Task | Why fine-tune? |
    |------|---------------|
    | Customer support chatbot | Model should know your company's tone & policies |
    | Medical diagnosis | Model should reason precisely about clinical data |
    | Code generation | Model should follow specific coding standards |
    | Legal analysis | Model should apply jurisdiction-specific law |

    **Fine-tuning** = continuing to train the model on your specific data
    So it gets better at *your* task while keeping its general knowledge.
    """)

st.markdown("---")

# ── The problem ───────────────────────────────────────────────────────────────
st.markdown("## 😱 The Problem: Full Fine-Tuning is Impractical")

st.markdown("""
<div class="callout callout-red">
<strong>Full Fine-Tuning = updating ALL parameters of the model</strong><br>
For a 70B parameter model, this means storing and updating 70 billion numbers during training.
That requires enormous GPU memory, time, and storage.
</div>
""", unsafe_allow_html=True)

col_a, col_b = st.columns(2)
with col_a:
    st.markdown("### 🔴 Full Fine-Tuning Problems")
    st.markdown("""
    - Requires same hardware as original training
    - Need to store a **full copy** per task (700GB × number of tasks!)
    - Very slow even with powerful hardware
    - Catastrophic forgetting — can damage general capabilities
    - Practically impossible for most researchers/companies
    """)
with col_b:
    st.markdown("### 🟢 What PEFT Solves")
    st.markdown("""
    - Train only **0.1% – 1%** of parameters
    - **Freeze** the original model weights (they don't change)
    - Store only the tiny trained module (a few MB instead of GB)
    - Multiple tasks share the same base model
    - Runs on consumer GPUs (even a single RTX 3090!)
    """)

st.markdown("---")

# ── Key terms ─────────────────────────────────────────────────────────────────
st.markdown("## 📖 Key Terms to Remember")

terms = {
    "Parameter / Weight": "A number inside a neural network that is learned during training. Billions of these form a model.",
    "Pre-training": "Initial training on massive data that gives the model general knowledge. Done once by labs.",
    "Fine-tuning": "Further training on specific task data to specialize the model.",
    "Full Fine-Tuning": "Updating ALL parameters during fine-tuning. Very expensive.",
    "PEFT": "Parameter-Efficient Fine-Tuning — methods that update only a tiny subset of parameters.",
    "Frozen Weights": "Original model parameters that are kept fixed (not updated) during PEFT.",
    "Adapter / Module": "A small trainable component added to the frozen model.",
}

for term, defn in terms.items():
    with st.expander(f"**{term}**"):
        st.write(defn)

st.markdown("---")

# ── Knowledge check ────────────────────────────────────────────────────────────
st.markdown("## ✅ Quick Knowledge Check")

q1 = st.radio(
    "Why is full fine-tuning impractical for large models?",
    [
        "Because the model loses all knowledge during fine-tuning",
        "Because it requires updating billions of parameters, needing massive compute and storage",
        "Because fine-tuning always produces worse results than pre-training",
        "Because large models can't be fine-tuned at all",
    ],
    index=None,
)

if q1:
    if "requires updating billions" in q1:
        st.success("🎉 Correct! Full fine-tuning is expensive because every parameter needs gradient computation and storage.")
    else:
        st.error("Not quite. Think about *how many* parameters need to be updated and what that means for memory and storage.")

q2 = st.radio(
    "What does PEFT stand for?",
    [
        "Pre-trained Efficient Fine-Tuning",
        "Parameter-Efficient Fine-Tuning",
        "Partially-Evaluated Feature Training",
        "Parameter-Extended Fine-Tuning",
    ],
    index=None,
)

if q2:
    if "Parameter-Efficient" in q2:
        st.success("🎉 Correct! PEFT = Parameter-Efficient Fine-Tuning.")
    else:
        st.error("Not quite — the key word is *Parameter-Efficient*.")

st.markdown("---")
st.success("✅ Module 1 complete! Head to **Fine-Tuning Basics** in the sidebar next.")
