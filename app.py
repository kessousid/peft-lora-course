import streamlit as st

st.set_page_config(
    page_title="PEFT & LoRA: A Beginner's Guide",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .hero-title {
    font-size: 3rem; font-weight: 800;
    background: linear-gradient(135deg, #667eea, #764ba2);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    text-align: center; margin-bottom: 0.2rem;
  }
  .hero-sub {
    text-align: center; font-size: 1.2rem; color: #555; margin-bottom: 2rem;
  }
  .card {
    background: white; border-radius: 12px; padding: 1.5rem;
    box-shadow: 0 4px 16px rgba(0,0,0,0.08); margin-bottom: 1rem;
  }
  .module-badge {
    display: inline-block; padding: 0.3rem 0.8rem; border-radius: 20px;
    font-size: 0.8rem; font-weight: 600; margin-bottom: 0.5rem;
  }
  .badge-beginner  { background:#d1fae5; color:#065f46; }
  .badge-core      { background:#dbeafe; color:#1e40af; }
  .badge-advanced  { background:#ede9fe; color:#5b21b6; }
  .badge-practice  { background:#fef3c7; color:#92400e; }
  .progress-bar-wrap {
    background:#e5e7eb; border-radius:999px; height:12px; margin-top:0.4rem;
  }
  .progress-bar {
    height:12px; border-radius:999px;
    background: linear-gradient(90deg,#667eea,#764ba2);
  }
</style>
""", unsafe_allow_html=True)

# ── Hero ─────────────────────────────────────────────────────────────────────
st.markdown('<p class="hero-title">🧠 PEFT & LoRA</p>', unsafe_allow_html=True)
st.markdown('<p class="hero-sub">A Complete Beginner\'s Interactive Course on Parameter-Efficient Fine-Tuning</p>', unsafe_allow_html=True)

# ── Progress tracker (stored in session_state) ────────────────────────────────
if "completed" not in st.session_state:
    st.session_state.completed = set()

modules = [
    ("1_Introduction",        "🌱 Introduction",           "beginner"),
    ("2_Fine_Tuning_Basics",  "⚙️ Fine-Tuning Basics",     "core"),
    ("3_What_is_PEFT",        "💡 What is PEFT?",           "core"),
    ("4_LoRA_Explained",      "🔢 LoRA Explained",          "core"),
    ("5_PEFT_Methods",        "🗂️ PEFT Methods",            "advanced"),
    ("6_Hands_On",            "🛠️ Hands-On Playground",     "practice"),
    ("7_Quiz",                "🎯 Quiz & Review",           "practice"),
]

done = len(st.session_state.completed)
total = len(modules)
pct = int(done / total * 100)

st.markdown("### Your Progress")
col_p, col_n = st.columns([3, 1])
with col_p:
    st.markdown(f"""
    <div class="progress-bar-wrap">
      <div class="progress-bar" style="width:{pct}%"></div>
    </div>
    """, unsafe_allow_html=True)
with col_n:
    st.markdown(f"**{done}/{total}** modules done")

st.markdown("---")

# ── Module cards ──────────────────────────────────────────────────────────────
st.markdown("### 📚 Course Modules")

badge_map = {
    "beginner": "badge-beginner",
    "core":     "badge-core",
    "advanced": "badge-advanced",
    "practice": "badge-practice",
}
label_map = {
    "beginner": "Beginner",
    "core":     "Core Concept",
    "advanced": "Advanced",
    "practice": "Practice",
}

descriptions = {
    "1_Introduction":       "Why do we need PEFT? Understand the problem with full fine-tuning of billion-parameter models.",
    "2_Fine_Tuning_Basics": "Learn what fine-tuning means, how it works, and why it's expensive.",
    "3_What_is_PEFT":       "Discover the family of techniques that make fine-tuning affordable for everyone.",
    "4_LoRA_Explained":     "Deep dive into Low-Rank Adaptation — the math made visual and intuitive.",
    "5_PEFT_Methods":       "Compare LoRA, Prefix Tuning, Adapters, Prompt Tuning, and IA³.",
    "6_Hands_On":           "Interactive parameter playground — see how changing rank affects LoRA matrices.",
    "7_Quiz":               "Test your knowledge with an interactive quiz and get instant feedback.",
}

cols = st.columns(2)
for i, (key, name, level) in enumerate(modules):
    checked = key in st.session_state.completed
    with cols[i % 2]:
        tick = "✅" if checked else "⬜"
        st.markdown(f"""
        <div class="card">
          <span class="module-badge {badge_map[level]}">{label_map[level]}</span>
          <h4 style="margin:0.3rem 0">{tick} {name}</h4>
          <p style="color:#666;font-size:0.9rem;margin:0">{descriptions[key]}</p>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")

# ── Quick-start tip ────────────────────────────────────────────────────────────
st.info("👈 **Use the sidebar** to navigate between modules. Start with **Introduction** if you're new!", icon="💡")

st.markdown("""
### What You'll Learn

| Topic | Key Takeaway |
|-------|-------------|
| Full Fine-Tuning | Updates *all* weights — memory-hungry and slow |
| PEFT | Only trains a tiny fraction of parameters |
| LoRA | Decomposes weight updates into two small matrices |
| Adapters | Inserts small trainable layers inside frozen model |
| Prompt Tuning | Learns soft tokens prepended to input |
| Practical Use | When & why to pick each method |
""")
