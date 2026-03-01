# 🧠 PEFT & LoRA: A Beginner's Interactive Course

An interactive Streamlit learning app that explains **Parameter-Efficient Fine-Tuning (PEFT)** and **LoRA (Low-Rank Adaptation)** from scratch — no advanced math required.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://peft-lora-course.streamlit.app)

---

## 📚 What You'll Learn

| Module | Topic |
|--------|-------|
| 1 | Why giant AI models are hard to fine-tune |
| 2 | How neural network training works |
| 3 | The PEFT family of methods |
| 4 | LoRA — deep dive with interactive visualizations |
| 5 | Comparison of all major PEFT methods |
| 6 | Hands-on playground (parameter calculator, rank explorer) |
| 7 | Interactive quiz with instant feedback |

---

## 🚀 Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/peft-lora-course.git
cd peft-lora-course
pip install -r requirements.txt
streamlit run app.py
```

## 🌐 Deploy on Streamlit Cloud

1. Fork this repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app**
4. Select your fork → `main` branch → `app.py`
5. Click **Deploy**

---

## 🗂️ Project Structure

```
peft-lora-course/
├── app.py                    # Home page with progress tracker
├── requirements.txt
├── .streamlit/
│   └── config.toml           # Theme configuration
└── pages/
    ├── 1_Introduction.py     # Why PEFT matters
    ├── 2_Fine_Tuning_Basics.py  # Neural network training basics
    ├── 3_What_is_PEFT.py     # PEFT overview and taxonomy
    ├── 4_LoRA_Explained.py   # LoRA deep dive + visualizations
    ├── 5_PEFT_Methods.py     # All methods compared
    ├── 6_Hands_On.py         # Interactive playground
    └── 7_Quiz.py             # 10-question quiz
```

## 🛠️ Tech Stack

- **Streamlit** — interactive web app framework
- **Plotly** — interactive charts and visualizations
- **NumPy** — numerical simulations

## 📖 References

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (Hu et al., 2021)
- [The Power of Scale for Parameter-Efficient Prompt Tuning](https://arxiv.org/abs/2104.08691) (Lester et al., 2021)
- [Prefix-Tuning: Optimizing Continuous Prompts for Generation](https://arxiv.org/abs/2101.00190) (Li & Liang, 2021)
- [HuggingFace PEFT Library](https://github.com/huggingface/peft)
