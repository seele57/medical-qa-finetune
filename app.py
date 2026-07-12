#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
=================================================================
医学问答助手 - 模型对比演示界面 (Streamlit Dark Theme)
=================================================================
4 个 Tab：
  1. 模型对比  - 预计算的基座 vs 微调回答对比
  2. 训练分析  - Loss 曲线 + LoRA/训练参数
  3. 在线问答  - 实时推理（需加载模型）
  4. 项目概览  - 技术架构与关键成果

使用方法：
  1. 先运行: python scripts/generate_demo_data.py
  2. 再启动: streamlit run app.py
=================================================================
"""

import os
import sys
import json
from pathlib import Path

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# 项目根目录
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# ============================================================
# 页面配置
# ============================================================
st.set_page_config(
    page_title="医学问答助手 - QLoRA微调对比",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================
# 自定义暗黑主题 CSS
# ============================================================
DARK_CSS = """
<style>
/* ---------- 全局 ---------- */
.stApp { background-color: #0e1117; color: #FAFAFA; }

/* ---------- 标签页 ---------- */
.stTabs [data-baseweb="tab-list"] {
    background-color: #1a1a2e;
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 10px 24px;
    color: #9CA3AF;
    font-weight: 600;
    font-size: 0.95rem;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #7C3AED, #5B21B6);
    color: white !important;
}

/* ---------- 卡片 ---------- */
.card {
    background-color: #1e1e32;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    border: 1px solid #2d2d4a;
}
.card-base {
    border-left: 4px solid #6B7280;
}
.card-finetuned {
    border-left: 4px solid #10B981;
}
.card-title {
    font-size: 1.1rem;
    font-weight: 700;
    margin-bottom: 0.75rem;
}
.card-body {
    font-size: 0.92rem;
    line-height: 1.7;
    color: #D1D5DB;
}

/* ---------- 统计数字 ---------- */
.stat-box {
    background: linear-gradient(135deg, #1a1a2e 0%, #2d2d4a 100%);
    border-radius: 12px;
    padding: 1.25rem;
    text-align: center;
    border: 1px solid #3d3d5c;
}
.stat-number {
    font-size: 2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #7C3AED, #A78BFA);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.stat-label {
    font-size: 0.85rem;
    color: #9CA3AF;
    margin-top: 0.25rem;
}

/* ---------- 分类标签 ---------- */
.cat-tag {
    display: inline-block;
    padding: 2px 12px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    margin-right: 6px;
}

/* ---------- 架构图代码块 ---------- */
.arch-code {
    background-color: #0d0d1a;
    border: 1px solid #2d2d4a;
    border-radius: 8px;
    padding: 1rem;
    font-family: 'Cascadia Code', 'Fira Code', monospace;
    font-size: 0.82rem;
    line-height: 1.6;
    color: #A5B4FC;
    white-space: pre;
    overflow-x: auto;
}

/* ---------- 按钮 ---------- */
.stButton > button {
    border-radius: 10px;
    font-weight: 600;
}

/* ---------- 侧边区域 ---------- */
section[data-testid="stSidebar"] {
    background-color: #12121e;
}

/* ---------- 对比高亮 ---------- */
.diff-better { color: #10B981; font-weight: 600; }
.diff-worse  { color: #EF4444; font-weight: 600; }
.diff-same   { color: #6B7280; }

/* ---------- 警告框 ---------- */
.warn-box {
    background: linear-gradient(135deg, #7C3AED22, #5B21B622);
    border: 1px solid #7C3AED55;
    border-radius: 10px;
    padding: 1rem 1.25rem;
    color: #C4B5FD;
    font-size: 0.9rem;
}
</style>
"""
st.markdown(DARK_CSS, unsafe_allow_html=True)


# ============================================================
# 数据加载
# ============================================================
@st.cache_data
def load_demo_data():
    """加载预计算演示数据"""
    data_path = PROJECT_ROOT / "output" / "demo_data.json"
    if not data_path.exists():
        return None
    with open(data_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# Tab 1: 模型对比
# ============================================================
def render_comparison(data):
    st.markdown("## 📊 模型对比")
    st.markdown("基座模型 (Qwen2.5-1.5B) vs QLoRA 微调后模型的回答对比，数据预计算，秒级加载。")

    comparisons = data["comparisons"]
    categories = data["metadata"].get("categories", [])

    # 分类筛选
    col_filter1, col_filter2 = st.columns([1, 3])
    with col_filter1:
        selected_cat = st.selectbox("按科室筛选", ["全部"] + categories, key="cat_filter")
    with col_filter2:
        st.markdown("")

    filtered = comparisons if selected_cat == "全部" else [
        c for c in comparisons if c["category"] == selected_cat
    ]

    # 逐题展示
    for item in filtered:
        cat_colors = {
            "内科": "#3B82F6", "外科": "#F59E0B", "儿科": "#EC4899",
            "妇科": "#8B5CF6", "皮肤科": "#10B981", "中医": "#EF4444",
        }
        cat_color = cat_colors.get(item["category"], "#6B7280")

        st.markdown(f"""
        <div style="margin-bottom:0.5rem;">
            <span class="cat-tag" style="background:{cat_color}33;color:{cat_color};border:1px solid {cat_color}55;">
                {item['category']}
            </span>
            <span style="font-size:1.05rem;font-weight:600;color:#FAFAFA;">
                {item['question']}
            </span>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div class="card card-base">
                <div class="card-title" style="color:#9CA3AF;">🤖 基座模型</div>
                <div class="card-body">{item['base_response'][:500]}{'...' if len(item['base_response'])>500 else ''}</div>
                <div style="margin-top:0.75rem;font-size:0.8rem;color:#6B7280;">
                    字数: {item['base_length']}
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            length_diff = item["finetuned_length"] - item["base_length"]
            diff_class = "diff-better" if length_diff > 0 else ("diff-worse" if length_diff < 0 else "diff-same")
            diff_text = f"+{length_diff}" if length_diff > 0 else str(length_diff)

            st.markdown(f"""
            <div class="card card-finetuned">
                <div class="card-title" style="color:#10B981;">🎯 微调模型 (+QLoRA)</div>
                <div class="card-body">{item['finetuned_response'][:500]}{'...' if len(item['finetuned_response'])>500 else ''}</div>
                <div style="margin-top:0.75rem;font-size:0.8rem;color:#6B7280;">
                    字数: {item['finetuned_length']}
                    <span class="{diff_class}">({diff_text})</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")


# ============================================================
# Tab 2: 训练分析
# ============================================================
def render_training(data):
    st.markdown("## 📈 训练分析")

    meta = data.get("metadata", {})
    lc = data.get("loss_curve", [])
    elc = data.get("eval_loss_curve", [])

    # ---- 顶部统计 ----
    col1, col2, col3, col4 = st.columns(4)
    stats = [
        ("训练轮数", f"{meta.get('num_train_epochs', '?')}", "epochs"),
        ("最终 Train Loss", f"{meta.get('final_train_loss', '?')}", ""),
        ("最终 Eval Loss", f"{meta.get('final_eval_loss', '?')}", ""),
        ("总步数", f"{meta.get('total_steps', '?')}", "steps"),
    ]
    for c, (label, value, unit) in zip([col1, col2, col3, col4], stats):
        with c:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-number">{value}</div>
                <div class="stat-label">{label} {unit}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("")

    # ---- Loss 曲线 (Plotly) ----
    if lc:
        fig = make_subplots(rows=1, cols=1)

        # Train loss
        fig.add_trace(go.Scatter(
            x=[e["step"] for e in lc],
            y=[e["loss"] for e in lc],
            mode="lines+markers",
            name="Train Loss",
            line=dict(color="#7C3AED", width=2.5),
            marker=dict(size=5),
            hovertemplate="Step %{x}<br>Loss %{y:.4f}<extra></extra>",
        ))

        # Eval loss
        if elc:
            fig.add_trace(go.Scatter(
                x=[e["step"] for e in elc],
                y=[e["eval_loss"] for e in elc],
                mode="lines+markers",
                name="Eval Loss",
                line=dict(color="#F59E0B", width=2.5, dash="dash"),
                marker=dict(size=6, symbol="diamond"),
                hovertemplate="Step %{x}<br>Eval Loss %{y:.4f}<extra></extra>",
            ))

        fig.update_layout(
            title=dict(text="Loss 曲线", font=dict(size=18, color="#FAFAFA")),
            paper_bgcolor="#0e1117",
            plot_bgcolor="#1a1a2e",
            font=dict(color="#9CA3AF"),
            xaxis=dict(title="Step", gridcolor="#2d2d4a", zerolinecolor="#2d2d4a"),
            yaxis=dict(title="Loss", gridcolor="#2d2d4a", zerolinecolor="#2d2d4a"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                        font=dict(color="#D1D5DB")),
            hovermode="x unified",
            height=420,
            margin=dict(l=60, r=30, t=80, b=50),
        )
        st.plotly_chart(fig, use_container_width=True)

    # ---- LoRA 配置 ----
    lora_cfg = data.get("lora_config", {})
    tc = data.get("training_config", {})

    col_lora, col_train = st.columns(2)

    with col_lora:
        st.markdown("### ⚙️ LoRA 配置")
        if lora_cfg:
            lora_items = [
                ("基座模型", lora_cfg.get("base_model_name_or_path", "—")),
                ("秩 (r)", lora_cfg.get("r", "—")),
                ("缩放因子 (α)", lora_cfg.get("lora_alpha", "—")),
                ("Dropout", lora_cfg.get("lora_dropout", "—")),
                ("目标模块", ", ".join(lora_cfg.get("target_modules", []))),
                ("任务类型", lora_cfg.get("task_type", "—")),
            ]
        else:
            lora_items = [("r", 8), ("lora_alpha", 16), ("lora_dropout", 0.05),
                          ("target_modules", "q,k,v,o_proj")]

        for label, val in lora_items:
            st.markdown(f"**{label}**  `{val}`")

    with col_train:
        st.markdown("### 📋 训练参数")
        train_items = [
            ("训练轮数", tc.get("num_train_epochs", "—")),
            ("Batch Size", tc.get("per_device_train_batch_size", "—")),
            ("梯度累积", tc.get("gradient_accumulation_steps", "—")),
            ("学习率", tc.get("learning_rate", "—")),
            ("Warmup Ratio", tc.get("warmup_ratio", "—")),
            ("最大序列长度", tc.get("max_seq_length", "—")),
        ]
        for label, val in train_items:
            st.markdown(f"**{label}**  `{val}`")


# ============================================================
# Tab 3: 在线问答
# ============================================================
def render_live_qa():
    st.markdown("## 💬 在线问答")
    st.markdown("实时加载模型并生成回答，体验微调后的医学问答效果。")

    st.markdown("""
    <div class="warn-box">
        ⚠️ 首次使用需加载模型到 GPU，约需 30 秒。4GB 显存环境下可能较慢，请耐心等待。
    </div>
    """, unsafe_allow_html=True)

    # 问答输入
    question = st.text_input(
        "输入医学问题",
        placeholder="例如：感冒发烧应该怎么办？",
        key="live_question",
    )

    # 快捷问题
    quick_qs = [
        "感冒发烧38.5度应该怎么处理？",
        "高血压患者饮食需要注意什么？",
        "失眠应该怎么调理？",
    ]
    cols = st.columns(len(quick_qs))
    selected_q = None
    for col, q in zip(cols, quick_qs):
        with col:
            if st.button(q[:12] + "...", key=f"quick_{q[:6]}"):
                selected_q = q

    if selected_q:
        question = selected_q

    # 模型选择
    model_choice = st.radio("选择模型", ["微调模型（推荐）", "基座模型"], horizontal=True, key="model_choice")

    # 生成
    if st.button("🚀 生成回答", type="primary", key="gen_btn") and question:
        import config

        @st.cache_resource
        def load_finetuned():
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
            import torch
            bnb = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
            )
            merged = getattr(config, "MERGED_MODEL_DIR", config.OUTPUT_DIR / "merged_model")
            if (merged / "model.safetensors").exists() or (merged / "model.bin").exists():
                tok = AutoTokenizer.from_pretrained(str(merged), trust_remote_code=True)
                mdl = AutoModelForCausalLM.from_pretrained(
                    str(merged), quantization_config=bnb, device_map="auto",
                    trust_remote_code=True, torch_dtype=torch.bfloat16,
                )
            else:
                return None, None
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            mdl.eval()
            return mdl, tok

        @st.cache_resource
        def load_base():
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
            import torch
            bnb = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
            )
            tok = AutoTokenizer.from_pretrained(
                config.MODEL_NAME, trust_remote_code=True, cache_dir=config.MODEL_CACHE_DIR,
            )
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            mdl = AutoModelForCausalLM.from_pretrained(
                config.MODEL_NAME, quantization_config=bnb, device_map="auto",
                trust_remote_code=True, cache_dir=config.MODEL_CACHE_DIR,
                torch_dtype=torch.bfloat16,
            )
            mdl.eval()
            return mdl, tok

        import torch

        SYSTEM_PROMPT = """你是一位专业的医学问答助手。请根据用户的问题，提供准确、科学、有帮助的医学建议。请注意：
1. 回答应该基于医学知识，但不能替代专业医生的诊断
2. 对于严重症状，建议用户及时就医
3. 用通俗易懂的语言解释医学概念"""

        prompt = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"

        if "微调" in model_choice:
            with st.spinner("加载微调模型中（首次约30秒）..."):
                model, tokenizer = load_finetuned()
            if model is None:
                st.error("未找到微调模型，请先运行 merge_lora.py")
                return
        else:
            with st.spinner("加载基座模型中..."):
                model, tokenizer = load_base()

        with st.spinner("生成中..."):
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=512, temperature=0.7, top_p=0.9,
                    do_sample=True, repetition_penalty=1.1,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            response = tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
            ).strip()

        model_label = "🎯 微调模型" if "微调" in model_choice else "🤖 基座模型"
        border_class = "card-finetuned" if "微调" in model_choice else "card-base"
        st.markdown(f"""
        <div class="card {border_class}">
            <div class="card-title" style="color:#10B981;">{model_label}</div>
            <div class="card-body">{response}</div>
        </div>
        """, unsafe_allow_html=True)


# ============================================================
# Tab 4: 项目概览
# ============================================================
def render_overview(data):
    st.markdown("## 🏗️ 项目概览")

    meta = data.get("metadata", {}) if data else {}

    # ---- 核心数据 ----
    col1, col2, col3, col4 = st.columns(4)
    overview_stats = [
        ("基座模型", "Qwen2.5-1.5B", "4-bit QLoRA"),
        ("LoRA 权重", "8.7 MB", "仅 0.1% 参数"),
        ("训练数据", "55 条", "6 科室覆盖"),
        ("训练时长", "~5 min", "3 epochs"),
    ]
    for c, (label, val, sub) in zip([col1, col2, col3, col4], overview_stats):
        with c:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-number" style="font-size:1.4rem;">{val}</div>
                <div class="stat-label">{label}<br><span style="color:#6B7280;">{sub}</span></div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("")

    # ---- 技术架构 ----
    st.markdown("### 🔧 技术架构")
    st.markdown("""
    <div class="arch-code">  ┌──────────────────────────────────────────────────┐
  │            QLoRA 微调流程                         │
  ├──────────────────────────────────────────────────┤
  │                                                  │
  │   基座模型 Qwen2.5-1.5B-Instruct                 │
  │          │                                       │
  │          ▼                                       │
  │   4-bit NF4 量化 (BitsAndBytesConfig)            │
  │          │                                       │
  │          ▼                                       │
  │   + LoRA 适配器 (r=8, α=16, dropout=0.05)       │
  │     目标: q_proj, k_proj, v_proj, o_proj         │
  │          │                                       │
  │          ▼                                       │
  │   SFTTrainer (trl 1.5.1) 有监督微调              │
  │     3 epochs · batch=1 · grad_accum=16           │
  │          │                                       │
  │          ▼                                       │
  │   合并权重 → 完整医学问答模型 🏥                   │
  │                                                  │
  └──────────────────────────────────────────────────┘</div>
    """, unsafe_allow_html=True)

    # ---- 关键成果 ----
    st.markdown("### 🏆 关键成果")

    col_r1, col_r2 = st.columns(2)
    with col_r1:
        st.markdown("""
        <div class="card">
            <div class="card-title" style="color:#7C3AED;">⚡ 硬件效率</div>
            <div class="card-body">
            • 4GB 显存 (RTX 3050) 完成完整微调<br>
            • 4-bit 量化 + LoRA，仅训练 0.1% 参数<br>
            • LoRA 权重仅 8.7MB，秒级部署<br>
            • gradient_checkpointing 以计算换显存
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_r2:
        st.markdown("""
        <div class="card">
            <div class="card-title" style="color:#10B981;">🎯 效果提升</div>
            <div class="card-body">
            • 微调后回答更贴合医学领域语境<br>
            • 回答结构更规范（分点、建议就医）<br>
            • Loss: 1.623 → 1.593 (3 epochs)<br>
            • 6 科室覆盖，泛化能力良好
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ---- 技术栈 ----
    st.markdown("### 🛠️ 技术栈")
    tech_stack = [
        ("框架", "PyTorch 2.6 + Transformers 5.x + PEFT + trl 1.5.1"),
        ("量化", "BitsAndBytes NF4 4-bit + 双量化"),
        ("微调", "QLoRA (LoRA r=8, α=16, dropout=0.05)"),
        ("数据", "55 条医学问答（内科/外科/儿科/妇科/皮肤科/中医）"),
        ("推理", "合并模型直接加载 / LoRA 权重热插拔"),
        ("演示", "Streamlit + Plotly 暗黑主题"),
    ]
    for label, desc in tech_stack:
        st.markdown(f"**{label}**  `{desc}`")

    # ---- 兼容性踩坑 ----
    st.markdown("### 🐛 兼容性踩坑记录")
    st.markdown("""
    <div class="card">
    <div class="card-body" style="font-size:0.88rem;">
    1. <b>内存不足静默退出</b> → 加载顺序互换（先数据后模型）+ keep_in_memory=False<br>
    2. <b>Windows GBK 编码</b> → $env:PYTHONUTF8="1"<br>
    3. <b>trl 1.5.1 API 变更</b> → tokenizer= → processing_class=, 移除 max_seq_length<br>
    4. <b>safetensors 格式</b> → 检测逻辑同时支持 .bin 和 .safetensors<br>
    5. <b>数据集缺 text 字段</b> → .map(format_to_text) 生成 ChatML 格式<br>
    6. <b>eval_strategy 对齐</b> → load_best_model_at_end 需要 eval 和 save 策略一致
    </div>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# 主函数
# ============================================================
def main():
    # 标题
    st.markdown("""
    <div style="text-align:center;padding:1.5rem 0 0.5rem;">
        <span style="font-size:2rem;font-weight:800;
                     background:linear-gradient(135deg,#7C3AED,#A78BFA);
                     -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
            🏥 医学问答助手
        </span><br>
        <span style="font-size:1rem;color:#9CA3AF;">
            QLoRA 微调对比演示 · Qwen2.5-1.5B-Instruct
        </span>
    </div>
    """, unsafe_allow_html=True)

    # 加载数据
    data = load_demo_data()

    if data is None:
        st.warning("⚠️ 未找到预计算数据，请先运行：")
        st.code("$env:PYTHONUTF8='1'; $env:HF_DATASETS_OFFLINE='1'; python scripts/generate_demo_data.py", language="powershell")
        st.stop()

    # 4 个 Tab
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 模型对比",
        "📈 训练分析",
        "💬 在线问答",
        "🏗️ 项目概览",
    ])

    with tab1:
        render_comparison(data)

    with tab2:
        render_training(data)

    with tab3:
        render_live_qa()

    with tab4:
        render_overview(data)

    # 页脚
    st.markdown("""
    <div style="text-align:center;padding:2rem 0 1rem;color:#4B5563;font-size:0.8rem;">
        Medical QA QLoRA Demo · Built with Streamlit + Plotly · Qwen2.5-1.5B-Instruct
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
