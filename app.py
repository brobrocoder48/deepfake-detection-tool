"""
Deepfake Detector – Gradio Web Interface
==========================================
Premium dark-themed UI with glassmorphism, micro-animations, and detailed
result visualizations.
"""

import gradio as gr
from PIL import Image
from detector import analyze_image
import csv
import time
import os

def log_feedback(current_verdict, is_correct):
    if not current_verdict:
        return ""
    
    file_exists = os.path.isfile("feedback.csv")
    with open("feedback.csv", mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Timestamp", "Prediction", "User Feedback"])
        writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), current_verdict, "Correct" if is_correct else "Incorrect"])
    return "✅ **Thank you for your feedback!** It helps us fine-tune the model."



# ── Custom CSS ───────────────────────────────────────────────────────────────

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Global reset ─────────────────────────────────────────────────── */
*, *::before, *::after {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    box-sizing: border-box;
}

body, .gradio-container {
    background: #0a0a1a !important;
    color: #e2e8f0 !important;
}

.gradio-container {
    max-width: 960px !important;
    margin: 0 auto !important;
    padding: 0 24px !important;
}

/* ── Hero header ──────────────────────────────────────────────────── */
.hero-section {
    text-align: center;
    padding: 48px 20px 32px;
    position: relative;
}
.hero-section::before {
    content: '';
    position: absolute;
    top: -60px; left: 50%;
    transform: translateX(-50%);
    width: 400px; height: 400px;
    background: radial-gradient(circle, rgba(99,102,241,0.15) 0%, transparent 70%);
    pointer-events: none;
    z-index: 0;
}
.hero-icon {
    font-size: 3rem;
    display: inline-block;
    margin-bottom: 8px;
    filter: drop-shadow(0 0 24px rgba(99,102,241,0.5));
    animation: float 3s ease-in-out infinite;
}
@keyframes float {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(-8px); }
}
.hero-title {
    font-size: 2.6rem !important;
    font-weight: 800 !important;
    background: linear-gradient(135deg, #818cf8, #6366f1, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 !important;
    letter-spacing: -0.5px;
}
.hero-subtitle {
    color: #94a3b8 !important;
    font-size: 1.05rem !important;
    font-weight: 400;
    margin-top: 8px !important;
}

/* ── Glass card base ──────────────────────────────────────────────── */
.glass-card {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 20px !important;
    backdrop-filter: blur(16px) !important;
    -webkit-backdrop-filter: blur(16px) !important;
    transition: border-color 0.3s ease, box-shadow 0.3s ease;
}
.glass-card:hover {
    border-color: rgba(99,102,241,0.3) !important;
    box-shadow: 0 8px 32px rgba(99,102,241,0.08) !important;
}

/* ── Upload area ──────────────────────────────────────────────────── */
.upload-section {
    padding: 4px;
}
.upload-section .image-container,
.upload-section .upload-button,
.upload-section .image-frame,
.upload-section [data-testid="image"] {
    background: rgba(255,255,255,0.03) !important;
    border: 2px dashed rgba(99,102,241,0.3) !important;
    border-radius: 16px !important;
    min-height: 340px !important;
    transition: all 0.3s ease !important;
}
.upload-section .image-container:hover,
.upload-section .upload-button:hover,
.upload-section [data-testid="image"]:hover {
    border-color: rgba(99,102,241,0.6) !important;
    background: rgba(99,102,241,0.05) !important;
    box-shadow: 0 0 40px rgba(99,102,241,0.1) !important;
}
/* Hide default labels */
.upload-section .label-wrap,
.upload-section span.svelte-1gfkn6j {
    display: none !important;
}
/* Style text inside upload */
.upload-section p, .upload-section span {
    color: #94a3b8 !important;
}
.upload-section svg {
    color: #6366f1 !important;
    opacity: 0.7;
}
/* Uploaded image styling */
.upload-section img {
    border-radius: 12px !important;
    object-fit: contain !important;
}

/* ── Analyze button ───────────────────────────────────────────────── */
.analyze-btn {
    margin-top: 16px !important;
}
.analyze-btn button {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #a78bfa 100%) !important;
    border: none !important;
    border-radius: 14px !important;
    padding: 14px 32px !important;
    font-size: 1.05rem !important;
    font-weight: 600 !important;
    color: white !important;
    letter-spacing: 0.3px;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 20px rgba(99,102,241,0.3) !important;
    width: 100% !important;
}
.analyze-btn button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(99,102,241,0.45) !important;
}
.analyze-btn button:active {
    transform: scale(0.98) !important;
}

/* ── Result panels ────────────────────────────────────────────────── */
.results-section .prose {
    font-size: inherit !important;
}

/* Section labels */
.section-label {
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #6366f1;
    margin-bottom: 12px;
    padding: 4px 10px;
    background: rgba(99,102,241,0.1);
    border-radius: 6px;
}

/* ── Footer ───────────────────────────────────────────────────────── */
.footer-text {
    text-align: center;
    color: #475569 !important;
    font-size: 0.8rem !important;
    padding: 32px 0 24px;
    letter-spacing: 0.2px;
}

/* ── Hide Gradio footer / branding ────────────────────────────────── */
footer { display: none !important; }
.built-with { display: none !important; }

/* ── Scrollbar ────────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0a0a1a; }
::-webkit-scrollbar-thumb { background: #334155; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #475569; }

/* ── Override Gradio block borders ────────────────────────────────── */
.block { border: none !important; background: transparent !important; }
.wrap { border: none !important; }
.panel { background: transparent !important; border: none !important; }
.form { background: transparent !important; border: none !important; }
"""


# ── Inference function ────────────────────────────────────────────────────────

def detect(image: Image.Image):
    """Run the full detection pipeline and format results for Gradio."""
    if image is None:
        placeholder = """
        <div style='
            text-align:center; padding:60px 24px;
            color:#475569; font-size:1rem;
        '>
            <div style='font-size:3rem; margin-bottom:12px; opacity:0.4;'>🖼️</div>
            Upload an image to get started
        </div>
        """
        return placeholder, "", "", "", gr.update(visible=False), gr.update(visible=False), "", ""

    result = analyze_image(image)

    # ── Verdict card ──
    score = result["combined_score"]
    if "REAL" in result["verdict"]:
        gradient = "linear-gradient(135deg, #065f46, #047857)"
        glow = "rgba(16,185,129,0.15)"
        icon = "✅"
        ring_color = "#10b981"
    elif "AI" in result["verdict"]:
        gradient = "linear-gradient(135deg, #7f1d1d, #991b1b)"
        glow = "rgba(239,68,68,0.15)"
        icon = "🚨"
        ring_color = "#ef4444"
    else:
        gradient = "linear-gradient(135deg, #78350f, #92400e)"
        glow = "rgba(245,158,11,0.15)"
        icon = "⚠️"
        ring_color = "#f59e0b"

    verdict_label = result["verdict"].split(" ", 1)[-1] if " " in result["verdict"] else result["verdict"]

    verdict_html = f"""
    <div style='
        background: {gradient};
        border-radius: 20px;
        padding: 32px 24px;
        text-align: center;
        box-shadow: 0 8px 40px {glow};
        border: 1px solid rgba(255,255,255,0.08);
        animation: fadeIn 0.5s ease;
    '>
        <div style='font-size: 3rem; margin-bottom: 8px;'>{icon}</div>
        <div style='
            font-size: 1.6rem; font-weight: 700;
            color: white;
            letter-spacing: 0.5px;
        '>{verdict_label}</div>
        <div style='
            margin-top: 16px;
            display: inline-flex; align-items: center; gap: 8px;
            background: rgba(0,0,0,0.25);
            padding: 8px 20px;
            border-radius: 50px;
        '>
            <div style='
                width: 10px; height: 10px;
                border-radius: 50%;
                background: {ring_color};
                box-shadow: 0 0 8px {ring_color};
            '></div>
            <span style='color: #e2e8f0; font-weight: 600; font-size: 1.1rem;'>
                {result['confidence']}% Confidence
            </span>
        </div>
        <div style='
            margin-top: 16px;
            display: flex; justify-content: center; gap: 6px;
        '>
            <div style='
                height: 4px; flex: 1; max-width: 200px;
                background: rgba(255,255,255,0.1);
                border-radius: 2px; overflow: hidden;
            '>
                <div style='
                    height: 100%;
                    width: {result["confidence"]}%;
                    background: {ring_color};
                    border-radius: 2px;
                    transition: width 1s ease;
                '></div>
            </div>
        </div>
    </div>
    <style>
        @keyframes fadeIn {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
    </style>
    """

    # ── ViT details ──
    vit_lines = []
    for label, prob in sorted(result["vit_result"].items(), key=lambda x: -x[1]):
        bar_width = max(2, int(prob * 100))
        is_ai = any(k in label.lower() for k in ("artificial", "ai", "fake", "generated"))
        color = "#ef4444" if is_ai else "#10b981"
        bg = "rgba(239,68,68,0.08)" if is_ai else "rgba(16,185,129,0.08)"
        vit_lines.append(f"""
        <div style='
            padding: 14px 16px; margin-bottom: 8px;
            background: {bg};
            border-radius: 12px;
            border: 1px solid rgba(255,255,255,0.04);
        '>
            <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;'>
                <span style='color:#e2e8f0; font-weight:600; font-size:0.95rem;'>
                    {"🤖" if is_ai else "📷"} {label.capitalize()}
                </span>
                <span style='
                    color:{color}; font-weight:700; font-size:1.1rem;
                '>{prob:.1%}</span>
            </div>
            <div style='
                background: rgba(255,255,255,0.06);
                border-radius: 6px; height: 8px;
                overflow: hidden;
            '>
                <div style='
                    width:{bar_width}%;
                    background: linear-gradient(90deg, {color}, {color}aa);
                    height:100%;
                    border-radius: 6px;
                    transition: width 0.8s ease;
                '></div>
            </div>
        </div>
        """)

    vit_html = f"""
    <div style='
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 16px;
        padding: 20px;
        animation: fadeIn 0.6s ease;
    '>
        <div style='margin-bottom: 16px;'>
            <span style='
                font-size:0.7rem; font-weight:600;
                letter-spacing:1.5px; text-transform:uppercase;
                color:#818cf8;
                padding:4px 10px;
                background:rgba(99,102,241,0.1);
                border-radius:6px;
            '>🧠 Vision Transformer</span>
        </div>
        {''.join(vit_lines)}
    </div>
    """

    # ── Frequency analysis ──
    freq_score = result["freq_score"]
    freq_pct = max(2, int(freq_score * 100))
    freq_color = "#ef4444" if freq_score > 0.5 else "#10b981" if freq_score < 0.3 else "#f59e0b"
    freq_html = f"""
    <div style='
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 16px;
        padding: 20px;
        animation: fadeIn 0.7s ease;
    '>
        <div style='margin-bottom: 16px;'>
            <span style='
                font-size:0.7rem; font-weight:600;
                letter-spacing:1.5px; text-transform:uppercase;
                color:#818cf8;
                padding:4px 10px;
                background:rgba(99,102,241,0.1);
                border-radius:6px;
            '>📊 Frequency Analysis (DCT)</span>
        </div>
        <div style='
            display: flex; align-items: center; gap: 16px;
            padding: 14px 16px;
            background: rgba(255,255,255,0.02);
            border-radius: 12px;
            border: 1px solid rgba(255,255,255,0.04);
        '>
            <div style='flex: 1;'>
                <div style='
                    background: rgba(255,255,255,0.06);
                    border-radius: 6px; height: 8px;
                    overflow: hidden;
                '>
                    <div style='
                        width:{freq_pct}%;
                        background: linear-gradient(90deg, {freq_color}, {freq_color}aa);
                        height:100%;
                        border-radius: 6px;
                        transition: width 0.8s ease;
                    '></div>
                </div>
                <div style='
                    display: flex; justify-content: space-between;
                    margin-top: 6px;
                    font-size: 0.75rem; color: #64748b;
                '>
                    <span>Real</span>
                    <span>AI-Generated</span>
                </div>
            </div>
            <div style='
                color:{freq_color}; font-weight:700; font-size:1.2rem;
                min-width: 60px; text-align: right;
            '>{freq_score:.2f}</div>
        </div>
        <p style='color:#64748b; font-size:0.8rem; margin-top:10px; padding: 0 4px;'>
            Real photos carry high-frequency sensor noise. AI images tend to be smoother.
        </p>
    </div>
    """

    # ── Metadata ──
    meta_score = result["meta_score"]
    meta_pct = max(2, int(meta_score * 100))
    meta_color = "#ef4444" if meta_score > 0.5 else "#10b981" if meta_score < 0.3 else "#f59e0b"
    meta_icon = "❌" if meta_score > 0.7 else "⚠️" if meta_score > 0.3 else "✅"
    meta_html = f"""
    <div style='
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 16px;
        padding: 20px;
        animation: fadeIn 0.8s ease;
    '>
        <div style='margin-bottom: 16px;'>
            <span style='
                font-size:0.7rem; font-weight:600;
                letter-spacing:1.5px; text-transform:uppercase;
                color:#818cf8;
                padding:4px 10px;
                background:rgba(99,102,241,0.1);
                border-radius:6px;
            '>🏷️ Metadata (EXIF)</span>
        </div>
        <div style='
            padding: 14px 16px;
            background: rgba(255,255,255,0.02);
            border-radius: 12px;
            border: 1px solid rgba(255,255,255,0.04);
            display: flex; align-items: center; gap: 12px;
        '>
            <div style='font-size: 1.5rem;'>{meta_icon}</div>
            <div style='flex: 1;'>
                <div style='color:#e2e8f0; font-weight:600; font-size:0.9rem; margin-bottom:4px;'>
                    Suspicion: {meta_score:.0%}
                </div>
                <div style='color:#94a3b8; font-size:0.82rem;'>
                    {result['meta_explanation']}
                </div>
            </div>
        </div>
    </div>
    """

    return verdict_html, vit_html, freq_html, meta_html, gr.update(visible=True), gr.update(visible=True), "", result["verdict"]


# ── Build the Gradio app ─────────────────────────────────────────────────────

with gr.Blocks(css=CUSTOM_CSS, theme=gr.themes.Base()) as demo:

    # Header
    gr.HTML("""
    <div class='hero-section'>
        <div class='hero-icon'>🛡️</div>
        <h1 class='hero-title'>Deepfake Detector</h1>
        <p class='hero-subtitle'>
            AI-powered image forensics — combining deep learning, frequency analysis &amp; metadata inspection
        </p>
    </div>
    """)

    with gr.Row(equal_height=False):
        # Left column: upload
        with gr.Column(scale=1, elem_classes=["upload-section"]):
            img_input = gr.Image(
                type="pil",
                label="Upload Image",
                height=360,
                sources=["upload", "clipboard"],
                show_label=False,
            )
            btn = gr.Button(
                "🔍  Analyze Image",
                variant="primary",
                size="lg",
                elem_classes=["analyze-btn"],
            )

        # Right column: results
        with gr.Column(scale=1, elem_classes=["results-section"]):
            verdict_out = gr.HTML()
            vit_out = gr.HTML()
            freq_out = gr.HTML()
            meta_out = gr.HTML()
            
            with gr.Column():
                gr.Markdown("<h3 style='color:#cbd5e0; margin-bottom:8px;'>Was this prediction correct?</h3>")
                with gr.Row():
                    fb_up = gr.Button("👍 Yes, Correct", visible=False)
                    fb_down = gr.Button("👎 No, Incorrect", visible=False)
                fb_msg = gr.Markdown("")
            current_verdict = gr.State("")

    btn.click(
        fn=detect,
        inputs=img_input,
        outputs=[verdict_out, vit_out, freq_out, meta_out, fb_up, fb_down, fb_msg, current_verdict],
    )
    
    fb_up.click(fn=lambda v: log_feedback(v, True), inputs=[current_verdict], outputs=[fb_msg])
    fb_down.click(fn=lambda v: log_feedback(v, False), inputs=[current_verdict], outputs=[fb_msg])

    gr.HTML("""
    <p class='footer-text'>
        Powered by Vision Transformer · DCT Frequency Analysis · EXIF Metadata Heuristics
    </p>
    """)


if __name__ == "__main__":
    demo.launch(share=False)
