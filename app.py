import streamlit as st
import numpy as np
import pandas as pd
import pickle
import plotly.graph_objects as go
from tensorflow.keras.models import load_model
from genetic_algorithm import DrugDosageGA
from report_extractor import extract_from_report
import google.generativeai as genai
import os
from dotenv import load_dotenv
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────
# GEMINI API KEY CONFIGURATION
# ─────────────────────────────────────────────────────────
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    st.error("❌ GEMINI_API_KEY not found! Please create a `.env` file with your Gemini API key.")
    st.stop()

genai.configure(api_key=GEMINI_API_KEY)
 
# ─────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Drug Dosage Optimizer",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="collapsed"
)
 
# ─────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }
    .main { background-color: #0a0e1a; }
 
    .metric-card {
        background: linear-gradient(135deg, #1a1f35 0%, #0f1424 100%);
        border: 1px solid #2d3561; border-radius: 16px;
        padding: 20px 24px; text-align: center;
    }
    .metric-title { color: #6b7db3; font-size: 13px; font-weight: 600;
                    letter-spacing: 1px; text-transform: uppercase; }
    .metric-value { color: #00d4ff; font-size: 32px; font-weight: 700; margin: 6px 0; }
    .metric-sub   { color: #8892b0; font-size: 12px; }
 
    .result-banner {
        background: linear-gradient(90deg, #00d4ff22, #7b2ff722);
        border-left: 4px solid #00d4ff; border-radius: 12px;
        padding: 24px 28px; margin: 16px 0;
    }
    .result-title { color: #00d4ff; font-size: 14px; font-weight: 600;
                    letter-spacing: 2px; text-transform: uppercase; }
    .result-value { color: #ffffff; font-size: 42px; font-weight: 700; }
    .result-drug  { color: #8892b0; font-size: 16px; }
 
    .warning-card {
        background: #ff6b0011; border: 1px solid #ff6b0044;
        border-radius: 12px; padding: 16px 20px;
        color: #ffaa44; font-size: 13px;
    }
    .report-card {
        background: linear-gradient(135deg, #0d1f35, #0a1628);
        border: 1px solid #1a4a7a; border-radius: 16px; padding: 20px 24px;
    }
    .report-field { color: #6b9fd4; font-size: 12px; font-weight: 600;
                    letter-spacing: 1px; text-transform: uppercase; margin-bottom: 2px; }
    .report-value { color: #e0eeff; font-size: 16px; font-weight: 500; margin-bottom: 14px; }
    .section-header { color: #00d4ff; font-size: 11px; font-weight: 600;
                      letter-spacing: 2px; text-transform: uppercase; margin-bottom: 4px; }
    .badge-low    { background:#00ff8822; color:#00ff88; padding:4px 14px;
                    border-radius:20px; font-weight:600; }
    .badge-medium { background:#ffaa0022; color:#ffaa00; padding:4px 14px;
                    border-radius:20px; font-weight:600; }
    .badge-high   { background:#ff444422; color:#ff4444; padding:4px 14px;
                    border-radius:20px; font-weight:600; }
    .stButton>button {
        background: linear-gradient(90deg, #00d4ff, #7b2ff7);
        color: white; border: none; border-radius: 10px;
        padding: 12px 32px; font-weight: 600; font-size: 16px;
        width: 100%; cursor: pointer;
    }
</style>
""", unsafe_allow_html=True)
 
# ─────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────
DISEASES     = ['Diabetes', 'Hypertension', 'Infection', 'Pain', 'Heart Disease']
DRUG_MAP     = {
    'Diabetes'     : ('Metformin',   500,  2000),
    'Hypertension' : ('Amlodipine',    5,    10),
    'Infection'    : ('Amoxicillin', 250,  1000),
    'Pain'         : ('Ibuprofen',   200,   800),
    'Heart Disease': ('Aspirin',      75,   325),
}
DISEASE_CODE = {d: i for i, d in enumerate(DISEASES)}
 
# ─────────────────────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    rf_model      = pickle.load(open('rf_severity_model.pkl', 'rb'))
    le            = pickle.load(open('label_encoder.pkl', 'rb'))
    scaler        = pickle.load(open('feature_scaler.pkl', 'rb'))
    dosage_scaler = pickle.load(open('dosage_scaler.pkl', 'rb'))
    dl_model      = load_model('dl_dosage_model.h5', compile=False)
    return rf_model, le, scaler, dosage_scaler, dl_model
 
try:
    rf_model, le, scaler, dosage_scaler, dl_model = load_models()
except Exception as e:
    st.error(f"⚠️ Models not found. Run `python train_models.py` first.\n\n{e}")
    st.stop()
 
 
# ─────────────────────────────────────────────────────────
# PREDICTION ENGINE
# ─────────────────────────────────────────────────────────
def run_prediction(age, weight, gender_code, disease,
                   blood_pressure, glucose, kidney_fn,
                   liver_fn, allergy_flag, generations=50, pop_size=100):
    disease_code              = DISEASE_CODE[disease]
    drug_name, min_dose, max_dose = DRUG_MAP[disease]
 
    features_raw    = np.array([[age, weight, gender_code, disease_code,
                                  blood_pressure, glucose,
                                  kidney_fn, liver_fn, int(allergy_flag)]])
    features_scaled = scaler.transform(features_raw)
 
    # ML — Severity
    severity_code  = rf_model.predict(features_scaled)[0]
    severity_proba = rf_model.predict_proba(features_scaled)[0]
    severity_label = le.inverse_transform([severity_code])[0]
 
    # DL — Dosage
    bp_f       = (blood_pressure - 90) / 90
    gl_f       = (glucose - 70) / 230
    org_p      = (2 - kidney_fn - liver_fn) / 2
    age_f      = (age - 18) / 67
    sev_approx = np.clip((1.5*bp_f + 1.5*gl_f + 1.0*org_p + 0.5*age_f)*2.5 + 1, 1, 5)
 
    dl_features    = np.column_stack([features_scaled, [[sev_approx]]])
    dl_pred_scaled = dl_model.predict(dl_features, verbose=0).flatten()
    dl_prediction  = dosage_scaler.inverse_transform(
                         dl_pred_scaled.reshape(-1, 1)).flatten()[0]
    dl_prediction  = float(np.clip(dl_prediction, min_dose, max_dose))
 
    # GA — Optimise
    ga = DrugDosageGA(
        min_dose=min_dose, max_dose=max_dose,
        dl_prediction=dl_prediction,
        patient_params={'age': age, 'weight': weight,
                        'kidney_fn': kidney_fn, 'liver_fn': liver_fn,
                        'allergy_flag': int(allergy_flag)},
        population_size=pop_size, generations=generations, mutation_rate=0.15
    )
    optimal_dose, optimal_fitness, ga_history = ga.run()
 
    return {
        'drug_name': drug_name, 'min_dose': min_dose, 'max_dose': max_dose,
        'severity_label': severity_label, 'severity_proba': severity_proba,
        'dl_prediction': round(dl_prediction, 1),
        'optimal_dose' : round(float(optimal_dose),  1),
        'optimal_fitness': round(float(optimal_fitness), 2),
        'ga_history': ga_history,
    }
 
 
# ─────────────────────────────────────────────────────────
# RESULTS RENDERER
# ─────────────────────────────────────────────────────────
def render_results(res, disease):
    dn, mn, mx  = res['drug_name'], res['min_dose'], res['max_dose']
    sl          = res['severity_label']
    sp          = res['severity_proba']
    dl_p        = res['dl_prediction']
    opt_d       = res['optimal_dose']
    opt_f       = res['optimal_fitness']
    ga_h        = res['ga_history']
 
    m1, m2, m3, m4 = st.columns(4)
    badge = {'Low':'badge-low','Medium':'badge-medium','High':'badge-high'}[sl]
    with m1:
        st.markdown(f'<div class="metric-card"><div class="metric-title">Disease Severity</div>'
                    f'<div class="metric-value"><span class="{badge}">{sl}</span></div>'
                    f'<div class="metric-sub">Random Forest — ML</div></div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="metric-card"><div class="metric-title">DL Predicted Dose</div>'
                    f'<div class="metric-value">{dl_p} mg</div>'
                    f'<div class="metric-sub">Neural Network</div></div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="metric-card"><div class="metric-title">GA Optimized Dose</div>'
                    f'<div class="metric-value">{opt_d} mg</div>'
                    f'<div class="metric-sub">Genetic Algorithm</div></div>', unsafe_allow_html=True)
    with m4:
        st.markdown(f'<div class="metric-card"><div class="metric-title">GA Fitness Score</div>'
                    f'<div class="metric-value">{opt_f}</div>'
                    f'<div class="metric-sub">Higher = More Optimal</div></div>', unsafe_allow_html=True)
 
    st.markdown(f'<div class="result-banner"><div class="result-title">✅ Final Recommendation</div>'
                f'<div class="result-value">{opt_d} mg of {dn}</div>'
                f'<div class="result-drug">Disease: {disease} &nbsp;|&nbsp; Severity: {sl}'
                f' &nbsp;|&nbsp; Safe Range: {mn}–{mx} mg</div></div>', unsafe_allow_html=True)
 
    st.markdown('<div class="warning-card">⚠️ <strong>Medical Disclaimer:</strong> '
                'AI-generated recommendation for educational/research purposes only. '
                'Always consult a licensed medical professional.</div>', unsafe_allow_html=True)
 
    st.divider()
 
    cl, cr = st.columns(2)
    with cl:
        st.markdown("#### 🧬 GA Dosage Evolution")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ga_h['generation'], y=ga_h['best_dose'], mode='lines',
            line=dict(color='#00d4ff', width=2.5), fill='tozeroy',
            fillcolor='rgba(0,212,255,0.08)'))
        fig.add_hline(y=dl_p,  line_dash='dash', line_color='#ff7b7b',
                      annotation_text='DL Prediction')
        fig.add_hline(y=opt_d, line_dash='dot',  line_color='#00ff88',
                      annotation_text='\nGA Optimal')
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='#8892b0', height=300, margin=dict(l=0,r=0,t=10,b=0),
            xaxis=dict(title='Generation', gridcolor='#1a1f35'),
            yaxis=dict(title='Dosage (mg)', gridcolor='#1a1f35'))
        st.plotly_chart(fig, use_container_width=True)
 
    with cr:
        st.markdown("#### 📊 Fitness Evolution")
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=ga_h['generation'], y=ga_h['best_fitness'], mode='lines',
            line=dict(color='#7b2ff7', width=2.5), fill='tozeroy',
            fillcolor='rgba(123,47,247,0.08)', name='Best'))
        fig2.add_trace(go.Scatter(x=ga_h['generation'], y=ga_h['avg_fitness'], mode='lines',
            line=dict(color='#ffaa00', width=1.5, dash='dot'), name='Avg'))
        fig2.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='#8892b0', height=300, margin=dict(l=0,r=0,t=10,b=0),
            legend=dict(bgcolor='rgba(0,0,0,0)'),
            xaxis=dict(title='Generation', gridcolor='#1a1f35'),
            yaxis=dict(title='Fitness Score', gridcolor='#1a1f35'))
        st.plotly_chart(fig2, use_container_width=True)
 
    c3, c4 = st.columns(2)
    sev_labels  = list(le.classes_)
    sev_colors  = {'Low':'#00ff88','Medium':'#ffaa00','High':'#ff4444'}
 
    with c3:
        st.markdown("#### 🎯 Severity Probability")
        fig3 = go.Figure(go.Bar(x=sev_labels, y=[round(p*100,1) for p in sp],
            marker_color=[sev_colors[l] for l in sev_labels],
            text=[f"{p*100:.1f}%" for p in sp], textposition='outside'))
        fig3.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='#8892b0', showlegend=False, height=280,
            margin=dict(l=0,r=0,t=10,b=0),
            yaxis=dict(title='Probability (%)', gridcolor='#1a1f35', range=[0,110]))
        st.plotly_chart(fig3, use_container_width=True)
 
    with c4:
        st.markdown("#### ⚖️ DL vs GA Comparison")
        fig4 = go.Figure(go.Bar(
            x=['DL Predicted','GA Optimized','Min Safe','Max Safe'],
            y=[dl_p, opt_d, mn, mx],
            marker_color=['#7b2ff7','#00d4ff','#ff6b00','#ff4444'],
            text=[f"{v:.1f} mg" for v in [dl_p, opt_d, mn, mx]],
            textposition='outside'))
        fig4.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='#8892b0', showlegend=False, height=280,
            margin=dict(l=0,r=0,t=10,b=0),
            yaxis=dict(title='Dosage (mg)', gridcolor='#1a1f35'))
        st.plotly_chart(fig4, use_container_width=True)
 
 
# ═════════════════════════════════════════════════════════
# HEADER
# ═════════════════════════════════════════════════════════
st.markdown("# 💊 AI-Powered Drug Dosage Optimizer")
st.markdown("*Machine Learning · Deep Learning · Genetic Algorithm*")
st.divider()
 
tab1, tab2, tab3 = st.tabs([
    "📋 Manual Input",
    "📄 Upload Patient Report  ✨ NEW",
    "ℹ️ About"
])
 
 
# ═════════════════════════════════════════════════════════
# TAB 1 — MANUAL INPUT
# ═════════════════════════════════════════════════════════
with tab1:
    st.markdown("### Enter Patient Details Manually")
    col_a, col_b, col_c = st.columns(3)
 
    with col_a:
        st.markdown('<div class="section-header">Patient Info</div>', unsafe_allow_html=True)
        m_age    = st.slider("Age", 18, 85, 45, key="m_age")
        m_weight = st.slider("Weight (kg)", 40, 120, 70, key="m_weight")
        m_gender = st.radio("Gender", ["Female","Male"], horizontal=True, key="m_gender")
        m_gc     = 0 if m_gender == "Female" else 1
    with col_b:
        st.markdown('<div class="section-header">Clinical Parameters</div>', unsafe_allow_html=True)
        m_disease = st.selectbox("Disease", DISEASES, key="m_dis")
        m_bp      = st.slider("Blood Pressure (mmHg)", 90, 180, 120, key="m_bp")
        m_glucose = st.slider("Glucose (mg/dL)", 70, 300, 100, key="m_gluc")
    with col_c:
        st.markdown('<div class="section-header">Organ & Allergy</div>', unsafe_allow_html=True)
        m_kidney  = st.slider("Kidney Function", 0.3, 1.0, 0.9, key="m_kid")
        m_liver   = st.slider("Liver Function",  0.3, 1.0, 0.9, key="m_liv")
        m_allergy = st.toggle("Drug Allergy Risk", key="m_allergy")
 
    st.markdown("---")
    cg1, cg2, cbtn = st.columns([2,2,1])
    with cg1: m_gen = st.slider("GA Generations", 20, 100, 50, key="m_gen")
    with cg2: m_pop = st.slider("GA Population",  50, 200, 100, key="m_pop")
    with cbtn:
        st.markdown("<br>", unsafe_allow_html=True)
        m_predict = st.button("🧬 Optimize Dosage", key="m_predict")
 
    if m_predict:
        with st.spinner("Running ML → DL → Genetic Algorithm..."):
            res = run_prediction(m_age, m_weight, m_gc, m_disease,
                                 m_bp, m_glucose, m_kidney, m_liver,
                                 m_allergy, m_gen, m_pop)
        st.markdown("## 📋 Results")
        render_results(res, m_disease)
        st.markdown("### Patient Summary")
        st.dataframe(pd.DataFrame({
            'Parameter': ['Age','Weight','Gender','Disease','Blood Pressure',
                          'Glucose','Kidney Fn','Liver Fn','Allergy'],
            'Value'    : [f"{m_age} yrs", f"{m_weight} kg", m_gender, m_disease,
                          f"{m_bp} mmHg", f"{m_glucose} mg/dL",
                          f"{m_kidney:.1f}", f"{m_liver:.1f}",
                          "Yes ⚠️" if m_allergy else "No ✅"]
        }), hide_index=True, use_container_width=True)
 
 
# ═════════════════════════════════════════════════════════
# TAB 2 — REPORT UPLOAD
# ═════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 📄 Upload Patient Medical Report")
    st.markdown(
        "Doctor uploads a patient's lab report, prescription, or diagnostic summary. "
        "The AI reads it, extracts all medical parameters automatically, "
        "and predicts the optimal drug dosage."
    )
 
    col_up, col_info = st.columns([2,1])
    with col_up:
        uploaded_file = st.file_uploader(
            "Drop report here or click to browse",
            type=['pdf','png','jpg','jpeg'],
            help="Supports: PDF, PNG, JPG — Lab reports, discharge summaries, prescriptions"
        )
    with col_info:
        st.info("""
**What AI extracts automatically:**
- Patient age, weight, gender
- Primary diagnosis / disease
- Blood pressure, glucose
- Kidney & liver function (from creatinine, ALT/AST etc.)
- Drug allergy mentions
        """)
 
    if uploaded_file:
        file_bytes = uploaded_file.read()
        file_ext   = uploaded_file.name.split('.')[-1].lower()
 
        # Preview
        col_prev, col_settings = st.columns([1,1])
        with col_prev:
            st.markdown("**📎 Uploaded File:**")
            if file_ext in ('png','jpg','jpeg'):
                st.image(file_bytes, caption=uploaded_file.name, use_column_width=True)
            else:
                st.markdown(f"""
                <div style="background:#1a1f35; border:1px solid #2d3561;
                            border-radius:12px; padding:30px; text-align:center; color:#8892b0;">
                    <div style="font-size:48px;">📄</div>
                    <div style="font-size:16px; color:#00d4ff; margin-top:8px;">
                        {uploaded_file.name}</div>
                    <div style="font-size:13px; margin-top:4px;">
                        {len(file_bytes)/1024:.1f} KB</div>
                </div>""", unsafe_allow_html=True)
 
        with col_settings:
            st.markdown("**⚙️ Settings:**")
            r_gen  = st.slider("GA Generations", 20, 100, 50, key="r_gen")
            r_pop  = st.slider("GA Population",  50, 200, 100, key="r_pop")
            st.markdown("<br>", unsafe_allow_html=True)
            extract_btn = st.button("🔍 Extract & Predict", key="r_extract")
 
        if extract_btn:
            # ── Step 1: Extract from report ───────────────
            with st.spinner("🤖 AI is reading the medical report..."):
                try:
                    extraction = extract_from_report(file_bytes, file_ext)
                except Exception as e:
                    st.error(f"❌ Extraction failed: {e}")
                    st.stop()
 
            params        = extraction['extracted_params']
            raw_findings  = extraction.get('raw_findings', '')
            conf_notes    = extraction.get('confidence_notes', '')
            missing       = extraction.get('missing_params', [])
            pt_name       = extraction.get('patient_name', 'Not mentioned')
            rpt_date      = extraction.get('report_date',  'Not mentioned')
            doc_name      = extraction.get('doctor_name',  'Not mentioned')
 
            # ── Show Report Extraction Results ────────────
            st.divider()
            st.markdown("## 📋 Report Analysis")
 
            r1, r2, r3 = st.columns(3)
            with r1:
                st.markdown(f"""<div class="report-card">
                    <div class="report-field">Patient Name</div>
                    <div class="report-value">{pt_name}</div>
                    <div class="report-field">Report Date</div>
                    <div class="report-value">{rpt_date}</div>
                </div>""", unsafe_allow_html=True)
            with r2:
                st.markdown(f"""<div class="report-card">
                    <div class="report-field">Doctor / Hospital</div>
                    <div class="report-value">{doc_name}</div>
                    <div class="report-field">File</div>
                    <div class="report-value">{uploaded_file.name}</div>
                </div>""", unsafe_allow_html=True)
            with r3:
                total     = 9
                found     = sum(1 for v in params.values() if v is not None)
                pct       = int(found / total * 100)
                color     = '#00ff88' if pct >= 80 else '#ffaa00' if pct >= 60 else '#ff4444'
                st.markdown(f"""<div class="report-card" style="text-align:center;">
                    <div class="report-field">Extraction Success Rate</div>
                    <div style="font-size:52px; font-weight:700; color:{color};">{pct}%</div>
                    <div class="report-value">{found} of {total} parameters found</div>
                </div>""", unsafe_allow_html=True)
 
            # AI findings
            st.markdown("**🔍 What AI Found in the Report:**")
            st.markdown(f"""
            <div style="background:#0d1a2e; border:1px solid #1a3a5c; border-radius:12px;
                        padding:16px 20px; color:#c0d4ee; font-size:15px; line-height:1.7;">
                {raw_findings}
            </div>""", unsafe_allow_html=True)
 
            if conf_notes:
                st.markdown(f"""
                <div style="background:#1a1500; border:1px solid #3a3000; border-radius:10px;
                            padding:12px 16px; color:#ccaa44; font-size:13px; margin-top:8px;">
                    ⚠️ <strong>Assumptions / Estimates:</strong> {conf_notes}
                </div>""", unsafe_allow_html=True)
 
            # Extracted params table
            st.markdown("**📊 Extracted Parameters from Report:**")
            LABELS = {
                'age':'Age (years)', 'weight':'Weight (kg)', 'gender':'Gender',
                'disease':'Disease / Condition', 'blood_pressure':'Blood Pressure (mmHg)',
                'glucose':'Glucose (mg/dL)', 'kidney_function':'Kidney Function (0.3–1.0)',
                'liver_function':'Liver Function (0.3–1.0)', 'allergy_flag':'Drug Allergy Risk'
            }
            rows = []
            for key, label in LABELS.items():
                val = params.get(key)
                if key == 'gender' and val is not None:
                    disp = "Male" if val == 1 else "Female"
                elif key == 'allergy_flag' and val is not None:
                    disp = "Yes ⚠️" if val == 1 else "No ✅"
                elif val is None:
                    disp = "—"
                else:
                    disp = str(val)
                status = "✅ Extracted" if (val is not None and key not in missing) \
                         else "⚠️ Estimated" if val is not None else "❌ Not Found"
                rows.append({'Parameter': label, 'Extracted Value': disp, 'Status': status})
 
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
 
            # ── Fill Defaults for Missing Values ─────────
            defaults = {'age':40, 'weight':70.0, 'gender':1, 'disease':'Diabetes',
                        'blood_pressure':120, 'glucose':100,
                        'kidney_function':0.9, 'liver_function':0.9, 'allergy_flag':0}
            filled   = {k: (params.get(k) if params.get(k) is not None else defaults[k])
                        for k in defaults}
 
            if missing:
                st.warning(
                    f"⚠️ Parameters not found in report (safe defaults applied): "
                    f"**{', '.join(missing)}**. "
                    f"Use the override section below to correct if needed."
                )
 
            # ── Doctor Override Section ───────────────────
            with st.expander("✏️ Doctor: Review & Override Extracted Values"):
                st.caption("The AI's extracted values are pre-filled below. Correct any errors.")
                oc1, oc2, oc3 = st.columns(3)
                with oc1:
                    r_age     = st.number_input("Age",    18, 85,  int(filled['age']),    key="or_age")
                    r_weight  = st.number_input("Weight (kg)", 40, 120,
                                                float(filled['weight']),            key="or_wt")
                    r_gender  = st.radio("Gender", ["Female","Male"],
                                         index=int(filled['gender']),               key="or_gen")
                    r_gc      = 0 if r_gender == "Female" else 1
                with oc2:
                    r_disease = st.selectbox("Disease", DISEASES,
                                             index=DISEASES.index(filled['disease'])
                                             if filled['disease'] in DISEASES else 0, key="or_dis")
                    r_bp      = st.number_input("Blood Pressure (mmHg)", 90, 180,
                                                int(filled['blood_pressure']),      key="or_bp")
                    r_glucose = st.number_input("Glucose (mg/dL)", 70, 300,
                                                int(filled['glucose']),             key="or_gluc")
                with oc3:
                    r_kidney  = st.number_input("Kidney Function", 0.3, 1.0,
                                                float(filled['kidney_function']),
                                                step=0.05,                          key="or_kid")
                    r_liver   = st.number_input("Liver Function",  0.3, 1.0,
                                                float(filled['liver_function']),
                                                step=0.05,                          key="or_liv")
                    r_allergy = st.toggle("Drug Allergy Risk",
                                          value=bool(filled['allergy_flag']),       key="or_allrg")
 
            # Use overridden values if the expander was used
            try:
                f_age, f_wt, f_gc = r_age, r_weight, r_gc
                f_dis, f_bp, f_gl = r_disease, r_bp, r_glucose
                f_kid, f_liv, f_al = r_kidney, r_liver, r_allergy
            except NameError:
                f_age = int(filled['age']);  f_wt  = float(filled['weight'])
                f_gc  = int(filled['gender']); f_dis = filled['disease']
                f_bp  = int(filled['blood_pressure'])
                f_gl  = int(filled['glucose'])
                f_kid = float(filled['kidney_function'])
                f_liv = float(filled['liver_function'])
                f_al  = bool(filled['allergy_flag'])
 
            # ── Run Prediction ────────────────────────────
            st.divider()
            st.markdown("## 🧬 Dosage Prediction")
 
            with st.spinner("Running ML → DL → Genetic Algorithm on extracted data..."):
                res = run_prediction(f_age, f_wt, f_gc, f_dis,
                                     f_bp, f_gl, f_kid, f_liv,
                                     f_al, r_gen, r_pop)
 
            render_results(res, f_dis)
 
    else:
        st.markdown("""
        <div style="text-align:center; padding:60px 0;">
            <div style="font-size:64px; margin-bottom:16px;">📄</div>
            <div style="font-size:20px; font-weight:600; color:#8892b0;">
                Upload a patient medical report above<br>
                <span style="color:#00d4ff;">PDF, PNG, or JPG accepted</span>
            </div>
            <div style="font-size:14px; color:#4a5577; margin-top:12px;">
                Lab reports · Discharge summaries · Prescriptions · Diagnostic reports
            </div>
        </div>""", unsafe_allow_html=True)
 
 
# ═════════════════════════════════════════════════════════
# TAB 3 — ABOUT
# ═════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 🤖 Three AI Layers")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.info("**🌲 Random Forest (ML)**\n\nClassifies disease severity: Low / Medium / High. 200 decision trees with majority voting.")
    with c2:
        st.info("**🧠 Neural Network (DL)**\n\n4-layer ANN: 128→64→32→16→1. BatchNorm + Dropout for regularisation. Predicts base dosage in mg.")
    with c3:
        st.info("**🧬 Genetic Algorithm**\n\nEvolves 100 dosage candidates over 50 generations. Considers organs, age, allergy. Built from scratch.")
 
    st.markdown("---")
    st.markdown("""
    ### 📄 Report Upload Feature
    | Step | What Happens |
    |------|-------------|
    | **1. Upload** | Doctor uploads PDF/image report |
    | **2. Vision AI** | Claude AI reads the report image |
    | **3. Extraction** | 9 parameters extracted automatically |
    | **4. Confidence** | Each field: Extracted / Estimated / Missing |
    | **5. Override** | Doctor corrects any wrong extraction |
    | **6. Predict** | Full ML + DL + GA pipeline runs |
    | **7. Results** | Optimal dosage + 4 charts shown |
    """)