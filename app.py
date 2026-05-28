import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, date

# ── Page config ──
st.set_page_config(
    page_title="Loan Health Monitor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ──
st.markdown("""
<style>
.main-header {
    background: linear-gradient(135deg, #1F4E79 0%, #2E75B6 100%);
    padding: 1.5rem 2rem;
    border-radius: 12px;
    color: white;
    margin-bottom: 1.5rem;
}
.metric-card {
    background: white;
    border: 1px solid #e0e0e0;
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
    box-shadow: 0 2px 4px rgba(0,0,0,0.05);
}
.risk-low { color: #1F7A4A; font-weight: bold; }
.risk-medium { color: #9A6000; font-weight: bold; }
.risk-high { color: #B52B2B; font-weight: bold; }
.formula-box {
    background: #EEF4FB;
    border-left: 4px solid #1F4E79;
    padding: 1rem;
    border-radius: 0 8px 8px 0;
    font-family: monospace;
    margin: 1rem 0;
}
.alert-success { background: #E8F5EE; border: 1px solid #B8DFC9; border-radius: 8px; padding: 0.75rem; color: #1F7A4A; }
.alert-warning { background: #FEF3DC; border: 1px solid #F0D090; border-radius: 8px; padding: 0.75rem; color: #9A6000; }
.alert-danger  { background: #FDEAEA; border: 1px solid #F0BBBB; border-radius: 8px; padding: 0.75rem; color: #B52B2B; }
.alert-info    { background: #EAF0FB; border: 1px solid #AABFE8; border-radius: 8px; padding: 0.75rem; color: #1A4FA0; }
</style>
""", unsafe_allow_html=True)

# ── ML Model ──
def ml_predict(adj_dti, nom_dti, income, delays, age):
    z = -3.002 + 0.0668*adj_dti + 0.0744*nom_dti - 0.2563*(income/1000) + 0.6965*delays - 0.4087*(age/10)
    prob = 1 / (1 + np.exp(-z))
    return round(min(99, max(1, prob * 100)), 1)

def get_risk_level(prob):
    if prob < 30:   return "Low Risk", "🟢", "risk-low"
    elif prob < 60: return "Medium Risk", "🟡", "risk-medium"
    else:           return "High Risk", "🔴", "risk-high"

def calc_adj_dti(payments, income, inflation):
    real_income = income / (1 + inflation/100)
    adj_dti = (payments / real_income) * 100 if real_income > 0 else 0
    nom_dti = (payments / income) * 100 if income > 0 else 0
    return round(adj_dti, 1), round(nom_dti, 1), round(real_income, 0)

# ── Header ──
st.markdown("""
<div class="main-header">
    <h1 style="margin:0; font-size:1.8rem;">🏦 Loan Health Monitor <span style="font-size:0.9rem; background:rgba(255,255,255,0.2); padding:3px 10px; border-radius:20px; margin-left:10px;">v3.0 AI</span></h1>
    <p style="margin:0.3rem 0 0 0; opacity:0.85; font-size:0.9rem;">Machine Learning Credit Risk Assessment • Inflation-Adjusted DTI • Real-time Loan Health Monitoring</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ──
st.sidebar.title("⚙️ Financial Profile")
st.sidebar.markdown("---")

income = st.sidebar.number_input("Monthly Income ($)", min_value=100, max_value=100000, value=3000, step=100)
inflation = st.sidebar.number_input("Inflation Rate (%)", min_value=0.0, max_value=30.0, value=6.0, step=0.1)
delays = st.sidebar.number_input("Payment Delays (times)", min_value=0, max_value=20, value=1)
age = st.sidebar.number_input("Age (years)", min_value=18, max_value=90, value=35)

st.sidebar.markdown("---")
st.sidebar.subheader("💰 Loan Details")

num_loans = st.sidebar.number_input("Number of loans", min_value=1, max_value=5, value=2)

loans = []
total_payments = 0
for i in range(num_loans):
    st.sidebar.markdown(f"**Loan {i+1}**")
    name = st.sidebar.text_input(f"Name", value=["Mortgage", "Car loan", "Personal loan", "Credit card", "Student loan"][i] if i < 5 else f"Loan {i+1}", key=f"name_{i}")
    payment = st.sidebar.number_input(f"Monthly payment ($)", min_value=0, max_value=10000, value=[650, 200, 150, 100, 80][i] if i < 5 else 100, key=f"pay_{i}")
    total_amt = st.sidebar.number_input(f"Total amount ($)", min_value=0, max_value=1000000, value=[120000, 15000, 5000, 2000, 10000][i] if i < 5 else 5000, key=f"total_{i}")
    paid_amt = st.sidebar.number_input(f"Amount paid ($)", min_value=0, max_value=1000000, value=[38400, 9150, 1500, 500, 2000][i] if i < 5 else 0, key=f"paid_{i}")
    due_day = st.sidebar.number_input(f"Due day (1-31)", min_value=1, max_value=31, value=[15, 22, 10, 5, 28][i] if i < 5 else 1, key=f"due_{i}")
    loans.append({"name": name, "payment": payment, "total": total_amt, "paid": paid_amt, "due": due_day})
    total_payments += payment

st.sidebar.markdown("---")
st.sidebar.subheader("💵 Savings")
current_savings = st.sidebar.number_input("Current savings ($)", min_value=0, value=500)
savings_goal = st.sidebar.number_input("Monthly savings goal ($)", min_value=0, value=150)
emergency_target = st.sidebar.number_input("Emergency fund target ($)", min_value=0, value=2000)
expenses = st.sidebar.number_input("Monthly expenses ($)", min_value=0, value=800)

# ── Calculations ──
adj_dti, nom_dti, real_income = calc_adj_dti(total_payments, income, inflation)
surplus = income - total_payments - expenses
prob = ml_predict(adj_dti, nom_dti, income, delays, age)
risk_label, risk_icon, risk_class = get_risk_level(prob)

# ── Tabs ──
tab1, tab2, tab3, tab4, tab5 = st.tabs(["🤖 AI Predictor", "📊 Dashboard", "🏥 Hardship", "💰 Savings", "ℹ️ About"])

# ════════════════════════════════════════
# TAB 1: AI PREDICTOR
# ════════════════════════════════════════
with tab1:
    st.subheader("🤖 Machine Learning — Default Risk Prediction")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        # Gauge chart
        color = "#1F7A4A" if prob < 30 else ("#9A6000" if prob < 60 else "#B52B2B")
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob,
            title={"text": "Default Probability (%)", "font": {"size": 16}},
            number={"suffix": "%", "font": {"size": 40, "color": color}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 30], "color": "#E8F5EE"},
                    {"range": [30, 60], "color": "#FEF3DC"},
                    {"range": [60, 100], "color": "#FDEAEA"},
                ],
                "threshold": {"line": {"color": "black", "width": 3}, "thickness": 0.75, "value": prob}
            }
        ))
        fig_gauge.update_layout(height=280, margin=dict(t=50, b=10, l=20, r=20))
        st.plotly_chart(fig_gauge, use_container_width=True)
        
        st.markdown(f"<h3 style='text-align:center;' class='{risk_class}'>{risk_icon} {risk_label}</h3>", unsafe_allow_html=True)
        st.markdown(f"<p style='text-align:center; color:#666; font-style:italic;'>Logistic Regression • Accuracy: 93.6% • AUC: 0.820</p>", unsafe_allow_html=True)
        
        if prob < 30:
            st.markdown('<div class="alert-success">✅ Low default probability. Keep making payments on time.</div>', unsafe_allow_html=True)
        elif prob < 60:
            st.markdown('<div class="alert-warning">⚠️ Moderate default risk. Monitor your adjusted DTI and avoid new debt.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="alert-danger">🚨 High default probability. Contact your bank immediately.</div>', unsafe_allow_html=True)

    with col2:
        st.markdown("**Feature Importance**")
        features = ["Adjusted DTI ★", "Payment Delays", "Monthly Income", "Nominal DTI", "Age"]
        importances = [abs(0.0668*adj_dti), abs(0.6965*delays), abs(0.2563*(income/1000)), abs(0.0744*nom_dti), abs(0.4087*(age/10))]
        max_imp = max(importances) if max(importances) > 0 else 1
        importances_norm = [round(x/max_imp*100, 1) for x in importances]
        colors_fi = ["#B52B2B", "#9A6000", "#1A4FA0", "#6B6857", "#534AB7"]
        
        fig_fi = go.Figure(go.Bar(
            x=importances_norm,
            y=features,
            orientation='h',
            marker_color=colors_fi,
            text=[f"{v:.1f}%" for v in importances_norm],
            textposition='outside'
        ))
        fig_fi.update_layout(
            height=280,
            margin=dict(t=10, b=10, l=10, r=60),
            xaxis_title="Relative Impact (%)",
            showlegend=False,
            plot_bgcolor='rgba(0,0,0,0)',
        )
        st.plotly_chart(fig_fi, use_container_width=True)
        
        st.markdown("**Model Performance**")
        perf_cols = st.columns(3)
        perf_cols[0].metric("Accuracy", "93.6%", delta="vs 84% baseline")
        perf_cols[1].metric("AUC Score", "0.820", delta="+0.11 vs DTI only")
        perf_cols[2].metric("Sample (n)", "4,894", delta="real borrowers")
        
        extra_cols = st.columns(3)
        extra_cols[0].metric("Pseudo R²", "0.61")
        extra_cols[1].metric("p-value", "<0.001")
        extra_cols[2].metric("F1 Score", "0.222")

    st.markdown("---")
    st.markdown("**ML Formula**")
    st.markdown(f"""
    <div class="formula-box">
    z = −3.002 + <b style='color:#534AB7'>0.0668</b> × AdjDTI + 0.0744 × NomDTI − 0.2563 × Income + 0.6965 × Delays − 0.4087 × Age<br>
    P(default) = 1 / (1 + e<sup>−z</sup>)<br><br>
    <b>Your values:</b> z = {-3.002 + 0.0668*adj_dti + 0.0744*nom_dti - 0.2563*(income/1000) + 0.6965*delays - 0.4087*(age/10):.3f} → P = {prob:.1f}%
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**Regression Coefficients Table**")
    coef_df = pd.DataFrame({
        "Variable": ["Constant", "Adjusted DTI ★ KEY", "Nominal DTI", "Monthly Income", "Payment Delays", "Age"],
        "Coefficient (β)": [-3.002, 0.0668, 0.0744, -0.2563, 0.6965, -0.4087],
        "p-value": ["<0.001", "0.002", "0.001", "<0.001", "<0.001", "<0.001"],
        "Odds Ratio": [0.050, 1.069, 1.077, 0.774, 2.007, 0.664],
        "Significance": ["***", "** KEY", "**", "***", "***", "***"]
    })
    st.dataframe(coef_df, use_container_width=True, hide_index=True)
    st.caption("★ Adjusted DTI is the key research contribution (β=0.0668, p=0.002) | *** p<0.001  ** p<0.01")

# ════════════════════════════════════════
# TAB 2: DASHBOARD
# ════════════════════════════════════════
with tab2:
    st.subheader("📊 Financial Dashboard")
    
    # Emergency banner
    if adj_dti >= 50 or surplus < -200:
        st.error(f"🚨 **Emergency Warning** — {'Critical adjusted DTI: ' + str(adj_dti) + '%' if adj_dti >= 50 else 'Negative surplus: $' + str(abs(round(surplus)))}/mo. Contact your bank immediately.")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Monthly Payment", f"${total_payments:,}", delta="all loans combined")
    col2.metric("Nominal DTI", f"{nom_dti:.1f}%", delta="standard measure")
    col3.metric("Adjusted DTI", f"{adj_dti:.1f}%", delta=f"+{adj_dti-nom_dti:.1f}pp vs nominal", delta_color="inverse")
    col4.metric("AI Default Risk", f"{prob:.1f}%", delta=risk_label)
    
    st.markdown("---")
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.markdown("**Financial Stress Indicator**")
        stress_color = "#1F7A4A" if adj_dti < 30 else ("#9A6000" if adj_dti < 45 else "#B52B2B")
        stress_pct = min(100, adj_dti / 60 * 100)
        fig_stress = go.Figure(go.Bar(
            x=[stress_pct], y=["Stress Level"],
            orientation='h',
            marker_color=stress_color,
            width=0.4
        ))
        fig_stress.update_layout(
            height=80, margin=dict(t=5, b=5, l=5, r=5),
            xaxis=dict(range=[0,100], showticklabels=False),
            plot_bgcolor='#F5F5F5'
        )
        st.plotly_chart(fig_stress, use_container_width=True)
        
        risk_text = "Low stress — payments manageable" if adj_dti < 30 else ("Moderate stress — monitor carefully" if adj_dti < 45 else "High stress — action needed")
        st.markdown(f"**{risk_text}** | Adjusted DTI: {adj_dti:.1f}%")
        
        st.markdown("**Alerts**")
        if adj_dti > nom_dti + 2:
            st.markdown(f'<div class="alert-warning">⚠️ Adjusted DTI ({adj_dti:.1f}%) exceeds nominal ({nom_dti:.1f}%) — inflation eroding real income.</div>', unsafe_allow_html=True)
        if surplus < 0:
            st.markdown(f'<div class="alert-danger">🔴 Negative surplus: ${abs(round(surplus))}/mo — cannot cover all obligations.</div>', unsafe_allow_html=True)
        if adj_dti >= 45:
            st.markdown(f'<div class="alert-danger">🚨 High risk: loans consume {adj_dti:.1f}% of real income.</div>', unsafe_allow_html=True)
        today = datetime.now().day
        for loan in loans:
            days_until = loan["due"] - today
            if days_until < 0: days_until += 30
            if days_until <= 5 and loan["payment"] > 0:
                st.markdown(f'<div class="alert-info">📅 {loan["name"]} ${loan["payment"]:,} due in {days_until} days.</div>', unsafe_allow_html=True)
        if adj_dti < 30 and surplus >= 0:
            st.markdown('<div class="alert-success">✅ Financial position looks good. Keep making payments on time.</div>', unsafe_allow_html=True)
    
    with col_right:
        st.markdown("**Loan Payoff Progress**")
        for loan in loans:
            pct = min(100, round((loan["paid"] / loan["total"]) * 100, 1)) if loan["total"] > 0 else 0
            st.markdown(f"**{loan['name']}** — {pct}% paid")
            st.progress(pct/100)
        
        st.markdown("**Savings Snapshot**")
        snap_cols = st.columns(2)
        snap_cols[0].metric("Current Savings", f"${current_savings:,}")
        snap_cols[1].metric("Monthly Surplus", f"${round(surplus):,}", delta_color="normal" if surplus >= 0 else "inverse")
        ef_months = round((emergency_target - current_savings) / surplus) if surplus > 0 and emergency_target > current_savings else None
        snap_cols[0].metric("Emergency Fund In", f"{ef_months} mo" if ef_months and ef_months <= 60 else ("Reached!" if current_savings >= emergency_target else "No surplus"))
        snap_cols[1].metric("AI Risk", f"{prob:.1f}%")

# ════════════════════════════════════════
# TAB 3: HARDSHIP
# ════════════════════════════════════════
with tab3:
    st.subheader("🏥 Hardship Module")
    st.markdown("Select your hardship situation. The application will recalculate your risk and provide personalised action steps.")
    
    hardship_mode = st.radio("Select scenario:", ["✅ No hardship", "🏥 Illness / Accident", "💼 Job loss", "📈 Inflation pressure"], horizontal=True)
    
    if hardship_mode != "✅ No hardship":
        col_h1, col_h2 = st.columns(2)
        with col_h1:
            reduced_income = st.number_input("Reduced monthly income ($)", min_value=0, max_value=50000, value=max(0, income//2))
        with col_h2:
            extra_expense = st.number_input("Extra monthly expense ($)", min_value=0, max_value=10000, value=300)
        
        if st.button("Apply Hardship Mode →", type="primary"):
            hardship_real_income = reduced_income / (1 + inflation/100)
            hardship_dti = (total_payments / hardship_real_income) * 100 if hardship_real_income > 0 else 0
            hardship_surplus = reduced_income - total_payments - extra_expense
            
            st.markdown("---")
            st.markdown("**Hardship Assessment**")
            
            col_r1, col_r2, col_r3 = st.columns(3)
            col_r1.metric("Hardship DTI", f"{hardship_dti:.1f}%", delta=f"+{hardship_dti-adj_dti:.1f}pp", delta_color="inverse")
            col_r2.metric("Hardship Surplus", f"${round(hardship_surplus):,}")
            col_r3.metric("Income Reduction", f"${income-reduced_income:,}/mo", delta_color="inverse")
            
            if hardship_dti >= 50:
                st.markdown(f'<div class="alert-danger">🚨 Critical hardship DTI: {hardship_dti:.1f}%. Contact your lender today.</div>', unsafe_allow_html=True)
            elif hardship_dti >= 35:
                st.markdown(f'<div class="alert-warning">⚠️ Hardship DTI {hardship_dti:.1f}% — high share of reduced income.</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="alert-success">✅ Hardship DTI {hardship_dti:.1f}% — manageable under current conditions.</div>', unsafe_allow_html=True)
            
            if hardship_surplus < 0:
                st.markdown(f'<div class="alert-danger">🔴 Negative surplus: ${abs(round(hardship_surplus))}/mo. Cannot cover all obligations.</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="alert-info">ℹ️ Hardship surplus: ${round(hardship_surplus)}/mo remaining after loans and extra expenses.</div>', unsafe_allow_html=True)
            
            st.markdown("**Recommended Steps**")
            steps_map = {
                "🏥 Illness / Accident": ["1. Call your bank today — request a medical hardship deferral","2. Gather medical documentation to support your request","3. Check if your loan has Payment Protection Insurance (PPI)","4. Prioritise mortgage/rent — housing must be paid first","5. Cancel all non-essential subscriptions immediately"],
                "💼 Job loss": ["1. Apply for unemployment benefits immediately","2. Contact all lenders within 1 week — most have job loss programs","3. Request a 60-90 day payment pause","4. Reduce discretionary spending to minimum","5. Consider refinancing at lower monthly payments"],
                "📈 Inflation pressure": ["1. Request loan restructuring to extend term and lower payments","2. Switch variable-rate loans to fixed rate if possible","3. List every expense over $20/month and cut non-essentials","4. Contact a free financial counselling service","5. Ask your employer about salary advance options"]
            }
            for step in steps_map.get(hardship_mode, []):
                st.markdown(f"**{step}**")
    else:
        st.info("No hardship mode active. Your financial situation is stable.")

# ════════════════════════════════════════
# TAB 4: SAVINGS
# ════════════════════════════════════════
with tab4:
    st.subheader("💰 12-Month Savings Forecast")
    
    actual_saving = min(savings_goal, max(0, surplus))
    months = list(range(13))
    savings_data = [round(current_savings + actual_saving * m) for m in months]
    
    col_s1, col_s2, col_s3, col_s4 = st.columns(4)
    col_s1.metric("In 6 months", f"${savings_data[6]:,}")
    col_s2.metric("In 12 months", f"${savings_data[12]:,}")
    ef_months_calc = round((emergency_target - current_savings) / actual_saving) if actual_saving > 0 and emergency_target > current_savings else None
    col_s3.metric("Emergency fund in", f"{ef_months_calc} mo" if ef_months_calc and ef_months_calc <= 120 else ("Reached!" if current_savings >= emergency_target else "No surplus"))
    col_s4.metric("Monthly saving", f"${round(actual_saving):,}")
    
    fig_sav = go.Figure()
    fig_sav.add_trace(go.Scatter(
        x=["Now"] + [f"M{i}" for i in range(1, 13)],
        y=savings_data,
        mode='lines+markers',
        name='Savings growth',
        line=dict(color='#1F7A4A', width=3),
        marker=dict(size=8, color='#1F7A4A'),
        fill='tozeroy',
        fillcolor='rgba(31,122,74,0.1)'
    ))
    fig_sav.add_hline(y=emergency_target, line_dash="dash", line_color="#B52B2B", annotation_text=f"Target: ${emergency_target:,}", annotation_position="top right")
    fig_sav.update_layout(
        height=350,
        title="12-Month Savings Projection",
        yaxis_title="Savings ($)",
        xaxis_title="Month",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
    )
    st.plotly_chart(fig_sav, use_container_width=True)
    
    if actual_saving <= 0:
        st.markdown('<div class="alert-danger">🚨 No surplus for saving. Reduce expenses or increase income first.</div>', unsafe_allow_html=True)
    elif actual_saving < savings_goal:
        st.markdown(f'<div class="alert-warning">⚠️ Surplus (${round(surplus)}/mo) less than goal. Saving ${round(actual_saving)}/mo.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="alert-success">✅ On track to save ${savings_data[12]:,} in 12 months!</div>', unsafe_allow_html=True)

# ════════════════════════════════════════
# TAB 5: ABOUT
# ════════════════════════════════════════
with tab5:
    st.subheader("ℹ️ About This Application")
    st.markdown("""
    **Loan Health Monitor v3.0** was developed as the practical output of an MSc dissertation at Westminster International University in Tashkent on the topic:
    
    > *"Developing a Machine Learning Application for Credit Risk Assessment and Loan Health Monitoring"*
    
    ### Research Contributions
    - **Inflation-Adjusted DTI** (β=0.0668, p=0.002) — key research contribution
    - **Logistic Regression ML Model** trained on 4,894 real borrowers (Give Me Some Credit, Kaggle 2011)
    - **Real-time credit risk assessment** with Explainable AI
    - **Hardship monitoring** with personalised action steps
    - **15.5% improvement** in AUC over traditional DTI baseline (0.820 vs 0.710)
    
    ### Risk Classification
    | Adjusted DTI | Risk Level | Action |
    |---|---|---|
    | Below 30% | 🟢 Low Risk | Maintain payments, build savings |
    | 30% to 45% | 🟡 Medium Risk | Review expenses, avoid new debt |
    | Above 45% | 🔴 High Risk | Contact lender immediately |
    
    ### References
    - Baesens et al. (2016). Credit Risk Analytics. Wiley.
    - Fisher, I. (1933). The debt-deflation theory of great depressions.
    - Hosmer & Lemeshow (2000). Applied Logistic Regression.
    - Kaggle (2011). Give Me Some Credit dataset.
    - Lessmann et al. (2015). Benchmarking classification algorithms for credit scoring.
    """)

# ── Footer ──
st.markdown("---")
st.markdown(f"<p style='text-align:center; color:#999; font-size:0.85rem;'>Loan Health Monitor v3.0 • MSc Dissertation • WIUT Tashkent • {datetime.now().strftime('%d %B %Y')}</p>", unsafe_allow_html=True)
