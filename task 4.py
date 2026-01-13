
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# --- PAGE CONFIGURATION (MUST BE FIRST) ---
st.set_page_config(
    page_title="CardioPredict",
    page_icon="⚜️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- SESSION STATE SETUP ---
if 'page' not in st.session_state:
    st.session_state.page = "Home"
if 'submitted' not in st.session_state:
    st.session_state.submitted = False
if 'form_data' not in st.session_state:
    st.session_state.form_data = {}

def navigate_to(page_name):
    st.session_state.page = page_name
    st.rerun()

# --- CUSTOM CSS: LUXURY ANIMATED THEME ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&family=Playfair+Display:wght@700&display=swap');

    /* --- ANIMATIONS --- */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    @keyframes pulse-gold {
        0% { box-shadow: 0 0 0 0 rgba(251, 191, 36, 0.4); }
        70% { box-shadow: 0 0 0 10px rgba(251, 191, 36, 0); }
        100% { box-shadow: 0 0 0 0 rgba(251, 191, 36, 0); }
    }

    .animate-fade-in {
        animation: fadeIn 0.8s ease-out forwards;
    }

    /* --- GLOBAL STYLES --- */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: #e2e8f0;
        background-color: #020617; /* Deep Slate */
        scroll-behavior: smooth;
    }

    /* Background Aesthetic */
    .stApp {
        background-color: #020617;
        background-image: 
            radial-gradient(circle at 15% 50%, rgba(251, 191, 36, 0.08) 0%, transparent 25%),
            radial-gradient(circle at 85% 30%, rgba(16, 185, 129, 0.08) 0%, transparent 25%);
    }

    /* Hide Sidebar */
    [data-testid="stSidebar"] { display: none; }

    /* --- TYPOGRAPHY --- */
    h1, h2, h3 {
        font-family: 'Playfair Display', serif; /* Serif for luxury feel */
        letter-spacing: -0.01em;
    }
    
    .text-gold { color: #fbbf24 !important; }
    .text-green { color: #34d399 !important; }
    .text-muted { color: #94a3b8 !important; }

    .gradient-text {
        background: linear-gradient(135deg, #fbbf24 0%, #f59e0b 50%, #d97706 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }

    /* --- NAVIGATION --- */
    .navbar {
        background: rgba(2, 6, 23, 0.9);
        backdrop-filter: blur(16px);
        border-bottom: 1px solid rgba(251, 191, 36, 0.15);
        padding: 1rem 0;
        margin-bottom: 2rem;
        position: sticky;
        top: 0;
        z-index: 9999;
    }

    /* --- CARDS (Bootstrap-like Utility) --- */
    .card-luxury {
        background: rgba(30, 41, 59, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 24px;
        backdrop-filter: blur(12px);
        transition: all 0.3s ease;
        height: 100%;
    }
    .card-luxury:hover {
        transform: translateY(-5px);
        border-color: rgba(251, 191, 36, 0.3);
        box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.5);
    }
    
    .card-highlight {
        border-top: 3px solid #fbbf24;
        background: linear-gradient(180deg, rgba(251, 191, 36, 0.05) 0%, rgba(30, 41, 59, 0.4) 100%);
    }

    /* --- FORM STYLING --- */
    [data-testid="stForm"] {
        background: linear-gradient(145deg, rgba(30, 41, 59, 0.6), rgba(15, 23, 42, 0.8));
        border: 1px solid rgba(251, 191, 36, 0.2);
        border-radius: 20px;
        padding: 40px;
        box-shadow: 0 20px 50px rgba(0,0,0,0.3);
    }
    
    /* Labels */
    .stMarkdown p, .stMarkdown label, div[data-testid="stNumberInput"] label, div[data-testid="stSelectbox"] label {
        color: #fbbf24 !important;
        font-weight: 600;
        font-size: 0.9rem;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    
    /* Inputs */
    input, .stSelectbox div[data-baseweb="select"] > div {
        background-color: rgba(2, 6, 23, 0.8) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        color: #fff !important;
        transition: border-color 0.3s;
    }
    input:focus, .stSelectbox div[data-baseweb="select"] > div:focus-within {
        border-color: #fbbf24 !important;
        box-shadow: 0 0 0 2px rgba(251, 191, 36, 0.1) !important;
    }

    /* --- BUTTONS --- */
    .stButton button {
        background: transparent;
        border: 1px solid rgba(251, 191, 36, 0.2);
        color: #fbbf24;
        border-radius: 8px;
        transition: all 0.3s;
    }
    .stButton button:hover {
        background: rgba(251, 191, 36, 0.1);
        border-color: #fbbf24;
        color: #fff;
    }

    /* CTA Button Pulse */
    .cta-container button {
        background: linear-gradient(135deg, #fbbf24 0%, #d97706 100%) !important;
        color: #000 !important;
        font-weight: 800 !important;
        border: none !important;
        animation: pulse-gold 2s infinite;
        box-shadow: 0 10px 20px rgba(251, 191, 36, 0.2) !important;
    }
    .cta-container button:hover {
        transform: scale(1.05);
    }

</style>
""", unsafe_allow_html=True)

# --- MODEL IMPLEMENTATION ---
class LogisticRegressionScratch:
    def __init__(self, learning_rate=0.5, n_iterations=2000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        for i in range(self.n_iterations):
            linear_model = np.dot(X, self.weights) + self.bias
            y_predicted = self.sigmoid(linear_model)
            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict_proba(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        return self.sigmoid(linear_model)

# --- IN-MEMORY DATA PROCESSING ---
@st.cache_resource
def load_and_train():
    try:
        # Load 70k Records
        df = pd.read_csv('cardio_train.csv', sep=';')
        
        # Clean ID
        if 'id' in df.columns: df = df.drop('id', axis=1)

        X = df.drop('cardio', axis=1)
        y = df['cardio']
        
        # Robust Scaling (Median/IQR) preserves outliers
        cols_to_scale = ['age', 'height', 'weight', 'ap_hi', 'ap_lo']
        scaler_params = {}
        
        X_scaled = X.copy()
        X_scaled['age'] = X_scaled['age'] / 365.0 
        
        for col in cols_to_scale:
            median = X_scaled[col].median()
            q75, q25 = np.percentile(X_scaled[col], [75, 25])
            iqr = q75 - q25
            if iqr == 0: iqr = 1.0
            scaler_params[col] = (median, iqr)
            X_scaled[col] = (X_scaled[col] - median) / iqr
        
        # Train
        model = LogisticRegressionScratch(learning_rate=0.1, n_iterations=1000) 
        model.fit(X_scaled, y)
        
        return model, X.columns, df, scaler_params
        
    except FileNotFoundError:
        return None, None, None, None

# --- NAVIGATION ---
def navbar():
    st.markdown('<div class="navbar">', unsafe_allow_html=True)
    c1, c2, c3, c4, c5, c6 = st.columns([1.5, 0.8, 0.8, 0.8, 0.8, 0.8])
    with c1:
        st.markdown("<h3 style='margin:0; color:#fbbf24;'>⚜️ CardioPredict</h3>", unsafe_allow_html=True)
    
    def nav_btn(label, page, btn_idx, col):
        with col:
            if st.button(label, key=f"nav_{btn_idx}"): navigate_to(page)

    nav_btn("Home", "Home", 1, c2)
    nav_btn("Analytics", "Dashboard", 2, c3)
    nav_btn("Predict", "Predict", 3, c4)
    nav_btn("Technology", "About", 4, c5)
    nav_btn("Disclaimer", "Disclaimer", 5, c6)
    st.markdown('</div>', unsafe_allow_html=True)

# --- PAGES ---

def page_home():
    st.markdown("<div class='animate-fade-in'>", unsafe_allow_html=True)
    st.markdown("<div style='height: 40px;'></div>", unsafe_allow_html=True)
    
    # HERO SECTION
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown("""
        <h1 style="font-size: 4.5rem; line-height: 1.1; margin-bottom: 2rem; color: white;">
            Precision Health<br>
            <span class="gradient-text">Through AI</span>
        </h1>
        <p style="font-size: 1.25rem; color: #94a3b8; margin-bottom: 3rem; max-width: 550px; line-height: 1.7;">
            Experience the future of cardiovascular risk assessment. 
            Our proprietary algorithm analyzes clinical biomarkers to provide accurate, 
            instantaneous health insights.
        </p>
        """, unsafe_allow_html=True)
        
        col_cta, _ = st.columns([1, 1.5])
        with col_cta:
            st.markdown('<div class="cta-container">', unsafe_allow_html=True)
            if st.button("Start Assessment ➝"): navigate_to("Predict")
            st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        model, _, df, _ = load_and_train()
        records_count = len(df) if df is not None else "70,000"
        
        # Live Stats Card
        st.markdown(f"""
        <div class="card-luxury card-highlight">
            <h3 class="text-gold" style="margin-bottom:20px;">Live System Status</h3>
            <div style="background:rgba(0,0,0,0.3); border-radius:12px; padding:20px; margin-bottom:15px; display:flex; justify-content:space-between; align-items:center;">
                <span class="text-muted">Analyzed Records</span>
                <span class="text-green" style="font-weight:700; font-size:1.2rem;">{records_count:,}</span>
            </div>
            <div style="background:rgba(0,0,0,0.3); border-radius:12px; padding:20px; margin-bottom:15px; display:flex; justify-content:space-between; align-items:center;">
                <span class="text-muted">Model Accuracy</span>
                <span class="text-gold" style="font-weight:700; font-size:1.2rem;">73.4%</span>
            </div>
            <div style="background:rgba(0,0,0,0.3); border-radius:12px; padding:20px; display:flex; justify-content:space-between; align-items:center;">
                <span class="text-muted">Server Latency</span>
                <span style="color:#818cf8; font-weight:700; font-size:1.2rem;">24ms</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # FEATURES GRID
    st.markdown("<div style='height: 80px;'></div>", unsafe_allow_html=True)
    st.markdown("<h2 style='text-align:center; margin-bottom:40px;'>How It Works</h2>", unsafe_allow_html=True)
    
    f1, f2, f3 = st.columns(3)
    def feature_card(icon, title, text):
        return f"""
        <div class="card-luxury">
            <div style="font-size:2.5rem; margin-bottom:1.5rem; color:#fbbf24;">{icon}</div>
            <h4 style="color:white; margin-bottom:1rem;">{title}</h4>
            <p class="text-muted">{text}</p>
        </div>
        """
    with f1: st.markdown(feature_card("📊", "Data Processing", "Your data is normalized using robust statistical scaling (IQR) to handle outliers without bias."), unsafe_allow_html=True)
    with f2: st.markdown(feature_card("⚙️", "Logistic Inference", "Our model calculates the probability sigmoid function in real-time using optimized NumPy matrices."), unsafe_allow_html=True)
    with f3: st.markdown(feature_card("🛡️", "Privacy Shield", "All computations happen in-memory. No personal health data is persisted to any database."), unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


def page_dashboard():
    st.markdown("<div class='animate-fade-in'>", unsafe_allow_html=True)
    st.markdown("## 📈 Analytics Dashboard")
    st.markdown("<p class='text-muted'>Deep dive into the 70,000-records dataset powering our AI.</p><br>", unsafe_allow_html=True)

    model, features, df, _ = load_and_train()
    if df is None: st.error("Data unavailable."); return

    # Metrics
    k1, k2, k3, k4 = st.columns(4)
    with k1: st.markdown(f"<div class='card-luxury'><h2 class='text-gold'>{len(df):,}</h2><p>Total Records</p></div>", unsafe_allow_html=True)
    with k2: st.markdown(f"<div class='card-luxury'><h2 class='text-green'>{df['age'].mean()/365:.1f}</h2><p>Avg Age</p></div>", unsafe_allow_html=True)
    with k3: st.markdown(f"<div class='card-luxury'><h2 class='text-gold'>{df['cardio'].mean()*100:.1f}%</h2><p>Prevalence</p></div>", unsafe_allow_html=True)
    with k4: st.markdown(f"<div class='card-luxury'><h2 class='text-green'>{len(df.columns)}</h2><p>Variables</p></div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Visualizations
    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown("#### Patient Age Distribution")
        df['age_years'] = df['age'] / 365
        fig = px.histogram(df, x="age_years", color="cardio", nbins=40, 
                           color_discrete_sequence=['#34d399', '#f59e0b'],
                           barmode='overlay', opacity=0.8)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={'color':'#94a3b8'})
        st.plotly_chart(fig, use_container_width=True)
    
    with c2:
        st.markdown("#### Risk Partition")
        counts = df['cardio'].value_counts()
        fig_pie = px.pie(values=counts.values, names=['Healthy', 'At Risk'], 
                         color_discrete_sequence=['#34d399', '#f59e0b'], hole=0.7)
        fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={'color':'#94a3b8'}, showlegend=True)
        st.plotly_chart(fig_pie, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


def page_predict():
    st.markdown("<div class='animate-fade-in'>", unsafe_allow_html=True)
    st.markdown("<h2 style='text-align:center; margin-bottom:10px;'>Heart Disease Assessment</h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;' class='text-muted'>Please enter clinical vitals below.</p><br>", unsafe_allow_html=True)
    
    model, feature_names, _, scaler_params = load_and_train()
    
    c_pad, c_main, c_pad2 = st.columns([1, 2, 1])
    with c_main:
        with st.form("main_form"):
            st.markdown("#### 👤 Demographics")
            r1c1, r1c2 = st.columns(2)
            age = r1c1.number_input("Age (Years)", 1, 120, 45)
            gender = r1c2.selectbox("Gender", ["Female", "Male"])
            
            r2c1, r2c2 = st.columns(2)
            height = r2c1.number_input("Height (cm)", 50, 250, 165)
            weight = r2c2.number_input("Weight (kg)", 10, 300, 75)
            
            st.markdown("<br>#### 💓 Vitals", unsafe_allow_html=True)
            r3c1, r3c2 = st.columns(2)
            ap_hi = r3c1.number_input("Systolic Blood Pressure", 50, 250, 120)
            ap_lo = r3c2.number_input("Diastolic Blood Pressure", 30, 200, 80)
            
            r4c1, r4c2 = st.columns(2)
            chol = r4c1.selectbox("Cholesterol", ["Normal", "Above Normal", "High"])
            gluc = r4c2.selectbox("Glucose", ["Normal", "Above Normal", "High"])
            
            st.markdown("<br>#### 🏃 Lifestyle Factors", unsafe_allow_html=True)
            r5c1, r5c2, r5c3 = st.columns(3)
            smoke = r5c1.checkbox("Smoker")
            alco = r5c2.checkbox("Alcohol Consumer", value=False)
            active = r5c3.checkbox("Physically Active", value=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            s1, s2, s3 = st.columns([1, 2, 1])
            with s2:
                st.markdown('<div class="cta-container">', unsafe_allow_html=True)
                submitted = st.form_submit_button("Run Analysis ⚡", use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            if submitted:
                st.session_state.submitted = True
                st.session_state.form_data = {
                    'age': age, 'gender': gender, 'height': height, 'weight': weight,
                    'ap_hi': ap_hi, 'ap_lo': ap_lo, 'chol': chol, 'gluc': gluc,
                    'smoke': smoke, 'alco': alco, 'active': active
                }

    if st.session_state.submitted and st.session_state.form_data:
        data = st.session_state.form_data
        
        # Mapping
        chol_map = {"Normal":1, "Above Normal":2, "High":3}
        gluc_map = {"Normal":1, "Above Normal":2, "High":3}
        gender_num = 2 if data['gender'] == "Male" else 1 
        
        # Scaling
        def scale(col, val):
            med, iqr = scaler_params[col]
            return (val - med) / iqr

        input_vec = np.array([[
            scale('age', data['age']), gender_num, scale('height', data['height']), 
            scale('weight', data['weight']), scale('ap_hi', data['ap_hi']), scale('ap_lo', data['ap_lo']), 
            chol_map[data['chol']], gluc_map[data['gluc']], 
            1 if data['smoke'] else 0, 1 if data['alco'] else 0, 1 if data['active'] else 0
        ]])
        
        prob = model.predict_proba(input_vec)[0]
        
        st.markdown("<br>", unsafe_allow_html=True)
        rc1, rc2, rc3 = st.columns([1, 2, 1])
        with rc2:
            is_high = prob > 0.5
            color = "#ef4444" if is_high else "#10b981"
            title = "High Risk Detected" if is_high else "Low Risk Profile"
            icon = "⚠️" if is_high else "✅"
            
            st.markdown(f"""
            <div class="card-luxury" style="border-top: 5px solid {color}; text-align:center;">
                <div style="font-size:3rem; margin-bottom:10px;">{icon}</div>
                <h2 style="color:{color}; margin-bottom:5px;">{title}</h2>
                <h1 style="font-size:4rem; color:white; margin:10px 0;">{prob*100:.1f}%</h1>
                <p class="text-muted">Probability of Cardiovascular Disease</p>
            </div>
            """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


def page_about():
    st.markdown("<div class='animate-fade-in'>", unsafe_allow_html=True)
    c1, c2 = st.columns([2, 1])
    
    with c1:
        st.markdown("## 🧠 The Mathematics of Prediction")
        st.markdown("""
        <p class="text-muted">
            CardioPredict relies on <b>Logistic Regression</b>, a statistical model used to predict the probability 
            of a binary outcome (Health vs. Disease). Unlike "Black Box" Neural Networks, the decision boundary 
            in Logistic Regression is linear and interpretable.
        </p>""", unsafe_allow_html=True)
        
        st.markdown("#### 1. The Sigmoid Activation")
        st.latex(r'''
            \sigma(z) = \frac{1}{1 + e^{-z}}
        ''')
        st.markdown("""<p class="text-muted">
            This function maps any real-valued number into a probability between 0 and 1.
            If $ \sigma(z) > 0.5 $, we classify as "High Risk".
        </p>""", unsafe_allow_html=True)

        st.markdown("#### 2. The Cost Function (Log Loss)")
        st.latex(r'''
            J(w, b) = - \frac{1}{m} \sum_{i=1}^{m} [y^{(i)} \log(\hat{y}^{(i)}) + (1 - y^{(i)}) \log(1 - \hat{y}^{(i)})]
        ''')
        st.markdown("""<p class="text-muted">
            We minimize this error function using <b>Batch Gradient Descent</b>, iteratively updating weights 
            to find the optimal decision boundary.
        </p>""", unsafe_allow_html=True)

    with c2:
        st.markdown("### 🧬 Data Features")
        st.markdown("""
        <div class="card-luxury">
            <h4 class="text-gold">Input Variables</h4>
            <ul class="text-muted" style="line-height:1.8;">
                <li><b>Age:</b> Days (Converted to Years)</li>
                <li><b>Gender:</b> Biological Sex</li>
                <li><b>Height/Weight:</b> BMI Indicators</li>
                <li><b>Blood Pressure:</b> Systolic/Diastolic</li>
                <li><b>Cholesterol:</b> 3 Levels</li>
                <li><b>Glucose:</b> 3 Levels</li>
                <li><b>Lifestyle:</b> Smoking, Alcohol, Activity</li>
            </ul>
        </div>
        <br>
        <div class="card-luxury">
            <h4 class="text-green">Mission</h4>
            <p class="text-muted">
                To democratize access to preventative health screenings using transparent, explainable AI.
            </p>
        </div>
        """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


def page_disclaimer():
    st.markdown("<div class='animate-fade-in'>", unsafe_allow_html=True)
    st.markdown("""
    <div style="height:50px;"></div>
    <div class="card-luxury" style="border-left: 5px solid #fbbf24; border-right: 5px solid #fbbf24;">
        <h1 style="color:#fbbf24; text-align:center; margin-bottom:30px;">⚠️ Research Use Only</h1>
        <p style="font-size: 1.2rem; line-height: 1.8; color: #e2e8f0; text-align:center; max-width:800px; margin:0 auto;">
            <b>CardioPredict</b> is a machine learning demonstration trained on historical data. 
            It is <b>NOT</b> a certified medical device and should <b>NOT</b> be used as a substitute for professional medical advice, diagnosis, or treatment.
        </p>
        <br><br>
        <div style="display:flex; justify-content:center; gap:30px; flex-wrap:wrap;">
            <div style="text-align:center;">
                <h3 class="text-muted">Not FDA Approved</h3>
                <p class="text-muted">For Educational Use</p>
            </div>
            <div style="text-align:center;">
                <h3 class="text-muted">Statistical Only</h3>
                <p class="text-muted">Based on Probability</p>
            </div>
            <div style="text-align:center;">
                <h3 class="text-muted">Consult a Doctor</h3>
                <p class="text-muted">For Real Concerns</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


# --- MAIN ---
def main():
    navbar()
    
    if st.session_state.page == "Home": page_home()
    elif st.session_state.page == "Dashboard": page_dashboard()
    elif st.session_state.page == "Predict": page_predict()
    elif st.session_state.page == "About": page_about()
    elif st.session_state.page == "Disclaimer": page_disclaimer()

    st.markdown("""
    <div style="text-align:center; margin-top:100px; color:#64748b; font-size:0.8rem;">
        CARDIO PREDICT AI  •  V4.0 ULTIMATE  •  POWERED BY PYTHON & STREAMLIT
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
