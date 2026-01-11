import streamlit as st
import torch
from transformers import AutoTokenizer
import json
import sys
sys.path.append('/home/osama/Desktop/Ayesha/PILOT_AI/Legal-AI-PILOT')
from dataloader import get_dataloader
from utils import load_labels, get_label_id_map

# Page config
st.set_page_config(page_title="PILOT - Legal Case Outcome Prediction", layout="wide")
st.title("🏛️ PILOT: Predicting Violated ECHR Articles")
st.markdown("**Multi-label Classification of Article Violations in Legal Cases**")
st.markdown("---")

# Paths
MODEL_PATH = '/home/osama/Desktop/Ayesha/PILOT_AI/pilot_best.pt'
ECHR_JSON = '/home/osama/Desktop/Ayesha/PILOT_AI/Legal-AI-PILOT/data/ECHR2023/ECHR.json'
TEST_DATA = '/home/osama/Desktop/Ayesha/PILOT_AI/Legal-AI-PILOT/data/ECHR2023_ext/test.jsonl'
PLM = 'nlpaueb/legal-bert-base-uncased'

# Load model, tokenizer, and data
@st.cache_resource
def load_model():
    try:
        model = torch.load(MODEL_PATH, map_location='cpu', weights_only=False)
        model.eval()
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

@st.cache_resource
def load_tokenizer():
    return AutoTokenizer.from_pretrained(PLM)

@st.cache_data
def load_article_info():
    with open(ECHR_JSON, 'r') as f:
        data = json.load(f)
    article_names = {article_id: info['title'] for article_id, info in data['contents'].items()}
    return article_names, data['contents']

@st.cache_data
def load_test_cases():
    cases = []
    with open(TEST_DATA, 'r') as f:
        for line in f:
            cases.append(json.loads(line))
    return cases

article_names, article_contents = load_article_info()
labels, laws = load_labels(ECHR_JSON)
id2label, label2id, label_num = get_label_id_map(labels)
test_cases = load_test_cases()

# Sidebar settings
st.sidebar.header("⚙️ Settings")
show_precedents = st.sidebar.checkbox("Show Retrieved Precedent Cases", value=True)
show_temporal_info = st.sidebar.checkbox("Show Temporal Analysis", value=True)
threshold = st.sidebar.slider("Prediction Threshold", 0.0, 1.0, 0.5, 0.05)
st.sidebar.markdown("---")
st.sidebar.markdown("### About PILOT")
st.sidebar.markdown("""
This model predicts which ECHR articles were **violated** in a case:
- **Multi-label classification**: Multiple articles can be violated
- **Precedent-based**: Uses similar historical cases
- **Temporal-aware**: Accounts for evolving legal principles
""")

# Tabs
tab1, tab2, tab3 = st.tabs(["🔍 Test Case Prediction", "💬 Live Case Prediction", "📊 Model Info"])

# --------- Tab 1: Preloaded Test Case Prediction ---------
with tab1:
    st.header("Select a Test Case to Predict")
    case_idx = st.selectbox(
        "Select Test Case",
        range(min(100, len(test_cases))),
        format_func=lambda i: f"Case {i+1}: {test_cases[i]['case_id']} ({test_cases[i]['judgement_date'].split()[0]})"
    )
    selected_case = test_cases[case_idx]

    st.subheader("📋 Case Details")
    st.markdown(f"**Case ID:** {selected_case['case_id']}")
    st.markdown(f"**Title:** {selected_case['title']}")
    st.markdown(f"**Judgement Date:** {selected_case['judgement_date']}")

    with st.expander("📄 View Case Facts", expanded=True):
        st.text_area("Facts", selected_case['facts'], height=200, disabled=True)

    st.markdown("**🎯 Actual Violated Articles (Ground Truth):**")
    for article_id in selected_case['violated_articles']:
        st.markdown(f"- **Article {article_id}**: {article_names.get(article_id, article_id)}")

    if st.button("🚀 Run Model Prediction for Test Case"):
        with st.spinner("Running PILOT model..."):
            try:
                model = load_model()
                tokenizer = load_tokenizer()
                if model is None:
                    st.error("Model not loaded. Please train the model first.")
                else:
                    device = 'cpu'
                    batch_data = [selected_case]
                    dataloader = get_dataloader(
                        batch_data, batch_size=1, max_seq_len=512,
                        label2id=label2id, label_num=label_num,
                        data_num=len(test_cases), tokenizer=tokenizer, device=device, is_predict=False
                    )
                    with torch.no_grad():
                        for batch in dataloader:
                            logits, _, _ = model(batch['input_ids'], batch['attention_mask'], batch)
                            probs = torch.sigmoid(logits)[0].cpu().numpy()

                    # Display predictions
                    violated_predictions = []
                    for i, (article_id, article_name) in enumerate(article_names.items()):
                        if article_id in label2id and probs[label2id[article_id]] >= threshold:
                            violated_predictions.append((article_id, article_name, probs[label2id[article_id]]))
                    violated_predictions.sort(key=lambda x: x[2], reverse=True)

                    st.subheader("🤖 Predicted Violated Articles")
                    if violated_predictions:
                        for article_id, article_name, prob in violated_predictions:
                            is_correct = article_id in selected_case['violated_articles']
                            icon = "✅" if is_correct else "❌"
                            st.metric(f"{icon} Article {article_id}: {article_name}", f"{prob:.1%}")
                    else:
                        st.info("No violations predicted above threshold.")

                    # Debug: Show ALL article probabilities
                    st.markdown("---")
                    st.subheader("🔍 Debug: All Article Probabilities")
                    all_preds = []
                    for article_id, article_name in article_names.items():
                        if article_id in label2id:
                            prob = probs[label2id[article_id]]
                            in_ground_truth = "✅" if article_id in selected_case['violated_articles'] else ""
                            all_preds.append({
                                "Article": f"{article_id}",
                                "Name": article_name,
                                "Probability": f"{prob:.3f}",
                                "Above Threshold": "✅" if prob >= threshold else "❌",
                                "Ground Truth": in_ground_truth
                            })

                    # Sort by probability
                    all_preds.sort(key=lambda x: float(x['Probability']), reverse=True)
                    st.dataframe(all_preds, use_container_width=True, height=400)
            except Exception as e:
                st.error(f"Error during prediction: {e}")
                import traceback
                st.code(traceback.format_exc())

# --------- Tab 2: Live Case Prediction ---------
with tab2:
    st.header("Live Case Prediction")
    st.warning("⚠️ Live input requires precedent retrieval which is not yet implemented in this simplified demo.")
    st.info("💡 For full functionality with live input (precedent retrieval + predictions), use `streamlit_demo_working.py` instead.")
    st.markdown("""
    **Why this limitation?**
    - PILOT requires precedent cases to make predictions
    - Test cases (Tab 1) have pre-computed precedents from the dataset
    - Live input needs real-time retrieval using Legal-BERT embeddings

    **To enable live input:**
    ```bash
    streamlit run streamlit_demo_working.py
    ```
    This version includes:
    - ✅ Real-time precedent retrieval from training data
    - ✅ Temporal decay weighting
    - ✅ Full PILOT predictions with article numbers
    - ✅ Retrieved precedent case details
    """)

    st.markdown("---")
    st.subheader("Quick Preview (Demo Only - No Predictions)")
    input_text = st.text_area("Enter Case Facts", height=250,
                               placeholder="Example: The applicant complained about excessive length of criminal proceedings lasting 8 years...")

    if input_text.strip():
        st.info(f"📝 Input length: {len(input_text)} characters")
        st.markdown("To get actual predictions for this text, please use `streamlit_demo_working.py`")

# --------- Tab 3: Model Info ---------
with tab3:
    st.header("📊 Model Information")
    st.markdown("### PILOT Architecture")
    st.markdown("""
    - **Base Model:** Legal-BERT (nlpaueb/legal-bert-base-uncased)
    - **Task:** Multi-label Classification
    - **Labels:** ECHR Article Violations
    - **Key Features:**
      1. Precedent Case Retrieval
      2. Temporal Drift Prediction
      3. Law-aware attention mechanism
    """)

    st.markdown("---")
    st.markdown("### ECHR Articles")
    for article_id, article_name in article_names.items():
        with st.expander(f"Article {article_id}: {article_name}"):
            if article_id in article_contents:
                st.markdown(article_contents[article_id]['text'][:500] + "...")

    st.markdown("---")
    st.markdown("### Dataset Statistics")
    st.markdown(f"- **Test Cases:** {len(test_cases)}")
    st.markdown(f"- **Total Articles:** {label_num}")
