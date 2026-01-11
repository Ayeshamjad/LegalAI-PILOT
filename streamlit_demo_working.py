import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModel
import json
import sys
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
sys.path.append('/home/osama/Desktop/Ayesha/PILOT_AI/Legal-AI-PILOT')
from dataloader import get_dataloader
from utils import load_labels, get_label_id_map

# Page config
st.set_page_config(page_title="PILOT - Legal Case Outcome Prediction", layout="wide")

# Title
st.title("🏛️ PILOT: Predicting Violated ECHR Articles")
st.markdown("**Multi-label Classification of Article Violations in Legal Cases**")
st.markdown("---")

# Paths
MODEL_PATH = '/home/osama/Desktop/Ayesha/PILOT_AI/pilot_best.pt'
ECHR_JSON = '/home/osama/Desktop/Ayesha/PILOT_AI/Legal-AI-PILOT/data/ECHR2023/ECHR.json'
TEST_DATA = '/home/osama/Desktop/Ayesha/PILOT_AI/Legal-AI-PILOT/data/ECHR2023_ext/test.jsonl'
TRAIN_DATA = '/home/osama/Desktop/Ayesha/PILOT_AI/Legal-AI-PILOT/data/ECHR2023_ext/train.jsonl'
PLM = 'nlpaueb/legal-bert-base-uncased'

# Load model and data (cached for performance)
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

@st.cache_data
def load_train_cases(max_cases=200):
    """Load training cases for precedent retrieval (reduced for demo speed)"""
    cases = []
    with open(TRAIN_DATA, 'r') as f:
        for i, line in enumerate(f):
            if i >= max_cases:
                break
            cases.append(json.loads(line))
    # Sort by time_id
    cases.sort(key=lambda x: x['time_id'])
    return cases

@st.cache_resource
def load_retrieval_model():
    """Load Legal-BERT for encoding cases"""
    model = AutoModel.from_pretrained(PLM)
    model.eval()
    return model

def encode_train_cases(_model, _tokenizer, cases):
    """Pre-encode training cases for fast retrieval"""
    embeddings = []
    device = 'cpu'

    # Create progress bar
    import streamlit as st
    progress_bar = st.progress(0)
    status_text = st.empty()

    with torch.no_grad():
        for i, case in enumerate(cases):
            inputs = _tokenizer(
                case['facts'],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors='pt'
            ).to(device)
            outputs = _model(**inputs)
            embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            embeddings.append(embedding[0])

            # Update progress
            if i % 10 == 0 or i == len(cases) - 1:
                progress = (i + 1) / len(cases)
                progress_bar.progress(progress)
                status_text.text(f"Encoding case {i+1}/{len(cases)} ({progress:.1%}) - Est. {int((len(cases)-i)/2)} sec remaining")

    progress_bar.empty()
    status_text.empty()
    return np.array(embeddings)

def retrieve_similar_cases(query_text, query_year, train_cases, train_embeddings, model, tokenizer, top_k=5, alpha=2.0):
    """Retrieve similar precedent cases for a query"""
    device = 'cpu'

    # Encode query
    with torch.no_grad():
        inputs = tokenizer(
            query_text,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='pt'
        ).to(device)
        outputs = model(**inputs)
        query_embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()

    # Calculate similarity
    similarities = cosine_similarity(query_embedding, train_embeddings)[0]

    # Apply temporal decay (only use cases before query year)
    # Estimate time_id from year (approximate)
    estimated_query_time_id = (query_year - 1960) * 365

    for i in range(len(similarities)):
        case_time_id = train_cases[i]['time_id']
        if case_time_id >= estimated_query_time_id:
            similarities[i] = -1
        else:
            time_diff = estimated_query_time_id - case_time_id
            decay = 1.0 / (1.0 + time_diff / (alpha * 3000))
            similarities[i] = similarities[i] * decay

    # Get top-k
    top_indices = np.argsort(similarities)[-top_k:][::-1]
    top_indices = [idx for idx in top_indices if similarities[idx] > 0]

    if len(top_indices) == 0:
        return {
            'case_ids': [],
            'facts': [],
            'violated_articles': [],
            'scores': []
        }

    return {
        'case_ids': [train_cases[i]['case_id'] for i in top_indices],
        'facts': [train_cases[i]['facts'] for i in top_indices],
        'violated_articles': [train_cases[i]['violated_articles'] for i in top_indices],
        'scores': similarities[top_indices].tolist()
    }

# Load resources
article_names, article_contents = load_article_info()
labels, laws = load_labels(ECHR_JSON)
id2label, label2id, label_num = get_label_id_map(labels)
test_cases = load_test_cases()

# Sidebar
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

# Main content
tab1, tab2, tab3, tab4 = st.tabs(["✍️ Live Input", "🔍 Test Case Prediction", "📊 Browse Test Cases", "📈 Model Info"])

with tab1:
    st.header("Enter Your Own Case")
    st.info("ℹ️ Enter case facts and the model will retrieve precedents and predict violations. Note: Uses Legal-BERT for retrieval (not the trained CaseSifter model).")

    # Input form
    col1, col2 = st.columns([3, 1])

    with col1:
        case_text = st.text_area(
            "Case Facts",
            height=300,
            placeholder="Enter the detailed facts of the legal case here...",
            help="Describe the case circumstances, procedural history, and applicant's complaints."
        )

    with col2:
        case_year = st.number_input("Case Year", min_value=1960, max_value=2024, value=2020)
        num_precedents = st.number_input("Number of Precedents", min_value=1, max_value=10, value=5)

        st.markdown("### Quick Examples")

        example_1 = {
            "text": "The applicant, Mr. S., was charged with fraud in 2010. His criminal proceedings lasted for 12 years without any reasonable justification. During this period, the case was adjourned multiple times due to administrative delays, lack of judges, and repeated changes in the composition of the judicial panel. The applicant submitted several requests to expedite the proceedings, but they were systematically ignored by the domestic courts.",
            "year": 2022
        }

        example_2 = {
            "text": "The applicant, a journalist and blogger, published a series of articles investigating corruption allegations against several high-ranking government officials. Following publication, the applicant was arrested and charged with defamation and disclosure of state secrets. She was held in pre-trial detention for 8 months. During detention, she was denied access to her lawyer for the first 3 weeks.",
            "year": 2019
        }

        if st.button("Example: Fair Trial"):
            st.session_state['live_case_text'] = example_1['text']
            st.session_state['live_case_year'] = example_1['year']
            st.rerun()

        if st.button("Example: Expression"):
            st.session_state['live_case_text'] = example_2['text']
            st.session_state['live_case_year'] = example_2['year']
            st.rerun()

    # Check session state
    if 'live_case_text' in st.session_state:
        case_text = st.session_state['live_case_text']
        case_year = st.session_state.get('live_case_year', 2020)

    if st.button("🚀 Predict Violations", type="primary"):
        if not case_text or len(case_text.strip()) < 50:
            st.warning("⚠️ Please enter a detailed case description (at least 50 characters).")
        else:
            with st.spinner("Loading models and retrieving precedents..."):
                try:
                    # Load models
                    pilot_model = load_model()
                    tokenizer = load_tokenizer()
                    retrieval_model = load_retrieval_model()

                    if pilot_model is None:
                        st.error("PILOT model not loaded. Please train the model first.")
                    else:
                        # Load training cases for retrieval
                        with st.spinner(f"Loading training cases (first 200 for demo speed)..."):
                            train_cases = load_train_cases(max_cases=200)

                        with st.spinner("Encoding training cases (this may take a minute on first run)..."):
                            train_embeddings = encode_train_cases(retrieval_model, tokenizer, train_cases)

                        # Retrieve similar cases
                        with st.spinner("Retrieving similar precedent cases..."):
                            relevant_cases = retrieve_similar_cases(
                                case_text,
                                case_year,
                                train_cases,
                                train_embeddings,
                                retrieval_model,
                                tokenizer,
                                top_k=num_precedents
                            )

                        if len(relevant_cases['case_ids']) == 0:
                            st.warning("No relevant precedent cases found. Try a different case year or description.")
                        else:
                            st.success(f"✅ Retrieved {len(relevant_cases['case_ids'])} precedent cases!")

                            # Show retrieved precedents
                            with st.expander("⚖️ View Retrieved Precedent Cases", expanded=False):
                                for i in range(len(relevant_cases['case_ids'])):
                                    st.markdown(f"**{i+1}. {relevant_cases['case_ids'][i]}** (Similarity: {relevant_cases['scores'][i]:.3f})")
                                    st.markdown(f"   Violated: {', '.join(['Art. ' + a for a in relevant_cases['violated_articles'][i]])}")
                                    with st.expander(f"   View facts"):
                                        st.text(relevant_cases['facts'][i][:500] + "...")

                            # Create custom case data
                            custom_case = {
                                'case_id': 'CUSTOM_INPUT',
                                'facts': case_text,
                                'time_id': (case_year - 1960) * 365,
                                'relevant_cases': relevant_cases,
                                'violated_articles': []  # Unknown for live input
                            }

                            # Prepare data for model
                            device = 'cpu'
                            batch_data = [custom_case]

                            # Get dataloader
                            dataloader = get_dataloader(
                                batch_data,
                                batch_size=1,
                                max_seq_len=512,
                                label2id=label2id,
                                label_num=label_num,
                                data_num=len(test_cases),
                                tokenizer=tokenizer,
                                device=device,
                                is_predict=True
                            )

                            # Run prediction
                            with st.spinner("Running PILOT model..."):
                                with torch.no_grad():
                                    for batch in dataloader:
                                        logits, _, _ = pilot_model(batch['input_ids'], batch['attention_mask'], batch)
                                        probs = torch.sigmoid(logits)[0].cpu().numpy()

                            st.success("✅ Prediction Complete!")

                            # Display results
                            st.markdown("---")
                            st.subheader("🤖 Predicted Article Violations")

                            # Get predictions
                            violated_predictions = []
                            for article_id, article_name in article_names.items():
                                if article_id in label2id:
                                    prob = probs[label2id[article_id]]
                                    if prob >= threshold:
                                        violated_predictions.append((article_id, article_name, prob))

                            violated_predictions.sort(key=lambda x: x[2], reverse=True)

                            # Display
                            col1, col2 = st.columns(2)

                            with col1:
                                st.markdown(f"**Predicted Violations (≥ {threshold}):**")
                                if violated_predictions:
                                    for article_id, article_name, prob in violated_predictions:
                                        st.metric(
                                            f"Article {article_id}: {article_name}",
                                            f"{prob:.1%}"
                                        )
                                else:
                                    st.info("No violations predicted above threshold")

                            with col2:
                                st.markdown("**Confidence Distribution (Top 10):**")
                                all_probs = [(article_id, article_name, probs[label2id[article_id]])
                                             for article_id, article_name in article_names.items()
                                             if article_id in label2id]
                                all_probs.sort(key=lambda x: x[2], reverse=True)
                                prob_dict = {f"Art. {aid}": prob for aid, _, prob in all_probs[:10]}
                                st.bar_chart(prob_dict)

                            # Detailed predictions table
                            st.markdown("---")
                            st.subheader("📊 All Article Predictions")

                            # Create table
                            predictions_data = []
                            for article_id, article_name in article_names.items():
                                if article_id in label2id:
                                    prob = probs[label2id[article_id]]
                                    predictions_data.append({
                                        "Article": f"{article_id}",
                                        "Title": article_name,
                                        "Probability": f"{prob:.1%}",
                                        "Predicted": "✅" if prob >= threshold else "❌"
                                    })

                            predictions_data.sort(key=lambda x: float(x['Probability'].strip('%')), reverse=True)
                            st.dataframe(predictions_data, use_container_width=True, height=400)

                except Exception as e:
                    st.error(f"Error during prediction: {e}")
                    import traceback
                    st.code(traceback.format_exc())

with tab2:
    st.header("Select a Test Case to Predict")
    st.info("ℹ️ These are real test cases with pre-computed precedents. The model will make actual predictions.")

    # Case selector
    case_idx = st.selectbox(
        "Select Test Case",
        range(min(100, len(test_cases))),  # Show first 100 for performance
        format_func=lambda i: f"Case {i+1}: {test_cases[i]['case_id']} ({test_cases[i]['judgement_date'].split()[0]})"
    )

    selected_case = test_cases[case_idx]

    # Display case details
    st.subheader("📋 Case Details")
    st.markdown(f"**Case ID:** {selected_case['case_id']}")
    st.markdown(f"**Title:** {selected_case['title']}")
    st.markdown(f"**Judgement Date:** {selected_case['judgement_date']}")

    with st.expander("📄 View Case Facts", expanded=True):
        st.text_area("Facts", selected_case['facts'], height=200, disabled=True)

    # Ground truth
    st.markdown("**🎯 Actual Violated Articles (Ground Truth):**")
    for article_id in selected_case['violated_articles']:
        article_name = article_names.get(article_id, f"Article {article_id}")
        st.markdown(f"- **Article {article_id}**: {article_name}")

    st.markdown("---")

    # Predict button
    if st.button("🚀 Run Model Prediction", type="primary"):
        with st.spinner("Running PILOT model..."):
            try:
                model = load_model()
                tokenizer = load_tokenizer()

                if model is None:
                    st.error("Model not loaded. Please train the model first.")
                else:
                    # Prepare data
                    device = 'cpu'
                    batch_data = [selected_case]

                    # Get dataloader
                    dataloader = get_dataloader(
                        batch_data,
                        batch_size=1,
                        max_seq_len=512,
                        label2id=label2id,
                        label_num=label_num,
                        data_num=len(test_cases),
                        tokenizer=tokenizer,
                        device=device,
                        is_predict=False
                    )

                    # Run prediction
                    with torch.no_grad():
                        for batch in dataloader:
                            logits, _, _ = model(batch['input_ids'], batch['attention_mask'], batch)
                            probs = torch.sigmoid(logits)[0].cpu().numpy()

                    st.success("✅ Prediction Complete!")

                    # Display results
                    st.markdown("---")
                    st.subheader("🤖 Model Predictions")

                    # Separate predictions into violated and not violated
                    violated_predictions = []
                    other_predictions = []

                    for i, (article_id, article_name) in enumerate(article_names.items()):
                        if article_id in label2id:
                            prob = probs[label2id[article_id]]
                            if prob >= threshold:
                                violated_predictions.append((article_id, article_name, prob))
                            else:
                                other_predictions.append((article_id, article_name, prob))

                    # Sort by probability
                    violated_predictions.sort(key=lambda x: x[2], reverse=True)
                    other_predictions.sort(key=lambda x: x[2], reverse=True)

                    # Display violated articles
                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown(f"**Predicted Violations (≥ {threshold}):**")
                        if violated_predictions:
                            for article_id, article_name, prob in violated_predictions:
                                # Check if it's in ground truth
                                is_correct = article_id in selected_case['violated_articles']
                                icon = "✅" if is_correct else "❌"
                                st.metric(
                                    f"{icon} Article {article_id}: {article_name}",
                                    f"{prob:.1%}"
                                )
                        else:
                            st.info("No violations predicted above threshold")

                    with col2:
                        st.markdown("**Confidence Distribution (Top 10):**")
                        # Show top 10 by probability
                        all_probs = [(article_id, article_name, probs[label2id[article_id]])
                                     for article_id, article_name in article_names.items()
                                     if article_id in label2id]
                        all_probs.sort(key=lambda x: x[2], reverse=True)

                        prob_dict = {f"Art. {aid}": prob for aid, name, prob in all_probs[:10]}
                        st.bar_chart(prob_dict)

                    # Evaluation metrics
                    st.markdown("---")
                    st.subheader("📊 Prediction Evaluation")

                    predicted_set = set([aid for aid, _, _ in violated_predictions])
                    actual_set = set(selected_case['violated_articles'])

                    true_positives = len(predicted_set & actual_set)
                    false_positives = len(predicted_set - actual_set)
                    false_negatives = len(actual_set - predicted_set)

                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("True Positives", true_positives)
                    col2.metric("False Positives", false_positives)
                    col3.metric("False Negatives", false_negatives)

                    if true_positives + false_positives > 0:
                        precision = true_positives / (true_positives + false_positives)
                        col4.metric("Precision", f"{precision:.2%}")

                    # Show precedent cases
                    if show_precedents:
                        st.markdown("---")
                        st.subheader("⚖️ Retrieved Precedent Cases")

                        relevant_cases = selected_case['relevant_cases']
                        num_precedents = len(relevant_cases['case_ids'])

                        if num_precedents > 0:
                            st.markdown(f"Found {num_precedents} similar historical cases:")
                            for i in range(num_precedents):
                                with st.expander(f"Precedent #{i+1}: {relevant_cases['case_ids'][i]} (Similarity: {relevant_cases['scores'][i]:.3f})"):
                                    st.markdown(f"**Similarity Score:** {relevant_cases['scores'][i]:.3f}")
                                    st.markdown(f"**Violated Articles:** {', '.join(['Article ' + a for a in relevant_cases['violated_articles'][i]])}")
                                    st.markdown("**Facts:**")
                                    st.text(relevant_cases['facts'][i][:500] + "...")

                    # Show temporal info
                    if show_temporal_info:
                        st.markdown("---")
                        st.subheader("📅 Temporal Analysis")
                        st.markdown(f"**Case Time ID:** {selected_case['time_id']}")
                        st.info("The model uses temporal decay to weight precedent cases - more recent cases have higher influence.")

            except Exception as e:
                st.error(f"Error during prediction: {e}")
                import traceback
                st.code(traceback.format_exc())

with tab3:
    st.header("📚 Browse Test Cases")

    st.markdown(f"Total test cases: {len(test_cases)}")

    # Filter by violated article
    filter_article = st.selectbox(
        "Filter by violated article (optional)",
        ["All"] + [f"Article {aid}: {name}" for aid, name in article_names.items()]
    )

    if filter_article != "All":
        article_id = filter_article.split(":")[0].replace("Article ", "")
        filtered_cases = [c for c in test_cases[:100] if article_id in c['violated_articles']]
    else:
        filtered_cases = test_cases[:100]

    st.markdown(f"Showing {len(filtered_cases)} cases:")

    for i, case in enumerate(filtered_cases[:10]):  # Show first 10
        with st.expander(f"{case['case_id']} - {case['judgement_date'].split()[0]}"):
            st.markdown(f"**Violated Articles:** {', '.join(['Article ' + a for a in case['violated_articles']])}")
            st.markdown(f"**Facts:** {case['facts'][:300]}...")

with tab4:
    st.header("📊 Model Information")

    st.markdown("### PILOT Architecture")
    st.markdown("""
    - **Base Model:** Legal-BERT (nlpaueb/legal-bert-base-uncased)
    - **Task:** Multi-label Classification
    - **Labels:** ECHR Article Violations
    - **Key Features:**
      1. Precedent Case Retrieval using CaseSifter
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

    # Article distribution in test set
    article_counts = {}
    for case in test_cases[:1000]:  # Sample first 1000
        for article in case['violated_articles']:
            article_counts[article] = article_counts.get(article, 0) + 1

    st.markdown("**Article Frequency in Test Set (first 1000 cases):**")
    sorted_counts = sorted(article_counts.items(), key=lambda x: x[1], reverse=True)
    for article_id, count in sorted_counts[:10]:
        article_name = article_names.get(article_id, f"Article {article_id}")
        st.markdown(f"- Article {article_id} ({article_name}): {count} cases")

st.markdown("---")
st.markdown("*PILOT: Predicting Legal case Outcome with Case Law | Reimplementation*")
