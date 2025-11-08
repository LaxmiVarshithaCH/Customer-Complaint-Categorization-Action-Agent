import streamlit as st
import pandas as pd
import requests

def chat_widget():

    st.markdown(f"""
<!-- Chat Heading -->
<div style="
    background-color: #4a90e2;
    color: white;
    font-size: 18px; 
    font-weight: 700; 
    padding: 8px 12px;
    border-radius: 8px;
    text-align: center;
    margin-bottom: 10px;
    box-shadow: 0 2px 4px rgba(0,0,0,0.2);
">
    Personal Assist
</div>

    """, unsafe_allow_html=True)

    for sender, msg in st.session_state.chat_history:
        if sender == "You":
            st.markdown(
                f"<div style='text-align:right; background-color:#d1e7ff; padding:8px; border-radius:8px; margin:6px 0;'>"
                f"<b>{sender}:</b> {msg}</div>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"<div style='text-align:left; background-color:#f1f3f5; padding:8px; border-radius:8px; margin:6px 0;'>"
                f"<b>{sender}:</b> {msg}</div>",
                unsafe_allow_html=True
            )
    st.markdown("</div>", unsafe_allow_html=True)

    with st.form(key="chat_form", clear_on_submit=True):
        user_input = st.text_input("Type your message here:", placeholder="Ask me anything about a complaint...")
        send_btn = st.form_submit_button("Send")

    if send_btn and user_input.strip():
        user_message = user_input.strip()
        st.session_state.chat_history.append(("You", user_message))
        st.session_state.chat_history.append(("Agent", "⏳ Typing..."))

        try:
            response = requests.post(
                "http://127.0.0.1:8000/chat",
                json={"message": user_message, "history": st.session_state.chat_history[:-1]}
            )
            if response.status_code == 200:
                reply = response.json().get("response", "Sorry, I couldn't understand that.")
                st.session_state.chat_history[-1] = ("Agent", reply)
            else:
                st.session_state.chat_history[-1] = ("Agent", "⚠️ Error: Failed to get response from chat API.")
        except Exception as e:
            st.session_state.chat_history[-1] = ("Agent", f"❌ Error: {e}")

        st.experimental_rerun()

    st.markdown("""
    <script>
    var chatBox = window.parent.document.querySelector('#chat-box');
    if (chatBox) {
        chatBox.scrollTop = chatBox.scrollHeight;
    }
    </script>
    """, unsafe_allow_html=True)


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

st.set_page_config(
    page_title="Complaint Dashboard",
    page_icon="📘",
    layout="wide"
)

st.markdown("""
<style>
html, body, .block-container {
    background-color: #e9edf2 !important;
    color: #2c3e50 !important;
    font-family: 'Segoe UI', sans-serif !important;
}

/* ---- Gradient Header ---- */
.top-header {
    width: 100%;
    padding: 40px 20px;
    background: linear-gradient(90deg, #6A89CC, #82ccdd, #b8e994);
    border-radius: 0px 0px 20px 20px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.15);
    text-align: center;
    color: white;
    font-weight: 800;
    font-size: 40px;
    margin-bottom: 18px;
}

/* ---- Subtitle ---- */
.subtitle {
    text-align: center;
    font-size: 18px;
    color: #2c3e50;
    opacity: 0.8;
    margin-bottom: 10px;
    margin-top: -10px;
}

/* ---- Divider ---- */
.divider {
    width: 200px;
    height: 4px;
    background: #6A89CC;
    margin: 0 auto;
    border-radius: 10px;
    margin-bottom: 30px;
}

/* ---- Table Section Box ---- */
.content-box {
    background-color: #f1f3f5 !important;
    padding: 25px 30px;
    border-radius: 12px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.08);
    margin-top: 15px;
}

/* ---- Column Header ---- */
.tbl-header {
    font-weight: 700;
    color: #2b3d4f !important;
    font-size: 15px;
    padding-bottom: 10px;
}

/* ---- Complaint Row Box ---- */
.row-box {
    padding: 14px 12px;
    border-radius: 10px;
    background-color: #ffffff !important;
    border: 1px solid #d9dee3;
    transition: 0.2s ease-in-out;
    color: #2c3e50 !important;
}
.row-box:hover {
    background-color: #eef2fa !important;
    transform: scale(1.015);
    box-shadow: 0px 4px 6px rgba(0,0,0,0.1);
}

/* ---- ID Buttons ---- */
.stButton>button {
    background-color: #4a90e2 !important;
    color: white !important;
    border-radius: 8px !important;
    padding: 7px 14px !important;
    font-weight: 600;
    border: none;
}

/* ---- Detail Page Cards ---- */
.detail-card {
    padding: 15px;
    border-radius: 12px;
    background-color: white !important;
    border: 1px solid #d9dee3;
    box-shadow: 0px 3px 6px rgba(0,0,0,0.05);
    margin-bottom: 12px;
    color: #2c3e50 !important;
}

/* ---- RAG Badge ---- */
.rag-badge {
    border-radius: 6px;
    color: white;
    padding: 4px 10px;
    font-weight: 600;
    display: inline-block;
    text-align: center;
}
.rag-red {background-color: #ff4c4c;}
.rag-amber {background-color: #ffc107; color:#2c3e50;}
.rag-green {background-color: #28a745;}
</style>
""", unsafe_allow_html=True)

backend_url = "http://127.0.0.1:8000/process_complaints"

if "page" not in st.session_state:
    st.session_state.page = "main"
if "results_df" not in st.session_state:
    st.session_state.results_df = pd.DataFrame()
if "selected_idx" not in st.session_state:
    st.session_state.selected_idx = None

def rag_badge(rag_status):
    classes = {"Red": "rag-red", "Amber": "rag-amber", "Green": "rag-green"}
    cls = classes.get(rag_status, "rag-amber")
    return f'<div class="rag-badge {cls}">{rag_status}</div>'

def main_page():
    st.markdown("<div class='top-header'>📘 Customer Complaint Categorization & Action Agent</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Track, Prioritize and respond to customer issues efficiently</div>", unsafe_allow_html=True)
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    single_text = st.text_area("Enter a single complaint message:")

    uploaded_file = st.file_uploader(
        "Or upload a CSV/JSON file with complaints",
        type=["csv", "json"]
    )

    if st.button("Get Recommendations"):
        complaints = []

        if single_text.strip():
            complaints.append({"text": single_text.strip()})

        if uploaded_file:
            try:
                if uploaded_file.name.endswith(".json"):
                    df = pd.read_json(uploaded_file)
                else:
                    df = pd.read_csv(uploaded_file)


                if "text" not in df.columns:
                    st.error("Uploaded file must have a 'text' column")
                else:
                    complaints.extend(df[["text"]].to_dict(orient="records"))
            except Exception as e:
                st.error(f"Failed to read uploaded file: {e}")

        if not complaints:
            st.warning("Please enter a complaint or upload a file!")
        else:
            with st.spinner("Processing complaints..."):
                try:
                    response = requests.post(backend_url, json=complaints)
                    if response.status_code == 200:
                        results = response.json()
                        st.session_state.results_df = pd.DataFrame(results)
                        st.session_state.results_df["ID"] = range(1, len(st.session_state.results_df) + 1)
                        st.session_state.results_df = st.session_state.results_df.sort_values(
                            by="computed_urgency_index", ascending=False
                        ).reset_index(drop=True)
                        st.success("Complaints processed successfully!")
                    else:
                        st.error(response.json().get("detail", "Unknown error"))
                except Exception as e:
                    st.error(f"Error: {e}")

    if not st.session_state.results_df.empty:
        df_display = st.session_state.results_df.copy()
        df_display["Short Text"] = df_display["text"].apply(lambda x: x[:50] + ("..." if len(x) > 50 else ""))
        df_display["Short Suggestions"] = df_display["suggested_action"].apply(lambda x: x.replace("\n", " ")[:100] + ("..." if len(x) > 100 else ""))
        df_display["RAG"] = df_display["RAG_status"].apply(rag_badge)
        df_display["Immediate Attention"] = df_display["Immediate_Attention"].apply(lambda x: "✅" if x else "❌")
        table_df = df_display[["ID", "Short Text", "predicted_category", "computed_urgency_index",
                               "RAG", "Immediate Attention", "Short Suggestions"]]

        headers = ["ID", "Complaint", "Category", "Urgency", "RAG", "Attention", "Suggestions"]
        cols = st.columns([1, 4, 2, 2, 1, 2, 3])
        for c, h in zip(cols, headers):
            c.markdown(f"<div class='tbl-header'>{h}</div>", unsafe_allow_html=True)

        for idx, row in table_df.iterrows():
            r = st.columns([1, 4, 2, 2, 1, 2, 3])
            if r[0].button(str(row["ID"]), key=f"id_{row['ID']}"):
                st.session_state.selected_idx = idx
                st.session_state.page = "detail"
            r[1].markdown(f"<div class='row-box'>{row['Short Text']}</div>", unsafe_allow_html=True)
            r[2].write(row["predicted_category"])
            r[3].write(f"{row['computed_urgency_index']:.2f}")
            r[4].markdown(row["RAG"], unsafe_allow_html=True)
            r[5].write(row["Immediate Attention"])
            r[6].write(row["Short Suggestions"])

    st.markdown("</div>", unsafe_allow_html=True)
    # Show chat widget at the bottom
    chat_widget()


def detail_page():
    idx = st.session_state.selected_idx
    row = st.session_state.results_df.loc[idx]

    st.markdown("<div class='top-header'>📝 Complaint Details</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Complete analysis and recommended actions</div>", unsafe_allow_html=True)
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    st.markdown(f"<div class='detail-card'><b>Complaint:</b><br>{row['text']}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='detail-card'><b>Category:</b> {row['predicted_category']}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='detail-card'><b>Urgency Index:</b> {row['computed_urgency_index']:.2f}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='detail-card'><b>RAG Status:</b> {rag_badge(row['RAG_status'])}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='detail-card'><b>Immediate Attention:</b> {'✅ Yes' if row['Immediate_Attention'] else '❌ No'}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='detail-card'><b>Suggested Action:</b><br>{row['suggested_action']}</div>", unsafe_allow_html=True)

    if st.button("⬅️ Back to List"):
        st.session_state.page = "main"

    st.markdown("</div>", unsafe_allow_html=True)

tab = st.sidebar.selectbox(
    "Navigate",
    ["New Complaints", "Complaint History"]
)

def history_page():
    st.markdown("<div class='top-header'>📜 Complaint History</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Previously logged complaints</div>", unsafe_allow_html=True)
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    try:
        response = requests.get("http://127.0.0.1:8000/complaint_history")
        if response.status_code == 200:
            history = response.json()
            if history:
                df = pd.DataFrame(history)
                if "computed_urgency_index" in df.columns:
                    df = df.sort_values(by="computed_urgency_index", ascending=False)
                elif "timestamp" in df.columns:
                    df = df.sort_values(by="timestamp", ascending=False)
                
                st.dataframe(df)
            else:
                st.info("No complaint history found.")
        else:
            st.error("Failed to fetch complaint history.")
    except Exception as e:
        st.error(f"Error: {e}")

if tab == "New Complaints":
    if st.session_state.page == "main":
        main_page()
    else:
        detail_page()
else:
    history_page()
