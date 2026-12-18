"""
Mini RAG demo UI (Streamlit).

بيكلّم الـ FastAPI بتاعك عن طريق HTTP بس، فمش بيغيّر أي حاجة في كود الـ API.
شغّل الـ API الأول (uvicorn main:app --port 8000)، وبعدين:
    streamlit run demo_app.py
"""
import requests
import streamlit as st

st.set_page_config(page_title="Mini RAG", page_icon="📚", layout="wide")

# الرسائل والمصادر بالعربي لازم تتعرض من اليمين لليسار
st.markdown(
    """
    <style>
    [data-testid="stChatMessage"] { direction: rtl; text-align: right; }
    [data-testid="stExpander"] { direction: rtl; text-align: right; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------- helpers
def api(method: str, path: str, **kwargs):
    """بينده على الـ API ويرجّع (نجح؟، الـ JSON). مش بيرمي exceptions."""
    try:
        r = requests.request(
            method, f"{api_url}/api/v1/{path}", timeout=180, **kwargs
        )
    except requests.exceptions.RequestException as e:
        return False, {"error": str(e)}
    try:
        data = r.json()
    except ValueError:
        data = {"raw": r.text}
    return r.ok, data


def server_is_up() -> bool:
    try:
        return requests.get(f"{api_url}/docs", timeout=3).ok
    except requests.exceptions.RequestException:
        return False


# ----------------------------------------------------------------- sidebar
st.sidebar.header("الإعدادات")
api_url = st.sidebar.text_input("رابط الـ API", "http://localhost:8000").rstrip("/")
project_id = st.sidebar.number_input("Project ID", min_value=1, value=1, step=1)
chunk_size = st.sidebar.slider("حجم الـ chunk (حروف)", 200, 900, 600, step=50)
limit = st.sidebar.slider("عدد الـ chunks المسترجعة", 1, 8, 3)
show_sources = st.sidebar.checkbox("إظهار المصادر مع كل إجابة", value=True)

if server_is_up():
    st.sidebar.success("الـ API شغال")
else:
    st.sidebar.error("الـ API مش شغال. شغّل uvicorn الأول.")

if st.sidebar.button("مسح المحادثة"):
    st.session_state.messages = []

# ----------------------------------------------------------------- main
st.title("اسأل ملفاتك")
st.caption("ارفع ملف، جهّزه، وبعدين اسأل عنه. الإجابات بتيجي من محتوى الملف بس.")

tab_files, tab_chat = st.tabs(["تجهيز الملف", "اسأل"])

# ---- tab 1: upload -> process -> index
with tab_files:
    uploaded = st.file_uploader("اختار ملف PDF أو TXT (لحد 10MB)", type=["pdf", "txt"])

    if st.button("ارفع وجهّز الملف", type="primary", disabled=uploaded is None):
        with st.status("جاري التجهيز...", expanded=True) as status:
            st.write("رفع الملف")
            ok, data = api(
                "POST",
                f"data/upload/{project_id}",
                files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
            )
            if not ok:
                status.update(label="فشل رفع الملف", state="error")
                st.json(data)
                st.stop()

            st.write("تقطيع النص إلى chunks")
            ok, data = api(
                "POST",
                f"data/process/{project_id}",
                json={"chunk_size": chunk_size, "overlap_size": 50, "do_reset": 1},
            )
            if not ok:
                status.update(label="فشل تقطيع النص", state="error")
                st.json(data)
                st.stop()
            st.write(f"عدد الـ chunks: {data.get('inserted_chunks', '؟')}")

            st.write("تحويل الـ chunks إلى vectors وتخزينها")
            ok, data = api(
                "POST", f"nlp/index/push/{project_id}", json={"do_reset": 1}
            )
            if not ok:
                status.update(label="فشل التخزين في الـ vector DB", state="error")
                st.json(data)
                st.stop()
            st.write(f"اتخزّن {data.get('inserted_items_count', '؟')} عنصر")

            status.update(label="الملف جاهز، روح لتاب اسأل", state="complete")

# ---- tab 2: chat
with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    def render_sources(sources):
        with st.expander(f"المصادر ({len(sources)})"):
            for i, s in enumerate(sources, 1):
                st.markdown(f"**{i}.** درجة التشابه: `{s['score']:.2f}`")
                st.text(s["text"])

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                render_sources(m["sources"])

    question = st.chat_input("اكتب سؤالك هنا")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("بدوّر في الملف وبكتب الإجابة..."):
                ok, data = api(
                    "POST",
                    f"nlp/index/answer/{project_id}",
                    json={"text": question, "limit": limit},
                )
                answer = data.get("answer") if ok else None

                sources = []
                if answer and show_sources:
                    s_ok, s_data = api(
                        "POST",
                        f"nlp/index/search/{project_id}",
                        json={"text": question, "limit": limit},
                    )
                    if s_ok:
                        sources = [
                            r
                            for r in s_data.get("results", [])
                            if r.get("text", "").strip()
                        ]

            if answer:
                st.markdown(answer)
                if sources:
                    render_sources(sources)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            else:
                st.error("ما قدرتش أجيب إجابة. التفاصيل:")
                st.json(data)
