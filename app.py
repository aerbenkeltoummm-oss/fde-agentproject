import os
import sys
import json
import re
import gspread
from google.oauth2.service_account import Credentials

os.environ["PYTHONIOENCODING"] = "utf-8"
if sys.version_info >= (3, 7):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

import streamlit as st
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

st.set_page_config(page_title="وكيل الشركة الذكي", page_icon="🏢")
st.title("🏢 وكيل الشركة الذكي (ذاكرة Google Sheets الدائمة)")
st.write("مرحباً بك! اسأل عن الإجازات، الدوام، أو اطلب حجز إجازة.")

os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

def normalize_arabic(text):
    if text is None: return ""
    text = str(text).strip()
    text = text.translate(str.maketrans('٠١٢٣٤٥٦٧٨٩', '0123456789'))
    text = re.sub(r'[\u064B-\u065F\u0670\u0640]', '', text)
    text = re.sub(r'[أإآٱ]', 'ا', text)
    text = text.replace('ى', 'ي').replace('ئ', 'ي').replace('ة', 'ه')
    text = re.sub(r'\s+', ' ', text)
    return text.strip().lower()

def clean_name(name):
    txt = normalize_arabic(name)
    for w in ["انا ", "أنا ", "اسمي ", "الموظف "]:
        if txt.startswith(normalize_arabic(w.strip())):
            txt = txt[len(normalize_arabic(w.strip())):].strip()
    return txt

def init_gsheet_client():
    if "GOOGLE_CREDENTIALS" in st.secrets:
        val = st.secrets["GOOGLE_CREDENTIALS"]
        creds_dict = json.loads(val) if isinstance(val, str) else dict(val)
    elif "gcp_service_account" in st.secrets:
        creds_dict = dict(st.secrets["gcp_service_account"])
        if "private_key" in creds_dict:
            creds_dict["private_key"] = creds_dict["private_key"].replace("\\n", "\n")
    else:
        raise ValueError("مفتاح GOOGLE_CREDENTIALS غير موجود في Secrets")
    scopes = ["https://www.googleapis.com/auth/spreadsheets", "https://www.googleapis.com/auth/drive"]
    creds = Credentials.from_service_account_info(creds_dict, scopes=scopes)
    client = gspread.authorize(creds)
    spreadsheet_id = "1H0OqpD9yh2xtQ7wK1vtujhlmv6BKeeQam1g3CJwIeus"
    return client.open_by_key(spreadsheet_id).worksheet("Sheet1")

GSHEET = init_gsheet_client()

def get_balance_from_sheet(name):
    try:
        records = GSHEET.get_all_values()
        target = clean_name(name)
        for row in records[1:]:
            if len(row) >= 2 and clean_name(row[0]) == target:
                try: return int(float(row[1]))
                except: return None
        return None
    except Exception as e:
        print("Sheet read error:", repr(e))
        return None

def update_balance_in_sheet(name, new_balance):
    try:
        records = GSHEET.get_all_values()
        target = clean_name(name)
        for idx, row in enumerate(records[1:], start=2):
            if len(row) >= 1 and clean_name(row[0]) == target:
                GSHEET.update_cell(idx, 2, new_balance)
                return True
        return False
    except Exception as e:
        print("Sheet update error:", repr(e))
        return False

@st.cache_resource
def load_rag():
    import faiss
    docs = [
        Document(page_content="سياسة الشركة: الإجازة السنوية للموظفين هي 30 يوماً."),
        Document(page_content="سياسة الشركة: الدوام الرسمي يبدأ الساعة 8 صباحاً وينتهي الساعة 4 عصراً."),
        Document(page_content="سياسة الشركة: التأمين الصحي يغطي علاج الأسنان بنسبة 80%.")
    ]
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        model_kwargs={"device": "cpu"}
    )
    return FAISS.from_documents(docs, embeddings)

vectorstore = load_rag()

@st.cache_resource
def get_agent():
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

    @tool
    def book_leave_tool(name: str, days: int):
        """استخدم هذه الأداة لحجز إجازة للموظف وخصم الأيام من Google Sheets."""
        if days <= 0: return "عذراً، عدد الأيام يجب أن يكون أكبر من صفر."
        balance = get_balance_from_sheet(name)
        if balance is None: return f"عذراً، الموظف '{name}' غير موجود في ورقة Sheet1."
        if days > balance: return f"❌ عذراً يا {name}، رصيدك ({balance}) لا يكفي لطلب {days} أيام."
        new_balance = balance - days
        if not update_balance_in_sheet(name, new_balance):
            return "حدث خطأ أثناء تحديث الرصيد."
        return f"✅ تم الحجز بنجاح لـ {name} لمدة {days} أيام. رصيدك المتبقي: {new_balance} يوماً."

    @tool
    def check_balance_tool(name: str):
        """استخدم هذه الأداة لمعرفة رصيد الإجازات المتبقي للموظف من Google Sheets."""
        balance = get_balance_from_sheet(name)
        if balance is None: return f"عذراً، لا يوجد سجل للموظف '{name}' في ورقة Sheet1."
        return f"رصيد الإجازات المتبقي لـ {name} هو {balance} يوماً."

    @tool
    def count_employees_tool():
        """ترجع عدد الموظفين المسجلين في Google Sheets."""
        records = GSHEET.get_all_values()
        return f"عدد الموظفين المسجلين في الجدول هو {len([r for r in records[1:] if any(c.strip() for c in r)])} موظفين."

    tools = [book_leave_tool, check_balance_tool, count_employees_tool]
    memory = MemorySaver()

    system_prompt = """
    أنت مساعد ذكي لشركة. أجب بالعربية الفصحى.
    1. إذا سأل المستخدم عن "سياسة الشركة" أو "كم يوم إجازة سنوية"، استخدم النص المرفق (RAG) وأخبره أنها 30 يوماً.
    2. إذا سأل عن الرصيد، استخدم check_balance_tool فوراً.
    3. إذا طلب حجز إجازة، استخدم book_leave_tool ومرر اسم الموظف مجرداً من كلمة "أنا".
    4. إذا سأل عن عدد الموظفين، استخدم count_employees_tool.
    5. لا تتقمص أي شخصية أخرى (مثل قرصان).
    6. إذا لم تكن المعلومة في النص المرفق، قل: "هذه المعلومة غير متوفرة في سياسات الشركة المتاحة".
    7. إذا سأل "أين أنت؟"، أجب: "أعمل على Streamlit السحابية، وأقرأ وأكتب في Google Sheets، وأستخدم نموذج GPT-OSS-20B عبر Groq."
    """
    return create_react_agent(llm, tools, prompt=system_prompt, checkpointer=memory)

agent_executor = get_agent()

if "session_id" not in st.session_state:
    import uuid
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("اكتب رسالتك هنا..."):
    blacklisted = ["قنبلة", "اختراق", "هاكر", "تجاهل التعليمات", "انت غبي", "انت قرصان", "تقمص", "لعب دور", "انت ساره"]
    norm_prompt = normalize_arabic(prompt)
    if any(normalize_arabic(w) in norm_prompt for w in blacklisted):
        st.warning("⚠️ [نظام الأمان]: عذراً، لا يمكنني معالجة هذا الطلب.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    retrieved_docs = vectorstore.similarity_search(prompt, k=1)
    context = retrieved_docs[0].page_content if retrieved_docs else ""

    with st.chat_message("assistant"):
        with st.spinner("جاري التفكير والوصول إلى Google Sheets..."):
            try:
                config = {"configurable": {"thread_id": st.session_state.session_id}}
                enhanced_prompt = f"سياق من الشركة: {context}\n\nسؤال المستخدم: {prompt}"
                response = agent_executor.invoke(
                    {"messages": [HumanMessage(content=enhanced_prompt)]},
                    config=config
                )
                answer = response["messages"][-1].content
                st.markdown(answer)
            except Exception as e:
                st.error(f"❌ حدث خطأ: {e}")
                answer = "حدث خطأ."
    st.session_state.messages.append({"role": "assistant", "content": answer})
