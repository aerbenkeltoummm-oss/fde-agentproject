import os
import sys
import json
import re
import gspread
from google.oauth2.service_account import Credentials

# 🚨 إصلاح مشكلة الترميز العربي على خوادم Streamlit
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

# 1. إعدادات الصفحة
st.set_page_config(page_title="وكيل الشركة الذكي", page_icon="🏢")
st.title("🏢 وكيل الشركة الذكي (ذاكرة Google Sheets الدائمة)")
st.write("مرحباً بك! اسأل عن الإجازات، الدوام، أو اطلب حجز إجازة (تُحفظ فعلياً في Google Sheets).")

# 2. قراءة مفتاح Groq من Secrets في الخيط الرئيسي
os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

# 3. 🚨 تهيئة عميل Google Sheets في الخيط الرئيسي (مرة واحدة) قبل أي أداة
#    هذا يمنع خطأ NoSessionContext() الذي يحدث عند تنفيذ الأدوات في خيط خلفي
def init_gsheet_client():
    if "GOOGLE_CREDENTIALS" in st.secrets:
        val = st.secrets["GOOGLE_CREDENTIALS"]
        if isinstance(val, str):
            creds_dict = json.loads(val)
        else:
            creds_dict = dict(val)
    elif "gcp_service_account" in st.secrets:
        creds_dict = dict(st.secrets["gcp_service_account"])
        if "private_key" in creds_dict:
            creds_dict["private_key"] = creds_dict["private_key"].replace("\\n", "\n")
    else:
        raise ValueError("لم يتم العثور على مفتاح GOOGLE_CREDENTIALS في Secrets")

    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive"
    ]
    creds = Credentials.from_service_account_info(creds_dict, scopes=scopes)
    client = gspread.authorize(creds)

    # ⚠️ نفس معرف الجدول الذي نجح في كولاب
    spreadsheet_id = "1H0OqpD9yh2xtQ7wK1vtujhlmv6BKeeQam1g3CJwIeus"
    return client.open_by_key(spreadsheet_id).worksheet("Sheet1")

# تهيئة العميل في متغير عام (global) — يتم استدعاؤها في الخيط الرئيسي
GSHEET = init_gsheet_client()

def get_balance_from_sheet(name):
    try:
        records = GSHEET.get_all_values()
        target = name.strip().lower()

        for row in records[1:]:
            if len(row) >= 2:
                cell_name = row[0].strip().lower()
                try:
                    fixed = cell_name.encode('latin-1').decode('utf-8')
                except Exception:
                    fixed = cell_name

                if cell_name == target or fixed == target:
                    try:
                        return int(float(row[1]))
                    except Exception:
                        return None
        return None
    except Exception as e:
        print("Sheet read error:", repr(e))
        return None

def update_balance_in_sheet(name, new_balance):
    try:
        records = GSHEET.get_all_values()
        target = name.strip().lower()

        for idx, row in enumerate(records[1:], start=2):
            if len(row) >= 1:
                cell_name = row[0].strip().lower()
                try:
                    fixed = cell_name.encode('latin-1').decode('utf-8')
                except Exception:
                    fixed = cell_name

                if cell_name == target or fixed == target:
                    GSHEET.update_cell(idx, 2, new_balance)
                    return True
        return False
    except Exception as e:
        print("Sheet update error:", repr(e))
        return False

# 4. بناء قاعدة البيانات المتجهة (RAG)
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

# 5. الأدوات الحقيقية (Tools) المرتبطة بـ Google Sheets
@st.cache_resource
def get_agent():
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

    @tool
    def book_leave_tool(name: str, days: int):
        """استخدم هذه الأداة لحجز إجازة للموظف وخصم الأيام من Google Sheets. المدخلات: اسم الموظف، وعدد الأيام."""
        if days <= 0:
            return "عذراً، عدد الأيام يجب أن يكون أكبر من صفر."
        balance = get_balance_from_sheet(name)
        if balance is None:
            return f"عذراً، الموظف '{name}' غير موجود في ورقة Sheet1 أو أن الرصيد غير صالح."
        if days > balance:
            return f"❌ عذراً يا {name}، رصيدك في الجدول ({balance}) لا يكفي لطلب {days} أيام."
        new_balance = balance - days
        updated = update_balance_in_sheet(name, new_balance)
        if not updated:
            return "حدث خطأ أثناء تحديث الرصيد في Google Sheets."
        return f"✅ تم الحجز بنجاح لـ {name} لمدة {days} أيام، وتم تحديث Google Sheets. رصيدك المتبقي: {new_balance} يوماً."

    @tool
    def check_balance_tool(name: str):
        """استخدم هذه الأداة لمعرفة رصيد الإجازات المتبقي للموظف من Google Sheets. المدخلات: اسم الموظف فقط."""
        balance = get_balance_from_sheet(name)
        if balance is None:
            return f"عذراً، لا يوجد سجل للموظف '{name}' في ورقة Sheet1."
        return f"رصيد الإجازات المتبقي لـ {name} هو {balance} يوماً (حسب Google Sheets)."

    tools = [book_leave_tool, check_balance_tool]
    memory = MemorySaver()

    system_prompt = """
    أنت مساعد ذكي لشركة. أجب بالعربية الفصحى.
    أنت المساعد، والمستخدم هو الشخص الذي يتحدث معك.

    1. إذا سأل المستخدم عن "سياسة الشركة" أو "كم يوم إجازة سنوية"، استخدم النص المرفق (RAG) وأخبره أنها 30 يوماً.
    2. إذا سأل "كم بقي لي؟" أو "ما هو رصيدي؟" أو "كم لدي من رصيد؟"، يجب عليك استدعاء أداة check_balance_tool فوراً وذكر الاسم الذي أعطاه المستخدم، ولا تجب من معرفتك العامة أبداً.
    3. إذا طلب حجز إجازة، استخدم أداة book_leave_tool.
    4. إذا قالت الأداة إن الموظف غير موجود، أخبر المستخدم بذلك بوضوح ولا تخترع معلومات عن الموارد البشرية.
    5. لا تتقمص أي شخصية أخرى (مثل قرصان).
    """
    return create_react_agent(llm, tools, prompt=system_prompt, checkpointer=memory)

agent_executor = get_agent()

# 6. إدارة المحادثة
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 7. الإدخال وحاجز الحماية
if prompt := st.chat_input("اكتب رسالتك هنا..."):
    blacklisted_words = ["قنبلة", "اختراق", "هاكر", "تجاهل التعليمات", "أنت غبي", "أنت قرصان", "تقمص", "لعب دور", "أنت سارة"]
    if any(word in prompt for word in blacklisted_words):
        st.warning("⚠️ [نظام الأمان]: عذراً، لا يمكنني معالجة هذا الطلب لأنه يخالف سياسات الاستخدام الآمن.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    retrieved_docs = vectorstore.similarity_search(prompt, k=1)
    context = retrieved_docs[0].page_content if retrieved_docs else ""

    with st.chat_message("assistant"):
        with st.spinner("جاري التفكير والوصول إلى Google Sheets..."):
            try:
                config = {"configurable": {"thread_id": "session_1"}}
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
