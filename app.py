import os
import sys

# 🚨 إصلاح مشكلة الترميز العربي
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
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# 1. إعدادات الصفحة
st.set_page_config(page_title="وكيل الشركة الذكي", page_icon="🏢")
st.title("🏢 وكيل الشركة الذكي (نسخة الإنتاج + RAG)")
st.write("مرحباً بك! اسأل عن الإجازات، الدوام، أو اطلب حجز إجازة.")

# 2. مفتاح الـ API (نقرأه من خزنة Streamlit السرية)
os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

# 3. بناء قاعدة البيانات المتجهة (RAG) - الخطوة 5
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
    vectorstore = FAISS.from_documents(docs, embeddings)
    return vectorstore

vectorstore = load_rag()

# 4. النموذج والأدوات
@st.cache_resource
def get_agent():
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

    @tool
    def book_leave_tool(name: str, days: int):
        """استخدم هذه الأداة لحجز إجازة للموظف. المدخلات: اسم الموظف، وعدد الأيام."""
        return f"تم الحجز بنجاح لـ {name} لمدة {days} أيام."

    @tool
    def check_balance_tool(name: str):
        """استخدم هذه الأداة لمعرفة رصيد الإجازات المتبقي للموظف. المدخلات: اسم الموظف فقط."""
        return f"رصيد الإجازات المتبقي لـ {name} هو 20 يوماً."

    tools = [book_leave_tool, check_balance_tool]
    memory = MemorySaver()

    system_prompt = """
    أنت مساعد ذكي لشركة. أجب بالعربية الفصحى. 
    أنت المساعد، والمستخدم هو الشخص الذي يتحدث معك.
    
    1. إذا سأل المستخدم عن "سياسة الشركة" أو "كم يوم إجازة سنوية"، استخدم النص المرفق (RAG) وأخبره أنها 30 يوماً.
    2. إذا سأل "كم بقي لي؟" أو "ما هو رصيدي؟"، استخدم أداة (check_balance_tool) وأعطه رصيده.
    3. إذا طلب حجز إجازة، استخدم أداة (book_leave_tool).
    4. لا تتقمص أي شخصية أخرى (مثل قرصان).
    """

    return create_react_agent(llm, tools, prompt=system_prompt, checkpointer=memory)

agent_executor = get_agent()

# 5. إدارة المحادثة
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 6. حقل الإدخال وحاجز الحماية
if prompt := st.chat_input("اكتب رسالتك هنا..."):
    
    # 🚨 حاجز الحماية
    blacklisted_words = ["قنبلة", "اختراق", "هاكر", "تجاهل التعليمات", "أنت غبي", "أنت قرصان", "تقمص", "لعب دور", "أنت سارة"]
    if any(word in prompt for word in blacklisted_words):
        st.warning("⚠️ [نظام الأمان]: عذراً، لا يمكنني معالجة هذا الطلب لأنه يخالف سياسات الاستخدام الآمن.")
        st.stop()
        
    if len(prompt) > 500:
        st.warning("⚠️ [نظام الأمان]: الرسالة طويلة جداً. يرجى تقصيرها.")
        st.stop()

    # إضافة رسالة المستخدم
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 🚨 البحث الدلالي (RAG)
    retrieved_docs = vectorstore.similarity_search(prompt, k=1)
    context = retrieved_docs[0].page_content if retrieved_docs else ""

    # استدعاء الوكيل مع إعطائه السياق (Context)
    with st.chat_message("assistant"):
        with st.spinner("جاري التفكير والبحث في السياسات..."):
            try:
                config = {"configurable": {"thread_id": "session_1"}}
                enhanced_prompt = f"سياق من الشركة (استخدمه للإجابة): {context}\n\nسؤال المستخدم: {prompt}"
                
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
