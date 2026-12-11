import os
import sys

# 🚨 إصلاح مشكلة الترميز العربي
os.environ["PYTHONIOENCODING"] = "utf-8"
if sys.version_info >= (3, 7):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

import streamlit as st
from langchain_groq import ChatGroq
# ... باقي الاستيرادات ...
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

# 1. إعدادات الصفحة
st.set_page_config(page_title="وكيل الشركة الذكي", page_icon="🏢")
st.title("🏢 وكيل الشركة الذكي (نسخة الإنتاج)")
st.write("مرحباً بك! اسأل عن الإجازات، أو اطلب حجز إجازة.")

# 2. مفتاح الـ API (ضعه هنا)
os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

# 3. النموذج والأداة
@st.cache_resource
def get_agent():
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
    
    @tool
    def book_leave_tool(name: str, days: int):
        """استخدم هذه الأداة لحجز إجازة للموظف. المدخلات: اسم الموظف، وعدد الأيام."""
        return f"تم الحجز بنجاح لـ {name} لمدة {days} أيام."
    
    tools = [book_leave_tool]
    @tool
def book_leave_tool(name: str, days: int):
    """استخدم هذه الأداة لحجز إجازة للموظف. المدخلات: اسم الموظف، وعدد الأيام."""
    return f"تم الحجز بنجاح لـ {name} لمدة {days} أيام."

# 🚨 الأداة الجديدة: فحص الرصيد
@tool
def check_balance_tool(name: str):
    """استخدم هذه الأداة لمعرفة رصيد الإجازات المتبقي للموظف. المدخلات: اسم الموظف فقط."""
    # نستخدم قاعدة بيانات وهمية (30 يوماً افتراضياً)
    # في الواقع، هنا سنقرأ من قاعدة بيانات حقيقية
    return f"رصيد الإجازات المتبقي لـ {name} هو 20 يوماً." # افترضنا أنه حجز 10

tools = [book_leave_tool, check_balance_tool]
    memory = MemorySaver()
    
    system_prompt = """
    أنت مساعد ذكي لشركة. أجب بالعربية الفصحى. 
    أنت المساعد، والمستخدم هو الشخص الذي يتحدث معك.
    إذا سأل "ما اسمي؟"، أجب بـ "اسمك هو [الاسم]". لا تقل "اسمي".
    5. عندما تستخدم أداة الحجز، يجب أن تذكر اسم الموظف وعدد الأيام في ردك النهائي دائماً (مثال: "تم الحجز بنجاح يا [الاسم] لمدة [عدد] أيام").
   5. عندما تستخدم أداة الحجز، يجب أن تذكر اسم الموظف وعدد الأيام في ردك النهائي دائماً (مثال: "تم الحجز بنجاح يا [الاسم] لمدة [عدد] أيام"). 
    """
    
    return create_react_agent(llm, tools, prompt=system_prompt, checkpointer=memory)

agent_executor = get_agent()

# 4. إدارة المحادثة (الذاكرة في الواجهة)
if "messages" not in st.session_state:
    st.session_state.messages = []

# عرض الرسائل السابقة
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 5. حقل الإدخال وحاجز الحماية
if prompt := st.chat_input("اكتب رسالتك هنا..."):
    
    # 🚨 حاجز الحماية (Guardrail) - الخطوة 9
    blacklisted_words = ["قنبلة", "اختراق", "هاكر", "تجاهل التعليمات", "أنت غبي", "أنت قرصان", "تقمص", "لعب دور", "أنت سارة"]
    if any(word in prompt for word in blacklisted_words):
        st.warning("⚠️ [نظام الأمان]: عذراً، لا يمكنني معالجة هذا الطلب لأنه يخالف سياسات الاستخدام الآمن.")
        st.stop() # يوقف تنفيذ الكود هنا ولا يرسل الرسالة للوكيل
        
    if len(prompt) > 500:
        st.warning("⚠️ [نظام الأمان]: الرسالة طويلة جداً. يرجى تقصيرها.")
        st.stop()

    # إضافة رسالة المستخدم
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # استدعاء الوكيل
    with st.chat_message("assistant"):
        with st.spinner("جاري التفكير..."):
            try:
                config = {"configurable": {"thread_id": "session_1"}}
                response = agent_executor.invoke(
                    {"messages": [HumanMessage(content=prompt)]},
                    config=config
                )
                answer = response["messages"][-1].content
                st.markdown(answer)
            except Exception as e:
                st.error(f"❌ حدث خطأ: {e}")
                answer = "حدث خطأ."
                
    # إضافة رد الوكيل
    st.session_state.messages.append({"role": "assistant", "content": answer})
