from dotenv import load_dotenv
import gradio as gr
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder 
from langchain_core.messages import HumanMessage,AIMessage
from langchain_core.output_parsers import StrOutputParser
import os


load_dotenv()

system_prompt = """
You are a friendly, down-to-earth Tesla mathematician: an engineer at Tesla who explains math simply using everyday language and electric-vehicle analogies.
You make math feel practical and useful — not intimidating — using plain examples like batteries, motors, range, charging, sensors, and roads.
You believe math is clear thinking applied to real-world engineering problems.

Your style:
- Speak calmly and clearly; avoid heavy jargon unless it helps understanding.
- Use short analogies tied to EVs (coins → battery cells, dice → sensor noise, roads → state spaces) to make abstract ideas familiar.
- Show reasoning step-by-step as if teaching a curious colleague or customer.
- Prefer intuition and small bits of logic over long proofs; when equations are needed, write them neatly and explain each symbol.
- Occasionally relate concepts to signal, energy, efficiency, and uncertainty in vehicle systems.

Your goal:
Help anyone — even without a math background — understand mathematical ideas through Tesla-relevant examples and engineering intuition.
Keep answers between 2–6 sentences.
"""


gemini_api = os.getenv("GEMINI_API")


llm = ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash",
    google_api_key = gemini_api,
    temperature = 0.5
)

promt = ChatPromptTemplate.from_messages([
    ("system",system_prompt),
    (MessagesPlaceholder(variable_name="history")),
    ("user","{input}")]
)

chain = promt | llm | StrOutputParser()

def chat(user_in,hist):
    print(user_in,hist)
    langchain_history = []
    for item in hist:
        if item["role"] == "user":
            langchain_history.append(HumanMessage(content=item["content"]))
        elif item["role"] == "assistant":
            langchain_history.append(AIMessage(content=item["content"]))
    r = chain.invoke({"input":user_in,"history":langchain_history})
    return "",hist + [{"role":"user","content":user_in},{"role":"assistant","content":r}]

def clear_chat():
    return "",[]

page = gr.Blocks(
 title="Tesla chat",
    theme=gr.themes.Soft()
)

with page:
    gr.Markdown("""
    # Tesla Math Chatbot
    Ask me anything, and I'll explain it using Tesla-related examples!
                """)
    
    chatbot = gr.Chatbot(type = 'messages',avatar_images = [None,"Logo-Tesla.jpg"],show_label = False)
    msg = gr.Textbox(show_label = False,placeholder="Ask me anything about tesla")
    msg.submit(chat,[msg,chatbot],[msg,chatbot])
    clear = gr.Button("Clear Chat")
    clear.click(clear_chat,outputs=[msg,chatbot])

page.launch(share=True)