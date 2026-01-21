import os
import asyncio
import streamlit as st
from typing_extensions import Annotated
import chromadb
import autogen

# ======================
# Config
# ======================
os.environ["AUTOGEN_USE_DOCKER"] = "False"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

config_list = [{
    "model": "gpt-4o",
    "api_key": OPENAI_API_KEY
}]

llm_config = {
    "config_list": config_list,
    "temperature": 0.0
}

# ======================
# Vector DB
# ======================
chroma_client = chromadb.Client()
products_collection = chroma_client.create_collection(name="products")
orders_collection = chroma_client.create_collection(name="orders")

products_collection.add(
    documents=["Frisbee toy for dogs", "Stainless steel dog bowl"],
    ids=["p1", "p2"]
)

orders_collection.add(
    documents=["Order 1234: Frisbee", "Order 5678: Dog Bowl"],
    ids=["o1", "o2"]
)

def search_products(query):
    return products_collection.query(query_texts=[query], n_results=2)

def search_orders(query):
    return orders_collection.query(query_texts=[query], n_results=2)

# ======================
# Agents
# ======================
products_agent = autogen.AssistantAgent(
    name="ProductsAgent",
    system_message="You search product database and answer only from it.",
    llm_config=llm_config,
)

orders_agent = autogen.AssistantAgent(
    name="OrdersAgent",
    system_message="You search order database and answer only from it.",
    llm_config=llm_config,
)

executor = autogen.UserProxyAgent(
    name="Executor",
    human_input_mode="NEVER",
    max_consecutive_auto_reply=3,
    code_execution_config=False,
)

@products_agent.register_for_execution()
@executor.register_for_llm(description="Search products database")
async def product_tool(query: Annotated[str, "Search query"]):
    return search_products(query)

@orders_agent.register_for_execution()
@executor.register_for_llm(description="Search orders database")
async def orders_tool(query: Annotated[str, "Search query"]):
    return search_orders(query)

groupchat = autogen.GroupChat(
    agents=[products_agent, orders_agent, executor],
    messages=[],
    max_round=4
)

manager = autogen.GroupChatManager(groupchat=groupchat, llm_config=llm_config)

async def ask_question(question):
    await executor.a_initiate_chat(manager, message=question)
    return groupchat.messages[-1]["content"]

# ======================
# Streamlit UI
# ======================
st.set_page_config(page_title="Multi-Agent RAG System", layout="centered")
st.title("🔍 Multi-Agent RAG (AutoGen + ChromaDB)")
st.write("Ask questions about products and orders.")

user_query = st.text_input("Enter your question:")

if st.button("Ask"):
    with st.spinner("Agents are thinking..."):
        response = asyncio.run(ask_question(user_query))
    st.success("Answer:")
    st.write(response)
