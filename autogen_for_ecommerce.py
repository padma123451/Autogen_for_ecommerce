import os
import asyncio
from typing_extensions import Annotated
import chromadb
import autogen

# =========================
# 1. Environment & LLM Config
# =========================
os.environ["AUTOGEN_USE_DOCKER"] = "False"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")  # Set this in your system

config_list = [
    {
        "model": "gpt-4o",
        "api_key": OPENAI_API_KEY,
    }
]

llm_config = {
    "config_list": config_list,
    "temperature": 0.0,
}

# =========================
# 2. Vector Database Setup
# =========================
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

# =========================
# 3. Search Functions
# =========================
def search_products(query: str):
    return products_collection.query(query_texts=[query], n_results=2)

def search_orders(query: str):
    return orders_collection.query(query_texts=[query], n_results=2)

# =========================
# 4. Agents
# =========================
products_agent = autogen.AssistantAgent(
    name="ProductsAgent",
    system_message="You search product database and answer strictly from it.",
    llm_config=llm_config,
)

orders_agent = autogen.AssistantAgent(
    name="OrdersAgent",
    system_message="You search orders database and answer strictly from it.",
    llm_config=llm_config,
)

executor = autogen.UserProxyAgent(
    name="Executor",
    human_input_mode="NEVER",
    max_consecutive_auto_reply=3,
    code_execution_config=False,
)

# =========================
# 5. Tool Registration
# =========================
@products_agent.register_for_execution()
@executor.register_for_llm(description="Search product database")
async def product_search_tool(query: Annotated[str, "Product search query"]):
    return search_products(query)

@orders_agent.register_for_execution()
@executor.register_for_llm(description="Search orders database")
async def orders_search_tool(query: Annotated[str, "Order search query"]):
    return search_orders(query)

# =========================
# 6. Group Chat
# =========================
group_chat = autogen.GroupChat(
    agents=[products_agent, orders_agent, executor],
    messages=[],
    max_round=4,
)

manager = autogen.GroupChatManager(
    groupchat=group_chat,
    llm_config=llm_config
)

# =========================
# 7. Run RAG Query
# =========================
async def run_query(user_question: str):
    await executor.a_initiate_chat(
        recipient=manager,
        message=user_question
    )

# =========================
# 8. Main Entry
# =========================
if __name__ == "__main__":
    question1 = "What products do you have for dogs?"
    question2 = "What did the customer order in order 1234?"

    asyncio.run(run_query(question1))
    asyncio.run(run_query(question2))
