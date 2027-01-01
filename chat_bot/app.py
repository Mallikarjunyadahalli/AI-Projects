from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from prompts import prompt_message

user_message = input("Ask Anything.... ")
user_prompt = HumanMessage(user_message)

prompt = prompt_message(user_prompt=user_prompt)

llm = ChatGroq(model="openai/gpt-oss-20b")
response = llm.invoke(prompt)

print(response.content)