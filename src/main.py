from utils import load_categories
from agent import IntentAgent


async def classify_with_agent(user_text,dataset):
    agent=IntentAgent("qwen")
    categories=load_categories(dataset)
    inputs={"input":user_text,"categories":categories}
    app=agent.build_graph()
    result= await app.ainvoke(inputs)
    return result

user_text="My card has not arrived yet."
dataset="banking"
result=classify_with_agent(user_text,dataset)
print(result)