import os
from typing import Literal, TypedDict, Annotated
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from prompt import INTENT_CLASIFYY
from utils import load_categories
from typing import List
from pathlib import Path
import json
import asyncio


# ==========================================
# 定义状态 (State)
# ==========================================
class AgentState(TypedDict):
    # messages 存储对话历史，add_messages 表示追加模式
    input: str
    categories:List[str]
    predict_intent: str
    ground_truth_intent: str



# ==========================================
# 初始化模型
# ==========================================
llm = ChatOpenAI(
    model="Qwen/Qwen3-32B",
    openai_api_key="ms-9fd12a0c-55ab-4382-8893-72ce2f48605a",
    base_url="https://api-inference.modelscope.cn/v1",
    max_tokens=8192,
    timeout=600,
    temperature=0,
    model_kwargs={
        "extra_body": {
            "enable_thinking": False,
        }
    },
    max_retries=2
)



# --- 核心节点：意图分类器 ---
async def classifier_node(state: AgentState):
    messages = state["input"]
    prompt=INTENT_CLASIFYY.format(categories=state['categories'],user_input=messages)
    # 调用模型进行分类
    result = await llm.ainvoke(prompt)
    raw_content = result.content
    try:
        clean_content = raw_content.strip()
        if clean_content.startswith("```json"):
            clean_content = clean_content[7:]
        if clean_content.endswith("```"):
            clean_content = clean_content[:-3]
        # 3. 解析为字典
        data = json.loads(clean_content)
        # 4. 提取意图类别
        intent = data.get("意图类别")
    except json.JSONDecodeError:
        print("解析失败，模型返回的不是合法的 JSON 格式")
    print(result)

    # 返回更新的状态：保存意图
    return {"predict_intent": intent}



# ==========================================
# 构建图 (Graph Construction)
# ==========================================
workflow = StateGraph(AgentState)

# 添加节点
workflow.add_node("classifier", classifier_node)

# 设置入口点
workflow.add_edge(START, "classifier")
workflow.add_edge("classifier", END)

# 编译图
app = workflow.compile()


# ==========================================
# 测试运行
# ==========================================
async def run_test(user_input: str):
    print(f"\n用户输入: {user_input}")
    target_path = Path(__file__).resolve().parent.parent / "dataset" / "banking_data" / "categories.json"
    with open(target_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    inputs = {"input": user_input,"categories":data}
    result=await app.ainvoke(inputs)
    print(result)


if __name__ == "__main__":
    asyncio.run(run_test("My card has not arrived yet."))