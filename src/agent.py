import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from langgraph.graph import StateGraph, END,START
from langchain_openai import ChatOpenAI
from typing import List,TypedDict
from prompt import INTENT_CLASIFYY
from utils import calculate_perplexity
import json


class IntentAgent:
    # ==========================================
    # 定义状态 (State)
    # ==========================================
    class AgentState(TypedDict):
        # messages 存储对话历史，add_messages 表示追加模式
        input: str
        categories: List[str]
        predict_intent: str
        ground_truth_intent: str
        perplexity: float

    def __init__(self, model_id: str):
        print("正在加载模型，请稍候...")
        # --- 在这里定义共享状态参数 ---
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        self.llm = ChatOpenAI(
            model="Qwen/Qwen3-32B",
            openai_api_key="ms-9fd12a0c-55ab-4382-8893-72ce2f48605a",
            base_url="https://api-inference.modelscope.cn/v1",
            max_tokens=8192,
            timeout=600,
            temperature=0,
            model_kwargs={
                "extra_body": {
                    "enable_thinking": False,
                    # "thinking_budget": 4096
                }
            },
            max_retries=2
        )

        print("模型加载完成")

    # --- 节点函数定义为类的方法 ---
    #困惑度计算节点
    async def calculate_perplexities(self,state: AgentState):
        perplexity=calculate_perplexity(self.model,self.tokenizer,state["input"])
        print("perplexity:",perplexity)
        return {"perplexity":perplexity}


    #意图分类节点
    async def classifier_node(self,state: AgentState):
        messages = state["input"]
        prompt = INTENT_CLASIFYY.format(categories=state['categories'], user_input=messages)
        # 调用模型进行分类
        result = await self.llm.ainvoke(prompt)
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

    def build_graph(self):
        # ==========================================
        # 构建图 (Graph Construction)
        # ==========================================
        workflow = StateGraph(self.AgentState)

        # 添加节点
        workflow.add_node("perplexity", self.calculate_perplexities)
        workflow.add_node("classifier", self.classifier_node)

        # 设置入口点
        workflow.add_edge(START, "perplexity")
        workflow.add_edge("perplexity", "classifier")
        workflow.add_edge("classifier", END)

        # 编译图
        app = workflow.compile()

        return app