"""
主Agent：在流程的每个路口等待人民的指令

职责：
1. 检查当前进度
2. 询问人民下一步想做什么
3. 根据人民的回答，路由到对应节点

不做的事：
- 不替人民做决定
- 不隐藏选项
- 不催促
"""

from loguru import logger
from langchain_core.messages import HumanMessage, AIMessage


# import os
# import sys
# sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import llm
from state import CaseState

def master_agent(state: CaseState) -> dict:
    """
    在每个阶段完成后被调用。
    告诉人民现在走到了哪里，可以做什么，然后等他决定。
    """
    
    current_stage = state.get("current_stage", "")
    last_message = state["messages"][-1].content if state.get("messages") else ""
    
    # 根据当前进度，列出可用选项
    options = get_available_options(state)
    
    # 用大模型理解人民意图
    intent = classify_intent(last_message, current_stage, options)
    
    # 找到对应的下一个节点
    next_node = intent_to_node(intent, state)
    
    logger.info(f"🧭 主Agent：当前={current_stage}，意图={intent}，下一节点={next_node}")
    
    return {
        "route": next_node,
        "current_stage": f"主Agent路由：{current_stage} → {next_node}",
        "messages": [AIMessage(content=generate_response(intent, options))]
    }


def get_available_options(state: CaseState) -> dict:
    """
    根据当前进度，返回人民可以做的所有事情。
    
    越往后走，选项越多（因为可以回退到之前的阶段）。
    """
    has_facts = bool(state.get("structured_facts"))
    has_rights = bool(state.get("rights_analysis"))
    has_evidence = bool(state.get("evidence_list"))
    has_complaint = bool(state.get("complaint_draft"))
    has_simulation = bool(state.get("trial_cards"))
    has_package = bool(state.get("final_package"))
    
    # 基础选项：总是可以暂停或放弃
    options = {
        "pause": "暂停，保存进度，以后再来",
        "give_up": "我不想继续了"
    }
    
    # 按进度添加选项
    if not has_facts:
        options["continue_intake"] = "继续说我的事（推荐）"
    
    if has_facts and not has_rights:
        options["continue_legal"] = "帮我查查法律上怎么说（推荐）"
    
    if has_rights and not has_evidence:
        options["continue_evidence"] = "帮我分析需要哪些证据（推荐）"
    
    if has_evidence and not has_complaint:
        options["continue_complaint"] = "帮我写起诉状（推荐）"
    
    if has_complaint and not has_simulation:
        options["continue_simulation"] = "模拟一下法庭上怎么说（推荐）"
    
    if has_simulation and not has_package:
        options["continue_pack"] = "帮我把所有材料打包（推荐）"
    
    # 回退选项：已完成的事情可以回去改
    if has_facts:
        options["modify_facts"] = "我想补充或修改之前说的事情"
    if has_rights:
        options["ask_law"] = "我想问个法律问题"
    if has_complaint:
        options["modify_complaint"] = "起诉状需要改一改"
    if has_simulation:
        options["practice_again"] = "再练一次庭审"
    
    return options


def classify_intent(last_message: str, current_stage: str, options: dict) -> str:
    """用大模型理解人民想做什么"""
    
    option_list = "\n".join([f"- {k}: {v}" for k, v in options.items()])
    
    prompt = f"""
用户刚完成了：{current_stage}
用户说："{last_message}"

可用的选项：
{option_list}

请判断用户想做什么，只返回选项代码（如 continue_legal、ask_law、pause 等）。
如果用户说的话模糊不清，返回最合理的默认选项。
"""
    
    response = llm.invoke([HumanMessage(content=prompt)])
    intent = response.content.strip()
    
    # 确保返回的 intent 在可用选项中
    if intent not in options:
        # 找推荐项（包含"推荐"的）
        for k, v in options.items():
            if "推荐" in v:
                return k
        return "pause"
    
    return intent


def intent_to_node(intent: str, state: CaseState) -> str:
    """将意图转为实际的节点名"""
    
    mapping = {
        "continue_intake": "intake",
        "continue_legal": "legal_analysis",
        "continue_evidence": "evidence_analysis",
        "continue_complaint": "complaint",
        "continue_simulation": "simulation",
        "continue_pack": "final_pack",
        "modify_facts": "intake",
        "ask_law": "legal_analysis",
        "modify_complaint": "complaint",
        "practice_again": "simulation",
        "pause": "save_and_exit",
        "give_up": "archive"
    }
    
    return mapping.get(intent, "save_and_exit")


def generate_response(intent: str, options: dict) -> str:
    """生成给人民看的友好回应"""
    
    responses = {
        "continue_intake": "好的，请继续说，我在听。",
        "continue_legal": "好的，我来帮你查相关法律。",
        "continue_evidence": "好，我们来梳理你需要哪些证据。",
        "continue_complaint": "没问题，我帮你起草起诉状。",
        "continue_simulation": "好，我们来模拟一下庭审。我来扮演对方律师和法官。",
        "continue_pack": "好的，我把所有材料打包给你。",
        "modify_facts": "好的，请补充或修改你刚才说的。",
        "ask_law": "好的，你想问什么法律问题？",
        "modify_complaint": "好的，告诉我哪里需要改。",
        "practice_again": "好的，再来一次。准备接招。",
        "pause": f"进度已保存。你随时可以回来继续。",
        "give_up": "完全理解。你的案件信息已保存，以后想继续随时可以回来。"
    }
    
    return responses.get(intent, "请告诉我你想做什么。")