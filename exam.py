"""
法杖（LawStaff）- 最小完整可运行版
普通人自主诉讼的 AI 军师

真实调用：
- OpenAI/DeepSeek 大模型
- Tavily 联网搜索（法律条文检索）
- LangGraph 工作流编排
- SQLite 检查点持久化

使用前：
export OPENAI_API_KEY="sk-xxx"
export TAVILY_API_KEY="tvly-xxx"  # 免费获取 https://tavily.com
"""

import os
import json
import sqlite3
from datetime import datetime
from typing import Annotated, Optional
from typing_extensions import TypedDict, Literal

from loguru import logger
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
# from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, BaseMessage
from langchain_core.tools import tool
from langchain_tavily import TavilySearch
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import llm as config_llm
# ============================================================
# 0. 环境检查
# ============================================================
if not os.getenv("DASHSCOPE_API_KEY"):
    logger.error("请设置 DASHSCOPE_API_KEY 环境变量")
    exit(1)

if not os.getenv("TAVILY_API_KEY"):
    logger.error("请设置 TAVILY_API_KEY 环境变量，免费获取: https://tavily.com")
    exit(1)

# ============================================================
# 1. 初始化大模型和工具
# ============================================================
tavily_tool = TavilySearch(max_results=3, search_depth="advanced")

@tool
def search_law(query: str) -> str:
    """搜索中国法律法规和判例。用于查找具体法条内容和相似案例。"""
    full_query = f"中国法律 {query} 民法典 判例 site:gov.cn OR site:court.gov.cn"
    # 使用字典参数调用TavilySearch
    response = tavily_tool.invoke({"query": full_query})

    # 处理TavilySearch返回的结果
    formatted = []
    if isinstance(response, dict) and "results" in response:
        results = response["results"]
    elif isinstance(response, list):
        results = response
    else:
        # 如果返回的是字符串或其他格式，直接返回
        return str(response)
    for i, r in enumerate(results):
        formatted.append(
            f"结果{i+1}:\n标题: {r.get('content', '')[:300]}\n来源: {r.get('url', 'N/A')}"
        )
    return "\n---\n".join(formatted) if formatted else "未找到相关法律信息"

tools = [search_law]
llm = config_llm.bind_tools(tools)

# ============================================================
# 2. 状态定义
# ============================================================
class CaseState(TypedDict):
    """案件处理全局状态"""
    messages: Annotated[list[BaseMessage], add_messages]

    # 用户信息
    user_name: str

    # 案件事实
    user_statement: str          # 用户原始陈述
    structured_facts: Optional[str]  # AI梳理的事实
    missing_facts: Optional[str]     # 缺失的关键信息
    follow_up_questions: Optional[list]  # 追问列表

    # 法律分析
    case_type: Optional[str]         # 民事/刑事/行政
    dispute_type: Optional[str]      # 合同/侵权/婚姻等
    legal_basis: Optional[str]       # 适用法条
    similar_cases: Optional[str]     # 相似判例
    rights_analysis: Optional[str]   # 权利分析（人话版）

    # 证据
    evidence_list: Optional[str]     # 所需证据清单
    evidence_strength: Optional[str] # 证据力评估
    evidence_gaps: Optional[str]     # 证据缺口

    # 诉讼策略
    claim_design: Optional[str]      # 诉讼请求设计
    risk_points: Optional[str]       # 风险点
    winning_probability: Optional[str] # 胜诉可能性

    # 法律文书
    complaint_draft: Optional[str]   # 起诉状草稿
    evidence_catalog: Optional[str]  # 证据目录

    # 庭审模拟
    simulation_qa: Optional[list]    # 模拟问答记录
    trial_cards: Optional[str]       # 庭审发言卡片

    # 流程控制
    current_stage: str
    user_confirmed: bool
    need_more_info: bool

    # 最终产出
    final_package: Optional[str]     # 完整的出庭材料包


# ============================================================
# 3. 节点函数（AI 参与的核心环节）
# ============================================================

def intake_statement(state: CaseState) -> dict:
    """
    节点1：接收用户陈述，AI 梳理事实并追问
    """
    logger.info("\n" + "="*60)
    logger.info("【阶段1】案情接收与事实梳理")
    logger.info("="*60)

    user_input = state["user_statement"]

    prompt = f"""
你是一位资深法律专家，正在帮助一位没有法律背景的普通人分析他的案件。

用户的原始陈述：
"{user_input}"

请完成以下任务：
1. 用"谁、什么时候、做了什么、结果如何"的框架，梳理出清晰的事件时间线
2. 识别出对法律判断至关重要的信息缺口
3. 生成3-5个追问，帮助用户补充关键信息
4. 初步判断这可能属于什么类型的法律纠纷（民事/刑事/行政，具体类型如合同纠纷、侵权纠纷等）

请以 JSON 格式返回：
{{
  "structured_facts": "结构化的时间线",
  "missing_facts": "缺失的关键信息",
  "follow_up_questions": ["追问1", "追问2", ...],
  "case_type": "民事",
  "dispute_type": "合同纠纷",
  "preliminary_analysis": "初步法律分析"
}}
"""

    response = llm.invoke([HumanMessage(content=prompt)])

    try:
        content = response.content
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]
        result = json.loads(content)
    except:
        result = {
            "structured_facts": response.content,
            "missing_facts": "未能解析",
            "follow_up_questions": ["请详细描述事件经过"],
            "case_type": "民事",
            "dispute_type": "待确定",
            "preliminary_analysis": response.content
        }

    logger.info(f"✅ 识别案件类型: {result.get('case_type')} - {result.get('dispute_type')}")

    return {
        "structured_facts": result.get("structured_facts", ""),
        "missing_facts": result.get("missing_facts", ""),
        "follow_up_questions": result.get("follow_up_questions", []),
        "case_type": result.get("case_type", "民事"),
        "dispute_type": result.get("dispute_type", "待确定"),
        "current_stage": "事实梳理完成",
        "messages": [
            AIMessage(content=f"我已梳理了你的事实。\n\n📋 案件类型：{result.get('case_type')} - {result.get('dispute_type')}\n\n📌 你的时间线：\n{result.get('structured_facts', '')}\n\n⚠️ 还需了解：\n{result.get('missing_facts', '')}\n\n请回答以下问题：\n" + "\n".join([f"{i+1}. {q}" for i, q in enumerate(result.get('follow_up_questions', []))]))
        ]
    }


def legal_analysis(state: CaseState) -> dict:
    """
    节点2：法律检索与权利分析
    调用 search_law 工具搜索真实法律条文
    """
    logger.info("\n" + "="*60)
    logger.info("【阶段2】法律检索与权利分析")
    logger.info("="*60)

    facts = state.get("structured_facts", "")
    case_type = state.get("case_type", "民事")
    dispute_type = state.get("dispute_type", "")

    # 真实调用搜索工具查找法律条文
    search_query = f"{dispute_type} {case_type} 法律规定 构成要件 民法典"
    law_search_result = search_law.invoke(search_query)

    # 用 LLM 整合分析
    prompt = f"""
作为法律专家，基于以下信息分析用户的法律权利。

案件事实：
{facts}

案件类型：{case_type} - {dispute_type}

法律搜索结果：
{law_search_result[:2000]}

请以普通人能看懂的通俗语言（不是法律术语）回答：
1. 这种情况在法律上叫什么（定性）
2. 用户有什么权利（依据哪个法条）
3. 用户有权要求对方做什么或赔什么
4. 相似的案件法院一般怎么判
5. 这个案件的胜诉可能性（低/中/高），为什么

请以 JSON 格式返回：
{{
  "legal_qualification": "法律定性（人话版）",
  "rights_analysis": "权利分析（人话版）",
  "applicable_law": "适用法条",
  "similar_cases_summary": "相似判例摘要",
  "winning_probability": "中",
  "probability_reason": "胜诉可能性分析",
  "key_factors": ["关键因素1", "关键因素2"]
}}
"""

    response = llm.invoke([HumanMessage(content=prompt)])

    try:
        content = response.content
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]
        result = json.loads(content)
    except:
        result = {
            "legal_qualification": response.content,
            "rights_analysis": response.content,
            "applicable_law": "见详细分析",
            "similar_cases_summary": "见详细分析",
            "winning_probability": "待评估",
            "probability_reason": response.content,
            "key_factors": ["证据充分性", "法律适用"]
        }

    logger.info(f"✅ 胜诉可能性: {result.get('winning_probability', '待评估')}")

    return {
        "legal_basis": result.get("applicable_law", ""),
        "rights_analysis": result.get("rights_analysis", ""),
        "similar_cases": result.get("similar_cases_summary", ""),
        "winning_probability": result.get("winning_probability", "待评估"),
        "current_stage": "法律分析完成",
        "messages": [
            AIMessage(content=f"法律分析完成。\n\n⚖️ 法律定性：\n{result.get('legal_qualification', '')}\n\n📜 你的权利：\n{result.get('rights_analysis', '')}\n\n📊 胜诉可能性：{result.get('winning_probability', '待评估')}\n原因：{result.get('probability_reason', '')}\n\n🔑 关键因素：\n" + "\n".join([f"  • {f}" for f in result.get('key_factors', [])]))
        ]
    }


def evidence_analysis(state: CaseState) -> dict:
    """
    节点3：证据体系建构
    """
    logger.info("\n" + "="*60)
    logger.info("【阶段3】证据体系建构")
    logger.info("="*60)

    facts = state.get("structured_facts", "")
    rights = state.get("rights_analysis", "")

    prompt = f"""
你是一位证据法专家。基于以下信息，帮助用户建构建证据体系。

案件事实：
{facts}

法律权利分析：
{rights}

请完成以下分析：
1. 列出要证明这些事实所需的全部证据
2. 每份证据的证明力评估（强/中/弱）和理由
3. 识别证据链的薄弱环节
4. 给出补充证据的具体建议（去哪里取、怎么取）
5. 按证明目的对证据进行分组（如：第一组证明合同关系，第二组证明对方违约）

请以 JSON 格式返回：
{{
  "evidence_checklist": [
    {{"name": "证据名称", "type": "书证/电子数据/证人证言", "strength": "强", "purpose": "证明目的", "how_to_get": "获取方式"}}
  ],
  "weak_points": ["薄弱点1", "薄弱点2"],
  "evidence_groups": [
    {{"group_name": "第一组：证明xxx", "evidences": ["证据1", "证据2"], "purpose": "证明目的"}}
  ],
  "urgent_actions": ["紧急建议1", "紧急建议2"]
}}
"""

    response = llm.invoke([HumanMessage(content=prompt)])

    try:
        content = response.content
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]
        result = json.loads(content)
    except:
        result = {
            "evidence_checklist": [],
            "weak_points": ["证据不足以支撑全部主张"],
            "evidence_groups": [],
            "urgent_actions": ["建议收集所有书面和电子记录"]
        }

    # 格式化证据清单输出
    checklist_str = "\n".join([
        f"  • {e['name']} [{e.get('strength', '?')}] - {e.get('purpose', '')} | 获取方式：{e.get('how_to_get', '')}"
        for e in result.get("evidence_checklist", [])
    ])

    weak_points_str = "\n".join([f"  ⚠️ {w}" for w in result.get("weak_points", [])])
    urgent_str = "\n".join([f"  🔴 {a}" for a in result.get("urgent_actions", [])])

    return {
        "evidence_list": checklist_str,
        "evidence_strength": weak_points_str,
        "evidence_gaps": urgent_str,
        "current_stage": "证据分析完成",
        "messages": [
            AIMessage(content=f"证据体系分析完成。\n\n📋 证据清单：\n{checklist_str}\n\n⚠️ 薄弱环节：\n{weak_points_str}\n\n🚨 紧急行动：\n{urgent_str}")
        ]
    }


def generate_complaint(state: CaseState) -> dict:
    """
    节点4：生成起诉状草稿
    """
    logger.info("\n" + "="*60)
    logger.info("【阶段4】起诉状生成")
    logger.info("="*60)

    facts = state.get("structured_facts", "")
    rights = state.get("rights_analysis", "")
    evidence = state.get("evidence_list", "")
    user_name = state.get("user_name", "当事人")

    prompt = f"""
你是一位法律文书撰写专家。请根据以下信息起草一份《民事起诉状》。

注意：
- 必须使用中国法院标准格式
- 事实陈述必须来源于给定的信息，不得虚构
- 每项诉讼请求都要有对应的法律依据
- 语言专业但不晦涩

当事人姓名：{user_name}

案件事实：
{facts}

权利分析：
{rights}

可用证据：
{evidence}

请以 JSON 返回：
{{
  "court": "建议管辖法院（哪个区/县法院）",
  "plaintiff_info": "原告信息模板",
  "claims": ["诉讼请求1", "诉讼请求2"],
  "facts_and_reasons": "事实与理由全文",
  "evidence_attachment": "附件：证据目录概要"
}}
"""

    response = llm.invoke([HumanMessage(content=prompt)])

    try:
        content = response.content
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]
        result = json.loads(content)
    except:
        result = {
            "court": "请根据被告住所地或合同履行地确定",
            "plaintiff_info": user_name,
            "claims": ["请根据权利分析确定"],
            "facts_and_reasons": response.content,
            "evidence_attachment": "见证据清单"
        }

    # 组装完整起诉状
    complaint = f"""
================================================================================
                              民 事 起 诉 状
================================================================================

原告：{user_name}
      （此处填真实姓名、性别、出生日期、身份证号、住址、联系电话）

被告：（此处填对方信息）

-------------------------------------------------------------------------------
一、诉讼请求
-------------------------------------------------------------------------------
"""
    for i, claim in enumerate(result.get("claims", []), 1):
        complaint += f"\n{i}. {claim}\n"

    complaint += f"""
-------------------------------------------------------------------------------
二、事实与理由
-------------------------------------------------------------------------------

{result.get('facts_and_reasons', '')}

-------------------------------------------------------------------------------
此致
{result.get('court', '有管辖权的人民法院')}

                                                      具状人：{user_name}
                                                      日期：{datetime.now().strftime('%Y年%m月%d日')}

-------------------------------------------------------------------------------
附：
1. 本诉状副本____份
2. 证据目录及证据材料____份
================================================================================
"""

    logger.info("✅ 起诉状草稿生成完毕")

    return {
        "complaint_draft": complaint,
        "current_stage": "起诉状已生成",
        "messages": [
            AIMessage(content=f"起诉状草稿已生成。\n\n📄 管辖法院建议：{result.get('court', '待确定')}\n\n🔍 诉讼请求已设计，请仔细核对每一项。\n\n⚠️ 请确认：事实描述是否准确？诉讼请求是否是你想要的？")
        ]
    }


def trial_simulation(state: CaseState) -> dict:
    """
    节点5：庭审模拟（AI扮演对方律师和法官）
    """
    logger.info("\n" + "="*60)
    logger.info("【阶段5】庭审模拟")
    logger.info("="*60)

    facts = state.get("structured_facts", "")
    evidence = state.get("evidence_list", "")
    complaint = state.get("complaint_draft", "")

    prompt = f"""
你是一位庭审教练。基于以下案件信息，为即将自己出庭的当事人做模拟训练。

案件事实：{facts[:1000]}
证据情况：{evidence[:500]}
诉讼主张：{complaint[:500]}

请完成以下内容：

1. 模拟对方律师可能提出的3个最尖锐的质问
2. 模拟法官可能追问的2个核心问题
3. 对每个问题，给出推荐的回应话术（通俗、真实、有力）
4. 列出当事人在法庭上绝对不能说的5句话

请以 JSON 返回：
{{
  "opponent_questions": [
    {{"q": "对方的质问", "suggested_answer": "推荐回应", "tip": "技巧提示"}}
  ],
  "judge_questions": [
    {{"q": "法官可能的问题", "suggested_answer": "推荐回应", "tip": "技巧提示"}}
  ],
  "never_say": ["绝对不能说1", "绝对不能说2"],
  "courtroom_etiquette": ["法庭礼仪提醒1", "法庭礼仪提醒2"],
  "opening_statement_template": "开庭陈述模板（3句话）",
  "closing_statement_template": "最后陈述模板（2句话）"
}}
"""

    response = llm.invoke([HumanMessage(content=prompt)])

    try:
        content = response.content
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]
        result = json.loads(content)
    except:
        result = {
            "opponent_questions": [],
            "judge_questions": [],
            "never_say": ["不要说与案件无关的事", "不要情绪化表达", "不要承认不确定的事"],
            "courtroom_etiquette": ["准时到庭", "发言前说'审判长'"],
            "opening_statement_template": "我是本案当事人，我的主张是...",
            "closing_statement_template": "综上所述，请求法院支持我的诉讼请求。"
        }

    # 格式化为庭审卡片
    cards = f"""
╔══════════════════════════════════════════════════════════════╗
║                    庭 审 自 助 卡 片                         ║
╠══════════════════════════════════════════════════════════════╣
║ 【开庭陈述】                                                  ║
║ {result.get('opening_statement_template', '')[:80]}           ║
╠══════════════════════════════════════════════════════════════╣
║ 【对方可能的攻击 - 你的回应】                                  ║
"""
    for item in result.get("opponent_questions", []):
        cards += f"║ 问：{item.get('q', '')[:70]}\n"
        cards += f"║ 答：{item.get('suggested_answer', '')[:70]}\n"
        cards += f"║ 💡：{item.get('tip', '')[:70]}\n║\n"

    cards += """╠══════════════════════════════════════════════════════════════╣
║ 【法官可能的追问】                                            ║
"""
    for item in result.get("judge_questions", []):
        cards += f"║ 问：{item.get('q', '')[:70]}\n"
        cards += f"║ 答：{item.get('suggested_answer', '')[:70]}\n║\n"

    cards += """╠══════════════════════════════════════════════════════════════╣
║ 【最后陈述】                                                  ║
"""
    cards += f"║ {result.get('closing_statement_template', '')[:80]}\n"

    cards += """╠══════════════════════════════════════════════════════════════╣
║ 【⚠️ 绝对不能说】                                             ║
"""
    for ns in result.get("never_say", []):
        cards += f"║  ❌ {ns[:70]}\n"

    cards += """╚══════════════════════════════════════════════════════════════╝
"""

    logger.info("✅ 庭审模拟完成，发言卡片已生成")

    return {
        "trial_cards": cards,
        "current_stage": "庭审模拟完成",
        "messages": [
            AIMessage(content=f"庭审模拟完成。\n\n你的庭审发言卡片已生成。\n\n{cards[:500]}...\n\n📋 这是一份可在庭审时打印携带的速查卡片。")
        ]
    }


def final_assembly(state: CaseState) -> dict:
    """
    节点6：最终材料组装
    """
    logger.info("\n" + "="*60)
    logger.info("【阶段6】出庭材料包组装")
    logger.info("="*60)

    package = f"""
═══════════════════════════════════════════════════════════════
              法杖（LawStaff）- 出庭材料包
              生成日期：{datetime.now().strftime('%Y年%m月%d日')}
═══════════════════════════════════════════════════════════════

【一、案件概述】
{state.get('structured_facts', '')[:500]}

【二、法律依据】
{state.get('legal_basis', '')[:500]}

【三、你的权利】
{state.get('rights_analysis', '')[:500]}

【四、证据清单】
{state.get('evidence_list', '')[:500]}

【五、胜诉可能性评估】
{state.get('winning_probability', '待评估')}

【六、起诉状草稿】
{state.get('complaint_draft', '')[:1000]}

【七、庭审发言卡片】
{state.get('trial_cards', '')[:1000]}

═══════════════════════════════════════════════════════════════
⚠️ 重要提示：
1. 本材料由AI生成，仅供诉讼准备参考
2. 所有文书和材料最终由您本人确认和签署
3. AI不代替律师，但帮助您自己做自己的律师
═══════════════════════════════════════════════════════════════
"""

    report_path = f"lawstaff_package_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(package)

    logger.info(f"✅ 材料包已保存: {report_path}")

    return {
        "final_package": package,
        "current_stage": "完成",
        "messages": [
            AIMessage(content=f"✅ 您的出庭材料包已生成！\n\n📁 文件位置: {report_path}\n\n📋 包含：\n  • 案件事实梳理\n  • 法律权利分析\n  • 证据清单\n  • 起诉状草稿\n  • 庭审发言卡片\n\n⚠️ 提交法院前，请仔细核对所有信息是否准确。")
        ]
    }


# ============================================================
# 4. 构建 LangGraph 图
# ============================================================
def build_lawstaff_graph():
    builder = StateGraph(CaseState)

    builder.add_node("intake", intake_statement)
    builder.add_node("legal_analysis", legal_analysis)
    builder.add_node("evidence", evidence_analysis)
    builder.add_node("complaint", generate_complaint)
    builder.add_node("simulation", trial_simulation)
    builder.add_node("final", final_assembly)

    builder.set_entry_point("intake")

    builder.add_edge("intake", "legal_analysis")
    builder.add_edge("legal_analysis", "evidence")
    builder.add_edge("evidence", "complaint")
    builder.add_edge("complaint", "simulation")
    builder.add_edge("simulation", "final")
    builder.add_edge("final", END)

    # conn = sqlite3.connect("lawstaff_checkpoints.db", check_same_thread=False)
    # checkpointer = SqliteSaver(conn)
    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)


# ============================================================
# 5. 运行
# ============================================================
if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════╗
║          法杖（LawStaff）v1.0                        ║
║          让每一个人都能自己打官司                    ║
╚══════════════════════════════════════════════════════╝
    """)

    graph = build_lawstaff_graph()

    # 示例案件
    user_case = "去年我跟老张合伙开了个餐饮店，我出了20万他出了10万，没有签书面的合伙协议。今年3月开始老张就不管店里的事了，微信上跟我说'以后别找我了'。现在店亏了15万，老张找我要他那10万，还说我欠他的。我明明出了更多钱，店也是一起开的，凭什么我要退他钱？"

    print(f"\n📝 案情陈述：\n{user_case}\n")
    print("="*60)

    config = {"configurable": {"thread_id": "case_001"}}

    result = graph.invoke(
        {
            "messages": [HumanMessage(content=user_case)],
            "user_name": "张三",
            "user_statement": user_case,
            "current_stage": "开始",
            "user_confirmed": False,
            "need_more_info": False
        },
        config
    )

    # 打印结果
    print("\n" + "="*60)
    print("  出庭材料包已生成")
    print("="*60)

    if result.get("final_package"):
        print("\n关键产出：")
        print(f"  • 案件类型: {result.get('case_type', 'N/A')} - {result.get('dispute_type', 'N/A')}")
        print(f"  • 胜诉可能性: {result.get('winning_probability', 'N/A')}")
        print(f"  • 证据清单: {'已生成' if result.get('evidence_list') else 'N/A'}")
        print(f"  • 起诉状: {'已生成' if result.get('complaint_draft') else 'N/A'}")
        print(f"  • 庭审卡片: {'已生成' if result.get('trial_cards') else 'N/A'}")