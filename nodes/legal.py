"""
阶段二：法律翻译与权利分析

负责：
1. 根据案情，搜索相关法律条文（调用 law_search 工具）
2. 将法律条文翻译成普通人能懂的话
3. 分析用户有什么权利、可以主张什么
4. 检索相似判例，评估胜诉可能性

核心原则：
- 不吓唬用户
- 不确定的事明确说"不确定"
- 用户问"我能赢吗"，给概率区间，不给虚假承诺
"""

import json
from loguru import logger
from langchain_core.messages import HumanMessage, AIMessage

from state import CaseState
from tools.lawSearch import search_law_by_category

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import llm



def legal_analysis(state: CaseState) -> dict:
    """
    节点：法律检索与权利分析
    
    输入：
    - state.structured_facts：阶段一梳理的时间线
    - state.case_type：民事/刑事/行政
    - state.dispute_type：合同纠纷/侵权纠纷/...
    - state.missing_facts：缺失的关键信息
    
    输出：
    - state.legal_basis：适用法条（人话版）
    - state.rights_analysis：用户权利分析
    - state.similar_cases：相似判例
    - state.winning_probability：胜诉可能性评估
    """
    logger.info("\n" + "=" * 60)
    logger.info("【阶段二】法律翻译与权利分析")
    logger.info("=" * 60)
    
    # ----- 第一步：获取上下文信息 -----
    facts = state.get("structured_facts", "")
    case_type = state.get("case_type", "民事")
    dispute_type = state.get("dispute_type", "")
    missing = state.get("missing_facts", "")
    
    if not facts:
        logger.warning("缺少案件事实，无法进行法律分析")
        return {
            "current_stage": "阶段二失败：缺少案件事实",
            "messages": [AIMessage(content="我还没有了解清楚你的情况。请先告诉我发生了什么，我再来帮你分析。")]
        }
    
    # ----- 第二步：真实联网搜索法律条文和判例 -----
    logger.info(f"🔍 搜索法律依据：{case_type} - {dispute_type}")
    search_results = search_law_by_category(case_type, dispute_type)
    logger.info(f"📚 搜索结果长度：{len(search_results)} 字符")
    
    # ----- 第三步：用大模型分析 -----
    system_prompt = """
你是一位资深法律专家，擅长把复杂的法律问题用普通人能懂的大白话讲清楚。

你的用户是一位没有法律知识的人，他遇到了一些麻烦。
你已经了解了他的案情，现在需要帮他理解法律上怎么看待这件事。

请你根据以下信息，完成分析：

【案件事实】
用户告诉你的事实（时间线）
【缺失信息】
目前还不清楚的细节
【法律搜索结果】
联网搜索到的相关法条和判例

你要回答这些问题：

1. 法律定性（用大白话）
   - 这件事在法律上叫什么
   - 为什么属于这个类型
   - 判断依据是什么（引用搜索到的法条）

2. 权利分析（用户有什么权利）
   - 用户有权要求对方做什么
   - 每一项权利的来源（出自哪个法条）
   - 如果缺失信息影响了判断，明确指出"如果xx，那么你可以主张xx"

3. 相似判例摘要
   - 从搜索结果中找到最相似的案例
   - 用一句话概括：什么情况、法院怎么判
   - 对比用户的案件：哪里像、哪里不像

4. 胜诉可能性评估
   - 给出一个区间：较高 / 中等 / 较低
   - 解释原因（证据充分吗、法律依据明确吗、信息缺失影响大吗）
   - 不要给虚假承诺，诚实说"不确定"的地方

重要原则：
- 所有法律依据必须引用搜索结果中的真实法条
- 不确定的地方明确说"这取决于xxx，目前无法判断"
- 不替用户做决定，只给信息
- 不用吓人的法律术语，用生活化的语言

请严格以 JSON 格式返回：
{
  "legal_qualification": "用大白话解释这件事在法律上叫什么",
  "rights_analysis": "用户有什么权利，每项权利的来源",
  "applicable_law": "适用的具体法条（编号+内容+翻译成大白话）",
  "similar_cases": "相似判例摘要，以及与本案的异同对比",
  "winning_probability": "较高/中等/较低",
  "probability_reason": "为什么这样判断",
  "key_factors": ["影响结果的关键因素1", "关键因素2"],
  "next_step_advice": "给用户的下一步建议（整理证据/先协商/直接起诉等）"
}
"""
    
    user_message = f"""
【案件事实】
{facts}

【缺失信息】
{missing if missing else "暂无"}

【法律搜索结果】
{search_results[:3000]}

请根据以上信息完成法律分析。
"""
    
    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        HumanMessage(content=user_message)
    ])
    
    # ----- 第四步：解析结果 -----
    try:
        content = response.content
        
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]
        
        result = json.loads(content)
        logger.info("✅ 法律分析解析成功")
        
    except json.JSONDecodeError:
        logger.warning("⚠️ JSON解析失败")
        result = {
            "legal_qualification": "分析过程出现技术问题",
            "rights_analysis": response.content[:500],
            "applicable_law": "请参考搜索结果",
            "similar_cases": "请参考搜索结果",
            "winning_probability": "待评估",
            "probability_reason": "信息不完整，无法准确评估",
            "key_factors": ["证据充分性", "法律适用明确性"],
            "next_step_advice": "建议先补充缺失信息"
        }
    
    # ----- 第五步：格式化输出给用户 -----
    user_message = f"""根据你的情况，我查了相关法律和判例，帮你分析如下：

⚖️ **这件事在法律上叫什么？**
{result.get('legal_qualification', '')}

📜 **你有什么权利？**
{result.get('rights_analysis', '')}

📋 **适用法律：**
{result.get('applicable_law', '')}

📊 **相似案例：**
{result.get('similar_cases', '')}

🎯 **胜诉可能性：{result.get('winning_probability', '待评估')}**
{result.get('probability_reason', '')}

🔑 **关键因素：**
{chr(10).join([f'  • {f}' for f in result.get('key_factors', [])])}

💡 **建议下一步：**
{result.get('next_step_advice', '')}"""
    
    logger.info(f"✅ 阶段二完成。胜诉可能性: {result.get('winning_probability')}")
    
    return {
        "legal_basis": result.get("applicable_law", ""),
        "rights_analysis": result.get("rights_analysis", ""),
        "similar_cases": result.get("similar_cases", ""),
        "winning_probability": result.get("winning_probability", "待评估"),
        "current_stage": "阶段二完成",
        "messages": [AIMessage(content=user_message)]
    }