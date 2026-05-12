"""
阶段三：证据体系建构

负责：
1. 根据法律要件，列出需要哪些证据
2. 评估每份证据的证明力（强/中/弱）
3. 发现证据链的薄弱环节
4. 给出补充证据的具体指引

核心原则：
- 不确定用户有什么证据，只列出"需要什么"
- 不强推证据标准，用"如果有会更好"的语气
- 保护用户隐私，不主动索要敏感信息
"""

import json
from loguru import logger
from langchain_core.messages import HumanMessage, AIMessage

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import llm
from state import CaseState


def evidence_analysis(state: CaseState) -> dict:
    """
    节点：证据体系建构
    
    输入：
    - state.structured_facts：阶段一梳理的时间线
    - state.case_type / state.dispute_type：案件类型
    - state.rights_analysis：阶段二的用户权利分析
    - state.legal_basis：适用法条
    
    输出：
    - state.evidence_list：所需证据清单（按证明目的分组）
    - state.evidence_strength：证据力评估
    - state.evidence_gaps：证据缺口 + 取证指引
    """
    logger.info("\n" + "=" * 60)
    logger.info("【阶段三】证据体系建构")
    logger.info("=" * 60)
    
    # ----- 第一步：获取上下文 -----
    facts = state.get("structured_facts", "")
    case_type = state.get("case_type", "民事")
    dispute_type = state.get("dispute_type", "")
    rights = state.get("rights_analysis", "")
    legal_basis = state.get("legal_basis", "")
    
    if not facts:
        logger.warning("缺少案件事实，无法分析证据需求")
        return {
            "current_stage": "阶段三失败：缺少案件事实",
            "messages": [AIMessage(content="我还没有了解清楚你的情况。请先告诉我发生了什么。")]
        }
    
    # ----- 第二步：用大模型分析证据需求 -----
    system_prompt = """
你是一位证据法专家，也是普通人的诉讼参谋。

你的用户没有法律知识。他知道了自己有什么权利（阶段二已经告诉他了），
现在需要你帮他搞清楚：要维护这些权利，需要准备什么证据。

请根据以下信息，完成分析：

【案件事实】：用户告诉你的事
【案件类型】：民事还是刑事，什么纠纷
【用户权利】：用户有权主张什么
【法律依据】：适用什么法条

你要回答这些问题：

1. 按证明目的对证据进行分组
   - 例如：第一组证明"合伙关系存在"，第二组证明"对方单方退出"...
   - 每份证据说明：叫什么名字、属于什么类型、证明什么
   - 标注每份证据的证明力：强 / 中 / 弱
   - 证据类型包括：书证（合同、协议）、电子数据（微信记录、转账记录）、
     证人证言、视听资料（录音录像）、当事人陈述、鉴定意见等

2. 指出证据链的薄弱环节
   - 哪些关键事实目前看不出有什么证据能证明
   - 如果用户没有这些证据，可能面临什么风险

3. 给出补充证据的具体指引
   - 告诉用户去哪里能取到这些证据
   - 例如：银行流水去银行柜台打印、微信记录去公证处公证、
     聊天记录截图的同时导出原文件保存...

重要原则：
- 用"如果你有..."而不是"你必须提供..."
- 证据标准不要吓唬人：日常生活中能拿到的就算证据
- 理解用户可能没有书面合同，帮他找替代证据
- 不告诉用户"伪造证据"或"诱导对方说话录音"

请严格以 JSON 格式返回：
{
  "evidence_groups": [
    {
      "group_name": "第一组：证明xxx",
      "purpose": "这组证据要证明什么",
      "items": [
        {
          "name": "证据名称",
          "type": "书证/电子数据/证人证言/视听资料",
          "strength": "强/中/弱",
          "why_this_strength": "为什么是这个证明力",
          "how_to_get": "怎么获取这个证据",
          "if_dont_have": "如果没有，可以用什么替代"
        }
      ]
    }
  ],
  "weak_points": [
    {
      "what": "哪个关键事实缺乏证据",
      "risk": "可能导致什么后果",
      "alternative": "有没有弥补的办法"
    }
  ],
  "urgent_actions": [
    "现在就应该做的事（保存聊天记录、打印银行流水等）"
  ],
  "next_step": "证据准备好后，下一步可以做什么"
}
"""
    
    user_message = f"""
【案件事实】
{facts}

【案件类型】
{case_type} - {dispute_type}

【用户权利】
{rights}

【法律依据】
{legal_basis}

请根据以上信息分析证据需求。
"""
    
    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        HumanMessage(content=user_message)
    ])
    
    # ----- 第三步：解析结果 -----
    try:
        content = response.content
        
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]
        
        result = json.loads(content)
        logger.info("✅ 证据分析解析成功")
        
    except json.JSONDecodeError:
        logger.warning("⚠️ JSON解析失败")
        result = {
            "evidence_groups": [{
                "group_name": "证据建议",
                "purpose": "维护你的权利",
                "items": [{
                    "name": "所有相关记录",
                    "type": "多种类型",
                    "strength": "中",
                    "why_this_strength": "取决于具体内容",
                    "how_to_get": "从你的手机、银行、聊天记录中整理",
                    "if_dont_have": "尽量回忆并记录详情"
                }]
            }],
            "weak_points": [{
                "what": "证据整体情况待确认",
                "risk": "无法充分证明你的主张",
                "alternative": "尽量收集一切相关记录"
            }],
            "urgent_actions": ["立即保存所有聊天记录和转账凭证"],
            "next_step": "证据整理好后，可以起草起诉状"
        }
    
    # ----- 第四步：格式化证据清单 -----
    groups = result.get("evidence_groups", [])
    groups_str = ""
    for group in groups:
        groups_str += f"\n📁 **{group.get('group_name', '')}**\n"
        groups_str += f"目的：{group.get('purpose', '')}\n"
        for item in group.get("items", []):
            strength_emoji = {"强": "🟢", "中": "🟡", "弱": "🔴"}.get(item.get("strength", ""), "⚪")
            groups_str += f"\n  {strength_emoji} **{item.get('name', '')}** [{item.get('type', '')}] 证明力：{item.get('strength', '')}\n"
            groups_str += f"     为什么：{item.get('why_this_strength', '')}\n"
            groups_str += f"     怎么获取：{item.get('how_to_get', '')}\n"
            if item.get("if_dont_have"):
                groups_str += f"     替代方案：{item.get('if_dont_have', '')}\n"
    
    # 薄弱环节
    weak_points = result.get("weak_points", [])
    weak_str = ""
    for wp in weak_points:
        weak_str += f"\n  ⚠️ **{wp.get('what', '')}**\n"
        weak_str += f"     风险：{wp.get('risk', '')}\n"
        if wp.get("alternative"):
            weak_str += f"     弥补：{wp.get('alternative', '')}\n"
    
    # 紧急行动
    urgent = result.get("urgent_actions", [])
    urgent_str = "\n".join([f"  🚨 {a}" for a in urgent]) if urgent else ""
    
    user_message = f"""根据你的权利主张，我帮你分析了需要哪些证据。

{groups_str}

⚠️ **证据链的薄弱环节：**
{weak_str if weak_str else "  暂无特别薄弱的环节"}

🚨 **现在就应该做的事：**
{urgent_str}

💡 {result.get('next_step', '证据整理好后，可以进入下一步')}"""
    
    # ----- 第五步：生成简化版证据清单（给后续节点用） -----
    # 提取所有证据名称和证明力，生成纯文本摘要
    evidence_summary_parts = []
    for group in groups:
        evidence_summary_parts.append(f"\n{group.get('group_name', '')}")
        for item in group.get("items", []):
            evidence_summary_parts.append(
                f"  - {item.get('name', '')} [{item.get('strength', '')}] {item.get('why_this_strength', '')}"
            )
    
    evidence_summary = "\n".join(evidence_summary_parts)
    
    # 提取薄弱环节摘要
    gaps_summary = "\n".join([
        f"  - {wp.get('what', '')}: {wp.get('risk', '')} → {wp.get('alternative', '')}"
        for wp in weak_points
    ]) if weak_points else "暂无明显的证据薄弱环节"
    
    logger.info(f"✅ 阶段三完成。共 {len(groups)} 组证据，{len(weak_points)} 个薄弱点")
    
    return {
        "evidence_list": evidence_summary,
        "evidence_strength": evidence_summary,
        "evidence_gaps": gaps_summary,
        "current_stage": "阶段三完成",
        "messages": [AIMessage(content=user_message)]
    }