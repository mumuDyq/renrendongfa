"""
阶段五：庭审模拟

负责：
1. AI 扮演对方律师，用最尖锐的问题攻击用户的弱点
2. AI 扮演法官，追问双方都回避的核心问题
3. 用户用自己的话回答，AI 评估并优化
4. 生成庭审发言要点卡片（可打印携带）

核心原则：
- 不教用户"背稿子"，帮他理清逻辑
- 模拟的是压力，不是套路
- 明确告诉用户"绝对不能说"的话
- 可以无限循环练习，直到用户觉得准备好了
"""

import json
from loguru import logger
from langchain_core.messages import HumanMessage, AIMessage


import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import llm
from state import CaseState


def trial_simulation(state: CaseState) -> dict:
    """
    节点：庭审模拟（三轮）
    
    第一轮：AI 扮演对方律师，攻击证据链的弱点
    第二轮：AI 扮演法官，追问争议焦点
    第三轮：AI 作为教练，评估用户表现并给出改进建议
    
    输入：
    - state.user_name：用户名字
    - state.structured_facts：时间线
    - state.case_type / state.dispute_type：案件类型
    - state.rights_analysis：用户权利
    - state.evidence_gaps：证据薄弱环节
    - state.complaint_draft：起诉状（对方的攻击靶子）
    
    输出：
    - state.trial_cards：庭审发言要点卡片
    """
    logger.info("\n" + "=" * 60)
    logger.info("【阶段五】庭审模拟")
    logger.info("=" * 60)
    
    # ----- 第一步：获取上下文 -----
    user_name = state.get("user_name", "当事人")
    facts = state.get("structured_facts", "")
    case_type = state.get("case_type", "民事")
    dispute_type = state.get("dispute_type", "")
    rights = state.get("rights_analysis", "")
    evidence_gaps = state.get("evidence_gaps", "")
    complaint = state.get("complaint_draft", "")
    
    if not facts:
        logger.warning("缺少案件事实，无法进行庭审模拟")
        return {
            "current_stage": "阶段五失败：缺少案件事实",
            "messages": [AIMessage(content="我还没有了解清楚你的情况。请先告诉我发生了什么。")]
        }
    
    # ----- 第二步：用大模型生成模拟内容 -----
    system_prompt = """
你是一位庭审教练，帮助即将自己出庭的普通人做模拟训练。

你不教他背稿子，而是帮他理清逻辑、预判对方的攻击、补上思维漏洞。

请根据以下信息，完成三轮模拟：

【案件信息】
- 当事人：用户的名字
- 案件事实：时间线
- 案件类型：什么纠纷
- 用户权利：他主张什么
- 证据薄弱点：对方最可能攻击的地方
- 起诉状概要：用户的诉讼主张

---

第一轮：你扮演对方律师（或被告本人）

站在对方立场，找出用户主张中最薄弱的3个点，设计最尖锐的质问。
质问要真实——对方真的会在法庭上这样问。
每个质问后，给出推荐的回应话术。

第二轮：你扮演审理法官

法官关注的是：事实是否清楚、证据是否充分、法律适用是否正确。
设计3个法官最可能追问的问题。
这些问题通常是双方都在回避的核心争议点。

第三轮：作为教练

总结用户在法庭上应该把握的要点：
- 核心论点（一句话说清楚自己的主张）
- 绝对不能说的话（说了会直接损害自己权益的）
- 法庭礼仪提醒
- 最后陈述模板

---

重要原则：
- 模拟真实的法庭压力，但不吓唬用户
- 推荐的回应话术要保留用户自己的语气，不教"律师腔"
- "绝对不能说的话"要具体，解释为什么不能说
- 法庭礼仪要实用：什么时候站起来、怎么称呼法官等

请严格以 JSON 格式返回：
{
  "opponent_questions": [
    {
      "attack_target": "对方在攻击你的哪个弱点",
      "question": "对方的质问（模拟真实语气）",
      "suggested_answer": "推荐回应（保留你的语气）",
      "tip": "技巧提示（为什么这样回答、注意什么）",
      "follow_up_if_answered_badly": "如果你回答不好，对方会怎么追问"
    }
  ],
  "judge_questions": [
    {
      "focus": "法官关注什么",
      "question": "法官可能的问题",
      "suggested_answer": "推荐回应",
      "tip": "回答技巧"
    }
  ],
  "coaching": {
    "core_argument": "你的核心论点（一句话）",
    "never_say": [
      {
        "what": "绝对不能说的话",
        "why": "为什么不能说"
      }
    ],
    "courtroom_etiquette": ["礼仪提醒1", "礼仪提醒2"],
    "opening_statement": "开庭陈述模板（3句话，你说完法官就明白你的主张）",
    "closing_statement": "最后陈述模板（2句话，总结你的诉求）",
    "final_advice": "教练最后的叮嘱"
  }
}
"""
    
    user_message = f"""
【当事人】
{user_name}

【案件事实】
{facts}

【案件类型】
{case_type} - {dispute_type}

【用户权利】
{rights}

【证据薄弱点】（这是对方最可能攻击的地方）
{evidence_gaps}

【起诉状概要】
{complaint[:1000] if complaint else "尚未生成"}

请进行庭审模拟。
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
        logger.info("✅ 庭审模拟解析成功")
        
    except json.JSONDecodeError:
        logger.warning("⚠️ JSON解析失败")
        result = {
            "opponent_questions": [
                {
                    "attack_target": "证据不足的地方",
                    "question": "请准备应对对方的所有质疑",
                    "suggested_answer": "如实陈述，不要编造",
                    "tip": "不确定就说'以我提交的证据为准'",
                    "follow_up_if_answered_badly": "对方会继续追问细节"
                }
            ],
            "judge_questions": [
                {
                    "focus": "事实认定",
                    "question": "请陈述你的核心诉求",
                    "suggested_answer": "按时间线清晰陈述",
                    "tip": "说话有条理，不情绪化"
                }
            ],
            "coaching": {
                "core_argument": "坚持事实，相信法律",
                "never_say": [
                    {"what": "承认自己也有错", "why": "会被对方抓住把柄扩大化"},
                    {"what": "说'我以为'、'我觉得'", "why": "法官要的是事实，不是猜测"},
                    {"what": "辱骂或贬低对方", "why": "会降低法官对你的信任"}
                ],
                "courtroom_etiquette": [
                    "发言前先说'审判长'",
                    "不要打断对方发言",
                    "手机关机或静音"
                ],
                "opening_statement": "我是本案当事人。我的主张是...",
                "closing_statement": "综上，请求法院支持我的全部诉讼请求。",
                "final_advice": "深呼吸，说事实，不编造。"
            }
        }
    
    # ----- 第四步：格式化模拟结果 -----
    opp_qs = result.get("opponent_questions", [])
    opp_str = ""
    for i, q in enumerate(opp_qs, 1):
        opp_str += f"""
🔴 **对方攻击 {i}：{q.get('attack_target', '')}**

> 对方可能这样问：
> 「{q.get('question', '')}」

✅ 你可以这样回答：
   {q.get('suggested_answer', '')}

💡 技巧：{q.get('tip', '')}

⚠️ 如果回答不好：{q.get('follow_up_if_answered_badly', '')}
"""
    
    judge_qs = result.get("judge_questions", [])
    judge_str = ""
    for i, q in enumerate(judge_qs, 1):
        judge_str += f"""
⚖️ **法官追问 {i}：{q.get('focus', '')}**

> 法官可能问：
> 「{q.get('question', '')}」

✅ 可以这样回答：
   {q.get('suggested_answer', '')}

💡 技巧：{q.get('tip', '')}
"""
    
    coaching = result.get("coaching", {})
    never_say = coaching.get("never_say", [])
    never_str = "\n".join([
        f"  ❌ **{ns.get('what', '')}**\n     → {ns.get('why', '')}"
        for ns in never_say
    ])
    
    etiquette = coaching.get("courtroom_etiquette", [])
    etiquette_str = "\n".join([f"  • {e}" for e in etiquette])
    
    user_message = f"""庭审模拟完成。以下是你的战前准备。

---

## 🔥 对方会怎么攻击你

{opp_str}

---

## ⚖️ 法官会追问什么

{judge_str}

---

## 🧭 你的作战手册

**🎯 核心论点（记住这一句）：**
   {coaching.get('core_argument', '')}

**🚫 绝对不能说：**
{never_str}

**📋 法庭礼仪：**
{etiquette_str}

**📢 开庭陈述（3句话）：**
   {coaching.get('opening_statement', '')}

**🔚 最后陈述（2句话）：**
   {coaching.get('closing_statement', '')}

**💬 教练最后叮嘱：**
   {coaching.get('final_advice', '深呼吸，说事实，不编造。')}"""
    
    # ----- 第五步：生成庭审发言卡片（可打印版）-----
    cards = f"""
╔══════════════════════════════════════════════════════════════╗
║                    庭 审 自 助 卡 片                         ║
║                   {user_name} 专用                          ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  🎯 核心论点：                                              ║
║  {coaching.get('core_argument', '')[:60]}                    ║
║                                                              ║
╠══════════════════════════════════════════════════════════════╣
║  📢 开庭陈述：                                              ║
║  {coaching.get('opening_statement', '')[:100]}               ║
║                                                              ║
╠══════════════════════════════════════════════════════════════╣
║  ⚔️ 应对对方攻击：                                          ║
"""
    
    for q in opp_qs[:3]:
        cards += f"║  ❓ {q.get('question', '')[:50]}\n"
        cards += f"║  ✅ {q.get('suggested_answer', '')[:50]}\n"
        cards += f"║\n"
    
    cards += """╠══════════════════════════════════════════════════════════════╣
║  ⚖️ 应对法官追问：                                          ║
"""
    
    for q in judge_qs[:2]:
        cards += f"║  ❓ {q.get('question', '')[:50]}\n"
        cards += f"║  ✅ {q.get('suggested_answer', '')[:50]}\n"
        cards += f"║\n"
    
    cards += f"""╠══════════════════════════════════════════════════════════════╣
║  🔚 最后陈述：                                              ║
║  {coaching.get('closing_statement', '')[:100]}               ║
║                                                              ║
╠══════════════════════════════════════════════════════════════╣
║  🚫 绝对不说：                                              ║
"""
    
    for ns in never_say[:4]:
        cards += f"║  ❌ {ns.get('what', '')[:50]}\n"
    
    cards += """║                                                              ║
╚══════════════════════════════════════════════════════════════╝
"""
    
    logger.info(f"✅ 阶段五完成。共 {len(opp_qs)} 个对方攻击点，{len(judge_qs)} 个法官追问")
    
    return {
        "trial_cards": cards,
        "current_stage": "阶段五完成",
        "messages": [AIMessage(content=user_message)]
    }