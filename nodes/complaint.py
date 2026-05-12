"""
阶段四：法律文书生成

负责：
1. 根据事实、法律依据、证据清单，生成起诉状草稿
2. 按中国法院标准格式排版
3. 标注每一项诉讼请求的法律依据
4. 附带人话注释：为什么这样写

核心原则：
- 格式严格按法院要求
- 事实陈述只来自已梳理的事实，不虚构
- 保留用户自己的语气，不强行"律师腔"
- 每一处法律引用都有明确来源
"""

import json
from datetime import datetime
from loguru import logger
from langchain_core.messages import HumanMessage, AIMessage

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import llm
from state import CaseState



def generate_complaint(state: CaseState) -> dict:
    """
    节点：生成起诉状草稿
    
    输入：
    - state.user_name：用户名字
    - state.structured_facts：阶段一梳理的时间线
    - state.case_type / state.dispute_type：案件类型
    - state.rights_analysis：用户权利
    - state.legal_basis：适用法条
    - state.evidence_list：证据清单
    - state.winning_probability：胜诉可能性（决定语气）
    
    输出：
    - state.complaint_draft：完整起诉状草稿
    """
    logger.info("\n" + "=" * 60)
    logger.info("【阶段四】起诉状生成")
    logger.info("=" * 60)
    
    # ----- 第一步：获取上下文 -----
    user_name = state.get("user_name", "当事人")
    facts = state.get("structured_facts", "")
    case_type = state.get("case_type", "民事")
    dispute_type = state.get("dispute_type", "")
    rights = state.get("rights_analysis", "")
    legal_basis = state.get("legal_basis", "")
    evidence = state.get("evidence_list", "")
    probability = state.get("winning_probability", "")
    
    if not facts:
        logger.warning("缺少案件事实，无法生成起诉状")
        return {
            "current_stage": "阶段四失败：缺少案件事实",
            "messages": [AIMessage(content="我还没有了解清楚你的情况。请先告诉我发生了什么。")]
        }
    
    # ----- 第二步：用大模型生成起诉状 -----
    system_prompt = """
你是一位法律文书撰写专家，但你服务的是没有法律知识的普通人。

你的任务是帮用户起草一份《民事起诉状》。请严格按中国法院的格式要求，
同时保留用户真实的表达方式——不要强行改成"律师腔"。

【案件事实】：用户告诉你的时间线
【案件类型】：民事还是刑事，什么纠纷
【用户权利】：用户有权主张什么
【法律依据】：适用什么法条
【证据情况】：用户目前有什么证据

请生成以下内容：

1. 建议管辖法院
   - 根据案件类型，建议去哪个法院起诉
   - 通常是被告住所地或合同履行地的基层法院

2. 诉讼请求
   - 逐条列出，每条要具体、可执行
   - 每条后面标注法律依据（出自哪部法律第几条）
   - 金额要明确，但不能虚构；不确定的用"以实际损失为准"

3. 事实与理由
   - 按时间顺序陈述，保持用户自己的表达方式
   - 每项关键事实后面标注对应证据编号
   - 引用法律条文时用通俗语言解释"这条法律是什么意思"
   - 不虚构事实，不确定的地方留白让用户自己填

4. 证据清单（简要版）
   - 列出证据名称、份数、页数、证明目的
   - 与事实陈述中的证据编号对应

5. 给用户的注释（不写进起诉状，单独说明）
   - 哪些地方用户需要自己填（姓名、地址、身份证号等）
   - 提交法院前需要准备什么
   - 诉讼费大概多少
   - 打官司需要多长时间

请严格以 JSON 格式返回：
{
  "court": "建议管辖法院名称",
  "plaintiff_template": "原告信息模板（标注需要用户自己填的部分）",
  "defendant_template": "被告信息模板（标注需要用户自己填的部分）",
  "claims": [
    {
      "text": "诉讼请求内容",
      "legal_basis": "依据民法典第xxx条"
    }
  ],
  "facts_and_reasons": "事实与理由全文（保留用户语气）",
  "evidence_attachment": "证据清单概要",
  "user_notes": {
    "fill_in_blanks": ["需要用户自己填的地方1", "地方2"],
    "before_submit": ["提交前准备事项1", "事项2"],
    "estimated_cost": "预估诉讼费",
    "estimated_time": "预估审理时间"
  }
}
"""
    
    user_message = f"""
【当事人姓名】
{user_name}

【案件事实】
{facts}

【案件类型】
{case_type} - {dispute_type}

【用户权利】
{rights}

【法律依据】
{legal_basis}

【证据情况】
{evidence}

【胜诉可能性评估】
{probability}

请根据以上信息生成起诉状。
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
        logger.info("✅ 起诉状内容解析成功")
        
    except json.JSONDecodeError:
        logger.warning("⚠️ JSON解析失败，尝试直接格式化")
        result = {
            "court": "有管辖权的人民法院",
            "plaintiff_template": f"原告：{user_name}\n（请填写真实姓名、性别、出生日期、身份证号、住址、联系电话）",
            "defendant_template": "被告：（请填写对方真实姓名或名称、住址、联系方式）",
            "claims": [{"text": "请根据权利分析确定诉讼请求", "legal_basis": "见法律分析"}],
            "facts_and_reasons": response.content,
            "evidence_attachment": "见证据清单",
            "user_notes": {
                "fill_in_blanks": ["姓名、住址、身份证号需要自己填写"],
                "before_submit": ["核对所有信息是否准确", "证据按编号排列"],
                "estimated_cost": "请咨询法院立案庭",
                "estimated_time": "简易程序3个月，普通程序6个月"
            }
        }
    
    # ----- 第四步：组装完整起诉状 -----
    claims = result.get("claims", [])
    claims_str = ""
    for i, claim in enumerate(claims, 1):
        claims_str += f"\n{i}. {claim.get('text', '')}"
        if claim.get("legal_basis"):
            claims_str += f"\n   （依据：{claim['legal_basis']}）"
    
    complaint = f"""
================================================================================
                              民 事 起 诉 状
================================================================================

{result.get('plaintiff_template', '')}

{result.get('defendant_template', '')}

-------------------------------------------------------------------------------
一、诉讼请求
-------------------------------------------------------------------------------
{claims_str}

-------------------------------------------------------------------------------
二、事实与理由
-------------------------------------------------------------------------------

{result.get('facts_and_reasons', '')}

-------------------------------------------------------------------------------
此致

{result.get('court', '有管辖权的人民法院')}

-------------------------------------------------------------------------------
                                                      具状人：{user_name}
                                                      日期：{datetime.now().strftime('%Y年%m月%d日')}

-------------------------------------------------------------------------------
附：
1. 本诉状副本____份（按被告人数+1份）
2. 证据目录及证据材料：
{result.get('evidence_attachment', '见证据清单')}
================================================================================
"""
    
    # ----- 第五步：生成用户注释 -----
    notes = result.get("user_notes", {})
    
    blanks = notes.get("fill_in_blanks", [])
    blanks_str = "\n".join([f"  • {b}" for b in blanks]) if blanks else "  无明显空白项"
    
    before = notes.get("before_submit", [])
    before_str = "\n".join([f"  • {b}" for b in before]) if before else ""
    
    user_message = f"""起诉状草稿已生成。以下是完整文书和提交指引。

{complaint}

📋 **提交指引：**

✏️ **需要你自己填的地方：**
{blanks_str}

📌 **提交前检查：**
{before_str}

💰 **预估费用：**
  {notes.get('estimated_cost', '请咨询法院立案庭')}

⏰ **预估时间：**
  {notes.get('estimated_time', '简易程序3个月，普通程序6个月')}

⚠️ **重要提醒：**
1. 本起诉状由AI辅助生成，提交前请仔细核对所有信息是否准确
2. 事实陈述中的每一个细节都应在证据中有所对应
3. 落款必须是本人亲笔签名或盖章
4. 如果被告不止一人，需要准备对应份数的副本"""
    
    logger.info(f"✅ 阶段四完成。起诉状已生成，共 {len(complaint)} 字符")
    
    # ----- 第六步：保存到文件 -----
    complaint_path = f"complaint_draft_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(complaint_path, "w", encoding="utf-8") as f:
        f.write(complaint)
    logger.info(f"📄 起诉状已保存: {complaint_path}")
    
    return {
        "complaint_draft": complaint,
        "current_stage": "阶段四完成",
        "messages": [AIMessage(content=user_message)]
    }