"""
阶段六：材料打包与出庭准备

负责：
1. 汇总前五个阶段的所有产出
2. 生成一份完整的《出庭材料包》
3. 包含：案情概述、法律依据、证据清单、起诉状、庭审卡片
4. 保存为可打印的文本文件

核心原则：
- 每份材料都可独立使用
- 标注每部分的使用场景（什么时候看什么）
- 最后的检查清单，确保不遗漏
"""

from datetime import datetime
from loguru import logger
from langchain_core.messages import HumanMessage, AIMessage

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import llm
from state import CaseState




def final_pack(state: CaseState) -> dict:
    """
    节点：最终材料打包
    
    汇总并生成完整的出庭材料包。
    不调用大模型做新分析，只做格式化和组装。
    
    输入：前面五个阶段的所有产出
    输出：final_package（完整材料包文本）
    """
    logger.info("\n" + "=" * 60)
    logger.info("【阶段六】最终材料打包")
    logger.info("=" * 60)
    
    # ----- 第一步：检查前置产出 -----
    user_name = state.get("user_name", "当事人")
    facts = state.get("structured_facts", "")
    case_type = state.get("case_type", "")
    dispute_type = state.get("dispute_type", "")
    rights = state.get("rights_analysis", "")
    legal_basis = state.get("legal_basis", "")
    winning = state.get("winning_probability", "")
    evidence_list = state.get("evidence_list", "")
    evidence_gaps = state.get("evidence_gaps", "")
    complaint = state.get("complaint_draft", "")
    trial_cards = state.get("trial_cards", "")
    
    # 统计已完成和缺失的阶段
    completed_stages = []
    missing_stages = []
    
    if facts:
        completed_stages.append("阶段一：事实梳理")
    else:
        missing_stages.append("事实梳理")
    
    if rights:
        completed_stages.append("阶段二：法律分析")
    else:
        missing_stages.append("法律分析")
    
    if evidence_list:
        completed_stages.append("阶段三：证据分析")
    else:
        missing_stages.append("证据分析")
    
    if complaint:
        completed_stages.append("阶段四：起诉状")
    else:
        missing_stages.append("起诉状")
    
    if trial_cards:
        completed_stages.append("阶段五：庭审模拟")
    else:
        missing_stages.append("庭审模拟")
    
    # ----- 第二步：用大模型生成最终叮嘱 -----
    system_prompt = """
你是一位即将送当事人上法庭的教练。

案件已经准备好了：事实梳理了、法律查了、证据分析了、起诉状写了、
庭审也模拟了。现在是最后的叮嘱时刻。

请根据案件信息，给当事人写一段"临行叮嘱"。

内容包括：
1. 出庭前最后一晚应该检查什么
2. 开庭当天带什么（具体物品清单）
3. 到了法院做什么（从进门到开庭的流程）
4. 最可能出现的意外情况是什么、怎么应对
5. 一句话的鼓励（让他有信心走进法庭）

风格：像长辈对晚辈的叮嘱，温暖但实在。
"""
    
    user_message = f"""
当事人：{user_name}
案件：{case_type} - {dispute_type}
胜诉可能性：{winning}

他在这个系统里完成了：{', '.join(completed_stages)}
"""

    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        HumanMessage(content=user_message)
    ])
    
    final_words = response.content if response else "深呼吸，你很棒。法庭上说实话，相信法律。"
    
    # ----- 第三步：组装完整材料包 -----
    package = f"""
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║           法杖（LawStaff）- 出庭材料包                       ║
║                                                              ║
║   让每一个人都能拿着法律的武器，走进法庭，保护自己           ║
║                                                              ║
║   当事人：{user_name}                                         ║
║   案件类型：{case_type} - {dispute_type}                      ║
║   生成日期：{datetime.now().strftime('%Y年%m月%d日 %H:%M')}    ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝

---

## 📋 材料包使用指南

本材料包共包含以下内容，按使用顺序排列：

| 编号 | 内容 | 什么时候看 |
|------|------|------------|
| 1 | 案情速览 | 走进法院前看一眼 |
| 2 | 法律依据速查 | 法官问你"法律依据是什么"时 |
| 3 | 证据清单 | 举证环节逐份提交 |
| 4 | 起诉状 | 开庭前提交给法官 |
| 5 | 庭审发言卡片 | 庭上手心里的小抄 |

---

## 1. 案情速览

> **一句话版本**（别人问你打什么官司，就这样说）：
> 这是关于{dispute_type if dispute_type else '一起纠纷'}的案件。

{chr(10).join(['> ' + line for line in facts.split(chr(10))[:10]]) if facts else '（案件事实待补充）'}

---

## 2. 法律依据速查

> **你的核心权利**（来源于以下法律，法官问的时候可以翻到这里）：

{rights if rights else '（法律分析待补充）'}

> **适用法条**：

{legal_basis if legal_basis else '（法条待补充）'}

> **胜诉可能性评估**：{winning if winning else '待评估'}

---

## 3. 证据清单

> **你要提交给法院的证据**（按编号排列，提交时一份一份交）：

{evidence_list if evidence_list else '（证据清单待补充）'}

> ⚠️ **证据薄弱环节提醒**：

{evidence_gaps if evidence_gaps else '（暂无特别提醒）'}

---

## 4. 起诉状

（本部分建议单独打印，按法院要求的份数提交）

{complaint if complaint else '（起诉状待生成）'}

---

## 5. 庭审发言卡片

（本部分建议A4打印后折叠成手掌大小，庭上可快速翻阅）

{trial_cards if trial_cards else '（庭审卡片待生成）'}

---

## 💬 临行叮嘱

{final_words}

---

## ✅ 出庭前最后检查清单

□ 起诉状打印 ____ 份（被告人数 + 1）
□ 证据材料复印 ____ 份（每一份都编号）
□ 证据原件带齐（开庭时法院要核对原件）
□ 身份证原件
□ 笔和笔记本（记录对方发言要点）
□ 手机充满电、关机或静音
□ 提前查好法院地址和交通路线
□ 提前30分钟到达法院
□ 穿整洁的衣服（不用正装，干净整齐即可）

---

╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║   材料包生成完毕。                                           ║
║                                                              ║
║   法杖的使命到此告一段落。                                   ║
║   你已不再是那个面对法律一无所知的人。                       ║
║   你有了事实、有了法律、有了证据、有了文书、有了准备。       ║
║                                                              ║
║   接下来的路，你走。                                         ║
║   法杖永远在这里，等你回来。                                 ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
"""
    
    # ----- 第四步：保存文件 -----
    package_path = f"lawstaff_package_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    with open(package_path, "w", encoding="utf-8") as f:
        f.write(package)
    
    logger.info(f"📦 材料包已保存: {package_path}")
    logger.info(f"✅ 阶段六完成。材料包共 {len(package)} 字符")
    
    # 如果有缺失的阶段，提醒用户
    if missing_stages:
        missing_str = "、".join(missing_stages)
        reminder = f"\n\n⚠️ 注意：以下内容尚未完成，建议补充后再提交法院：{missing_str}"
    else:
        reminder = ""
    
    return {
        "final_package": package,
        "current_stage": "阶段六完成——全部流程结束",
        "messages": [AIMessage(
            content=f"你的出庭材料包已生成！{reminder}\n\n"
                    f"📁 文件位置：{package_path}\n\n"
                    f"📋 包含内容：\n"
                    f"  • 案情速览\n"
                    f"  • 法律依据速查\n"
                    f"  • 证据清单\n"
                    f"  • 起诉状（可直接打印提交）\n"
                    f"  • 庭审发言卡片（可打印携带）\n"
                    f"  • 临行叮嘱\n"
                    f"  • 出庭检查清单\n\n"
                    f"打印出来，走向法庭。你已经准备好了。"
        )]
    }