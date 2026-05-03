# 状态定义（所有文件都引用它）
"""
法杖（LawStaff）- 全局状态定义

这是整个系统的数据契约。
所有节点函数都从这个文件导入 CaseState。
修改状态结构时，只需修改这一个文件。

状态设计原则：
1. 每个字段对应流程中的一个产出
2. Optional 字段在未产生时为 None，不占空间
3. messages 使用 add_messages 自动追加，不覆盖
"""

from typing import Annotated, List,Optional
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class UserInput(TypedDict):
    """
    用户的输入
    不限于文字、图片、语音、视频等
    """
    input_type:str # "text" | "image" | "voice" | "video"| "audio"
    content:str # 文字内容
    file_path:Optional[str] # 文件路径(如果是图片/视频/语音)
    file_url:Optional[str] # 文件在线地址（上传后生成）
    description:Optional[str] # 用户对文件的描述（如"这是合同第三页"）



class CaseState(TypedDict):
    """
    法杖系统的全局状态

    每一次与人民的对话，都是一个CaseState实例
    这个实例在LangGraph图中流转，每个节点只修改它关心的字段
    LangGraph 自动合并：{**旧状态，**节点返回的字典}
    """

    # 消息历史
    # 使用add_messages自动追加，不覆盖 是追加到列表末尾 而不是覆盖整个列表
    messages: Annotated[List[BaseMessage],add_messages]
    # 用户基本信息
    user_name:str   # 用户称呼
    # 用户输入
    user_inputs:List[UserInput] # 用户所有输入（文字+图片+语音+视频等）
    ocr_text:str # 从图片/视频/语音OCR中提取的文字

    # ========================================
    # 阶段一：倾听与理解
    # ========================================
    structured_facts:Optional[str] # AI梳理的结构化时间线
    missing_facts:Optional[str] # 缺失的关键事实/信息
    follow_up_questions:Optional[str] # AI追问的 用户补充的问题
    

    # ========================================
    # 阶段二 法律翻译与权力分析
    # ========================================
    case_type:Optional[str] # 案件类型-民事/行政/刑事 ……
    dispute_type:Optional[str] # 争议类型-合同纠纷/侵权纠纷/劳动纠纷 ……
    legal_basis:Optional[str] # 法律依据-适用法条（带大白话翻译）
    rights_analysis:Optional[str] # 权利分析-权利人权利/义务/责任（带大白话翻译）
    similar_cases:Optional[str] # 类似案例-相似案例的判决结果
    winning_probability:Optional[str] # 胜诉概率-胜诉概率/高/中/低


    # ========================================
    # 阶段三 证据体系
    # ========================================
    evidence_list:Optional[str] # 所需证据清单
    evidence_strenth:Optional[str] # 证据力评估
    evidence_gap:Optional[str] # 证据缺口+取证指引


    # ========================================
    # 阶段四产出：法律文书
    # ========================================
    complaint_draft:Optional[str] # 诉状草稿


    # ========================================
    # 阶段五产出：庭审模拟
    # ========================================
    trial_cards:Optional[str] # 模拟庭审的对话卡片

    # ========================================
    # 阶段六产出：最终材料包
    # ========================================
    final_package:Optional[str] # 完整的出庭材料包


    # ========================================
    # 流程控制字段
    # ========================================
    current_stage:str # 当前所在阶段（用于主agent判断）
    route:str # 主agent的路由指令（下一个节点名称）
    user_confirmed:bool # 用户是否确认当前步骤
    need_more_info:bool # 是否需要用户补充信息
