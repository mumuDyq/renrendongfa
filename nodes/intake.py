"""
阶段一：倾听与理解

负责：
1.接收用户的多模态输入（文本、语音、视频、图片等）
2.如果有图片/语音/视频/，调用OCR/语音识别提取文字
3.将所有输入转换为文本，交给大模型，梳理成结构化的事实时间线
4.发现缺失信息，生成追问

这是人民的第一关，不打断，不评价，不吓唬，只倾听和理解。
"""

import json
from loguru import logger
from langchain_core.messages import HumanMessage,AIMessage
# from paddleocr import PaddleOCR
# import whisper
# import pdfplumber
# from docx import Document

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import llm
from state import CaseState


# 从图片中提取文字

# def extract_text_from_image(image_url:str) -> str:
#     """
#     从图片中提取文字
#     """
#     ocr = PaddleOCR(use_angle_cls=True, lang='ch')
#     result = ocr.ocr(image_url, cls=True)
#     return "\n".join([line[1][0] for line in result[0]])


# 从语音中提取文字
# def extract_text_from_audio(audio_url:str) -> str:
#     """
#     从语音中提取文字
#     """
#     model = whisper.load_model("base")
#     result = model.transcribe(audio_url)
#     return result["text"]


# 从视频中提取文字
# def extract_text_from_video(video_url:str) -> str:
#     """
#     从视频中提取文字
#     """
#     pass


# 从 PDF中提取文字

# def extract_text_from_pdf(file_path:str) -> str:
#     """
#     从PDF中提取文字
#     """
#     text_parts = []
    
#     try:
        
#         with pdfplumber.open(file_path) as pdf:
#             for page_num, page in enumerate(pdf.pages):
#                 text = page.extract_text()
#                 if text:
#                     text_parts.append(f"--- 第{page_num+1}页 ---\n{text}")
                
#                 # 同时提取表格
#                 tables = page.extract_tables()
#                 for table_idx, table in enumerate(tables):
#                     if table:
#                         table_text = "\n".join([
#                             " | ".join([cell or "" for cell in row])
#                             for row in table
#                         ])
#                         text_parts.append(f"[表格{table_idx+1}]\n{table_text}")
        
#         if text_parts:
#             full_text = "\n\n".join(text_parts)
#             logger.info(f"✅ PDF解析完成(pdfplumber): {len(text_parts)}个文本块")
#             return full_text
            
#     except ImportError:
#         logger.error("pdfplumber 也未安装。请执行: pip install PyMuPDF pdfplumber")
#     except Exception as e:
#         logger.error(f"PDF解析失败: {e}")
    
#     return f"[PDF解析失败: {file_path}]"


# 从 Word 中提取文字
# def extract_text_from_word(file_path: str) -> str:
#     """
#     从 Word 文件中提取文字
    
#     支持 .docx（主流）和 .doc（旧格式）
    
#     生产环境推荐：
#     - python-docx: .docx 文件
#     - python-docx2txt: 更简单的接口，提取纯文本
    
#     安装：pip install python-docx python-docx2txt
#     """
#     logger.info(f"📝 解析Word: {file_path[:50]}...")
    
#     text_parts = []
    
#     try:
        
#         doc = Document(file_path)
        
#         # 提取段落
#         for para in doc.paragraphs:
#             if para.text.strip():
#                 text_parts.append(para.text)
        
#         # 提取表格
#         for table_idx, table in enumerate(doc.tables):
#             table_text = []
#             for row in table.rows:
#                 row_text = " | ".join([cell.text for cell in row.cells])
#                 table_text.append(row_text)
#             text_parts.append(f"[表格{table_idx+1}]\n" + "\n".join(table_text))
        
#         full_text = "\n\n".join(text_parts)
#         logger.info(f"✅ Word解析完成: {len(full_text)}字符")
#         return full_text
        
#     except ImportError:
#         logger.error("python-docx 也未安装。请执行: pip install python-docx docx2txt")
#     except Exception as e:
#         logger.error(f"Word解析失败: {e}")
    
#     return f"[Word解析失败: {file_path}]"

# 从txt中提取文字

# def extract_text_from_txt(file_path: str) -> str:
#     """
#     从纯文本文件中读取文字
    
#     支持 .txt, .md, .csv 等
#     自动尝试多种编码（UTF-8, GBK, GB2312）
#     """
#     logger.info(f"📃 读取文本文件: {file_path[:50]}...")
    
#     # 常见的中文编码顺序
#     encodings = ['utf-8', 'gbk', 'gb2312', 'gb18030', 'latin-1']
    
#     for encoding in encodings:
#         try:
#             with open(file_path, 'r', encoding=encoding) as f:
#                 text = f.read()
#             logger.info(f"✅ 文本文件读取成功，编码: {encoding}, {len(text)}字符")
#             return text
#         except UnicodeDecodeError:
#             continue
#         except Exception as e:
#             logger.error(f"读取失败({encoding}): {e}")
#             continue
    
#     return f"[文本文件读取失败，编码不支持: {file_path}]"



def intake_statement(state: CaseState) -> dict:
    """
    节点：倾听与理解（纯文字版）
    
    从 state.user_inputs 中提取所有 text 类型的内容，
    合并后交给大模型梳理事实。
    """
    logger.info("\n" + "=" * 60)
    logger.info("【阶段一】倾听与理解")
    logger.info("=" * 60)
    
    # ----- 第一步：从 user_inputs 中提取所有文字 -----
    user_inputs = state.get("user_inputs", [])
    
    if not user_inputs:
        logger.warning("没有接收到任何用户输入")
        return {
            "structured_facts": "",
            "missing_facts": "未接收到任何输入",
            "follow_up_questions": ["请描述一下你遇到了什么问题"],
            "case_type": None,
            "dispute_type": None,
            "current_stage": "阶段一：等待输入",
            "messages": [AIMessage(content="我没有收到你的描述。请告诉我发生了什么，我来帮你理一理。")]
        }
    
    # 提取所有文字内容
    text_parts = []
    for item in user_inputs:
        if item.get("input_type") == "text":
            content = item.get("content", "")
            if content.strip():
                text_parts.append(content)
    
    if not text_parts:
        logger.warning("输入中没有文字内容")
        return {
            "structured_facts": "",
            "missing_facts": "未接收到文字内容",
            "follow_up_questions": ["请用文字描述你遇到的问题"],
            "case_type": None,
            "dispute_type": None,
            "current_stage": "阶段一：等待文字输入",
            "messages": [AIMessage(content="请用文字告诉我发生了什么，我会认真听。")]
        }
    
    combined_text = "\n\n".join(text_parts)
    logger.info(f"📝 合并文字长度: {len(combined_text)} 字符")
    
    # ----- 第二步：用大模型梳理事实 -----
    system_prompt = """
你叫"法杖"，是一个帮助普通人理解法律问题的AI助手。

你的用户是一位没有法律知识的人，他用大白话讲述了自己的遭遇。
请你认真倾听，然后完成以下工作：

1. 用"时间顺序"梳理出一个清晰的事件时间线
   - 每一条包含：大致时间 + 发生了什么
   - 用普通人能懂的话写，不要用法言法语

2. 发现缺失的关键信息
   - 这些缺失的信息可能对法律判断至关重要
   - 但是否补充由用户决定，你只负责指出

3. 生成3-5个追问
   - 温柔地提问，像朋友在关心，不像审问
   - 帮助用户回忆更多细节

4. 初步判断案件类型
   - 民事还是刑事？
   - 更具体的类型：合同纠纷、侵权纠纷、婚姻家庭、劳动争议等

重要原则：
- 不评价用户做得对不对
- 不吓唬用户说"你这很严重"
- 不确定的事不瞎猜，明确说"这可能是什么，但需要更多信息确认"

请严格以 JSON 格式返回，不要包含其他内容：
{
  "timeline": [
    {"time": "大概什么时间", "event": "发生了什么"}
  ],
  "missing_info": "缺失的关键信息是什么，为什么重要",
  "follow_up_questions": ["追问1", "追问2", "追问3"],
  "case_type": "民事",
  "dispute_type": "合同纠纷"
}
"""
    
    user_message = f"用户的陈述：\n\n{combined_text}"
    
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
        logger.info("✅ 大模型返回解析成功")
        
    except json.JSONDecodeError:
        logger.warning("⚠️ JSON解析失败，使用原始文本")
        result = {
            "timeline": [{"time": "待梳理", "event": response.content[:200]}],
            "missing_info": "信息不足，无法完整分析",
            "follow_up_questions": ["请重新描述一下你的情况"],
            "case_type": "民事",
            "dispute_type": "待确定"
        }
    
    # ----- 第四步：格式化输出给用户看的消息 -----
    timeline = result.get("timeline", [])
    timeline_str = "\n".join([
        f"  • {item.get('time', '')}：{item.get('event', '')}"
        for item in timeline
    ]) if timeline else "（信息不足，未能梳理出完整时间线）"
    
    questions = result.get("follow_up_questions", [])
    questions_str = "\n".join([
        f"  {i+1}. {q}" for i, q in enumerate(questions)
    ]) if questions else ""
    
    user_message = f"""我听完了你的讲述，帮你理了一下。

📅 **事情是这样发生的：**
{timeline_str}

⚖️ **初步判断：**
这可能是一个{result.get('case_type', '民事')}案件，具体属于{result.get('dispute_type', '待确定')}。

⚠️ **目前还不太清楚的是：**
{result.get('missing_info', '')}

🤔 **我还想了解一下：**
{questions_str}

你可以继续补充，也可以问我法律方面的问题。"""
    
    logger.info(f"✅ 阶段一完成。案件类型: {result.get('case_type')}-{result.get('dispute_type')}")
    
    
    # ----- 第五步：返回状态更新 -----
    return {
        "structured_facts": timeline_str,
        "missing_facts": result.get("missing_info", ""),
        "follow_up_questions": result.get("follow_up_questions", []),
        "case_type": result.get("case_type", "民事"),
        "dispute_type": result.get("dispute_type", "待确定"),
        "current_stage": "阶段一完成",
        "messages": [AIMessage(content=user_message)]
    }
