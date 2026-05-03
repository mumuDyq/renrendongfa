"""
法律搜索工具
"""
"""
法律搜索工具

负责：
1. 搜索中国法律法规（民法典、刑法、诉讼法等）
2. 搜索相似判例
3. 格式化搜索结果，返回给大模型分析

使用 Tavily 联网搜索（每月 1000 次免费）
需要设置环境变量：export TAVILY_API_KEY="tvly-xxx"
免费获取：https://tavily.com
"""

import os
from loguru import logger
from langchain_tavily import TavilySearch
from langchain_core.tools import tool


# ============================================================
# 初始化 Tavily 搜索客户端
# ============================================================

_tavily_tool = None

def get_tavily_tool():
    """延迟初始化 Tavily（避免导入时就检查环境变量）"""
    global _tavily_tool
    
    if _tavily_tool is not None:
        return _tavily_tool
    
    api_key = os.getenv("TAVILY_API_KEY")
    
    if not api_key:
        logger.warning("⚠️ TAVILY_API_KEY 未设置。法律搜索功能不可用。")
        logger.warning("   免费获取: https://tavily.com")
        logger.warning("   设置方法: export TAVILY_API_KEY='tvly-xxx'")
        return None
    
    _tavily_tool = TavilySearch(
        max_results=3,
        search_depth="advanced",
        api_key=api_key
    )
    
    logger.info("✅ Tavily 搜索已初始化")
    return _tavily_tool


# ============================================================
# 搜索函数
# ============================================================

def search_law(query: str) -> str:
    """
    搜索中国法律法规和相关判例
    
    参数:
        query: 搜索关键词（如"合伙合同纠纷 民法典 亏损分担"）
    
    返回:
        str: 格式化的搜索结果
    """
    tool = get_tavily_tool()
    
    if tool is None:
        return "[法律搜索不可用：TAVILY_API_KEY 未设置]"
    
    # 限定搜索范围：优先政府网站和法院网站
    full_query = f"中国法律 {query} 民法典 判例 site:gov.cn OR site:court.gov.cn"
    
    logger.info(f"🔍 法律搜索: {query[:60]}...")
    
    try:
        results = tool.invoke(full_query)
        
        if not results:
            logger.warning("⚠️ 搜索无结果")
            return "未找到相关法律信息。请尝试更换关键词。"
        
        # 格式化搜索结果
        formatted = []
        for i, r in enumerate(results):
            title = r.get('content', '')[:300]  # 截断过长内容
            url = r.get('url', 'N/A')
            formatted.append(
                f"结果 {i+1}:\n"
                f"内容: {title}\n"
                f"来源: {url}"
            )
        
        result_text = "\n---\n".join(formatted)
        logger.info(f"✅ 搜索完成，共 {len(results)} 条结果")
        
        return result_text
        
    except Exception as e:
        error_msg = f"搜索失败: {str(e)}"
        logger.error(f"❌ {error_msg}")
        return f"[{error_msg}]"


def search_law_by_category(case_type: str, dispute_type: str) -> str:
    """
    根据案件类型，自动构建搜索查询
    
    参数:
        case_type: 民事/刑事/行政
        dispute_type: 合同纠纷/侵权纠纷/婚姻家庭/劳动争议...
    
    返回:
        str: 格式化的搜索结果
    """
    queries = []
    
    # 根据纠纷类型构建不同的搜索词
    if "合同" in dispute_type or "合伙" in dispute_type:
        queries.append(f"{dispute_type} 民法典 合同编 违约责任 构成要件")
        queries.append(f"{dispute_type} 判例 法院判决 2024")
        queries.append(f"{dispute_type} 证据要求 举证责任")
    
    elif "侵权" in dispute_type:
        queries.append(f"{dispute_type} 民法典 侵权责任编 赔偿标准")
        queries.append(f"{dispute_type} 判例 损害赔偿 2024")
    
    elif "婚姻" in dispute_type or "离婚" in dispute_type:
        queries.append(f"{dispute_type} 民法典 婚姻家庭编 财产分割")
        queries.append(f"{dispute_type} 判例 子女抚养 2024")
    
    elif "劳动" in dispute_type or "劳动" in dispute_type:
        queries.append(f"{dispute_type} 劳动合同法 经济补偿 赔偿")
        queries.append(f"{dispute_type} 判例 劳动仲裁 2024")
    
    else:
        # 通用搜索
        queries.append(f"{dispute_type} {case_type} 法律规定 构成要件")
        queries.append(f"{dispute_type} 判例 法院裁判 2024")
    
    # 执行搜索
    all_results = []
    for query in queries:
        result = search_law(query)
        all_results.append(f"## 搜索: {query}\n{result}")
    
    return "\n\n".join(all_results)


# ============================================================
# 工具定义（给 LangChain Agent 用）
# ============================================================


@tool
def law_search_tool(query: str) -> str:
    """
    搜索中国法律法规和判例。
    
    当需要查找具体法条内容、相似案例、或者确认法律适用时调用此工具。
    
    参数:
        query: 法律搜索关键词，如"合伙合同纠纷 民法典 亏损分担"
    
    返回:
        搜索结果文本，包含标题、摘要和来源链接
    """
    return search_law(query)