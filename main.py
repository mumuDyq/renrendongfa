"""
入口：构建图并运行
"""
import os
import sqlite3
from loguru import logger

from langgraph.graph import StateGraph,END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage

from state import CaseState
from nodes.intake import intake_statement
from nodes.legal import legal_analysis

def build_graph():
    """
    构建法杖工作流图
    """
    builder = StateGraph(CaseState)

    # 添加节点
    builder.add_node("intake", intake_statement)          # 阶段一：倾听与理解
    builder.add_node("legal_analysis", legal_analysis)    # 阶段二：法律翻译与权利分析
    
    # 设置边：阶段一 → 阶段二 → 结束
    builder.set_entry_point("intake")
    builder.add_edge("intake", "legal_analysis")
    builder.add_edge("legal_analysis", END)

    # 编译 （带检查点持久化）
    checkpointer = MemorySaver()

    return builder.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    if not os.getenv("DASHSCOPE_API_KEY"):
        logger.error("请设置DASHSCOPE_API_KEY")
        exit(1)

    if not os.getenv("TAVILY_API_KEY"):
        logger.warning("⚠️ TAVILY_API_KEY 未设置，法律搜索将不可用")
        logger.warning("  免费获取: https://tavily.com")

    graph = build_graph()

    # 一个普通人的遭遇
    user_case="""
    我是安徽安庆人
    我和我的丈夫在农村建造了一个房子，
    房子是由我和丈夫两个人建造的，所花的钱都是由我们掏的，
    建造过程中邻居和一个来帮忙的亲戚可以证明，
    几年前我的丈夫逝世了，
    我有两个儿子，
    大儿子和大儿媳在江苏定居，逢年过节才回来，
    小儿子和小儿媳住在我和丈夫建造的房子里，
    小儿子在小儿媳跟前没有话语权，
    小儿媳想将我赶出这座房子，不让我入住，也不让我使用里面的东西，
    我能怎么办？
    """

    print("\n" + "=" * 60)
    print("  法杖（LawStaff）- 纯文字版")
    print("=" * 60)
    print(f"\n📝 案情陈述：\n{user_case}\n")
    print("=" * 60)

    config = {"configurable":{"thread_id":"case_001"}}

    result = graph.invoke(
        {
            "messages":[HumanMessage(content=user_case)],
            "user_name":"张三",
            "user_inputs":[
                {"input_type":"text","content":user_case}
            ],
            "current_stage":"开始",
            "route":"",
            "user_confirmed":False,
            "need_more_info":False
        },
        config
    )
    print("\n" + "=" * 60)
    print("  法杖返回")
    print("=" * 60)



    # 打印所有 AI 消息
    print("\n" + "=" * 60)
    print("  法杖返回")
    print("=" * 60)
    
    for msg in result.get("messages", []):
        if hasattr(msg, "content") and msg.content and msg.type == "ai":
            print(f"\n{msg.content}\n")
            print("-" * 40)
    
    print(f"\n📊 状态摘要：")
    print(f"  案件类型: {result.get('case_type')} - {result.get('dispute_type')}")
    print(f"  胜诉可能性: {result.get('winning_probability')}")
    print(f"  当前阶段: {result.get('current_stage')}")
