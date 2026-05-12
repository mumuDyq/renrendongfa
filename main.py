"""
法杖（LawStaff）- 完整版入口
六个阶段：倾听 → 法律分析 → 证据建构 → 文书生成 → 庭审模拟 → 材料打包
"""
import os
import sqlite3
from loguru import logger

from langgraph.graph import StateGraph,END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage

from state import CaseState

from masterAgent import master_agent
from nodes.intake import intake_statement
from nodes.legal import legal_analysis
from nodes.evidence import evidence_analysis
from nodes.complaint import generate_complaint
from nodes.simulation import trial_simulation
from nodes.finalPack import final_pack

def build_graph():
    """
    构建法杖工作流图
    """
    builder = StateGraph(CaseState)

    # 添加节点
    builder.add_node("master_agent", master_agent)
    builder.add_node("intake", intake_statement)
    builder.add_node("legal_analysis", legal_analysis)
    builder.add_node("evidence_analysis", evidence_analysis)
    builder.add_node("complaint", generate_complaint)
    builder.add_node("simulation", trial_simulation)
    builder.add_node("final_pack", final_pack)

    # ---- 入口：人民走进来 → 先去阶段一 ----
    builder.set_entry_point("intake")

    # ---- 每个阶段完成后 → 回到主Agent ----
    builder.add_edge("intake", "master_agent")
    builder.add_edge("legal_analysis", "master_agent")
    builder.add_edge("evidence_analysis", "master_agent")
    builder.add_edge("complaint", "master_agent")
    builder.add_edge("simulation", "master_agent")
    builder.add_edge("final_pack", END)  # 材料打包后直接结束


     # ---- 主Agent → 根据 route 字段分发 ----
    def route_after_master(state: CaseState) -> str:
        route = state.get("route", "")
        if route in ["save_and_exit", "archive", ""]:
            return END
        return route
    
    builder.add_conditional_edges(
        "master_agent",
        route_after_master,
        {
            "intake": "intake",
            "legal_analysis": "legal_analysis",
            "evidence_analysis": "evidence_analysis",
            "complaint": "complaint",
            "simulation": "simulation",
            "final_pack": "final_pack",
            END: END
        }
    )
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
    print("  法杖（LawStaff）- 完整版")
    print("  六个阶段：倾听 → 法律 → 证据 → 文书 → 模拟 → 打包")
    print("=" * 60)
    print(f"\n📝 案情陈述：\n{user_case}\n")
    print("=" * 60)
    
    config = {"configurable": {"thread_id": "case_001"}}
    
    result = graph.invoke(
        {
            "messages": [HumanMessage(content=user_case)],
            "user_name": "张三",
            "user_inputs": [{"input_type": "text", "content": user_case}],
            "current_stage": "开始",
            "route": "",
            "user_confirmed": False,
            "need_more_info": False
        },
        config
    )
    
    # 打印每个阶段的 AI 消息
    for msg in result.get("messages", []):
        if hasattr(msg, "content") and msg.content and msg.type == "ai":
            print(f"\n{msg.content[:200]}...")
            print("-" * 40)
    
    print(f"\n📊 最终状态：")
    print(f"  案件类型: {result.get('case_type')} - {result.get('dispute_type')}")
    print(f"  胜诉可能性: {result.get('winning_probability')}")
    print(f"  最终阶段: {result.get('current_stage')}")
    
    if result.get("final_package"):
        print(f"\n📦 完整材料包已生成，详见生成的 .md 文件")