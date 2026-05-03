 # 主Agent节点
# import sys
# import os
# sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import llm

print("大模型: 你好！我是AI助手，有什么我可以帮助你的吗？")

while True:
    # 获取用户输入
    user_input = input("你: ")
    
    # 检查是否要退出
    if user_input.lower() in ['退出', 'exit', 'quit', '再见']:
        print("大模型: 再见！很高兴能和你聊天。")
        break
    
    # 调用大模型
    response = llm.invoke(user_input)
    print(f"大模型: {response.content}")