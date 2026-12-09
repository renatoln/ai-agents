import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

# 1. Carrega as variáveis do arquivo .env
load_dotenv()

print("1. Inicializando o modelo e agente...")

@tool
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    print(f"   -> [Tool executada] Consultando clima para: {city}")
    return f"It's always sunny in {city}!"

# 2. Instancia o LLM com o modelo correto sugerido pela API do Google
llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash")

# 3. Cria o agente
agent = create_agent(
    model=llm,
    tools=[get_weather],
    system_prompt="You are a helpful assistant",
)

print("2. Enviando requisição ao Gemini (aguarde a resposta)...")

# 4. Executa o agente
result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]}
)

print("\n--- Resposta Final ---")
print(result["messages"][-1].content)