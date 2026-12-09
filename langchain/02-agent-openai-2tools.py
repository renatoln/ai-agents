# pip install langchain langchain-openai
import json
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# 1. Carrega as variáveis do arquivo .env
load_dotenv()

# 1. BASE DE DADOS SIMULADA
DB_PEDIDOS = {
    "PED-100": {"cliente": "Ana", "transacoes": ["TX-1"]},
    "PED-200": {"cliente": "Carlos", "transacoes": ["TX-2", "TX-3", "TX-4"]},
}

DB_TRANSACOES = {
    "TX-1": {"status": "APROVADA", "valor": 150.00},
    "TX-2": {"status": "RECUSADA", "motivo": "Saldo insuficiente"},
    "TX-3": {"status": "RECUSADA", "motivo": "Suspeita de fraude"},
    "TX-4": {"status": "APROVADA", "valor": 320.00},
}

# 2. DEFINIÇÃO DAS FERRAMENTAS COM O DECORATOR @tool
# O LangChain lê as docstrings e os type hints para gerar o schema JSON automaticamente
@tool
def consultar_pedido(id_pedido: str) -> str:
    """Busca os dados e a lista de IDs de transações vinculadas a um pedido."""
    return json.dumps(DB_PEDIDOS.get(id_pedido, {"erro": "Pedido não encontrado"}))

@tool
def consultar_transacao(id_transacao: str) -> str:
    """Busca os detalhes e o status de uma transação específica."""
    return json.dumps(DB_TRANSACOES.get(id_transacao, {"erro": "Transação não encontrada"}))

ferramentas = [consultar_pedido, consultar_transacao]

# 3. CRIAÇÃO DO AGENTE (O Harness pronto do LangChain)
modelo = ChatOpenAI(model="gpt-4o-mini", temperature=0)

agente = create_agent(
    model=modelo,
    tools=ferramentas,
    system_prompt=(
        "Você é um auditor financeiro. Para responder sobre um pedido, "
        "consulte o pedido e verifique o status de TODAS as transações vinculadas a ele "
        "antes de dar a resposta final."
    ),
)

# 4. EXECUÇÃO E OBSERVAÇÃO DO LOOP NÃO-DETERMINÍSTICO
def testar_pedido(pergunta: str):
    print(f"\n{'='*50}\nPergunta: {pergunta}\n{'='*50}")
    
    # O método .stream() permite enxergar cada passo do loop em tempo real
    for evento in agente.stream(
        {"messages": [{"role": "user", "content": pergunta}]},
        stream_mode="updates",
    ):
        for no, dados in evento.items():
            ultima_msg = dados["messages"][-1]
            
            # Quando o nó do modelo decide chamar ferramentas
            if hasattr(ultima_msg, "tool_calls") and ultima_msg.tool_calls:
                for tc in ultima_msg.tool_calls:
                    print(f"🛠️ [Nó LLM] Solicitou tool: {tc['name']}({tc['args']})")
            
            # Quando o nó de ferramentas devolve a observação
            elif ultima_msg.type == "tool":
                print(f"📥 [Nó Tool] Retornou ({ultima_msg.name}): {ultima_msg.content}")
            
            # Quando o LLM encerra o loop com a resposta final
            elif ultima_msg.content:
                print(f"🤖 [Resposta Final]: {ultima_msg.content}")

# Executando os dois cenários
testar_pedido("Analise o pedido PED-100")
testar_pedido("Analise o pedido PED-200")