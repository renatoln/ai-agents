import json
from openai import OpenAI
from dotenv import load_dotenv

# 0. Carrega as variáveis do arquivo .env
load_dotenv()

client = OpenAI()

# 1. DEFINIÇÃO DAS FERRAMENTAS (O mundo externo)
# Simulando um banco de dados com dois cenários distintos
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

def consultar_pedido(id_pedido: str) -> str:
    return json.dumps(DB_PEDIDOS.get(id_pedido, {"erro": "Pedido não encontrado"}))

def consultar_transacao(id_transacao: str) -> str:
    return json.dumps(DB_TRANSACOES.get(id_transacao, {"erro": "Transação não encontrada"}))

# Mapa para o harness executar a função escolhida pelo modelo
FERRAMENTAS_DISPONIVEIS = {
    "consultar_pedido": consultar_pedido,
    "consultar_transacao": consultar_transacao,
}

# Esquema das tools enviado ao LLM
tools_schema = [
    {
        "type": "function",
        "function": {
            "name": "consultar_pedido",
            "description": "Busca os dados e a lista de IDs de transações de um pedido.",
            "parameters": {
                "type": "object",
                "properties": {"id_pedido": {"type": "string"}},
                "required": ["id_pedido"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "consultar_transacao",
            "description": "Busca os detalhes e o status de uma transação específica.",
            "parameters": {
                "type": "object",
                "properties": {"id_transacao": {"type": "string"}},
                "required": ["id_transacao"],
            },
        },
    },
]

# 2. O HARNESS (Loop de Execução Não-Determinístico)
def executar_agente(pergunta_usuario: str, max_iteracoes: int = 10):
    # Memória de curto prazo (histórico da execução)
    mensagens = [
        {
            "role": "system",
            "content": (
                "Você é um auditor financeiro. Para responder sobre um pedido, "
                "consulte o pedido e verifique o status de TODAS as transações vinculadas a ele "
                "antes de dar a resposta final."
            ),
        },
        {"role": "user", "content": pergunta_usuario},
    ]

    iteracao = 0
    while iteracao < max_iteracoes:
        iteracao += 1
        print(f"\n--- Iteração {iteracao} ---")

        # O Modelo percebe o estado atual e decide a próxima ação
        resposta = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=mensagens,
            tools=tools_schema,
        )
        msg_assistente = resposta.choices[0].message
        mensagens.append(msg_assistente) # sempre há uma concatenação de mensagens, para que seja enviado o contexto completo ao LLM

        # Condição de parada: o LLM decidiu que já tem evidências suficientes
        if not msg_assistente.tool_calls:
            print("🤖 Resposta Final:", msg_assistente.content)
            return

        # Execução das ferramentas solicitadas pelo LLM
        for tool_call in msg_assistente.tool_calls:
            nome_funcao = tool_call.function.name
            argumentos = json.loads(tool_call.function.arguments)
            print(f"🛠️ Agente chamou: {nome_funcao}({argumentos})")

            # O harness executa a ação no mundo real e coleta a observação
            resultado = FERRAMENTAS_DISPONIVEIS[nome_funcao](**argumentos)
            print(f"📥 Observação: {resultado}")

            # Atualiza a memória com o resultado da ferramenta
            mensagens.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": resultado,
            })

    print("⚠️ Limite de iterações atingido!")

# Adicione estas linhas no final do arquivo:
if __name__ == "__main__":
    print("=== TESTE 1: Pedido Simples (1 transação) ===")
    executar_agente("Analise o pedido PED-100")

    print("\n=== TESTE 2: Pedido Complexo (3 transações) ===")
    executar_agente("Analise o pedido PED-200")