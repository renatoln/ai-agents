import logging
import os
import sys

from anthropic import APIError, AsyncAnthropic
from mcp.server.mcpserver import MCPServer

# Em servidores stdio, stdout é reservado ao protocolo MCP.
# Logs devem ir para stderr, senão corrompem a comunicação.
logging.basicConfig(level=logging.INFO, stream=sys.stderr)
log = logging.getLogger("MeuServidorLocal")

MODELO = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-5-5")
MAX_CARACTERES = 50_000

# No mcp 2.x, FastMCP virou MCPServer. Mantenha o nome posicional e passe o resto
# por palavra-chave (a ordem dos parâmetros posicionais mudou na v2).
mcp = MCPServer("MeuServidorLocal", version="1.0.0")

# Cliente criado uma única vez e reutilizado (lazy, para não falhar na inicialização
# caso a chave ainda não esteja configurada).
_client: AsyncAnthropic | None = None


def _get_client() -> AsyncAnthropic | None:
    global _client
    if _client is None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            return None
        _client = AsyncAnthropic(api_key=api_key)
    return _client


@mcp.tool()
def somar(a: float, b: float) -> float:
    """Soma dois números (inteiros ou decimais)."""
    return a + b


@mcp.tool()
async def resumir_com_haiku(texto: str) -> str:
    """Usa a API da Anthropic para resumir um texto em uma frase curta."""
    texto = texto.strip()
    if not texto:
        return "Erro: o texto está vazio."
    if len(texto) > MAX_CARACTERES:
        return f"Erro: texto muito longo (máximo de {MAX_CARACTERES} caracteres)."

    client = _get_client()
    if client is None:
        return "Erro: ANTHROPIC_API_KEY não configurada no ambiente."

    try:
        resposta = await client.messages.create(
            model=MODELO,
            max_tokens=400,
            # Sem pensamento estendido: com ele, o orçamento de tokens pode ser
            # consumido antes de sair qualquer bloco de texto.
            thinking={"type": "disabled"},
            system="Você resume textos em uma única frase curta, no mesmo idioma do texto.",
            messages=[{"role": "user", "content": texto}],
        )
    except APIError as e:
        log.exception("Falha ao chamar a API da Anthropic")
        return f"Erro ao chamar a API da Anthropic: {e}"

    # Diagnóstico: registra em stderr o motivo de parada e os tipos de bloco recebidos.
    tipos = [b.type for b in resposta.content]
    log.info("stop_reason=%s blocos=%s", resposta.stop_reason, tipos)

    # Concatena apenas blocos de texto (a resposta pode ter outros tipos de bloco).
    resumo = "".join(b.text for b in resposta.content if b.type == "text").strip()
    if not resumo:
        return (
            "Erro: a API não retornou texto "
            f"(stop_reason={resposta.stop_reason}, blocos={tipos})."
        )
    return resumo


if __name__ == "__main__":
    # Roda o servidor via stdio, usado pelo Claude Desktop
    mcp.run(transport="stdio")
