from openai import OpenAI
from dotenv import load_dotenv

# 1. Carrega as variáveis do arquivo .env
load_dotenv()

# Inicializa o cliente
client = OpenAI()

# Define o prompt
prompt = "Informe quantos títulos o Flamengo tem no Brasileirão."

# Envia a requisição ao modelo
response = client.responses.create(
    model="gpt-6.2-astra",
    input=prompt
)

# Exibe a resposta
print(response.output_text)


