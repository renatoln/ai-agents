from google import genai
from dotenv import load_dotenv
import os

# Carrega as variáveis do arquivo .env
load_dotenv()

# Inicializa o cliente Gemini
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# Define o prompt
prompt = "Informe quantos títulos o Flamengo tem no Brasileirão."

# Envia a requisição ao modelo
response = client.models.generate_content(
    model="gemini-3.8-flash",
    contents=prompt
)

# Exibe a resposta
print(response.text)

