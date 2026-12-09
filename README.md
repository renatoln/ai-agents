# 1. Cria a nova venv
python3 -m venv .venv

# 2. Ativa o ambiente
source .venv/bin/activate

# 3. Instala apenas os pacotes essenciais
pip install --upgrade pip
pip install langchain langchain-openai langchain-google-genai python-dotenv

## 3.1 instala via requirements
pip install -r requirements.txt

# Desativar e remover
deactivate
rm -rf .venv