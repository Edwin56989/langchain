from langchain.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema.output_parser import StrOutputParser
from dotenv import load_dotenv
import os
import logging

# Silenciar logs
os.environ["GRPC_VERBOSITY"] = "NONE"
os.environ["GRPC_CPP_VERBOSITY"] = "NONE"
logging.getLogger("absl").setLevel(logging.ERROR)
logging.getLogger("grpc").setLevel(logging.ERROR)

# Cargar API Key
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

# Modelo
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)

# Prompts
prompt_resumen = PromptTemplate.from_template("Resume el siguiente texto: {input}")
prompt_traduccion = PromptTemplate.from_template("Tradúcelo al inglés: {input}")

# Cadena
chain = prompt_resumen | llm | prompt_traduccion | llm | StrOutputParser()

# Texto sobre fútbol
texto = """
El fútbol es el deporte más popular del mundo. Une a millones de personas,
despierta emociones intensas y enseña valores como el trabajo en equipo y la disciplina.
Las grandes competiciones como la Copa del Mundo inspiran a jóvenes de todo el planeta.
"""

# Ejecutar
resultado = chain.invoke(texto)
print(resultado)
