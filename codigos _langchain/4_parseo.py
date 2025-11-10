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

# Cargar la API Key
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

# Modelo
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)

# Prompt adaptado al fútbol
prompt = PromptTemplate.from_template(
    "Explica en una oración breve y clara las posiciones en el campo de fútbol (soccer)."
)

# Parser para obtener texto limpio
parser = StrOutputParser()

# Encadenamiento moderno (RunnableSequence)
chain = prompt | llm | parser

# Ejecutar (no requiere texto adicional porque el prompt ya define el tema)
resultado = chain.invoke({})

print(resultado)
