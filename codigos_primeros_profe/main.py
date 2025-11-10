from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv

#load environment variables from .env file
load_dotenv()

#inicializar modelo
llm= ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)

#realizar consulta
respuesta = llm.invoke("Resumen de el cadaver de la novia: ")
print(respuesta.content)  