from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain
from dotenv import load_dotenv
import logging

# Suprimir warnings
logging.getLogger('absl').setLevel(logging.ERROR)

load_dotenv()
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)

# Crear memoria para demostrar la funcionalidad
memory = ConversationBufferMemory()
conversation = ConversationChain(
    llm=llm,
    memory=memory,
    verbose=False
)

# Ejemplo de uso con bucle CORREGIDO (5 iteraciones)
for i in range(5):
    try:
        respuesta = conversation.predict(input=f"Explica brevemente qué es la inteligencia artificial en {i+1} líneas")
        print(f"Respuesta {i+1}: {respuesta}\n")
    except Exception as e:
        print(f"Error: {e}")