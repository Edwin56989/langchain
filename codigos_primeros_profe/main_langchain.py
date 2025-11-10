from langchain.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.memory import ConversationBufferMemory
import os
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

# Configurar el modelo Gemini (usa un modelo válido)
llm = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    temperature=0.7,
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# Crear memoria para la conversación
memory = ConversationBufferMemory(return_messages=True)

# Crear la plantilla del prompt
prompt = ChatPromptTemplate.from_template("""
Eres un asistente útil y amigable. Mantén una conversación natural.

Historial de conversación:
{history}
Usuario: {human_input}
Asistente:
""")

# Nueva forma recomendada de encadenar componentes
conversation_chain = prompt | llm

# Función de conversación
def chat_with_assistant():
    print("¡Hola! Soy tu asistente IA con Gemini. Escribe 'salir' para terminar la conversación.\n")
    history = ""

    while True:
        user_input = input("Tú: ")

        if user_input.lower() == "salir":
            print("¡Hasta luego!")
            break

        try:
            # Ejecutar la cadena
            response = conversation_chain.invoke({
                "history": history,
                "human_input": user_input
            })

            # Extraer texto de la respuesta
            message = response.content if hasattr(response, "content") else str(response)
            print(f"Asistente: {message}\n")

            # Actualizar historial
            history += f"Usuario: {user_input}\nAsistente: {message}\n"

        except Exception as e:
            print(f"Error: {e}\n")

# Ejecutar la conversación
if __name__ == "__main__":
    chat_with_assistant()


