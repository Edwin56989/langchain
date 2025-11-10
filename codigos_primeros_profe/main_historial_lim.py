from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory
from dotenv import load_dotenv
import os


# Cargar variables del archivo .env
load_dotenv()

# Obtener la clave API desde las variables de entorno
api_key = os.getenv("GOOGLE_API_KEY")

# Verifica que esté cargada
if not api_key:
    raise ValueError("La variable GOOGLE_API_KEY no está definida en el archivo .env")

# Crear el modelo LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7,
    google_api_key=api_key  # Puedes pasarla directamente
)

# Memoria para el historial de conversación
memory = ConversationBufferMemory()

# Cadena de conversación
conversation = ConversationChain(
    llm=llm,
    memory=memory,
    verbose=True
)

# Contador de preguntas
pregunta_count = 0
MAX_PREGUNTAS = 5

# Bucle de conversación
print("Chat con Gemini (LangChain + .env). Escribe 'salir' para terminar.")
print(f"Límite: {MAX_PREGUNTAS} preguntas\n")

while True:
    # Verificar si se alcanzó el límite
    if pregunta_count >= MAX_PREGUNTAS:
        print("\n" + "="*50)
        print("¡Se ha alcanzado el límite de 5 preguntas!")
        print("Gracias por usar el chat. ¡Hasta pronto!")
        print("="*50)
        break
    
    mensaje = input("Tú: ")
    
    # Verificar si el usuario quiere salir
    if mensaje.lower() in ["salir", "exit"]:
        print("\n¡Hasta pronto!")
        break

    # Incrementar contador y obtener respuesta
    pregunta_count += 1
    respuesta = conversation.predict(input=mensaje)
    print("Gemini:", respuesta)
    
    # Mostrar contador actual
    print(f"[Pregunta {pregunta_count}/{MAX_PREGUNTAS}]\n")
