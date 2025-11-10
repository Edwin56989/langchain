import os, json
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain.memory import ConversationBufferMemory
from dotenv import load_dotenv

# --- Funciones de persistencia ---
def guardar_memoria():
    """Guarda el historial en JSON serializando solo texto."""
    data = memory.load_memory_variables({})
    # Convertir los mensajes en texto plano
    history_text = []
    for msg in data.get("history", []):
        if hasattr(msg, "type") and hasattr(msg, "content"):
            history_text.append({"type": msg.type, "content": msg.content})
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump({"history": history_text}, f, ensure_ascii=False, indent=2)

def cargar_memoria():
    """Carga la memoria desde el archivo JSON si existe."""
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            for msg in data.get("history", []):
                if msg["type"] == "human":
                    memory.chat_memory.add_user_message(msg["content"])
                elif msg["type"] == "ai":
                    memory.chat_memory.add_ai_message(msg["content"])

# --- Función para detectar si es información nueva ---
def es_informacion_nueva(texto):
    """Detecta si el usuario está proporcionando información nueva"""
    palabras_clave = ["soy", "me llamo", "mi nombre es", "tengo", "vivo en", 
                     "mi color favorito es", "me gusta", "odio", "prefiero"]
    texto_lower = texto.lower()
    return any(palabra in texto_lower for palabra in palabras_clave)

# --- Ejecutar con memoria persistente ---
def ejecutar_con_memoria(texto):
    """Ejecuta el modelo conservando memoria entre sesiones."""
    
    # Bloquear llamadas con información nueva
    if es_informacion_nueva(texto):
        return "Lo siento, no puedo aceptar nueva información en este momento. Solo puedo responder preguntas sobre la información que ya tengo en mi memoria."
    
    history = memory.load_memory_variables({}).get("history", [])
    chain = prompt | llm
    response = chain.invoke({"history": history, "input": texto})
    memory.save_context({"input": texto}, {"output": response.content})
    guardar_memoria()  # 🔄 Guarda después de cada interacción
    return response.content.strip()

# --- Configuración ---
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

# Modelo
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)

# Prompt con memoria
prompt = ChatPromptTemplate.from_messages([
    ("system", "Eres un asistente amable que recuerda toda la conversación anterior."),
    ("placeholder", "{history}"),
    ("human", "{input}")
])

# Archivo donde se guardará la memoria
MEMORY_FILE = "memoria.json"

# Crear memoria
memory = ConversationBufferMemory(return_messages=True)

# Cargar memoria previa
cargar_memoria()

# --- Prueba con bloqueo ---
print("=== PRUEBAS CON BLOQUEO DE INFORMACIÓN NUEVA ===")

# Intentar agregar información nueva (será bloqueado)
print("\n1. Intentando agregar información nueva:")
print("Usuario: Mi color favorito es el azul")
print("Asistente:", ejecutar_con_memoria("Mi color favorito es el azul"))

# Preguntas sobre información existente (funcionarán)
print("\n2. Preguntando sobre información en memoria:")
print("Usuario: ¿Cómo me llamo?")
print("Asistente:", ejecutar_con_memoria("¿Cómo me llamo?"))

print("\n3. Otra pregunta sobre lo conversado:")
print("Usuario: ¿Qué sabes sobre mí?")
print("Asistente:", ejecutar_con_memoria("¿Qué sabes sobre mí?"))

# Intentar más información nueva
print("\n4. Intentando agregar más información:")
print("Usuario: Tengo 23 años")
print("Asistente:", ejecutar_con_memoria("Tengo 23 años"))

# Pregunta general
print("\n5. Pregunta general permitida:")
print("Usuario: ¿Cómo estás?")
print("Asistente:", ejecutar_con_memoria("¿Cómo estás?"))