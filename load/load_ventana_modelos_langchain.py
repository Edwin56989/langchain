from PyQt5 import QtWidgets, uic, QtCore
from PyQt5.QtCore import QPropertyAnimation
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate, ChatPromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain.schema.output_parser import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.runnables import RunnablePassthrough
import os
import json
import logging
from dotenv import load_dotenv

# Desactivar warnings de gRPC
os.environ["GRPC_VERBOSITY"] = "NONE"
os.environ["GRPC_CPP_VERBOSITY"] = "NONE"
logging.getLogger("absl").setLevel(logging.ERROR)
logging.getLogger("grpc").setLevel(logging.ERROR)


class Load_ventana_modelos_langchain(QtWidgets.QDialog):
    def __init__(self):
        super().__init__()
        uic.loadUi("Interfaces/ventana_modelos_langchain.ui", self)

        # --- Configuración inicial ---
        load_dotenv()
        self.llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)

        self.MEMORY_FILE = "memoria_langchain.json"
        self.INDEX_PATH = "faiss_local_index"

        # Flags
        self.rag_configured = False

        # Setup (intenta configurar pero no rompe si falla)
        self.setup_rag_system()
        self.setup_memory_system()

        # --- Configurar ventana ---
        try:
            self.setWindowFlag(QtCore.Qt.FramelessWindowHint)
            self.setWindowOpacity(1)
        except Exception:
            pass
        # conectar cerrar si existe
        if hasattr(self, "boton_cerrar"):
            self.boton_cerrar.clicked.connect(lambda: self.close())
        if hasattr(self, "frame_superior"):
            self.frame_superior.mouseMoveEvent = self.mover_ventana
        if hasattr(self, "boton_menu"):
            self.boton_menu.clicked.connect(self.mover_menu)

        # --- Cambiar páginas (con comprobación de existencia) ---
        self._connect_if_exists("pushButton", lambda: self._set_page_if_exists("page_1_limchain"))
        self._connect_if_exists("pushButton_2", lambda: self._set_page_if_exists("page_2_secuancialchain"))
        # Nota: en tu .ui el nombre de la página 3 puede variar; intentamos ambos nombres
        self._connect_if_exists("pushButton_3", lambda: self._set_page_if_exists("page_3_simplesequientialchain", alt="page_3_simplesequentialchain"))
        self._connect_if_exists("pushButton_4", lambda: self._set_page_if_exists("page_4_parseo"))
        self._connect_if_exists("pushButton_5", lambda: self._set_page_if_exists("page_5_variospasos"))
        self._connect_if_exists("pushButton_6", lambda: self._set_page_if_exists("page_6_memoria"))
        self._connect_if_exists("pushButton_7", lambda: self._set_page_if_exists("page_7_persistencia"))
        self._connect_if_exists("pushButton_8", lambda: self._set_page_if_exists("page_8_rag"))

        # --- Botones funcionales (con comprobación) ---
        self._connect_if_exists("boton_enviar", self.ejecutar_llmchain)
        self._connect_if_exists("boton_enviar_2", self.ejecutar_sequentialchain)
        self._connect_if_exists("boton_enviar_3", self.ejecutar_simplesequentialchain)
        self._connect_if_exists("boton_enviar_4", self.ejecutar_parseo)  # si existe
        self._connect_if_exists("boton_enviar_5", self.ejecutar_variospasos)
        self._connect_if_exists("boton_enviar_6", self.ejecutar_memoria)
        self._connect_if_exists("boton_enviar_7", self.ejecutar_persistencia)
        self._connect_if_exists("boton_enviar_8", self.ejecutar_rag)

    # ---------------------- HELPERS DE UI SEGUROS ----------------------
    def _connect_if_exists(self, widget_name, handler):
        """Conecta widget.clicked a handler si widget existe."""
        w = getattr(self, widget_name, None)
        if w is not None:
            try:
                w.clicked.connect(handler)
            except Exception:
                # Algunos widgets pueden ser botones con nombres distintos; intentar setProperty
                pass

    def _set_page_if_exists(self, page_name, alt=None):
        page = getattr(self, page_name, None)
        if page is None and alt:
            page = getattr(self, alt, None)
        if page is not None and hasattr(self, "stackedWidget"):
            try:
                self.stackedWidget.setCurrentWidget(page)
            except Exception:
                pass

    def _get_text(self, name):
        """Obtiene .text() desde QLineEdit/QTextEdit, devolviendo '' si no existe."""
        w = getattr(self, name, None)
        if w is None:
            return ""
        # QLineEdit / QTextEdit / QPlainTextEdit
        try:
            if hasattr(w, "text"):
                return w.text()
            if hasattr(w, "toPlainText"):
                return w.toPlainText()
        except Exception:
            pass
        return ""

    def _set_output(self, name, text, append=False):
        """Establece texto en widgets de salida (QPlainTextEdit, QTextEdit, QLabel)."""
        w = getattr(self, name, None)
        if w is None:
            # si no existe, imprimir por consola para depuración
            print(f"[UI OUTPUT {name}] {text}")
            return
        try:
            if hasattr(w, "setPlainText") and not append:
                w.setPlainText(text)
                return
            if hasattr(w, "append") and append:
                w.append(text)
                return
            if hasattr(w, "setText"):
                w.setText(text)
                return
        except Exception:
            # fallback
            try:
                w.setPlainText(str(text))
            except Exception:
                pass

    # ---------------------- CONFIGURACIONES ----------------------

    def setup_rag_system(self):
        """Configura el sistema RAG (no rompe si falta PDF)."""
        try:
            pdf_path = "documentos/Prueba.pdf"
            if not os.path.exists(pdf_path):
                self.rag_configured = False
                print(f"⚠️ PDF no encontrado en {pdf_path}")
                return

            loader = PyPDFLoader(pdf_path)
            pages = loader.load()

            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            docs = splitter.split_documents(pages)

            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

            if os.path.exists(self.INDEX_PATH):
                self.vectorstore = FAISS.load_local(self.INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
            else:
                self.vectorstore = FAISS.from_documents(docs, embedding=embeddings)
                # guardar índice local
                try:
                    self.vectorstore.save_local(self.INDEX_PATH)
                except Exception:
                    pass

            self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})

            template = """
            Usa el siguiente contexto para responder la pregunta del usuario.
            Si no hay suficiente información, responde: "No tengo información suficiente en el documento."

            Contexto:
            {context}

            Pregunta:
            {question}
            """
            prompt = ChatPromptTemplate.from_template(template)

            self.rag_chain = (
                {"context": self.retriever, "question": RunnablePassthrough()}
                | prompt
                | self.llm
            )
            self.rag_configured = True
            print("✅ Sistema RAG configurado correctamente")

        except Exception as e:
            print(f"Error configurando RAG: {e}")
            self.rag_configured = False

    def setup_memory_system(self):
        """Memoria persistente (no rompe si el archivo no existe)."""
        try:
            self.memory_persistente = ConversationBufferMemory(return_messages=True)
        except Exception:
            # fallback a memoria sin return_messages si no disponible
            self.memory_persistente = ConversationBufferMemory()
        self.cargar_memoria_persistente()

        self.prompt_persistente = ChatPromptTemplate.from_messages([
            ("system", "Eres un asistente amable que recuerda toda la conversación anterior."),
            ("placeholder", "{history}"),
            ("human", "{input}")
        ])

    def guardar_memoria_persistente(self):
        try:
            data = self.memory_persistente.load_memory_variables({})
            history_text = []
            for msg in data.get("history", []):
                if hasattr(msg, "type") and hasattr(msg, "content"):
                    history_text.append({"type": msg.type, "content": msg.content})
            with open(self.MEMORY_FILE, "w", encoding="utf-8") as f:
                json.dump({"history": history_text}, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Error guardando memoria: {e}")

    def cargar_memoria_persistente(self):
        try:
            if os.path.exists(self.MEMORY_FILE):
                with open(self.MEMORY_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for msg in data.get("history", []):
                        if msg["type"] == "human":
                            try:
                                self.memory_persistente.chat_memory.add_user_message(msg["content"])
                            except Exception:
                                pass
                        elif msg["type"] == "ai":
                            try:
                                self.memory_persistente.chat_memory.add_ai_message(msg["content"])
                            except Exception:
                                pass
                print("✅ Memoria persistente cargada")
        except Exception as e:
            print(f"Error cargando memoria: {e}")

    def es_informacion_nueva(self, texto):
        palabras_clave = ["soy", "me llamo", "mi nombre es", "tengo", "vivo en", "mi color favorito es", "me gusta"]
        texto_lower = texto.lower()
        return any(p in texto_lower for p in palabras_clave)

    # ---------------------- FUNCIONALIDADES ----------------------

    def ejecutar_llmchain(self):
        try:
            texto = self._get_text("input_limchain").strip()
            if not texto:
                self._set_output("output_response", "Por favor, escribe un tema.")
                return

            prompt = PromptTemplate(input_variables=["tema"], template="Explica brevemente sobre {tema} en el contexto del fútbol.")
            chain = prompt | self.llm
            respuesta = chain.invoke({"tema": texto})
            salida = getattr(respuesta, "content", str(respuesta))
            self._set_output("output_response", salida.strip())
        except Exception as e:
            self._set_output("output_response", f"Error: {e}")

    def ejecutar_sequentialchain(self):
        try:
            texto = self._get_text("input_secuancialchain").strip()
            if not texto:
                self._set_output("output_response_2", "Por favor, escribe un texto.")
                return

            prompt_resumen = PromptTemplate.from_template("Resume el siguiente texto: {input}")
            prompt_traduccion = PromptTemplate.from_template("Tradúcelo al inglés: {input}")

            # ejecutar de forma segura pasando dicts
            resumen_resp = (prompt_resumen | self.llm | StrOutputParser()).invoke({"input": texto})
            # resumen_resp puede ser string o un objeto; normalizar
            resumen = resumen_resp if isinstance(resumen_resp, str) else getattr(resumen_resp, "content", str(resumen_resp))

            traduccion_resp = (prompt_traduccion | self.llm | StrOutputParser()).invoke({"input": resumen})
            traduccion = traduccion_resp if isinstance(traduccion_resp, str) else getattr(traduccion_resp, "content", str(traduccion_resp))

            self._set_output("output_response_2", f"Resumen: {resumen}\n\nTraducción: {traduccion}")
        except Exception as e:
            self._set_output("output_response_2", f"Error: {e}")

    def ejecutar_simplesequentialchain(self):
        try:
            # Intentamos varios nombres para el input (según tu .ui)
            possible_inputs = ["input_simplesequentialchain", "input_simplesequientialchai", "input_simplesequientialchain"]
            texto = ""
            for name in possible_inputs:
                texto = self._get_text(name).strip()
                if texto:
                    break

            if not texto:
                self._set_output("output_response_3", "Por favor, escribe un texto.")
                return

            prompt_resumen = PromptTemplate.from_template("Resume: {input}")
            prompt_traduccion = PromptTemplate.from_template("Traduce al inglés: {input}")

            chain = prompt_resumen | self.llm | prompt_traduccion | self.llm
            # Aquí los prompts esperan {input}, así que pasamos dict
            resultado = chain.invoke({"input": texto})
            salida = getattr(resultado, "content", str(resultado))
            self._set_output("output_response_3", salida.strip())
        except Exception as e:
            self._set_output("output_response_3", f"Error: {e}")

    def ejecutar_parseo(self):
        try:
            # Ejecuta parseo automático; intentamos escribir en output_response_4 si existe
            self._set_output("output_response_4", "⏳ Procesando Parseo...")
            prompt = PromptTemplate.from_template("Explica en una oración breve y clara las posiciones en el campo de fútbol (soccer).")
            parser = StrOutputParser()
            chain = prompt | self.llm | parser
            resultado = chain.invoke({})
            salida = resultado if isinstance(resultado, str) else getattr(resultado, "content", str(resultado))
            self._set_output("output_response_4", salida)
        except Exception as e:
            self._set_output("output_response_4", f"Error en Parseo: {e}")

    def ejecutar_variospasos(self):
        try:
            texto = self._get_text("input_variospasos").strip()
            if not texto:
                texto = "El fútbol es un deporte que une al mundo y fomenta el trabajo en equipo."

            prompt1 = PromptTemplate.from_template("Resume el siguiente texto: {input}")
            prompt2 = PromptTemplate.from_template("Traduce el resumen al inglés: {input}")
            chain = prompt1 | self.llm | prompt2 | self.llm | StrOutputParser()
            resultado = chain.invoke({"input": texto})
            salida = resultado if isinstance(resultado, str) else getattr(resultado, "content", str(resultado))
            self._set_output("output_response_5", salida.strip())
        except Exception as e:
            self._set_output("output_response_5", f"Error: {e}")

    def ejecutar_memoria(self):
        try:
            texto = self._get_text("input_memoria").strip()
            if not texto:
                self._set_output("output_response_6", "Por favor, escribe algo.")
                return

            prompt = ChatPromptTemplate.from_messages([
                ("system", "Eres un asistente que recuerda la conversación anterior."),
                ("placeholder", "{history}"),
                ("human", "{input}")
            ])
            history = self.memory_persistente.load_memory_variables({}).get("history", [])
            chain = prompt | self.llm
            response = chain.invoke({"history": history, "input": texto})
            salida = getattr(response, "content", str(response))
            # guardar en memoria temporal
            try:
                self.memory_persistente.save_context({"input": texto}, {"output": salida})
            except Exception:
                pass
            self._set_output("output_response_6", salida.strip())
        except Exception as e:
            self._set_output("output_response_6", f"Error: {e}")

    def ejecutar_persistencia(self):
        try:
            # Algunos nombres posibles para el input en la UI
            possible_names = ["input_memoria_2", "input_persistencia", "input_memoria2"]
            texto = ""
            for n in possible_names:
                texto = self._get_text(n).strip()
                if texto:
                    input_name = n
                    break
            if not texto:
                self._set_output("output_response_7", "Por favor, escribe un mensaje.")
                return

            if self.es_informacion_nueva(texto):
                self._set_output("output_response_7", "No puedo guardar información nueva, solo responder preguntas.")
                return

            history = self.memory_persistente.load_memory_variables({}).get("history", [])
            chain = self.prompt_persistente | self.llm
            response = chain.invoke({"history": history, "input": texto})
            salida = getattr(response, "content", str(response))
            # guardar en memoria persistente
            try:
                self.memory_persistente.save_context({"input": texto}, {"output": salida})
                self.guardar_memoria_persistente()
            except Exception:
                pass
            self._set_output("output_response_7", salida.strip())
        except Exception as e:
            self._set_output("output_response_7", f"Error: {e}")

    def ejecutar_rag(self):
        try:
            texto = self._get_text("input_rag").strip()
            if not texto:
                self._set_output("output_response_8", "Por favor, escribe una pregunta.")
                return

            if not getattr(self, "rag_configured", False):
                self._set_output("output_response_8", "Sistema RAG no configurado.")
                return

            respuesta = self.rag_chain.invoke(texto)
            salida = getattr(respuesta, "content", str(respuesta))
            self._set_output("output_response_8", salida.strip())
        except Exception as e:
            self._set_output("output_response_8", f"Error: {e}")

    # ---------------------- INTERFAZ ----------------------

    def mousePressEvent(self, event):
        try:
            self.clickPosition = event.globalPos()
        except Exception:
            pass

    def mover_ventana(self, event):
        try:
            if not self.isMaximized() and event.buttons() == QtCore.Qt.LeftButton:
                self.move(self.pos() + event.globalPos() - self.clickPosition)
                self.clickPosition = event.globalPos()
                event.accept()
        except Exception:
            pass

    def mover_menu(self):
        width = getattr(self, "frame_lateral", None)
        if width is None:
            return
        try:
            current_width = self.frame_lateral.width()
            extender = 200 if current_width == 0 else 0
            self.boton_menu.setText("Menú" if extender == 200 else "")
            anim = QPropertyAnimation(self.frame_lateral, b"minimumWidth")
            anim.setDuration(300)
            anim.setStartValue(current_width)
            anim.setEndValue(extender)
            anim.setEasingCurve(QtCore.QEasingCurve.InOutQuart)
            anim.start()
            # guardar referencia para que no recolecte GC
            self.animacion = anim
        except Exception:
            pass


# --- Ejecutar aplicación ---
if __name__ == "__main__":
    import sys
    app = QtWidgets.QApplication(sys.argv)
    ventana = Load_ventana_modelos_langchain()
    ventana.show()
    sys.exit(app.exec_())
