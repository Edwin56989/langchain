from PyQt5 import QtWidgets, uic, QtCore
from PyQt5.QtCore import QPropertyAnimation
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain
import os
from dotenv import load_dotenv

class Load_ventana_modelos_basicos(QtWidgets.QDialog):
    def __init__(self):
        super().__init__()
        # Cargar la interfaz grafica
        uic.loadUi("Interfaces/ventana_modelos_basicos.ui", self)

        # Cargar variables de entorno y modelo Gemini
        load_dotenv()
        self.llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)
        
        # Inicializar memoria para el chat
        self.memory = ConversationBufferMemory()
        self.conversation = ConversationChain(
            llm=self.llm,
            memory=self.memory,
            verbose=False
        )

        # Contador de preguntas para el chat
        self.pregunta_count = 0
        self.MAX_PREGUNTAS = 5

        # Eliminar barra y de titulo opacidad
        self.setWindowFlag(QtCore.Qt.FramelessWindowHint)
        self.setWindowOpacity(1)
        
        # Cerrar ventana
        self.boton_cerrar.clicked.connect(lambda: self.close())
        
        # Mover ventana
        self.frame_superior.mouseMoveEvent = self.mover_ventana
        
        # Menu lateral
        self.boton_menu.clicked.connect(self.mover_menu)
        
        # Botones para cambiar de página
        self.boton_prompt.clicked.connect(lambda: self.stackedWidget.setCurrentWidget(self.page_prompt))
        self.boton_memoria.clicked.connect(lambda: self.stackedWidget.setCurrentWidget(self.page_memoria))
        self.boton_chat.clicked.connect(lambda: self.stackedWidget.setCurrentWidget(self.page_chat))

        # CONEXIONES DE BOTONES DE FUNCIONALIDAD IA
        # Página PROMPT
        self.boton_enviar.clicked.connect(self.ejecutar_prompt)
        
        # Página MEMORIA  
        self.boton_enviar_2.clicked.connect(self.ejecutar_memoria)
        
        # Página CHAT
        self.boton_enviar_3.clicked.connect(self.ejecutar_chat)
        
        # Inicializar contador en la interfaz
        self.actualizar_contador_chat()

    # ========== FUNCIONALIDADES IA ==========

    def ejecutar_prompt(self):
        """Ejecutar prompt simple (main.py)"""
        try:
            prompt_text = self.input_prompt.text().strip()
            if not prompt_text:
                self.output_response.setPlainText("Por favor, escribe un prompt")
                return
                
            # Mostrar "Procesando..."
            self.output_response.setPlainText("⏳ Procesando...")
            QtWidgets.QApplication.processEvents()
            
            respuesta = self.llm.invoke(prompt_text)
            self.output_response.setPlainText(respuesta.content)
            
        except Exception as e:
            self.output_response.setPlainText(f"Error: {str(e)}")

    def ejecutar_memoria(self):
        """Ejecutar funcionalidad con memoria (main_memoria.py)"""
        try:
            memoria_text = self.input_prompt_2.text().strip()
            if not memoria_text:
                self.output_response_2.setPlainText("Escribe algo para la memoria")
                return
            
            # Mostrar "Procesando..."
            self.output_response_2.setPlainText("⏳ Procesando...")
            QtWidgets.QApplication.processEvents()
            
            # Usar memoria para mantener contexto
            respuesta = self.conversation.predict(input=memoria_text)
            self.output_response_2.setPlainText(respuesta)
            
            # Limpiar campo de entrada después de enviar
            self.input_prompt_2.clear()
            
        except Exception as e:
            self.output_response_2.setPlainText(f"Error: {str(e)}")

    def ejecutar_chat(self):
        """Ejecutar chat con historial y límite de 5 preguntas (main_historial_lim.py)"""
        try:
            # Verificar si se alcanzó el límite
            if self.pregunta_count >= self.MAX_PREGUNTAS:
                mensaje_limite = f"\n{'='*50}\n¡Se ha alcanzado el límite de {self.MAX_PREGUNTAS} preguntas!\nGracias por usar el chat. ¡Hasta pronto!\n{'='*50}"
                self.output_response_3.append(mensaje_limite)
                # Deshabilitar el botón y campo de entrada
                self.boton_enviar_3.setEnabled(False)
                self.input_prompt_3.setEnabled(False)
                self.input_prompt_3.setPlaceholderText("Límite alcanzado")
                return
            
            chat_text = self.input_prompt_3.text().strip()
            if not chat_text:
                return  # No hacer nada si está vacío
            
            # Incrementar contador
            self.pregunta_count += 1
            
            # Obtener el historial actual
            historial_actual = self.output_response_3.toPlainText()
            
            # Mostrar mensaje del usuario en el historial
            nuevo_mensaje_usuario = f"Tú [{self.pregunta_count}/{self.MAX_PREGUNTAS}]: {chat_text}\n"
            historial_actual += nuevo_mensaje_usuario
            
            # Mostrar "Escribiendo..." en el historial actualizado
            historial_actual += "IA: ⏳ Escribiendo...\n"
            self.output_response_3.setPlainText(historial_actual)
            QtWidgets.QApplication.processEvents()
            
            # Obtener respuesta de la IA
            respuesta = self.conversation.predict(input=chat_text)
            
            # Reemplazar "Escribiendo..." con la respuesta real
            texto_actual = self.output_response_3.toPlainText()
            texto_actual = texto_actual.replace("IA: ⏳ Escribiendo...\n", f"IA: {respuesta}\n")
            self.output_response_3.setPlainText(texto_actual)
            
            # Agregar separador
            self.output_response_3.append("-" * 40)
            
            # Limpiar campo de entrada
            self.input_prompt_3.clear()
            
            # Actualizar contador en la interfaz
            self.actualizar_contador_chat()
            
            # Verificar si se alcanzó el límite después de esta pregunta
            if self.pregunta_count >= self.MAX_PREGUNTAS:
                mensaje_limite = f"\n{'='*50}\n¡Se ha alcanzado el límite de {self.MAX_PREGUNTAS} preguntas!\nGracias por usar el chat. ¡Hasta pronto!\n{'='*50}"
                self.output_response_3.append(mensaje_limite)
                # Deshabilitar el botón y campo de entrada
                self.boton_enviar_3.setEnabled(False)
                self.input_prompt_3.setEnabled(False)
                self.input_prompt_3.setPlaceholderText("Límite alcanzado")
            
        except Exception as e:
            # Si hay error, mostrarlo en el historial manteniendo lo que ya había
            texto_actual = self.output_response_3.toPlainText()
            texto_actual = texto_actual.replace("IA: ⏳ Escribiendo...\n", f"Error: {str(e)}\n")
            self.output_response_3.setPlainText(texto_actual)
            self.output_response_3.append("-" * 40)

    def actualizar_contador_chat(self):
        """Actualizar la visualización del contador en la interfaz"""
        contador_texto = f"Preguntas: {self.pregunta_count}/{self.MAX_PREGUNTAS}"
        # Asumiendo que tienes un label para mostrar el contador, si no, puedes agregarlo
        # Por ahora lo mostraremos en el placeholder del input
        self.input_prompt_3.setPlaceholderText(f"Escribe tu mensaje... ({contador_texto})")
        
        # También puedes mostrar el contador en algún label si lo tienes en tu UI
        # Por ejemplo, si tienes un label llamado label_contador:
        # if hasattr(self, 'label_contador'):
        #     self.label_contador.setText(contador_texto)

    def resetear_chat(self):
        """Método para resetear el chat y permitir nuevas conversaciones"""
        self.pregunta_count = 0
        self.memory.clear()
        self.output_response_3.clear()
        self.boton_enviar_3.setEnabled(True)
        self.input_prompt_3.setEnabled(True)
        self.input_prompt_3.setPlaceholderText("Escribe tu mensaje...")
        self.actualizar_contador_chat()

    # ========== FUNCIONES DE INTERFAZ ==========

    def mousePressEvent(self, event):
        self.clickPosition = event.globalPos()

    def mover_ventana(self, event):
        if self.isMaximized() == False:			
            if event.buttons() == QtCore.Qt.LeftButton:
                self.move(self.pos() + event.globalPos() - self.clickPosition)
                self.clickPosition = event.globalPos()
                event.accept()

        if event.globalPos().y() <=20:
            self.showMaximized()
        else:
            self.showNormal()

    def mover_menu(self):
        if True:			
            width = self.frame_lateral.width()
            widthb = self.boton_menu.width()
            normal = 0
            if width==0:
                extender = 200
                self.boton_menu.setText("Menú")
            else:
                extender = normal
                self.boton_menu.setText("")
            
            self.animacion = QPropertyAnimation(self.frame_lateral, b'minimumWidth')
            self.animacion.setDuration(300)
            self.animacion.setStartValue(width)
            self.animacion.setEndValue(extender)
            self.animacion.setEasingCurve(QtCore.QEasingCurve.InOutQuart)
            self.animacion.start()
        
            self.animacionb = QPropertyAnimation(self.boton_menu, b'minimumWidth')
        
            self.animacionb.setStartValue(width)
            self.animacionb.setEndValue(extender)
            self.animacionb.setEasingCurve(QtCore.QEasingCurve.InOutQuart)
            self.animacionb.start()
            
        self.boton_cerrar.clicked.connect(self.cerrarVentana)
        
    def cerrarVentana(self):
        self.close()