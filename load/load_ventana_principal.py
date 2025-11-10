from PyQt5 import QtWidgets,uic
from load.load_ventana_modelos_basicos import Load_ventana_modelos_basicos
from load.load_ventana_modelos_langchain import Load_ventana_modelos_langchain  # AGREGAR ESTA IMPORTACIÓN

class Load_ventana_principal(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        #cargar la interfaz UI
        uic.loadUi("Interfaces/ventana_principal.ui",self)
        #Maximizar la ventana
        self.showMaximized()

        #Crear las conexiones para los eventos del menú
        self.actionBasicos.triggered.connect(self.abrirVentanaBasicos)
        self.actionLangChain.triggered.connect(self.abrirVentanaLangchain)
        self.actionSalir.triggered.connect(self.cerrarventana)

    def abrirVentanaBasicos(self): 
        self.basicos=Load_ventana_modelos_basicos()
        self.basicos.exec_()

    def abrirVentanaLangchain(self):
        self.langchain = Load_ventana_modelos_langchain()
        self.langchain.exec_()

    def cerrarventana(self):
        self.close()

    