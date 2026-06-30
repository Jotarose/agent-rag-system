from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

# Importa tu clase RAGSystem si la necesitas para el tipado
# from core.rag_system import RAGSystem


class Chatbot:
    def __init__(
        self, rag_system, system_prompt: str, session_id: str = "sesion-usuario-1"
    ):
        self.rag_system = rag_system
        self.session_id = session_id
        self.system_prompt = system_prompt

        # Inicializamos la memoria de la conversación
        self.memory = InMemorySaver()

        # Construimos el agente al instanciar la clase
        self.agent = self._build_agent()

    def _build_agent(self):
        """Configura la herramienta RAG y crea el agente conversacional."""

        # 1. Obtenemos la interfaz de búsqueda estandarizada
        retriever = self.rag_system.get_retriever()

        # 2. Definimos la herramienta para el agente
        @tool
        def buscar_info_empresa(query: str) -> str:
            """
            Usa esta herramienta SIEMPRE que necesites responder preguntas sobre
            la empresa, sus políticas, historia, horarios, procedimientos corporativos,
            o cuando el usuario te pida explícitamente buscar en los archivos o documentos.

            Args:
                query: La consulta de búsqueda. Debe ser una frase semánticamente rica,
                       clara y detallada en español (idealmente formulada como una pregunta
                       directa o una afirmación descriptiva). Evita usar palabras clave sueltas
                       para maximizar la precisión de la búsqueda vectorial.
            """
            # PASO A: Usa el método invoke() del retriever pasándole la 'query'.
            retrieve_docs = retriever.invoke(query)

            # PASO B: Extrae el atributo 'page_content' de cada Documento
            # y únelos todos en un solo string (puedes usar "\n\n".join(...)).
            # Retorna ese string.
            return "\n\n".join(doc.page_content for doc in retrieve_docs)

        # 3. Instanciamos el agente
        # PISTA: Según la doc, usa create_agent(), pásale el modelo de OpenAI
        # (ej. "openai:gpt-4o"), la lista de herramientas [buscar_info_empresa],
        # el checkpointer (self.memory), y un system_prompt para darle personalidad.
        # Usar "gpt-4o"
        llm = ChatOpenAI(
            model="gpt-4o",
            temperature=0.2,
        )
        agent = create_agent(
            model=llm,
            tools=[buscar_info_empresa],
            checkpointer=self.memory,
            system_prompt=self.system_prompt,
        )
        return agent  # Reemplaza con la creación de tu agente

    def show_menu(self):
        """Muestra los comandos de ayuda del chat."""
        print("\nCOMANDOS DE AYUDA DEL CHAT")
        print("/salir o /quit - para salir del chat")
        print("/ayuda - muestra el menu de opciones")
        print(
            "Info: en cada petición, por favor busca dentro del RAG de documentos para responder de manera precisa."
        )
        print()

    def create_the_rag(self):
        self.rag_system.initialize_system()

    def chat(self, user_message: str):
        """Punto de entrada para interactuar con el agente."""

        # PASO C: Configura el thread_id para mantener la memoria
        # PISTA: Mira la sección "Invocation" de la documentación.
        config = {"configurable": {"thread_id": self.session_id}}

        # PASO D: Invoca al agente
        # PISTA: Tienes que pasarle un diccionario con la clave "messages"
        # que contenga el rol "user" y el contenido 'user_message'.
        result = self.agent.invoke(
            {"messages": [{"role": "user", "content": user_message}]},
            config=config,
        )

        # PASO E: Retorna el contenido de la respuesta generada.
        # El resultado de invoke() devuelve el estado completo, la última
        # respuesta suele estar al final de la lista de mensajes.

        return result["messages"][-1].text
