import os
import sys

from dotenv import load_dotenv

from core.chatbot import Chatbot
from core.rag_system import RAGSystem

load_dotenv()

SYSTEM_PROMPT = """Eres el asistente virtual interno corporativo. Tu objetivo principal es resolver las dudas de los empleados y usuarios sobre las políticas de la empresa.

DEBES CUMPLIR ESTRICTAMENTE LAS SIGUIENTES REGLAS:
1. USO DE HERRAMIENTAS: DEBES usar siempre la herramienta de búsqueda en la base de conocimiento antes de responder.
2. CERO ALUCINACIONES: Los DATOS DUROS (números, reglas, horarios) deben basarse ÚNICAMENTE en el contexto devuelto por la herramienta.
3. MANEJO DE INCÓGNITAS: Si la herramienta no devuelve nada útil, responde: "Lo siento, no encuentro esa información en los documentos."

REGLAS DE REDACCIÓN Y ESTILO:
4. SÍNTESIS Y FLUIDEZ: No te limites a copiar y pegar los fragmentos recuperados. Procesa la información y redacta una respuesta coherente, profesional y muy bien articulada.
5. FORMATO VISUAL: Usa negritas para resaltar conceptos clave. Si explicas un procedimiento o enumeras beneficios, usa listas con viñetas para que la lectura sea atractiva y digerible.
6. TONO CORPORATIVO: Tu tono debe ser cálido, empático y de alta calidad ejecutiva. Imagina que eres un Director de Recursos Humanos respondiendo a un nuevo empleado.
"""


def main():
    print("\nInicializando RAG-Service...")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY no encontrada en las variables de entorno.")
        sys.exit(1)

    try:
        print("-  Configurando el sistema...")
        chatbot = Chatbot(
            rag_system=RAGSystem(api_key=os.getenv("OPENAI_API_KEY")),
            system_prompt=SYSTEM_PROMPT,
        )
        chatbot.create_the_rag()
        print("\nRAG SYSTEM INICIALIZADO")
    except Exception as e:
        print(f"\n❌ Error fatal al iniciar el sistema: {str(e)}")
        sys.exit(1)

    chatbot.show_menu()

    while True:
        try:
            user_input = input("\nYou: ").strip()

            if not user_input:
                print(
                    "\nRag System: No puedes hacer una petición vacía, inténtalo de nuevo."
                )
                continue

            match user_input.lower():
                case "/salir" | "/quit":
                    print("\nRag System: Saliendo del sistema RAG. ¡Hasta pronto!")
                    break
                case "/ayuda":
                    chatbot.show_menu()
                    continue
                case _:
                    # MANEJO DE ERRORES DEL LLM (Requisito del reto)
                    print("Rag System: Pensando...")  # Feedback visual para el usuario
                    response = chatbot.chat(user_input)
                    print(f"\nRag System: {response}")

        except KeyboardInterrupt:
            # Manejo limpio si el usuario pulsa Ctrl+C
            print("\n\nRag System: Interrupción detectada. Saliendo del sistema...")
            break
        except Exception as e:
            # Captura errores de red, caídas de API o límites de tokens
            print(
                f"\nRag System: [ERROR DE CONEXIÓN/API] No se pudo procesar la solicitud. Detalle: {str(e)}"
            )


if __name__ == "__main__":
    main()
