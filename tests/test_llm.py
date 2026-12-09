from src.llm import get_llm
print(get_llm().invoke("what is computer.").content)