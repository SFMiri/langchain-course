from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_core.callbacks import BaseCallbackHandler
import time
from pathlib import Path 
from langsmith.wrappers import wrap_openai
from langsmith import traceable

load_dotenv()


class SimpleTracer(BaseCallbackHandler):
    """Prints each step to the terminal and appends it to trace.log."""

    def __init__(self, log_file="trace.log"):
        self.log_file = log_file

    def _log(self, text):
        line = f"[trace {time.strftime('%H:%M:%S')}] {text}"
        print(line)
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def on_chain_start(self, serialized, inputs, **kwargs):
        name = kwargs.get("name") or (serialized or {}).get("name", "chain")
        self._log(f"> chain start: {name}")

    def on_llm_start(self, serialized, prompts, **kwargs):
        self.t0 = time.time()
        self._log(f"> LLM start. Prompt:\n{prompts[0]}")

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.t0 = time.time()
        self._log(f"> chat model start. Prompt:\n{messages[0][0].content}")

    def on_llm_end(self, response, **kwargs):
        msg = getattr(response.generations[0][0], "message", None)
        usage = getattr(msg, "usage_metadata", None) or {}
        self._log(
            f"< LLM end in {time.time() - self.t0:.2f}s | tokens: "
            f"in={usage.get('input_tokens', '?')} "
            f"out={usage.get('output_tokens', '?')} "
            f"total={usage.get('total_tokens', '?')}"
        )

    def on_chain_end(self, outputs, **kwargs):
        self._log("< chain end")

    def on_llm_error(self, error, **kwargs):
        self._log(f"! LLM error: {error}")


def main():
    print("Hello from 006-langchain-course!")
    informaton = Path("musk.txt").read_text(encoding="utf-8")

    summary_template = """
    Given the information {information} about a person, create:
    1. A short summary
    2. Two interesting facts about the person
    3- one fun fact about the person
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )
    llm = ChatOpenAI(temperature=0, model="gpt-4.1-mini")
    #llm = ChatOllama(temperature=0, model="gpt-oss:latest")
    chain = summary_prompt_template | llm
    response = chain.invoke(
        input={"information": informaton},
        config={"callbacks": [SimpleTracer()]},
    )
    print(response.content)


if __name__ == "__main__":
    main()
