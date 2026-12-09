from dotenv import load_dotenv

load_dotenv()
import os

from langchain_openrouter import ChatOpenRouter


def main():
    print("Hello from langchain-course!")
    print(os.getenv("OPENROUTER_API_KEY"))


if __name__ == "__main__":
    main()
