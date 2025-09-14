from dotenv import load_dotenv
import os

load_dotenv()

mistal = os.getenv("MISTRAL_API_KEY")
print(mistal)
