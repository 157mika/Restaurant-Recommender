from google import genai

client = genai.Client(api_key="AQ.Ab8RN6JoHHOj2eDwXZi4ue8uKoarDz3rudlZXb2xCCWVHDs1Mg")

history=[]
while True:
    question="you:"

    if question.lower()=="exit":
        print("chat ended")
        break
    history.append("user:"+question)
    conversation="\n".join(history)+"\nAI"


response = client.models.generate_content(
    model="gemini-3.6-flash",
    contents=question
)

print("\nAI:",response.text)
history.append("AI"+response.text)