from inference.predict import Predictor

predictor = Predictor(
    model_path="weights/4dm13.pth",
    spm_path="weights/odia_sp.model",
    vocab_size=24000
)

while True:
    text = input("\nEnter input: ")
    
    if text.lower() == "exit":
        break

    output = predictor.predict(text)
    print("Output:", output)