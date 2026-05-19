import re 
def preprocess_text(text):
    if not isinstance(text, str):
        return None

    text = text.replace("\u200c", "")
    text = text.replace("\u200d", "")
    text = text.replace("\u200b", "")
    text = text.replace("\ufeff", "")

    text = text.replace("\n", " ").replace("\t", " ")

    text = re.sub(r"\s+", " ", text)

    text = re.sub(r"[।]{2,}", "।", text)
    text = re.sub(r"[.]{2,}", ".", text)

    text = re.sub(r'[a-zA-Z]+' , '' , text)
    text = re.sub(r'\d+' , '' , text)

    text = text.strip()

    return text


    
