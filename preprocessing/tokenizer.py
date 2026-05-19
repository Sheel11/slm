import sentencepiece as spm


def load_tokenizer(model_path):
    return spm.SentencePieceProcessor(model_file=model_path)

def encode(sp, text):
    return sp.encode_as_ids(text)

def decode(sp, ids):
    return sp.decode_ids(ids)

   