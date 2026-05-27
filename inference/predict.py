

import torch
from models.transformer import OdiaTransformerLM
from preprocessing.tokenizer import load_tokenizer, encode, decode
from preprocessing.text_processing import preprocess_text


class Predictor:
    def __init__(self, model_path, spm_path, vocab_size):
        self.sp = load_tokenizer(spm_path)

        self.model = OdiaTransformerLM(
                            vocab_size=24000,
                            embed_dim=256,
                            num_heads=4,
                            num_layers=4,
                            ff_dim=512,
                            max_seq_len=256,
                            dropout=0.2
                        )
        checkpoints = torch.load(model_path, map_location="cpu")
        self.model.load_state_dict(checkpoints['model_state_dict'])
        self.model.eval()

    def predict(self, text, max_len=50):
        text = preprocess_text(text)

        tokens = encode(self.sp, text)
        generated = tokens
        tokens = [2] + tokens[:max_len]

        input_tensor = torch.tensor(tokens).unsqueeze(0)

        for _ in range(max_len):
            with torch.no_grad():
                output = self.model(input_tensor)
                next_token_logits = output[0, -1, :]

                next_token_id = torch.argmax(next_token_logits).item()
               
                if next_token_id == 3:
                    break

                input_tensor = torch.cat([input_tensor, torch.tensor([[next_token_id]])], dim=1)
                generated.append(next_token_id)


        return decode(self.sp, generated)
    