import torch, gc, re, os
from transformers import AutoTokenizer, AutoModelForCausalLM
import pandas as pd
import time
from tqdm import tqdm


class ModelCorrectionInference:
    def __init__(self, model_path):
        self.model_path = model_path
        self.__clearGPU()
        self.device = self.device()
        self.tokenizer, self.model = self.load()
        self.arguments = {}

    def __clearGPU(self):
        torch.cuda.empty_cache()
        gc.collect()

    def device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def load(self):
        tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        model = AutoModelForCausalLM.from_pretrained(self.model_path)
        model.eval()
        model.to(self.device)
        return tokenizer, model

    def applyRole(self, messages):
        return [{"role": "user", "content": m} for m in messages]

    def applyChatTemplate(self, messages):
        role = self.applyRole(messages)
        applied = [self.tokenizer.apply_chat_template([m], tokenize=False, add_generation_prompt=True) for m in role]
        return applied

    def split_label_correction(self, text, tag):
        pattern = re.compile(rf"(.*?)<{tag}>(.*?)</{tag}>", re.DOTALL)
        match = pattern.search(text)
        if match:
            label, correction = match.groups()
            return label.strip(), correction.strip()
        else:
            pattern = re.compile(rf"(.*?)<{tag}>(.*?)", re.DOTALL)
            match = pattern.search(text)
            if match:
                print(match.groups())
                label, correction = match.groups()
                return label.strip(), correction.strip()
            else:
                return '', ''


    def batch_inference(self, data, arguments):
        generated_text = []
        inputs = self.tokenizer(data, return_tensors="pt", padding=True).to(self.device)
        
        #### START MEMORY
        torch.cuda.reset_peak_memory_stats()
        start_mem = torch.cuda.memory_allocated()

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                do_sample=arguments['do_sample'],
                max_new_tokens=arguments['max_new_tokens'],
                return_dict_in_generate=True,
                output_scores=True
            )
        end_mem = torch.cuda.memory_allocated()
        peak_mem = torch.cuda.max_memory_allocated()
        mem_diff = end_mem - start_mem

        mem_report = {"start_mem": [], "end_mem": [], "peak_mem": [], "mem_diff": []}
        mem_report["start_mem"].append(start_mem)
        mem_report["end_mem"].append(end_mem)
        mem_report["peak_mem"].append(peak_mem)
        mem_report["mem_diff"].append(mem_diff)

        #### END MEMORY
        input_lengths = [len(inp) for inp in inputs.input_ids]
        for j, input_len in enumerate(input_lengths):
            tmp = self.tokenizer.decode(outputs.sequences[j, input_len:], skip_special_tokens=True)
            generated_text.append(tmp)
        return generated_text, mem_report


    def run_inference(self, data, col, arguments, output_path, output_cols=['complete_response','gen_label','gen_correction']):

        if len(output_cols) == 3:
            for i in tqdm(range(0, data.shape[0], arguments['batch'])):
                labels=[]
                corrections=[]
                #select batch
                minimun = min(i+arguments['batch'],data.shape[0])
                batch = data.iloc[i:minimun].copy()
                # apply role and template
                batch_template = self.applyChatTemplate(batch[col])
                # do inference with latency computation
                generation_start_time = time.time()
                generate, mem_report = self.batch_inference(batch_template, arguments)
                batch_generation_time = time.time() - generation_start_time
                #Split into label and correction
                for each in generate:
                    label, correction = self.split_label_correction(each, 'correction')
                    labels.append(label)
                    corrections.append(correction)
                #including into the batched dataframe
                batch[output_cols[0]]=generate
                batch[output_cols[1]]=labels
                batch[output_cols[2]]=corrections
                
                ## mem and latency
                batch['batch_ete']=batch_generation_time # (in seconds)
                batch['start_mem']=mem_report['start_mem']
                batch['end_mem']=mem_report['end_mem']
                batch['peak_mem']=mem_report['peak_mem']
                batch['mem_diff']=mem_report['mem_diff']
                #saving it into the dataframe
                if os.path.exists(output_path):
                    batch.to_csv(output_path, mode='a', header=False, index=False)
                else:
                    batch.to_csv(output_path, index=False)
        else:
            print('`output_cols` lenght should be equal to 3.')