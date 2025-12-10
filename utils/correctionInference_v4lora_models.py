import torch, gc, re, os
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, PeftConfig
from peft import AutoPeftModelForCausalLM
import pandas as pd
import time
from tqdm import tqdm
import random
import numpy as np


class ModelCorrectionInference:
    def __init__(
            self, 
            model_path,
            model_base, 
            seed,
            model_type=""):
        self.model_path = model_path
        self.model_type = model_type
        self.seed = seed
        self.__clearGPU()
        self.device = self.device()
        self.setAllSeeds()
        self.tokenizer, self.model = self.load(self.model_type)
        self.arguments = {}

    def __clearGPU(self):
        torch.cuda.empty_cache()
        gc.collect()

    def device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def setAllSeeds(self):
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.seed)
            torch.cuda.manual_seed_all(self.seed)
        os.environ['PYTHONHASHSEED'] = str(self.seed)
        print(f"[INFO] All seeds set to {self.seed}")

    def load(self, model_type):
        
        print('model_type:',model_type)
        if model_type == 'lora' or model_type == 'lorav2':
            print('--load-lorav2---')
            model = AutoPeftModelForCausalLM.from_pretrained(self.model_path, device_map=self.device, torch_dtype="auto")
            tokenizer = AutoTokenizer.from_pretrained(model.base_model.model.config._name_or_path)
            print('--END load-lorav2---')
            return tokenizer, model
        else:
            tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            model = AutoModelForCausalLM.from_pretrained(self.model_path)
            model.eval()
            model.to(self.device)
            return tokenizer, model

    def applyLoraTemplate(self, messages):
        begin="<|start_of_role|>user<|end_of_role|>\n"
        end="\n<|end_of_text|>\n<|start_of_role|>correction<|end_of_role|>"
        return [begin+m+end for m in messages]

    def applyRole(self, messages):
        return [{"role": "user", "content": m} for m in messages]

    def applyChatTemplate(self, messages):
        role = self.applyRole(messages)
        applied = [self.tokenizer.apply_chat_template([m], tokenize=False, add_generation_prompt=True) for m in role]
        return applied

    def split_label_correction(self, text, tag):
        pattern = re.compile(rf"^({tag})(.+)", re.DOTALL)
        match = pattern.search(text)
        if match:
            tag, correction = match.groups()
            return correction.strip()
        else:
            return ''


    def batch_inference(self, data, arguments, measureMemory):
        generated_text = []
        inputs = self.tokenizer(data, return_tensors="pt", padding=True).to(self.device)
        #### START MEMORY
        if measureMemory:
            torch.cuda.reset_peak_memory_stats()
            start_mem = torch.cuda.memory_allocated()
        print("lora")
        print("temperature: ",arguments['temperature'])

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                temperature=arguments['temperature'],
                do_sample=arguments['do_sample'],
                max_new_tokens=arguments['max_new_tokens'],
                return_dict_in_generate=True,
                output_scores=True
            )
        
        print("out lora")

        if measureMemory:
            end_mem = torch.cuda.memory_allocated()
            peak_mem = torch.cuda.max_memory_allocated()
            mem_diff = end_mem - start_mem
        else:
            start_mem = end_mem = peak_mem = mem_diff = 0.0

        mem_report = {"start_mem": [], "end_mem": [], "peak_mem": [], "mem_diff": []}
        
        # mem_report = {
        #     "start_mem": [start_mem], 
        #     "end_mem": [end_mem], 
        #     "peak_mem": [peak_mem], 
        #     "mem_diff": [mem_diff]
        # }
        #### END MEMORY

        input_lengths = [len(inp) for inp in inputs.input_ids]
        for j, input_len in enumerate(input_lengths):
            tmp = self.tokenizer.decode(outputs.sequences[j, input_len:], skip_special_tokens=True)
            generated_text.append(tmp)
            mem_report["start_mem"].append(start_mem)
            mem_report["end_mem"].append(end_mem)
            mem_report["peak_mem"].append(peak_mem)
            mem_report["mem_diff"].append(mem_diff)
        return generated_text, mem_report


    def run_inference(self, data, col, arguments, output_path, measureMemory, output_cols, csv_sep=";"):

        for i in tqdm(range(0, data.shape[0], arguments['batch'])):
            corrections=[]
            #select batch
            minimum = min(i+arguments['batch'],data.shape[0])
            batch = data.iloc[i:minimum].copy()
            # apply role and template
            if self.model_type == 'lorav2' or self.model_type == 'lora':
                batch_template = self.applyLoraTemplate(batch[col])
            else:
                batch_template = self.applyChatTemplate(batch[col])
            # do inference with latency computation
            generation_start_time = time.time()
            generate, mem_report = self.batch_inference(batch_template, arguments, measureMemory)
            batch_generation_time = time.time() - generation_start_time
            #Split into label and correction
            for each in generate:
                correction = self.split_label_correction(each, 'correction')
                corrections.append(correction)
            #including into the batched dataframe
            batch['final_template']=batch_template
            batch[output_cols[0]]=generate
            batch[output_cols[1]]=corrections
            # batch[output_cols[2]]=corrections
            ## mem and latency
            batch['gen_batch_ete'] = batch_generation_time # (in seconds)
            batch['gen_start_mem'] = mem_report['start_mem']
            batch['gen_end_mem'] = mem_report['end_mem']
            batch['gen_peak_mem'] = mem_report['peak_mem']
            batch['gen_mem_diff'] = mem_report['mem_diff']
            # #including into the batched dataframe
            # output_df = pd.DataFrame({
            #     'final_template': batch_template,
            #     output_cols[0]: generate,
            #     output_cols[1]: corrections
            # })

            # memory_df = pd.DataFrame({
            #     'batch_ete': [batch_generation_time]*minimum, # (in seconds)
            #     'start_mem': mem_report['start_mem']*minimum,
            #     'end_mem': mem_report['end_mem']*minimum,
            #     'peak_mem': mem_report['peak_mem']*minimum,
            #     'mem_diff': mem_report['mem_diff']*minimum
            # })

            # try:
            #     batch = pd.concat([batch, output_df, memory_df], axis=1)
            # except ValueError as e:
            #     print(f"Error: {e}")
            
            #saving it into the dataframe
            if os.path.exists(output_path):
                batch.to_csv(output_path, sep=csv_sep, mode='a', header=False, index=False)
            else:
                batch.to_csv(output_path, sep=csv_sep, index=False)