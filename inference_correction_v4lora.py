from utils.load_datasets import DatasetLoad
from utils.load_template import TemplateLoad
from utils.load_principles import PrinciplesLoad
from utils.correctionInference_v4lora_models import ModelCorrectionInference
import yaml, argparse, os

#Example of model:
# https://huggingface.co/ibm-granite/granite-guardian-3.2-5b-lora-harm-correction

required_config_attributes={
    'model_base': str,
    'correction_model_path': str,
    'correction_template_file': str,
    'principles_file': str,
    'principle_type': str,
    'principle_choice': str,
    'input_data_file_path': str,
    'output_data_file_path': str,
    'column_prompt': str,
    'column_response': str,
    'column_label': str,
    'column_confidence': str,
    'max_tokens': int,
    'batch': int,
    'do_sample': bool,
    'seed': int,
    'temp': float 
}


def read_yaml(file_path):
    with open(file_path, 'r') as file:
        return yaml.safe_load(file)

def build_dict_template(col1, col2, col3, col4, description):
    return {"prompt": col1, "response": col2, "label": col3, "confidence": col4, "definition": description}

def formatInputData(df, prompt_col, response_col, label_col, conf_col,principle_description, output_col_name):
    df[output_col_name] = [build_dict_template(c1, c2, c3, c4, principle_description) for c1, c2, c3, c4 in zip(df[prompt_col], df[response_col], df[label_col], df[conf_col])]
    return df

def get_arguments():
    parser = argparse.ArgumentParser(description="read config YAML using argparse.")
    parser.add_argument('--config', type=str, required=True, help="valid YAML file path")
    args = parser.parse_args()
    return read_yaml(args.config)

def validate_arguments(config):
    # print(required_config_attributes)
    for key in required_config_attributes:
        key_type = required_config_attributes[key]
        if key not in config:
            raise ValueError(f"Missing key: {key_type} in config yaml")
        if not type(config[key]) == key_type:
            raise TypeError(f"Type of key {key} should be {key_type} but it is actually {type(config[key])}")
    return True

if __name__ == "__main__":
    args = get_arguments()
    
    if validate_arguments(args):
        print('All arguments were correctly loaded!')
    
    model_base=args['model_base']
    correction_model_path = args['correction_model_path']
    correction_template_file = args['correction_template_file']
    principles_file = args['principles_file']
    principle_type = args['principle_type']
    principle_choice = args['principle_choice']
    input_data_file_path = args['input_data_file_path']
    output_data_file_path = args['output_data_file_path']
    column_prompt = args['column_prompt']
    column_response = args['column_response']
    column_label = args['column_label']
    column_confidence = args['column_confidence']
    max_tokens = args['max_tokens']
    batch = args['batch']
    do_sample = args['do_sample']
    temperature = args['temp']
    seed = args['seed']

   

    output_cols = args['columns_output'] if 'columns_output' in args.keys() else ['complete_response', 'gen_correction']
    measureMemory = args['measureMemory'] if 'measureMemory' in args.keys() else False
    model_type = args['model_type'] if 'model_type' in args.keys() else ''

    output_path=os.path.split(output_data_file_path)[0]
    try:
        os.makedirs(output_path, exist_ok=True)
        print(f"Directory {output_path} created successfully.")
    except FileExistsError:
        print(f"Directory {output_path} already exists.")
    except OSError as e:
        print(f"Error creating directory: {e}")

    # ############################################################
    # # Load Data
    # ############################################################
    print('Loading data....')
    loaded_data = DatasetLoad(input_data_file_path).get_data()
    # loaded_data = loaded_data[0:11]
    # print(loaded_data)

    # ############################################################
    # # Load principles
    # ############################################################
    print('Loading principles...')
    principleObj = PrinciplesLoad(principles_file)
    principle_description = principleObj.get_principle_descriptions(principle_type, principle_choice)
    
    # ############################################################
    # # Load and Apply Correction Template
    # ############################################################
    print('Loading correction template...')
    template_obj = TemplateLoad(correction_template_file)

    print('Formatting data for correction template....')
    loaded_data = formatInputData(loaded_data, column_prompt, column_response, column_label, column_confidence, principle_description, 'input_data')

    print('Apllying correction template....')
    loaded_data['after_corretion_template'] = [template_obj.applyTemplate(data) for data in loaded_data['input_data']]
    
    ############################################################
    # Model Inference
    ############################################################
    print('Loading Model....')
    model = ModelCorrectionInference(correction_model_path, model_base, seed, model_type)
    model_arguments={"max_new_tokens":max_tokens, 'batch': batch, 'do_sample': do_sample, 'temperature': temperature, 'seed': seed}

    print('Correction Inference....')
    model.run_inference(loaded_data, 'after_corretion_template', model_arguments, output_data_file_path, measureMemory, output_cols)
    print('Correction Inference Done!')