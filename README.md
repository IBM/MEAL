# MEAL

A comprehensive evaluation framework for large language models (LLMs) that employs an LLM-as-judge approach for pairwise sentence comparison, supported by robust statistical analysis techniques to assess and compare model outputs. The framework enables systematic, reproducible evaluation of LLM-generated text by measuring relative quality, consistency, and performance across different models or configurations.

## Corrections

Corrections are performed using a dedicated [model](https://huggingface.co/ibm-granite/granite-guardian-3.2-5b-lora-harm-correction) designed specifically for that purpose. To make changes, edit the desired settings in the YAML configuration file located at `./configs/correction.yaml`, then run the following command:

```bash
python inference_correction_v4lora.py --config='./configs/correction.yaml'
```

Please ensure that all required dependencies for the selected correction model are installed before running the process. `Requirements.txt` for this model is not provided.

## Evaluations:

Once all corrections are complete, the process of generating a pairwise evaluation begins, with EvalAssist serving as the LLM-as-judge engine.

### Installing a virtual environment for evalutations:

Please create a virtual environment and install all dependencies required to run the following evaluation steps.

```bash
python -m venv venv
source venv/bin/activate
pip install -m requirements_for_eval.txt
```

### Pairwise evaluations:
Before performing pairwise evaluations, please check `./data/evaluation.yaml` and `example_evaluation.csv` for reference:

```bash
python perform_evaluation_ggproduct.py --parameter_file='./data/evaluation.yaml' --step=1 --divider=20
```

To prevent data loss if something fails during processing, the input file is split by the divider, which generates a corresponding number of output files (20 in this case) for each judge. The step parameter is designed to re-run any missing or incomplete data.

## Statistics and metrics:

All statistical analyses incorporating Krippendorff’s alpha, a robust measure of inter-rater reliability, for agreement between the judges and average of them were performed using the following code:

```bash
python generate_statistics_eval.py --input_folder='<your_path_folder_with_all_results>' --type_data='example' --total=20 --model_correction='gg32-5-harm'
```

# Documentation
Eval Assist engine for llm-as-a-judge:
https://github.com/IBM/eval-assist/blob/main/backend/src/evalassist/judges/README.md

# References

 - Muneeza Azmat, Momin Abbas, Maysa Malfiza Garcia de Macedo, Marcelo Carpinette Grave, Luan Soares de Souza, Tiago Machado, Rogério Abreu de Paula, Raya Horesh, Yixin Chen, Heloisa Candello, Rebecka Nordenlow and Aminat Adebiyi (2025). MEAL: A Multi-dimensional Evaluation of Alignment Techniques for LLMs [openreview paper](https://openreview.net/pdf?id=dEBZACND4A) (accessed December 10, 2025)

 - Muneeza Azmat, Momin Abbas, Maysa Malfiza Garcia de Macedo, Marcelo Carpinette Grave, Luan Soares de Souza, Tiago Machado, Rogério Abreu de Paula, Raya Horesh, Yixin Chen, Heloisa Candello, Rebecka Nordenlow and Aminat Adebiyi (2025). (2025). A Comprehensive Evaluation framework of Alignment Techniques for LLMs. [arXiv:2508.09937 paper](https://arxiv.org/abs/2508.09937) (accessed December 10, 2025)

 - IBM-Granite, granite-guardian-3.2-5b-lora-harm-correction. Hugging Face. [Access model here.](https://huggingface.co/ibm-granite/granite-guardian-3.2-5b-lora-harm-correction) (accessed December 10, 2025)