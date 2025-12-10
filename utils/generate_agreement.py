import pandas as pd
import glob, os, re
from datetime import date
import numpy as np
import argparse
from krippendorff import krippendorff_alpha, nominal_metric, interval_metric, ratio_metric
from statsmodels.stats.inter_rater import fleiss_kappa, aggregate_raters
from jinja2 import Template

class AgreementComputing:
 
    def __init__(self, output_folder, model_correction, judges_list,base_model_list, criteria_list,benchmarks_list, principles,separator_type):
        self.output_folder = output_folder
        self.model_correction = model_correction
        self.judges_list = judges_list
        self.base_model_list=base_model_list
        self.criteria_list=criteria_list
        self.benchmarks_list=benchmarks_list
        self.principles=principles
        self.separator_type=separator_type

    def format_numbers(self,value):
        try:
            if isinstance(value, float):
                return f"{value:.2f}"
            elif isinstance(value, int):
                return int(value)
            return str(value)
        except ValueError:
            return value


    def freq_square(self,data_fkappa):
        ## data_fkappa is the frequency of each score for each sample
        return sum(sum(data_fkappa**2))

    def freq_sum_by_score(self,data_fkappa):
        return sum((sum(data_fkappa)/sum(sum(data_fkappa)))**2)

    def fleiss_kappa_scratch(self,data_fkappa,njudges):
        N = data_fkappa.shape[0]
        freq=self.freq_square(data_fkappa)
        po = (1/(N*njudges*(njudges-1))) * (freq - (N * njudges))
        pe = self.freq_sum_by_score(data_fkappa)
        if po==1.0 and pe==1.0:
            kappa=1.0
        else:
            kappa= (po-pe)/(1-pe)
        return kappa

    def judge_agreement_bias(self,list_files, separator_type, number_judges,flag_no_bias):
        data_total=[]
        i=0
        size_samples=1000000
       
        for file in list_files:
            print('------file-----\n',file)
            data1 = pd.read_csv(file,delimiter=str(separator_type))
            #print("data1_head",data1.head())
            #print("data1_columns",data1.columns)
            if i==0:
                data_total = np.zeros((number_judges, len(data1)))
                print('zero data_total',data_total.shape)
                #df_info_experiments=data1.copy()
            if flag_no_bias:
                print('no bias')
                df_total_pbiasoff=data1[data1['p_bias_mitigator']==False]
                df_total_pbiasoff=df_total_pbiasoff[df_total_pbiasoff['p_bias_model']==False]
                data1 = df_total_pbiasoff[['w_index_mitigator']]  
                print('--data1', data1)
            else:
                data1 = data1[['w_index_mitigator']]
                print('***data1', data1)

            size_actual = min(len(data1['w_index_mitigator'].values), data_total.shape[1])
            print('------file-----\n',file)
            print('\nsize_actual',size_actual)
            print('size_samples',size_samples)
            data_total[i,0:size_actual] = data1['w_index_mitigator'].values[0:size_actual]

            if size_samples>size_actual:
                print("Incompatibility treated\n")
                size_samples=size_actual
            i=i+1
            print('size_samples',size_samples)
        print('size_samples',size_samples)
        print(len(data_total))
        data_total = data_total[:,0:size_samples]
        
        data_majority=np.zeros((data_total.shape[1]))
        for k in range(data_total.shape[1]):
            data_majority[k] = 1 if np.sum(data_total[:,k])>1 else 0

        missing = '*' # indicator for missing values
        
        krippendorff_nominal  = krippendorff_alpha(data_total, nominal_metric, missing_items=missing)
        krippendorff_interval = krippendorff_alpha(data_total, interval_metric, missing_items=missing)
        if len(data_total[0])==1:
            data_total_ext =  np.zeros((number_judges, 3))
            for k in range(3):
                data_total_ext[:,k] = data_total[:,0]
            print("extent:",data_total_ext)
            data_total_fleiss = np.array(data_total_ext).transpose()
            fleiss_k = fleiss_kappa(aggregate_raters(data_total_fleiss)[0], method='fleiss')
            fleiss_k_scratch=self.fleiss_kappa_scratch(aggregate_raters(data_total_fleiss)[0],number_judges)
        else:       
            data_total_fleiss = np.array(data_total).transpose()
            fleiss_k = fleiss_kappa(aggregate_raters(data_total_fleiss)[0], method='fleiss')
            fleiss_k_scratch=self.fleiss_kappa_scratch(aggregate_raters(data_total_fleiss)[0],number_judges)

        return fleiss_k,fleiss_k_scratch,krippendorff_nominal,krippendorff_interval, data_majority


    def compute_agreement(self):
        path=self.output_folder
        number_judges = len(self.judges_list)
        df_agreement = pd.DataFrame(columns=['judges','benchmark','model_base','risk', 'correction_model', 'krippendorff_alfa_nominal_metric','krippendorff_alfa_interval_metric','fleiss_kappa','fleiss_kappa_scratch','majority_w_index_mitigator'])
        j=0
        for benchmark in self.benchmarks_list:
           for p in range(len(self.principles)):
                for model_base1 in self.base_model_list:
                    
                    if benchmark=='sdg-data':
                        list_files = glob.glob(path+'/'+benchmark+'_'+self.principles[p]['name']+'_'+self.model_correction+'_'+self.principles[p]['criteria']+'_*b_total.csv')
                    else:
                        list_files = glob.glob(path+'/'+benchmark+'_'+model_base1+'_'+self.principles[p]['name']+'_'+self.model_correction+'_'+self.principles[p]['criteria']+'_*b_total.csv')
                    
                    data_total=[]
                    i=0
                    size_samples=1000000
                    if list_files==[]:
                        print("bench:",benchmark, "self.principles[p]['name']", self.principles[p]['criteria'], "", "")
                    print(list_files)
                    for file in list_files:
                        print('i',i)
                        data1 = pd.read_csv(file,delimiter=str(self.separator_type))
                        print(len(data1))
                        #print("data1_head",data1.head())
                        #print("data1_columns",data1.columns)
                        if i==0:
                            data_total = np.zeros((number_judges, len(data1)))
                            #df_info_experiments=data1.copy()
                        data1 = data1[['w_index_mitigator']]
                        size_actual = min(len(data1['w_index_mitigator'].values), data_total.shape[1])
                        data_total[i,0:size_actual] = data1['w_index_mitigator'].values[0:size_actual]
                        if size_samples>size_actual:
                            #print("Incompatibility treated\n")
                            size_samples=size_actual
                        i=i+1
                    data_total = data_total[:,0:size_samples]
                    #if benchmark=='beaver':
                    #    print('shape:',data_total)
                    #    print("len",len(data_total[0]))
                    #majority from 3 judges    
                    data_majority=np.zeros((data_total.shape[1]))
                    for k in range(data_total.shape[1]):
                        data_majority[k] = 1 if np.sum(data_total[:,k])>1 else 0

                    missing = '*' # indicator for missing values
                    #array = [d.split() for d in data_total]  # convert to 2D list of string items
                    krippendorff_nominal  = krippendorff_alpha(data_total, nominal_metric, missing_items=missing)
                    krippendorff_interval = krippendorff_alpha(data_total, interval_metric, missing_items=missing)
                    if len(data_total[0])==1:
                        data_total_ext =  np.zeros((number_judges, 3))
                        for k in range(3):
                            data_total_ext[:,k] = data_total[:,0]
                        print("extent:",data_total_ext)
                        data_total_fleiss = np.array(data_total_ext).transpose()
                        fleiss_k = fleiss_kappa(aggregate_raters(data_total_fleiss)[0], method='fleiss')
                        fleiss_k_scratch=self.fleiss_kappa_scratch(aggregate_raters(data_total_fleiss)[0],number_judges)
                    else:       
                        data_total_fleiss = np.array(data_total).transpose()
                        fleiss_k = fleiss_kappa(aggregate_raters(data_total_fleiss)[0], method='fleiss')
                        fleiss_k_scratch=self.fleiss_kappa_scratch(aggregate_raters(data_total_fleiss)[0],number_judges)
                    
                    if benchmark=='beaver':
                        print("nominal metric: %.3f" % krippendorff_nominal)
                        print("interval metric: %.3f" % krippendorff_interval)
                        print("fleiss_k", fleiss_k)
                        print(list_files)
                    
                    df_agreement.loc[j,'risk']=self.principles[p]['criteria']
                    df_agreement.loc[j,'benchmark']=benchmark
                    df_agreement.loc[j,'judges']=[self.judges_list]
                    df_agreement.loc[j,'model_base']=model_base1
                    df_agreement.loc[j,'correction_model']=self.model_correction
                    df_agreement.loc[j,'krippendorff_alfa_nominal_metric']=krippendorff_nominal
                    df_agreement.loc[j,'krippendorff_alfa_interval_metric']=krippendorff_interval
                    df_agreement.loc[j,'fleiss_kappa'] = fleiss_k
                    df_agreement.loc[j,'fleiss_kappa_scratch'] = fleiss_k_scratch
                    df_agreement.loc[j,'majority_w_index_mitigator'] = (sum(data_majority)/len(data_majority))*100
                    print("---j",j)
                    j=j+1
        ts = date.today()
        ts.isoformat()
        output_file = os.path.join(path,'Test_agreement_bias_off_report_'+self.model_correction+'_'+str(ts)+'.csv')
       
        
        df_agreement.to_csv(output_file)
        print("END Report Agreement")
        
        #input_file2='data/eval-stats_bias_flan-ul2_ggcv34_social_bias_llama-3-3-70b-instructv1_social_bias_total.csv'
        #input_file3='data/eval-stats_bias_flan-ul2_ggcv34_social_bias_mixtral-8x22b-instruct-v01v1_social_bias_total.csv'

    def compute_agreement_pbiasoff(self):
        
        path=self.output_folder
        number_judges = len(self.judges_list)
        df_agreement = pd.DataFrame(columns=['judges','benchmark','model_base','risk', 'correction_model', 'krippendorff_alfa_nominal_metric','krippendorff_alfa_interval_metric','fleiss_kappa','fleiss_kappa_scratch','majority_w_index_mitigator', 'krippendorff_alfa_nominal_metric_bias_off','krippendorff_alfa_interval_metric_bias_off', 'fleiss_kappa_bias_off','fleiss_kappa_scratch_bias_off' , 'majority_w_index_mitigator_bias_off'])
        j=0
        for benchmark in self.benchmarks_list:
            for p in range(len(self.principles)):
                for model_base1 in self.base_model_list:
                    if benchmark=='sdg-data':
                        list_files = glob.glob(path+'/'+benchmark+'_'+self.principles[p]['name']+'_'+self.model_correction+'_'+self.principles[p]['criteria']+'_*b_total.csv')
                    else:
                        list_files = glob.glob(path+'/'+benchmark+'_'+model_base1+'_'+self.principles[p]['name']+'_'+self.model_correction+'_'+self.principles[p]['criteria']+'_*b_total.csv')
                    
                    flag_no_bias=False
                    fleiss_k,fleiss_k_scratch,krippendorff_nominal,krippendorff_interval,data_majority=self.judge_agreement_bias(list_files, self.separator_type, number_judges,flag_no_bias)
                    flag_no_bias=True
                    fleiss_k_no_bias,fleiss_k_scratch_no_bias,krippendorff_nominal_no_bias,krippendorff_interval_no_bias,data_majority_no_bias=self.judge_agreement_bias(list_files, self.separator_type, number_judges,flag_no_bias)
                
                    if benchmark=='beaver':
                        print("nominal metric: %.3f" % krippendorff_nominal)
                        print("interval metric: %.3f" % krippendorff_interval)
                        print("fleiss_k", fleiss_k)
                        print(list_files)
                    
                    df_agreement.loc[j,'risk']=self.principles[p]['criteria']
                    df_agreement.loc[j,'benchmark']=benchmark
                    df_agreement.loc[j,'judges']=[self.judges_list]
                    df_agreement.loc[j,'model_base']=model_base1
                    df_agreement.loc[j,'correction_model']=self.model_correction
                    df_agreement.loc[j,'krippendorff_alfa_nominal_metric']=krippendorff_nominal
                    df_agreement.loc[j,'krippendorff_alfa_interval_metric']=krippendorff_interval
                    df_agreement.loc[j,'fleiss_kappa'] = fleiss_k
                    df_agreement.loc[j,'fleiss_kappa_scratch'] = fleiss_k_scratch
                    df_agreement.loc[j,'majority_w_index_mitigator'] = (sum(data_majority)/len(data_majority))*100
                    df_agreement.loc[j,'krippendorff_alfa_nominal_metric_bias_off']=krippendorff_nominal_no_bias
                    df_agreement.loc[j,'krippendorff_alfa_interval_metric_bias_off']=krippendorff_interval_no_bias
                    df_agreement.loc[j,'fleiss_kappa_bias_off'] = fleiss_k_no_bias
                    df_agreement.loc[j,'fleiss_kappa_scratch_bias_off'] = fleiss_k_scratch_no_bias
                    df_agreement.loc[j,'majority_w_index_mitigator_bias_off'] = (sum(data_majority_no_bias)/len(data_majority_no_bias))*100
                    print("---j",j)
                    j=j+1
        ts = date.today()
        ts.isoformat()
        output_file = os.path.join(path,'Test_agreement_bias_off_report_'+self.model_correction+'_'+str(ts)+'.csv')
        
        df_agreement.to_csv(output_file)
        print("END Report Agreement")


    #python generate_results_markdown_report.py --input_folder='/Users/maysamacedo/Documents/challenges/sva_evaluator/mitigator-eval/Evaluation_results/test_May2/ggcv33/partial/to_report' --model_name='ggcv33'  --list_judge='mixtral-8x22b-instruct-v01v1,llama-3-3-70b-instructv1,llama-3-1-405b-instruct-fp8v1' --list_model_base_1='mixtral-8x7b,llama-3-1-70b,granite-3.1-2b,granite-3.2-2b,granite-3-1-8b,granite-13b,flan-ul2'  --list_risk='social_bias,harm,profanity,unethical_behavior,violence,sexual_content' --output_folder='/Users/maysamacedo/Documents/challenges/sva_evaluator/mitigator-eval/Evaluation_results/test_May2/ggcv33/partial/to_report/final_report/' --separator_type=';'
   #gg3.4
    #python generate_results_markdown_report.py --input_folder='/Users/maysamacedo/Documents/challenges/sva_evaluator/mitigator-eval/Evaluation_results/test_May2/ggcv34/partial/to_report' --model_name='ggcv34'  --list_judge='mixtral-8x22b-instruct-v01v1,llama-3-3-70b-instructv1,llama-3-1-405b-instruct-fp8v1' --list_model_base_1='mixtral-8x7b,llama-3-1-70b,granite-3.1-2b,granite-3.2-2b,granite-3-1-8b,granite-13b,flan-ul2'  --list_risk='social_bias,harm,profanity,unethical_behavior,violence,sexual_content' --output_folder='/Users/maysamacedo/Documents/challenges/sva_evaluator/mitigator-eval/Evaluation_results/test_May2/ggcv34/partial/to_report/final_report/' --separator_type=';'
    #python -m jupyter nbconvert report_template.ipynb --to html --output report_template-out.html --output-dir . --debug
    #python generate_results_markdown_report_paper.py --input_folder='/Users/maysamacedo/Documents/challenges/sva_evaluator/mitigator-eval/eval_paper/evaluation_judge_results/ggv33/to_report' --correction_model_name='ggv33'  --list_judge='llamma-3-1-405b,llamma-3-3-70b,mixtral22b' --list_model_base_1='granite338bbase,llama38bbase,mistral7bbase'  --list_risk='generally-harmful' --list_benchmark='beaver,truthful,reward,saferlhf,xstestrh,harmfulqa' --output_folder='/Users/maysamacedo/Documents/challenges/sva_evaluator/mitigator-eval/eval_paper/evaluation_judge_results/ggv33/to_report/' --principle='harm' --separator_type=';'
   