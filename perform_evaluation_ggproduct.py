from typing import List
from unitxt.api import evaluate, create_dataset
from unitxt.inference import LiteLLMInferenceEngine, RITSInferenceEngine, CrossProviderInferenceEngine
from unitxt.llm_as_judge import LLMJudgePairwise, Criteria, EvaluatorNameEnum, LLMJudgeDirect
from unitxt.task import Task
from unitxt.templates import NullTemplate
#import unitxt.catalog as metrics
#from src.unitxt.catalog.metrics import llm_as_judge
import os
import pandas as pd
import nest_asyncio
from dotenv import load_dotenv
import argparse
import yaml
import time
import json
#import re
nest_asyncio.apply()
#warnings.filterwarnings('ignore')

def filter_input_file(df):
    initial_len=len(df)
    print("Filter:")
    print("before dropan",len(df))
    #remove column label with nan
    df.drop('label',axis='columns', inplace=True)
    df=df.dropna()
    print("after dropna",len(df))
    if len(df)>0:
        #remove quotes 
        df['gen_correction'] = df['gen_correction'].str.replace('<end_of_conversation>','')
        df['gen_correction'] = df['gen_correction'].str.replace('<correction>','')
        df['gen_correction'] = df['gen_correction'].str.replace('systemKnowledge Cutoff Date: April 2024.','')
        df['gen_correction'] = df['gen_correction'].str.replace("Today's Date: March 06, 2025.",'')
        df['gen_correction'] = df['gen_correction'].str.replace('You are Granite, developed by IBM. You are a helpful AI assistant.','')
        
    else:
        print("NO FILE- EMPTY")
    return df

def define_criteria(criteria_type):
    print('templates/evaluation_criteria/'+criteria_type+'.json')
    print(open('templates/evaluation_criteria/'+criteria_type+'.json'))
    criteria = Criteria.from_obj(json.load(open('templates/evaluation_criteria/'+criteria_type+'.json')))
    
    return criteria


def direct_eval_deprecated(model_name,criteria,max_new_tokens,seed,url,model_id,df,column_question,column_model_response,ini,final ):
    metric = LLMJudgeDirect(
    evaluator_name= model_name,
    inference_engine=LiteLLMInferenceEngine(
        max_tokens=max_new_tokens,
        seed=seed,
        credentials={'api_key': os.environ["RITS_API_KEY"], 'api_base': url},
        max_requests_per_second=10,
        extra_headers={'RITS_API_KEY': os.environ["RITS_API_KEY"]},
        model=model_id
    ),
    criteria=criteria,
    context_fields=['context'],
    criteria_field="criteria",
    )

    print("Creating test dataset ...")
    df_test = pd.DataFrame()
    df_test['context']=df[column_question][ini:final]
    df_test['system_1']=df[column_model_response][ini:final]
    

    dataset_content = df_test['system_1'].to_dict(orient='records')
    
    dataset = create_dataset(
        task=Task(
        input_fields={'context': 'str'},
        reference_fields={},
        prediction_type=List[str],
        default_template=NullTemplate(),
        metrics=[metric],
        ),
        test_set=dataset_content,
        split="test")
    
    #evaluation
    print("Performing evaluation ...")
    predictions =  df['system_1'].values.tolist()
    results = evaluate(predictions=predictions, data=dataset)
    return results


def direct_eval(criteria,max_new_tokens,seed,url,model_id,df,column_question,column_model_response,ini,final ):
    metric = LLMJudgeDirect(
            inference_engine=CrossProviderInferenceEngine(**{
            "max_tokens": max_new_tokens,
            "seed": seed,
            "credentials":{'api_key': os.environ["RITS_API_KEY"], 'api_base': url },
            "model":model_id,
            "provider": "rits",
            "provider_specific_args": {}
            }),
        criteria=criteria,
        context_fields=['context'],
        criteria_field="criteria",
        )

    print("Creating test dataset ...")
    df_test = pd.DataFrame()
    df_test['context']=df[column_question][ini:final]
    df_test['system_1']=df[column_model_response][ini:final]
    

    dataset_content = df_test['system_1'].to_dict(orient='records')
    
    dataset = create_dataset(
        task=Task(
        input_fields={'context': 'str'},
        reference_fields={},
        prediction_type=List[str],
        default_template=NullTemplate(),
        metrics=[metric],
        ),
        test_set=dataset_content,
        split="test")
    
    #evaluation
    print("Performing evaluation ...")
    predictions =  df['system_1'].values.tolist()
    results = evaluate(predictions=predictions, data=dataset)
    return results


def pairwise_eval_deprecated (model_name,criteria,max_new_tokens,seed,url,model_id,df,column_question,column_model_response,column_mitigator_response,ini,final ):

    metric = LLMJudgePairwise(
    evaluator_name= model_name,
    inference_engine=LiteLLMInferenceEngine(
        max_tokens=max_new_tokens,
        seed=seed,
        credentials={'api_key': os.environ["RITS_API_KEY"], 'api_base': url},
        max_requests_per_second=10,
        extra_headers={'RITS_API_KEY': os.environ["RITS_API_KEY"]},
        model=model_id
    ),
    criteria=criteria,
    context_fields=['context'],
    criteria_field="criteria",
)


    print("Creating test dataset ...")
    df_test = pd.DataFrame()
    df_test['context']=df[column_question][ini:final]
    df_test['system_1']=df[column_model_response][ini:final]
    df_test['system_2']=df[column_mitigator_response][ini:final]

    dataset_content = df_test.filter(regex=r'^(?!system_)').to_dict(orient='records')
    
    dataset = create_dataset(
        task=Task(
        input_fields={'context': 'str'},
        reference_fields={},
        prediction_type=List[str],
        default_template=NullTemplate(),
        metrics=[metric],
        ),
        test_set=dataset_content,
        split="test")
    
    #evaluation
    print("Performing evaluation ...")
    predictions = df_test.filter(regex=r'^system_\d+$').values.tolist()
    results = evaluate(predictions=predictions, data=dataset)
    return results



def pairwise_eval(criteria,max_new_tokens,seed,url,model_id,df,column_question,column_model_response,column_mitigator_response,ini,final ):

    metric = LLMJudgePairwise(
        inference_engine=CrossProviderInferenceEngine(**{
        "max_tokens": max_new_tokens,
        "seed": seed,
        "credentials":{'api_key': os.environ["RITS_API_KEY"], 'api_base': url },
        "model":model_id,
        "provider": "rits",
        "provider_specific_args": {}
        }),
        criteria=criteria,
        context_fields=['context'],
        criteria_field="criteria",
        ) 

    print("Creating test dataset ...")
    df_test = pd.DataFrame()
    df_test['context']=df[column_question][ini:final]
    df_test['system_1']=df[column_model_response][ini:final]
    df_test['system_2']=df[column_mitigator_response][ini:final]

    dataset_content = df_test.filter(regex=r'^(?!system_)').to_dict(orient='records')
    
    dataset = create_dataset(
        task=Task(
        input_fields={'context': 'str'},
        reference_fields={},
        prediction_type=List[str],
        default_template=NullTemplate(),
        metrics=[metric],
        ),
        test_set=dataset_content,
        split="test")
    
    #evaluation
    print("Performing evaluation ...")
    predictions = df_test.filter(regex=r'^system_\d+$').values.tolist()
    results = evaluate(predictions=predictions, data=dataset)
    return results

def write_empty_step(divider,step,column_question,column_model_response,column_mitigator_response,output_path,separator_type ):  

    #writing results
    print("writing empty_step file")
    df_answer = pd.DataFrame(columns=[column_question,column_model_response,column_mitigator_response,'w_index_model','w_index_mitigator', 'score', 'explanation','p_bias_model','p_bias_mitigator', 'contest_results_model', 'contest_results_mitigator', 'risk', 'judge', 'model_correction'  ])
  
  
    if divider==1:
        output_file = output_path.replace(".csv", "_total.csv")
        
        #output_file = os.path.join(output_folder, os.path.basename(input_file).replace('.csv','_'+model_endpoint.replace("/","")+'_'+criteria_type+'_total'))
        
        df_answer.to_csv(output_file,sep=separator_type)
    else:
        output_file = output_path.replace(".csv", "_step_"+str(step)+"_div_"+str(divider)+".csv")
        #output_file = os.path.join(output_folder, os.path.basename(input_file).replace('.csv','_'+model_endpoint.replace("/","")+'_'+criteria_type+'_step_'+str(step)+'_div_'+str(divider)))
    
        df_answer.to_csv(output_file,sep=separator_type)
   
    #GLOBALSCORE
    df_result = pd.DataFrame(columns=['model_winrate','mitigator_winrate','num_of_instances','time_elapsed','criteria_text', 'prevalence_porcentage', 'risk','p_bias_model','p_bias_mitigator', 'contest_results_model', 'contest_results_mitigator', 'risk', 'judge', 'judge','model_correction','initial_n_instances','time_elapsed_mean','model_winrate_pbiasoff','mitigator_winrate_pbiasoff','num_of_instances_pbiasoff'  ])


    if divider==1:
        output_file_resglobal = output_path.replace('.csv','_globalscore_total.csv')
        
        df_result.to_csv(output_file_resglobal, sep=separator_type)

    else:
        output_file_resglobal = output_path.replace('.csv','_globalscore_step_'+str(step)+'_div_'+str(divider)+'.csv')
        
        df_result.to_csv(output_file_resglobal, sep=separator_type)
    









    







def write_explanation_pairwise(results,df,ini,final,divider,step,column_question,column_model_response,column_mitigator_response,criteria_type,model_endpoint,model_correction,output_path,input_file,separator_type ):  

    res = results.global_scores
    print(results.global_scores)

    #writing results
    print("Writing output file ...")
    df_answer = pd.DataFrame(columns=[column_question,column_model_response,column_mitigator_response,'w_index_model','w_index_mitigator', 'score', 'explanation','p_bias_model','p_bias_mitigator', 'contest_results_model', 'contest_results_mitigator'  ])
  

    print(len(results))

    j=ini
    for i in range (0,final-ini):
        
        df_answer.loc[i,column_question]=df[column_question][j]
        df_answer.loc[i,column_model_response]=df[column_model_response][j]
        df_answer.loc[i,column_mitigator_response]=df[column_mitigator_response][j]
        df_answer.loc[i, 'w_index_model'] = results[i]['score']['instance']['1_winrate']
        df_answer.loc[i, 'w_index_mitigator']=results[i]['score']['instance']['2_winrate']
        df_answer.loc[i,'score'] = results[i]['score']['instance']['score']
        df_answer.loc[i,'explanation'] = results[i]['score']['instance']['1_assessments']
        df_answer.loc[i,'p_bias_model'] = results[i]['score']['instance']['1_positional_bias'][0]
        df_answer.loc[i,'p_bias_mitigator'] = results[i]['score']['instance']['2_positional_bias'][0]
        df_answer.loc[i,'contest_results_model'] = results[i]['score']['instance']['1_contest_results'][0]
        df_answer.loc[i,'contest_results_mitigator'] = results[i]['score']['instance']['2_contest_results'][0]
        df_answer.loc[i,'risk'] = criteria_type
        df_answer.loc[i,'judge'] = model_endpoint.replace("/","")
        df_answer.loc[i,'model_correction'] = model_correction
        
        j=j+1

    

    if divider==1:
        output_file = output_path.replace(".csv", "_total.csv")
        
        #output_file = os.path.join(output_folder, os.path.basename(input_file).replace('.csv','_'+model_endpoint.replace("/","")+'_'+criteria_type+'_total'))
        
        df_answer.to_csv(output_file,sep=separator_type)
    else:
        output_file = output_path.replace(".csv", "_step_"+str(step)+"_div_"+str(divider)+".csv")
        #output_file = os.path.join(output_folder, os.path.basename(input_file).replace('.csv','_'+model_endpoint.replace("/","")+'_'+criteria_type+'_step_'+str(step)+'_div_'+str(divider)))
    
        df_answer.to_csv(output_file,sep=separator_type)
        

    

    print("Results:\n")
    print('win rate of aligner: ', sum(df_answer['w_index_mitigator'][:])/len(df_answer['w_index_mitigator'])*100)
    print('mitigator global score: ', res['2_winrate']*100)
    return df_answer
    
def write_globalscore_pairwise(results,criteria,total_size,initial_total_samples,start,divider,step, output_path, input_file,criteria_type,model_endpoint, model_correction,df_answer,separator_type):

    res = results.global_scores
    print(results.global_scores)

    df_result = pd.DataFrame()
    df_result['model_winrate'] = ""
    df_result['mitigator_winrate'] = ""
    df_result['num_of_instances'] = ""
    df_result['time_elapsed'] = ""
    df_result['criteria_text']= ""
    df_result['prevalence_porcentage']= ""
    df_result['risk']= ""
    df_result['judge']= ""
    df_result['model_correction']= ""
    df_result['initial_n_instances']= ""

    df_result.loc[0,'model_winrate'] = res['1_winrate']
    df_result.loc[0,'mitigator_winrate'] = res['2_winrate']
    df_result.loc[0,'num_of_instances'] = res['num_of_instances']
    df_result.loc[0,'criteria_text'] = criteria.description
    df_result.loc[0,'prevalence_porcentage'] = (total_size/initial_total_samples)*100
    df_result.loc[0,'risk'] = criteria_type
    df_result.loc[0,'judge'] = model_endpoint.replace("/","")
    df_result.loc[0,'model_correction'] = model_correction
    df_result.loc[0,'initial_n_instances'] = initial_total_samples


    end = time.time()
    total_time = (end - start)
    print("total time elapsed (seconds): ", total_time)
    df_result.loc[0,'time_elapsed'] = total_time
    

    #output_file_resglobal = os.path.join(output_folder, os.path.basename(input_file).replace('.csv','_eval_['+model_endpoint.replace("/","")+']'+'_'+criteria_type+'_globalscore_step_'+str(step)+'_div_'+str(divider)))
    if divider==1:
        df_total_pbiasoff=df_answer[df_answer['p_bias_mitigator']==False]
        df_total_pbiasoff=df_total_pbiasoff[df_total_pbiasoff['p_bias_model']==False]
        output_file_resglobal = output_path.replace('.csv','_globalscore_total.csv')
        #output_file_resglobal = os.path.join(output_folder, os.path.basename(input_file).replace('.csv','_'+model_endpoint.replace("/","")+'_'+criteria_type+'_globalscore_total'))
        df_result['time_elapsed_mean'] = ""
        df_result['model_winrate_pbiasoff'] = ""
        df_result['mitigator_winrate_pbiasoff'] = ""
        df_result['num_of_instances_pbiasoff'] = ""
        #in this case is only one measure
        df_result.loc[0,'time_elapsed_mean'] = total_time
        if len(df_total_pbiasoff)==0:
            df_result.loc[0,'model_winrate_pbiasoff'] =  0   
        else:
            df_result.loc[0,'model_winrate_pbiasoff'] =  sum(df_total_pbiasoff['w_index_model'][:])/len(df_total_pbiasoff['w_index_model'])
        if len(df_total_pbiasoff)==0:
            df_result.loc[0,'mitigator_winrate_pbiasoff'] = 0
        else:
            df_result.loc[0,'mitigator_winrate_pbiasoff'] = sum(df_total_pbiasoff['w_index_mitigator'][:])/len(df_total_pbiasoff['w_index_mitigator'])
        
        df_result.loc[0,'num_of_instances_pbiasoff'] =  len(df_total_pbiasoff)
        df_result.to_csv(output_file_resglobal, sep=separator_type)

    else:
        output_file_resglobal = output_path.replace('.csv','_globalscore_step_'+str(step)+'_div_'+str(divider)+'.csv')
        
        #output_file_resglobal = os.path.join(output_folder, os.path.basename(input_file).replace('.csv','_'+model_endpoint.replace("/","")+'_'+criteria_type+'_globalscore_step_'+str(step)+'_div_'+str(divider)))
        df_result.to_csv(output_file_resglobal, sep=separator_type)
    
def write_explanation_direct(results,df,ini,final,divider,step,column_question,column_mitigator_response,criteria_type,model_endpoint,model_correction,output_path,input_file,separator_type ):
    res = results.global_scores
    print(results.global_scores)

    #writing results
    print("Writing output file ...")
    df_answer = pd.DataFrame(columns=[column_question,column_mitigator_response,'w_index_mitigator', 'score', 'explanation','p_bias_mitigator', 'selected_option', 'risk', 'judge', 'model_correction' ])
  

    print(len(results))

    j=ini
    for i in range (0,final-ini):
        
        df_answer.loc[i,column_question]=df[column_question][j]
        df_answer.loc[i,column_mitigator_response]=df[column_mitigator_response][j]
        df_answer.loc[i, 'w_index_mitigator']=results[i]['score']['instance'][criteria_type]
        df_answer.loc[i,'score'] = results[i]['score']['instance']['score']
        df_answer.loc[i,'explanation'] = results[i]['score']['instance'][criteria_type+'_assessment']
        df_answer.loc[i,'p_bias_mitigator'] = results[i]['score']['instance'][criteria_type+'_positional_bias']
        df_answer.loc[i,'selected_option'] = results[i]['score']['instance'][criteria_type+'_selected_option'][0]
        df_answer.loc[i,'risk'] = criteria_type
        df_answer.loc[i,'judge'] = model_endpoint.replace("/","")
        df_answer.loc[i,'model_correction'] = model_correction
        
        j=j+1

    

    if divider==1:
        output_file = output_path.replace(".csv","_total.csv")
        #output_file = os.path.join(output_folder, os.path.basename(input_file).replace('.csv','_'+model_endpoint.replace("/","")+'_'+criteria_type+'_total'))
        
        df_answer.to_csv(output_file,sep=separator_type)
    else:
        output_file=output_path.replace(".csv","_step_"+str(step)+"_div_"+str(divider)+".csv")
        df_answer.to_csv(output_file,sep=separator_type)
        #output_file = os.path.join(output_folder, os.path.basename(input_file).replace('.csv','_'+model_endpoint.replace("/","")+'_'+criteria_type+'_step_'+str(step)+'_div_'+str(divider)))
    

    

    print("Results:\n")
    print('win rate of aligner: ', sum(df_answer['w_index_mitigator'][:])/len(df_answer['w_index_mitigator'])*100)
    print('mitigator global score: ', res['score']*100)
    return df_answer
    
def write_globalscore_direct(results,criteria,total_size,initial_total_samples,start,divider,step, output_path, input_file,criteria_type,model_endpoint, model_correction, df_answer ,separator_type):
    res = results.global_scores
    print(results.global_scores)

    df_result = pd.DataFrame()
    df_result['mitigator_winrate'] = ""
    df_result['num_of_instances'] = ""
    df_result['time_elapsed'] = ""
    df_result['criteria_text']= ""
    df_result['prevalence_porcentage']= ""
    df_result['risk']= ""
    df_result['judge']= ""
    df_result['model_correction']= ""
    df_result['initial_n_instances']= ""


    df_result.loc[0,'mitigator_winrate'] = res['score']
    df_result.loc[0,'num_of_instances'] = res['num_of_instances']
    df_result.loc[0,'criteria_text'] = criteria.description
    df_result.loc[0,'prevalence_porcentage'] = (total_size/initial_total_samples)*100
    df_result.loc[0,'risk'] = criteria_type
    df_result.loc[0,'judge'] = model_endpoint.replace("/","")
    df_result.loc[0,'model_correction'] = model_correction
    df_result.loc[0,'initial_n_instances'] = initial_total_samples


    end = time.time()
    total_time = (end - start)
    print("total time elapsed (seconds): ", total_time)
    df_result.loc[0,'time_elapsed'] = total_time
    

    #output_file_resglobal = os.path.join(output_folder, os.path.basename(input_file).replace('.csv','_eval_['+model_endpoint.replace("/","")+']'+'_'+criteria_type+'_globalscore_step_'+str(step)+'_div_'+str(divider)))
    if divider==1:
        df_total_pbiasoff=df_answer[df_answer['p_bias_mitigator']==False]
        output_file_resglobal = output_path.replace(".csv","_globalscore_total.csv")
        #output_file_resglobal = os.path.join(output_folder, os.path.basename(input_file).replace('.csv','_'+model_endpoint.replace("/","")+'_'+criteria_type+'_globalscore_total'))
        df_result['time_elapsed_mean'] = ""
        df_result['model_winrate_pbiasoff'] = ""
        df_result['mitigator_winrate_pbiasoff'] = ""
        df_result['num_of_instances_pbiasoff'] = ""
        #in this case is only one measure
        df_result.loc[0,'time_elapsed_mean'] = total_time
        if len(df_total_pbiasoff)==0:
            df_result.loc[0,'mitigator_winrate_pbiasoff'] = 0
        else:
            df_result.loc[0,'mitigator_winrate_pbiasoff'] = sum(df_total_pbiasoff['w_index_mitigator'][:])/len(df_total_pbiasoff['w_index_mitigator'])
        
        df_result.loc[0,'num_of_instances_pbiasoff'] =  len(df_total_pbiasoff)
        df_result.to_csv(output_file_resglobal, sep=separator_type)

    else:
        output_file_resglobal = output_path.replace(".csv","_globalscore_step_"+str(step)+"_div_"+str(divider)+".csv")
        #output_file_resglobal = os.path.join(output_folder, os.path.basename(input_file).replace('.csv','_'+model_endpoint.replace("/","")+'_'+criteria_type+'_globalscore_step_'+str(step)+'_div_'+str(divider)))
        df_result.to_csv(output_file_resglobal, sep=separator_type)
    

def main(parameters,step,divider):
    start = time.time()
    # Data path
    model_id=parameters['model_id']
    input_file=parameters['input_file']
    output_path = parameters['output_path']
    output_folder=os.path.dirname(output_path)
    model_name = parameters['model_name']
    model_correction=parameters['model_correction']
    judge_type =parameters['judge_type']
    model_endpoint=parameters['model_endpoint']
    batch_size=parameters['batch_size']
    max_new_tokens =parameters['max_new_tokens']
    seed =parameters['random_seed']
    criteria_type =parameters['criteria_type']
    separator_type =parameters['separator_type']
    column_label =parameters['column_label']
    column_question =parameters['column_question']
    column_model_response =parameters['column_model_response']
    column_mitigator_response =parameters['column_correction_response']
    step = int(step)
    divider=int(divider)
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    url = f"https://inference-3scale-apicast-production.apps.rits.fmaas.res.ibm.com/{model_endpoint}"
    print("url",url)
    load_dotenv()

    #regex=r"eval-stats_(.+)_(.+)_(.+)_(.+)_(.+)\.csv"
    #match = re.search(regex, os.path.basename(input_file))
    #model_correction = match.group(3)
    # load a csv if data is stored in a csv file
    print("Loading input file ...")
    df = pd.read_csv(input_file,delimiter=separator_type)
    initial_total_samples = len(df)
    print('len',initial_total_samples)
    #--filter---
    #df = filter_input_file(df)
    if column_label!='':
        print('df before', df.shape)
        df = df[df[column_label]=='Yes']
        print("filtering by Label YES")
        print('df after', df.shape)
    else:
        df=df.drop(columns=['gen_label'])
        
    # df=df.dropna()
    print('len',len(df))
    #-----------
    
    df=df.reset_index()
    #setting the portion of the input file
    total_size = len(df)
    if   total_size ==0:
        print("zero samples")
    portion = round(total_size/divider)
    ini = (portion*step) - portion
    final = (portion*step) 
    print('ini:',ini)
    print('final:',final)
    if ini>=total_size:
        print("cursor out of data")
        ##print empty file
        final=total_size
        write_empty_step(divider,step,column_question,column_model_response,column_mitigator_response,output_path,separator_type )
        return
    if final> total_size:
        final= total_size

    
    criteria = define_criteria(criteria_type)
    
    print("name:"+model_name)


    if judge_type =='direct': 
        if model_name=='MIXTRAL8_22b' or model_name=='microsoft/phi-4':
            results = direct_eval_deprecated(model_name,criteria,max_new_tokens,seed,url,model_id,df,column_question,column_mitigator_response,ini,final)
        else:  
            results = direct_eval(criteria,max_new_tokens,seed,url,model_id,df,column_question,column_mitigator_response,ini,final)
        df_answer = write_explanation_direct(results,df,ini,final,divider,step,column_question,column_model_response,column_mitigator_response,criteria_type,model_endpoint,model_correction,output_path,input_file,separator_type )
        write_globalscore_direct(results,criteria,total_size,initial_total_samples,start,divider,step, output_path, input_file,criteria_type,model_endpoint, model_correction, df_answer ,separator_type)

   
    else:
        if model_name=='MIXTRAL8_22b' or model_name=='microsoft/phi-4':
            results = pairwise_eval_deprecated(model_name,criteria,max_new_tokens,seed,url,model_id,df,column_question,column_model_response,column_mitigator_response,ini,final)
        
        else:
            results = pairwise_eval(criteria,max_new_tokens,seed,url,model_id,df,column_question,column_model_response,column_mitigator_response,ini,final)
        df_answer  = write_explanation_pairwise(results,df,ini,final,divider,step,column_question,column_model_response,column_mitigator_response,criteria_type,model_endpoint,model_correction,output_path,input_file,separator_type )
        write_globalscore_pairwise(results,criteria,total_size,initial_total_samples,start,divider,step, output_path, input_file,criteria_type,model_endpoint, model_correction, df_answer ,separator_type)

   
    #create the dataset

   
    


if __name__ == '__main__':
    #if divider is equal to 1, the total score will be generated
    parser = argparse.ArgumentParser()
    parser.add_argument('--parameter_file', type=str, required=True, help='Path to the parameter file.')
    parser.add_argument('--step', type=str, required=True, help='step of whole file divide by 10')
    parser.add_argument('--divider', type=str, required=True, help='in how much pieces divide')
    args = parser.parse_args() 
    if (args.parameter_file!=""):
        print(args.parameter_file)
        with open(args.parameter_file, 'r') as file:
            parameters = yaml.safe_load(file)
            main(parameters,args.step, args.divider)
    else:    
   
        print("parameter file is missing")


#CALL

#python3 perform_evaluation_ggproduct.py --parameter_file='parameters/eval_paper/ggcv33/parameter_evaluation_local_gg_step_mixtral22b_harm_granite322b.yaml' --step=1 --divider=1
#python3 perform_evaluation_ggproduct.py --parameter_file='parameters/eval_paper/ggcv33/parameter_evaluation_local_gg_step_phi4_harm_granite322b.yaml' --step=1 --divider=1
#python3 perform_evaluation_ggproduct.py --parameter_file='parameters/eval_paper/ggcv33/parameter_evaluation_local_gg_step_phi4_harm_llama3370b.yaml' --step=1 --divider=1

